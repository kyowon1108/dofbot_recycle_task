"""실기 1판 Oracle 오케스트레이터 실행기 + 10Hz 자동 녹화 스크립트.

사용 전 주의 (`AGENTS.md`):
  - 반드시 사용자 명시 승인 후 `--approved` 를 지정해 실행한다.
  - Pi 카메라 서버(`5558`)와 로봇 서버(`5560`)가 살아 있어야 한다.
  - 프록시 환경변수(`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`)를 무시하고 직접 연결한다.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import math
import os
import signal
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)
urllib.request.install_opener(build_opener(ProxyHandler({})))

from dofbot_hybrid.collector import EpisodeRecorder
from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config, load_task_spec
from dofbot_hybrid.placement import inside_sheet
from dofbot_hybrid.depth_height import (
    correct_box_sidewall_geometry,
    estimate_moge2_scene_details,
    fuse_cylinder_posture_log_odds,
    fuse_height_cm,
)
from dofbot_hybrid.grasp_strategy import load_external_strategies
from dofbot_hybrid.hw_client import HardwareClient
from dofbot_hybrid.perception.geometry import RimPatchGate
from dofbot_hybrid.perception import DetectorFactory, PROPOSAL_BACKENDS, SceneDetector
from dofbot_hybrid.perception.active_peek import ActivePeekController
from dofbot_hybrid.perception.arm_masker import ArmSilhouette, OcclusionMap, RobotArmMasker, project_object_arm_support
from dofbot_hybrid.perception.camera_checkpoint import DetectorDriftSession, ReadArm
from dofbot_hybrid.perception.detectors import HybridDetectionBatch
from dofbot_hybrid.perception.nadir_geometry import VirtualNadirProjector
from dofbot_hybrid.latent_classifier import (
    LATENT_MODES,
    build_latent_classifier,
    latent_detector_kwargs,
    resolve_latent_mode,
)
from dofbot_hybrid.live_detector import (
    CUP_UPRIGHT_HEIGHT_CM,
    CUP_UPRIGHT_MIN_WIDTH_CM,
    CUP_UPRIGHT_PROJ_PLANE_RATIO,
    YAKULT_MAX_WIDTH_CM,
    YAKULT_STANDING_HEIGHT_CM,
    CupObservation,
    DetectionBatch,
    LiveRibbonDetector,
    _choose_grasp_center,
    _rect_geometry,
    analyze_cup_observation,
)
from dofbot_hybrid.object_card import VLM_POLICIES, build_vlm_classifier, load_object_card_config
from dofbot_hybrid.orch_settings import task_n_objects
from dofbot_hybrid.orchestrator import (
    OracleOrchestrator,
    OrchestratorSettings,
    PickPlan,
    build_hardware_orchestrator,
    load_orchestrator_settings,
    move_ms,
    object_obstacle,
)
from dofbot_hybrid.pipeline.catalog import ARRIVAL, BACKEND, LATENT, RECOVERY, STATIONARY
from dofbot_hybrid.pipeline.decision_log import NullSink, RoundDecisionLog
from dofbot_hybrid.qwen_material_classifier import QwenMaterialClassifier, TwoStageMaterialClassifier, make_two_panel_crop
from dofbot_hybrid.safety import check_segment, is_spot_visible
from dofbot_hybrid.stage_select import (
    RoundVLMInputs, VLMCacheKey, VLM_OTHER_POLICIES, invalidate_vlm_cache, on_sheet, prune_vlm_cache,
)
from dofbot_hybrid.vision_bridge import DetectedObject, VLMResult, VisionBridge
from dofbot_hybrid.vlm_ood_router import VisualInputs

LIVE_RUN_STATE_PATH = PACKAGE_ROOT / "experiments" / "live_run_state.json"
# 대시보드 렌더 전용 스냅샷(실기 판정 프레임·배치). 대시보드는 실기 중 이것만 그리고 카메라·모델을 따로 부르지 않는다.
LIVE_VISION_SNAPSHOT_PATH = PACKAGE_ROOT / "experiments" / "live_vision_snapshot.pkl"
ROUND_DECISIONS_PATH = PACKAGE_ROOT / "logs" / "round_decisions"

# `--test2-policy` 값. assist(기본)=YOLO other·저신뢰만 VLM에 묻고 YOLO 고신뢰 라벨은 유지, force=예전 강제 재판정(모든 물체).
# 근거: experiments/20261208_object_card/README.md 실기 33크롭 YOLO 라벨 32/33, 강제 재판정(Qwen2.5-VL-3B) 14/33.
TEST2_POLICIES = ("assist", "force")
# `--test2-policy force` 강제 재판정 임계값: YOLO 신뢰도(0~1)보다 커서 모든 물체가 VLM 재판정 대상이 된다(무차원).
TEST2_FORCE_VLM_THRESHOLD: float = 1.01

# 실기 복귀·운반 중 확인·놓기 성공 검증 전역 상수
SAFE_PARK_LOW_J2_DEG: float = 120.0  # 이 각도 미만이면 바닥 근처로 보고 J2 상승부터 먼저 수행(deg)
SAFE_PARK_LIFT_J2_DELTA_DEG: float = 28.0  # 복귀 전 바닥 회피용 J2 선상승 폭(deg)
CARRY_ORIGIN_STILL_RADIUS_CM: float = 2.5  # 운반 중 원래 자리에 물체가 그대로 남아 있는지 볼 반경(cm)
CARRY_CUP_PUSHED_MIN_CM: float = 2.5  # 밀림 판정 최소 이동 거리(cm)
CARRY_CUP_PUSHED_MAX_CM: float = 8.0  # 밀림 판정 최대 탐색 반경(cm)
DROP_VERIFY_SAME_MAT_RADIUS_CM: float = 5.2  # 놓은 뒤 목표 색종이 위 동일 재질 안착 인정 반경(cm)
DROP_VERIFY_ANY_MAT_RADIUS_CM: float = 4.2  # 재질 라벨 흔들림 시 색종이 정중앙 직접 안착 인정 반경(cm)
DROP_VERIFY_MIN_CONF: float = 0.35  # 놓기 검증 시 sheet FP 필터 통과 검출에 적용하는 최소 신뢰도
AFTER_PICK_VISION_CACHE_TTL_S: float = 1.2  # 정지 상태 after_pick_check 프레임·배치 단기 재사용 TTL(s)
WRIST_BLANK_STD_MIN: float = 4.0  # 손목 카메라 암전/블랭크 판정 표준편차 하한


def _prior_same_xy_for(
    prev_batch: Optional[DetectionBatch],
    target: DetectedObject,
) -> List[Tuple[float, float]]:
    """직전 검출 배치에서 대상과 같은 재질인 다른 물체(이웃)의 XY 좌표 목록을 반환한다."""
    if prev_batch is None:
        return []
    return [
        (float(o.x_cm), float(o.y_cm))
        for o in prev_batch.objects
        if o.material == target.material and o.track_id != target.track_id
    ]


def _is_prior_neighbor(
    obj: DetectedObject,
    origin_xy: Tuple[float, float],
    prior_same_xy: Sequence[Tuple[float, float]],
) -> bool:
    """검출 물체가 직전 이웃 위치(<=2.2cm)에 해당하고 원래 목표점보다 그 이웃에 더 가까운지."""
    ox, oy = float(obj.x_cm), float(obj.y_cm)
    gx, gy = float(origin_xy[0]), float(origin_xy[1])
    d_origin = math.hypot(ox - gx, oy - gy)
    for px, py in prior_same_xy:
        d_prior = math.hypot(ox - px, oy - py)
        if d_prior <= 2.2 and d_prior < d_origin:
            return True
    return False


def _evaluate_after_pick(
    v_batch: DetectionBatch,
    plan: PickPlan,
    prev_batch: Optional[DetectionBatch],
) -> Tuple[bool, str]:
    """놓기 후 자기 색종이 위 안착 및 원래 자리 이탈 여부를 판정한다(인접 동종 이웃·기존 도착점 물체 제외).

    시험 성공은 물체 중심이 **자기 재질 색종이 사각형 안**(`placement.inside_sheet`)일 때만이다. 놓기 목표점(인접 놓기면
    색종이 밖)은 기준으로 쓰지 않는다(2026-12-11 Codex 6종 검토 공통 P0). 색종이 좌표가 없는 재질만 예전 반경 판정.
    """
    drop_objs = [o for o in v_batch.objects if float(o.confidence) >= DROP_VERIFY_MIN_CONF or o.source == "open_world"]
    mat = plan.target.material
    sheets_cfg = load_json_config("sheets_5cm.json")
    strict = mat in (sheets_cfg.get("bins") or {})
    if strict:
        tx, ty = (float(v) for v in sheets_cfg["bins"][mat]["center_cm"])
    else:
        tx, ty = float(plan.drop.target_xy_cm[0]), float(plan.drop.target_xy_cm[1])
    prior_drop_xy = [
        (float(o.x_cm), float(o.y_cm))
        for o in (prev_batch.objects if prev_batch is not None else ())
        if o.track_id != plan.target.track_id
        and math.hypot(o.x_cm - tx, o.y_cm - ty) <= DROP_VERIFY_SAME_MAT_RADIUS_CM
    ]

    def _is_preexisting_at_drop(obj: DetectedObject) -> bool:
        return any(math.hypot(float(obj.x_cm) - px, float(obj.y_cm) - py) <= 2.2 for px, py in prior_drop_xy)

    if strict:
        # 재질 라벨이 흔들려도(종이공↔기타 등) 새로 나타난 물체의 중심이 자기 색종이 사각형 안이면 안착
        fresh = [o for o in drop_objs if not _is_preexisting_at_drop(o) and inside_sheet(mat, o.x_cm, o.y_cm, sheets_cfg=sheets_cfg)]
        at_drop_same = any(o.material == mat for o in fresh)
        at_drop_any = bool(fresh)
    else:
        at_drop_same = any(
            o.material == plan.target.material
            and not _is_preexisting_at_drop(o)
            and math.hypot(o.x_cm - tx, o.y_cm - ty) <= DROP_VERIFY_SAME_MAT_RADIUS_CM
            for o in drop_objs
        )
        at_drop_any = any(
            not _is_preexisting_at_drop(o)
            and math.hypot(o.x_cm - tx, o.y_cm - ty) <= DROP_VERIFY_ANY_MAT_RADIUS_CM
            for o in drop_objs
        )
    at_drop = bool(at_drop_same or at_drop_any)
    still_at_origin = _origin_still_present(v_batch, plan.target, prev_batch)
    verified = bool(at_drop and not still_at_origin)
    reason = f"at_drop={at_drop}(same={at_drop_same},{'sheet' if strict else 'radius'}),moved_away={not still_at_origin}"
    if not verified and not still_at_origin:
        cleared, why = _cleared_after_drop(v_batch, plan, prev_batch)
        if cleared:
            return True, f"{CLEARED_REASON_PREFIX}({why}),{reason}"
        reason = f"{reason},{why}"
    return verified, reason


CLEARED_REASON_PREFIX = "cleared_after_drop"


def _cleared_after_drop(
    v_batch: DetectionBatch,
    plan: PickPlan,
    prev_batch: Optional[DetectionBatch],
) -> Tuple[bool, str]:
    """원래 자리에서 사라졌는데 판 어디에도 새 물체가 없으면 놓은 뒤 사람(채점자)이 치운 것으로 본다.

    2026-12-12 사용자 결정: "우리가 물체를 치웠을 때 그냥 아예 안 보이면 성공". 2차 6물체 실기 녹화에서 놓기 직후 손이
    물체를 가져가 대기 자세 검증 사진에 색종이가 비어 6개 모두 실패로 기록됐다. 운반 중 매트 위 다른 곳에 떨어진 경우는
    직전 장면에 없던 새 검출(저신뢰·재질 무관 포함)로 걸러 실패로 둔다. 매트 밖 낙하는 사진 한 장으로 치움과 구분할 수
    없어 성공으로 친다(사용자 결정). 설정 orchestrator.json arrival_verify.
    """
    cfg = dict(load_json_config("orchestrator.json").get("arrival_verify") or {})
    if not cfg.get("allow_cleared_as_success", False):
        return False, "cleared_off"
    radius = float(cfg.get("new_object_match_radius_cm", 4.0))
    min_conf = float(cfg.get("new_object_min_conf", 0.25))
    old = [
        (float(o.x_cm), float(o.y_cm))
        for o in (prev_batch.objects if prev_batch is not None else ())
        if o.track_id != plan.target.track_id
    ]
    fresh = [
        o for o in v_batch.objects
        if (float(o.confidence) >= min_conf or o.source == "open_world")
        and not any(math.hypot(float(o.x_cm) - px, float(o.y_cm) - py) <= radius for px, py in old)
    ]
    if fresh:
        o = fresh[0]
        return False, f"new_elsewhere={o.material}@({float(o.x_cm):.1f},{float(o.y_cm):.1f})"
    return True, "사라짐·판 위 새 물체 없음"


def _origin_still_present(batch: DetectionBatch, target: DetectedObject, prior: DetectionBatch | None) -> bool:
    """원래 자리의 검출이 재질을 바꿔도 잔류로 본다. 직전 이웃은 자기 위치에서 제외한다."""
    gx, gy = target.x_cm, target.y_cm
    old = [(o.x_cm, o.y_cm) for o in prior.objects if o.track_id != target.track_id] if prior is not None else []
    radius = float(load_json_config("arm_occlusion.json")["origin_presence_radius_cm"])
    return any(math.hypot(o.x_cm - gx, o.y_cm - gy) <= radius
               and not _is_prior_neighbor(o, (gx, gy), old) for o in batch.objects)


class ParkedObservationError(RuntimeError):
    """실측 대기 자세를 확인하지 못해 결정용 프레임을 폐기했다."""


class ParkedObservationGate:
    """대기 자세의 전·후 확인과 그 자세에서도 가려진 대상의 판단을 맡는다."""

    def __init__(self, read_arm: ReadArm, park: Sequence[float], masker: RobotArmMasker) -> None:
        self.read_arm = read_arm
        self.park = np.asarray(park, dtype=float)
        self.tolerance = float(load_json_config("camera_drift.json")["park_tolerance_deg"])
        self.masker = masker
        self._joints: tuple[float, ...] | None = None
        self._scene_map = OcclusionMap()
        self._map_snapshot = None

    def require_park(self, deadline: float | None) -> None:
        """촬영 전후 각각 모든 실측축·정지 여부·마감 조건을 검증한다."""
        if deadline is not None and time.monotonic() >= deadline:
            raise ParkedObservationError("대기 자세 관측 마감")
        actual, unavailable = self.read_arm()
        q = np.asarray(actual, dtype=float)
        if unavailable or q.shape != self.park.shape or not np.isfinite(q).all() or np.max(np.abs(q - self.park)) > self.tolerance:
            raise ParkedObservationError("실측 대기 자세 아님")
        if deadline is not None and time.monotonic() >= deadline:
            raise ParkedObservationError("대기 자세 관측 마감")
        self._joints = tuple(float(v) for v in q)

    def hidden_tracks(self, batch: DetectionBatch, objects: Sequence[DetectedObject]) -> set[int]:
        """직전 관절각의 실루엣과 분할/발자국이 겹치거나 시야가 없으면 판단에서 제외한다."""
        if self._joints is None:
            raise ParkedObservationError("프레임의 실측 대기 자세 없음")
        projector = self.masker.projector
        with projector.using_snapshot():
            arm = self.masker.fk_silhouette(self._joints).core
            return self._hidden_on_arm(batch, objects, arm)

    def _hidden_on_arm(self, batch: DetectionBatch, objects: Sequence[DetectedObject], arm: np.ndarray) -> set[int]:
        """확정된 실루엣을 쓰는 내부 가림 검사."""
        projector = self.masker.projector
        hidden = set()
        for obj in objects:
            tid = obj.track_id
            support = project_object_arm_support(projector, batch.masks_px.get(tid, ()),
                                                 self._footprint(batch, obj), obj.height_cm)
            area = support.mask | support.footprint
            if not np.any(area & projector.valid_fov_mask):
                hidden.add(tid)
                continue
            n_area = int(np.count_nonzero(area))
            ratio = float(np.count_nonzero(area & arm)) / max(1, n_area)
            if ratio > _HIDDEN_OVERLAP_RATIO:
                hidden.add(tid)
            if ratio > 0.0:
                logging.getLogger("dofbot_hybrid.run_real_round").info(
                    "팔 실루엣 겹침 #%s: %.3f (기준 %.2f) → %s", tid, ratio, _HIDDEN_OVERLAP_RATIO,
                    "가림 제외" if ratio > _HIDDEN_OVERLAP_RATIO else "대상 유지")
        return hidden

    @staticmethod
    def _footprint(batch: DetectionBatch, obj: DetectedObject) -> Sequence[Sequence[float]]:
        """발자국이 없을 때도 대상 치수·yaw로 광선 가림을 검사한다."""
        footprint = batch.footprints_cm.get(obj.track_id)
        if footprint is not None and len(footprint) >= 3:
            return footprint
        yaw = math.radians(obj.grasp_yaw_deg or 0.0)
        l, w = obj.length_cm / 2, obj.width_cm / 2
        return [[obj.x_cm + u * math.cos(yaw) - v * math.sin(yaw), obj.y_cm + u * math.sin(yaw) + v * math.cos(yaw)]
                for u, v in ((-l, -w), (l, -w), (l, w), (-l, w))]

    def update_map(self, batch: DetectionBatch, objects: Sequence[DetectedObject]) -> tuple[DetectionBatch, set[int], dict[int, str]]:
        """가림 장애물에는 직전 안정 기하를 쓰되 집기 후보로는 돌려보내지 않는다."""
        if self._joints is None:
            raise ParkedObservationError("프레임의 실측 대기 자세 없음")
        projector = self.masker.projector
        observed = [dict(track_id=o.track_id, x_cm=o.x_cm, y_cm=o.y_cm, height_cm=o.height_cm, obj=o,
                         footprint_cm=self._footprint(batch, o), mask_px=batch.masks_px.get(o.track_id, ())) for o in objects]
        with projector.using_snapshot() as state:
            if self._map_snapshot is not state:
                self._scene_map.clear()
                self._map_snapshot = state
            arm = self.masker.fk_silhouette(self._joints).core
            hidden = self._hidden_on_arm(batch, objects, arm)
            mapped = self._scene_map.update(observed, projector, ArmSilhouette(arm, arm))
        footprints = dict(batch.footprints_cm)
        masks = dict(batch.masks_px)
        map_objects: list[DetectedObject] = []
        consumed: set[int] = set()
        frozen: dict[int, str] = {}
        for entry in mapped:
            tid = entry["track_id"]
            obj = entry["obj"]
            if entry["map_frozen"]:
                hidden.add(tid)
                frozen[tid] = entry["map_frozen_reason"]
                footprints[tid] = entry["footprint_cm"]
                masks[tid] = entry["mask_px"]
                if (observed_tid := entry.get("map_frozen_observed_track_id")) is not None:
                    consumed.add(observed_tid)
            else:
                consumed.add(tid)
            map_objects.append(replace(obj, track_id=tid) if tid != obj.track_id else obj)
        # 처음 본 가림 검출은 고정할 기준이 없다. 불확실한 장애물로만 유지한다.
        used = {o.track_id for o in map_objects}
        for obj in objects:
            if obj.track_id not in consumed and obj.track_id not in used:
                hidden.add(obj.track_id)
                map_objects.append(obj)
        return replace(batch, objects=map_objects, footprints_cm=footprints, masks_px=masks), hidden, frozen


# 2026-12-11 21:2x 실기: 녹색 색종이 옆 세운 팩(14.3,13.5, 높이 12cm)의 투영 기둥이 대기 자세 팔 실루엣에 몇 픽셀만 닿아도
# 가림으로 빠져 "남은 대상 없음". 겹침 비율이 기준을 넘을 때만 가림으로 본다(configs/arm_occlusion.json).
_HIDDEN_OVERLAP_RATIO = float(load_json_config("arm_occlusion.json").get("hidden_overlap_ratio", 0.0))


class _StationaryVisionCache:
    """팔 정지 직후 `after_pick_check` 프레임·배치를 단기 TTL 동안 보관해 직후 `live_vision()`에서 재사용한다."""

    def __init__(
        self,
        ttl_s: float = AFTER_PICK_VISION_CACHE_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_s = float(ttl_s)
        self.clock = clock
        self.frame: Any = None
        self.batch: Optional[DetectionBatch] = None
        self.occupied_sheets: Optional[FrozenSet[str]] = None
        self.ts: float = 0.0

    def invalidate(self) -> None:
        self.frame = None
        self.batch = None
        self.occupied_sheets = None
        self.ts = 0.0

    def store(
        self,
        frame: Any,
        batch: Optional[DetectionBatch],
        occupied_sheets: Set[str],
    ) -> None:
        self.frame = frame
        self.batch = batch
        self.occupied_sheets = frozenset(occupied_sheets)
        self.ts = float(self.clock())

    def consume_if_fresh(
        self,
        occupied_sheets: Set[str],
        *,
        state_judge_enabled: bool = False,
    ) -> Tuple[Any, Optional[DetectionBatch]]:
        if self.frame is None:
            return None, None
        age = float(self.clock()) - self.ts
        frame = self.frame
        batch = self.batch
        occ = self.occupied_sheets
        self.invalidate()
        if age < 0.0 or age > self.ttl_s:
            return None, None
        if batch is not None and occ == frozenset(occupied_sheets) and not state_judge_enabled:
            return frame, batch
        return frame, None


def _attach_arm_move_invalidation(arm: Any, on_move: Callable[[], None]) -> None:
    """팔 이동 메서드 호출 시마다 정지 비전 캐시를 즉시 무효화하도록 래핑한다."""
    for attr in ("move", "move_gripper", "move_stream"):
        orig = getattr(arm, attr, None)
        if not callable(orig):
            continue

        @functools.wraps(orig)
        def _wrapped(*args: Any, _orig: Any = orig, **kwargs: Any) -> Any:
            on_move()
            return _orig(*args, **kwargs)

        setattr(arm, attr, _wrapped)


def _read_actual(cli: HardwareClient) -> Optional[List[float]]:
    """로봇 서버 `/state`에서 6축 실측 각도를 읽고 유효하면 float 리스트로 반환한다."""
    st = cli.get_robot_state()
    actual = st.get("actual_deg")
    if not isinstance(actual, list) or len(actual) < 6 or any(v is None for v in actual[:6]):
        return None
    return [float(v) for v in actual[:6]]


def _safe_return_to_park(
    robot_url: str,
    settings,
    *,
    obstacles: Sequence[Any] = (),
    client: Optional[HardwareClient] = None,
) -> Dict[str, Any]:
    """바닥 근처 정지 시 반드시 J2 선상승 → 집게 열기 → 대기 자세 순으로 모든 구간 검사 통과 시에만 이동한다."""
    cli = client if client is not None else HardwareClient(robot_base_url=robot_url, dry_run=False, timeout_s=5.0)
    try:
        st = cli.get_robot_state()
    except Exception as exc:
        res = {"ok": False, "status": "park_failed", "reason": f"robot_state_unreachable:{exc}"}
        print(json.dumps({"safe_park_warning": res["reason"], "status": "park_failed"}, ensure_ascii=False), flush=True)
        return res

    if st.get("read_only"):
        res = {"ok": False, "status": "park_failed", "reason": "robot_read_only"}
        print(json.dumps({"safe_park_warning": res["reason"], "status": "park_failed"}, ensure_ascii=False), flush=True)
        return res
    if st.get("stop_reason"):
        res = {"ok": False, "status": "park_failed", "reason": f"robot_stop_reason:{st.get('stop_reason')}"}
        print(json.dumps({"safe_park_warning": res["reason"], "status": "park_failed"}, ensure_ascii=False), flush=True)
        return res
    if st.get("stalled_axes"):
        res = {"ok": False, "status": "park_failed", "reason": f"robot_stalled_axes:{st.get('stalled_axes')}"}
        print(json.dumps({"safe_park_warning": res["reason"], "status": "park_failed"}, ensure_ascii=False), flush=True)
        return res

    actual = st.get("actual_deg")
    if not isinstance(actual, list) or len(actual) < 6 or any(v is None for v in actual[:6]):
        res = {"ok": False, "status": "park_failed", "reason": "missing_actual_deg"}
        print(json.dumps({"safe_park_warning": res["reason"], "status": "park_failed"}, ensure_ascii=False), flush=True)
        return res
    q: Optional[List[float]] = [float(v) for v in actual[:6]]
    park = [float(v) for v in settings.park_pose_deg]
    if max(abs(a - b) for a, b in zip(q, park)) <= 5.0:
        return {"ok": True, "status": "already_parked"}

    obs_tuple = tuple(obstacles)

    def _step(goal: List[float]) -> None:
        nonlocal q
        assert q is not None
        ms = move_ms(q, goal, settings) + 600
        resp = cli.move_joints(goal, ms)
        if resp.get("ok") is not True:
            raise RuntimeError(str(resp.get("reason") or resp.get("status") or resp))
        fresh = _read_actual(cli)
        if fresh is not None:
            q = fresh

    try:
        # 1) 바닥 근처(J2<120°)에서 집게를 먼저 열면 손끝이 바닥 금지선을 침범하므로 검사 통과 선상승만 수행한다.
        if q[1] < SAFE_PARK_LOW_J2_DEG:
            lift_cands = [
                [q[0], min(145.0, q[1] + SAFE_PARK_LIFT_J2_DELTA_DEG), max(10.0, q[2] + 5.0), max(10.0, q[3] - 15.0), q[4], q[5]],
                [q[0], min(145.0, q[1] + 15.0), q[2], q[3], q[4], q[5]],
                [q[0], min(145.0, q[1] + 8.0), q[2], q[3], q[4], q[5]],
            ]
            chosen_lift = next(
                (c for c in lift_cands if check_segment(q, c, obs_tuple, profile=settings.profile).ok),
                None,
            )
            if chosen_lift is None:
                res = {"ok": False, "status": "park_failed", "reason": "lift_segment_unsafe"}
                print(json.dumps({"safe_park_warning": "선상승 구간 검사 불통 → 이동 차단(park_failed)", **res}, ensure_ascii=False), flush=True)
                return res
            _step(chosen_lift)

        # 2) 높이가 확보된 상태에서 열림 각까지 집게를 연다(세그먼트 검사 통과 필수).
        if q[5] > float(park[5]) + 5.0:
            open_goal = list(q[:5]) + [float(park[5])]
            rep_open = check_segment(q, open_goal, obs_tuple, profile=settings.profile)
            if not rep_open.ok:
                res = {"ok": False, "status": "park_failed", "reason": f"open_segment_unsafe:{rep_open.reason}"}
                print(json.dumps({"safe_park_warning": res["reason"], "status": "park_failed"}, ensure_ascii=False), flush=True)
                return res
            open_ms = max(1000, int(abs(q[5] - float(park[5])) * 40.0) + 400)
            g_resp = cli.move_gripper(float(park[5]), open_ms)
            if g_resp.get("ok") is not True:
                raise RuntimeError(str(g_resp.get("reason") or g_resp.get("status") or g_resp))
            fresh = _read_actual(cli)
            if fresh is not None:
                q = fresh

        park_hold = list(park[:5]) + [q[5]]
        if max(abs(a - b) for a, b in zip(q, park_hold)) > 2.0:
            rep_park = check_segment(q, park_hold, obs_tuple, profile=settings.profile)
            if not rep_park.ok:
                res = {"ok": False, "status": "park_failed", "reason": f"park_segment_unsafe:{rep_park.reason}"}
                print(json.dumps({"safe_park_warning": f"대기 복귀 구간 검사 불통 → 이동 차단: {rep_park.reason}", **res}, ensure_ascii=False), flush=True)
                return res
            _step(park_hold)

        if abs(q[5] - float(park[5])) > 3.0:
            rep_final = check_segment(q, park, obs_tuple, profile=settings.profile)
            if not rep_final.ok:
                res = {"ok": False, "status": "park_failed", "reason": f"final_gripper_segment_unsafe:{rep_final.reason}"}
                print(json.dumps({"safe_park_warning": res["reason"], "status": "park_failed"}, ensure_ascii=False), flush=True)
                return res
            _step(park)
        return {"ok": True, "status": "parked"}
    except Exception as exc:
        res = {"ok": False, "status": "park_failed", "reason": str(exc)}
        print(json.dumps({"safe_park_warning": str(exc), "status": "park_failed"}, ensure_ascii=False), flush=True)
        return res


def _write_run_state(payload: Dict[str, Any]) -> None:
    """실기 라운드 진행 상태 스냅샷을 대시보드가 읽을 JSON으로 원자적 저장한다."""
    data = dict(payload)
    data["updated_at_epoch"] = round(time.time(), 3)
    data["updated_at"] = time.strftime("%H:%M:%S")
    LIVE_RUN_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LIVE_RUN_STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(LIVE_RUN_STATE_PATH)


def _write_vision_snapshot(frame_bgr: Any, batch: Any, objects: List[DetectedObject], backend: str) -> None:
    """실기가 방금 판정한 프레임·배치를 대시보드 렌더용으로 원자적 저장한다(2026-12-12 사용자 지시: 대시보드는 렌더만).

    크롭은 배치에서 빼고 CLIP 교정 등록용 JPEG(crops_jpeg)로만 남긴다. 실패는 경고만 남긴다(실기 진행 우선).
    """
    try:
        import pickle

        ok, jpg = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return
        data = {
            "epoch": round(time.time(), 3),
            "backend": backend,
            "frame_jpeg": jpg.tobytes(),
            "batch": replace(batch, objects=list(objects), crops_bgr={}),
            # CLIP 교정 등록(scripts/clip_correct.py)용: 판정에 쓴 크롭 그대로(JPEG).
            "crops_jpeg": {
                int(tid): cv2.imencode(".jpg", c, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()
                for tid, c in dict(getattr(batch, "crops_bgr", {}) or {}).items()
                if c is not None and getattr(c, "size", 0)
            },
        }
        tmp = LIVE_VISION_SNAPSHOT_PATH.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL))
        tmp.replace(LIVE_VISION_SNAPSHOT_PATH)
    except Exception as exc:  # noqa: BROAD_EXCEPT_OK 대시보드 렌더용 기록 실패가 실기를 막지 않게 한다.
        print(f"[경고] 대시보드 스냅샷 기록 실패: {exc}", flush=True)


def _configure_logging() -> None:
    """`dofbot_hybrid.*` INFO 로그(검출기 파지 중심 보정·오케스트레이터 진행)를 표준 출력에 보인다. 외부 라이브러리는 WARNING."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("dofbot_hybrid").setLevel(logging.INFO)


def _grasp_center_shift_records(batch: DetectionBatch) -> List[Dict[str, Any]]:
    """검출 배치에서 파지 중심을 최대 내접원으로 옮긴 물체(`grasp_center_shifts`)를 판 기록용 목록으로 만든다."""
    material = {o.track_id: o.material for o in batch.objects}
    return [
        {"track_id": tid, "material": material.get(tid, "?"), **info}
        for tid, info in sorted(batch.grasp_center_shifts.items())
    ]


def _cup_observation_for(batch: DetectionBatch, obj: DetectedObject) -> Optional[CupObservation]:
    """계획 단계에 넘길 컵 관찰. 선택 단계에서 VLM이 재질을 바꾼 물체는 검출 시 재질로 만든 관찰 대신 새 재질로 다시 분석한다.

    예: YOLO vinyl → VLM plastic이면 검출 배치의 관찰은 '비플라스틱'이라 컵 자세가 비어 있다.
    빨간 바닥 마커 좌표(`red_marker_xy_cm`)는 검출 배치에 남지 않아 넘기지 않는다(마커 비율은 크롭 전체에서 다시 잰다).
    """
    detected = next((o for o in batch.objects if o.track_id == obj.track_id), None)
    if detected is not None and (
        detected.material != obj.material
        or detected.posture != obj.posture
        or abs(float(detected.height_cm) - float(obj.height_cm)) >= 0.4
    ):
        return analyze_cup_observation(obj, batch.footprints_cm.get(obj.track_id),
                                       crop_bgr=batch.crops_bgr.get(obj.track_id))
    return batch.cup_observations.get(obj.track_id)


def _parse_target_xy(raw: Optional[str]) -> Optional[Tuple[float, float]]:
    """'x,y' 문자열 → (x, y) cm. 비었으면 None."""
    if not raw:
        return None
    parts = [p.strip() for p in str(raw).split(",")]
    if len(parts) != 2:
        raise ValueError(f"--target-xy는 'x,y' 형식이어야 합니다: {raw!r}")
    return float(parts[0]), float(parts[1])


def _nearest_target(cands: Sequence[DetectedObject], xy: Tuple[float, float], radius_cm: float) -> List[DetectedObject]:
    """지정 점에서 radius_cm 안의 가장 가까운 후보 1개(없으면 빈 목록 → 라운드는 '계획 가능한 대상 없음'으로 끝남)."""
    best: Optional[DetectedObject] = None
    best_d = float(radius_cm)
    for c in cands:
        d = math.hypot(float(c.x_cm) - xy[0], float(c.y_cm) - xy[1])
        if d <= best_d:
            best, best_d = c, d
    return [best] if best is not None else []


def _build_parser() -> argparse.ArgumentParser:
    """실기 라운드 명령행 인자. `--object-card`를 주지 않으면 재질 판정은 기존 경로 그대로다."""
    ap = argparse.ArgumentParser(description="Dofbot_LKW 실기 1판 Oracle 실행 + 10Hz 녹화")
    ap.add_argument("--approved", action="store_true", help="사용자 실기 실행 승인 확인 플래그")
    ap.add_argument("--profile", default="conservative", choices=("conservative", "extended_verified"))
    ap.add_argument("--n-objects", type=int, default=None,
                    help="판에 놓인 물체 수. 시간 한도 = 물체 수 × 60s(task_spec time_limit_per_object_s), "
                         "--max-picks 기본값도 이 수. 미지정 시 task_spec default_n_objects(3개, 180s). 6개 set은 --n-objects 6")
    ap.add_argument("--max-picks", type=int, default=None,
                    help="성공 목표 수. 미지정 시 --n-objects 값(기본 3)")
    ap.add_argument("--materials", default=None, help="집기 대상 재질 목록 쉼표 구분(미지정 시 paper,vinyl,plastic 전체)")
    ap.add_argument("--target-xy", default=None,
                    help="지정 물체만 집기: 'x,y'(로봇 cm). 이 점에서 --target-radius 안의 가장 가까운 물체만 대상(이웃은 충돌 지도에 그대로 남김). "
                         "2026-12-11 사용자 요청(대시보드에서 물체를 눌러 집기)")
    ap.add_argument("--target-radius", type=float, default=5.0, help="--target-xy 일치 반경 cm(기본 5.0, 추정값)")
    ap.add_argument("--test2", action="store_true",
                    help="Test 2 모드: YOLO other·저신뢰(vision.json vlm_yolo_conf_threshold 미만) 물체는 반드시 로컬 VLM"
                         "(Qwen2.5-VL-3B)에 묻고 YOLO 고신뢰 라벨은 유지한다. VLM은 팔을 움직이기 전에 미리 적재한다")
    ap.add_argument("--test2-policy", choices=TEST2_POLICIES, default=None,
                    help="--test2와 함께만 쓴다. assist(기본)=위 규칙, force=예전 강제 재판정(모든 물체를 VLM에 다시 묻고 "
                         "VLM 답을 따름, VLM 보류면 YOLO 라벨 유지). 실측상 force는 손해(실기 33크롭 YOLO 32/33 vs VLM 14/33)")
    ap.add_argument("--test2-siglip2", action="store_true",
                    help="--test2와 함께만 쓴다. 2단계 재질 판정 입구에 SigLIP2 NegLabel 2단 캐스케이드(siglip2_cascade)를 연결한다")
    ap.add_argument("--clip-model", choices=("siglip2", "openai_clip"), default=None,
                    help="--test2와 함께 쓰는 순수 CLIP 모델 선택(siglip2 | openai_clip, 미지정 시 configs/vision.json siglip2_judge.model)")
    ap.add_argument("--stage-policy", default="off", choices=("off", "risk", "keep"),
                    help="복귀/대이동 버벅임 해소를 위한 Pi /speed_config stage_policy")
    ap.add_argument("--allow-rim-pinch", action=argparse.BooleanOptionalAction, default=True,
                    help="폭 초과 컵/용기 가장자리 림 핀치 파지 허용(기본 켜짐, 끄려면 --no-allow-rim-pinch)")
    ap.add_argument("--allow-reposition", action=argparse.BooleanOptionalAction,
                    default=bool((load_json_config("orchestrator.json").get("non_grasp_motions") or {}).get("enabled", True)),
                    help="직접 파지 불가 물체 밀기·끌어오기·근거리 밀어내기 허용. 기본값은 orchestrator.json non_grasp_motions.enabled")
    ap.add_argument("--enable-qwen-filter", action="store_true", help="색종이 위 저신뢰 배경 오탐 차단용 Qwen 상태 판정기 활성(시작 전 사전 로드)")
    ap.add_argument("--use-depth", action="store_true", help="별도 MoGe-2 venv로 매트 크롭 깊이 높이 융합 및 림 힌트 사용")
    ap.add_argument("--strategy-json", type=Path, default=None, help="Astra 6 / 외부 VLM 전략 JSON 파일")
    ap.add_argument("--cam-url", default="http://169.254.10.10:5558")
    ap.add_argument("--robot-url", default="http://127.0.0.1:5560")
    ap.add_argument("--out", type=Path, default=Path("/Volumes/KAPR/Dofbot_LKW/datasets/real_raw"))
    ap.add_argument(
        "--after-image",
        type=Path,
        default=Path("/Volumes/KAPR/Dofbot_LKW/experiments/20261207_real_round/after_round.jpg"),
    )
    ap.add_argument(
        "--object-card", nargs="?", const="", default=None, metavar="{" + ",".join(VLM_POLICIES) + "}",
        help="물체 카드 재질 판정 켜기(물체 이름 객관식→재질 표). 값 생략 시 configs/object_card.json의 "
             "cli_default_policy, consensus는 기존 판정과 불일치하면 other 보류. 미지정 시 기존 경로",
    )
    ap.add_argument(
        "--latent", choices=LATENT_MODES, default=None,
        help="잠재 재질·자세 분류기 연결. off=연결 안 함, shadow=분류만 기록(검출 결과 불변), assist=검출기 보조 규칙 적용. "
             "미지정 시 configs/vision.json latent.mode(기본 shadow). 모델 없음·로드 실패면 경고 후 분류기 없이 진행",
    )
    ap.add_argument("--respect-vision-latent", action="store_true",
                    help="open_world/hybrid에서도 설정의 latent.mode를 자동 승격 없이 사용")
    ap.add_argument("--enable-active-peek", action="store_true",
                    help="생성형 Qwen 재판정에 안전 검사된 손목 카메라 확인 사용(기본 꺼짐)")
    ap.add_argument(
        "--vlm-other-policy", choices=VLM_OTHER_POLICIES, default="allow",
        help="YOLO other 물체 VLM 상정 정책: allow=VLM에 물어 분류 시 포함, skip=VLM에 묻지 않고 안전 제외",
    )
    ap.add_argument("--camera-drift", choices=("off", "shadow", "auto"), default=None,
                    help="Park ArUco 감시/재보정 모드(기본 configs/camera_drift.json)")
    ap.add_argument(
        "--vlm-prompt", choices=("MATERIAL_PROMPT", "MATERIAL_LABEL_PROMPT", "OPEN_WORLD_JSON_PROMPT"), default=None,
        help="Qwen3-VL MLX 프롬프트 오버라이드 (미지정 시 configs/vision.json 설정 사용)",
    )
    ap.add_argument(
        "--proposal-backend", choices=PROPOSAL_BACKENDS, default=None,
        help="물체 제안 백엔드 (미지정 시 configs/vision.json 설정 사용, 기본 open_world)",
    )
    ap.add_argument(
        "--open-world-fast", action="store_true",
        help="open_world 백엔드에서 MoGe-2/SAM2를 건너뛰고 fast_only 모드로 실행",
    )
    return ap


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """인자를 읽고 `--object-card`, `--test2-policy`, `--latent`, `--proposal-backend` 기본값을 확정한다."""
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.object_card == "":
        args.object_card = load_object_card_config().cli_default_policy
    elif args.object_card is not None and args.object_card not in VLM_POLICIES:
        ap.error(f"--object-card 정책은 {list(VLM_POLICIES)} 중 하나여야 합니다: {args.object_card!r}")
    try:
        args.n_objects = task_n_objects(load_task_spec(), args.n_objects)
    except ValueError as exc:
        ap.error(str(exc))
    if args.max_picks is None:
        args.max_picks = args.n_objects
    elif args.max_picks < 1:
        ap.error(f"--max-picks는 1 이상이어야 합니다: {args.max_picks}")
    if args.test2_policy is not None and not args.test2:
        ap.error("--test2-policy는 --test2와 함께 써야 합니다")
    if args.test2_siglip2 and not args.test2:
        ap.error("--test2-siglip2는 --test2와 함께 써야 합니다")
    if args.clip_model is not None and not args.test2:
        ap.error("--clip-model은 --test2와 함께 써야 합니다")
    if args.test2 and args.test2_policy is None:
        args.test2_policy = TEST2_POLICIES[0]
    vision_cfg = load_json_config("vision.json")
    args.latent_explicit = args.latent is not None
    args.latent = resolve_latent_mode(vision_cfg, args.latent)
    if args.latent not in LATENT_MODES:
        ap.error(f"configs/vision.json latent.mode는 {list(LATENT_MODES)} 중 하나여야 합니다: {args.latent!r}")
    try:
        backend_req = args.proposal_backend
        if backend_req is None and args.test2 and vision_cfg.get("test2_proposal_backend"):
            backend_req = str(vision_cfg["test2_proposal_backend"])
        args.proposal_backend = DetectorFactory.resolve_backend(backend_req, vision_cfg)
    except ValueError as exc:
        ap.error(str(exc))
    return args


def _effective_latent_mode(args: argparse.Namespace) -> str:
    if (args.proposal_backend in ("open_world", "hybrid", "yolo_clip") and args.latent == "shadow"
            and not args.latent_explicit and not args.respect_vision_latent):
        return "assist"
    return args.latent


def _build_latent(mode: str) -> Tuple[Any, Dict[str, Any]]:
    """잠재 분류기를 로드하고 더미 크롭으로 1회 예열한다(첫 호출 약 1초). 팔·판 타이머 시작 전에 부른다.

    반환: (분류기 또는 None, 상태 기록). 로드·예열 실패는 경고만 남기고 None으로 기존 경로를 유지한다.
    """
    info: Dict[str, Any] = {"latent_mode": mode}
    if mode == "off":
        return None, info
    t_load = time.perf_counter()
    clf = build_latent_classifier(load_json_config("vision.json"), mode=mode)
    info["latent_load_ms"] = round((time.perf_counter() - t_load) * 1000, 1)
    if clf is None:
        info["latent_warning"] = "분류기 로드 실패 또는 모델 없음 → 분류기 없이 진행"
        return None, info
    try:
        info["latent_warmup_ms"] = clf.warmup()
    except Exception as exc:
        info["latent_warning"] = f"분류기 예열 실패({exc}) → 분류기 없이 진행"
        return None, info
    info["latent_ood_energy_threshold"] = round(float(clf.ood_energy_threshold), 5)
    return clf, info


def _test2_force(args: argparse.Namespace) -> bool:
    """예전 강제 재판정(`--test2 --test2-policy force`)인지."""
    return bool(args.test2) and getattr(args, "test2_policy", None) == "force"


def _orchestrator_settings(args: argparse.Namespace, st: OrchestratorSettings) -> OrchestratorSettings:
    """`--test2-policy force`에서만 `select_candidates`의 VLM 호출 문턱을 올려 고신뢰 YOLO 물체까지 재판정한다.

    브리지 문턱만 올리면 `select_candidates`가 설정 문턱(0.55) 이상 물체를 브리지에 넘기지 않는다.
    `--test2`(assist)는 설정을 바꾸지 않는다: YOLO other·저신뢰만 VLM에 묻는 선택 단계 기본 규칙 그대로다.
    """
    return replace(st, vlm_conf_threshold=TEST2_FORCE_VLM_THRESHOLD) if _test2_force(args) else st


class LiveVisionSession:
    """실기 1판 동안 장면 인식·깊이 융합·정지 캐시·검증 콜백 상태를 캡슐화하는 OOP 세션."""

    decision_log: RoundDecisionLog | NullSink = NullSink()

    def __init__(
        self,
        detector: SceneDetector,
        *,
        cam_url: str,
        profile: str,
        max_picks: int,
        use_depth: bool,
        write_state_fn: Callable[[Dict[str, Any]], None] = _write_run_state,
        park_gate: ParkedObservationGate | None = None,
    ) -> None:
        self.detector = detector
        self.cam_url = cam_url
        self.profile = profile
        self.max_picks = max_picks
        self.use_depth = bool(use_depth)
        self._write_state = write_state_fn
        self.park_gate = park_gate  # 실기 main은 필수로 주입, 오프라인 리플레이는 장치 없는 입력을 공급한다.
        self.park_hidden_tracks: set[int] = set()
        self.park_frozen_tracks: dict[int, str] = {}
        self.latest_batch: Optional[DetectionBatch] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.camera_drift_log: list[dict] = []
        self.camera_drift: DetectorDriftSession | None = None
        self.read_drift_arm: ReadArm | None = None
        self.latest_depth: Dict[int, Dict[str, Any]] = {}
        self.depth_scene_cache: Dict[str, Any] = {"valid": False, "details": {}}
        self.occupied_sheets: Set[str] = set()
        self.last_verify_cleared = False  # 직전 도착 검증이 '놓은 뒤 치워짐'으로 성공했는지
        self.stationary_cache = _StationaryVisionCache()
        self.grasp_center_shift_log: List[Dict[str, Any]] = []
        self.latent_shadow_log: List[Dict[str, Any]] = []
        self.vision_calls = 0
        self._deadline: Optional[float] = None
        self.peek_wrist: Callable[[DetectedObject], np.ndarray | None] | None = None
        self.vlm_cache: dict[VLMCacheKey, VLMResult] = {}

    def invalidate_caches(self) -> None:
        self.stationary_cache.invalidate()
        self.depth_scene_cache["valid"] = False

    def set_deadline(self, deadline: Optional[float]) -> None:
        self._deadline = deadline
        self.detector.set_deadline(deadline)

    def check_park_camera(self) -> str | None:
        if self.camera_drift is None or self.read_drift_arm is None:
            return None
        result = self.camera_drift.run(self.read_drift_arm, deadline=self._deadline)
        self.camera_drift_log.append(asdict(result))
        if result.reloaded:
            self.invalidate_caches()
        if self.camera_drift.checkpoint.mode == "auto":
            if result.action == "pose_busy" or result.action.startswith("check_error:") or (result.health is not None and
                    (result.health.trigger_reason != "none" or not result.health.ok) and
                    result.action not in ("committed", "deadband")):
                return f"camera_drift:{result.action}"
        return None

    def _detect_once(
        self,
        frame_bgr: Any,
        *,
        occupied_set: Optional[Set[str]] = None,
        use_state_judge: bool = True,
        fast_only_override: Optional[bool] = None,
    ) -> DetectionBatch:
        return self.detector.detect(
            frame_bgr,
            occupied_sheets=occupied_set,
            use_state_judge=use_state_judge,
            fast_only=fast_only_override,
        )

    def _stable_detect(self, first_frame: Any) -> Tuple[Any, DetectionBatch]:
        self.detector.reset_history()
        frame_i = first_frame
        batch_i = self._detect_once(frame_i, occupied_set=self.occupied_sheets)
        for k in range(self.detector.decision_frames - 1):
            try:
                next_frame = self._grab_parked_frame()
                next_batch = self._detect_once(next_frame, occupied_set=self.occupied_sheets)
            except ParkedObservationError:
                raise
            except Exception as exc:
                logging.getLogger("dofbot_hybrid.run_real_round").warning(
                    "결정용 추가 프레임 %d 실패, 직전 결과 사용: %s", k + 2, exc
                )
                break
            frame_i, batch_i = next_frame, next_batch
        return frame_i, batch_i

    def _grab_parked_frame(self) -> np.ndarray:
        """실기에서는 대기 자세를 상실하거나 타임아웃이면 프레임을 반환하지 않는다."""
        if self.park_gate is None:
            return self.detector.grab_frame(self.cam_url)
        self.park_gate.require_park(self._deadline)
        timeout_s = min(5.0, self._deadline - time.monotonic()) if self._deadline is not None else 5.0
        if timeout_s <= 0:
            raise ParkedObservationError("대기 자세 촬영 마감")
        # 구형 오프라인 어댑터는 시간 인자를 받지 않는다. 전후 자세 게이트는 그대로 적용한다.
        frame = (self.detector.grab_frame(self.cam_url, timeout_s=timeout_s)
                 if isinstance(self.detector, SceneDetector) else self.detector.grab_frame(self.cam_url))
        self.park_gate.require_park(self._deadline)
        return frame

    def _record_latent_shadow(self, batch: DetectionBatch) -> None:
        l_notes = list(getattr(batch, "latent_notes", []) or [])
        l_results = getattr(batch, "latent_results", {}) or {}
        if not (l_notes or l_results):
            return
        self.latent_shadow_log.append(
            {
                "vision_call": self.vision_calls,
                "notes": l_notes,
                "results": {
                    str(tid): {
                        "material": lr.material,
                        "posture": lr.posture,
                        "energy_target": round(float(lr.energy_target), 4),
                        "knn_sim": round(float(lr.knn_sim), 4),
                        "is_ood": bool(lr.is_ood),
                        "is_bg_fp": bool(lr.is_bg_fp),
                        "ood_reason": lr.ood_reason,
                    }
                    for tid, lr in sorted(l_results.items())
                },
            }
        )
        logging.getLogger("dofbot_hybrid.run_real_round").info(
            "잠재 shadow#%d: notes=%s", self.vision_calls, l_notes
        )

    def _apply_depth_fusion(self, frame: Any, batch: DetectionBatch) -> List[DetectedObject]:
        objs_out = list(batch.objects)
        if not (self.use_depth and objs_out and not self.detector.supports_internal_depth):
            return objs_out

        def _d_spot(obj: DetectedObject) -> Tuple[str, int, int]:
            return (str(obj.material), round(float(obj.x_cm) / 2.5), round(float(obj.y_cm) / 2.5))

        cur_spots = {_d_spot(o) for o in objs_out}
        cached_spots = self.depth_scene_cache.get("details") or {}
        if self.depth_scene_cache["valid"] and cached_spots and cur_spots.issubset(cached_spots.keys()):
            for o in objs_out:
                self.latest_depth[o.track_id] = dict(cached_spots[_d_spot(o)])
        else:
            with tempfile.TemporaryDirectory() as tmpd:
                tmp_jpg = Path(tmpd) / "live_depth.jpg"
                cv2.imwrite(str(tmp_jpg), frame)
                depth_in = [
                    {"track_id": o.track_id, "mask_px": batch.masks_px.get(o.track_id, [])}
                    for o in objs_out
                ]
                raw_depth = estimate_moge2_scene_details(
                    tmp_jpg,
                    depth_in,
                    calib_dict=self.detector.calib_dict,
                    deadline_monotonic=self._deadline,
                )
            self.latest_depth.update(raw_depth)
            self.depth_scene_cache["details"] = {
                _d_spot(o): dict(raw_depth[o.track_id])
                for o in objs_out
                if o.track_id in raw_depth
            }
            self.depth_scene_cache["valid"] = bool(self.depth_scene_cache["details"])

        c_rob = self.detector.c_rob
        assist_cfg = self.detector.latent_assist_cfg
        fused_objs: List[DetectedObject] = []
        for o in objs_out:
            ddet = self.latest_depth.get(o.track_id) or {}
            poly = batch.masks_px.get(o.track_id, [])
            mask_area_px = int(round(cv2.contourArea(np.asarray(poly, dtype=np.float32)))) if len(poly) >= 3 else 0
            d_h = ddet.get("height_cm")
            valid_depth = bool(ddet.get("valid_depth", d_h is not None))
            new_posture = o.posture
            base_h = o.height_cm
            if valid_depth and o.material == "plastic" and o.posture != "inverted":
                lat_res = (batch.latent_results or {}).get(o.track_id)
                probs_pos = getattr(lat_res, "probs_pos", None) if lat_res is not None else None
                r0_cam = math.hypot(o.x_cm - float(c_rob[0]), o.y_cm - float(c_rob[1]))
                near_guard = r0_cam < float(assist_cfg.get("near_standing_guard_r_cm", 11.0)) and (
                    o.length_cm / max(o.width_cm, 0.1)
                ) <= float(assist_cfg.get("near_standing_guard_max_aspect", 1.25))
                _, fused_pos = fuse_cylinder_posture_log_odds(
                    o.width_cm,
                    r0_cam,
                    o.length_cm / max(o.width_cm, 0.1),
                    depth_height_cm=d_h,
                    depth_valid=True,
                    probs_pos=probs_pos,
                )
                if fused_pos == "lying" and o.posture == "standing" and not near_guard:
                    new_posture = "lying"
                    base_h = min(6.6, max(3.2, float(o.width_cm) * 0.92))
                elif fused_pos == "standing" and o.posture == "lying":
                    new_posture = "standing"
                    base_h = YAKULT_STANDING_HEIGHT_CM if o.width_cm <= YAKULT_MAX_WIDTH_CM else CUP_UPRIGHT_HEIGHT_CM

            fh = (
                round(min(16.0, max(0.8, float(d_h))), 2)
                if (valid_depth and o.material == "other" and d_h is not None)
                else fuse_height_cm(
                    base_h,
                    d_h if valid_depth else None,
                    material=o.material,
                    posture=new_posture,
                    mask_area_px=mask_area_px,
                )
            )
            new_x, new_y, new_w, new_l, new_yaw = o.x_cm, o.y_cm, o.width_cm, o.length_cm, o.grasp_yaw_deg
            u_min_v: Optional[Tuple[float, float]] = None
            u_maj_v: Optional[Tuple[float, float]] = None
            rob_for_center: Optional[np.ndarray] = None
            if valid_depth and len(poly) >= 3 and (new_posture != o.posture or abs(fh - o.height_cm) >= 0.4):
                is_up_cup = o.material == "plastic" and new_posture in ("standing", "upright") and o.width_cm >= CUP_UPRIGHT_MIN_WIDTH_CM
                pz = round(fh * (CUP_UPRIGHT_PROJ_PLANE_RATIO if is_up_cup else 0.5), 2)
                rob_re = self.detector.pixel_to_robot_plane(np.asarray(poly, dtype=float), z_cm=pz)
                if len(rob_re) >= 3 and np.all(np.isfinite(rob_re)):
                    rx, ry, rw, rl, u_maj_v, u_min_v, ryaw = _rect_geometry(rob_re)
                    new_x, new_y, new_w, new_l, new_yaw = round(rx, 2), round(ry, 2), round(rw, 2), round(rl, 2), ryaw
                    rob_for_center = rob_re
                    batch.footprints_cm[o.track_id] = [[round(float(x), 2), round(float(y), 2)] for x, y in rob_re]
            if valid_depth and o.material in ("paper", "other") and fh >= 3.5:
                if u_min_v is None or u_maj_v is None:
                    rad = math.radians(new_yaw)
                    u_min_v = (math.cos(rad), math.sin(rad))
                    u_maj_v = (-math.sin(rad), math.cos(rad))
                new_x, new_y, new_w, new_l = correct_box_sidewall_geometry(
                    new_x, new_y, new_w, new_l, u_min_v, u_maj_v, fh, c_rob
                )
            if rob_for_center is not None:
                (cx_c, cy_c), _ = _choose_grasp_center(o.material, rob_for_center, (new_x, new_y))
                new_x, new_y = round(cx_c, 2), round(cy_c, 2)
            fused_obj = replace(
                o,
                x_cm=new_x,
                y_cm=new_y,
                width_cm=new_w,
                length_cm=new_l,
                height_cm=fh,
                posture=new_posture,
                grasp_yaw_deg=new_yaw,
            )
            fused_objs.append(fused_obj)
            if fused_obj.material == "plastic" and (
                fused_obj.posture != o.posture or abs(fused_obj.height_cm - o.height_cm) >= 0.4
            ):
                cup_new = analyze_cup_observation(
                    fused_obj,
                    batch.footprints_cm.get(o.track_id),
                    crop_bgr=batch.crops_bgr.get(o.track_id),
                )
                if cup_new is not None:
                    batch.cup_observations[o.track_id] = cup_new
                else:
                    batch.cup_observations.pop(o.track_id, None)
        if self.latest_batch is batch:
            self.latest_batch = replace(batch, objects=list(fused_objs))
        return fused_objs

    def __call__(self) -> List[DetectedObject]:
        cached_frame, _cached_batch = self.stationary_cache.consume_if_fresh(
            self.occupied_sheets,
            state_judge_enabled=self.detector.state_judge_enabled,
        )
        if cached_frame is not None:
            if self.park_gate is not None:
                self.park_gate.require_park(self._deadline)
            frame, batch = self._stable_detect(cached_frame)
        else:
            time.sleep(0.35)
            frame, batch = self._stable_detect(self._grab_parked_frame())
        self.latest_batch = batch
        self.latest_frame = frame
        self.vision_calls += 1
        shifts = _grasp_center_shift_records(batch)
        if shifts:
            self.grasp_center_shift_log.append({"vision_call": self.vision_calls, "shifts": shifts})
        self._record_latent_shadow(batch)
        self.latest_depth.clear()
        objs_out = self._apply_depth_fusion(frame, batch)
        if self.park_gate is not None:
            self.latest_batch, self.park_hidden_tracks, self.park_frozen_tracks = self.park_gate.update_map(
                self.latest_batch or batch, objs_out,
            )
            objs_out = self.latest_batch.objects
        if self.vlm_cache:
            prune_vlm_cache(self.vlm_cache, objs_out, batch.crops_bgr)
        try:
            if (decisions := self.decision_log.active()) is not None:
                decisions.policy(STATIONARY, "재사용" if cached_frame is not None else "새 촬영", scan_index=self.vision_calls)
                decisions.vision_evidence({
                    "raw_materials": {
                        str(track): {"material": mat, "confidence": float(conf)}
                        for track, (mat, conf) in (batch.raw_material_evidence or {}).items()
                    },
                    "latent": {
                        str(track): {
                            "material": getattr(latent, "material", None),
                            "posture": getattr(latent, "posture", None),
                            "is_ood": getattr(latent, "is_ood", None),
                            "is_bg_fp": getattr(latent, "is_bg_fp", None),
                        }
                        for track, latent in (batch.latent_results or {}).items()
                    },
                    "latent_notes": list(batch.latent_notes or ()),
                    "sheet_filter_notes": list(batch.sheet_filter_notes or ()),
                })
        except Exception as exc:  # noqa: BROAD_EXCEPT_OK 보고용 기록 실패가 인식 결과를 막지 않게 한다.
            print(f"[경고] 판 결정 기록 실패(인식 증거): {exc}", flush=True)
        self._write_state(
            {
                "phase": "detect",
                "profile": self.profile,
                "max_picks": self.max_picks,
                "occupied_sheets": sorted(self.occupied_sheets),
                "detected_count": len(objs_out),
                "map_frozen_tracks": sorted(self.park_frozen_tracks),
                "arm_hidden_tracks": sorted(self.park_hidden_tracks),
                "candidates": [
                    {
                        "track_id": o.track_id,
                        "material": o.material,
                        "confidence": o.confidence,
                        "x_cm": o.x_cm,
                        "y_cm": o.y_cm,
                        "map_frozen": o.track_id in self.park_frozen_tracks,
                        "map_frozen_reason": self.park_frozen_tracks.get(o.track_id),
                    }
                    for o in objs_out
                ],
                "grasp_center_shifts": shifts,
            }
        )
        _write_vision_snapshot(frame, self.latest_batch or batch, objs_out, str(getattr(self.detector, "name", "")))
        return objs_out

    def crop_for(self, obj: DetectedObject) -> np.ndarray | None:
        context = self.vlm_context_for(obj)
        if context is None:
            return None
        visual = context.visual
        return make_two_panel_crop(np.asarray(visual.crop_bgr), visual.mask_in_crop)

    def vlm_context_for(self, obj: DetectedObject) -> RoundVLMInputs | None:
        batch = self.latest_batch
        if batch is None or (crop := batch.crops_bgr.get(obj.track_id)) is None or not crop.size:
            return None
        box = batch.boxes_px.get(obj.track_id)
        polygon = batch.masks_px.get(obj.track_id)
        mask = None
        if box is not None and polygon is not None and len(polygon) >= 3 and np.isfinite(polygon).all():
            mask = np.zeros(crop.shape[:2], np.uint8)
            poly = np.rint(np.asarray(polygon) - np.asarray(box[:2])).astype(np.int32)
            cv2.fillPoly(mask, [poly], 1)
        raw_material, raw_conf = batch.raw_material_evidence.get(obj.track_id, (obj.material, obj.confidence))
        dims = (obj.width_cm, obj.length_cm, obj.height_cm)
        valid_dims = all(math.isfinite(v) and v > 0 for v in dims)
        hint = f"{dims[0]:.1f}x{dims[1]:.1f}x{dims[2]:.1f}cm, " if valid_dims else ""
        hint += f"posture={obj.posture}"
        visual = VisualInputs(crop, self.latest_frame, box, mask, dims if valid_dims else None)
        peek = self.peek_wrist
        return RoundVLMInputs(visual, raw_material, raw_conf, batch.latent_results.get(obj.track_id),
                              hint=hint, wrist_view=(lambda: peek(obj)) if peek is not None else None,
                              latent_demoted=isinstance(batch, HybridDetectionBatch)
                              and obj.track_id in batch.latent_demoted_ids)

    def footprint_for(self, obj: DetectedObject):
        return self.latest_batch.footprints_cm.get(obj.track_id) if self.latest_batch is not None else None

    def publish_active_plan(self, summary: Dict[str, Any]) -> None:
        """실행 직전 확정 계획을 live_run_state에 쓴다(phase=executing, 대시보드 '확정 계획' 표시, D5)."""
        self._write_state(
            {
                "phase": "executing",
                "profile": self.profile,
                "active_track_id": summary.get("track_id"),
                "active_material": summary.get("material"),
                "strategy": summary.get("strategy"),
                "active_plan": summary,
                "occupied_sheets": sorted(self.occupied_sheets),
            }
        )

    def rim_hint_for(self, obj: DetectedObject):
        if self.latest_batch is not None:
            hints = getattr(self.latest_batch, "rim_hints_cm", None) or {}
            if obj.track_id in hints:
                return hints[obj.track_id]
        # 깊이 상세의 림 좌표는 valid_depth일 때만 쓴다(perception.geometry.RimPatchGate)
        return RimPatchGate.hint(self.latest_depth.get(obj.track_id))

    def cup_obs_for(self, obj: DetectedObject):
        return _cup_observation_for(self.latest_batch, obj) if self.latest_batch is not None else None

    @staticmethod
    def pre_insert_check(_plan: PickPlan, frames) -> tuple[bool, str]:
        _, wrist_bytes = frames
        if wrist_bytes:
            w_img = cv2.imdecode(np.frombuffer(wrist_bytes, np.uint8), cv2.IMREAD_COLOR)
            if w_img is None or w_img.size == 0 or float(w_img.std()) < WRIST_BLANK_STD_MIN:
                return False, "wrist_blank"
        return True, "ok"

    def carry_check(self, plan: PickPlan, above_q: tuple[float, ...], actual_j6: float) -> tuple[bool, str]:
        gx, gy = float(plan.target.x_cm), float(plan.target.y_cm)
        if not is_spot_visible(above_q, (gx, gy), radius_cm=3.0):
            return True, "occluded_skip"
        prior_same_xy = _prior_same_xy_for(self.latest_batch, plan.target)
        time.sleep(0.20)
        c_frame = self.detector.grab_frame(self.cam_url)
        c_batch = self._detect_once(
            c_frame,
            occupied_set=self.occupied_sheets,
            use_state_judge=False,
            fast_only_override=True,
        )
        same_mat = [o for o in c_batch.objects if o.material in (plan.target.material, "other")]
        if any(math.hypot(o.x_cm - gx, o.y_cm - gy) <= CARRY_ORIGIN_STILL_RADIUS_CM for o in same_mat):
            return False, "empty_close"
        tx, ty = float(plan.drop.target_xy_cm[0]), float(plan.drop.target_xy_cm[1])
        for o in [ob for ob in c_batch.objects if ob.material == plan.target.material]:
            if any(math.hypot(o.x_cm - px, o.y_cm - py) <= 2.2 for px, py in prior_same_xy):
                continue
            if (
                CARRY_CUP_PUSHED_MIN_CM < math.hypot(o.x_cm - gx, o.y_cm - gy) <= CARRY_CUP_PUSHED_MAX_CM
                and math.hypot(o.x_cm - tx, o.y_cm - ty) > 4.5
            ):
                return False, "cup_pushed"
        return True, f"origin_cleared_j6_{actual_j6:.1f}"

    def release_check(self, plan: PickPlan, q: tuple[float, ...]) -> tuple[bool, str]:
        """누운 컵 림 놓기 뒤(빼기·수직 후퇴 자세) 컵이 목표 색종이 위에 보이는지. 목표가 팔에 가리면 판단 생략(통과)."""
        tx, ty = float(plan.drop.target_xy_cm[0]), float(plan.drop.target_xy_cm[1])
        if not is_spot_visible(q, (tx, ty), radius_cm=4.0):
            return True, "occluded_skip"
        self.stationary_cache.invalidate()
        time.sleep(0.25)
        r_frame = self.detector.grab_frame(self.cam_url)
        r_batch = self._detect_once(
            r_frame,
            occupied_set=set(self.occupied_sheets) - {plan.target.material},
            use_state_judge=False,
            fast_only_override=True,
        )
        near = [
            o for o in r_batch.objects
            if o.material in (plan.target.material, "other") and math.hypot(o.x_cm - tx, o.y_cm - ty) <= 4.5
        ]
        if near:
            return True, f"placed({near[0].x_cm:.1f},{near[0].y_cm:.1f})"
        return False, "not_on_sheet"

    def after_pick_check(self, plan: PickPlan) -> bool:
        verified = False
        reason = "unverified"
        self.last_verify_cleared = False
        self.stationary_cache.invalidate()
        v_frame = None
        v_batch = None
        detect_occupied = set(self.occupied_sheets) | {plan.target.material}
        try:
            time.sleep(0.25)
            v_frame = self._grab_parked_frame()
            v_batch = self._detect_once(
                v_frame,
                occupied_set=detect_occupied,
                use_state_judge=False,
                fast_only_override=True,
            )
            if self.park_gate is not None:
                prior = self.latest_batch or v_batch
                if self.park_gate.hidden_tracks(prior, (plan.target,)):
                    v_batch = None
                    raise ParkedObservationError("원래 자리가 대기 자세에서도 팔에 가림")
            verified, reason = _evaluate_after_pick(v_batch, plan, self.latest_batch)
            if not _origin_still_present(v_batch, plan.target, self.latest_batch):
                # 원래 자리의 옛 객체를 남기지 않고 실제 재관측된 지도(재질 재분류 포함)로 교체한다.
                if self.park_gate is not None:
                    self.latest_batch, self.park_hidden_tracks, self.park_frozen_tracks = self.park_gate.update_map(
                        v_batch, v_batch.objects,
                    )
                else:
                    self.latest_batch = v_batch
                self.latest_frame = v_frame
        except Exception as exc:
            reason = f"verify_err:{exc}"

        # 2026-12-12 Task1 6물체 실기: 과자 봉지가 실제로는 색종이에 놓였는데 실패로 기록됐고 사유가 로그에 없어 원인을 못 봤다.
        logging.getLogger("dofbot_hybrid.run_real_round").info(
            "도착 검증 %s#%s: %s (%s)", plan.target.material, plan.target.track_id, "성공" if verified else "실패", reason)
        # 치워져서 성공한 경우 색종이는 실제로 비어 있으므로 점유로 표시하지 않는다(같은 재질 두 번째 물체를 그대로 놓음).
        self.last_verify_cleared = bool(verified and reason.startswith(CLEARED_REASON_PREFIX))
        if verified and not self.last_verify_cleared:
            self.occupied_sheets.add(plan.target.material)
        if v_frame is not None and v_batch is not None:
            cache_batch = v_batch if detect_occupied == self.occupied_sheets else None
            self.stationary_cache.store(v_frame, cache_batch, set(self.occupied_sheets))
        self._write_state(
            {
                "phase": "placed" if verified else "missed",
                "profile": self.profile,
                "active_track_id": plan.target.track_id,
                "active_material": plan.target.material,
                "strategy": plan.strategy_primitive,
                "verified": verified,
                "verify_reason": reason,
                "target_xy_cm": [plan.grasp_tip_cm[0], plan.grasp_tip_cm[1]],
                "drop_xy_cm": [plan.drop.target_xy_cm[0], plan.drop.target_xy_cm[1]],
                "occupied_sheets": sorted(self.occupied_sheets),
            }
        )
        if (decisions := self.decision_log.active()) is not None:
            decisions.verified(verified, reason)
            decisions.policy(ARRIVAL, "통과" if verified else "실패", reason)
        return verified

    def save_final_overlay(self, out_path: Path) -> None:
        try:
            time.sleep(0.4)
            final_frame = self._grab_parked_frame()
            final_batch = self._detect_once(final_frame, occupied_set=self.occupied_sheets)
            self.detector.save_debug_overlay(final_frame, final_batch, out_path)
        except Exception:
            pass


def _build_bridge(args: argparse.Namespace, qwen_judge: Any = None) -> VisionBridge:
    """재질 브리지를 만든다. `--object-card`가 없으면 기존 생성 경로와 같고 가중치는 로드하지 않는다.

    생성 백엔드는 `configs/vision.json`의 `vlm_backend`(qwen25_3b|qwen3_mlx_8b)를 `build_vlm_classifier`가 고른다.
    """
    vision_cfg = load_json_config("vision.json")
    use_siglip2 = bool(args.test2) and (
        bool(getattr(args, "test2_siglip2", False))
        or bool((vision_cfg.get("siglip2_judge") or {}).get("enabled", False))
    )
    bridge = VisionBridge(
        vlm_conf_threshold=TEST2_FORCE_VLM_THRESHOLD if _test2_force(args) else None,
        vlm_policy=args.object_card,
        vlm_backend="siglip2_cascade" if use_siglip2 else None,
        clip_model=getattr(args, "clip_model", None) if use_siglip2 else None,
    )
    # 상태 판정기(3B)와 가중치 공유는 재질 백엔드도 3B일 때만 한다. 8B는 별도 MLX 작업자 프로세스라 공유할 것이 없다.
    shares_3b = (not use_siglip2) and vision_cfg["vlm_backend"] == "qwen25_3b"
    if qwen_judge is not None and shares_3b and (args.test2 or bridge.vlm_classifier is not None):
        if bridge.vlm_classifier is None:
            bridge.vlm_classifier = QwenMaterialClassifier(qwen_judge.model_path)
        qwen_judge.share_backend_with(bridge.vlm_classifier)
    qwen = bridge.vlm_classifier
    if args.object_card is not None and getattr(qwen, "judge_id", "qwen25_3b" if isinstance(qwen, QwenMaterialClassifier) else None) == "qwen25_3b":
        # 상태 판정기와 백엔드를 공유한 Qwen을 그대로 감싸 모델을 한 번만 적재한다.
        bridge.vlm_classifier = build_vlm_classifier(args.object_card, qwen.model_path, qwen=qwen)
    vlm_prompt = getattr(args, "vlm_prompt", None)
    if vlm_prompt is not None:
        from dofbot_hybrid.qwen3_mlx_classifier import PROMPTS, Qwen3MLXClassifier

        if bridge.vlm_classifier is None:
            bridge.ensure_vlm_classifier()
        classifier = bridge.vlm_classifier
        if getattr(classifier, "judge_id", "qwen3_mlx_8b" if isinstance(classifier, Qwen3MLXClassifier) else None) == "qwen3_mlx_8b":
            ans_fmt = "json" if vlm_prompt == "OPEN_WORLD_JSON_PROMPT" else "material"
            new_settings = replace(classifier.settings, prompt_name=vlm_prompt)
            new_profile = replace(classifier.profile, prompt=PROMPTS[vlm_prompt], answer_format=ans_fmt)
            classifier.settings = new_settings
            classifier.profile = new_profile
    return bridge


def _connect_peek(orch: OracleOrchestrator, session: LiveVisionSession, camera: HardwareClient) -> None:
    settings = orch.settings
    controller = ActivePeekController(orch.arm, lambda: camera.get_frame_jpeg(settings.camera_wrist))
    logger = logging.getLogger("dofbot_hybrid.run_real_round")

    def peek(obj: DetectedObject) -> np.ndarray | None:
        if session.latest_batch is None or session._deadline is None or orch.stop_event.is_set():
            return None
        obstacles = tuple(object_obstacle(o, settings) for o in session.latest_batch.objects)

        def approve(start: Sequence[float], goal: Sequence[float]) -> int | None:
            if orch.stop_event.is_set() or not check_segment(start, goal, obstacles, profile=settings.profile).ok:
                return None
            return move_ms(start, goal, settings)

        # 이동·복귀·두 프레임 요청에 쓸 여유가 없으면 기존 탑뷰 판정을 사용한다.
        guard_s = max(8.0, orch.endgame_min_remaining_s or 0.0)
        if session._deadline - time.monotonic() < guard_s:
            return None
        try:
            view = controller.capture(obj, approve_segment=approve, high_obstacle=obj.height_cm > 5.5)
            if view is None:
                logger.info("손목 확인 탑뷰 폴백 track_id=%d", obj.track_id)
            return view
        except Exception as exc:  # 하드웨어 경계에서 시작 자세가 확실하지 않으면 다음 집기를 금지한다.
            orch.stop_event.set()
            logger.warning("손목 확인 이동 중단 track_id=%d reason=%s", obj.track_id, exc)
            raise

    session.peek_wrist = peek


def _attach_pick_cache_invalidation(orch: OracleOrchestrator, cache: dict[VLMCacheKey, VLMResult]) -> None:
    execute = orch.execute

    @functools.wraps(execute)
    def wrapped(plan: PickPlan, start: Sequence[float], round_deadline: float | None = None):
        try:
            return execute(plan, start, round_deadline=round_deadline)
        finally:
            # 실패·재배치·성공 모두 원래 자리와 목적지의 정체성이 바뀔 수 있다.
            invalidate_vlm_cache(cache, plan.target)
            invalidate_vlm_cache(cache, tuple(plan.grasp_tip_cm[:2]))
            invalidate_vlm_cache(cache, plan.drop.target_xy_cm)

    orch.execute = wrapped


def _run_real_round(decisions: RoundDecisionLog) -> int:
    args = _parse_args()
    _configure_logging()
    decisions.round_meta.update(
        n_objects=args.n_objects, max_picks=args.max_picks, backend=args.proposal_backend, profile=args.profile,
        live_run_state=str(LIVE_RUN_STATE_PATH), after_image=str(args.after_image),
    )

    if not args.approved:
        raise SystemExit("오류: 실기 팔 구동을 위해서는 --approved 플래그가 필요합니다.")

    st = load_orchestrator_settings(profile=args.profile, n_objects=args.n_objects)
    st = replace(st, test2_carton_grasp=bool(args.test2))
    if args.proposal_backend == "yolo_clip" and bool(
            (load_json_config("vision.json").get("yolo_clip_detector_judgment_final") or {}).get("enabled", False)):
        # Test2: 재질은 검출기 안의 CLIP 판정이 최종. 선택 단계의 두 번째 CLIP 재판정(중복 호출·덮어쓰기)을 끈다.
        st = replace(st, select_material_rejudge=False)
    decisions.round_meta["time_limit_s"] = st.time_limit_s
    print(json.dumps({"n_objects": args.n_objects, "time_limit_s": st.time_limit_s, "max_picks": args.max_picks},
                     ensure_ascii=False), flush=True)

    qwen_judge = None
    if args.enable_qwen_filter:
        from dofbot_hybrid.qwen_state_judge import DEFAULT_MODEL_DIR, get_state_judge

        if DEFAULT_MODEL_DIR.is_dir():
            qwen_judge = get_state_judge(DEFAULT_MODEL_DIR)
            qwen_judge.load()

    uses_vlm = bool(args.enable_active_peek or args.object_card is not None or args.test2)
    bridge = _build_bridge(args, qwen_judge)
    vlm_backend = None
    if uses_vlm:
        # 팔을 움직이기 전에 Qwen 콜드 로드(약 3.6s)와 가중치·MPS 오류를 드러낸다.
        t_load = time.perf_counter()
        bridge.ensure_vlm_classifier().load()  # type: ignore[attr-defined]
        vlm_backend = bridge.vlm_backend or load_json_config("vision.json")["vlm_backend"]
        print(json.dumps({"vlm_policy": bridge.vlm_policy,
                          "vlm_backend": vlm_backend,
                          "vlm_preload_ms": round((time.perf_counter() - t_load) * 1000, 1)},
                         ensure_ascii=False), flush=True)
    classifier = bridge.vlm_classifier if uses_vlm else None
    decisions.round_meta["policy_settings"] = {
        "vlm_policy": bridge.vlm_policy if uses_vlm else None,
        "vlm_backend": vlm_backend,
        "judge_id": getattr(classifier, "judge_id", None),
        "supports_token_scores": bool(getattr(classifier, "supports_token_scores", False)),
        "vlm_other_policy": args.vlm_other_policy,
        "test2_policy": args.test2_policy,
        "test2_carton_grasp": st.test2_carton_grasp,
        "active_peek_requested": bool(args.enable_active_peek),
        "allow_reposition": bool(args.allow_reposition),
        "allow_rim_pinch": bool(args.allow_rim_pinch),
        "profile_fallbacks": list(st.profile_fallbacks),
        "regrasp_max_attempts": st.regrasp_max_attempts,
        "regrasp_object_time_budget_s": st.regrasp_object_time_budget_s,
    }

    def _build_qwen_sheet_filter():
        """사전 로드된 Qwen 상태 판정기 콜백을 생성한다(미지정 시 지연 콜드로드 방지 위해 비활성)."""
        if qwen_judge is None:
            return None

        def _judge_cb(crop_bgr, _mat: str) -> str:
            return qwen_judge.judge_crop(crop_bgr, hint="near_sheet=check").state

        return _judge_cb

    # 잠재 분류기 및 장면 검출기: 팔을 움직이기 전에 로드·예열한다.
    effective_latent_mode = _effective_latent_mode(args)
    latent_clf, latent_info = _build_latent(effective_latent_mode)
    latent_info["configured_latent_mode"] = args.latent
    latent_info["effective_latent_mode"] = effective_latent_mode
    latent_info["latent_connected"] = latent_clf is not None and effective_latent_mode != "off"
    decisions.round_meta.update(latent_mode=effective_latent_mode, latent_connected=latent_info["latent_connected"])
    decisions.policy(LATENT, effective_latent_mode, configured_mode=args.latent, connected=latent_info["latent_connected"])
    decisions.policy(BACKEND, args.proposal_backend, fast_requested=bool(args.open_world_fast))
    if effective_latent_mode != args.latent:
        latent_info["latent_mode_warning"] = "hybrid/open_world 기본 동작으로 shadow → assist 승격. --respect-vision-latent로 설정 유지 가능"
    print(json.dumps(latent_info, ensure_ascii=False), flush=True)
    t_det = time.perf_counter()
    detector = DetectorFactory.create(
        args.proposal_backend,
        latent_classifier=latent_clf,
        latent_mode=effective_latent_mode,
        state_judge=_build_qwen_sheet_filter(),
        fast_only=bool(args.open_world_fast),
    )
    if args.proposal_backend in ("open_world", "hybrid", "yolo_clip"):
        print(
            json.dumps(
                {
                    "proposal_backend": args.proposal_backend,
                    "open_world_fast": bool(args.open_world_fast),
                    "open_world_init_ms": round((time.perf_counter() - t_det) * 1000, 1),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    # Test2 SAM3 잔여 제안기 등: 판 타이머·팔 이동 전에 올리고 1회 예열한다(없으면 건너뜀).
    det_warm = getattr(detector, "warmup", None)
    if callable(det_warm):
        try:
            print(json.dumps({"detector_warmup": det_warm()}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"detector_warmup_warning": str(exc)}, ensure_ascii=False), flush=True)
    vision_session = LiveVisionSession(
        detector,
        cam_url=args.cam_url,
        profile=args.profile,
        max_picks=args.max_picks,
        use_depth=bool(args.use_depth),
    )
    vision_session.decision_log = decisions
    drift_mode = args.camera_drift or load_json_config("camera_drift.json")["mode"]
    park_state_client = HardwareClient(robot_base_url=args.robot_url, dry_run=False, timeout_s=0.8)

    def _read_park_arm() -> tuple[Sequence[float | None] | None, bool]:
        state = park_state_client.get_robot_state()
        actual = state.get("actual_deg")
        unavailable = any(state.get(key) for key in ("busy", "dry_run", "stop_reason", "active_attempt", "stalled_axes",
                                                     "torque_released", "i2c_fault")) or state.get("torque_state") in ("off", "unknown")
        return (actual[:6] if isinstance(actual, list) else None), unavailable

    if drift_mode != "off":
        vision_session.camera_drift = DetectorDriftSession(detector, args.cam_url, mode=drift_mode)
        vision_session.read_drift_arm = _read_park_arm
    get_projector = getattr(detector, "drift_projector", None)
    park_projector = (vision_session.camera_drift.checkpoint.projector if vision_session.camera_drift is not None else
                      get_projector() if callable(get_projector) else VirtualNadirProjector())
    vision_session.park_gate = ParkedObservationGate(_read_park_arm, st.park_pose_deg, RobotArmMasker(park_projector))

    speed_cli = HardwareClient(robot_base_url=args.robot_url, dry_run=False, timeout_s=5.0)
    prev_stage_policy = "risk"
    try:
        prev_st = speed_cli.get_robot_state()
        prev_pol = (prev_st.get("speed_config") or {}).get("stage_policy")
        if prev_pol in ("off", "risk", "all", "light"):
            prev_stage_policy = str(prev_pol)
    except Exception:
        pass

    speed_changed = False
    result = None
    if args.stage_policy != "keep":
        try:
            speed_cli.set_speed_config(stage_policy=args.stage_policy, note="run_real_round")
            speed_changed = True
        except Exception as exc:
            print(json.dumps({"speed_config_warning": str(exc)}, ensure_ascii=False), flush=True)

    pre_park_ok = False
    post_park_res: Dict[str, Any] = {"ok": True, "status": "skipped"}
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        try:
            pre_park_res = _safe_return_to_park(args.robot_url, st)
            if not pre_park_res.get("ok"):
                decisions.round_meta.update(stop_reason="park_failed", status="aborted")
                decisions.failure(RECOVERY, str(pre_park_res.get("reason") or "park_failed"))
                print(json.dumps({"stop_reason": "park_failed", "park_status": pre_park_res}, ensure_ascii=False), flush=True)
                return 2
            pre_park_ok = True
            drift_error = vision_session.check_park_camera()
            if drift_error:
                decisions.round_meta.update(stop_reason=drift_error, status="aborted")
                decisions.failure(BACKEND, drift_error)
                print(json.dumps({"stop_reason": drift_error, "camera_drift": vision_session.camera_drift_log},
                                 ensure_ascii=False), flush=True)
                return 2
            strategy_overrides = load_external_strategies(args.strategy_json)
            _write_run_state(
                {
                    "phase": "starting",
                    "profile": args.profile,
                    "max_picks": args.max_picks,
                    "stage_policy": args.stage_policy,
                    "allow_rim_pinch": bool(args.allow_rim_pinch),
                    "latent_mode": effective_latent_mode,
                    "latent_connected": latent_info["latent_connected"],
                    "occupied_sheets": [],
                }
            )

            recorder = EpisodeRecorder(out_dir=args.out, fps=st.record_fps)

            orch: OracleOrchestrator = build_hardware_orchestrator(
                Path("/dev/null"),
                approved=True,
                robot_base_url=args.robot_url,
                cam_base_url=args.cam_url,
                recorder=recorder,
                settings=_orchestrator_settings(args, st),
            )
            orch.decision_log = decisions
            policies = decisions.round_meta["policy_settings"]
            if isinstance(policies, dict):
                policies.update(endgame_min_remaining_s=orch.endgame_min_remaining_s,
                                vlm_conf_threshold=orch.settings.vlm_conf_threshold)

            def _on_stop_sig(_signum: int, _frame: Any) -> None:
                orch.stop_event.set()

            signal.signal(signal.SIGINT, _on_stop_sig)
            signal.signal(signal.SIGTERM, _on_stop_sig)
            _attach_arm_move_invalidation(orch.arm, vision_session.invalidate_caches)
            orch.vision = vision_session
            orch.bridge = bridge if uses_vlm else None
            orch.crop_fn = vision_session.crop_for
            orch.footprint_fn = vision_session.footprint_for
            orch.rim_hint_fn = vision_session.rim_hint_for
            orch.cup_obs_fn = vision_session.cup_obs_for
            orch.pre_insert_check_fn = vision_session.pre_insert_check
            orch.test_lift_check_fn = None
            # 운반 중의 가려진 프레임은 판단에 쓰지 않는다. 놓기·후퇴 뒤 대기 자세에서 검증한다.
            orch.carry_check_fn = None
            orch.release_check_fn = vision_session.release_check
            orch.active_plan_hook = vision_session.publish_active_plan
            orch.allow_rim_pinch = bool(args.allow_rim_pinch)
            orch.allow_reposition = bool(args.allow_reposition)
            orch.vlm_other_policy = str(args.vlm_other_policy)
            orch.strategy_overrides = strategy_overrides
            orch.success_fn = vision_session.after_pick_check
            orch.vlm_cache = vision_session.vlm_cache
            _attach_pick_cache_invalidation(orch, vision_session.vlm_cache)
            if args.enable_active_peek:
                if getattr(bridge.vlm_classifier, "supports_wrist_views",
                           isinstance(bridge.vlm_classifier, TwoStageMaterialClassifier)):
                    camera = HardwareClient(cam_base_url=args.cam_url, dry_run=False, timeout_s=0.8)
                    _connect_peek(orch, vision_session, camera)
                else:
                    logging.getLogger("dofbot_hybrid.run_real_round").warning(
                        "현재 VLM 정책은 손목 JSON 판정을 지원하지 않아 탑뷰를 유지합니다")
            raw_mats = getattr(args, "materials", None)
            allowed_mats = {m.strip().lower() for m in str(raw_mats or "").split(",") if m.strip()}
            orig_rc = orch._round_candidates
            target_xy = _parse_target_xy(getattr(args, "target_xy", None))

            def _parked_candidates(scene_seq: Sequence[DetectedObject], mem_obj: Any) -> Tuple[List[DetectedObject], List[DetectedObject]]:
                # 제 재질 색종이 위(분류 완료)나 가린 객체는 집기 대상에서만 제외한다. 계획에 넘기는 충돌 지도는 원본 그대로다.
                # 다른 재질 색종이 위의 물체는 남긴다(stage_select 우선 회수). 2026-12-11 실기: 재배치 밀기로
                # 비닐 색종이에 걸친 플라스틱이 "남은 대상 없음"으로 빠졌다.
                visible = [obj for obj in scene_seq if obj.track_id not in vision_session.park_hidden_tracks
                           and on_sheet(obj, orch.settings) != obj.material]
                all_c, cur_c = orig_rc(visible, mem_obj)
                if target_xy is not None:
                    picked = _nearest_target(all_c, target_xy, float(args.target_radius))
                    return picked, picked
                if not allowed_mats:
                    return all_c, cur_c
                f_all = [c for c in all_c if c.material in allowed_mats]
                f_cur = [c for c in cur_c if c.material in allowed_mats] or f_all
                return f_all, f_cur

            orch._round_candidates = _parked_candidates  # type: ignore[method-assign]

            result = orch.run_round(max_picks=args.max_picks)
        finally:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)
            if speed_changed and args.stage_policy != prev_stage_policy:
                try:
                    speed_cli.set_speed_config(stage_policy=prev_stage_policy, note="restore_after_round")
                except Exception:
                    pass
            if pre_park_ok:
                cur_obs = (
                    tuple(object_obstacle(o, st) for o in vision_session.latest_batch.objects)
                    if vision_session.latest_batch is not None
                    else ()
                )
                post_park_res = _safe_return_to_park(args.robot_url, st, obstacles=cur_obs)
                if post_park_res.get("status") == "parked":
                    vision_session.check_park_camera()
                if not post_park_res.get("ok"):
                    decisions.failure(RECOVERY, str(post_park_res.get("reason") or "park_failed"))
            # MLX 작업자(8B)처럼 별도 프로세스를 띄운 판정기는 여기서 정리한다(close가 없는 3B는 해당 없음).
            _close_vlm = getattr(bridge.vlm_classifier, "close", None)
            if callable(_close_vlm):
                try:
                    _close_vlm()
                except Exception:
                    pass
            _write_run_state(
                {
                    "phase": "done" if result is not None else "aborted",
                    "profile": args.profile,
                    "stop_reason": result.stop_reason if result is not None else "aborted",
                    "elapsed_s": result.elapsed_s if result is not None else 0.0,
                    "n_success": result.n_success if result is not None else 0,
                    "occupied_sheets": sorted(vision_session.occupied_sheets),
                    "post_park_status": post_park_res,
                }
            )

        # 종료 후 최종 리본 카메라 스냅샷 저장 (상주 워커 close 전에 실행해 콜드 재기동 방지)
        vision_session.save_final_overlay(args.after_image)
    finally:
        try:
            detector.close()
        except Exception:
            pass

    summary = {
        "stop_reason": result.stop_reason,
        "elapsed_s": result.elapsed_s,
        "n_success": result.n_success,
        "picks": [
            {
                "material": p.material,
                "track_id": p.track_id,
                "strategy_primitive": p.plan.strategy_primitive if p.plan else "",
                "motion_ok": p.motion_ok,
                "success": p.success,
                "failure_mode": p.failure_mode,
                "reason": p.reason,
                "frames": p.record.frames,
                "record_errors": p.record.errors,
                "episode_dir": p.record.episode_dir,
            }
            for p in result.picks
        ],
        "log": result.log,
        "grasp_center_shifts": vision_session.grasp_center_shift_log,
        "latent_shadow_log": vision_session.latent_shadow_log,
        "latent": latent_info,
        "camera_drift": vision_session.camera_drift_log,
        "proposal_backend": args.proposal_backend,
        "post_park_status": post_park_res,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    decisions.round_meta.update(status="done", post_park_status=post_park_res.get("status"))
    return 2 if not post_park_res.get("ok") or result.stop_reason.startswith("camera_drift:") else 0


def main() -> int:
    decisions = RoundDecisionLog()
    save = True
    try:
        code = _run_real_round(decisions)
        decisions.round_meta["exit_code"] = code
        return code
    except SystemExit as exc:
        save = exc.code not in (None, 0)
        if save:
            reason = str(exc.code)
            decisions.round_meta.update(status="aborted", stop_reason=reason)
            decisions.failure(None, reason)
        raise
    except KeyboardInterrupt:
        decisions.round_meta.update(status="aborted", stop_reason="외부 중단")
        raise
    except Exception as exc:  # noqa: BROAD_EXCEPT_OK 기존 예외를 가리지 않고 마감 자료만 남긴다.
        reason = f"{type(exc).__name__}: {exc}"
        decisions.round_meta.update(status="aborted", stop_reason=reason)
        decisions.failure(None, reason)
        raise
    finally:
        if save:
            decisions.write(ROUND_DECISIONS_PATH)


if __name__ == "__main__":
    raise SystemExit(main())

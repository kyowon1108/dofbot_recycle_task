"""Test2 경량 빠른 경로 장면 검출기 (`yolo_clip`: YOLO 1차 + YOLOE-26m-pf 잔여 제안, MoGe-2·SAM2·SelfCalDINO 생략).

설계 근거 (`experiments/20261210_test2_fastpath/REPORT.md`):
- 현행 `hybrid`(YOLO + Full OpenWorld[YOLOE + MoGe-2 + SAM2.1 + SelfCalDINO])는 프레임당 4.1~5.0초가 걸린다.
- 반면 `yolo` 단독은 ~0.28~0.43초로 빠르지만 Test2 처음 보는 물체(`ood11` 2/11, `novel30` 9/30)의 70~82%를 놓친다.
- `yolo_clip`은 MoGe-2·SAM2.1·SelfCalDINO를 아예 로드·실행하지 않고 YOLOE-26m-pf만 잔여 미지 물체 제안에 사용하며,
  1차 고신뢰 YOLO 물체와 겹치는 제안은 `latent` 추론 전에 사전 제거(pre-dedup)해 중복 지연을 없앤다.
- 잔여 미지 물체는 `material="other"`(또는 latent 이견 강등)로 넘겨 2단계 `siglip2_cascade` (`SigLIP2` / `OpenAI CLIP`)가
  ~19ms에 재질 확정 또는 공구 명시적 `other` 차단을 수행한다.
- 2026-12-10: `material_judge.enabled`면 검출기 안에서 YOLO 1차·YOLOE 잔여 모든 물체의 재질을 CLIP 판정기 하나로 정한다
  (`_judge_materials`, 근거 experiments/20261210_claude_clip_recheck/REPORT_openai_clip_only.md).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from ..config import load_json_config
from ..latent_fusion import latent_dispute_reason
from ..live_detector import (
    DetectionBatch,
    LiveRibbonDetector,
    _choose_grasp_center,
    _compute_footprint_overlaps,
    _rect_geometry,
    analyze_cup_observation,
    estimate_height_and_posture,
)
from ..oblique_observer import FitContext, ShapeVisibility, detected_height_posture, fit_mask_geometry
from ..oblique_shape import ObliqueShapeFitter, ShapeFit, load_oblique_view_config, oblique_mode_active
from ..vision_bridge import DetectedObject
from .task1_gate import kind_after_reroute
from .arm_masker import ArmMaskConfig, RobotArmMasker
from .base import SceneDetector
from .detectors import HybridDetectionBatch, YoloSceneDetector, _BATCH_ITEM_FIELDS, _KNOWN_MATERIALS, _pair_overlap_ratio
from .ghost_filter import GhostFilterConfig, ProposalGhostFilter
from .nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector
from .tuning import load_open_world_tuning, section
from .yoloe_sam_backend import RawYoloeMask, YoloePromptFreeProposer

LOGGER = logging.getLogger(__name__)

_MIN_WORKSPACE_Y_CM: float = 5.5
_WORKSPACE_ARC_MARGIN_CM: float = 2.0


@dataclass(frozen=True, slots=True)
class MaterialJudgeConfig:
    """`yolo_clip_fastpath.material_judge`: Test2 재질을 CLIP 판정기 하나로 정하는 단계 설정.

    기본값(enabled=False)은 판정 단계를 끈 이전 동작과 같다. 운영 값은 `configs/vision.json`에서 읽는다.
    """

    enabled: bool = False
    model: Optional[str] = None
    accept_confidence_min: float = 0.6
    low_confidence: float = 0.45
    other_keep_buckets: Tuple[str, ...] = ()
    small_noise_max_side_cm: float = 3.0
    small_noise_max_height_cm: float = 2.6
    task1_known_objects_enabled: bool = True
    task1_known_objects_keep: Tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class YoloClipConfig:
    """`configs/vision.json`의 `yolo_clip_fastpath` 블록 검증 설정."""

    enabled: bool = False
    primary_conf_min: float = 0.55
    residual_overlap_max: float = 0.30
    yoloe_conf: float = 0.08
    yoloe_iou: float = 0.55
    yoloe_imgsz: int = 640
    min_area_nadir_px: int = 200
    max_area_nadir_px: int = 26000
    unocc_sheet_iou_max: float = 0.62
    dedup_iou_max: float = 0.50
    sam3_fallback_min_giant_area_px: int = 12000
    material_judge: MaterialJudgeConfig = field(default_factory=MaterialJudgeConfig)


def load_material_judge_config(raw: Optional[Mapping[str, Any]]) -> MaterialJudgeConfig:
    """`material_judge` 블록을 검증해 읽는다. 블록이 없으면 꺼진 기본값을 돌려준다."""
    if not isinstance(raw, Mapping):
        return MaterialJudgeConfig()
    model = raw.get("model")
    for key in ("other_keep_buckets", "task1_known_objects_keep"):
        if not isinstance(raw.get(key) or [], (list, tuple)):
            raise ValueError(f"material_judge.{key}는 문자열 목록이어야 합니다: {raw.get(key)!r}")
    for key in ("enabled", "task1_known_objects_enabled"):
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"material_judge.{key}는 true/false여야 합니다: {raw[key]!r}")
    cfg = MaterialJudgeConfig(
        enabled=bool(raw.get("enabled", False)),
        model=None if model is None or not str(model).strip() else str(model).strip(),
        accept_confidence_min=float(raw.get("accept_confidence_min", 0.6)),
        low_confidence=float(raw.get("low_confidence", 0.45)),
        other_keep_buckets=tuple(str(b) for b in (raw.get("other_keep_buckets") or ())),
        small_noise_max_side_cm=float(raw.get("small_noise_max_side_cm", 3.0)),
        small_noise_max_height_cm=float(raw.get("small_noise_max_height_cm", 2.6)),
        task1_known_objects_enabled=bool(raw.get("task1_known_objects_enabled", True)),
        task1_known_objects_keep=tuple(str(k) for k in (raw.get("task1_known_objects_keep") or ())),
    )
    if not (0.0 < cfg.low_confidence < cfg.accept_confidence_min <= 1.0):
        raise ValueError(
            f"material_judge 신뢰도 순서 오류: 0 < low_confidence({cfg.low_confidence}) "
            f"< accept_confidence_min({cfg.accept_confidence_min}) <= 1 이어야 합니다."
        )
    return cfg


def load_yolo_clip_config(vision_cfg: Optional[Mapping[str, Any]] = None) -> YoloClipConfig:
    """`configs/vision.json`에서 `yolo_clip_fastpath` 설정을 읽는다."""
    root = load_json_config("vision.json") if vision_cfg is None else vision_cfg
    raw = root.get("yolo_clip_fastpath") if isinstance(root, Mapping) else None
    if not isinstance(raw, Mapping):
        return YoloClipConfig()
    judge_cfg = load_material_judge_config(raw.get("material_judge"))
    vlm_thr = float(root.get("vlm_yolo_conf_threshold", 0.55)) if isinstance(root, Mapping) else 0.55
    if judge_cfg.enabled and not (judge_cfg.low_confidence < vlm_thr <= judge_cfg.accept_confidence_min):
        raise ValueError(
            f"material_judge: low_confidence({judge_cfg.low_confidence}) < vlm_yolo_conf_threshold({vlm_thr}) "
            f"<= accept_confidence_min({judge_cfg.accept_confidence_min})이어야 선정 단계 순위·재질의 규칙이 맞습니다."
        )
    cfg = YoloClipConfig(
        enabled=bool(raw.get("enabled", False)),
        primary_conf_min=float(raw.get("primary_conf_min", 0.55)),
        residual_overlap_max=float(raw.get("residual_overlap_max", 0.30)),
        yoloe_conf=float(raw.get("yoloe_conf", 0.08)),
        yoloe_iou=float(raw.get("yoloe_iou", 0.55)),
        yoloe_imgsz=int(raw.get("yoloe_imgsz", 640)),
        min_area_nadir_px=int(raw.get("min_area_nadir_px", 200)),
        max_area_nadir_px=int(raw.get("max_area_nadir_px", 26000)),
        unocc_sheet_iou_max=float(raw.get("unocc_sheet_iou_max", 0.62)),
        dedup_iou_max=float(raw.get("dedup_iou_max", 0.50)),
        sam3_fallback_min_giant_area_px=int(raw.get("sam3_fallback_min_giant_area_px", 12000)),
        material_judge=judge_cfg,
    )
    if not (0.0 < cfg.yoloe_conf <= 1.0):
        raise ValueError(f"yolo_clip_fastpath.yoloe_conf 범위 오류: {cfg.yoloe_conf}")
    if not (0.0 < cfg.residual_overlap_max <= 1.0):
        raise ValueError(f"yolo_clip_fastpath.residual_overlap_max 범위 오류: {cfg.residual_overlap_max}")
    return cfg


class YoloClipSceneDetector(SceneDetector):
    """YOLO 1차 검출 + YOLOE-26m-pf 잔여 미지 물체 제안(MoGe-2·SAM2·SelfCalDINO 미사용) 경량 검출기."""

    supports_arm_mask: bool = True

    def __init__(
        self,
        yolo: YoloSceneDetector,
        *,
        config: Optional[YoloClipConfig] = None,
        projector: Optional[VirtualNadirProjector] = None,
        yoloe_proposer: Optional[Any] = None,
        latent_classifier: Optional[Any] = None,
        latent_mode: str = "assist",
        vlm_conf_threshold: Optional[float] = None,
        latent_escalation: Optional[Mapping[str, Any]] = None,
        fallback_proposer: Optional[Any] = None,
        material_judge: Optional[Any] = None,
        task1_gate: Optional[Any] = None,
        single_judge: bool = False,
        correction_memory: Optional[Any] = None,
        carton_min_height_cm: float = 3.0,
    ) -> None:
        """`task1_gate`: `Task1ExemplarGate`. 주어지면 YOLO 1차 물체마다 Task1 물체인지 먼저 가른다(통과 → YOLO·Task1 규칙
        그대로, 불통과 → 종류·Task1 이름을 떼고 CLIP 재질 판정).

        `material_judge`: `classify_with_score(crop_bgr) -> (VLMResult, score|None)`를 가진 CLIP 판정기
        (`SigLIP2MaterialJudge`). `config.material_judge.enabled`이고 판정기가 주어질 때만 재질 판정 단계를 돈다."""
        self.yolo = yolo
        # Test2 단일 판정(configs/vision.json test2_single_judge): 재질은 CLIP(+교정 기억) 하나만 정하고 YOLO 종류는 재질이 맞을 때만 쓴다.
        self.single_judge = bool(single_judge)
        self.correction_memory = correction_memory
        self.carton_min_height_cm = float(carton_min_height_cm)
        self.material_judge = material_judge
        self.task1_gate = task1_gate
        self._gate_passed_ids: Set[int] = set()
        self.config = config if config is not None else load_yolo_clip_config()
        self.projector = projector or VirtualNadirProjector()
        self._yoloe_injected = yoloe_proposer is not None
        self._yoloe: Optional[Any] = yoloe_proposer
        self._yoloe_load_failed = False
        self.fallback_proposer: Optional[Any] = fallback_proposer
        self.latent_classifier = latent_classifier
        self.latent_mode = str(latent_mode or "assist")
        self.vlm_conf_threshold = None if vlm_conf_threshold is None else float(vlm_conf_threshold)
        self.latent_escalation: Dict[str, Any] = dict(latent_escalation or {})
        self._deadline_monotonic: Optional[float] = None

        tuning = load_open_world_tuning()
        self._arm_masker = RobotArmMasker(self.projector, ArmMaskConfig.from_mapping(section("arm_mask", tuning)))
        self._ghost_filter = ProposalGhostFilter(self.projector, GhostFilterConfig.from_mapping(section("ghost_filter", tuning)))

    def _get_yoloe(self) -> Optional[Any]:
        """YOLOE-26m-pf 제안기를 지연 로드한다. 실패 시 경고 후 YOLO 단독으로 무중단 동작한다."""
        if self._yoloe is not None:
            return self._yoloe
        if self._yoloe_load_failed:
            return None
        try:
            self._yoloe = YoloePromptFreeProposer(
                imgsz=self.config.yoloe_imgsz,
                conf=self.config.yoloe_conf,
                iou=self.config.yoloe_iou,
                min_area_px=self.config.min_area_nadir_px,
                max_area_px=self.config.max_area_nadir_px,
            )
            return self._yoloe
        except Exception as exc:
            self._yoloe_load_failed = True
            LOGGER.warning("yolo_clip YOLOE-26m-pf 로드 실패 → YOLO 단독으로 폴백합니다: %s", exc)
            return None

    def drift_projector(self) -> VirtualNadirProjector:
        return self.projector

    def refresh_pose_dependents(self, payload: Dict[str, Any]) -> None:
        self.yolo.refresh_pose_dependents(payload)
        self.projector.reload_pose(payload)

    @property
    def name(self) -> str:
        return "yolo_clip"

    @property
    def supports_internal_depth(self) -> bool:
        return False

    @property
    def decision_frames(self) -> int:
        return 1

    @property
    def state_judge_enabled(self) -> bool:
        return self.yolo.state_judge_enabled

    @property
    def calib_dict(self) -> Dict[str, Any]:
        return self.yolo.calib_dict

    @property
    def latent_assist_cfg(self) -> Dict[str, Any]:
        return self.yolo.latent_assist_cfg

    def pixel_to_robot_plane(self, pts_px: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        return self.yolo.pixel_to_robot_plane(pts_px, z_cm=z_cm)

    def robot_to_pixel_3d(self, pts_xyz_cm: np.ndarray) -> np.ndarray:
        return self.yolo.robot_to_pixel_3d(pts_xyz_cm)

    def set_deadline(self, deadline_monotonic: Optional[float]) -> None:
        self._deadline_monotonic = None if deadline_monotonic is None else float(deadline_monotonic)

    def reset_history(self) -> None:
        self.yolo.reset_history()

    def close(self) -> None:
        self.yolo.close()
        close_fn = getattr(self.material_judge, "close", None)
        if callable(close_fn):
            close_fn()

    def save_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        batch: DetectionBatch,
        out_path: Union[str, Path],
    ) -> None:
        self.yolo.save_debug_overlay(frame_bgr, batch, out_path)

    def _in_workspace_xy(self, x_cm: float, y_cm: float) -> bool:
        ax, ay = self.projector.arc_center
        return (
            float(y_cm) >= _MIN_WORKSPACE_Y_CM
            and float(np.hypot(float(x_cm) - float(ax), float(y_cm) - float(ay)))
            <= (float(self.projector.arc_radius_cm) + _WORKSPACE_ARC_MARGIN_CM)
        )

    def _max_unoccupied_sheet_iou_and_overlap(
        self,
        mask: np.ndarray,
        occupied_sheets: Optional[Set[str]],
    ) -> Tuple[float, float]:
        occ = set(occupied_sheets or ())
        area = max(1, int(mask.sum()))
        best_iou = 0.0
        best_ov = 0.0
        for mat, smask in self.projector.sheet_masks.items():
            if mat in occ:
                continue
            inter = int((mask & smask).sum())
            if inter <= 0:
                continue
            union = int((mask | smask).sum())
            best_iou = max(best_iou, float(inter) / float(max(1, union)))
            best_ov = max(best_ov, float(inter) / float(area))
        return best_iou, best_ov

    def _build_yolo_nadir_masks(
        self,
        yolo_batch: DetectionBatch,
        kept_yolo: Sequence[DetectedObject],
    ) -> List[Tuple[np.ndarray, Optional[Sequence[Sequence[float]]], Optional[Tuple[int, int, int, int]]]]:
        out = []
        for obj in kept_yolo:
            tid = int(obj.track_id)
            poly = yolo_batch.masks_px.get(tid)
            box = yolo_batch.boxes_px.get(tid)
            nmask = np.zeros((NADIR_H, NADIR_W), dtype=bool)
            if poly is not None and len(poly) >= 3:
                npts = self.projector.fisheye_pts_to_nadir(np.asarray(poly, dtype=float))
                if np.isfinite(npts).all():
                    buf = np.zeros((NADIR_H, NADIR_W), dtype=np.uint8)
                    cv2.fillPoly(buf, [np.rint(npts).astype(np.int32)], 1)
                    nmask = buf > 0
            out.append((nmask, poly, box))
        return out

    def _extract_residual_objects(
        self,
        frame_bgr: np.ndarray,
        yolo_batch: DetectionBatch,
        kept_yolo: Sequence[DetectedObject],
        *,
        occupied_sheets: Optional[Set[str]],
        arm_joints_deg: Optional[Sequence[Optional[float]]],
        arm_busy: bool,
    ) -> Tuple[List[DetectedObject], Dict[str, Dict[int, Any]], List[str], List[str]]:
        """YOLOE-26m-pf로 1차 YOLO가 놓친 잔여 미지 물체만 빠르게 추출한다(중복 pre-dedup)."""
        yoloe = self._get_yoloe()
        extra_fields: Dict[str, Dict[int, Any]] = {name: {} for name in _BATCH_ITEM_FIELDS}
        lat_notes: List[str] = []
        sheet_notes: List[str] = []
        if yoloe is None:
            return [], extra_fields, lat_notes, sheet_notes

        nadir_bgr = self.projector.warp_to_nadir(frame_bgr)
        try:
            arm_res = self._arm_masker.build(nadir_bgr, arm_joints_deg=arm_joints_deg, arm_busy=arm_busy)
            arm_mask = arm_res.mask
        except Exception as exc:
            LOGGER.warning("yolo_clip 팔 마스크 생략: %s", exc)
            arm_mask = np.zeros((NADIR_H, NADIR_W), dtype=bool)

        work = self.projector.work_mask.copy()
        clip_mask = work & (~arm_mask)
        oblique_cfg = load_oblique_view_config()
        if oblique_mode_active(self.projector.r_mat, oblique_cfg):
            extra_fields["oblique_residual"] = {}
        try:
            raw_masks: List[RawYoloeMask]
            raw_masks, yoloe_ms = yoloe.propose(
                nadir_bgr,
                work,
                clip_mask=clip_mask,
                deadline_monotonic=self._deadline_monotonic,
            )
        except Exception as exc:
            LOGGER.warning("yolo_clip YOLOE 제안 실패 → YOLO 단독 유지: %s", exc)
            return [], extra_fields, [f"yolo_clip YOLOE 오류: {exc}"], sheet_notes

        if not raw_masks and self.fallback_proposer is None:
            return [], extra_fields, [f"yolo_clip YOLOE 0건 ({yoloe_ms:.1f}ms)"], sheet_notes

        yolo_nadir_refs = self._build_yolo_nadir_masks(yolo_batch, kept_yolo)
        raw_sorted = sorted(raw_masks, key=lambda r: float(r.confidence), reverse=True)
        accepted_nadir: List[np.ndarray] = []
        pre_candidates: List[Tuple[RawYoloeMask, np.ndarray]] = []
        cue_sources: List[str] = []

        def _accept_raw_masks(items: Sequence[RawYoloeMask], cue_name: str) -> None:
            for ry in items:
                m = ry.mask_nadir.astype(bool) & clip_mask
                area = int(m.sum())
                if area < self.config.min_area_nadir_px or area > self.config.max_area_nadir_px:
                    continue

                # 1) 빈 색종이 차단 (비점유 색종이 IoU > 0.62 또는 겹침 비율 > 0.65)
                unocc_iou, unocc_ov = self._max_unoccupied_sheet_iou_and_overlap(m, occupied_sheets)
                if unocc_iou > self.config.unocc_sheet_iou_max or unocc_ov > 0.65:
                    sheet_notes.append(f"yolo_clip 빈 색종이 제외({ry.cls_name}, iou={unocc_iou:.2f}, ov={unocc_ov:.2f})")
                    continue

                # 2) Pre-dedup: 1차 고신뢰 YOLO 물체와 겹치는 제안은 latent 추론 전에 즉시 폐기!
                overlaps_yolo = False
                for ynmask, _, _ in yolo_nadir_refs:
                    inter = int((m & ynmask).sum())
                    if inter <= 0:
                        continue
                    union = int((m | ynmask).sum())
                    ratio = max(float(inter) / float(max(1, union)), float(inter) / float(max(1, min(area, int(ynmask.sum())))))
                    if ratio >= self.config.residual_overlap_max:
                        overlaps_yolo = True
                        break
                if overlaps_yolo:
                    continue

                # 3) 내부 중복 제거
                dup = False
                for prev_m in accepted_nadir:
                    inter = int((m & prev_m).sum())
                    if inter <= 0:
                        continue
                    union = int((m | prev_m).sum())
                    small = min(area, int(prev_m.sum()))
                    if (float(inter) / float(max(1, union))) > self.config.dedup_iou_max or (float(inter) / float(max(1, small))) > 0.65:
                        dup = True
                        break
                if dup:
                    continue

                accepted_nadir.append(m)
                pre_candidates.append((ry, m))
                cue_sources.append(cue_name)

        _accept_raw_masks(raw_sorted, "yoloe_pf")

        # 3-b) 조건부 SAM 3 보강 훅: YOLOE 잔여가 없거나 거대 맞닿음 마스크가 있을 때만 선택적으로 호출
        has_giant = any(int(m.sum()) >= self.config.sam3_fallback_min_giant_area_px for _, m in pre_candidates)
        if self.fallback_proposer is not None and ((len(kept_yolo) == 0 and not pre_candidates) or not raw_masks or has_giant):
            try:
                fb_masks, fb_ms = self.fallback_proposer.propose(
                    nadir_bgr,
                    work,
                    clip_mask=clip_mask,
                    deadline_monotonic=self._deadline_monotonic,
                )
                fb_sorted = sorted(fb_masks, key=lambda r: float(r.confidence), reverse=True)
                _accept_raw_masks(fb_sorted, "sam3_fallback")
                lat_notes.append(f"yolo_clip SAM3 보강 {len(fb_masks)}건 ({fb_ms:.1f}ms)")
            except Exception as exc:
                LOGGER.warning("yolo_clip fallback_proposer 실패(무시): %s", exc)

        if not pre_candidates:
            lat_notes.append(f"yolo_clip YOLOE 잔여=0/{len(raw_masks)} ({yoloe_ms:.1f}ms)")
            return [], extra_fields, lat_notes, sheet_notes

        # 4) 고스트 필터 (G1 베이스·G2 저대비·G3 작업원 밖·G4 빈 색종이) 일괄 적용
        ghost_proxies = [
            SimpleNamespace(
                track_id=idx,
                mask_nadir=m,
                cue_source=cue_name,
                confidence=float(ry.confidence),
                valid_depth=False,
                height_p90_cm=None,
                ry=ry,
            )
            for idx, ((ry, m), cue_name) in enumerate(zip(pre_candidates, cue_sources), start=1)
        ]
        kept_proxies, gh_notes = self._ghost_filter.filter(nadir_bgr, ghost_proxies)
        sheet_notes.extend(gh_notes)

        fh, fw = frame_bgr.shape[:2]
        residual_objs: List[DetectedObject] = []
        next_tid = 1
        for proxy in kept_proxies:
            ry = proxy.ry
            m = proxy.mask_nadir
            # 5) 어안 폴리곤·크롭·로봇 좌표 변환
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            largest = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(largest) < float(self.config.min_area_nadir_px):
                continue
            nadir_poly = largest.reshape(-1, 2).astype(float)
            rob_pts = self.projector.nadir_pts_to_robot_xy(nadir_poly, z_cm=0.0)
            cx, cy, w_cm, l_cm, major_vec, _minor_vec, yaw_deg = _rect_geometry(rob_pts)
            if not self._in_workspace_xy(cx, cy):
                continue

            fish_poly = self.projector.nadir_poly_to_fisheye_px(nadir_poly)
            if len(fish_poly) < 3 or not np.isfinite(fish_poly).all():
                continue
            x1 = max(0, int(np.floor(fish_poly[:, 0].min())) - 6)
            y1 = max(0, int(np.floor(fish_poly[:, 1].min())) - 6)
            x2 = min(fw, int(np.ceil(fish_poly[:, 0].max())) + 6)
            y2 = min(fh, int(np.ceil(fish_poly[:, 1].max())) + 6)
            if (x2 - x1) < 12 or (y2 - y1) < 12:
                continue
            crop = frame_bgr[y1:y2, x1:x2].copy()
            if crop.size == 0:
                continue

            # 1차 YOLO 어안 마스크 기준 2차 정밀 겹침 재확인
            if any(
                _pair_overlap_ratio(fish_poly, (x1, y1, x2, y2), ypoly, ybox) >= self.config.residual_overlap_max
                for _, ypoly, ybox in yolo_nadir_refs
            ):
                continue

            # 6) 잔여 미지 물체에만 latent v3.1 추론(bg_fp 즉시 차단)
            lat_res = None
            if self.latent_classifier is not None and self.latent_mode != "off":
                try:
                    lat_res = self.latent_classifier.classify(crop)
                except Exception as exc:
                    LOGGER.warning("yolo_clip latent 추론 실패: %s", exc)
            if lat_res is not None and self.latent_mode == "assist" and getattr(lat_res, "is_bg_fp", False):
                sheet_notes.append(f"yolo_clip latent bg_fp 제외({ry.cls_name})")
                continue

            # 잔여 물체는 항상 material="other"로 넘겨 2단계 siglip2_cascade가 재질 확정·공구 차단하게 한다.
            # (높이·자세는 latent 보조 높이 또는 기하 추정으로 채움)
            posture, height_cm = estimate_height_and_posture("other", cx, cy, w_cm, l_cm, major_vec)
            if lat_res is not None:
                l_pos = str(getattr(lat_res, "posture", ""))
                l_h = getattr(lat_res, "height_cm", None)
                if l_pos == "flat_pouch":
                    posture = "flat_pouch"
                elif l_pos == "cup_lying":
                    posture = "lying"
                if l_h is not None and np.isfinite(float(l_h)):
                    height_cm = round(float(np.clip(float(l_h), 0.5, 16.0)), 2)

            (gx, gy), shift_cm = _choose_grasp_center("other", rob_pts, (cx, cy))
            tid = next_tid
            next_tid += 1
            obj = DetectedObject(
                track_id=tid,
                material="other",
                confidence=round(min(float(ry.confidence), 0.50), 4),
                x_cm=round(float(gx), 2),
                y_cm=round(float(gy), 2),
                width_cm=round(float(w_cm), 2),
                length_cm=round(float(l_cm), 2),
                height_cm=round(float(height_cm), 2),
                source="open_world",
                posture=posture,
                grasp_yaw_deg=round(float(yaw_deg), 1),
            )
            residual_objs.append(obj)
            extra_fields["boxes_px"][tid] = (x1, y1, x2, y2)
            extra_fields["crops_bgr"][tid] = crop
            extra_fields["masks_px"][tid] = fish_poly
            extra_fields["footprints_cm"][tid] = rob_pts
            if "oblique_residual" in extra_fields:
                extra_fields["oblique_residual"][tid] = (rob_pts, clip_mask)
            if shift_cm is not None:
                extra_fields["grasp_center_shifts"][tid] = shift_cm
            extra_fields["raw_material_evidence"][tid] = ("other", float(ry.confidence))
            if lat_res is not None:
                extra_fields["latent_results"][tid] = lat_res
            cup = analyze_cup_observation(obj, rob_pts, crop_bgr=crop)
            if cup is not None:
                extra_fields["cup_observations"][tid] = cup

        lat_notes.append(f"yolo_clip YOLOE 잔여={len(residual_objs)}/{len(raw_masks)} ({yoloe_ms:.1f}ms)")
        return residual_objs, extra_fields, lat_notes, sheet_notes

    def _escalate_latent_disputes(
        self,
        yolo_batch: DetectionBatch,
        kept_yolo: Sequence[DetectedObject],
    ) -> Tuple[List[DetectedObject], List[str]]:
        """HybridSceneDetector와 동일한 latent 이견 강등 규칙(고신뢰 YOLO → 2단계 판정 승격)."""
        cfg = self.latent_escalation
        if not cfg or not bool(cfg.get("enabled", False)) or self.vlm_conf_threshold is None:
            return list(kept_yolo), []
        demoted_conf = round(self.vlm_conf_threshold - float(cfg.get("demote_margin", 0.01)), 4)
        out: List[DetectedObject] = []
        notes: List[str] = []
        for obj in kept_yolo:
            if obj.kind or getattr(obj, "known_object", ""):
                out.append(obj)
                continue
            tid = int(obj.track_id)
            conf = float(obj.confidence)
            dispute_cfg = cfg
            if obj.material == "plastic":
                allowed = cfg.get("yolo_materials")
                plastic_default = allowed is None or "plastic" in allowed
                if not bool(cfg.get("plastic_enabled", plastic_default)):
                    out.append(obj)
                    continue
                dispute_cfg = {
                    **cfg,
                    "yolo_materials": ("plastic",),
                    "min_latent_material_prob": max(0.70, float(cfg.get("min_latent_material_prob", 0.5))),
                }
            why = latent_dispute_reason(obj.material, yolo_batch.latent_results.get(tid), dispute_cfg)
            if why is None or conf < self.vlm_conf_threshold:
                out.append(obj)
                continue
            yolo_batch.raw_material_evidence.setdefault(tid, (str(obj.material), conf))
            out.append(replace(obj, confidence=demoted_conf))
            notes.append(f"latent 이견 강등 #{tid} {obj.material} {conf:.2f}→{demoted_conf:.2f}: {why} → VLM 재검증 대상")
        return out, notes

    def _apply_task1_gate(
        self,
        yolo_batch: DetectionBatch,
        kept_yolo: Sequence[DetectedObject],
    ) -> Tuple[List[DetectedObject], Set[int], List[str], Dict[int, Tuple[str, str]]]:
        """물체별 Task1 관문. 불통과 물체는 종류·Task1 이름을 떼서 CLIP 재질 판정 대상으로 만든다.
        원래 (종류, 재질)을 돌려줘 판정 뒤 `kind_after_reroute`로 종류를 다시 붙이게 한다."""
        out: List[DetectedObject] = []
        orig: Dict[int, Tuple[str, str]] = {}
        passed: Set[int] = set()
        notes: List[str] = []
        try:
            verdicts = self.task1_gate.check_many(
                list(kept_yolo), [yolo_batch.crops_bgr.get(int(o.track_id)) for o in kept_yolo])
        except Exception as exc:  # 관문 오류로 판을 멈추지 않는다(기존 Task2 동작 유지).
            LOGGER.warning("Task1 관문 실패: %s", exc)
            verdicts = [None] * len(kept_yolo)
        for obj, v in zip(kept_yolo, verdicts):
            tid = int(obj.track_id)
            if v is None:
                notes.append(f"Task1 관문 #{tid} {obj.material}: 판정 불가 → 기존 경로")
                out.append(obj)
                continue
            if v.is_task1:
                passed.add(tid)
                notes.append(f"Task1 관문 통과 #{tid} {obj.material}/{obj.known_object or obj.kind or obj.posture}: "
                             f"유사도 {v.sim:.3f}≥{self.task1_gate.threshold:.2f} ({v.best_label})")
                out.append(obj)
                continue
            notes.append(f"Task1 관문 불통과 #{tid} {obj.material}/{obj.known_object or obj.kind or obj.posture}: "
                         f"{v.compared} 사진첩 유사도 {v.sim:.3f}<{self.task1_gate.threshold:.2f} → Task2(종류·이름 해제, CLIP 재질)")
            yolo_batch.raw_material_evidence.setdefault(tid, (str(obj.material), float(obj.confidence)))
            orig[tid] = (str(obj.kind), str(obj.material))
            out.append(replace(obj, kind="", known_object=""))
        return out, passed, notes, orig

    def _correction_lookup(self, crop: Any) -> Optional[Any]:
        """CLIP 교정 기억에서 닮은 예시를 찾는다. 기억이 없거나 오류면 None(CLIP 판정으로 진행)."""
        mem = self.correction_memory
        if mem is None or self.material_judge is None:
            return None
        try:
            emb = self.material_judge.embed_crop(crop)
            return mem.lookup(emb)
        except Exception as exc:  # 교정 기억 오류로 판정을 멈추지 않는다.
            LOGGER.warning("CLIP 교정 기억 조회 실패: %s", exc)
            return None

    def _judge_materials(
        self,
        objects: Sequence[DetectedObject],
        fields: Dict[str, Dict[int, Any]],
        residual_ids: frozenset,
    ) -> Tuple[List[DetectedObject], List[str], Set[int]]:
        """Test2 재질을 CLIP으로 판정한다. 종류·자세가 확인된 YOLO 주 검출은 그대로 둔다.

        - 수용(`siglip2_accept`, lse ≥ tau_accept): 그 재질, 신뢰도 max(원래, accept_confidence_min).
        - 애매(argmax): 최고 점수 재질, 신뢰도 low_confidence(< 0.55라 선정 순위가 뒤로 간다).
        - other(ood_reject): YOLOE 잔여 + `other_keep_buckets` 버킷이면 other 유지. 그 밖(YOLO 1차 포함)은 최고 점수 재질 + low_confidence.
        - 소형 잡음 잔여(최대 변·높이 문턱 미만)는 판정하지 않고 other로 둔다(stage_select 잡음 필터를 우회하지 않게).
        - 판정기 예외·점수 없음(로드 실패)·마감 초과·크롭 없음·Task1 규격 물체(known_object)는 검출기 결과를 그대로 둔다.
        재질이 바뀌면 `stage_select._relabeled`(수정 없이 재사용)로 자세·높이를 다시 추정하고, 원래 (재질, 신뢰도)는
        `raw_material_evidence`에 남긴다. source는 `local_vlm`으로 바꿔 stage_select의 yolo_v10 전용 분기(plastic 하향 차단,
        latent 강등 보류 제외)에 걸리지 않게 한다.
        """
        cfg = self.config.material_judge
        judge = self.material_judge
        if not cfg.enabled or judge is None or not objects:
            return list(objects), [], set()
        from ..stage_select import _relabeled  # 지연 import(순환 방지): 선정 단계와 같은 재라벨 규칙을 그대로 쓴다.

        model_key = str(getattr(getattr(judge, "config", None), "model_key", "clip"))
        if self.single_judge and self.correction_memory is not None:
            try:
                self.correction_memory.refresh()
            except Exception as exc:  # 교정 폴더 오류로 판정을 멈추지 않는다.
                LOGGER.warning("CLIP 교정 기억 갱신 실패: %s", exc)
        keep_buckets = set(cfg.other_keep_buckets)
        out: List[DetectedObject] = []
        notes: List[str] = []
        judged: Set[int] = set()
        n_changed = 0
        for obj in objects:
            tid = int(obj.track_id)
            tag = f"#{tid} {obj.material}"
            crop = fields["crops_bgr"].get(tid)
            is_residual = tid in residual_ids
            if tid in self._gate_passed_ids:
                notes.append(f"CLIP 재질 판정 생략 {tag}: Task1 관문 통과(YOLO 재질 유지)")
                out.append(obj)
                continue
            if obj.kind and not self.single_judge:
                notes.append(f"CLIP 재질 판정 생략 {tag}: 검증된 YOLO 종류({obj.kind})")
                out.append(obj)
                continue
            if getattr(obj, "known_object", "") and not self.single_judge:
                notes.append(f"CLIP 재질 판정 생략 {tag}: Task1 규격 물체({obj.known_object})")
                out.append(obj)
                continue
            if crop is None or not getattr(crop, "size", 0):
                notes.append(f"CLIP 재질 판정 생략 {tag}: 크롭 없음")
                out.append(obj)
                continue
            if is_residual and (
                max(float(obj.width_cm), float(obj.length_cm)) < cfg.small_noise_max_side_cm
                and float(obj.height_cm) < cfg.small_noise_max_height_cm
            ):
                notes.append(f"CLIP 재질 판정 생략 {tag}: 소형 잡음({obj.width_cm:.1f}x{obj.length_cm:.1f}cm, h={obj.height_cm:.1f}cm)")
                out.append(obj)
                continue
            if self._deadline_monotonic is not None and time.monotonic() >= self._deadline_monotonic:
                notes.append(f"CLIP 재질 판정 생략 {tag}: 마감 초과")
                out.append(obj)
                continue
            memo = self._correction_lookup(crop) if self.single_judge else None
            if memo is not None and memo.label not in _KNOWN_MATERIALS:
                # not_object 교정: 물체가 아니라고 등록된 것과 닮았다 → 대상에서 뺀다.
                judged.add(tid)
                notes.append(f"교정 기억 #{tid}: 물체 아님(유사도 {memo.cos:.3f}, 예시 {memo.example}) → 제외")
                continue
            if memo is not None:
                judged.add(tid)
                fields["raw_material_evidence"].setdefault(tid, (str(obj.material), float(obj.confidence)))
                conf = round(max(float(obj.confidence), cfg.accept_confidence_min), 4)
                if memo.label == obj.material:
                    out.append(replace(obj, confidence=conf, source="local_vlm"))
                    notes.append(f"교정 기억 #{tid}: {memo.label} 유지(유사도 {memo.cos:.3f}, 예시 {memo.example})")
                    continue
                footprint = fields["footprints_cm"].get(tid)
                relabel_notes: List[str] = []
                new_obj = _relabeled(obj, memo.label, conf, "local_vlm", lambda _o, fp=footprint: fp, relabel_notes)
                if memo.label == "plastic":
                    cup_new = analyze_cup_observation(new_obj, footprint, crop_bgr=crop)
                    if cup_new is not None:
                        fields["cup_observations"][tid] = cup_new
                else:
                    fields["cup_observations"].pop(tid, None)
                out.append(new_obj)
                n_changed += 1
                notes.append(
                    f"교정 기억 #{tid}: {obj.material}→{memo.label} (유사도 {memo.cos:.3f}, 다음 라벨 {memo.runner_up_cos:.3f}, "
                    f"예시 {memo.example}, 자세 {obj.posture}→{new_obj.posture})"
                )
                notes.extend(relabel_notes)
                continue
            try:
                res, score = judge.classify_with_score(crop)
            except Exception as exc:  # 판정기 오류로 판을 멈추지 않는다(검출기 결과 유지).
                LOGGER.warning("yolo_clip CLIP 재질 판정 실패 #%s: %s", tid, exc)
                notes.append(f"CLIP 재질 판정 실패 {tag}: {exc} → 검출기 재질 유지")
                out.append(obj)
                continue
            if score is None:
                notes.append(f"CLIP 점수 없음 {tag}({getattr(res, 'reason', None)}) → 검출기 재질 유지")
                out.append(obj)
                continue
            label = str(res.label)
            reason_kind = str(getattr(res, "reason", "") or "").split(":", 1)[0]
            top_ood = str(score.top_ood_bucket)
            detail = f"lse={float(score.lse_score):.3f}, margin={float(score.material_margin):.3f}, top_ood={top_ood}"
            if label in _KNOWN_MATERIALS and reason_kind == "siglip2_accept":
                # latent로 강등된 물체(0.93→0.54)는 강등 전 YOLO 신뢰도를 기준으로 삼는다(같은 재질일 때만).
                raw_ev = fields["raw_material_evidence"].get(tid)
                base_conf = float(obj.confidence)
                if raw_ev is not None and str(raw_ev[0]) == label:
                    base_conf = max(base_conf, float(raw_ev[1]))
                new_mat, conf, kind = label, max(base_conf, cfg.accept_confidence_min), "수용"
            elif label in _KNOWN_MATERIALS:
                new_mat, conf, kind = label, cfg.low_confidence, "애매→최고점"
            elif is_residual and top_ood in keep_buckets:
                judged.add(tid)
                notes.append(f"CLIP({model_key}) other 유지 {tag}: {detail}")
                out.append(obj)
                continue
            else:
                new_mat, conf, kind = str(score.pred_material), cfg.low_confidence, f"other({top_ood})→최고점"
            if new_mat not in _KNOWN_MATERIALS:
                notes.append(f"CLIP 재질 미확정 {tag}: {new_mat} → 검출기 재질 유지")
                out.append(obj)
                continue
            conf = round(float(conf), 4)
            if new_mat == obj.material:
                judged.add(tid)
                fields["raw_material_evidence"].setdefault(tid, (str(obj.material), float(obj.confidence)))
                out.append(replace(obj, confidence=conf, source="local_vlm"))
                notes.append(f"CLIP({model_key}) {kind} {tag} 유지(신뢰도 {obj.confidence:.2f}→{conf:.2f}, {detail})")
                continue
            footprint = fields["footprints_cm"].get(tid)
            relabel_notes: List[str] = []
            try:
                new_obj = _relabeled(obj, new_mat, conf, "local_vlm", lambda _o, fp=footprint: fp, relabel_notes)
                cup_new = analyze_cup_observation(new_obj, footprint, crop_bgr=crop) if new_mat == "plastic" else None
            except Exception as exc:  # 재라벨 후처리 오류로 검출 전체를 멈추지 않는다.
                LOGGER.warning("yolo_clip CLIP 재라벨 후처리 실패 #%s: %s", tid, exc)
                notes.append(f"CLIP 재라벨 후처리 실패 {tag}→{new_mat}: {exc} → 검출기 재질 유지")
                out.append(obj)
                continue
            judged.add(tid)
            fields["raw_material_evidence"].setdefault(tid, (str(obj.material), float(obj.confidence)))
            out.append(new_obj)
            n_changed += 1
            notes.append(
                f"CLIP({model_key}) {kind} {tag}→{new_mat} (신뢰도 {conf:.2f}, 자세 {obj.posture}→{new_obj.posture}, "
                f"높이 {obj.height_cm:.1f}→{new_obj.height_cm:.1f}cm, {detail})"
            )
            notes.extend(relabel_notes)
            if new_mat == "plastic":
                if cup_new is not None:
                    fields["cup_observations"][tid] = cup_new
                else:
                    fields["cup_observations"].pop(tid, None)
            else:
                fields["cup_observations"].pop(tid, None)
                fields["rim_hints_cm"].pop(tid, None)
        notes.append(f"CLIP({model_key}) 재질 판정: {len(judged)}/{len(objects)}개 판정, 재질 변경 {n_changed}개")
        return out, notes, judged

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        occupied_sheets: Optional[Set[str]] = None,
        use_state_judge: bool = True,
        fast_only: Optional[bool] = None,
        arm_joints_deg: Optional[Sequence[Optional[float]]] = None,
        arm_busy: bool = False,
    ) -> DetectionBatch:
        del fast_only  # yolo_clip은 항상 MoGe-2/SAM2/SelfCalDINO 없는 경량 경로만 사용한다.
        yolo_batch = self.yolo.detect(
            frame_bgr,
            occupied_sheets=occupied_sheets,
            use_state_judge=use_state_judge,
            arm_joints_deg=arm_joints_deg,
        )
        kept_yolo = [
            obj
            for obj in yolo_batch.objects
            if obj.material in _KNOWN_MATERIALS and float(obj.confidence) >= self.config.primary_conf_min
        ]
        gate_notes: List[str] = []
        gate_passed_old: Set[int] = set()
        gate_orig_old: Dict[int, Tuple[str, str]] = {}
        if self.task1_gate is not None:
            kept_yolo, gate_passed_old, gate_notes, gate_orig_old = self._apply_task1_gate(yolo_batch, kept_yolo)
        passed_objs = [o for o in kept_yolo if int(o.track_id) in gate_passed_old]
        others = [o for o in kept_yolo if int(o.track_id) not in gate_passed_old]
        esc_others, esc_notes = self._escalate_latent_disputes(yolo_batch, others)
        esc_by_id = {int(o.track_id): o for o in list(passed_objs) + list(esc_others)}
        escalated = [esc_by_id[int(o.track_id)] for o in kept_yolo]
        esc_notes = gate_notes + esc_notes

        residual_objs, res_fields, res_lat_notes, res_sheet_notes = self._extract_residual_objects(
            frame_bgr,
            yolo_batch,
            kept_yolo,
            occupied_sheets=occupied_sheets,
            arm_joints_deg=arm_joints_deg,
            arm_busy=arm_busy,
        )

        merged_objects: List[DetectedObject] = []
        merged_fields: Dict[str, Dict[int, Any]] = {name: {} for name in _BATCH_ITEM_FIELDS}
        demoted_ids = frozenset(
            i for i, (old, new) in enumerate(zip(kept_yolo, escalated), start=1) if new.confidence < old.confidence
        )

        next_id = 1
        arm_occluded_ids: set[int] = set()
        oblique_fits: dict[int, ShapeFit] = {}
        residual_inputs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._gate_passed_ids = set()
        gate_stripped_new: Dict[int, Tuple[str, str]] = {}
        for obj in escalated:
            old_id = int(obj.track_id)
            if old_id in gate_passed_old:
                self._gate_passed_ids.add(next_id)
            elif old_id in gate_orig_old:
                gate_stripped_new[next_id] = gate_orig_old[old_id]
            merged_objects.append(replace(obj, track_id=next_id))
            if old_id in yolo_batch.arm_occluded_ids:
                arm_occluded_ids.add(next_id)
            primary_fit = yolo_batch.oblique_fits.get(old_id)
            if primary_fit is not None:
                oblique_fits[next_id] = primary_fit
            for fname in _BATCH_ITEM_FIELDS:
                src_map = getattr(yolo_batch, fname)
                if old_id in src_map:
                    merged_fields[fname][next_id] = src_map[old_id]
            next_id += 1

        for obj in residual_objs:
            old_id = int(obj.track_id)
            merged_objects.append(replace(obj, track_id=next_id))
            if old_id in res_fields.get("oblique_residual", {}):
                residual_inputs[next_id] = res_fields["oblique_residual"][old_id]
            for fname in _BATCH_ITEM_FIELDS:
                if old_id in res_fields[fname]:
                    merged_fields[fname][next_id] = res_fields[fname][old_id]
            next_id += 1

        residual_ids = frozenset(range(len(escalated) + 1, next_id))
        pre_judge = {int(o.track_id): (str(o.kind), str(o.material)) for o in merged_objects}
        merged_objects, judge_notes, judged_ids = self._judge_materials(merged_objects, merged_fields, residual_ids)
        if self.single_judge:
            # 재질은 CLIP이 최종. YOLO 종류(자세 포함)는 재질이 같을 때만 쓰고, 다르면 종류를 재질·형상으로 다시 정한다.
            for obj in merged_objects:
                o_kind, o_mat = pre_judge.get(int(obj.track_id), ("", str(obj.material)))
                if o_kind and o_mat != str(obj.material):
                    gate_stripped_new[int(obj.track_id)] = (o_kind, o_mat)
        for i, obj in enumerate(merged_objects):
            # 관문 불통과 물체의 '납작 봉지' 자세는 YOLO 종류(snack_bag)·초코파이 규칙에서 왔다. CLIP이 비닐이 아니라고 하면
            # 봉지 파지를 쓰지 않게 누운 물체로 돌린다(2026-12-12 Picnic 종이 음료팩: 비닐 납작봉지 → 종이 납작봉지로 남음).
            if int(obj.track_id) not in gate_stripped_new:
                continue
            if obj.posture == "flat_pouch" and obj.material in ("paper", "plastic"):
                obj = replace(obj, posture="lying")
                judge_notes.append(f"Task1 관문 불통과 #{obj.track_id} {obj.material}: 납작 봉지 → 누움(봉지 아님)")
            o_kind, o_mat = gate_stripped_new[int(obj.track_id)]
            carton_h = self.task1_gate.carton_min_height_cm if self.task1_gate is not None else self.carton_min_height_cm
            new_kind = kind_after_reroute(o_kind, o_mat, str(obj.material), str(obj.posture), float(obj.height_cm),
                                          carton_min_height_cm=carton_h)
            if new_kind:
                why = "CLIP 재질과 YOLO 종류 불일치" if self.single_judge else "Task1 관문 불통과"
                judge_notes.append(f"{why} #{obj.track_id}: 종류 {o_kind or '-'}({o_mat})→{new_kind}({obj.material})")
            merged_objects[i] = replace(obj, kind=new_kind)
        box_cfg = dict(load_json_config("vision.json").get("test2_paper_box_from_mound") or {})
        if box_cfg.get("enabled", False):
            # 2026-12-12 Task2 실기: 다른 조 빨간 종이팩(누움)이 YOLO 과자봉지 → CLIP 종이로 바뀌며 자세가 '둔덕'(종이공)이 됐다.
            # 둔덕인데 상자 높이이고 발자국이 길쭉하면 누운 팩으로 보고 치수 자유 직육면체 재맞춤에 넣는다.
            min_h, ratio = float(box_cfg["min_height_cm"]), float(box_cfg["min_aspect"])
            for i, obj in enumerate(merged_objects):
                # 재질이 바뀌어 종류를 다시 정한 물체(종이공으로 재배정)도 길쭉한 상자 높이면 누운 팩으로 본다.
                rerouted_ball = obj.kind == "paper_ball" and int(obj.track_id) in gate_stripped_new
                if (obj.material != "paper" or (obj.kind and not rerouted_ball) or obj.posture != "mound"
                        or float(obj.height_cm) < min_h):
                    continue
                w, l = sorted((float(obj.width_cm), float(obj.length_cm)))
                if w <= 0.0 or l / w < ratio:
                    continue
                merged_objects[i] = replace(obj, kind="carton", posture="lying")
                gate_stripped_new.setdefault(int(obj.track_id), ("", str(obj.material)))
                judge_notes.append(f"#{obj.track_id} 종이 둔덕 → 누운 팩(높이 {obj.height_cm:.1f}cm, 발자국 {w:.1f}x{l:.1f}cm)")
        if residual_inputs:
            cfg = load_oblique_view_config()
            fitter = ObliqueShapeFitter(self.projector.c_rob, cfg)
            # OOD 재질 확정 후에 한 번만 맞춘다. 마스크에 잘린 팔·작업창은 음성 증거가 아니다.
            shadows = {
                tid: self.yolo.pixel_to_robot_plane(np.asarray(poly, dtype=float), z_cm=0.0)
                for tid, poly in merged_fields["masks_px"].items()
                if len(poly) >= 3 and tid not in residual_inputs
            }
            shadows.update({tid: data[0] for tid, data in residual_inputs.items()})
            for i, obj in enumerate(merged_objects):
                tid = int(obj.track_id)
                if tid not in residual_inputs:
                    continue
                sil, valid = residual_inputs[tid]

                def outside(floor: np.ndarray, mask: np.ndarray = valid) -> np.ndarray:
                    px = np.rint(self.projector.robot_xy_to_nadir_px(floor)).astype(int)
                    u, v = px.T
                    inside = (u >= 0) & (v >= 0) & (u < mask.shape[1]) & (v < mask.shape[0])
                    observed = np.zeros(len(px), dtype=bool)
                    observed[inside] = mask[v[inside], u[inside]]
                    return ~observed

                context = FitContext(obj.material, obj.posture, obj.height_cm)
                visibility = ShapeVisibility(tuple(p for key, p in shadows.items() if key != tid), outside)
                fit = fit_mask_geometry(fitter, sil, (context, visibility))
                cup = merged_fields["cup_observations"].get(tid)
                if fit is None or fit.occluded_frac >= cfg.max_hidden_frac or not self._in_workspace_xy(fit.cx_cm, fit.cy_cm):
                    if cup is not None and cup.is_cup_like:
                        merged_fields["cup_observations"][tid] = replace(
                            cup, shape_untrusted=True, mouth_facing_approach=False, mouth_confidence=0.0,
                        )
                    res_lat_notes.append(f"#{tid} 잔여 사선3D 근거 부족: 기존 높이·자세·기하 사용")
                    continue
                posture, height_cm = detected_height_posture(fit, context, cfg)
                corrected = replace(
                    obj, x_cm=fit.cx_cm, y_cm=fit.cy_cm, width_cm=fit.width_cm, length_cm=fit.length_cm,
                    height_cm=height_cm, posture=posture, grasp_yaw_deg=fit.yaw_deg,
                )
                merged_objects[i] = corrected
                merged_fields["footprints_cm"][tid] = [list(p) for p in fit.footprint_cm]
                merged_fields["grasp_center_shifts"].pop(tid, None)
                merged_fields["cup_observations"][tid] = analyze_cup_observation(corrected, oblique_fit=fit)
                oblique_fits[tid] = fit
                res_lat_notes.append(
                    f"#{tid} 잔여 사선3D {fit.profile or fit.family} IoU={fit.iou:.3f} "
                    f"높이후보={fit.height_range_cm}cm 가림={fit.occluded_frac:.1%} 모호={fit.ambiguous} {fit.elapsed_ms:.2f}ms"
                )
        # CLIP이 재질을 정한 물체는 latent 강등 표시를 지운다(source도 yolo_v10이 아니게 되어 stage_select 강등 분기와 무관).
        demoted_ids = frozenset(demoted_ids - judged_ids)

        overlaps = _compute_footprint_overlaps(merged_fields["footprints_cm"])
        for obj in merged_objects:
            overlaps.setdefault(int(obj.track_id), [])

        out_batch = HybridDetectionBatch(
            objects=merged_objects,
            boxes_px=merged_fields["boxes_px"],
            crops_bgr=merged_fields["crops_bgr"],
            masks_px=merged_fields["masks_px"],
            footprints_cm=merged_fields["footprints_cm"],
            grasp_axes_px=merged_fields["grasp_axes_px"],
            overlaps=overlaps,
            cup_observations=merged_fields["cup_observations"],
            grasp_center_shifts=merged_fields["grasp_center_shifts"],
            latent_results=merged_fields["latent_results"],
            latent_notes=(
                list(yolo_batch.latent_notes)
                + esc_notes
                + res_lat_notes
                + [f"yolo_clip 융합: yolo={len(escalated)}, yoloe_residual={len(residual_objs)}"]
                + judge_notes
            ),
            sheet_overlap_cm2=merged_fields["sheet_overlap_cm2"],
            sheet_filter_notes=list(yolo_batch.sheet_filter_notes) + res_sheet_notes,
            rim_hints_cm=merged_fields["rim_hints_cm"],
            raw_material_evidence=merged_fields["raw_material_evidence"],
            arm_mask_reason=yolo_batch.arm_mask_reason,
            arm_occluded_ids=frozenset(arm_occluded_ids),
            latent_demoted_ids=demoted_ids,
            oblique_fits=oblique_fits,
        )
        free_cfg = getattr(self.yolo, "free_box_cfg", None)
        refit_ids = set(gate_stripped_new)
        if free_cfg and free_cfg.get("test2_all_cartons", False):
            # 2026-12-12 Task2 실기: 다른 조 세운 분홍 팩이 이름 없이도 우리 팩 규격(3.5x5.0x12cm)으로 나왔다(YOLO carton 기본 치수).
            # Test2의 종이 상자는 전부 실측 맞춤 치수를 쓴다.
            refit_ids |= {int(o.track_id) for o in out_batch.objects
                          if o.material == "paper" and o.kind == "carton" and not getattr(o, "known_object", "")}
        if free_cfg and free_cfg.get("enabled", False) and refit_ids:
            # 관문 불통과로 상자가 된 물체는 Task1 규격 치수가 남아 있다 → 보정 투영 직육면체로 치수를 다시 맞춘다.
            from .free_box_fit import refit_boxes

            refit_boxes(out_batch, self.yolo.pixel_to_robot_plane, self.yolo.robot_to_pixel_3d, free_cfg,
                        track_ids=sorted(refit_ids))
        if self.single_judge:
            out_batch.latent_notes.extend(assign_soft_vinyl_kind(out_batch.objects))
        out_batch.latent_notes.extend(apply_test2_task1_name_rules(
            out_batch.objects, dict(load_json_config("vision.json").get("test2_shape_to_task1_rules") or {})))
        return out_batch


def assign_soft_vinyl_kind(objects: List[Any]) -> List[str]:
    """종류 없는 비닐(YOLOE 잔여·재질이 바뀐 물체)을 Task1 묶은 비닐(vinyl_bundle/mound, 중앙 감싸기) 규칙으로 보낸다(제자리 수정).

    2026-12-12 Task2 실기(사실): 묶은 흰 비닐이 종류 없이 '납작(flat)' 비닐로 남아 초코파이 이름 규칙을 받았고, 사용자가
    "초코파이 아니고 그냥 비닐", "task1과 형상이 거의 같은데 왜 중앙을 안 잡나"라고 지적했다. 납작 봉지(snack_bag)는 YOLO가
    봉지로 본 것만 남기고, 나머지 무른 비닐은 Task1 묶은 비닐 행(grasp_table vinyl_bundle/mound → center_enclose)을 쓴다.
    """
    notes: List[str] = []
    for i, obj in enumerate(objects):
        if obj.material != "vinyl" or obj.kind or getattr(obj, "known_object", ""):
            continue
        objects[i] = replace(obj, kind="vinyl_bundle", posture="mound")
        notes.append(f"#{obj.track_id} 종류 없는 비닐({obj.posture}) → 묶은 비닐 규칙(vinyl_bundle/mound, 중앙 감싸기)")
    return notes


def apply_test2_task1_name_rules(objects: List[Any], cfg: Dict[str, Any]) -> List[str]:
    """Test2 새 물체 중 형상이 Task1 물체와 같은 것에 Task1 이름 규칙(known_object)을 붙인다(제자리 수정, 메모 반환).

    2026-12-12 사용자 지시: 'task2에서 새로운 물체가 나와도 형상이 task1과 비슷한 물체들을 최대한 맵핑해서 룰을 적용'.
    치수는 카메라 맞춤 추정값을 그대로 둔다(규격 덮어쓰기 없음). 규칙은 `vision.json test2_shape_to_task1_rules.rules`
    (재질 필수, 종류·자세는 지정 시만 검사). 이미 이름이 있는 물체는 건드리지 않는다.
    """
    notes: List[str] = []
    if not cfg.get("enabled", False):
        return notes
    for i, o in enumerate(objects):
        if getattr(o, "known_object", ""):
            continue
        for rule in cfg.get("rules") or ():
            if o.material != rule.get("material"):
                continue
            if rule.get("kinds") and o.kind not in rule["kinds"]:
                continue
            if rule.get("postures") and o.posture not in rule["postures"]:
                continue
            objects[i] = replace(o, known_object=str(rule["task1_name"]))
            notes.append(f"#{o.track_id} {o.material}/{o.kind or '-'}/{o.posture} → Task1 '{rule['task1_name']}' 잡기 규칙 "
                         f"(추정 치수 {o.width_cm:.1f}x{o.length_cm:.1f}x{o.height_cm:.1f}cm)")
            break
    return notes

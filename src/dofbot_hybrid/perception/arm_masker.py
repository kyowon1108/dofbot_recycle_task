"""이동 중인 DOFBOT 로봇팔을 Virtual Nadir 평면에서 가려 오검출을 막는 마스크 생성기.

두 단서를 합친다.
1. **FK 투영 마스크**: 라이브 서보각(`actual_deg` 6축)으로 `kinematics`의 관절점·집게 껍질을 계산하고,
   각 3D 점을 가상 직하방 카메라(`VirtualNadirProjector`) 원근으로 투영해 링크 두께·손목 카메라 브래킷·
   폴링 지연 여유를 더한 두께로 그린다.
2. **시각 보조 마스크**: FK 값이 늦거나(50~150ms) 없을 때를 위해, 작업판 베이스(`arm_zone_mask`)에
   **물리적으로 이어진** 초록 아노다이징 브래킷 + 검은 서보/케이블 연결 성분만 고른다.
   베이스와 떨어진 초록 색종이·초록 비닐은 연결 성분 조건과 색종이 ROI 제외로 절대 지우지 않는다.

실행 환경: Mac Python 3.12 (Pi 실행 코드 아님).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..config import load_json_config
from ..kinematics import arm_points, gripper_low_points_cm, servo_to_real
from .nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector


@dataclass(frozen=True, slots=True)
class ArmOcclusionConfig:
    gripper_dilate_px: int
    freeze_overlap_ratio: float
    match_radius_cm: float
    match_overlap_ratio: float


@lru_cache(maxsize=1)
def load_arm_occlusion_config() -> ArmOcclusionConfig:
    """별도 설정에서 FK 외곽 여유와 지도 대응 문턱을 읽는다."""
    cfg = load_json_config("arm_occlusion.json")
    return ArmOcclusionConfig(
        int(cfg["gripper_dilate_px"]), float(cfg["freeze_overlap_ratio"]),
        float(cfg["match_radius_cm"]), float(cfg["match_overlap_ratio"]),
    )


@dataclass(frozen=True, slots=True)
class ArmSilhouette:
    """동일 영상 좌표계에서의 실루엣과 외곽 여유가 포함된 마스크."""

    core: np.ndarray
    padded: np.ndarray


@dataclass(frozen=True, slots=True)
class ObjectArmSupport:
    mask: np.ndarray
    footprint: np.ndarray


def project_object_arm_support(
    projector: VirtualNadirProjector, polygon_px: Sequence[Sequence[float]] | None,
    footprint_cm: Sequence[Sequence[float]] | None, height_cm: float,
) -> ObjectArmSupport:
    """어안 분할 윤곽과 3D 발자국을 같은 가상 직하방 마스크로 만든다."""
    mask = np.zeros((NADIR_H, NADIR_W), np.uint8)
    fp = np.zeros_like(mask)
    poly = np.asarray(() if polygon_px is None else polygon_px, dtype=float).reshape(-1, 2)
    if len(poly) >= 3 and np.isfinite(poly).all():
        uv = projector.fisheye_pts_to_nadir(poly)
        if np.isfinite(uv).all() and np.max(np.abs(uv)) < np.iinfo(np.int32).max:
            cv2.fillPoly(mask, [np.rint(uv).astype(np.int32)], 1)
    xy = np.asarray(() if footprint_cm is None else footprint_cm, dtype=float).reshape(-1, 2)
    if len(xy) >= 3 and np.isfinite(xy).all() and np.isfinite(height_cm) and 0 <= height_cm < projector.snapshot().c_rob[2]:
        top = projector.robot_xy_to_nadir_px(xy, z_cm=height_cm)
        bottom = projector.robot_xy_to_nadir_px(xy)
        points = np.vstack((top, bottom))
        if np.isfinite(points).all() and np.max(np.abs(points)) < np.iinfo(np.int32).max:
            cv2.fillConvexPoly(fp, cv2.convexHull(np.rint(points).astype(np.int32)), 1)
    return ObjectArmSupport(mask, fp)


def subtract_arm_mask(object_mask: np.ndarray, arm_mask: np.ndarray) -> np.ndarray:
    """형상 적합 전에 동일 좌표계의 팔 픽셀을 제거한다(입력 불변)."""
    if object_mask.ndim != 2 or object_mask.shape != arm_mask.shape:
        raise ValueError("물체 마스크와 팔 마스크의 영상 좌표계가 다릅니다.")
    return np.asarray(object_mask, dtype=bool) & ~np.asarray(arm_mask, dtype=bool)


@dataclass(frozen=True, slots=True)
class _MapObservation:
    payload: Dict[str, Any]
    mask: np.ndarray
    footprint: np.ndarray
    support: np.ndarray

    def distance_to(self, other: _MapObservation) -> float:
        return math.hypot(self.payload["x_cm"] - other.payload["x_cm"], self.payload["y_cm"] - other.payload["y_cm"])


def _hidden_overlap_ratio() -> float:
    """직접 실루엣 겹침을 허용하는 최대 비율(`configs/arm_occlusion.json` hidden_overlap_ratio, 없으면 0)."""
    from ..config import load_json_config
    return float(load_json_config("arm_occlusion.json").get("hidden_overlap_ratio", 0.0))


class OcclusionMap:
    """카메라 프레임마다 갱신하되 팔에 가려진 물체만 직전 안정 기하를 보관한다."""

    def __init__(self) -> None:
        self._stable: list[_MapObservation] = []

    def clear(self) -> None:
        self._stable.clear()

    @staticmethod
    def _observe(payload: Dict[str, Any], projector: VirtualNadirProjector) -> _MapObservation:
        """원본 분할 윤곽과 3D 발자국을 동일한 가상 직하방 픽셀로 옮긴다."""
        p = project_object_arm_support(projector, payload.get("mask_px", ()), payload.get("footprint_cm", ()),
                                       float(payload["height_cm"]))
        return _MapObservation(payload, p.mask, p.footprint, p.mask | p.footprint)

    def update(
        self, objects: Sequence[Dict[str, Any]], projector: VirtualNadirProjector, arm: ArmSilhouette,
    ) -> list[Dict[str, Any]]:
        """가림 물체는 안정 스냅샷으로 바꾸고, 완전 가림은 물체가 사라져도 보존한다."""
        cfg = load_arm_occlusion_config()
        current = [self._observe(dict(o), projector) for o in objects]

        def _reason(obs: _MapObservation) -> str | None:
            # 현재 검출에만 적용한다. 안정 스냅샷에 이 표식이 남으면 가림 해제가 불가능하다.
            if obs.payload.get("arm_mask_subtracted"):
                return "arm_mask_subtracted"
            area = np.count_nonzero(obs.support)
            # 2026-12-11 실기: 팔 옆 세운 팩(높이 12cm) 투영이 실루엣에 1.2%만 닿아도 고정돼 대상에서 빠졌다.
            # 직접 겹침도 비율이 hidden_overlap_ratio(arm_occlusion.json)를 넘을 때만 가림으로 본다(0이면 기존 동작).
            core_ratio = np.count_nonzero(obs.support & arm.core) / area if area else 1.0
            direct_ok = core_ratio <= _hidden_overlap_ratio()
            if np.any(obs.mask & arm.core) and not direct_ok:
                return "arm_mask_overlap"
            if np.any(obs.footprint & arm.core) and not direct_ok:
                return "arm_footprint_overlap"
            if area and np.count_nonzero(obs.support & arm.padded) / area >= cfg.freeze_overlap_ratio:
                return "arm_overlap_ratio"
            return None

        prev_reasons = [_reason(o) for o in self._stable]
        curr_reasons = [_reason(o) for o in current]
        pairs: list[tuple[bool, float, bool, int, int]] = []
        for i, prev in enumerate(self._stable):
            for j, obs in enumerate(current):
                dist = prev.distance_to(obs)
                same_id = prev.payload["track_id"] == obs.payload["track_id"]
                if dist <= cfg.match_radius_cm:
                    pairs.append((False, dist, not same_id, i, j))
                elif curr_reasons[j]:
                    smaller = min(np.count_nonzero(prev.support), np.count_nonzero(obs.support))
                    if smaller and np.count_nonzero(prev.support & obs.support) / smaller >= cfg.match_overlap_ratio:
                        pairs.append((True, dist, not same_id, i, j))
        seen_prev: set[int] = set()
        matched: dict[int, int] = {}
        for _, _, _, i, j in sorted(pairs):
            if i not in seen_prev and j not in matched:
                seen_prev.add(i)
                matched[j] = i

        stable: list[_MapObservation] = []
        shown: list[Dict[str, Any]] = []
        for j, obj in enumerate(current):
            i = matched.get(j)
            reason = curr_reasons[j] or (prev_reasons[i] if i is not None else None)
            if reason is None:
                stable.append(obj)
                shown.append(dict(obj.payload, map_frozen=False, map_frozen_reason=None))
            elif i is not None:
                previous = self._stable[i]
                stable.append(previous)
                shown.append(dict(previous.payload, map_frozen=True, map_frozen_reason=reason,
                                  map_frozen_observed_track_id=obj.payload["track_id"]))
            # 안정 기준이 없는 가림 물체는 잘못된 3D 추정을 새 지도에 넣지 않는다.
        for i, previous in enumerate(self._stable):
            if i not in seen_prev and prev_reasons[i]:
                stable.append(previous)
                shown.append(dict(previous.payload, map_frozen=True, map_frozen_reason="arm_occluded_missing"))
        # 검출 ID를 재사용하는 프레임에서도 3D와 카메라 표시가 서로 같은 물체를 가리키게 한다.
        used = {o["track_id"] for o in shown if not o["map_frozen"]}
        for obj in (o for o in shown if o["map_frozen"]):
            tid = obj["track_id"]
            if tid in used:
                tid = -abs(tid) - 1
                while tid in used:
                    tid -= 1
                obj["track_id"] = tid
            used.add(tid)
        self._stable = stable
        return shown


@dataclass(frozen=True)
class ArmMaskConfig:
    """로봇팔 마스크 치수·색 임계값.

    숫자 근거(2026-12-09 `experiments/20261209_perception_drop_fix/` 실측):
    - `link_half_width_cm=2.4`: DOFBOT 링크 브래킷 폭 약 4.2cm + 케이블 여유(반폭 2.4cm).
    - `wrist_half_width_cm=2.8`: 손목 카메라 브래킷이 손목 링크 옆으로 돌출.
    - `latency_margin_cm=1.8`: 상태 폴링 지연 150ms × 손끝 속도 약 12cm/s(추정).
      링크 팽창 반경 = 2.4 + 1.8 = 4.2cm, 손목 = 4.6cm (작업 지시서 권고 4.2~5.0cm 범위).
      FK 투영 정합은 원본 에피소드 210프레임 오버레이(`arm_diag/grid_*.jpg`)로 육안 확인.
    - `reject_overlap=0.30`: 제안 마스크 면적의 30% 이상이 팔 마스크 위면 팔 오검출로 기각.
    - 시각 마스크 HSV(`diag_arm_color.py` 실측, 팔 FK 심선 ±1cm 화소 vs FK 밖 매트):
      초록 브래킷 H 70~92·S≥120·V≥60 → 팔 8.6%, 매트 0.13%. 검은 서보는 매트와 색으로 분리 불가
      (팔 V 33~52·H 90~100 vs 매트 V 41~65·H 96~100)라 쓰지 않고, 초록 사슬 주변 `visual_margin_cm`로 덮는다.
    """

    link_half_width_cm: float = 2.4
    wrist_half_width_cm: float = 2.8
    latency_margin_cm: float = 1.8
    samples_per_cm: float = 1.5
    reject_overlap: float = 0.30
    green_hsv_lo: Tuple[int, int, int] = (70, 120, 60)
    green_hsv_hi: Tuple[int, int, int] = (92, 255, 255)
    visual_seed_dilate_cm: float = 1.2
    visual_chain_step_cm: float = 2.5
    visual_chain_max_iter: int = 10
    visual_margin_cm: float = 2.2
    visual_min_green_cm2: float = 6.0
    visual_max_reach_cm: float = 36.0
    fk_visual_band_cm: float = 3.0

    @classmethod
    def from_mapping(cls, data: Optional[Mapping[str, Any]]) -> "ArmMaskConfig":
        from .tuning import dataclass_from_mapping

        return dataclass_from_mapping(cls, data)


@dataclass
class ArmMaskResult:
    """프레임 1장의 팔 마스크 결과(Virtual Nadir bool 마스크)."""

    mask: np.ndarray
    fk_mask: np.ndarray
    visual_mask: np.ndarray
    source: str = "none"  # "none" | "fk" | "visual" | "fk+visual"
    arm_busy: bool = False
    notes: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def any(self) -> bool:
        return bool(self.mask.any())

    def overlap_ratio(self, mask: np.ndarray) -> float:
        """`mask` 면적 중 팔 마스크와 겹친 비율."""
        area = int(np.count_nonzero(mask))
        if area == 0 or not self.mask.any():
            return 0.0
        return float(np.count_nonzero(mask & self.mask)) / float(area)


class RobotArmMasker:
    """FK 투영 + 베이스 연결 시각 성분으로 로봇팔 Nadir 마스크를 만든다."""

    def __init__(self, projector: VirtualNadirProjector, config: Optional[ArmMaskConfig] = None) -> None:
        self.projector = projector
        self.cfg = config or ArmMaskConfig()
        self._cm_per_px_z0 = float(projector.cm_per_px_z0)
        r_base = np.hypot(projector.x_z0_cm, projector.y_z0_cm)
        self._reach_mask = r_base <= float(self.cfg.visual_max_reach_cm)
        self._sheet_guard = (
            cv2.dilate(projector.sheet_union_mask.astype(np.uint8), self._disk_px(0.6)) > 0
            if projector.sheet_union_mask.any()
            else np.zeros((NADIR_H, NADIR_W), dtype=bool)
        )
        self._seed = cv2.dilate(projector.arm_zone_mask.astype(np.uint8), self._disk_px(self.cfg.visual_seed_dilate_cm)) > 0

    # ------------------------------------------------------------------ 공용 유틸
    def _px(self, cm: float, z_cm: float = 0.0) -> float:
        """높이 `z_cm` 평면에서 `cm` 길이의 Nadir 화소 길이(현재 보정의 가상 초점 기준)."""
        state = self.projector.snapshot()
        dz = max(1.0, float(state.c_rob[2]) - float(z_cm))
        return float(cm) * state.fx / dz

    def _disk_px(self, cm: float) -> np.ndarray:
        r = max(1, int(round(self._px(cm))))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    def _project(self, pts_xyz_cm: np.ndarray) -> np.ndarray:
        """로봇 3D 점 (N, 3) cm → Nadir 화소 (N, 2) (점마다 자기 높이로 원근 투영, 현재 보정의 가상 핀홀)."""
        pts = np.asarray(pts_xyz_cm, dtype=np.float64).reshape(-1, 3)
        state = self.projector.snapshot()
        dz = np.maximum(1.0, float(state.c_rob[2]) - pts[:, 2])
        u = state.cx + state.fx * (pts[:, 0] - float(state.c_rob[0])) / dz
        v = state.cy - state.fy * (pts[:, 1] - float(state.c_rob[1])) / dz
        return np.column_stack([u, v])

    @staticmethod
    def _valid_joints(arm_joints_deg: Optional[Sequence[Optional[float]]]) -> Optional[Tuple[float, ...]]:
        if arm_joints_deg is None:
            return None
        try:
            vals = [float(v) for v in list(arm_joints_deg)[:6]]  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if len(vals) < 5 or not all(np.isfinite(vals)):
            return None
        if len(vals) == 5:
            vals.append(40.0)
        return tuple(vals)

    # ------------------------------------------------------------------ 1. FK 투영
    def link_polyline_cm(self, servo_deg: Sequence[float]) -> np.ndarray:
        """베이스 원점→J2→J3→J4→J5→손끝 3D 폴리라인 (N, 3) cm."""
        real = servo_to_real(list(servo_deg)[:6])
        pts_m, _ = arm_points(real)
        return np.vstack([np.zeros((1, 3)), np.asarray(pts_m, dtype=np.float64) * 100.0])

    def gripper_silhouette(self, servo_deg: Sequence[float], *, fisheye: bool = False) -> ArmSilhouette:
        """J5·J6 실측과 NPZ 몸체/손가락 껍질을 현재 보정으로 투영한다."""
        real = servo_to_real(list(servo_deg)[:6])
        points_cm, _, _ = gripper_low_points_cm(real)
        with self.projector.using_snapshot() as state:
            if fisheye:
                depth = (points_cm @ state.r_mat.T + state.t_vec.ravel())[:, 2]
                visible = points_cm[depth > 0]
                uv = cv2.fisheye.projectPoints(
                    visible.reshape(-1, 1, 3), state.r_vec, state.t_vec,
                    self.projector.k_mat, self.projector.d_vec,
                )[0].reshape(-1, 2) if len(visible) >= 3 else np.empty((0, 2))
                out = np.zeros((self.projector.img_h, self.projector.img_w), dtype=np.uint8)
            else:
                uv = self.projector.robot_xyz_to_nadir_px(points_cm[points_cm[:, 2] < state.c_rob[2]])
                out = np.zeros((NADIR_H, NADIR_W), dtype=np.uint8)
            if len(uv) >= 3 and np.isfinite(uv).all():
                hull = cv2.convexHull(np.rint(uv).astype(np.int32))
                cv2.fillConvexPoly(out, hull, 1)
            pad = load_arm_occlusion_config().gripper_dilate_px
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
            valid = True if fisheye else state.valid_fov_mask
            return ArmSilhouette((out > 0) & valid, (cv2.dilate(out, kernel) > 0) & valid)

    def _link_mask(self, servo_deg: Sequence[float], *, margin_cm: float) -> np.ndarray:
        """베이스부터 J5까지만 그린다. J5 이후는 집게 껍질이 담당한다."""
        cfg = self.cfg
        out = np.zeros((NADIR_H, NADIR_W), dtype=np.uint8)
        poly = self.link_polyline_cm(servo_deg)[:-1]
        n_seg = len(poly) - 1
        for k in range(n_seg):
            p0, p1 = poly[k], poly[k + 1]
            # J4→J5에는 손목 카메라 브래킷이 돌출한다.
            half_w = cfg.wrist_half_width_cm if k == n_seg - 1 else cfg.link_half_width_cm
            r_cm = half_w + margin_cm
            seg_len = float(np.linalg.norm(p1 - p0))
            n_s = max(2, int(np.ceil(seg_len * cfg.samples_per_cm)) + 1)
            ts = np.linspace(0.0, 1.0, n_s)
            pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
            uv = self._project(pts)
            for (u, v), z in zip(uv, pts[:, 2]):
                rad = int(round(self._px(r_cm, z_cm=float(z))))
                cv2.circle(out, (int(round(u)), int(round(v))), max(1, rad), 1, -1)
            # 샘플 원 사이 틈을 없애기 위해 같은 두께 선분으로 잇는다.
            z_mid = float(0.5 * (p0[2] + p1[2]))
            th = max(2, int(round(2.0 * self._px(r_cm, z_cm=z_mid))))
            cv2.line(out, tuple(int(round(c)) for c in uv[0]), tuple(int(round(c)) for c in uv[-1]), 1, th)

        return (out > 0) & self.projector.valid_fov_mask

    def fk_silhouette(self, servo_deg: Sequence[float]) -> ArmSilhouette:
        """지도 가림 판단용 기하 실루엣과 지연 여유를 구분한다."""
        with self.projector.using_snapshot():
            gripper = self.gripper_silhouette(servo_deg)
            core = self._link_mask(servo_deg, margin_cm=0.0) | gripper.core
            padded = self._link_mask(servo_deg, margin_cm=self.cfg.latency_margin_cm) | gripper.padded
            return ArmSilhouette(core, padded)

    def fk_mask(self, servo_deg: Sequence[float]) -> np.ndarray:
        """기존 Nadir 검출 경로에 집게·손목 FK 마스크를 공급한다."""
        with self.projector.using_snapshot():
            gripper = self.gripper_silhouette(servo_deg)
            return self._link_mask(servo_deg, margin_cm=self.cfg.latency_margin_cm) | gripper.padded

    # ------------------------------------------------------------------ 2. 시각 보조
    def green_candidates(self, nadir_bgr: np.ndarray) -> np.ndarray:
        """초록 아노다이징 브래킷 후보 화소 (색종이 ROI·도달 반경 밖 제외)."""
        cfg = self.cfg
        hsv = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, np.array(cfg.green_hsv_lo, np.uint8), np.array(cfg.green_hsv_hi, np.uint8)) > 0
        return green & self.projector.valid_fov_mask & self._reach_mask & (~self._sheet_guard)

    def visual_mask(self, nadir_bgr: np.ndarray, *, extra_seed: Optional[np.ndarray] = None) -> np.ndarray:
        """작업판 베이스(`arm_zone_mask`)에서 시작해 초록 브래킷 성분을 사슬처럼 따라간 팔 마스크.

        - 한 번에 `visual_chain_step_cm` 이내로 이어진 초록 성분만 더한다(서보·케이블 틈을 건너는 폭).
        - 베이스와 이어지지 않은 초록 색종이·비닐·라벨은 시작점이 없어 절대 포함되지 않는다.
        - 팔이 접혀 있으면(베이스 밖 초록 면적 < `visual_min_green_cm2`) 빈 마스크를 돌려
          베이스 근처 실물을 지우지 않는다.
        - 최종 마스크는 초록 사슬을 `visual_margin_cm`만큼 팽창해 사이의 검은 서보·케이블을 덮는다.
        """
        cfg = self.cfg
        empty = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        green = self.green_candidates(nadir_bgr)
        if extra_seed is not None and extra_seed.any():
            # FK가 있으면 시각 사슬은 FK 주변 지연 띠 안에서만 찾는다(초록 라벨 병 등 실물 보호).
            green &= cv2.dilate(extra_seed.astype(np.uint8), self._disk_px(cfg.fk_visual_band_cm)) > 0
        if not green.any():
            return empty
        green_u8 = cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_cc, lbls = cv2.connectedComponents(green_u8, connectivity=8)
        if n_cc <= 1:
            return empty
        reached = self._seed.copy() if extra_seed is None else (self._seed | extra_seed.astype(bool))
        chain = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        step_k = self._disk_px(cfg.visual_chain_step_cm)
        taken: set = set()
        for _ in range(int(cfg.visual_chain_max_iter)):
            grow = cv2.dilate(reached.astype(np.uint8), step_k) > 0
            ids = set(int(v) for v in np.unique(lbls[grow & (green_u8 > 0)]) if v > 0) - taken
            if not ids:
                break
            taken |= ids
            new = np.isin(lbls, list(ids))
            chain |= new
            reached |= new
        if not chain.any():
            return empty
        green_out_px = int(np.count_nonzero(chain & (~self.projector.arm_zone_mask)))
        if green_out_px * (self._cm_per_px_z0 ** 2) < cfg.visual_min_green_cm2:
            return empty
        filled = cv2.dilate(chain.astype(np.uint8), self._disk_px(cfg.visual_margin_cm)) > 0
        # 팽창이 색종이 ROI까지 번지지 않게 다시 막는다(색종이 위 물체 보호).
        return filled & (~self._sheet_guard) & self.projector.valid_fov_mask

    # ------------------------------------------------------------------ 결합
    def build(
        self,
        nadir_bgr: Optional[np.ndarray],
        *,
        arm_joints_deg: Optional[Sequence[Optional[float]]] = None,
        arm_busy: bool = False,
        use_visual: bool = True,
    ) -> ArmMaskResult:
        """FK(있으면) ∪ 시각 보조 마스크를 합쳐 `ArmMaskResult`를 만든다."""
        empty = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        notes = []
        joints = self._valid_joints(arm_joints_deg)
        fk = self.fk_mask(joints) if joints is not None else empty
        if arm_joints_deg is not None and joints is None:
            notes.append("arm_joints_deg 무효(None/NaN 포함) → 시각 마스크만 사용")
        vis = empty
        if use_visual and nadir_bgr is not None:
            vis = self.visual_mask(nadir_bgr, extra_seed=fk if fk.any() else None)
        mask = fk | vis
        src = "+".join(s for s, m in (("fk", fk), ("visual", vis)) if m.any()) or "none"
        return ArmMaskResult(mask=mask, fk_mask=fk, visual_mask=vis, source=src, arm_busy=bool(arm_busy), notes=tuple(notes))

    def empty_result(self) -> ArmMaskResult:
        empty = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        return ArmMaskResult(mask=empty, fk_mask=empty, visual_mask=empty)

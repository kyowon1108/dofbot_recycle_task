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

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..kinematics import arm_points, gripper_low_points_cm, servo_to_real
from .nadir_geometry import NADIR_FX, NADIR_H, NADIR_W, VirtualNadirProjector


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
        self._cm_per_px_z0 = float(projector.c_rob[2]) / NADIR_FX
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
        """높이 `z_cm` 평면에서 `cm` 길이의 Nadir 화소 길이."""
        dz = max(1.0, float(self.projector.c_rob[2]) - float(z_cm))
        return float(cm) * NADIR_FX / dz

    def _disk_px(self, cm: float) -> np.ndarray:
        r = max(1, int(round(self._px(cm))))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    def _project(self, pts_xyz_cm: np.ndarray) -> np.ndarray:
        """로봇 3D 점 (N, 3) cm → Nadir 화소 (N, 2) (점마다 자기 높이로 원근 투영)."""
        pts = np.asarray(pts_xyz_cm, dtype=np.float64).reshape(-1, 3)
        dz = np.maximum(1.0, float(self.projector.c_rob[2]) - pts[:, 2])
        u = 380.0 + NADIR_FX * (pts[:, 0] - float(self.projector.c_rob[0])) / dz
        v = 330.0 - NADIR_FX * (pts[:, 1] - float(self.projector.c_rob[1])) / dz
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

    def fk_mask(self, servo_deg: Sequence[float]) -> np.ndarray:
        """서보각 6개(도) → 링크 두께·지연 여유를 반영한 팔 Nadir 마스크."""
        cfg = self.cfg
        out = np.zeros((NADIR_H, NADIR_W), dtype=np.uint8)
        poly = self.link_polyline_cm(servo_deg)
        n_seg = len(poly) - 1
        for k in range(n_seg):
            p0, p1 = poly[k], poly[k + 1]
            # 마지막 두 구간(J4→J5 손목, J5→손끝)은 손목 카메라 브래킷 돌출을 반영해 더 두껍게 본다.
            half_w = cfg.wrist_half_width_cm if k >= n_seg - 2 else cfg.link_half_width_cm
            r_cm = half_w + cfg.latency_margin_cm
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

        # 집게(몸체+손가락) 실제 볼록 껍질을 높이별 원근 투영 후 지연 여유만큼 팽창
        real = servo_to_real(list(servo_deg)[:6])
        hull_cm, _, _ = gripper_low_points_cm(real)
        if len(hull_cm) >= 3:
            uv_h = self._project(hull_cm)
            hull = cv2.convexHull(np.round(uv_h).astype(np.int32).reshape(-1, 1, 2))
            g = np.zeros_like(out)
            cv2.fillConvexPoly(g, hull, 1)
            z_h = float(np.median(hull_cm[:, 2]))
            g = cv2.dilate(g, cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * int(round(self._px(cfg.latency_margin_cm, z_h))) + 1,) * 2))
            out |= g
        return (out > 0) & self.projector.valid_fov_mask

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

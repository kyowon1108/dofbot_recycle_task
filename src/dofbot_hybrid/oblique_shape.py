"""비스듬한 위 카메라 한 장에서 물체의 바닥 위치·바닥 치수·높이·자세를 3D 원형 맞춤으로 구한다(2026-12-11).

## 기하(코드로 확인한 사실)
- `LiveRibbonDetector.pixel_to_robot_plane(px, z_cm=0)`과 `VirtualNadirProjector.nadir_pts_to_robot_xy(px, z_cm=0)`은 둘 다
  화소 광선(어안 왜곡을 푼 뒤)을 카메라 중심 C=(Cx, Cy, Cz)에서 쏘아 z=0 평면과 만나는 점을 준다. 가상 직하방 화면은
  카메라 중심을 그대로 두고 회전만 바꾼 정류(`r_rect = R_ROB_TO_VIRT @ R^T`)라, 어느 경로든 "z=0 투영"은 C를 중심으로 한
  중심 투영이다.
- 따라서 3D 점 X=(x, y, z)(z<Cz)가 마스크에 찍히는 z=0 투영 위치는
      π(X) = C_xy + k(z)·(X_xy − C_xy),   k(z) = Cz / (Cz − z)                          (식 1)
  바닥 점(z=0)은 제자리, 높이 z인 점은 카메라 발밑점 C_xy에서 멀어지는 방사 방향으로 (k−1)·|X_xy − C_xy|만큼 밀린다.
  즉 바닥에서 수평 거리 d인 점의 높이 h 위 점은 z=0 투영에서 d·h/(Cz − h)만큼 늘어난다(지시서의 핀홀 관계와 같다).
- 수직 기둥(직육면체·원기둥처럼 바닥 모양 F를 위로 민 물체)의 z=0 투영은 ∪_{t∈[1,k(h)]} (C + t(F − C)) 이고,
  F가 볼록이면 이것은 hull(F ∪ k(h)F)와 같다(볼록 결합을 다시 쓰면 t가 [1,k] 안에 남는다). 두 닮은꼴(F, kF)의
  공통 바깥 접선은 닮음 중심 C_xy를 지나므로, 실루엣의 양옆 변은 C_xy에서 나온 방사선 위에 있고, 카메라 쪽 가장자리는
  F의 카메라 쪽 경계(= 바닥 접촉선), 먼 쪽 가장자리는 kF의 먼 쪽 경계다. 그래서 높이 h를 가정하면 먼 쪽 사슬만
  C_xy 쪽으로 1/k 배 당겨(`_unstretch`) 바닥 모양을 되찾을 수 있다.
- 옆으로 누운 원통이나 둔덕(공·봉지)은 카메라 쪽 실루엣 가장자리가 바닥이 아니라 몸통 중간 높이의 접선점에서 나온다.
  그래서 이런 물체는 식 1로 3D 원형 표본점을 직접 투영해(볼록 껍질) 마스크와 겹침(IoU)을 비교한다.

## 방법
원형 4종(box: 직육면체, cyl_up: 선 원기둥/원뿔대, cyl_lying: 누운 원기둥/원뿔대, mound: 바닥에 놓인 타원체 둔덕)마다
(1) 높이 h 격자를 훑어 `_unstretch`(기둥) 또는 h/2 평면 재투영(누운 원통·둔덕)으로 초기값을 만들고,
(2) 모든 모수를 패턴 탐색으로 다듬어 z=0 투영 IoU를 최대화한 뒤, (3) 재질 사전 가산점을 더해 가장 잘 맞는 원형을 고른다.
다른 물체 마스크가 덮은 칸(가림)과 화면 밖 칸은 IoU 계산에서 뺀다(모르는 칸).
출력 바닥 치수는 3D 원형을 바닥에 수직으로 내린 발자국(위에서 본 점유 윤곽)이다. 상수는 `configs/oblique_view.json`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import load_json_config

FAMILIES: Tuple[str, ...] = ("box", "cyl_up", "cyl_lying", "mound")


def camera_tilt_deg(r_robot_to_cam: np.ndarray) -> float:
    """광축(로봇 좌표)과 연직 아래 방향 사이 각(도). 보정 파일 `tilt_deg`와 같은 정의(직하방 4.07°, 현재 33.32°)."""
    axis = np.asarray(r_robot_to_cam, dtype=float).reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
    cosang = float(-axis[2] / max(np.linalg.norm(axis), 1e-12))
    return float(math.degrees(math.acos(max(-1.0, min(1.0, cosang)))))


@dataclass(frozen=True, slots=True)
class ObliqueViewConfig:
    """`configs/oblique_view.json` 검증 설정(키 설명·근거는 파일의 `_basis`)."""

    enabled: bool
    min_tilt_deg: float
    raster_px: int
    raster_margin_cm: float
    height_scan_cm: Tuple[float, float, float]
    refine_iters: int
    min_fit_iou: float
    family_tie_iou: float
    height_ambiguity_iou: float
    tall_ratio: float
    mound_mid_height_ratio: float
    cyl_taper_ratio_range: Tuple[float, float]
    bounds_cm: Mapping[str, Tuple[float, float]]
    material_bonus: Mapping[str, Mapping[str, float]]
    border_px: float
    samples: Mapping[str, int]
    height_policy: Mapping[str, float]
    prior_min_iou: Mapping[str, float]
    prior_max_iou_loss: Mapping[str, float]
    max_hidden_frac: float
    min_silhouette_solidity: float
    refine_seeds: int
    refine_steps: Mapping[str, tuple[float, ...]]
    cup_posture_iou_margin: float
    cup_posture_support: float

    @staticmethod
    def from_mapping(raw: Mapping[str, Any]) -> "ObliqueViewConfig":
        scan = tuple(float(v) for v in raw["height_scan_cm"])
        if len(scan) != 3 or not (0.0 < scan[0] < scan[1] and scan[2] > 0.0):
            raise ValueError(f"oblique_view.height_scan_cm은 [최소, 최대, 간격]이어야 합니다: {raw['height_scan_cm']!r}")
        bounds = {str(k): (float(v[0]), float(v[1])) for k, v in raw["bounds_cm"].items() if not str(k).startswith("_")}
        bonus = {
            str(m): {str(f): float(b) for f, b in fams.items() if not str(f).startswith("_")}
            for m, fams in raw["material_bonus"].items()
            if not str(m).startswith("_")
        }
        taper = tuple(float(v) for v in raw["cyl_taper_ratio_range"])
        cfg = ObliqueViewConfig(
            enabled=bool(raw["enabled"]),
            min_tilt_deg=float(raw["min_tilt_deg"]),
            raster_px=int(raw["raster_px"]),
            raster_margin_cm=float(raw["raster_margin_cm"]),
            height_scan_cm=(scan[0], scan[1], scan[2]),
            refine_iters=int(raw["refine_iters"]),
            min_fit_iou=float(raw["min_fit_iou"]),
            family_tie_iou=float(raw["family_tie_iou"]),
            height_ambiguity_iou=float(raw["height_ambiguity_iou"]),
            tall_ratio=float(raw["tall_ratio"]),
            mound_mid_height_ratio=float(raw["mound_mid_height_ratio"]),
            cyl_taper_ratio_range=(taper[0], taper[1]),
            bounds_cm=bounds,
            material_bonus=bonus,
            border_px=float(raw["border_px"]),
            samples={str(k): int(v) for k, v in raw["samples"].items() if not str(k).startswith("_")},
            height_policy={str(k): float(v) for k, v in raw["height_policy"].items() if not str(k).startswith("_")},
            prior_min_iou={str(k): float(v) for k, v in raw["prior_min_iou"].items()},
            prior_max_iou_loss={str(k): float(v) for k, v in raw["prior_max_iou_loss"].items()},
            max_hidden_frac=float(raw["max_hidden_frac"]),
            min_silhouette_solidity=float(raw["min_silhouette_solidity"]),
            refine_seeds=int(raw["refine_seeds"]),
            refine_steps={k: tuple(map(float, v)) for k, v in raw["refine_steps"].items()},
            cup_posture_iou_margin=float(raw["cup_posture_iou_margin"]),
            cup_posture_support=float(raw["cup_posture_support"]),
        )
        if cfg.raster_px < 24 or cfg.refine_iters < 1 or cfg.refine_seeds < 1:
            raise ValueError("oblique_view.raster_px >= 24, refine_iters와 refine_seeds >= 1 이어야 합니다.")
        if not (0.0 <= cfg.mound_mid_height_ratio <= 0.5):
            raise ValueError("oblique_view.mound_mid_height_ratio는 0~0.5여야 합니다.")
        return cfg


def load_oblique_view_config() -> ObliqueViewConfig:
    return ObliqueViewConfig.from_mapping(load_json_config("oblique_view.json"))


def oblique_mode_active(r_robot_to_cam: np.ndarray, cfg: Optional[ObliqueViewConfig] = None) -> bool:
    """설정이 켜져 있고 보정의 기울기가 `min_tilt_deg` 이상이면 비스듬 시점 경로를 쓴다(작으면 기존 직하방 경로 그대로)."""
    c = cfg if cfg is not None else load_oblique_view_config()
    return bool(c.enabled) and camera_tilt_deg(r_robot_to_cam) >= float(c.min_tilt_deg)


@dataclass(frozen=True, slots=True)
class ShapePrior:
    """색이 아닌 실물 규격으로 제한한 후보. 고정하는 모수와 값만 지정한다."""

    label: str
    family: str
    fixed: tuple[tuple[int, float], ...]


@dataclass(frozen=True, slots=True)
class ShapeFit:
    """한 물체의 3D 원형 맞춤 결과(로봇 좌표 cm, 모두 실제 바닥 기준)."""

    family: str
    params: Tuple[float, ...]
    iou: float
    height_cm: float
    cx_cm: float
    cy_cm: float
    width_cm: float
    length_cm: float
    yaw_deg: float  # 집게 yaw = 단축(폭) 방향 각도, `_rect_geometry`와 같은 정의
    u_min: Tuple[float, float]
    u_maj: Tuple[float, float]
    footprint_cm: Tuple[Tuple[float, float], ...]  # 위에서 본 점유 윤곽(원형을 바닥에 수직으로 내린 것)
    tall: bool  # 높이가 바닥 긴 변×tall_ratio 이상(서 있음)
    scores: Mapping[str, float]  # 원형별 최고 IoU(가산점 전)
    height_range_cm: Tuple[float, float]  # 선택 원형의 IoU가 최고-height_ambiguity_iou 이상인 높이 구간
    occluded_frac: float  # 실루엣 주변에서 다른 물체·화면 밖으로 모르는 칸 비율
    elapsed_ms: float
    silhouette_z0: Tuple[Tuple[float, float], ...] = ()
    profile: str = ""
    ambiguous: bool = False
    direction_ambiguous: bool = False

    @property
    def posture(self) -> str:
        if self.family == "cyl_lying":
            return "lying"
        if self.family == "cyl_up":
            return "inverted" if self.profile == "cup_inverted" else "standing"
        if self.family == "box":
            return "standing" if self.tall else "lying"
        return "mound"

    def outline_points_3d(self, cam_cm: Sequence[float], cfg: ObliqueViewConfig) -> np.ndarray:
        """그림용 3D 표본점 (M, 3)."""
        gen = _GENERATORS[self.family]
        return gen(np.asarray([self.params], dtype=float), cfg)[0]

    def contact_cm(self, cfg: ObliqueViewConfig) -> np.ndarray:
        """실제 z=0 접촉 원형. 충돌용 최대 점유 윤곽과는 다를 수 있다."""
        points = self.outline_points_3d((), cfg)
        support = points[np.isclose(points[:, 2], 0.0), :2]
        if self.family == "cyl_lying":
            # 홀수 배분된 링 표본이 접선을 놓쳐도 해석적인 바닥 모선을 사용한다.
            axis = math.radians(self.params[2])
            half = 0.5 * self.params[3] * np.array([math.cos(axis), math.sin(axis)])
            center = np.asarray(self.params[:2])
            return np.array([center - half, center + half])
        return support


# ---------------------------------------------------------------- 3D 원형 표본점 생성(후보 n개를 한 번에)

def _ring(n: int) -> Tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.cos(ang), np.sin(ang)


def _box_points(p: np.ndarray, cfg: ObliqueViewConfig) -> np.ndarray:
    """p: (n, 6) = cx, cy, yaw_deg(장축 a 방향), a(장축 방향 길이), b(직교 길이), h."""
    cx, cy, yaw, a, b, h = (p[:, i] for i in range(6))
    yr = np.radians(yaw)
    c, s = np.cos(yr), np.sin(yr)
    sx = np.array([-0.5, 0.5, 0.5, -0.5] * 2)
    sy = np.array([-0.5, -0.5, 0.5, 0.5] * 2)
    sz = np.array([0.0] * 4 + [1.0] * 4)
    lx = sx[None, :] * a[:, None]
    ly = sy[None, :] * b[:, None]
    x = cx[:, None] + lx * c[:, None] - ly * s[:, None]
    y = cy[:, None] + lx * s[:, None] + ly * c[:, None]
    z = sz[None, :] * h[:, None]
    return np.stack([x, y, z], axis=-1)


def _cyl_up_points(p: np.ndarray, cfg: ObliqueViewConfig) -> np.ndarray:
    """p: (n, 5) = cx, cy, r_bottom, r_top, h. 바닥 원과 윗면 원(원뿔대)."""
    cx, cy, r0, r1, h = (p[:, i] for i in range(5))
    co, si = _ring(int(cfg.samples["ring"]))
    xb = cx[:, None] + r0[:, None] * co[None, :]
    yb = cy[:, None] + r0[:, None] * si[None, :]
    xt = cx[:, None] + r1[:, None] * co[None, :]
    yt = cy[:, None] + r1[:, None] * si[None, :]
    zb = np.zeros_like(xb)
    zt = np.broadcast_to(h[:, None], xt.shape)
    return np.concatenate([np.stack([xb, yb, zb], -1), np.stack([xt, yt, zt], -1)], axis=1)


def _cyl_lying_points(p: np.ndarray, cfg: ObliqueViewConfig) -> np.ndarray:
    """p: (n, 6) = cx, cy, yaw_deg(축 방향), L(축 길이), r_a(축 − 끝 반지름), r_b(축 + 끝 반지름).

    두 끝 원은 축에 수직인 연직면에 있고, 바닥에 닿는 모선(z=0)이 축과 나란하다(끝 원 중심 높이 = 그 끝 반지름).
    누운 원뿔대(컵)는 실제로 축이 반각만큼 기울지만 요플레(반각 약 6.9°)에서 무시한다(추정).
    """
    cx, cy, yaw, length, ra, rb = (p[:, i] for i in range(6))
    yr = np.radians(yaw)
    ux, uy = np.cos(yr), np.sin(yr)
    vx, vy = -uy, ux
    co, si = _ring(int(cfg.samples["ring"]))
    pts = []
    for sign, r in ((-0.5, ra), (0.5, rb)):
        ex = cx + sign * length * ux
        ey = cy + sign * length * uy
        x = ex[:, None] + r[:, None] * co[None, :] * vx[:, None]
        y = ey[:, None] + r[:, None] * co[None, :] * vy[:, None]
        z = r[:, None] * (1.0 + si[None, :])
        pts.append(np.stack([x, y, z], -1))
    return np.concatenate(pts, axis=1)


def _mound_points(p: np.ndarray, cfg: ObliqueViewConfig) -> np.ndarray:
    """p: (n, 6) = cx, cy, yaw_deg(장축), a(장반축), b(단반축), h. 가장 넓은 단면 높이 = mound_mid_height_ratio·h인 타원체를
    z=0에서 자른 둔덕(0이면 반타원체 돔, 0.5면 바닥에 놓인 타원체)."""
    cx, cy, yaw, a, b, h = (p[:, i] for i in range(6))
    zc = float(cfg.mound_mid_height_ratio) * h  # 가장 넓은 단면 높이
    cz = np.maximum(h - zc, 1e-3)  # 연직 반축(위쪽)
    n_lev = int(cfg.samples["mound_levels"])
    co, si = _ring(int(cfg.samples["ring"]))
    yr = np.radians(yaw)
    c, s = np.cos(yr), np.sin(yr)
    pts = []
    for j in range(n_lev):
        z = h * (j / max(n_lev - 1, 1))  # 바닥(0)부터 꼭대기(h)까지
        tz = (z - zc) / cz
        scale = np.sqrt(np.clip(1.0 - tz * tz, 0.0, 1.0))
        lx = (a * scale)[:, None] * co[None, :]
        ly = (b * scale)[:, None] * si[None, :]
        x = cx[:, None] + lx * c[:, None] - ly * s[:, None]
        y = cy[:, None] + lx * s[:, None] + ly * c[:, None]
        pts.append(np.stack([x, y, np.broadcast_to(z[:, None], x.shape)], -1))
    return np.concatenate(pts, axis=1)


_GENERATORS: Dict[str, Callable[[np.ndarray, ObliqueViewConfig], np.ndarray]] = {
    "box": _box_points,
    "cyl_up": _cyl_up_points,
    "cyl_lying": _cyl_lying_points,
    "mound": _mound_points,
}


def family_height(family: str, p: Sequence[float]) -> float:
    if family == "cyl_lying":
        return 2.0 * max(float(p[4]), float(p[5]))
    if family == "cyl_up":
        return float(p[4])
    return float(p[5])


def family_footprint(family: str, p: Sequence[float], n_ring: int = 24) -> np.ndarray:
    """원형을 바닥에 수직으로 내린 점유 윤곽 (M, 2)."""
    q = [float(v) for v in p]
    if family == "box":
        return _box_points(np.asarray([q]), _FOOT_CFG)[0, :4, :2]
    if family == "cyl_up":
        r = max(q[2], q[3])
        co, si = _ring(n_ring)
        return np.column_stack([q[0] + r * co, q[1] + r * si])
    if family == "cyl_lying":
        cx, cy, yaw, length, ra, rb = q
        ux, uy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        vx, vy = -uy, ux
        ea = (cx - 0.5 * length * ux, cy - 0.5 * length * uy)
        eb = (cx + 0.5 * length * ux, cy + 0.5 * length * uy)
        return np.array(
            [
                [ea[0] - ra * vx, ea[1] - ra * vy],
                [eb[0] - rb * vx, eb[1] - rb * vy],
                [eb[0] + rb * vx, eb[1] + rb * vy],
                [ea[0] + ra * vx, ea[1] + ra * vy],
            ]
        )
    cx, cy, yaw, a, b, _h = q
    co, si = _ring(n_ring)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    lx, ly = a * co, b * si
    return np.column_stack([cx + lx * c - ly * s, cy + lx * s + ly * c])


class _FootCfg:
    samples = {"ring": 4}


_FOOT_CFG: Any = _FootCfg()


def floor_shadow(pts3: np.ndarray, cam_cm: np.ndarray) -> np.ndarray:
    """식 1: 3D 점 (..., 3) -> 카메라 중심 C에서 본 z=0 평면 투영 (..., 2)."""
    cz = float(cam_cm[2])
    k = cz / np.maximum(cz - pts3[..., 2], 1e-3)
    return cam_cm[:2] + k[..., None] * (pts3[..., :2] - cam_cm[:2])


# ---------------------------------------------------------------- 실루엣 래스터와 IoU

class _Raster:
    """실루엣 주변 정사각 격자(로봇 z=0 cm). 관측 칸·모르는 칸(가림·화면 밖)을 들고 후보 IoU를 센다."""

    SHIFT = 4  # fillConvexPoly 부화소 좌표 비트

    def __init__(
        self,
        sil: np.ndarray,
        ignore_polys: Sequence[np.ndarray],
        n_px: int,
        margin_cm: float,
        outside_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        lo = sil.min(axis=0) - margin_cm
        hi = sil.max(axis=0) + margin_cm
        span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
        self.res = span / float(n_px)
        self.lo = lo
        self.n = int(n_px)
        self.scale = float(1 << self.SHIFT) / self.res
        obs = np.zeros((self.n, self.n), dtype=np.uint8)
        cv2.fillPoly(obs, [self._to_fixed(sil)], 1, lineType=cv2.LINE_8, shift=self.SHIFT)
        unknown = np.zeros_like(obs)
        for poly in ignore_polys:
            if poly is not None and len(poly) >= 3 and np.all(np.isfinite(poly)):
                cv2.fillPoly(unknown, [self._to_fixed(np.asarray(poly, dtype=float))], 1, lineType=cv2.LINE_8, shift=self.SHIFT)
        if outside_fn is not None:
            ys, xs = np.mgrid[0 : self.n, 0 : self.n]
            cells = np.column_stack([lo[0] + (xs.ravel() + 0.5) * self.res, lo[1] + (ys.ravel() + 0.5) * self.res])
            out = np.asarray(outside_fn(cells), dtype=bool).reshape(self.n, self.n)
            unknown |= out.astype(np.uint8)
        unknown &= (1 - obs).astype(np.uint8)
        self.obs = obs
        self.valid = (1 - unknown).astype(np.uint8)
        self.obs_area = int(obs.sum())
        self._buf = np.zeros_like(obs)

    def _to_fixed(self, pts_cm: np.ndarray) -> np.ndarray:
        q = np.rint((np.asarray(pts_cm, dtype=float) - self.lo) * self.scale).astype(np.int32)
        return q.reshape(-1, 1, 2)

    def iou_many(self, shadows: np.ndarray) -> np.ndarray:
        """shadows: (n, M, 2) z=0 투영점 -> 각 후보 볼록 껍질의 IoU (n,)."""
        out = np.zeros(len(shadows), dtype=float)
        q_all = np.rint((shadows - self.lo) * self.scale)
        finite = np.all(np.isfinite(q_all), axis=(1, 2))
        lim = float(self.n << self.SHIFT) * 4.0
        end = (self.n - 1) << self.SHIFT
        frame = np.array([[0, 0], [end, 0], [end, end], [0, end]], np.float32)
        for i in range(len(shadows)):
            if not finite[i]:
                continue
            q = q_all[i]
            if np.any(np.abs(q) > lim):
                continue
            hull = cv2.convexHull(q.astype(np.int32))
            # 격자 밖으로 늘어나는 후보의 면적을 공짜로 버리지 않는다.
            off_grid = 0.0
            if q.min() < 0 or q.max() > end:
                visible, _ = cv2.intersectConvexConvex(hull.astype(np.float32), frame)
                off_grid = max(0.0, cv2.contourArea(hull) - visible) / (1 << (2 * self.SHIFT))
            buf = self._buf
            buf.fill(0)
            cv2.fillConvexPoly(buf, hull, 1, lineType=cv2.LINE_8, shift=self.SHIFT)
            inter = int(np.count_nonzero(buf & self.obs))
            if inter == 0:
                continue
            pv = int(np.count_nonzero(buf & self.valid))
            out[i] = inter / (pv + self.obs_area - inter + off_grid)
        return out

    def hidden_fraction(self, shadow: np.ndarray) -> float:
        """격자 전체가 아닌 후보 자체 중 가려진 면적 비율."""
        self._buf.fill(0)
        hull = cv2.convexHull(self._to_fixed(shadow))
        cv2.fillConvexPoly(self._buf, hull, 1, shift=self.SHIFT)
        occupied = int(self._buf.sum())
        return 1.0 - float((self._buf & self.valid).sum()) / max(1, occupied)


# ---------------------------------------------------------------- 맞춤

def _rect_from_points(pts: np.ndarray) -> Tuple[float, float, float, float, float]:
    """minAreaRect -> (cx, cy, 장축 yaw_deg, 장축 길이, 단축 길이)."""
    rect = cv2.minAreaRect(np.asarray(pts, dtype=np.float32).reshape(-1, 2))
    (cx, cy), (w, h), ang = rect
    yaw = float(ang)
    if w < h:
        w, h = h, w
        yaw += 90.0
    return float(cx), float(cy), yaw % 180.0, float(w), float(h)


def _resample_closed(poly: np.ndarray, n: int) -> np.ndarray:
    p = np.asarray(poly, dtype=float).reshape(-1, 2)
    seg = np.diff(np.vstack([p, p[:1]]), axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    total = float(L.sum())
    if total <= 1e-9:
        return p
    cum = np.concatenate([[0.0], np.cumsum(L)])
    t = np.linspace(0.0, total, n, endpoint=False)
    idx = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(p) - 1)
    frac = (t - cum[idx]) / np.maximum(L[idx], 1e-12)
    return p[idx] + frac[:, None] * seg[idx]


class ObliqueShapeFitter:
    """z=0 투영 실루엣(마스크 다각형)에 3D 원형을 맞춘다."""

    def __init__(self, cam_center_cm: Sequence[float], cfg: Optional[ObliqueViewConfig] = None) -> None:
        self.cam = np.asarray(cam_center_cm, dtype=float).reshape(3)
        self.cfg = cfg if cfg is not None else load_oblique_view_config()

    # ---- 초기값
    def _k(self, h: float) -> float:
        cz = float(self.cam[2])
        return cz / max(cz - float(h), 1e-3)

    def _polar_profile(self, sil: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """실루엣을 C_xy 기준 각도 칸으로 나눠 칸마다 (각도, 가까운 반경 ρ_min, 먼 반경 ρ_max)를 잰다.

        경계 표본만 쓰면 양옆 방사 변(기둥의 접선)이 가까운/먼 사슬 어느 쪽에 붙을지 흔들리므로 칸마다 최소·최대를 쓴다.
        """
        n_bins = self.cfg.samples["polar_bins"]
        pts = _resample_closed(sil, self.cfg.samples["polar_outline"])
        rel = pts - self.cam[:2]
        mid = rel.mean(axis=0)
        ang0 = math.atan2(float(mid[1]), float(mid[0]))
        th = np.arctan2(rel[:, 1], rel[:, 0]) - ang0
        th = (th + math.pi) % (2.0 * math.pi) - math.pi
        rho = np.hypot(rel[:, 0], rel[:, 1])
        lo, hi = float(th.min()), float(th.max())
        edges = np.linspace(lo, hi, n_bins + 1)
        idx = np.clip(np.searchsorted(edges, th, side="right") - 1, 0, n_bins - 1)
        r_min = np.full(n_bins, np.nan)
        r_max = np.full(n_bins, np.nan)
        for b in range(n_bins):
            sel = idx == b
            if np.any(sel):
                r_min[b], r_max[b] = float(rho[sel].min()), float(rho[sel].max())
        ok = np.isfinite(r_min)
        centers = 0.5 * (edges[:-1] + edges[1:])
        if not np.all(ok):
            r_min = np.interp(centers, centers[ok], r_min[ok])
            r_max = np.interp(centers, centers[ok], r_max[ok])
        return centers + ang0, r_min, r_max, ang0

    def _unstretch(self, prof: Tuple[np.ndarray, np.ndarray, np.ndarray, float], h: float) -> Optional[np.ndarray]:
        """높이 h 수직 기둥이라고 보고 각도 칸마다 바닥 구간 [ρ_min, ρ_max/k(h)]의 두 끝점을 바닥 모양 점으로 만든다.

        ρ_max/k < ρ_min 인 칸(마스크 흔들림으로 바닥 각도 범위 밖에 걸린 양끝 칸)은 그 높이에서 바닥이 없는 칸이라 뺀다.
        """
        th, r_min, r_max, _ = prof
        k = self._k(h)
        r_far = r_max / k
        keep = r_far >= r_min - self.cfg.height_policy["radial_seed_slack_cm"]
        if int(keep.sum()) < 3:
            return None
        r_far = np.maximum(r_far[keep], r_min[keep])
        rr = np.concatenate([r_min[keep], r_far])
        tt = np.concatenate([th[keep], th[keep]])
        return self.cam[:2] + np.column_stack([rr * np.cos(tt), rr * np.sin(tt)])

    def _init_candidates(self, family: str, sil: np.ndarray, prof: Tuple[np.ndarray, np.ndarray, np.ndarray, float], h: float) -> Optional[np.ndarray]:
        if family in ("box", "cyl_up"):
            base = self._unstretch(prof, h)
            if base is None:
                return None
            cx, cy, yaw, a, b = _rect_from_points(base)
            if family == "box":
                return np.array([cx, cy, yaw, max(a, 0.5), max(b, 0.5), h])
            r = 0.25 * (a + b)
            return np.array([cx, cy, r, r, h])
        # 누운 원통·둔덕: 몸통 가운데 높이(h/2) 평면으로 실루엣을 되돌려 사각형을 잡는다
        z_mid = 0.5 * h
        s = (float(self.cam[2]) - z_mid) / float(self.cam[2])
        mid = self.cam[:2] + (sil - self.cam[:2]) * s
        cx, cy, yaw, a, b = _rect_from_points(mid)
        if family == "cyl_lying":
            r = 0.5 * h
            length = max(a, r)
            return np.array([cx, cy, yaw, length, r, r])
        return np.array([cx, cy, yaw, 0.5 * a, 0.5 * b, h])

    # ---- 경계와 탐색 간격
    def _bounds(self, family: str) -> Tuple[np.ndarray, np.ndarray]:
        B = self.cfg.bounds_cm
        side, hgt, rad = B["side"], B["height"], B["radius"]
        big = 1e6
        if family == "box":
            lo = [-big, -big, -big, side[0], side[0], hgt[0]]
            hi = [big, big, big, side[1], side[1], hgt[1]]
        elif family == "cyl_up":
            lo = [-big, -big, rad[0], rad[0], hgt[0]]
            hi = [big, big, rad[1], rad[1], hgt[1]]
        elif family == "cyl_lying":
            lo = [-big, -big, -big, side[0], rad[0], rad[0]]
            hi = [big, big, big, side[1], rad[1], rad[1]]
        else:
            lo = [-big, -big, -big, 0.5 * side[0], 0.5 * side[0], hgt[0]]
            hi = [big, big, big, 0.5 * side[1], 0.5 * side[1], hgt[1]]
        return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)

    def _project(self, family: str, params: np.ndarray) -> np.ndarray:
        pts3 = _GENERATORS[family](params, self.cfg)
        return floor_shadow(pts3, self.cam)

    def _constrain(self, family: str, params: np.ndarray) -> np.ndarray:
        lo, hi = self._bounds(family)
        p = np.clip(params, lo, hi)
        lo_t, hi_t = self.cfg.cyl_taper_ratio_range
        if family == "cyl_up":
            p[:, 3] = np.clip(p[:, 3], p[:, 2] * lo_t, p[:, 2] * hi_t)
        elif family == "cyl_lying":
            p[:, 5] = np.clip(p[:, 5], p[:, 4] * lo_t, p[:, 4] * hi_t)
        elif family == "mound":
            swap = p[:, 4] > p[:, 3]
            if np.any(swap):
                p[swap, 3], p[swap, 4] = p[swap, 4].copy(), p[swap, 3].copy()
                p[swap, 2] = (p[swap, 2] + 90.0) % 180.0
        return p

    def _refine(
        self, family: str, x0: np.ndarray, f0: float, raster: _Raster,
        fixed: tuple[tuple[int, float], ...] = (),
    ) -> tuple[np.ndarray, float]:
        """좌표 패턴 탐색: 모수마다 ±간격 후보를 한 번에 평가하고, 나아지지 않으면 간격을 반으로 줄인다."""
        x, f = x0.copy(), float(f0)
        initial_steps = np.asarray(self.cfg.refine_steps[family])
        steps = initial_steps.copy()
        fixed_idx = {i for i, _ in fixed}
        for _ in range(self.cfg.refine_iters):
            cands = []
            for i in range(len(x)):
                if i in fixed_idx:
                    continue
                for sgn in (-1.0, 1.0):
                    c = x.copy()
                    c[i] += sgn * steps[i]
                    cands.append(c)
            arr = self._constrain(family, np.asarray(cands))
            for i, val in fixed:
                arr[:, i] = val
            vals = raster.iou_many(self._project(family, arr))
            j = int(np.argmax(vals))
            if vals[j] > f + 1e-4:
                # 같은 방향으로 한 번 더(가속)
                step_vec = arr[j] - x
                x, f = arr[j], float(vals[j])
                ext = self._constrain(family, np.asarray([x + step_vec]))
                for i, val in fixed:
                    ext[:, i] = val
                v2 = raster.iou_many(self._project(family, ext))
                if v2[0] > f + 1e-4:
                    x, f = ext[0], float(v2[0])
            else:
                steps *= 0.5
                if float(np.max(steps / initial_steps)) < 0.06:
                    break
        return x, f

    def _fit_prior(
        self, prior: ShapePrior, sil: np.ndarray,
        prof: tuple[np.ndarray, np.ndarray, np.ndarray, float], raster: _Raster,
    ) -> tuple[np.ndarray, float]:
        """고정 제원 주위에서 위치와 방향만(비닐은 바닥 크기도) 탐색한다."""
        fam = prior.family
        p = dict(prior.fixed)
        h = 2.0 * max(p[4], p[5]) if fam == "cyl_lying" else p[4 if fam == "cyl_up" else 5]
        shifted = self.cam[:2] + (sil - self.cam[:2]) / self._k(h / 2.0)
        cx, cy, yaw, a, b = _rect_from_points(shifted)
        base = self._init_candidates(fam, sil, prof, h)
        if fam == "cyl_up":
            seed = np.array([cx, cy, p[2], p[3], h])
            starts = [seed] if base is None else [seed, base]
        else:
            seed = np.array([cx, cy, yaw, a / 2.0, b / 2.0, h])
            starts = [seed] if base is None else [seed, base]
            # 장축이 방사 시차로 바뀌거나, 누운 컵의 넓은 끝이 뒤집힌 경우를 함께 본다.
            starts += [s + np.array([0, 0, delta, 0, 0, 0]) for s in starts for delta in (90, 180, 270)]
        arr = np.asarray(starts)
        for i, val in prior.fixed:
            arr[:, i] = val
        vals = raster.iou_many(self._project(fam, arr))
        return max(
            (self._refine(fam, arr[j], float(vals[j]), raster, prior.fixed)
             for j in np.argsort(vals)[-self.cfg.refine_seeds:]),
            key=lambda pair: pair[1],
        )

    def fit_known_upright(
        self,
        sil_z0: np.ndarray,
        radius_cm: float,
        height_cm: float,
        *,
        ignore_z0: Sequence[np.ndarray] = (),
        outside_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> Optional[Tuple[float, float, float]]:
        """규격을 아는 세운 원기둥(반지름·높이 고정)의 바닥 중심 (x, y)와 IoU만 맞춘다.

        2026-12-11 색종이 실측: 일반 맞춤은 야쿠르트를 둔덕(mound, 높이 0.6~3.4cm)으로 고르거나 높이를
        모호하게 잡아 바닥 중심이 최대 1cm 밀렸다. Task1에서 종류를 확인한 물체는 제원이 정해져 있으므로
        위치만 찾는다.
        """
        sil = np.asarray(sil_z0, dtype=float).reshape(-1, 2)
        if len(sil) < 3 or not np.all(np.isfinite(sil)):
            return None
        raster = _Raster(sil, ignore_z0, self.cfg.raster_px, self.cfg.raster_margin_cm, outside_fn)
        if raster.obs_area < 16:
            return None
        prior = ShapePrior("known_upright", "cyl_up", ((2, float(radius_cm)), (3, float(radius_cm)), (4, float(height_cm))))
        x, f = self._fit_prior(prior, sil, self._polar_profile(sil), raster)
        return round(float(x[0]), 2), round(float(x[1]), 2), round(float(f), 4)

    def _known_lying_cup_project(
        self, xyyaw: np.ndarray, dims: Tuple[float, float, float], flange_wh: Optional[Tuple[float, float]],
    ) -> np.ndarray:
        """(n, 3) = cx, cy, yaw 후보를 누운 원뿔대(+입구 끝 사각 뚜껑 판)의 바닥 그림자로 바꾼다. +yaw 끝이 입구."""
        length, r_bottom, r_rim = dims
        n = len(xyyaw)
        p = np.column_stack([xyyaw, np.full(n, length), np.full(n, r_bottom), np.full(n, r_rim)])
        pts = _cyl_lying_points(p, self.cfg)
        if flange_wh is not None:
            fw, fh = float(flange_wh[0]), float(flange_wh[1])
            yr = np.radians(xyyaw[:, 2])
            ux, uy = np.cos(yr), np.sin(yr)
            vx, vy = -uy, ux
            ex = xyyaw[:, 0] + 0.5 * length * ux
            ey = xyyaw[:, 1] + 0.5 * length * uy
            zc = max(r_rim, 0.5 * fh)  # 판이 입구보다 크면 판 아래 변이 바닥에 닿는다(추정)
            corners = []
            for sh in (-0.5 * fw, 0.5 * fw):
                for sv in (-0.5 * fh, 0.5 * fh):
                    corners.append(np.stack([ex + sh * vx, ey + sh * vy, np.full(n, zc + sv)], -1))
            pts = np.concatenate([pts, np.stack(corners, axis=1)], axis=1)
        return floor_shadow(pts, self.cam)

    def fit_known_lying_cup(
        self,
        sil_z0: np.ndarray,
        length_cm: float,
        r_bottom_cm: float,
        r_rim_cm: float,
        *,
        flange_wh_cm: Optional[Tuple[float, float]] = None,
        ignore_z0: Sequence[np.ndarray] = (),
        outside_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        direction_tie_iou: Optional[float] = None,
    ) -> Optional[ShapeFit]:
        """규격을 아는 누운 컵(요플레)의 위치·축 방향만 맞춘다. 길이·양 끝 반지름(·뚜껑 판)은 고정.

        2026-12-11 실기 재생: 일반 맞춤이 입구 뚜껑 판까지 덮으려고 '길이 4.1cm·지름 6.6cm' 원통을 골라 축이 약 90° 틀렸고,
        빨간 바닥이 축 가운데에 놓여 방향 미확인으로 모든 전략이 꺼졌다. 규격 고정 시 축이 빨간 바닥과 맞았다.
        """
        t0 = perf_counter()
        sil = np.asarray(sil_z0, dtype=float).reshape(-1, 2)
        if len(sil) < 3 or not np.all(np.isfinite(sil)):
            return None
        raster = _Raster(sil, ignore_z0, self.cfg.raster_px, self.cfg.raster_margin_cm, outside_fn)
        if raster.obs_area < 16:
            return None
        dims = (float(length_cm), float(r_bottom_cm), float(r_rim_cm))
        h_mid = max(r_bottom_cm, r_rim_cm)
        shifted = self.cam[:2] + (sil - self.cam[:2]) / self._k(h_mid)
        c0 = shifted.mean(axis=0)

        def search(x0s: np.ndarray, flange, free: tuple[int, ...]) -> tuple[np.ndarray, float]:
            vals = raster.iou_many(self._known_lying_cup_project(x0s, dims, flange))
            bx, bf = x0s[int(np.argmax(vals))].copy(), float(vals.max())
            steps = np.array([0.25, 0.25, 2.5])
            for _ in range(40):
                cands = []
                for i in free:
                    for sgn in (-1.0, 1.0):
                        c = bx.copy()
                        c[i] += sgn * steps[i]
                        cands.append(c)
                arr = np.asarray(cands)
                v = raster.iou_many(self._known_lying_cup_project(arr, dims, flange))
                j = int(np.argmax(v))
                if v[j] > bf + 1e-4:
                    bx, bf = arr[j], float(v[j])
                else:
                    steps *= 0.5
                    if steps[0] < 0.03:
                        break
            return bx, bf

        # 1단계: 뚜껑 판 없이 곧은 몸통으로 축(0~180°)과 위치를 잡는다. 2026-12-11 재생에서 판을 넣으면
        # 모든 축 각도의 IoU가 0.68~0.69로 평탄해 축이 틀렸고, 판 없는 원기둥은 사진과 맞는 105~120°를 골랐다.
        offs = np.arange(-1.5, 1.5 + 1e-9, 0.5)
        grid = np.array([[c0[0] + dx, c0[1] + dy, yaw] for dx in offs for dy in offs for yaw in range(0, 180, 5)], dtype=float)
        best_x, best_f = search(grid, None, (0, 1, 2))
        reverse_score = best_f
        # 2단계: 축은 고정하고 판을 +yaw 끝/반대 끝에 붙여 비교해 입구 쪽을 고른다(위치만 다시 미세 조정).
        if flange_wh_cm is not None:
            fwd, ff = search(best_x[None].copy(), flange_wh_cm, (0, 1))
            back0 = best_x.copy()
            back0[2] += 180.0
            bwd, fb = search(back0[None], flange_wh_cm, (0, 1))
            if fb > ff:
                best_x, best_f, reverse_score = bwd, fb, ff
            else:
                best_x, best_f, reverse_score = fwd, ff, fb
        else:
            reverse_score = best_f  # 판이 없으면 몸통이 대칭이라 방향을 모른다
        best_x[2] = best_x[2] % 360.0
        params = (best_x[0], best_x[1], best_x[2], dims[0], dims[1], dims[2])
        foot = family_footprint("cyl_lying", params)
        ux, uy = math.cos(math.radians(best_x[2])), math.sin(math.radians(best_x[2]))
        u_min, u_maj = (-uy, ux), (ux, uy)
        hidden = raster.hidden_fraction(self._known_lying_cup_project(best_x[None], dims, flange_wh_cm)[0])
        height = 2.0 * max(dims[1], dims[2])
        return ShapeFit(
            family="cyl_lying",
            params=tuple(round(float(v), 4) for v in params),
            iou=round(best_f, 4),
            height_cm=round(height, 2),
            cx_cm=round(float(best_x[0]), 2),
            cy_cm=round(float(best_x[1]), 2),
            width_cm=round(2.0 * max(dims[1], dims[2]), 2),
            length_cm=round(dims[0], 2),
            yaw_deg=round(math.degrees(math.atan2(u_min[1], u_min[0])), 2),
            u_min=(round(u_min[0], 6), round(u_min[1], 6)),
            u_maj=(round(u_maj[0], 6), round(u_maj[1], 6)),
            footprint_cm=tuple((round(float(a), 2), round(float(b), 2)) for a, b in foot),
            tall=False,
            scores={"cyl_lying": round(best_f, 4), "known_lying_cup": round(best_f, 4), "known_lying_cup_reverse": round(reverse_score, 4)},
            height_range_cm=(round(height, 2), round(height, 2)),
            occluded_frac=round(hidden, 4),
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
            silhouette_z0=tuple((round(float(a), 2), round(float(b), 2)) for a, b in sil),
            profile="cup_lying_known",
            ambiguous=hidden >= self.cfg.max_hidden_frac,
            direction_ambiguous=reverse_score >= best_f - (
                self.cfg.family_tie_iou if direction_tie_iou is None else float(direction_tie_iou)),
        )

    def fit(
        self,
        sil_z0: np.ndarray,
        *,
        material: Optional[str] = None,
        ignore_z0: Sequence[np.ndarray] = (),
        outside_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        families: Sequence[str] = FAMILIES,
        priors: Sequence[ShapePrior] = (),
    ) -> Optional[ShapeFit]:
        t0 = perf_counter()
        cfg = self.cfg
        sil = np.asarray(sil_z0, dtype=float).reshape(-1, 2)
        if len(sil) < 3 or not np.all(np.isfinite(sil)):
            return None
        poly32 = sil.astype(np.float32)
        area = float(cv2.contourArea(poly32))
        if area < cfg.height_policy["min_area_cm2"]:
            return None
        hull_area = float(cv2.contourArea(cv2.convexHull(poly32)))
        if area < cfg.min_silhouette_solidity * hull_area:
            return None
        raster = _Raster(sil, ignore_z0, cfg.raster_px, cfg.raster_margin_cm, outside_fn)
        if raster.obs_area < 16:
            return None
        prof = self._polar_profile(sil)
        h_lo, h_hi, h_step = cfg.height_scan_cm
        h_hi = min(h_hi, float(self.cam[2]) - h_step)
        heights = np.arange(h_lo, h_hi + 1e-9, h_step)
        bonus = cfg.material_bonus.get(str(material or "other"), {})

        results: Dict[str, Tuple[np.ndarray, float, np.ndarray, np.ndarray]] = {}
        for fam in families:
            inits = [self._init_candidates(fam, sil, prof, float(h)) for h in heights]
            ok = [i for i, v in enumerate(inits) if v is not None]
            if not ok:
                continue
            arr = self._constrain(fam, np.asarray([inits[i] for i in ok]))
            vals = raster.iou_many(self._project(fam, arr))
            # 높이 격자의 상위 후보들 중 서로 다른 높이에서 국소 탐색한다.
            scan_h = np.asarray([family_height(fam, a) for a in arr])
            seeds: list[int] = []
            for j in np.argsort(vals)[::-1]:
                if all(abs(scan_h[j] - scan_h[k]) > 2.0 * h_step for k in seeds):
                    seeds.append(int(j))
                if len(seeds) >= cfg.refine_seeds:
                    break
            refined = [self._refine(fam, arr[j], float(vals[j]), raster) for j in seeds]
            x, f = max(refined, key=lambda pair: pair[1])
            results[fam] = (x, f, np.r_[scan_h, [family_height(fam, p) for p, _ in refined]],
                            np.r_[vals, [v for _, v in refined]])

        if not results:
            return None
        scores = {k: round(float(v[1]), 4) for k, v in results.items()}
        ranked = sorted(results.keys(), key=lambda k: results[k][1] + float(bonus.get(k, 0.0)), reverse=True)
        best = ranked[0]
        x, f, _, _ = results[best]
        geometry_max = max(scores.values())
        eligible = []
        cylinder_delta = scores.get("cyl_lying", 0.0) - scores.get("cyl_up", 0.0)
        for prior in priors:
            px, pf = self._fit_prior(prior, sil, prof, raster)
            scores[prior.label] = max(scores.get(prior.label, 0.0), round(pf, 4))
            key = prior.label.split("_", 1)[0] if prior.label != "paper_ball" else prior.label
            if pf >= cfg.prior_min_iou[key] and pf >= geometry_max - cfg.prior_max_iou_loss[key]:
                supports_prior = key == "cup" and (
                    (prior.family == "cyl_lying" and cylinder_delta >= cfg.cup_posture_iou_margin)
                    or (prior.family == "cyl_up" and cylinder_delta <= -cfg.cup_posture_iou_margin)
                )
                priority = pf + (cfg.cup_posture_support if supports_prior else 0.0)
                eligible.append((prior, px, pf, priority))
        profile = ""
        selected_priority = f
        if eligible:
            prior, x, f, selected_priority = max(eligible, key=lambda candidate: candidate[3])
            best, profile = prior.family, prior.label
        if f < cfg.min_fit_iou:
            return None
        h = family_height(best, x)
        alternatives = [p for p, _, _, priority in eligible
                        if priority >= selected_priority - cfg.family_tie_iou and p.label != profile]
        amb = [h]
        if profile:
            amb.extend(family_height(p.family, px) for p, px, _, priority in eligible
                       if priority >= selected_priority - cfg.family_tie_iou)
        else:
            for other, (_, of, oh, ov) in results.items():
                threshold = cfg.height_ambiguity_iou if other == best else cfg.family_tie_iou
                if of >= f - threshold:
                    amb.extend(float(v) for v in oh[ov >= f - threshold])
        h_range = (round(min(amb), 2), round(max(amb), 2))
        foot = family_footprint(best, x)
        # 정립 컵의 바닥 지름과 충돌용 최대 점유 윤곽을 서로 구별한다.
        rect = cv2.minAreaRect(foot.astype(np.float32))
        box = cv2.boxPoints(rect)
        e0, e1 = box[1] - box[0], box[2] - box[1]
        l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
        minor, w = (e0, l0) if l0 <= l1 else (e1, l1)
        major, l = (e1, l1) if l0 <= l1 else (e0, l0)
        u_min = (float(minor[0] / max(w, 1e-6)), float(minor[1] / max(w, 1e-6)))
        u_maj = (float(major[0] / max(l, 1e-6)), float(major[1] / max(l, 1e-6)))
        yaw = round(math.degrees(math.atan2(u_min[1], u_min[0])), 2)
        if best == "cyl_up":
            w = l = 2.0 * float(x[2])
            yaw, u_min, u_maj = 0.0, (1.0, 0.0), (0.0, 1.0)
        tall = h >= cfg.tall_ratio * max(l, 1e-3)
        hidden = raster.hidden_fraction(self._project(best, x[None])[0])
        reverse_score = 0.0
        if best == "cyl_lying":
            reverse = x.copy()
            reverse[2] += 180.0
            reverse_score = float(raster.iou_many(self._project(best, reverse[None]))[0])
        return ShapeFit(
            family=best,
            params=tuple(round(float(v), 4) for v in x),
            iou=round(float(f), 4),
            height_cm=round(float(h), 2),
            cx_cm=round(float(x[0]), 2),
            cy_cm=round(float(x[1]), 2),
            width_cm=round(w, 2),
            length_cm=round(l, 2),
            yaw_deg=yaw,
            u_min=(round(u_min[0], 6), round(u_min[1], 6)),
            u_maj=(round(u_maj[0], 6), round(u_maj[1], 6)),
            footprint_cm=tuple((round(float(a), 2), round(float(b), 2)) for a, b in foot),
            tall=bool(tall),
            scores=scores,
            height_range_cm=h_range,
            occluded_frac=round(hidden, 4),
            elapsed_ms=round((perf_counter() - t0) * 1000.0, 2),
            silhouette_z0=tuple((round(float(a), 2), round(float(b), 2)) for a, b in sil),
            profile=profile,
            ambiguous=(hidden >= cfg.max_hidden_frac or bool(alternatives)
                       or h_range[1] - h_range[0] >= cfg.height_policy["ambiguity_span_cm"]),
            direction_ambiguous=best == "cyl_lying" and reverse_score >= f - cfg.family_tie_iou,
        )

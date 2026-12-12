"""놓기 J5(물체 방위) 최적화: `HeldObjectFootprint` + `DropOrientationOptimizer`.

배경: 기존 `placement.plan_center_drop`은 `j5_deg = real_grasp[4]`로 고정해 J1만 돌리면 물체도 같이 돌아,
12.4cm 길쭉한 비닐 등이 놓인 뒤 옆 물체·작업원 경계를 침범했다.

모델(집게 축 규약, `grasp_strategy._aligned_j5_with_count`와 동일):
- 실제 J5각 `j5_real ≡ base_angle(x, y) - grasp_yaw (mod 180)` 이므로 집게가 닫히는 월드 축 각도는
  `jaw_axis = base_angle(x, y) - j5_real` (mod 180).
- 집기 시점 물체 단축(집게 닫힘 방향) 월드각 `grasp_yaw_deg`, 장·단변 `length_cm`/`width_cm`, 물체 중심과
  집기점(`grasp_xy_cm`) 오프셋을 집게 좌표계에 고정(강체 가정)한다.
- 놓기점 `(px, py)`에서 후보 `drop_j5`를 쓰면 집게 축 회전량 `Δ = jaw_drop - jaw_grasp`만큼 물체도 회전 →
  놓인 뒤 월드 OBB를 계산한다.

점수(사전식 우선순위, 핸드오프 문제 4):
1. 이웃 외곽과의 최소 여유 최대화(`clearance_saturate_cm` 이상은 동급 처리해 2·3순위가 의미를 갖게 함)
2. 작업 원호·최소 y·베이스 금지 원 내부 수용
3. 색종이 축 정렬 오차 최소 → 불필요한 J5 회전량 최소
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import get_arm_profile, load_json_config
from .kinematics import OFFSETS_DEG, base_angle, servo_to_real, tip_state


def _wrap180(deg: float) -> float:
    """[0, 180) 범위로 감싼다(축 방향은 180° 주기)."""
    return float(deg) % 180.0


def _axis_diff(a: float, b: float, period: float = 180.0) -> float:
    """주기 `period`인 두 축 방향의 최소 각도 차(0 ~ period/2)."""
    d = abs((float(a) - float(b)) % period)
    return min(d, period - d)


@dataclass(frozen=True)
class OrientedBox:
    """월드 좌표계 지향 바운딩 박스(장축 각도 `major_deg`)."""

    center_xy_cm: Tuple[float, float]
    major_deg: float
    length_cm: float
    width_cm: float

    def corners(self) -> np.ndarray:
        cx, cy = self.center_xy_cm
        a = math.radians(self.major_deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-math.sin(a), math.cos(a)])
        hl, hw = 0.5 * self.length_cm, 0.5 * self.width_cm
        c = np.array([cx, cy])
        return np.array([c + hl * u + hw * v, c - hl * u + hw * v, c - hl * u - hw * v, c + hl * u - hw * v])

    def edge_samples(self, step_cm: float = 0.5) -> np.ndarray:
        pts = []
        cs = self.corners()
        for i in range(4):
            p0, p1 = cs[i], cs[(i + 1) % 4]
            n = max(2, int(math.ceil(float(np.linalg.norm(p1 - p0)) / step_cm)) + 1)
            for t in np.linspace(0.0, 1.0, n):
                pts.append(p0 + t * (p1 - p0))
        return np.asarray(pts)

    def distance_to_point(self, x: float, y: float) -> float:
        """점에서 박스까지 거리(내부면 0)."""
        cx, cy = self.center_xy_cm
        a = math.radians(self.major_deg)
        dx, dy = float(x) - cx, float(y) - cy
        lu = dx * math.cos(a) + dy * math.sin(a)
        lv = -dx * math.sin(a) + dy * math.cos(a)
        ex = max(0.0, abs(lu) - 0.5 * self.length_cm)
        ey = max(0.0, abs(lv) - 0.5 * self.width_cm)
        return math.hypot(ex, ey)


@dataclass(frozen=True)
class HeldObjectFootprint:
    """집게에 잡힌 물체의 평면 발자국(집게 좌표계에 강체 고정 가정)."""

    length_cm: float
    width_cm: float
    grasp_yaw_deg: float  # 집기 시점 물체 단축(집게 닫힘 방향) 월드각
    grasp_xy_cm: Tuple[float, float]  # 집기점(손끝) 월드 좌표
    grasp_j5_real_deg: float  # 집기 자세 실제 J5각
    center_xy_cm: Optional[Tuple[float, float]] = None  # 물체 중심(없으면 집기점과 동일)
    name: str = "held"
    # 키 큰 물체를 기울어진 집게로 쥐었으면 놓기 J5를 집기 J5로 고정한다(`sheets_5cm.json` tall_hold_lock_j5).
    # 2026-12-11 실기: 서 있는 종이팩(높이 12cm)을 기울기 53°로 쥔 뒤 색종이 정렬용으로 J5를 16° 돌리자
    # 팩이 기울어 바닥이 옆으로 밀려 색종이 중심에서 3.5cm 벗어나 섰다.
    lock_j5: bool = False

    @property
    def grasp_jaw_raw_deg(self) -> float:
        gx, gy = self.grasp_xy_cm
        return base_angle(gx, gy) - float(self.grasp_j5_real_deg)

    @property
    def grasp_jaw_axis_deg(self) -> float:
        return _wrap180(self.grasp_jaw_raw_deg)

    @property
    def rel_yaw_deg(self) -> float:
        """물체 단축과 집게 닫힘 축의 상대각([-90, 90)). 정렬 집기면 0 근처."""
        d = (float(self.grasp_yaw_deg) - self.grasp_jaw_axis_deg) % 180.0
        return d - 180.0 if d >= 90.0 else d

    def _offset_in_jaw_frame(self) -> Tuple[float, float]:
        if self.center_xy_cm is None:
            return 0.0, 0.0
        dx = float(self.center_xy_cm[0]) - float(self.grasp_xy_cm[0])
        dy = float(self.center_xy_cm[1]) - float(self.grasp_xy_cm[1])
        a = math.radians(self.grasp_jaw_raw_deg)
        return dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)

    @property
    def eccentric_cm(self) -> float:
        """집게 기준 물체 중심까지의 평면 거리."""
        return math.hypot(*self._offset_in_jaw_frame())

    def drop_xy_for_object_center(
        self, target_sheet_center_xy: Tuple[float, float], drop_j5_real_deg: float,
    ) -> Tuple[float, float] | None:
        """고정 J5에서 물체 중심이 목표에 오도록 양의 반경인 집게 좌표를 역산한다."""
        cx, cy = target_sheet_center_xy
        ou, ov = self._offset_in_jaw_frame()
        a = math.radians(-drop_j5_real_deg)
        # base_angle은 집게 XY의 극각이다. 반경 방향 좌표계에서 중심은 (r + du, dv)다.
        du, dv = ou * math.cos(a) - ov * math.sin(a), ou * math.sin(a) + ov * math.cos(a)
        rho_sq = cx * cx + cy * cy - dv * dv
        if rho_sq < 0.0:
            return None
        along = math.sqrt(rho_sq)
        r = along - du
        if r <= 0.0:
            return None
        theta = math.atan2(cy, cx) - math.atan2(dv, along)
        return r * math.cos(theta), r * math.sin(theta)

    def placed_box(self, drop_xy_cm: Tuple[float, float], drop_j5_real_deg: float) -> OrientedBox:
        """놓기점·놓기 J5에서 물체가 놓인 뒤의 월드 OBB."""
        px, py = float(drop_xy_cm[0]), float(drop_xy_cm[1])
        jaw_drop = base_angle(px, py) - float(drop_j5_real_deg)
        delta = jaw_drop - self.grasp_jaw_raw_deg
        ou, ov = self._offset_in_jaw_frame()
        a = math.radians(jaw_drop)
        cx = px + ou * math.cos(a) - ov * math.sin(a)
        cy = py + ou * math.sin(a) + ov * math.cos(a)
        minor_deg = float(self.grasp_yaw_deg) + delta
        return OrientedBox(
            center_xy_cm=(round(cx, 3), round(cy, 3)),
            major_deg=_wrap180(minor_deg + 90.0),
            length_cm=float(self.length_cm),
            width_cm=float(self.width_cm),
        )

    @classmethod
    def from_detected(
        cls,
        obj: Any,
        *,
        grasp_servo_deg: Sequence[float],
        grasp_xy_cm: Optional[Tuple[float, float]] = None,
    ) -> Optional["HeldObjectFootprint"]:
        """`DetectedObject` + 집기 자세(서보각) → 발자국. 기하가 없거나 잘못되면 None."""
        try:
            length = float(getattr(obj, "length_cm"))
            width = float(getattr(obj, "width_cm"))
            yaw = getattr(obj, "grasp_yaw_deg", None)
            if yaw is None or not (length > 0.0 and width > 0.0):
                return None
            real = servo_to_real(list(grasp_servo_deg)[:6])
            if grasp_xy_cm is None:
                tip_m, _, _ = tip_state(real)
                grasp_xy_cm = (float(tip_m[0]) * 100.0, float(tip_m[1]) * 100.0)
            lock_cfg = load_json_config("sheets_5cm.json").get("tall_hold_lock_j5") or {}
            height = float(getattr(obj, "height_cm", 0.0) or 0.0)
            _tip, _dir, grasp_tilt = tip_state(real)
            lock = bool(
                lock_cfg.get("enabled", False)
                and height >= float(lock_cfg.get("min_height_ratio", 1.5)) * max(length, width)
                and abs(float(grasp_tilt)) >= float(lock_cfg.get("min_tilt_deg", 20.0))
            )
            return cls(
                length_cm=max(length, width),
                width_cm=min(length, width),
                grasp_yaw_deg=float(yaw),
                grasp_xy_cm=(float(grasp_xy_cm[0]), float(grasp_xy_cm[1])),
                grasp_j5_real_deg=float(real[4]),
                center_xy_cm=(float(getattr(obj, "x_cm")), float(getattr(obj, "y_cm"))),
                name=f"{getattr(obj, 'material', 'obj')}#{getattr(obj, 'track_id', '?')}",
                lock_j5=lock,
            )
        except (TypeError, ValueError, AttributeError):
            return None


@dataclass(frozen=True)
class DropOrientationConfig:
    """놓기 방위 최적화 설정(근거 병기)."""

    grid_step_deg: float = 15.0  # 핸드오프: 15° 간격 후보
    clearance_saturate_cm: float = 3.0  # placement.ADJACENT_DROP_MIN_CLEAR_CM(인접 놓기 최소 여유)과 동일
    clearance_quantum_cm: float = 0.25  # 여유 비교 해상도(검출 치수 오차 수준)
    min_clearance_cm: float = 0.5  # sheets_5cm.json obstacle_margin_cm(0.5) — 이보다 가까우면 '충돌'
    arc_center_cm: Tuple[float, float] = (0.0, 4.8)  # 단독 평가 기본값, 배치 계획기는 task_spec.json을 주입
    arc_radius_cm: float = 23.5  # 단독 평가의 기존 기본값, 배치 계획기는 task_spec.json 실측값을 주입
    min_y_cm: float = 5.0  # live_detector.MIN_WORKSPACE_Y_CM(매트 앞 경계)
    base_keepout_cm: float = 7.2  # nadir_geometry arm_zone 반경(베이스 위에 걸치지 않게)
    align_quantum_deg: float = 5.0  # 색종이 정렬 오차 비교 해상도
    edge_sample_cm: float = 0.5
    # 집게를 열 때 손가락이 놓기점에서 집게 닫힘 축(jaw) 양쪽으로 나가는 거리(cm) = 최대 열림 반간격 2.91 + 손가락 두께 약 0.8.
    # 2026-12-11 실기: 종이팩을 파랑 색종이에 놓을 때 물체 외곽 여유 1.09cm로 통과했지만, 집게 축이 옆 요플레를 향해
    # 열면서 요플레를 밀었다(추정: 손가락 접촉). 손가락 끝점도 이웃 여유 계산에 넣는다. 0이면 끈다.
    open_finger_reach_cm: float = 3.7


@dataclass(frozen=True)
class DropOrientationChoice:
    """후보 놓기 J5 1개의 평가 결과."""

    j5_real_deg: float
    j5_servo_deg: float
    box: OrientedBox
    clearance_cm: float
    inside: bool
    outside_cm: float
    align_err_deg: float
    j5_delta_deg: float
    tags: Tuple[str, ...] = field(default_factory=tuple)
    blocker: str = ""  # 여유가 가장 작은 이웃 이름(놓기 실패 원인 보고용, 2026-12-12)

    @property
    def collision_free(self) -> bool:
        return self.inside and self.clearance_cm >= 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "j5_real_deg": round(self.j5_real_deg, 2),
            "j5_servo_deg": round(self.j5_servo_deg, 2),
            "center_xy_cm": list(self.box.center_xy_cm),
            "major_deg": round(self.box.major_deg, 1),
            "clearance_cm": round(self.clearance_cm, 2),
            "inside": self.inside,
            "align_err_deg": round(self.align_err_deg, 1),
            "j5_delta_deg": round(self.j5_delta_deg, 1),
            "tags": list(self.tags),
        }


class DropOrientationOptimizer:
    """놓인 뒤 OBB 기준으로 놓기 J5 후보를 생성·점수화한다."""

    def __init__(self, profile: str = "conservative", config: Optional[DropOrientationConfig] = None) -> None:
        self.profile = profile
        self.config = config or DropOrientationConfig()
        lo, hi = get_arm_profile(profile)["limits"][4]
        self.j5_servo_lo, self.j5_servo_hi = float(lo), float(hi)
        self.j5_offset = float(OFFSETS_DEG[4])

    # ------------------------------------------------------------------ 후보
    def _real_candidates_for_jaw(self, drop_xy: Tuple[float, float], jaw_axis_deg: float) -> List[float]:
        """월드 집게 축 각도 → 서보 한계 안의 실제 J5 후보(180° 주기 모든 해)."""
        b = base_angle(float(drop_xy[0]), float(drop_xy[1]))
        base_real = (b - float(jaw_axis_deg)) % 180.0
        out = []
        for k in (-2, -1, 0, 1, 2):
            real = base_real + 180.0 * k
            servo = real - self.j5_offset
            if self.j5_servo_lo <= servo <= self.j5_servo_hi:
                out.append(round(real, 2))
        return out

    def candidate_major_axes(
        self,
        drop_xy: Tuple[float, float],
        *,
        sheet_yaw_deg: float = 0.0,
        neighbors: Sequence[Any] = (),
    ) -> List[Tuple[float, str]]:
        """원하는 '놓인 뒤 장축' 월드각 후보와 태그."""
        cfg = self.config
        px, py = float(drop_xy[0]), float(drop_xy[1])
        cands: List[Tuple[float, str]] = [
            (_wrap180(sheet_yaw_deg), "sheet_parallel"),
            (_wrap180(sheet_yaw_deg + 90.0), "sheet_perpendicular"),
        ]
        ax, ay = cfg.arc_center_cm
        radial = math.degrees(math.atan2(py - ay, px - ax))
        cands.append((_wrap180(radial + 90.0), "arc_tangent"))
        if neighbors:
            nearest = min(neighbors, key=lambda o: math.hypot(float(o.x_cm) - px, float(o.y_cm) - py) - float(o.radius_cm))
            to_nb = math.degrees(math.atan2(float(nearest.y_cm) - py, float(nearest.x_cm) - px))
            cands.append((_wrap180(to_nb + 90.0), "away_from_neighbor"))
        step = max(1.0, float(cfg.grid_step_deg))
        a = 0.0
        while a < 180.0 - 1e-6:
            cands.append((round(a, 2), "grid"))
            a += step
        return cands

    # ------------------------------------------------------------------ 평가
    def evaluate(
        self,
        held: HeldObjectFootprint,
        drop_xy: Tuple[float, float],
        j5_real_deg: float,
        *,
        neighbors: Sequence[Any] = (),
        sheet_yaw_deg: float = 0.0,
        tags: Iterable[str] = (),
    ) -> DropOrientationChoice:
        cfg = self.config
        box = held.placed_box(drop_xy, j5_real_deg)
        clearance = float("inf")
        reach = float(cfg.open_finger_reach_cm)
        jaw = math.radians(base_angle(float(drop_xy[0]), float(drop_xy[1])) - float(j5_real_deg))
        fingers = (
            [(float(drop_xy[0]) + sgn * reach * math.cos(jaw), float(drop_xy[1]) + sgn * reach * math.sin(jaw))
             for sgn in (-1.0, 1.0)]
            if reach > 0.0 else []
        )
        blocker = ""
        for o in neighbors:
            d = box.distance_to_point(float(o.x_cm), float(o.y_cm)) - float(o.radius_cm)
            for fx, fy in fingers:
                d = min(d, math.hypot(fx - float(o.x_cm), fy - float(o.y_cm)) - float(o.radius_cm))
            if d < clearance:
                blocker = str(getattr(o, "name", "") or "")
            clearance = min(clearance, d)
        if not math.isfinite(clearance):
            clearance = cfg.clearance_saturate_cm * 10.0
        pts = box.edge_samples(cfg.edge_sample_cm)
        ax, ay = cfg.arc_center_cm
        arc_excess = np.hypot(pts[:, 0] - ax, pts[:, 1] - ay) - cfg.arc_radius_cm
        y_excess = cfg.min_y_cm - pts[:, 1]
        base_excess = cfg.base_keepout_cm - np.hypot(pts[:, 0], pts[:, 1])
        outside = float(max(0.0, arc_excess.max(), y_excess.max(), base_excess.max()))
        align = min(_axis_diff(box.major_deg, sheet_yaw_deg, 90.0), 45.0)
        return DropOrientationChoice(
            j5_real_deg=float(j5_real_deg),
            j5_servo_deg=round(float(j5_real_deg) - self.j5_offset, 2),
            box=box,
            clearance_cm=round(clearance, 3),
            inside=outside <= 1e-6,
            outside_cm=round(outside, 3),
            align_err_deg=round(align, 2),
            j5_delta_deg=round(abs(float(j5_real_deg) - float(held.grasp_j5_real_deg)), 2),
            tags=tuple(tags),
            blocker=blocker,
        )

    def _key(self, c: DropOrientationChoice) -> Tuple[float, ...]:
        cfg = self.config
        clear_sat = min(c.clearance_cm, cfg.clearance_saturate_cm)
        clear_q = math.floor(clear_sat / cfg.clearance_quantum_cm) * cfg.clearance_quantum_cm
        align_q = round(c.align_err_deg / cfg.align_quantum_deg) * cfg.align_quantum_deg
        return (-clear_q, round(c.outside_cm, 1), align_q, c.j5_delta_deg)

    def rank(
        self,
        held: HeldObjectFootprint,
        drop_xy: Tuple[float, float],
        *,
        neighbors: Sequence[Any] = (),
        sheet_yaw_deg: float = 0.0,
        center_compensate: bool = False,
    ) -> List[DropOrientationChoice]:
        """J5 후보를 정렬한다. 역보정 모드에서는 drop_xy를 물체 중심 목표로 해석한다."""
        seen: Dict[float, List[str]] = {}
        grasp_real = float(held.grasp_j5_real_deg)
        if self.j5_servo_lo <= grasp_real - self.j5_offset <= self.j5_servo_hi:
            seen.setdefault(round(grasp_real, 2), []).append("keep_grasp_j5")
        rel_major = 90.0  # 물체 장축은 단축(grasp_yaw)에서 +90°
        axes = self.candidate_major_axes(drop_xy, sheet_yaw_deg=sheet_yaw_deg, neighbors=neighbors)
        if held.lock_j5 and seen:
            axes = []  # 키 큰 물체를 기울여 쥠: 집기 J5만(돌리면 물체가 기울어 놓는 위치가 밀린다)
        for major, tag in axes:
            # 원하는 장축 → 원하는 단축 → 집게 축(단축 - rel_yaw)
            minor = major - rel_major
            jaw = minor - held.rel_yaw_deg
            for real in self._real_candidates_for_jaw(drop_xy, jaw):
                key = round(real, 2)
                tags = seen.setdefault(key, [])
                if tag not in tags:
                    tags.append(tag)
        choices = []
        for j5, tags in seen.items():
            xy = held.drop_xy_for_object_center(drop_xy, j5) if center_compensate else drop_xy
            if xy is not None:
                choices.append(self.evaluate(
                    held, xy, j5, neighbors=neighbors, sheet_yaw_deg=sheet_yaw_deg,
                    tags=(*tags, "center_compensate") if center_compensate else tags,
                ))
        choices.sort(key=self._key)
        return choices

    def acceptable(self, c: DropOrientationChoice) -> bool:
        """이웃 최소 여유·경계 수용을 모두 만족하는지(`polar_j1` 채택 판정에 사용)."""
        return c.inside and c.clearance_cm >= self.config.min_clearance_cm


def sheet_yaw_from_config(material: str, sheets_cfg: Optional[Mapping[str, Any]] = None) -> float:
    """`configs/sheets_5cm.json` bins[material].yaw_deg(없으면 0.0)."""
    try:
        if sheets_cfg is None:
            from .config import load_sheets_5cm

            sheets_cfg = load_sheets_5cm()
        return float(((sheets_cfg.get("bins") or {}).get(material) or {}).get("yaw_deg", 0.0))
    except Exception:
        return 0.0


__all__ = [
    "OrientedBox",
    "HeldObjectFootprint",
    "DropOrientationConfig",
    "DropOrientationChoice",
    "DropOrientationOptimizer",
    "sheet_yaw_from_config",
]

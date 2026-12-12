"""OOP 파지·놓기 정책 모듈 (`grasp_policies.py`).

실기 실패 원인별로 분산되어 있던 하드코딩 규칙을 객체지향 정책 클래스로 모은다:
  - `RigidCuboidBodyChecker`: 직육면체(서 있는 종이팩 등) 3D 경계 vs 집게 몸체(`body_pts_m`) 및 진입 경로 무충돌 검사
  - `PaperPackPolicy`: 보라 종이팩(`paper_pack` 3.5×5.0×12.0cm) 서 있음(수직 상단 → 불가/얕을 때 측면 수평 `side_enclose`)·누움(강체 `is_soft=False`, ±15° 회전 금지) 전략
  - `VinylGraspGuardPolicy`: 납작 비닐/구긴 종이의 허공 파지(`tip_z > height + 0.15cm`) 차단
  - `CupFallbackGuardPolicy`: 제외된 뒤집힌 컵이 `"컵 자세 불명"`으로 추락하는 분기 차단
  - `DropRelaxationPolicy`: 이웃 충돌은 엄격 차단(`clearance >= min_clearance`)하면서 매트 경계 미세 이탈(`<= 1.5cm`)만 허용하는 2차 놓기 폴백

2026-12-10 오버홀(`experiments/20261210_oop_refactor/CLAUDE_OVERHAUL_SPEC.md`) 추가:
  - `OverhaulConfig`: `configs/orchestrator.json` `grasp_tamp_overhaul` 절 읽기(기본 꺼짐 플래그 포함)
  - `GripperFingerModel`: 실측 집게 메시 J6별 TCP·내폭·손가락 점(J6=40° 8.616cm/5.824cm 등)
  - `RigidCuboidBodyChecker.finger_path_clear`: 열린 손가락 하강 경로의 직육면체 침범 검사
  - `PaperPackPolicy.side_j5_candidates`/`fk_side_eff_width_cm`: 측면 파지 J5 회전 확장과 FK 유효 폭 검증
  - `EmptyGraspDetectionPolicy`: 강체 종이팩 빈손 즉시 판정(D3)
  - `ChocopieCenterGraspPolicy`: 초코파이 중앙 저손끝 최대 닫힘 파지(사용자 결정, edge_pinch는 오프라인 비교 후보)
  - `VinylSteepWristFloorPolicy`: 비닐 가파른 J5 바닥 여유(D1.4)
  - `CupGraspPriorityPolicy`: 요플레 림/테이퍼 우선순위(D1.5)
  - `AttachedObject`·`CarryHeightPolicy`·`ElongatedObstacleDecomposer`: 부착물 스윕·동적 운반 높이·다중 원기둥(D2)

단위: cm·도. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, ClassVar, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Type, assert_never

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .config import get_arm_profile, load_json_config, load_task_spec
from .kinematics import (
    _GRIP_GEOM,
    OFFSETS_DEG,
    base_angle,
    body_pts_m,
    fk_frames,
    fk_frames_batch,
    grip_hull_m,
    pad_mid_offset_cm,
    servo_to_real,
    tcp_of,
)
from .safety import Obstacle
from .vision_bridge import DetectedObject


def _wrap_axis_180(deg: float) -> float:
    return float(deg) % 180.0


def _min_axis_diff_deg(a_deg: float, b_deg: float) -> float:
    diff = abs((float(a_deg) - float(b_deg)) % 180.0)
    return min(diff, 180.0 - diff)


class _GraspConfigModel(BaseModel):
    """파지 설정의 불변 입력 계약."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


type GraspKind = Literal["carton", "cup", "bottle", "snack_bag", "paper_ball", "vinyl_bundle"]


class ObjectClass(_GraspConfigModel):
    """학습 클래스 하나의 id·이름과 계획기에 전달할 물체 속성."""

    id: int = Field(ge=0)
    name: str
    material: Literal["paper", "plastic", "vinyl"]
    kind: GraspKind
    posture: str
    basis: str = Field(alias="_basis")


class _ObjectClasses(_GraspConfigModel):
    classes: tuple[ObjectClass, ...]
    basis: str = Field(alias="_basis")


@lru_cache(maxsize=1)
def load_object_classes() -> tuple[ObjectClass, ...]:
    """YOLO names와 동일한 id 순서로 클래스 표를 읽는다."""
    return _ObjectClasses.model_validate(load_json_config("object_classes.json")).classes


class GraspMeasureRule(_GraspConfigModel):
    """패드 높이·닫기 폭을 검출 치수나 기하 계산에서 구한다(cm)."""

    mode: Literal["fixed", "height_fraction", "below_top", "width_offset", "geometry"]
    value: float = 0.0
    min_cm: float | None = Field(default=None, ge=0)
    max_cm: float | None = Field(default=None, ge=0)

    def resolve(self, *, height_cm: float, width_cm: float, geometry_cm: float) -> float:
        """측정치로 규칙을 평가하고 선택적 상하한을 적용한다."""
        match self.mode:
            case "fixed":
                value = self.value
            case "height_fraction":
                value = height_cm * self.value
            case "below_top":
                value = height_cm - self.value
            case "width_offset":
                value = width_cm + self.value
            case "geometry":
                if self.min_cm is None and self.max_cm is None:
                    return geometry_cm
                value = geometry_cm
            case unreachable:
                assert_never(unreachable)
        if self.min_cm is not None:
            value = max(self.min_cm, value)
        if self.max_cm is not None:
            value = min(self.max_cm, value)
        return round(value, 2)


class LowPouchRule(_GraspConfigModel):
    """납작 봉지 중앙 저손끝 파지의 손끝·손목 제약."""

    target_closed_tip_z_cm: float = Field(gt=0)
    max_close_j6_deg: float
    max_j5_dev_deg: float = Field(ge=0)
    max_finger_dz_cm: float = Field(ge=0)
    max_closed_tip_z_cm: float = Field(gt=0)
    check_descent_droop: Literal[True]


class SmallPaperRule(_GraspConfigModel):
    """작거나 낮은 종이 뭉치의 닫기 폭 상한(cm)."""

    width_below_cm: float = Field(gt=0)
    height_below_cm: float = Field(gt=0)
    max_close_width_cm: float = Field(gt=0)


type GraspPrimitive = Literal[
    "center_enclose", "side_enclose", "edge_pinch", "rim_pinch", "taper_body_enclose",
    "lying_bottom_enclose", "inverted_body_enclose", "reposition",
]


class GraspRule(_GraspConfigModel):
    """한 후보의 프리미티브와 치수·정렬 규칙."""

    primitive: GraspPrimitive
    pad_height: GraspMeasureRule
    close_width: GraspMeasureRule
    j5: Literal["auto_aligned", "fixed_cylinder", "strict", "exact", "carton_tight", "side_width", "neutral_then_cross"]
    low_pouch: LowPouchRule | None = None
    small_paper: SmallPaperRule | None = None
    hint_pad_height: GraspMeasureRule | None = None
    jitter_deg: tuple[float, ...] = ()
    jitter_gap_margin_cm: float = Field(default=0.0, ge=0)
    basis: str = Field(alias="_basis")


class KindGraspRow(_GraspConfigModel):
    """한 종류·자세의 후보열과 원거리 우선순위."""

    kind: GraspKind
    posture: str
    material: Literal["paper", "plastic", "vinyl"]
    candidates: tuple[GraspRule, ...] = Field(min_length=1)
    side_first_min_radius_cm: float | None = Field(default=None, gt=0)
    posture_aliases: tuple[str, ...] = ()

    def ordered(self, radius_cm: float) -> tuple[GraspRule, ...]:
        """방사 기준은 작업 호 중심이 아니라 팔 베이스 원점이다."""
        threshold = self.side_first_min_radius_cm
        if threshold is None or radius_cm < threshold:
            return self.candidates
        return tuple(sorted(self.candidates, key=lambda rule: rule.primitive != "side_enclose"))


class GraspTable(_GraspConfigModel):
    """종류·자세 기반 파지 표의 검증된 설정."""

    rows: tuple[KindGraspRow, ...]
    basis: str = Field(alias="_basis")

    def lookup(self, obj: DetectedObject) -> KindGraspRow | None:
        """검출 재질까지 일치하는 행만 사용한다."""
        return next(
            (
                row for row in self.rows
                if (row.kind, row.material) == (obj.kind, obj.material)
                and obj.posture in (row.posture, *row.posture_aliases)
            ),
            None,
        )


@lru_cache(maxsize=1)
def load_grasp_table() -> GraspTable:
    """검출에 종류가 있을 때 사용하는 후보표를 설정에서 읽는다."""
    return GraspTable.model_validate(load_json_config("grasp_table.json"))


class OverhaulConfig:
    """`configs/orchestrator.json`의 `grasp_tamp_overhaul` 절을 읽는다. 절·키가 없으면 빈 사전(= 기본값)."""

    SECTION = "grasp_tamp_overhaul"

    @classmethod
    def section(cls, name: str) -> Dict[str, Any]:
        root = load_json_config("orchestrator.json").get(cls.SECTION) or {}
        return dict(root.get(name) or {})

    @classmethod
    def section_value(cls, name: str, default: Any = None) -> Any:
        """절 바로 아래의 비사전 값(목록 등). 없으면 `default`."""
        root = load_json_config("orchestrator.json").get(cls.SECTION) or {}
        return root.get(name, default)

    @classmethod
    def enabled(cls, name: str, default: bool = False) -> bool:
        return bool(cls.section(name).get("enabled", default))

    @staticmethod
    def chocopie_low_grasp() -> Dict[str, Any]:
        known = (load_task_spec().get("task1_known_objects") or {}).get("chocopie") or {}
        return dict(known.get("center_low_grasp") or {})


class GripperFingerModel:
    """실측 집게 메시(`assets/gripper_geom.npz`) 기반 J6별 TCP·내폭·손가락 점 모델.

    보간 결과(astra6_grasp_ik_advice §3): J6=40° → TCP 8.616cm·내폭 5.824cm, 119.74° → 10.732cm·3.300cm,
    125.37° → 10.830cm·3.000cm. 손가락 점은 `grip_hull_m(j6)`에서 손바닥 면(palm, 5.32cm)보다 앞(+z, J5 프레임)인 점이다.
    """

    @staticmethod
    def tcp_cm(j6_deg: float) -> float:
        return float(tcp_of(float(j6_deg))) * 100.0

    @staticmethod
    def inner_gap_cm(j6_deg: float) -> float:
        return float(np.interp(float(j6_deg), _GRIP_GEOM["j6"], _GRIP_GEOM["gap"])) * 100.0

    @staticmethod
    def palm_z_m(j6_deg: float) -> float:
        return float(np.interp(float(j6_deg), _GRIP_GEOM["j6"], _GRIP_GEOM["palm"]))

    @classmethod
    def finger_pts_m(cls, j6_deg: float) -> np.ndarray:
        """J5 프레임(m) 손가락 점: 집게 볼록 껍질 중 손바닥 면 앞쪽."""
        hull = grip_hull_m(float(j6_deg))
        return hull[hull[:, 2] > cls.palm_z_m(j6_deg) + 1e-6]

    @classmethod
    def world_finger_pts_cm(cls, real_deg5: Sequence[float], j6_deg: float) -> np.ndarray:
        mat, _ = fk_frames(list(real_deg5)[:5])
        pts = cls.finger_pts_m(j6_deg)
        return (pts @ mat[:3, :3].T + mat[:3, 3]) * 100.0

    @classmethod
    def finger_dz_cm(cls, real_deg5: Sequence[float], j6_deg: float) -> float:
        """두 손가락(J5 프레임 x 부호로 나눔) 최저점의 월드 높이 차(cm)."""
        mat, _ = fk_frames(list(real_deg5)[:5])
        pts = cls.finger_pts_m(j6_deg)
        left, right = pts[pts[:, 0] < 0.0], pts[pts[:, 0] > 0.0]
        if len(left) == 0 or len(right) == 0:
            return 0.0
        z_axis = mat[2, :3]
        return float(abs((left @ z_axis).min() - (right @ z_axis).min()) * 100.0)


def _cuboid_local(pts_cm: np.ndarray, cx_cm: float, cy_cm: float, yaw_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    th = math.radians(float(yaw_deg))
    ux, uy = math.cos(th), math.sin(th)
    dx = pts_cm[..., 0] - float(cx_cm)
    dy = pts_cm[..., 1] - float(cy_cm)
    return dx * ux + dy * uy, dx * (-uy) + dy * ux, pts_cm[..., 2]


class RigidCuboidBodyChecker:
    """직육면체 3D 경계와 집게 몸체(`body_pts_m`)의 충돌 여부를 정확히 판정한다."""

    @staticmethod
    def inside_count(
        real_deg5: Sequence[float],
        j6_deg: float,
        cx_cm: float,
        cy_cm: float,
        yaw_deg: float,
        dims_cm: Tuple[float, float, float],
        *,
        xy_margin_cm: float = 0.05,
        z_top_margin_cm: float = 0.25,
    ) -> int:
        """FK 자세 `real_deg5`, `j6_deg`에서 집게 몸체 점 중 직육면체 내부에 들어간 개수를 센다."""
        pts_local = body_pts_m(float(j6_deg))
        if len(pts_local) == 0:
            return 0
        mat, _ = fk_frames(list(real_deg5)[:5])
        pts_cm = (pts_local @ mat[:3, :3].T + mat[:3, 3]) * 100.0
        w_cm, l_cm, h_cm = float(dims_cm[0]), float(dims_cm[1]), float(dims_cm[2])
        th = math.radians(float(yaw_deg))
        ux, uy = math.cos(th), math.sin(th)
        vx, vy = -uy, ux
        dx = pts_cm[:, 0] - float(cx_cm)
        dy = pts_cm[:, 1] - float(cy_cm)
        lx = dx * ux + dy * uy
        ly = dx * vx + dy * vy
        lz = pts_cm[:, 2]
        inside = (
            (np.abs(lx) < 0.5 * w_cm + float(xy_margin_cm))
            & (np.abs(ly) < 0.5 * l_cm + float(xy_margin_cm))
            & (lz > 0.0)
            & (lz < h_cm + float(z_top_margin_cm))
        )
        return int(inside.sum())

    @classmethod
    def violation(
        cls,
        spec: Any,
        open_cand: Any,
        closed_cand: Any,
        open_deg: float,
        close_deg: float,
    ) -> Optional[str]:
        """열림·닫힘 두 자세 모두 직육면체 침범이 없는지 확인한다. 침범 시 한국어 사유 문자열."""
        dims = getattr(spec, "cuboid_dims_cm", None)
        yaw = getattr(spec, "cuboid_yaw_deg", None)
        xy = getattr(spec, "top_clear_xy_cm", None) or getattr(spec, "target_xy_cm", None)
        if dims is None or yaw is None or xy is None:
            return None
        cx_cm, cy_cm = float(xy[0]), float(xy[1])
        for label, cand, j6 in (("열림", open_cand, open_deg), ("닫힘", closed_cand, close_deg)):
            cnt = cls.inside_count(cand.real_deg[:5], j6, cx_cm, cy_cm, float(yaw), tuple(dims))
            if cnt > 0:
                return f"직육면체 몸체 침범({label}: 몸체 {cnt}점 충돌)"
        if OverhaulConfig.enabled("finger_path_check", True):
            tol = float(OverhaulConfig.section("finger_path_check").get("contact_tol_cm", 0.1))
            cnt_f = cls.finger_inside_count(
                open_cand.real_deg[:5], open_deg, cx_cm, cy_cm, float(yaw), tuple(dims), contact_tol_cm=tol
            )
            if cnt_f > 0:
                return f"직육면체 손가락 침범(열림: 손가락 {cnt_f}점 충돌)"
        return None

    @classmethod
    def path_clear(
        cls,
        q_start_servo: Sequence[float],
        q_end_servo: Sequence[float],
        j6_deg: float,
        cx_cm: float,
        cy_cm: float,
        yaw_deg: float,
        dims_cm: Tuple[float, float, float],
        *,
        steps: int = 11,
    ) -> bool:
        """측면 수평 진입 등 관절 보간 전 구간에서 집게 몸체가 직육면체를 침범하지 않으면 True."""
        a = np.asarray(q_start_servo[:6], dtype=float)
        b = np.asarray(q_end_servo[:6], dtype=float)
        for alpha in np.linspace(0.0, 1.0, max(2, int(steps))):
            q = a + float(alpha) * (b - a)
            real = servo_to_real(q.tolist())
            if cls.inside_count(real[:5], j6_deg, cx_cm, cy_cm, yaw_deg, dims_cm) > 0:
                return False
        return True

    @classmethod
    def finger_inside_count(
        cls,
        real_deg5: Sequence[float],
        j6_deg: float,
        cx_cm: float,
        cy_cm: float,
        yaw_deg: float,
        dims_cm: Tuple[float, float, float],
        *,
        contact_tol_cm: float = 0.1,
    ) -> int:
        """열린 손가락 점 중 직육면체(경계 `contact_tol_cm` 안쪽) 내부에 들어간 개수."""
        pts = GripperFingerModel.world_finger_pts_cm(real_deg5, j6_deg)
        if len(pts) == 0:
            return 0
        w_cm, l_cm, h_cm = (float(v) for v in dims_cm)
        lx, ly, lz = _cuboid_local(pts, cx_cm, cy_cm, yaw_deg)
        tol = float(contact_tol_cm)
        inside = (
            (np.abs(lx) < 0.5 * w_cm - tol)
            & (np.abs(ly) < 0.5 * l_cm - tol)
            & (lz > 0.0)
            & (lz < h_cm - tol)
        )
        return int(inside.sum())

    @classmethod
    def finger_path_clear(
        cls,
        q_start_servo: Sequence[float],
        q_end_servo: Sequence[float],
        open_deg: float,
        cx_cm: float,
        cy_cm: float,
        yaw_deg: float,
        dims_cm: Tuple[float, float, float],
        *,
        steps: Optional[int] = None,
        contact_tol_cm: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """`pregrasp → grasp_open` 관절 보간 전 구간에서 벌어진 손가락(`open_deg`)이 직육면체를 뚫고 내려가지 않는지 검사한다.

        반환 `(통과, 사유)`. 실제 FK 손가락 패드 길이(`grip_hull_m(open_deg)`)를 쓰므로 J6에 따라 길어지는 TCP를 반영한다.
        """
        cfg = OverhaulConfig.section("finger_path_check")
        n = int(steps if steps is not None else cfg.get("steps", 11))
        tol = float(contact_tol_cm if contact_tol_cm is not None else cfg.get("contact_tol_cm", 0.1))
        a = np.asarray(q_start_servo[:6], dtype=float)
        b = np.asarray(q_end_servo[:6], dtype=float)
        alphas = np.linspace(0.0, 1.0, max(2, n))
        for i, alpha in enumerate(alphas):
            real = servo_to_real((a + float(alpha) * (b - a)).tolist())
            cnt = cls.finger_inside_count(real[:5], open_deg, cx_cm, cy_cm, yaw_deg, dims_cm, contact_tol_cm=tol)
            if cnt > 0:
                return False, f"열린 손가락 하강 경로 직육면체 침범(표본 {i}/{len(alphas) - 1}: 손가락 {cnt}점)"
        return True, "OK"


class TargetApproachGuard:
    """물체 근처 접근 구간(위 대기 → 림 진입 → 집기 하강) 안전 검사(2026-12-11 사용자 지시 "끄고 검사 넣기").

    실기 20261211 누운 요플레 림 잡기: 손끝은 직선(이탈 0.1cm)·기울기 40° 유지였지만 집게 윗부분이 컵을 밀었다.
    대상 물체와 집게 몸체(손가락 제외 `body_pts_m`)의 충돌, 물체 근처에서의 기울기 급변(휘두르기)을 계획 단계에서 막는다.
    - 기울기: 끝점이 둘 다 물체 근처인 구간에서 시작·끝 기울기 차가 `max_tilt_change_deg` 이하.
    - 몸체: `rigid_materials`(강체) 대상만. 대상 직육면체(누운 컵은 바닥→입구 축 방향) 안으로 몸체 점이 들어가면 실패.
    설정: `configs/orchestrator.json` target_approach_guard.
    """

    @staticmethod
    def _cfg() -> Mapping[str, Any]:
        return dict(load_json_config("orchestrator.json").get("target_approach_guard") or {})

    @staticmethod
    def _tip_tilt(servo: Sequence[float]) -> Tuple[np.ndarray, float]:
        real = servo_to_real(list(servo))
        mat, _ = fk_frames(list(real[:5]))
        d = mat[:3, 2]
        tip = (mat[:3, 3] + tcp_of(real[5]) * d) * 100.0
        tilt = math.degrees(math.atan2(math.hypot(float(d[0]), float(d[1])), -float(d[2])))
        return tip, tilt

    @staticmethod
    def target_box(target: Any, spec: Any) -> Tuple[float, float, float, Tuple[float, float, float]]:
        """(cx, cy, yaw_deg, (축 방향 길이, 가로 폭, 높이)). 누운 컵은 바닥→입구 축, 그 외는 검출 yaw·치수."""
        w, l, h = float(target.width_cm), float(target.length_cm), float(target.height_cm)
        mouth = getattr(spec, "mouth_xy_cm", None) if spec is not None else None
        bottom = getattr(spec, "bottom_xy_cm", None) if spec is not None else None
        if getattr(spec, "cup_posture", "") == "lying" and mouth is not None and bottom is not None:
            yaw = math.degrees(math.atan2(float(mouth[1]) - float(bottom[1]), float(mouth[0]) - float(bottom[0])))
            return float(target.x_cm), float(target.y_cm), yaw, (max(w, l), min(w, l), h)
        yaw = float(getattr(target, "grasp_yaw_deg", 0.0) or 0.0)
        return float(target.x_cm), float(target.y_cm), yaw, (w, l, h)

    @staticmethod
    def lying_cup_cone(target: Any, spec: Any, cup_obs: Any, cfg: Mapping[str, Any]) -> Optional[Tuple[float, ...]]:
        """누운 컵 원뿔대 (cx, cy, ux, uy, 길이, 바닥 반지름, 입구 반지름). 축·폭을 모르면 None(상자 검사)."""
        if getattr(spec, "cup_posture", "") != "lying":
            return None
        axis = getattr(cup_obs, "axis_xy", None) if cup_obs is not None else None
        if axis is None or math.hypot(float(axis[0]), float(axis[1])) < 0.5:
            mouth, bottom = getattr(spec, "mouth_xy_cm", None), getattr(spec, "bottom_xy_cm", None)
            if mouth is None or bottom is None:
                return None
            axis = (float(mouth[0]) - float(bottom[0]), float(mouth[1]) - float(bottom[1]))
        norm = math.hypot(float(axis[0]), float(axis[1])) or 1.0
        ux, uy = float(axis[0]) / norm, float(axis[1]) / norm
        mouth_w = float(getattr(cup_obs, "mouth_width_cm", 0.0) or 0.0) or min(float(target.width_cm), float(target.length_cm))
        bottom_w = float(getattr(cup_obs, "bottom_width_cm", 0.0) or 0.0) or mouth_w * float(cfg.get("bottom_width_ratio", 0.75))
        length = max(float(target.width_cm), float(target.length_cm))
        return (float(target.x_cm), float(target.y_cm), ux, uy, length, 0.5 * bottom_w, 0.5 * mouth_w)

    @staticmethod
    def _cone_inside_count(
        real_deg5: Sequence[float], j6_deg: float, cone: Tuple[float, ...], margin_cm: float, *, fingers: bool = False,
        shell: bool = False,
    ) -> int:
        """집게 몸체(또는 `fingers=True`면 손가락) 점 중 누운 원뿔대(옆면이 바닥에 닿은 채 누움) 안에 든 개수."""
        if fingers:
            pts = np.asarray(GripperFingerModel.world_finger_pts_cm(real_deg5, j6_deg), float)
        else:
            pts_local = body_pts_m(float(j6_deg))
            if len(pts_local) == 0:
                return 0
            mat, _ = fk_frames(list(real_deg5)[:5])
            pts = (pts_local @ mat[:3, :3].T + mat[:3, 3]) * 100.0
        if len(pts) == 0:
            return 0
        cx, cy, ux, uy, length, r_b, r_m = cone
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        u = dx * ux + dy * uy
        v = -dx * uy + dy * ux
        frac = np.clip((u + 0.5 * length) / max(length, 1e-6), 0.0, 1.0)
        r = r_b + (r_m - r_b) * frac
        rho = np.sqrt(v ** 2 + (pts[:, 2] - r) ** 2)
        if shell:
            # 속 빈 컵(입구 열림): 옆벽 띠 |ρ-r|<=margin, 막힌 바닥 원판 |u+L/2|<=margin(ρ<=r). 손가락이 입구로 들어가는 림 파지용.
            wall = (np.abs(u) <= 0.5 * length) & (np.abs(rho - r) <= abs(margin_cm))
            base = (np.abs(u + 0.5 * length) <= abs(margin_cm)) & (rho <= r)
            return int((wall | base).sum())
        inside = (np.abs(u) <= 0.5 * length + margin_cm) & (rho <= r + margin_cm)
        return int(inside.sum())

    @classmethod
    def violation(cls, plan: Any, target: Any, spec: Any = None, cup_obs: Any = None) -> Optional[str]:
        """위반 사유(한국어) 또는 None."""
        cfg = cls._cfg()
        if not cfg.get("enabled", False):
            return None
        steps = [st for st in getattr(plan, "steps", ()) if st.phase == "approach"]
        if len(steps) < 2:
            return None
        h = float(target.height_cm)
        reach = 0.5 * max(float(target.width_cm), float(target.length_cm)) + float(cfg.get("near_xy_extra_cm", 4.0))
        z_near = h + float(cfg.get("near_z_extra_cm", 4.0))
        max_dtilt = float(cfg.get("max_tilt_change_deg", 5.0))
        tilt_z_extra = float(cfg.get("tilt_check_z_extra_cm", 1.0))
        # 서 있는 물체 옆 접근은 근처 기울기 변화 12°로 실기 성공(설정 tilt_check_skip_postures 근거) → 기울기 검사 제외
        tilt_check = str(getattr(target, "posture", "") or "") not in set(cfg.get("tilt_check_skip_postures", ()))
        rigid = str(getattr(target, "material", "")) in set(cfg.get("rigid_materials", ("plastic",)))
        spec = spec if spec is not None else getattr(plan, "spec", None)
        finger_check = getattr(spec, "grasp_primitive", "") not in ("rim_pinch",)
        box = cls.target_box(target, spec) if rigid else None
        # 림 파지(손가락이 입구 안으로 들어감)는 벽에 손가락이 붙는 것이 정상이라 몸체 검사가 성립하지 않는다(손교시 자세도 14점 걸림).
        # 림은 기존 림 삽입 경로 검사(check_rim_insertion_path)와 축 방향 진입·손교시 기울기에 맡긴다.
        cone = cls.lying_cup_cone(target, spec, cup_obs, cfg) if (rigid and finger_check) else None
        if cone is None and not cfg.get("box_check", False):
            box = None  # 상자 모델은 세운 원통(야쿠르트)의 정상 위쪽 파지까지 막아 기본으로 끈다(2026-12-11 회귀)
        n = int(cfg.get("samples", 11))
        body_margin = float(cfg.get("body_xy_margin_cm", 0.3))
        if getattr(spec, "grasp_primitive", "") == "taper_body_enclose":
            # 누운 컵 몸통 감싸기는 컵이 손가락 안쪽까지 들어오는 것이 정상이다(친구 조 손교시 CUP_LYING, 설정 근거 참조).
            body_margin = float(cfg.get("body_enclose_margin_cm", body_margin))

        def near(tip: np.ndarray) -> bool:
            return math.hypot(tip[0] - float(target.x_cm), tip[1] - float(target.y_cm)) <= reach and tip[2] <= z_near

        for a, b in zip(steps, steps[1:]):
            ta, tilt_a = cls._tip_tilt(a.servo_deg)
            tb, tilt_b = cls._tip_tilt(b.servo_deg)
            low_a = ta[2] <= h + tilt_z_extra
            low_b = tb[2] <= h + tilt_z_extra
            if tilt_check and near(ta) and near(tb) and low_a and low_b and abs(tilt_a - tilt_b) > max_dtilt:
                return (f"물체 근처 기울기 급변({a.label}→{b.label}: {tilt_a:.0f}°→{tilt_b:.0f}°, "
                        f"상한 {max_dtilt:.0f}°)")
            if box is not None and (near(ta) or near(tb)):
                cx, cy, yaw, dims = box
                qa = np.asarray(a.servo_deg[:6], float)
                qb = np.asarray(b.servo_deg[:6], float)
                for i, alpha in enumerate(np.linspace(0.0, 1.0, max(2, n))):
                    q = (qa + float(alpha) * (qb - qa)).tolist()
                    real = servo_to_real(q)
                    if cone is not None:
                        cnt = cls._cone_inside_count(real[:5], float(q[5]), cone, body_margin)
                        if cnt == 0 and finger_check:
                            cnt_f = cls._cone_inside_count(
                                real[:5], float(q[5]), cone, -float(cfg.get("finger_contact_tol_cm", 0.2)), fingers=True)
                            if cnt_f > 0:
                                return (f"손가락이 대상 컵 침범({a.label}→{b.label} 표본 {i}/{n - 1}: 손가락 {cnt_f}점, "
                                        f"원뿔대 길이 {cone[4]:.1f}cm 반지름 {cone[5]:.1f}~{cone[6]:.1f}cm)")
                    else:
                        cnt = RigidCuboidBodyChecker.inside_count(
                            real[:5], float(q[5]), cx, cy, yaw, dims,
                            xy_margin_cm=float(cfg.get("body_xy_margin_cm", 0.3)),
                            z_top_margin_cm=float(cfg.get("body_z_margin_cm", 0.3)),
                        )
                    if cnt > 0:
                        shape = (f"원뿔대 길이 {cone[4]:.1f}cm 반지름 {cone[5]:.1f}~{cone[6]:.1f}cm" if cone is not None
                                 else f"상자 {dims[0]:.1f}×{dims[1]:.1f}×{dims[2]:.1f}cm")
                        return f"집게 몸체가 대상 물체 침범({a.label}→{b.label} 표본 {i}/{n - 1}: 몸체 {cnt}점, {shape})"
        return None


class LyingCupPlacePolicy:
    """누운 컵 입구 림 파지 전용 '색종이에 내려놓고 집게 축 방향으로 빼기' 놓기.

    2026-12-11 실기: 손교시 림 파지(안쪽 손가락이 입구 안)로 들기·운반은 됐지만, 색종이 위 10cm에서 집게를 열자
    컵이 안쪽 손가락에 걸려 매달렸다. 그래서 쥔 상태의 컵(원뿔대)을 집게 프레임에 묶어 두고, 컵 중심이 목표 위에
    오고 컵 최저점이 색종이 바로 위(`cup_low_z_cm`)가 되는 자세를 찾는다. 열고 나서는 집기 진입의 반대로
    집게 축 방향으로 물러나 손가락을 입구에서 뺀다. 설정 `materials.plastic.lying_cup_place`.
    """

    last_reject: Dict[str, int] = {}  # 마지막 실패 진단(후보 수·단계별 탈락 수)

    @staticmethod
    def _cfg() -> Mapping[str, Any]:
        mats = load_json_config("orchestrator.json").get("materials") or {}
        return dict(((mats.get("plastic") or {}).get("lying_cup_place")) or {})

    @staticmethod
    def applies(spec: Any) -> bool:
        return (
            getattr(spec, "grasp_primitive", "") == "rim_pinch"
            and getattr(spec, "cup_posture", "") == "lying"
            and bool(LyingCupPlacePolicy._cfg().get("enabled", False))
        )

    @staticmethod
    def _line_dev_cm(q0: Sequence[float], q1: Sequence[float], samples: int = 9) -> float:
        """관절 보간 q0→q1 동안 손끝(J5 프레임 원점 기준 TCP)이 두 끝점 직선에서 벗어나는 최대 거리(cm)."""
        from .kinematics import tip_state

        p0 = tip_state(servo_to_real(list(q0)))[0] * 100.0
        p1 = tip_state(servo_to_real(list(q1)))[0] * 100.0
        seg = p1 - p0
        n2 = float(seg @ seg) or 1e-9
        worst = 0.0
        for t in np.linspace(0.0, 1.0, samples):
            q = [float(a) + (float(b) - float(a)) * float(t) for a, b in zip(q0, q1)]
            p = tip_state(servo_to_real(q))[0] * 100.0
            k = min(1.0, max(0.0, float((p - p0) @ seg) / n2))
            worst = max(worst, float(np.linalg.norm(p - (p0 + k * seg))))
        return worst

    @staticmethod
    def _cup_points_cm(target: Any, spec: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        cone = TargetApproachGuard.lying_cup_cone(target, spec, None, TargetApproachGuard._cfg())
        if cone is None:
            return None
        cx, cy, ux, uy, length, r_b, r_m = cone
        pts = []
        for s_ in np.linspace(-0.5, 0.5, 9):
            rr = r_b + (r_m - r_b) * (s_ + 0.5)
            base = np.array([cx + s_ * length * ux, cy + s_ * length * uy, rr])
            px = np.array([-uy, ux, 0.0])
            for th in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
                pts.append(base + rr * (math.cos(th) * px + math.sin(th) * np.array([0.0, 0.0, 1.0])))
        return np.asarray(pts, float), np.array([cx, cy, 0.5 * (r_b + r_m)], float)

    @classmethod
    def plan(
        cls,
        target: Any,
        spec: Any,
        closed_servo: Sequence[float],
        goal_xy_cm: Sequence[float],
        open_deg: float,
        profile: str,
    ) -> Optional[Dict[str, Any]]:
        """(위 대기, 내려놓기, 열기, 축 방향 빼기, 빼기 뒤 위) 관절각과 진단을 돌려준다. 못 찾으면 None."""
        from .kinematics import solve_continuous_pitch, tip_state  # 순환 import 회피

        cfg = cls._cfg()
        cup = cls._cup_points_cm(target, spec)
        if cup is None:
            return None
        pts_w, ctr_w = cup
        hold_j6 = float(closed_servo[5])
        m0, _ = fk_frames(servo_to_real(list(closed_servo))[:5])
        rinv = m0[:3, :3].T
        loc = (pts_w / 100.0 - m0[:3, 3]) @ rinv.T
        locc = (ctr_w / 100.0 - m0[:3, 3]) @ rinv.T
        lo_z, hi_z = (float(v) for v in cfg.get("cup_low_z_cm", (0.3, 1.5)))
        finger_min = float(cfg.get("finger_low_min_cm", 0.6))
        span = float(cfg.get("xy_search_cm", 3.0))
        gx, gy = float(goal_xy_cm[0]), float(goal_xy_cm[1])
        cands = []
        offsets = np.arange(-span, span + 0.01, 1.0)
        for dx in offsets:
            for dy in offsets:
                for z in cfg.get("tip_z_cm", (3.0, 4.0, 5.0, 6.0, 7.0)):
                    for j5 in range(0, 181, 15):
                        c = solve_continuous_pitch(
                            gx + float(dx), gy + float(dy), float(z), profile=profile, j5_deg=float(j5),
                            gripper_deg=hold_j6, pitch_candidates=list(range(10, 50, 3)),
                        )
                        if c is None:
                            continue
                        mw, _ = fk_frames(c.real_deg[:5])
                        w = (loc @ mw[:3, :3].T + mw[:3, 3]) * 100.0
                        wc = (locc @ mw[:3, :3].T + mw[:3, 3]) * 100.0
                        low = float(w[:, 2].min())
                        if not (lo_z <= low <= hi_z):
                            continue
                        f_low = float(GripperFingerModel.world_finger_pts_cm(c.real_deg[:5], hold_j6)[:, 2].min())
                        if f_low < finger_min:
                            continue
                        cands.append((math.hypot(float(wc[0]) - gx, float(wc[1]) - gy), low, c, wc))
        cands.sort(key=lambda t: (round(t[0], 1), t[1]))
        max_err = float(cfg.get("max_center_err_cm", 1.5))
        why: Dict[str, int] = {"open_finger": 0, "withdraw": 0, "above": 0}
        for err, low, c, wc in [t for t in cands if t[0] <= max_err][: int(cfg.get("max_verify", 400))]:
            q_place = tuple(float(v) for v in c.servo_deg[:5]) + (hold_j6,)
            q_open = q_place[:5] + (float(open_deg),)
            if GripperFingerModel.world_finger_pts_cm(servo_to_real(list(q_open))[:5], float(open_deg))[:, 2].min() < finger_min:
                why["open_finger"] += 1
                continue
            tip, tool_dir, tilt = tip_state(servo_to_real(list(q_open)))
            tip_cm = tip * 100.0
            j5 = float(q_place[4])
            out = None
            for back in cfg.get("withdraw_cm", (4.0, 3.0)):
                p = tip_cm - float(back) * np.asarray(tool_dir, float)
                b = solve_continuous_pitch(
                    float(p[0]), float(p[1]), float(p[2]), profile=profile, j5_deg=j5, gripper_deg=float(open_deg),
                    pitch_candidates=[float(round(tilt) + d) for d in (0, -1, 1, -2, 2, -3, 3, -4, 4)],
                    preferred_tilt_deg=float(tilt),
                )
                if b is not None and cls._line_dev_cm(q_open, b.servo_deg) <= float(cfg.get("max_line_dev_cm", 0.8)):
                    out = (float(back), tuple(float(v) for v in b.servo_deg))
                    break
            if out is None:
                why["withdraw"] += 1
                continue
            up = float(cfg.get("above_extra_cm", 6.0))
            tilt_spread = [float(round(tilt) + d) for d in (0, 3, -3, 6, -6, 10, 15, 20, 25, 30)]
            above = None
            for up_try in (up, up - 1.0, up - 2.0):
                above = solve_continuous_pitch(
                    float(tip_cm[0]), float(tip_cm[1]), float(tip_cm[2]) + up_try, profile=profile, j5_deg=j5,
                    gripper_deg=hold_j6, pitch_candidates=tilt_spread, preferred_tilt_deg=float(tilt),
                )
                if above is not None:
                    up = up_try
                    break
            if above is None:
                why["above"] += 1
                continue
            q_above = tuple(float(v) for v in above.servo_deg[:5]) + (hold_j6,)
            w_tip = tip_state(servo_to_real(list(out[1])))[0] * 100.0
            after = solve_continuous_pitch(
                float(w_tip[0]), float(w_tip[1]), float(w_tip[2]) + up, profile=profile, j5_deg=j5,
                gripper_deg=float(open_deg), pitch_candidates=tilt_spread,
                preferred_tilt_deg=float(tilt),
            )
            q_after = tuple(float(v) for v in after.servo_deg) if after is not None else q_above[:5] + (float(open_deg),)
            return {
                "above": q_above, "place": q_place, "open": q_open, "withdraw": out[1], "after": q_after,
                "center_err_cm": round(err, 2), "cup_low_cm": round(low, 2), "withdraw_cm": out[0],
                "cup_center_cm": tuple(round(float(v), 2) for v in wc),
            }
        cls.last_reject = dict(why, candidates=len(cands))
        return None


@dataclass(frozen=True)
class PaperPackPolicy:
    """강체 종이팩 파지 정책. 종류가 비어 있을 때만 Task 1 이름을 사용한다."""

    lying_tight_jitter_deg: Tuple[float, ...] = (-4.0, 4.0)
    lying_min_close_cm: float = 2.6
    lying_max_close_cm: float = 4.4
    lying_max_pad_z_cm: float = 1.50
    standing_top_grip_depth_cm: float = 1.2
    standing_side_height_offset_cm: float = 3.0
    standing_side_min_pad_z_cm: float = 8.0
    standing_side_max_eff_width_margin_cm: float = 0.40

    @staticmethod
    def is_rigid_paper_pack(obj: DetectedObject) -> bool:
        if kind := getattr(obj, "kind", ""):
            return kind == "carton"
        return str(getattr(obj, "known_object", "") or "") == "paper_pack"

    @classmethod
    def is_standing_pack(cls, obj: DetectedObject) -> bool:
        return cls.is_rigid_paper_pack(obj) and str(getattr(obj, "posture", "")) in ("standing", "upright")

    @classmethod
    def is_lying_pack(cls, obj: DetectedObject) -> bool:
        if getattr(obj, "kind", ""):
            return cls.is_rigid_paper_pack(obj) and obj.posture == "lying"
        return cls.is_rigid_paper_pack(obj) and not cls.is_standing_pack(obj)

    @staticmethod
    def contact_pad_centers_cm(real_deg5: Sequence[float], j6_deg: float, max_pad_offset_cm: float) -> np.ndarray:
        """접촉 J6의 두 패드 중심 FK 좌표(cm). 패드의 접촉 중심을 비교하는 기하 근사."""
        frame, _ = fk_frames(real_deg5[:5])
        axial_cm = GripperFingerModel.tcp_cm(j6_deg) - pad_mid_offset_cm(j6_deg, max_pad_offset_cm)
        mid = frame[:3, 3] * 100.0 + frame[:3, 2] * axial_cm
        delta = frame[:3, 0] * GripperFingerModel.inner_gap_cm(j6_deg) / 2.0
        return np.array((mid - delta, mid + delta))

    @classmethod
    def build_lying_spec(
        cls,
        obj: DetectedObject,
        *,
        open_gap_cm: float,
        profile: str,
        default_j5_deg: float,
        aligned_j5_fn: Callable[..., Tuple[Tuple[float, ...], int]],
        spec_cls: Type[Any],
        rule: GraspRule | None = None,
    ) -> Optional[Any]:
        """누운 강체 종이팩: ±15° 모서리 충돌·과압착(`2.4cm`)·부유 상향을 금지하고 짧은 변 정렬만 쓴다."""
        narrow = min(float(obj.width_cm), float(obj.length_cm))
        major = max(float(obj.width_cm), float(obj.length_cm))
        if narrow > float(open_gap_cm):
            return None
        tx, ty = float(obj.x_cm), float(obj.y_cm)
        yaw = float(getattr(obj, "grasp_yaw_deg", 0.0))
        j5_all, n_aligned = aligned_j5_fn(
            tx, ty, yaw, profile=profile, default_j5_deg=default_j5_deg, strict=True
        )
        primary = list(j5_all[:n_aligned]) if n_aligned > 0 else []
        j5_lo, j5_hi = (float(v) for v in get_arm_profile(profile)["limits"][4])
        j5_off = float(OFFSETS_DEG[4])
        candidates = list(primary)
        # 주 정렬 J5만으로는 관절 한계에 걸릴 때만, 대각선 유효 폭이 열림 간격 안쪽인 ±4° 미세 후보만 허용한다.
        if not candidates or len(candidates) == 1:
            base_cands = candidates or [round((base_angle(tx, ty) - yaw) % 180.0 + 180.0 * k, 2) for k in (-1, 0, 1)]
            for base_j5 in base_cands:
                for dj in (rule.jitter_deg if rule else cls.lying_tight_jitter_deg):
                    eff_w = narrow * math.cos(math.radians(abs(dj))) + major * math.sin(math.radians(abs(dj)))
                    if eff_w > float(open_gap_cm) - (rule.jitter_gap_margin_cm if rule else 0.15):
                        continue
                    deg = round(base_j5 + dj, 2)
                    servo = deg - j5_off
                    if j5_lo <= servo <= j5_hi and all(abs(deg - s) > 0.5 for s in candidates):
                        candidates.append(deg)
        if not candidates:
            return None
        height = float(obj.height_cm)
        if rule is None:
            close_w = round(max(cls.lying_min_close_cm, min(narrow - 0.3, cls.lying_max_close_cm)), 2)
            pad_z = round(max(1.2, min(cls.lying_max_pad_z_cm, height * 0.45)), 2)
        else:
            close_w = rule.close_width.resolve(height_cm=height, width_cm=narrow, geometry_cm=narrow)
            pad_z = rule.pad_height.resolve(height_cm=height, width_cm=narrow, geometry_cm=height)
        return spec_cls(
            grasp_primitive="center_enclose",
            target_xy_cm=(round(tx, 2), round(ty, 2)),
            pad_z_cm=pad_z,
            close_width_cm=close_w,
            grasp_yaw_deg=round(_wrap_axis_180(yaw), 1),
            j5_candidates=tuple(candidates),
            recommended_j5_deg=candidates[0],
            reason=f"강체 누운 종이팩 짧은변 정렬 파지 (폭 {narrow:.1f}→닫기 {close_w:.1f}cm, pad_z={pad_z:.2f}, strict_J5={candidates[0]:.0f}°)",
            n_aligned_j5=max(1, len(primary)),
            strict_j5=True,
            allow_inward_pull=False,
            cuboid_dims_cm=(round(narrow, 2), round(major, 2), round(float(obj.height_cm), 2)),
            cuboid_yaw_deg=round(_wrap_axis_180(yaw), 1),
        )

    @classmethod
    def build_standing_top_spec(
        cls,
        obj: DetectedObject,
        *,
        open_gap_cm: float,
        profile: str,
        default_j5_deg: float,
        material_cfg: Optional[Mapping[str, Any]],
        aligned_j5_fn: Callable[..., Tuple[Tuple[float, ...], int]],
        spec_cls: Type[Any],
        rule: GraspRule | None = None,
    ) -> Optional[Any]:
        """서 있는 종이팩 1순위(수직 위 파지): 3.5cm 짧은 면을 충분한 깊이(`tip_z ~ 9.8cm`)로 집고 정확히 3D 무충돌을 검사한다."""
        narrow = min(float(obj.width_cm), float(obj.length_cm))
        major = max(float(obj.width_cm), float(obj.length_cm))
        height = float(obj.height_cm)
        if narrow > float(open_gap_cm):
            return None
        tx, ty = float(obj.x_cm), float(obj.y_cm)
        yaw = float(getattr(obj, "grasp_yaw_deg", 0.0))
        j5s, n_aligned = aligned_j5_fn(
            tx, ty, yaw, profile=profile, default_j5_deg=default_j5_deg, strict=True
        )
        if not j5s:
            return None
        top_cfg = (material_cfg or {}).get("standing_top_clear") or {}
        top_eff = height + float(top_cfg.get("height_margin_cm", 0.1))
        palm_clear = float(top_cfg.get("palm_clear_cm", 0.45))
        pad_z = round(max(height - cls.standing_top_grip_depth_cm, 10.2), 2)
        # plan_pick이 close_width_ratio(0.75)를 곱하므로 3.5cm 강체 팩에 대해 close_w=narrow+0.5(=4.0cm → 실명령 3.0cm)로 두면
        # 과도한 꺾임(134.8°)으로 손끝이 위로 밀리는 현상 없이 10.47cm 깊이 파지를 안정적으로 확보한다.
        close_w = round(max(cls.lying_min_close_cm, min(narrow + 0.5, cls.lying_max_close_cm)), 2)
        if rule is not None:
            pad_z = rule.pad_height.resolve(height_cm=height, width_cm=narrow, geometry_cm=pad_z)
            close_w = rule.close_width.resolve(height_cm=height, width_cm=narrow, geometry_cm=close_w)
            if not 0.0 < pad_z <= height:
                return None
        return spec_cls(
            grasp_primitive="center_enclose",
            target_xy_cm=(round(tx, 2), round(ty, 2)),
            pad_z_cm=pad_z,
            close_width_cm=close_w,
            grasp_yaw_deg=round(_wrap_axis_180(yaw), 1),
            j5_candidates=j5s,
            recommended_j5_deg=j5s[0],
            reason=f"서 있는 종이팩 수직 상단 파지 (폭 {close_w:.1f}cm, pad_z={pad_z:.2f}cm, strict_J5={j5s[0]:.0f}°)",
            n_aligned_j5=n_aligned,
            strict_j5=True,
            top_clear_xy_cm=(round(tx, 2), round(ty, 2)),
            top_clear_radius_cm=round(0.5 * narrow, 3),
            top_clear_min_z_cm=round(top_eff + palm_clear, 3),
            allow_inward_pull=False,
            cuboid_dims_cm=(round(narrow, 2), round(major, 2), round(height, 2)),
            cuboid_yaw_deg=round(_wrap_axis_180(yaw), 1),
        )

    @classmethod
    def side_eff_margin_cm(cls) -> float:
        cfg = OverhaulConfig.section("paper_pack")
        return float(cfg.get("side_eff_width_margin_cm", cls.standing_side_max_eff_width_margin_cm))

    @staticmethod
    def eff_width_cm(narrow: float, major: float, jaw_yaw_deg: float, narrow_yaw_deg: float) -> float:
        """닫힘 방향(jaw_yaw)으로 본 직립 직육면체 폭 `w·|cos δ| + l·|sin δ|`."""
        d_rad = math.radians(_min_axis_diff_deg(narrow_yaw_deg, jaw_yaw_deg))
        return float(narrow) * abs(math.cos(d_rad)) + float(major) * abs(math.sin(d_rad))

    @classmethod
    def side_j5_candidates(
        cls,
        tx: float,
        ty: float,
        yaw_deg: float,
        narrow: float,
        major: float,
        open_gap_cm: float,
        profile: str,
    ) -> List[Tuple[float, float, float]]:
        """측면 파지 J5 실각 후보 `(j5_real, eff_w, jaw_yaw)`: 중립 90°에서 짧은 변 정렬 J5 쪽으로 단계 회전.

        `eff_w <= open_gap - side_eff_width_margin_cm(0.35)`인 후보만, 회전량이 작은 순서로 돌려준다.
        (R Attempt 13: yaw=165°에서 J5=90°는 eff_w 6.03 > 5.42cm로 탈락했지만 정렬 쪽 회전 후보는 통과한다.)
        """
        j5_lo, j5_hi = (float(v) for v in get_arm_profile(profile)["limits"][4])
        j5_off = float(OFFSETS_DEG[4])
        b_deg = float(base_angle(tx, ty))
        limit = float(open_gap_cm) - cls.side_eff_margin_cm()
        aligned_opts = [round((b_deg - float(yaw_deg)) % 180.0 + 180.0 * k, 2) for k in (-1, 0, 1)]
        aligned_opts = [v for v in aligned_opts if j5_lo <= v - j5_off <= j5_hi]
        aligned = min(aligned_opts, key=lambda v: abs(v - 90.0)) if aligned_opts else 90.0
        pack_cfg = OverhaulConfig.section("paper_pack")
        fracs = pack_cfg.get("side_j5_search_fracs", (0.0, 0.25, 0.5, 0.75, 1.0))
        # 넓은 면(장변 5cm) 정렬도 함께 탐색한다(2026-12-11 20:43 실기: (10.9,21.6) yaw 45° 세운 포도 팩이 짧은 변 정렬까지
        # J5 72° 회전이 필요해 후보 0 → 위에서 집기로 넘어가 빈손 2회. 넓은 면 정렬은 18° 회전, 폭 5.0 < 열림 5.82−0.35).
        targets = [aligned]
        if bool(pack_cfg.get("side_j5_search_both_faces", True)):
            wide_opts = [v for v in (aligned - 90.0, aligned + 90.0) if j5_lo <= v - j5_off <= j5_hi]
            if wide_opts:
                targets.append(min(wide_opts, key=lambda v: abs(v - 90.0)))
        out: List[Tuple[float, float, float]] = []
        for target in targets:
            for frac in fracs:
                j5_real = round(90.0 + float(frac) * (target - 90.0), 2)
                if not (j5_lo <= j5_real - j5_off <= j5_hi):
                    continue
                if any(abs(j5_real - o[0]) < 0.5 for o in out):
                    continue
                jaw = _wrap_axis_180(b_deg - j5_real)
                eff_w = cls.eff_width_cm(narrow, major, jaw, yaw_deg)
                if eff_w <= limit + 1e-9:
                    out.append((j5_real, round(eff_w, 3), round(jaw, 2)))
        out.sort(key=lambda o: abs(o[0] - 90.0))  # 회전량이 작은 순(기존 짧은 변 정렬 단독일 때와 같은 기준)
        return out

    @classmethod
    def fk_side_eff_width_cm(
        cls, real_deg5: Sequence[float], narrow: float, major: float, narrow_yaw_deg: float,
    ) -> float:
        """FK 실제 닫힘 축 c(J5 프레임 x축)로 본 측면 접촉 유효 폭: `|c_xy|·W(ψ) + |c_z|·패드 접촉 길이`.

        J5=90° 수평 집게는 c_z=0이라 `W(ψ)`와 같다. 기울어진 측면 접근에서 J5를 돌리면 닫힘 축의 XY 방위 변화가 줄고
        수직 성분이 생기므로 정책 예측(`base - J5`)을 FK로 다시 확인한다.
        """
        mat, _ = fk_frames(list(real_deg5)[:5])
        c = mat[:3, 0]
        c_xy = math.hypot(float(c[0]), float(c[1]))
        psi = math.degrees(math.atan2(float(c[1]), float(c[0])))
        pad_len = float(OverhaulConfig.section("paper_pack").get("side_pad_contact_len_cm", 1.5))
        return c_xy * cls.eff_width_cm(narrow, major, psi, narrow_yaw_deg) + abs(float(c[2])) * pad_len

    _wide_open_suspended: ClassVar[bool] = False

    @classmethod
    @contextlib.contextmanager
    def suspend_task1_side_wide_open(cls):
        """보통 열림(J6 40°) 예비 후보를 만들 때 넓은 열림을 잠시 끈다(넓게 벌리면 몸체에 닿는 자리 대비)."""
        prev = cls._wide_open_suspended
        cls._wide_open_suspended = True
        try:
            yield
        finally:
            cls._wide_open_suspended = prev

    @classmethod
    def task1_side_wide_open(cls) -> Optional[Tuple[float, float]]:
        """Task1 세운 팩 옆잡기 전용 넓은 열림 `(J6 열림 각, 손끝 간격 cm)`. 꺼져 있으면 None.

        2026-12-11 사용자 지시: J6를 40°보다 더 벌리면 사선 세운 팩(수평 투영 약 6.0cm)도 수평(J5 90°)으로 잡힌다.
        간격 값은 `grasp_tamp_overhaul.paper_pack.task1_side_wide_open.gap_cm`(사용자 확인 기반, 실측 미확인).
        """
        cfg = OverhaulConfig.section("paper_pack").get("task1_side_wide_open") or {}
        if not cfg.get("enabled", False) or cls._wide_open_suspended:
            return None
        return float(cfg["open_deg"]), float(cfg["gap_cm"])

    @classmethod
    def side_first(cls, obj: DetectedObject) -> bool:
        """서 있는 팩이 반경 `side_first_min_radius_cm`(13cm) 이상이면 측면 파지를 1순위로 평가한다(P1)."""
        r_min = OverhaulConfig.section("paper_pack").get("side_first_min_radius_cm")
        return r_min is not None and math.hypot(float(obj.x_cm), float(obj.y_cm)) >= float(r_min)

    @classmethod
    def build_standing_side_spec(
        cls,
        obj: DetectedObject,
        *,
        open_gap_cm: float,
        profile: str,
        spec_cls: Type[Any],
        rule: GraspRule | None = None,
    ) -> Optional[Any]:
        """서 있는 종이팩 측면 파지: `pad_z ~ 9.0cm`에서 방사 접근. J5는 중립 90°부터 짧은 변 정렬 쪽으로 회전 확장."""
        tx, ty = float(obj.x_cm), float(obj.y_cm)
        r = math.hypot(tx, ty)
        if r < 1e-6:
            return None
        narrow = min(float(obj.width_cm), float(obj.length_cm))
        major = max(float(obj.width_cm), float(obj.length_cm))
        height = float(obj.height_cm)
        yaw = float(getattr(obj, "grasp_yaw_deg", 0.0))
        cands = cls.side_j5_candidates(tx, ty, yaw, narrow, major, open_gap_cm, profile)
        if not cands:
            return None
        j5_first, eff_w, jaw_tan = cands[0]
        pad_z = round(max(cls.standing_side_min_pad_z_cm, height - cls.standing_side_height_offset_cm), 2)
        side_pad = (OverhaulConfig.section("paper_pack").get("task1_side_wide_open") or {}).get("pad_z_cm")
        if side_pad is not None and cls.task1_side_wide_open() is not None:
            # 2026-12-11 21:09 실기: 패드 9.0cm(꼭대기 아래 3cm) 옆잡기 빈손 → 사용자 지시로 더 아래를 잡는다
            pad_z = round(min(height, float(side_pad)), 2)
        close_w = round(max(cls.lying_min_close_cm, min(eff_w - 0.3, cls.lying_max_close_cm)), 2)
        if rule is not None:
            pad_z = rule.pad_height.resolve(height_cm=height, width_cm=eff_w, geometry_cm=pad_z)
            close_w = rule.close_width.resolve(height_cm=height, width_cm=eff_w, geometry_cm=close_w)
            if not 0.0 < pad_z <= height:
                return None
        ux, uy = tx / r, ty / r
        j5s = tuple(c[0] for c in cands)
        return spec_cls(
            grasp_primitive="side_enclose",
            target_xy_cm=(round(tx, 2), round(ty, 2)),
            pad_z_cm=pad_z,
            close_width_cm=close_w,
            grasp_yaw_deg=round(jaw_tan, 1),
            j5_candidates=j5s,
            recommended_j5_deg=j5_first,
            reason=(f"서 있는 종이팩 측면 파지 (유효폭 {eff_w:.2f}cm<=열림 {open_gap_cm:.2f}-{cls.side_eff_margin_cm():.2f}, "
                    f"pad_z={pad_z:.1f}cm, J5={j5_first:.0f}° 후보 {len(j5s)}개)"),
            n_aligned_j5=len(j5s),
            strict_j5=True,
            insertion_dir_xy=(round(ux, 5), round(uy, 5)),
            top_clear_xy_cm=(round(tx, 2), round(ty, 2)),
            top_clear_radius_cm=round(0.5 * narrow, 3),
            top_clear_min_z_cm=None,
            allow_inward_pull=False,
            cuboid_dims_cm=(round(narrow, 2), round(major, 2), round(height, 2)),
            cuboid_yaw_deg=round(_wrap_axis_180(yaw), 1),
        )


class VinylGraspGuardPolicy:
    """납작 연질 물체(비닐·구긴 종이)의 허공 파지를 차단한다.

    상수는 `configs/orchestrator.json grasp_tamp_overhaul.floating_grasp_guard`(재질별 적용 높이 상한, 손끝 하한, 높이 여유).
    판정: 적용 재질이고 높이 <= 상한일 때 `tip_z > max(min_tip_z, 높이 + 여유)`면 허공.
    """

    @staticmethod
    def is_floating_grasp(target: DetectedObject, plan: Any) -> bool:
        if PaperPackPolicy.is_rigid_paper_pack(target):
            return False
        cfg = OverhaulConfig.section("floating_grasp_guard")
        mats = cfg.get("materials") or {"vinyl": {"max_height_cm": 2.6}, "paper": {"max_height_cm": 2.6}}
        mat_cfg = mats.get(str(target.material))
        if mat_cfg is None:
            return False
        height = float(target.height_cm)
        if height > float(mat_cfg.get("max_height_cm", 2.6)):
            return False
        tip_z = float(plan.grasp.tip_cm[2])
        return tip_z > max(float(cfg.get("min_tip_z_cm", 2.15)), height + float(cfg.get("height_margin_cm", 0.15)))


class CupFallbackGuardPolicy:
    """제외된 뒤집힌 컵이 불명 자세 재배치로 잘못 추락하는 분기를 막는다."""

    @staticmethod
    def should_abort_excluded_inverted(cup_obs: Any, excluded: Sequence[str]) -> bool:
        return bool(
            cup_obs is not None
            and getattr(cup_obs, "is_cup_like", False)
            and getattr(cup_obs, "posture", "") == "inverted"
            and "inverted_body_enclose" in excluded
        )


class DropRelaxationPolicy:
    """놓기 OBB 2차 완화 정책: 이웃 충돌은 엄격 금지하고 매트 경계 미세 이탈만 허용한다."""

    MAX_RELAXED_OUTSIDE_CM: float = 1.5

    @classmethod
    def is_relaxed_acceptable(
        cls,
        choice: Any,
        *,
        min_clearance_cm: float,
        base_keepout_cm: float = 7.2,
    ) -> bool:
        if float(choice.clearance_cm) < float(min_clearance_cm):
            return False
        if float(choice.outside_cm) > cls.MAX_RELAXED_OUTSIDE_CM:
            return False
        pts = choice.box.edge_samples(0.5)
        if len(pts) > 0 and float(np.hypot(pts[:, 0], pts[:, 1]).min()) < float(base_keepout_cm) - 1e-6:
            return False
        return True


# ---------------------------------------------------------------------------
# 2026-12-10 오버홀 정책 (CLAUDE_OVERHAUL_SPEC D1~D3, 사용자 결정 반영)
# ---------------------------------------------------------------------------
class EmptyGraspDetectionPolicy:
    """J6 빈손(끝까지 닫힘) 판정 대상 계획을 정한다(D3).

    기존 규칙: 단단한 몸통 프리미티브 + 압축성 재질(비닐·종이) 제외 + 닫기 목표 >= 최소 명령각.
    강체 종이팩(`known_object=paper_pack`, `is_soft=False`)은 재질이 'paper'여도 압축성 예외에서 빼고 `side_enclose`도 포함해,
    허공에서 닫히면 운반(약 20s) 없이 바로 재파지/실패로 넘긴다.
    """

    BASE_PRIMITIVES: Tuple[str, ...] = ("center_enclose", "taper_body_enclose", "inverted_body_enclose")
    RIGID_PACK_PRIMITIVES: Tuple[str, ...] = ("center_enclose", "side_enclose")

    @classmethod
    def applies(cls, plan: Any, *, compressible_materials: Sequence[str], min_cmd_deg: float) -> bool:
        target = plan.target
        rigid_pack = PaperPackPolicy.is_rigid_paper_pack(target) and bool(
            OverhaulConfig.section("paper_pack").get("empty_check_rigid", True)
        )
        if rigid_pack:
            low_carton = getattr(getattr(plan, "spec", None), "max_contact_pad_z_cm", None) is not None
            return plan.strategy_primitive in cls.RIGID_PACK_PRIMITIVES and (
                low_carton or float(plan.close_deg) >= float(min_cmd_deg)
            )
        return (
            plan.strategy_primitive in cls.BASE_PRIMITIVES
            and target.material not in tuple(compressible_materials)
            and float(plan.close_deg) >= float(min_cmd_deg)
        )


class ChocopieCenterGraspPolicy:
    """초코파이 중앙 저손끝·최대 닫힘 파지(2026-12-10 사용자 결정, `task_spec.json chocopie.center_low_grasp`).

    (a) 최대 열림 J6=40°(서버 stage_*_j6_open_max=40), (b) 봉지 중앙 수직 접근·중립 J5(두 손끝 높이차 제한),
    (c) 닫힌 손끝을 바닥 바로 위(목표 0.55cm, 기존 바닥 하한·처짐 검사는 그대로)로, (d) J6 관절 한계까지 닫는다.
    `edge_pinch`는 기본값이 아니며 `offline_edge_candidates`로 오프라인 비교 후보만 만든다.
    """

    @staticmethod
    def is_chocopie(obj: DetectedObject) -> bool:
        if kind := getattr(obj, "kind", ""):
            return kind == "snack_bag"
        return str(getattr(obj, "known_object", "") or "") == "chocopie"

    @staticmethod
    def max_close_width_cm(close_j6_deg: float, close_width_ratio: float) -> float:
        """J6 `close_j6_deg`에서의 손끝 내폭을 `close_width_ratio`로 나눈 계획용 닫기 폭(cm)."""
        gap = GripperFingerModel.inner_gap_cm(close_j6_deg)
        return round(gap / max(float(close_width_ratio), 1e-6) + 1e-3, 3)

    @classmethod
    def build_spec(
        cls,
        obj: DetectedObject,
        *,
        profile: str,
        default_j5_deg: float,
        close_width_ratio: float,
        aligned_j5_fn: Callable[..., Tuple[Tuple[float, ...], int]],
        spec_cls: Type[Any],
        rule: GraspRule | None = None,
    ) -> Optional[Any]:
        if not cls.is_chocopie(obj):
            return None
        if rule is None:
            cfg = OverhaulConfig.chocopie_low_grasp()
            if not cfg.get("enabled", False):
                return None
        else:
            if rule.low_pouch is None:
                return None
            cfg = rule.low_pouch.model_dump()
        target_tip = float(cfg.get("target_closed_tip_z_cm", 0.55))
        pad_off = float(cfg.get("pad_offset_cm", 1.1))
        j6_hi = float(get_arm_profile(profile)["limits"][5][1])
        close_j6 = min(float(cfg.get("max_close_j6_deg", j6_hi)), j6_hi)
        close_w = cls.max_close_width_cm(close_j6, close_width_ratio)
        pad_z = round(target_tip + pad_off, 2)
        if rule is not None:
            narrow = min(obj.width_cm, obj.length_cm)
            pad_z = rule.pad_height.resolve(height_cm=obj.height_cm, width_cm=narrow, geometry_cm=pad_z)
            close_w = rule.close_width.resolve(height_cm=obj.height_cm, width_cm=narrow, geometry_cm=close_w)
        tx, ty = float(obj.x_cm), float(obj.y_cm)
        yaw = float(getattr(obj, "grasp_yaw_deg", 0.0))
        max_dev = float(cfg.get("max_j5_dev_deg", 15.0))
        neutral = round(float(default_j5_deg), 2)
        aligned, n_al = aligned_j5_fn(tx, ty, yaw, profile=profile, default_j5_deg=default_j5_deg, strict=True)
        j5_lo, j5_hi = (float(v) + float(OFFSETS_DEG[4]) for v in get_arm_profile(profile)["limits"][4])
        # 중립 J5가 1순위. 이웃에 막히면 단축 정렬·직교(±90°) J5도 보되, 두 손끝 높이차(max_finger_dz_cm)로 '같은 높이'를 강제한다.
        j5s: List[float] = [neutral]
        for v in list(aligned[: max(n_al, 0)]) + [neutral + 90.0, neutral - 90.0]:
            v = round(float(v), 2)
            if j5_lo <= v <= j5_hi and abs(v - neutral) <= max_dev and all(abs(v - u) > 0.5 for u in j5s):
                j5s.append(v)
        return spec_cls(
            grasp_primitive="center_enclose",
            target_xy_cm=(round(tx, 2), round(ty, 2)),
            pad_z_cm=pad_z,
            close_width_cm=close_w,
            grasp_yaw_deg=round(_wrap_axis_180(yaw), 1),
            j5_candidates=tuple(j5s),
            recommended_j5_deg=j5s[0],
            reason=(f"{'과자봉지' if rule is not None else '초코파이'} 중앙 저손끝 최대 닫힘 파지(목표 손끝 {target_tip:.2f}cm, 닫힘 J6 {close_j6:.0f}°, "
                    f"수직·중립 J5={j5s[0]:.0f}°±{max_dev:.0f}°)"),
            n_aligned_j5=len(j5s),
            strict_j5=True,
            prefer_vertical=True,
            target_closed_tip_z_cm=target_tip,
            max_finger_dz_cm=float(cfg.get("max_finger_dz_cm", 0.3)),
            check_descent_droop=bool(cfg.get("check_descent_droop", True)),
            max_closed_tip_z_cm=(None if cfg.get("max_closed_tip_z_cm") is None else float(cfg["max_closed_tip_z_cm"])),
        )

    @staticmethod
    def offline_edge_candidates(
        obj: DetectedObject,
        footprint_cm: Optional[Sequence[Sequence[float]]],
        open_gap_cm: float,
        *,
        max_chord_cm: float = 4.8,
    ) -> List[Tuple[Tuple[float, float], float, float]]:
        """오프라인 A/B용 실링 날개 모서리 후보(현 <= 4.8cm). 실행 경로에서는 쓰지 않는다."""
        from .grasp_strategy import _flat_pouch_edge_candidates  # 순환 임포트 회피

        cfg = {"edge_margin_cm": max(0.0, float(open_gap_cm) - float(max_chord_cm)), "min_chord_cm": 2.0}
        return _flat_pouch_edge_candidates(obj, footprint_cm, open_gap_cm, cfg)


class VinylSteepWristFloorPolicy:
    """비닐을 가파른 J5(|J5-90°| > 45°)로 집을 때 손끝 바닥 여유를 더한다(D1.4).

    J5를 크게 돌리면 한쪽 손가락 팁이 내려가고 서보 처짐(soft arrival 3.1°)이 겹쳐 Pi에서 0.20cm path_reject가 났다.
    추가 여유 = TCP(cm)·sin(sag)·|sin(J5-90°)|, 상한 `extra_margin_cap_cm`.
    """

    @staticmethod
    def extra_margin_cm(material: str, j5_real_deg: float, j6_deg: float) -> float:
        cfg = OverhaulConfig.section("vinyl_steep_wrist")
        if not cfg.get("enabled", False) or str(material) != "vinyl":
            return 0.0
        dev = abs(float(j5_real_deg) - 90.0)
        if dev <= float(cfg.get("j5_dev_threshold_deg", 45.0)):
            return 0.0
        sag = math.radians(float(cfg.get("soft_arrival_sag_deg", 3.1)))
        raw = GripperFingerModel.tcp_cm(j6_deg) * math.sin(sag) * abs(math.sin(math.radians(dev)))
        return round(min(float(cfg.get("extra_margin_cap_cm", 0.6)), raw), 3)


class CupGraspPriorityPolicy:
    """요플레(컵형 플라스틱) 림 파지 vs 테이퍼 몸통 우선순위(D1.5).

    누운 컵은 테이퍼 몸통 감싸기가 먼저다(기존). 깊이 림 힌트(유효 깊이만, `RimPatchGate`)로 림을 집는 것은
    컵 관측의 형상 불신(`shape_untrusted`, 색종이 정리 등으로 외곽선이 잘림)일 때만 막는다. 힌트 자체의 유효성
    (유효 깊이 아님 → 버림)은 상류 `RimPatchGate`가 맡고, 입구 좌표가 있으면 힌트가 입구 4.5cm 안인지 호출부가
    본다(종전 규칙). 입구 좌표가 없는 누운 컵 림 힌트는 HEAD처럼 허용한다(`test_rim_hint_xy_guides_rim_pinch`).
    """

    @staticmethod
    def rim_hint_allowed(cup_obs: Any, rim_hint_xy_cm: Optional[Sequence[float]]) -> bool:
        if rim_hint_xy_cm is None or len(rim_hint_xy_cm) < 2:
            return False
        return not bool(getattr(cup_obs, "shape_untrusted", False))


# ---------------------------------------------------------------------------
# D2: 부착물 스윕·운반 높이·장축 장애물 분해
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class AttachedObject:
    """집은 물체의 3D 표본점을 J5 프레임에 고정한 부착물 계약.

    `T_J5_obj = inverse(T_world_J5(q_grasp)) × T_world_obj`를 표본점(`pts_j5_m`, m)으로 저장하고,
    임의 자세에서 `T_world_obj(q) = T_world_J5(q) × T_J5_obj`로 옮긴다. J5 프레임을 쓰므로 J6에 따라 바뀌는 TCP와 무관하다.
    """

    name: str
    pts_j5_m: np.ndarray
    standing_rigid: bool = False

    @staticmethod
    def _object_points_cm(obj: DetectedObject, xy_inflate_cm: float) -> np.ndarray:
        yaw = math.radians(float(getattr(obj, "grasp_yaw_deg", 0.0)))
        u_w = np.array([math.cos(yaw), math.sin(yaw)])
        u_l = np.array([-u_w[1], u_w[0]])
        w2 = 0.5 * float(obj.width_cm) + float(xy_inflate_cm)
        l2 = 0.5 * float(obj.length_cm) + float(xy_inflate_cm)
        h = max(0.1, float(obj.height_cm))
        c = np.array([float(obj.x_cm), float(obj.y_cm)])
        pts = []
        for sw in (-1.0, 0.0, 1.0):
            for sl in (-1.0, 0.0, 1.0):
                xy = c + sw * w2 * u_w + sl * l2 * u_l
                for z in (0.0, 0.5 * h, h):
                    pts.append((float(xy[0]), float(xy[1]), z))
        return np.asarray(pts, dtype=float)

    @classmethod
    def from_grasp(
        cls, obj: DetectedObject, grasp_servo_deg: Sequence[float], *, xy_inflate_cm: Optional[float] = None,
    ) -> "AttachedObject":
        cfg = OverhaulConfig.section("held_object_sweep")
        infl = float(cfg.get("xy_inflate_cm", 0.3) if xy_inflate_cm is None else xy_inflate_cm)
        real = servo_to_real(list(grasp_servo_deg)[:6])
        mat, _ = fk_frames(real[:5])
        world_m = cls._object_points_cm(obj, infl) / 100.0
        pts_j5 = (world_m - mat[:3, 3]) @ mat[:3, :3]
        standing = PaperPackPolicy.is_standing_pack(obj)
        return cls(name=f"{obj.material}#{obj.track_id}", pts_j5_m=pts_j5, standing_rigid=standing)

    def world_pts_cm(self, servo_deg: Sequence[float]) -> np.ndarray:
        real = servo_to_real(list(servo_deg)[:6])
        mat, _ = fk_frames(real[:5])
        return (self.pts_j5_m @ mat[:3, :3].T + mat[:3, 3]) * 100.0

    def world_pts_cm_batch(self, t_j5: np.ndarray) -> np.ndarray:
        """(N,4,4) J5 끝단 변환 → (N,M,3) 물체 표본점(cm)."""
        rot_t = t_j5[:, :3, :3].transpose(0, 2, 1)
        return (self.pts_j5_m[None] @ rot_t + t_j5[:, None, :3, 3]) * 100.0

    def bottom_z_cm(self, servo_deg: Sequence[float]) -> float:
        return float(self.world_pts_cm(servo_deg)[:, 2].min())

    def below_tip_extent_cm(self, servo_deg: Sequence[float]) -> float:
        """손끝(TCP) 아래로 물체가 내려가는 길이(cm). 운반 높이 하한 계산용."""
        from .kinematics import tip_state  # 지연 임포트(모듈 상단 의존 최소화)

        tip_m, _, _ = tip_state(servo_to_real(list(servo_deg)[:6]))
        return max(0.0, float(tip_m[2]) * 100.0 - self.bottom_z_cm(servo_deg))


class CarryHeightPolicy:
    """부착물 하단 돌출을 반영한 동적 운반(TCP) 높이 후보(D2.3). 기본 꺼짐이면 기존 목록 그대로."""

    @staticmethod
    def ordered_heights(
        base_heights: Sequence[float],
        attached: Optional[AttachedObject],
        neighbors: Sequence[Obstacle],
        grasp_servo_deg: Sequence[float],
    ) -> Tuple[List[float], str]:
        cfg = OverhaulConfig.section("dynamic_carry_height")
        base = [float(h) for h in base_heights]
        if not cfg.get("enabled", False) or attached is None:
            return base, ""
        below = attached.below_tip_extent_cm(grasp_servo_deg)
        top = max([float(o.height_cm) for o in neighbors] + [0.0])
        tcp_min = top + below + float(cfg.get("safety_margin_cm", 1.0))
        tall = [float(h) for h in cfg.get("tall_heights_cm", (16.0, 18.0, 20.0))]
        pool = tall if below >= float(cfg.get("tall_protrusion_cm", 6.0)) else base
        out = [h for h in pool if h >= tcp_min]
        if not out:
            out = [h for h in sorted(set(base + tall)) if h >= tcp_min] or [max(base + tall)]
        note = f"동적 운반 높이: 돌출 {below:.1f}cm + 이웃 {top:.1f}cm → TCP 하한 {tcp_min:.1f}cm, 후보 {out}"
        return out, note


class ElongatedObstacleDecomposer:
    """장축비 >= 1.5 물체를 장축 방향 2~3개 원기둥(각 조각의 외접원)으로 나눈다(D2.1). 기본 꺼짐이면 None."""

    @staticmethod
    def parts(obj: DetectedObject, margin_cm: float) -> Optional[List[Tuple[float, float, float]]]:
        cfg = OverhaulConfig.section("multi_cylinder_obstacles")
        if not cfg.get("enabled", False):
            return None
        w, length = max(float(obj.width_cm), 0.5), max(float(obj.length_cm), 0.5)
        short, long_ = min(w, length), max(w, length)
        aspect = long_ / short
        if aspect < float(cfg.get("min_aspect", 1.5)):
            return None
        n = 3 if aspect >= float(cfg.get("three_part_min_aspect", 2.5)) else 2
        yaw = math.radians(float(getattr(obj, "grasp_yaw_deg", 0.0)))
        # width는 grasp_yaw 방향, length는 그 수직 방향(`_flat_pouch_edge_candidates`와 같은 규약)
        ax = (math.cos(yaw), math.sin(yaw)) if w >= length else (-math.sin(yaw), math.cos(yaw))
        seg = long_ / n
        r = 0.5 * math.hypot(short, seg) + float(margin_cm)
        out = []
        for k in range(n):
            off = -0.5 * long_ + (k + 0.5) * seg
            out.append((float(obj.x_cm) + off * ax[0], float(obj.y_cm) + off * ax[1], r))
        return out


class HeldObjectSweepChecker:
    """운반 구간에서 집은 물체(부착물) 표본점이 바닥·이웃 원기둥을 쓸지 않는지 검사한다(D2.2, 기본 꺼짐).

    `check_segment`(팔·집게 몸체 검사)가 통과한 구간에만 추가로 부른다. 바닥: 물체 최저점 >= -floor_tol.
    이웃: 표본점이 원기둥(반경·높이) 안이면 충돌. 집기 직후(시작)·놓기 직전(끝) 지지 띠(support_band_cm) 안의
    바닥 접촉은 물체가 원래 바닥·색종이에 놓여 있는 상태이므로 면제한다.
    """

    @staticmethod
    def check(
        start_servo: Sequence[float],
        goal_servo: Sequence[float],
        attached: AttachedObject,
        neighbors: Sequence[Obstacle] = (),
        *,
        steps: int = 31,
        support_start: bool = False,
        support_end: bool = False,
    ) -> Tuple[bool, str]:
        cfg = OverhaulConfig.section("held_object_sweep")
        floor_tol = float(cfg.get("floor_tol_cm", 0.3))
        band = float(cfg.get("support_band_cm", 1.5))
        a = np.asarray(list(start_servo)[:6], dtype=float)
        b = np.asarray(list(goal_servo)[:6], dtype=float)
        alphas = np.linspace(0.0, 1.0, max(2, int(steps)))
        q = a[None, :] + alphas[:, None] * (b - a)[None, :]
        real = np.asarray([servo_to_real(row.tolist())[:5] for row in q], dtype=float)
        t_end, _ = fk_frames_batch(real)
        pts = attached.world_pts_cm_batch(t_end)  # (N, M, 3)
        z_min = pts[:, :, 2].min(axis=1)
        z_start, z_end = float(z_min[0]), float(z_min[-1])
        # 지지 띠: 집기 직후(물체가 아직 원래 자리에서 band 이내로 들린 표본)·놓기 직전(내려놓는 자리 band 이내) 표본은
        # 원래 놓인 상태의 접촉(바닥·맞닿은 이웃)이라 면제한다.
        near_start = support_start & (alphas < 0.5) & (z_min <= z_start + band)
        near_end = support_end & (alphas >= 0.5) & (z_min <= z_end + band)
        exempt = near_start | near_end
        for i, zm in enumerate(z_min):
            if zm >= -floor_tol or exempt[i]:
                continue
            return False, f"부착물 바닥 침범(표본 {i}/{len(alphas) - 1}: 물체 최저 {zm:.2f}cm)"
        for ob in neighbors:
            d = np.hypot(pts[:, :, 0] - float(ob.x_cm), pts[:, :, 1] - float(ob.y_cm))
            hit = (d < float(ob.radius_cm)) & (pts[:, :, 2] < float(ob.height_cm))
            # 집기 자리(시작)·놓기 자리(끝)에서 이미 맞닿아 있던 이웃은 그 구간에서 원래 접촉으로 본다(장애물 여유 반경 중첩).
            if (support_start and hit[0].any()) or (support_end and hit[-1].any()):
                continue
            hit[exempt] = False
            if hit.any():
                i = int(np.argmax(hit.any(axis=1)))
                return False, f"부착물 이웃 '{ob.name}' 충돌(표본 {i}/{len(alphas) - 1})"
        return True, "OK"

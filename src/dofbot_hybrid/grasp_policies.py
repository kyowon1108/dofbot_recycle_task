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

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np

from .config import get_arm_profile, load_json_config, load_task_spec
from .kinematics import (
    _GRIP_GEOM,
    OFFSETS_DEG,
    base_angle,
    body_pts_m,
    fk_frames,
    fk_frames_batch,
    grip_hull_m,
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


@dataclass(frozen=True)
class PaperPackPolicy:
    """Task 1 보라 종이팩(`paper_pack`, 3.5×5.0×12.0cm) 전용 파지 정책."""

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
        return str(getattr(obj, "known_object", "") or "") == "paper_pack"

    @classmethod
    def is_standing_pack(cls, obj: DetectedObject) -> bool:
        return cls.is_rigid_paper_pack(obj) and str(getattr(obj, "posture", "")) in ("standing", "upright")

    @classmethod
    def is_lying_pack(cls, obj: DetectedObject) -> bool:
        return cls.is_rigid_paper_pack(obj) and not cls.is_standing_pack(obj)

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
                for dj in cls.lying_tight_jitter_deg:
                    eff_w = narrow * math.cos(math.radians(abs(dj))) + major * math.sin(math.radians(abs(dj)))
                    if eff_w > float(open_gap_cm) - 0.15:
                        continue
                    deg = round(base_j5 + dj, 2)
                    servo = deg - j5_off
                    if j5_lo <= servo <= j5_hi and all(abs(deg - s) > 0.5 for s in candidates):
                        candidates.append(deg)
        if not candidates:
            return None
        close_w = round(max(cls.lying_min_close_cm, min(narrow - 0.3, cls.lying_max_close_cm)), 2)
        pad_z = round(max(1.2, min(cls.lying_max_pad_z_cm, float(obj.height_cm) * 0.45)), 2)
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
        fracs = OverhaulConfig.section("paper_pack").get("side_j5_search_fracs", (0.0, 0.25, 0.5, 0.75, 1.0))
        out: List[Tuple[float, float, float]] = []
        for frac in fracs:
            j5_real = round(90.0 + float(frac) * (aligned - 90.0), 2)
            if not (j5_lo <= j5_real - j5_off <= j5_hi):
                continue
            if any(abs(j5_real - o[0]) < 0.5 for o in out):
                continue
            jaw = _wrap_axis_180(b_deg - j5_real)
            eff_w = cls.eff_width_cm(narrow, major, jaw, yaw_deg)
            if eff_w <= limit + 1e-9:
                out.append((j5_real, round(eff_w, 3), round(jaw, 2)))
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
        close_w = round(max(cls.lying_min_close_cm, min(eff_w - 0.3, cls.lying_max_close_cm)), 2)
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
            return plan.strategy_primitive in cls.RIGID_PACK_PRIMITIVES and float(plan.close_deg) >= float(min_cmd_deg)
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
    ) -> Optional[Any]:
        cfg = OverhaulConfig.chocopie_low_grasp()
        if not cls.is_chocopie(obj) or not cfg.get("enabled", False):
            return None
        target_tip = float(cfg.get("target_closed_tip_z_cm", 0.55))
        pad_off = float(cfg.get("pad_offset_cm", 1.1))
        j6_hi = float(get_arm_profile(profile)["limits"][5][1])
        close_j6 = min(float(cfg.get("max_close_j6_deg", j6_hi)), j6_hi)
        close_w = cls.max_close_width_cm(close_j6, close_width_ratio)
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
            pad_z_cm=round(target_tip + pad_off, 2),
            close_width_cm=close_w,
            grasp_yaw_deg=round(_wrap_axis_180(yaw), 1),
            j5_candidates=tuple(j5s),
            recommended_j5_deg=j5s[0],
            reason=(f"초코파이 중앙 저손끝 최대 닫힘 파지(목표 손끝 {target_tip:.2f}cm, 닫힘 J6 {close_j6:.0f}°, "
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

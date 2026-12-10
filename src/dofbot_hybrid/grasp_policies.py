"""OOP 파지·놓기 정책 모듈 (`grasp_policies.py`).

실기 실패 원인별로 분산되어 있던 하드코딩 규칙을 객체지향 정책 클래스로 모은다:
  - `RigidCuboidBodyChecker`: 직육면체(서 있는 종이팩 등) 3D 경계 vs 집게 몸체(`body_pts_m`) 및 진입 경로 무충돌 검사
  - `PaperPackPolicy`: 보라 종이팩(`paper_pack` 3.5×5.0×12.0cm) 서 있음(수직 상단 → 불가/얕을 때 측면 수평 `side_enclose`)·누움(강체 `is_soft=False`, ±15° 회전 금지) 전략
  - `VinylGraspGuardPolicy`: 납작 비닐/구긴 종이의 허공 파지(`tip_z > height + 0.15cm`) 차단
  - `CupFallbackGuardPolicy`: 제외된 뒤집힌 컵이 `"컵 자세 불명"`으로 추락하는 분기 차단
  - `DropRelaxationPolicy`: 이웃 충돌은 엄격 차단(`clearance >= min_clearance`)하면서 매트 경계 미세 이탈(`<= 1.5cm`)만 허용하는 2차 놓기 폴백

단위: cm·도. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Type

import numpy as np

from .config import get_arm_profile
from .kinematics import OFFSETS_DEG, base_angle, body_pts_m, fk_frames, servo_to_real
from .vision_bridge import DetectedObject


def _wrap_axis_180(deg: float) -> float:
    return float(deg) % 180.0


def _min_axis_diff_deg(a_deg: float, b_deg: float) -> float:
    diff = abs((float(a_deg) - float(b_deg)) % 180.0)
    return min(diff, 180.0 - diff)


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
    def build_standing_side_spec(
        cls,
        obj: DetectedObject,
        *,
        open_gap_cm: float,
        profile: str,
        spec_cls: Type[Any],
    ) -> Optional[Any]:
        """서 있는 종이팩 2순위(수평 측면 파지): 수직 상단 불가/얕을 때 `pad_z ~ 9.0cm`에서 J5=90° 수평 집게로 방사 접근."""
        tx, ty = float(obj.x_cm), float(obj.y_cm)
        r = math.hypot(tx, ty)
        if r < 1e-6:
            return None
        narrow = min(float(obj.width_cm), float(obj.length_cm))
        major = max(float(obj.width_cm), float(obj.length_cm))
        height = float(obj.height_cm)
        yaw = float(getattr(obj, "grasp_yaw_deg", 0.0))

        # J5_real = 90.0° 는 방사면 기준 좌우 수평 집게(개방축 yaw_tan = base_angle - 90°)
        j5_lo, j5_hi = (float(v) for v in get_arm_profile(profile)["limits"][4])
        j5_real = 90.0
        j5_servo = j5_real - float(OFFSETS_DEG[4])
        if not (j5_lo <= j5_servo <= j5_hi):
            return None

        b_deg = float(base_angle(tx, ty))
        jaw_tan = _wrap_axis_180(b_deg - j5_real)
        d_rad = math.radians(_min_axis_diff_deg(yaw, jaw_tan))
        eff_w = narrow * abs(math.cos(d_rad)) + major * abs(math.sin(d_rad))
        if eff_w > float(open_gap_cm) - cls.standing_side_max_eff_width_margin_cm:
            return None

        pad_z = round(max(cls.standing_side_min_pad_z_cm, height - cls.standing_side_height_offset_cm), 2)
        close_w = round(max(cls.lying_min_close_cm, min(eff_w - 0.3, cls.lying_max_close_cm)), 2)
        ux, uy = tx / r, ty / r
        return spec_cls(
            grasp_primitive="side_enclose",
            target_xy_cm=(round(tx, 2), round(ty, 2)),
            pad_z_cm=pad_z,
            close_width_cm=close_w,
            grasp_yaw_deg=round(jaw_tan, 1),
            j5_candidates=(j5_real,),
            recommended_j5_deg=j5_real,
            reason=f"서 있는 종이팩 측면 수평 파지 (수평폭 {eff_w:.1f}cm, pad_z={pad_z:.1f}cm, J5=90°)",
            n_aligned_j5=1,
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
    """납작 연질 물체(비닐·구긴 종이)의 허공 파지를 차단한다."""

    @staticmethod
    def is_floating_grasp(target: DetectedObject, plan: Any) -> bool:
        if PaperPackPolicy.is_rigid_paper_pack(target):
            return False
        if target.material not in ("vinyl", "paper"):
            return False
        height = float(target.height_cm)
        if height > 2.6:
            return False
        tip_z = float(plan.grasp.tip_cm[2])
        return tip_z > max(2.15, height + 0.15)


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

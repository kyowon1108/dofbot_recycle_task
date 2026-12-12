"""세운 종이팩 '축 관통 감싸기': 집게 축이 팩 세로 중심축을 지나게, 가까우면 수직·멀면 비스듬히 위에서 감싼다.

2026-12-12 사용자 지시와 우리 근거:
- 요플레처럼 가까우면 수직으로 내려가 잡고, 수직이 안 닿는 거리에서는 같은 겨냥(팩 중심축)을 유지한 채 기울기만 늘린다.
- 기존 옆잡기는 패드 높이만 정하고 집게를 최대한 눕혀서, 키 12cm 팩에서는 집게 뿌리가 팩 앞쪽 꼭대기 모서리에 걸리고
  (단면 실험 experiments/20261212_pack_side_view.png, 몸체 53점 침범), 면 정렬 후보가 빠지면 대각선 모서리 잡기가 됐다
  (6물체 7차 실기 033558: J5 42°, 면과 16° 어긋남).
- J5→위에서 본 닫힘 방향은 집게가 기울면 선형이 아니다. FK 실측(기울기 45°, 팔방향 119°): J5 60°→닫힘 51.7°(단순식 59°),
  J5 120°→7.1°(단순식 179°). 보정식 `닫힘 = b − 90 − atan(tan(J5−90)·cos 기울기)`가 51.2°/6.8°로 맞는다.
  그래서 기울기마다 J5를 이 식의 역으로 구해 닫힘 선이 팩 면과 평행하게 한다.
수치는 configs/orchestrator.json `grasp_tamp_overhaul.paper_pack.axis_grasp`에서 읽는다.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, List, Mapping, Sequence, Tuple

import numpy as np

from .grasp_policies import OverhaulConfig, PaperPackPolicy
from .grasp_strategy import GraspTargetSpec
from .ik_pair_solver import contact_j6
from .kinematics import OFFSETS_DEG, TIP_CORR_CM, base_angle, fk_frames, get_arm_profile
from .orch_settings import OrchestratorSettings
from .plan_types import PickPlan, PlanError
from .vision_bridge import DetectedObject


def axis_cfg() -> Mapping[str, Any]:
    return OverhaulConfig.section("paper_pack").get("axis_grasp") or {}


def enabled_for(obj: DetectedObject) -> bool:
    """세운 팩이면 켠다. 이름 없는 세운 팩(Task2 다른 조 팩, kind=carton)은 설정 apply_to_unnamed_carton일 때만(치수는 검출 실측)."""
    cfg = axis_cfg()
    if not bool(cfg.get("enabled", False)) or not PaperPackPolicy.is_standing_pack(obj):
        return False
    if obj.known_object == "paper_pack":
        return True
    return bool(cfg.get("apply_to_unnamed_carton", False)) and not obj.known_object and obj.kind == "carton"


def test2_far_config(obj: DetectedObject, settings: OrchestratorSettings) -> Mapping[str, Any]:
    """Test2 원거리 세운 팩에 한해 추가 파지 탐색을 사용한다."""
    if not settings.test2_carton_grasp or not enabled_for(obj):
        return {}
    cfg = axis_cfg().get("test2_far") or {}
    return cfg if cfg and math.hypot(obj.x_cm, obj.y_cm) >= float(cfg["min_radius_cm"]) else {}


def contact_pads_cm(
    plan: PickPlan, settings: OrchestratorSettings, *, pad_offset_cm: float | None = None,
) -> np.ndarray:
    """계획의 접촉 J6에서 두 패드 중심의 작업 좌표(cm)."""
    if plan.spec is None:
        raise PlanError("종이팩 접촉 모델: 파지 사양 없음")
    real = plan.grasp.real_deg[:5]
    j6 = contact_j6(plan.spec, real, plan.open_deg, plan.close_deg)
    offset = settings.pad_mid_from_tip_cm if pad_offset_cm is None else pad_offset_cm
    pads = PaperPackPolicy.contact_pad_centers_cm(real, j6, offset)
    pads[:, :2] -= TIP_CORR_CM
    return pads


def _wrap90(a: float) -> float:
    """선 방향 각(180° 주기)을 (−90, 90]로."""
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


def tilt_aware_j5(x: float, y: float, jaw_yaw_deg: float, tilt_deg: float, profile: str) -> List[float]:
    """위에서 본 닫힘 선이 `jaw_yaw_deg`가 되는 J5 실각 후보(관절 범위 안, 90°에 가까운 순)."""
    b = float(base_angle(x, y))
    phi = _wrap90(b - 90.0 - float(jaw_yaw_deg))
    c = max(1e-3, math.cos(math.radians(float(tilt_deg))))
    theta = math.degrees(math.atan(math.tan(math.radians(phi)) / c)) if abs(phi) < 89.999 else math.copysign(90.0, phi)
    lo, hi = (float(v) for v in get_arm_profile(profile)["limits"][4])
    off = float(OFFSETS_DEG[4])
    out = []
    for k in (-1, 0, 1):
        j5 = round(90.0 + theta + 180.0 * k, 2)
        if lo <= j5 - off <= hi:
            out.append(j5)
    return sorted(out, key=lambda v: abs(v - 90.0))


def closing_yaw_from_fk(real_deg5: Sequence[float]) -> float:
    """FK로 잰 실제 닫힘 선의 위에서 본 각(0~180). 집게 메시 기준 닫힘 축은 J5 프레임 x축."""
    mat, _ = fk_frames(list(real_deg5)[:5])
    c = mat[:3, 0]
    return math.degrees(math.atan2(float(c[1]), float(c[0]))) % 180.0


def plan_standing_pack_axis(
    target: DetectedObject, others: tuple, target_obs: Any, start_servo: Sequence[float], settings: OrchestratorSettings,
    plan_with_spec, *, failed_plan: PickPlan | None = None,
) -> Tuple[PickPlan, str]:
    """수직 가능하면 짧은 축 먼저, 비스듬하면 좌우 잡기 면 먼저(기울기 가파른 순 × 깊이 × 당김). 실패하면 PlanError."""
    cfg = axis_cfg()
    w, l = sorted((float(target.width_cm), float(target.length_cm)))
    h = float(target.height_cm)
    cx, cy = float(target.x_cm), float(target.y_cm)
    r = math.hypot(cx, cy)
    if r <= 0.0:
        raise PlanError("축 관통 감싸기: 접근 방향 없음")
    ux, uy = cx / r, cy / r
    narrow_yaw = float(target.grasp_yaw_deg)  # 단축(좁은 폭 w) 방향 = 얇은 축으로 잡을 때 닫힘 선
    tilts = [float(t) for t in cfg.get("tilts_deg", (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60))]
    depths = [float(d) for d in cfg.get("grip_depth_below_top_cm", (3.0, 2.5, 3.5))]
    cross = float(cfg.get("axis_cross_below_top_cm", 1.5))
    faces = []
    for face in cfg.get("faces", ("narrow", "wide")):
        if face == "narrow":
            faces.append(("얇은 축", narrow_yaw, w, float(settings.open_deg)))
        elif face == "wide":
            faces.append(("넓은 면", (narrow_yaw + 90.0) % 180.0, l, float(cfg.get("wide_open_deg", settings.open_deg))))
    max_err = float(cfg.get("max_closing_yaw_error_deg", 4.0))
    errors: List[str] = []
    extra = [float(v) for v in cfg.get("pull_toward_robot_cm", (0.0, 0.5, 1.0))]
    inside = float(cfg.get("pad_inside_face_cm", 1.5))
    inside_lat = float(cfg.get("pad_inside_face_lateral_cm", 0.75))
    vmax = float(cfg.get("vertical_tilt_max_deg", 15.0))
    radial_deg = math.degrees(math.atan2(uy, ux))
    far = test2_far_config(target, settings)
    previous_yaw = previous_depth = None
    if far and failed_plan is not None and failed_plan.spec is not None:
        previous_yaw = closing_yaw_from_fk(failed_plan.grasp.real_deg)
        previous_depth = failed_plan.target.height_cm - float(contact_pads_cm(failed_plan, settings)[:, 2].max())

    def lateral_dev(jaw: float) -> float:
        """닫힘 선이 접근(방사) 방향에 수직(좌우 잡기)에서 벗어난 각. 0이면 손가락이 팩 좌우 면을 감싼다."""
        return abs(_wrap90(jaw - (radial_deg + 90.0)))

    def radial_half() -> float:
        """접근 방향으로 본 팩 반 깊이(위에서 본 직육면체를 방사선에 투영)."""
        a = math.radians(radial_deg - narrow_yaw)
        return 0.5 * (w * abs(math.cos(a)) + l * abs(math.sin(a)))

    def try_face(face, tilt: float, depth_choices, pull_choices, *, check_contact: bool = False):
        label, jaw, width, open_deg = face
        for depth in depth_choices:
            pz = round(h - depth, 2)
            axis_past = max(0.0, depth - cross) * math.tan(math.radians(tilt))  # 집게 축이 팩 축을 꼭대기 아래 cross에서 지나는 패드 위치
            # 비스듬할수록 손바닥이 팩 로봇 쪽 윗모서리로 들어가므로, 축 교차 겨냥 다음으로 패드를 팩 중심·로봇 쪽으로 당긴다.
            shifts = list(dict.fromkeys([round(axis_past, 2)] + [round(-v, 2) for v in pull_choices]))
            lateral = lateral_dev(jaw) <= 45.0
            for past in shifts:
                # 패드 중심은 팩 앞뒤 면에서 안쪽에 둔다. 앞뒤 잡기는 당김이 닫힘 방향과 같아 먼 쪽 손가락이 뒷면을 못 넘으므로
                # 넉넉히(inside), 좌우 잡기는 당김이 닫힘 방향과 수직이라 두 손가락이 좌우 면을 그대로 감싸므로 패드 반폭만(inside_lateral).
                limit = inside_lat if lateral else inside
                if abs(past) > radial_half() - limit + 1e-6:
                    continue
                tx, ty = round(cx + ux * past, 2), round(cy + uy * past, 2)
                j5s = tilt_aware_j5(tx, ty, jaw, tilt, settings.profile)
                if not j5s:
                    errors.append(f"{label} {tilt:.0f}°: J5 범위 밖")
                    continue
                grip = "좌우 잡기" if lateral else "앞뒤 잡기"
                # side_enclose로 두어 기존 세운 팩 장치(제자리 닫기·FK 유효 폭·접촉 J6 몸체 검사)를 그대로 쓴다.
                spec = GraspTargetSpec(
                    "side_enclose", (tx, ty), pz, round(width, 2), jaw, tuple(j5s), j5s[0],
                    f"세운 팩 축 관통 감싸기 ({label}·{grip}, 기울기 {tilt:.0f}°, 꼭대기 −{depth:.1f}cm, 축 기준 {past:+.1f}cm)",
                    n_aligned_j5=len(j5s), strict_j5=True, task1_pitch_hints_deg=(tilt,),
                    top_clear_xy_cm=(cx, cy), cuboid_dims_cm=(w, l, h), cuboid_yaw_deg=narrow_yaw,
                    keep_conservative_j34=check_contact or previous_yaw is not None,
                )
                st = replace(settings, open_deg=open_deg, grasp_z_raise_steps_cm=(0.0,))
                try:
                    plan = plan_with_spec(target, others, target_obs, start_servo, st, spec)
                except PlanError as exc:
                    errors.append(f"{label} {tilt:.0f}°/−{depth:.1f}/{past:+.1f}: {str(exc)[:60]}")
                    continue
                actual_yaw = closing_yaw_from_fk(plan.grasp.real_deg)
                err = abs(_wrap90(actual_yaw - jaw))
                if err > max_err:
                    errors.append(f"{label} {tilt:.0f}°: FK 닫힘선 오차 {err:.1f}°")
                    continue
                note = spec.reason
                if check_contact or previous_yaw is not None:
                    pads = contact_pads_cm(plan, settings)
                    pad_depth = h - float(pads[:, 2].max())
                    if pad_depth < float(far["min_high_pad_depth_cm"]):
                        errors.append(f"{label} {tilt:.0f}°: 높은 패드 물림 {pad_depth:.2f}cm")
                        continue
                    a = math.radians(jaw)
                    tangent = (pads[:, 1] - cy) * math.cos(a) - (pads[:, 0] - cx) * math.sin(a)
                    along_face_half = (l if label == "얇은 축" else w) / 2.0
                    if max(abs(tangent)) > along_face_half - limit:
                        errors.append(f"{label} {tilt:.0f}°: 접촉 패드 옆면 끝 여유 부족")
                        continue
                    note += f" · 높은 패드 물림 {pad_depth:.2f}cm"
                    if previous_yaw is not None and previous_depth is not None:
                        face_changed = abs(_wrap90(actual_yaw - previous_yaw)) > 45.0
                        if not face_changed and pad_depth < previous_depth + float(far["retry_depth_gain_cm"]):
                            errors.append(f"{label} {tilt:.0f}°: 이전 파지와 접촉면·깊이 차이 부족")
                            continue
                        note += " · 새 관측 재시도"
                return replace(plan, plan_note=note), note
        return None

    if far:
        # 더 깊은 양쪽 접촉부터 찾는다. 앞뒤로 한 손가락만 낮아지는 후보는 이 탐색에서 제외한다.
        extra_pull = [float(v) for v in far["extra_pull_cm"]] if r <= float(far["max_extra_pull_radius_cm"]) else []
        lateral_faces = [face for face in faces if lateral_dev(face[1]) <= 45.0]
        for depth in far["grip_depth_below_top_cm"]:
            for tilt in far["tilts_deg"]:
                for face in lateral_faces:
                    got = try_face(face, float(tilt), (float(depth),), extra + extra_pull, check_contact=True)
                    if got is not None:
                        return got

    # 1) 가까워 수직(기울기 vmax 이하)으로 갈 수 있으면 짧은 축 먼저(어느 방향이든 위에서 감싼다).
    for tilt in (t for t in tilts if t <= vmax):
        for face in faces:
            got = try_face(face, tilt, depths, extra)
            if got is not None:
                return got
    # 2) 비스듬히 가야 하면 좌우 잡기 면(닫힘 선이 접근 방향에 가장 수직)을 모든 기울기에서 먼저 시도한다.
    #    2026-12-12 1물체 실기 040752: 반경 25cm에서 앞뒤 잡기(J5≈0°)는 먼 쪽 손가락이 꼭대기를 넘어가야 해 팩을 다 감싸지 못하고
    #    아슬아슬하게 들었다(사용자 관찰). 상대 조 손교시도 비스듬 파지는 로봇 쪽에서 좌우 면을 감싸고 손목은 면 맞춤만큼만 돌린다.
    oblique = [t for t in tilts if t > vmax]
    for face in sorted(faces, key=lambda f: lateral_dev(f[1])):
        for tilt in oblique:
            got = try_face(face, tilt, depths, extra)
            if got is not None:
                return got
    raise PlanError("축 관통 감싸기 해 없음 — " + " / ".join(errors[-6:]))

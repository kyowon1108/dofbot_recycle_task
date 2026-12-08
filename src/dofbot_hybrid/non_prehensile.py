"""비파지(Non-Prehensile) 동작 계획기(`non_prehensile.py`).

직접 파지가 불가능한 상황에서 3가지 비파지 전략을 계획한다:
  1) 근거리(`r = 8.2..12.5 cm`) 세운 병 방사형 패들 외향 전도 스윕(S2): 열린 `J6=40°, J5_real=180°`
  2) 작업 호(`r > 25.5 cm`) 밖/대형 물체 뒤쪽 후크·측면 대각선 긁기(Hook Pull / Lateral Edge Rake)
  3) 직접 파지 불가 컵 1회 짧은 밀기(Cup Push)

단위: cm·서보도. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import get_arm_profile
from .grasp_strategy import aligned_j5_candidates
from .kinematics import IKSolution, solve_continuous_pitch
from .live_detector import CupObservation
from .orch_settings import (
    CONSERVATIVE_MIN_J34_DEG,
    REPOS_PAD_MIN_LOW_CM,
    OrchestratorSettings,
    Servo,
)
from .placement import DropPlan
from .plan_types import MoveStep, PickPlan, PlanError, _check
from .safety import Obstacle
from .stage_select import object_obstacle
from .vision_bridge import DetectedObject

__all__ = [
    "_PushPoses",
    "_reposition_dirs",
    "_solve_push_poses",
    "_check_push_path",
    "_reposition_pick_plan",
    "_pull_object_corners_cm",
    "_solve_pull_waypoints",
    "_plan_pull_or_lateral_rake",
    "_plan_near_field_paddle_nudge",
    "plan_reposition",
]

# 밀기 자세 4개: (밀기 위, 밀기 시작, 밀기 끝, 밀기 후 들기)
_PushPoses = Tuple[IKSolution, IKSolution, IKSolution, IKSolution]


def _reposition_dirs(
    target: DetectedObject,
    settings: OrchestratorSettings,
    cup_obs: Optional[CupObservation],
) -> List[Tuple[float, float]]:
    """밀기 방향 후보: 접선(시계·반시계) → 접선+안쪽 → 컵 축 수직(관측 있을 때) → 안쪽."""
    cx, cy = float(target.x_cm), float(target.y_cm)
    r_base = max(math.hypot(cx, cy), 1e-6)
    in_u = (-cx / r_base, -cy / r_base)
    tan_cw = (-cy / r_base, cx / r_base)
    tan_ccw = (cy / r_base, -cx / r_base)
    raw_dirs: List[Tuple[float, float]] = [tan_cw, tan_ccw]
    for td in (tan_cw, tan_ccw):
        dx, dy = td[0] + 0.6 * in_u[0], td[1] + 0.6 * in_u[1]
        dn = math.hypot(dx, dy)
        if dn > 1e-4:
            raw_dirs.append((dx / dn, dy / dn))
    if cup_obs is not None and math.hypot(cup_obs.axis_xy[0], cup_obs.axis_xy[1]) > 0.5:
        ax, ay = float(cup_obs.axis_xy[0]), float(cup_obs.axis_xy[1])
        raw_dirs.extend([(-ay, ax), (ay, -ax)])
    raw_dirs.append(in_u)

    def _dir_score(d: Tuple[float, float]) -> float:
        ex, ey = cx + 2.0 * d[0], cy + 2.0 * d[1]
        sheet_pen = 0.0
        for s_cx, s_cy in settings.sheet_centers_cm.values():
            dist_s = math.hypot(ex - s_cx, ey - s_cy)
            if dist_s < 5.5:
                sheet_pen += (5.5 - dist_s) * 4.0
        end_r = math.hypot(ex, ey)
        return sheet_pen + end_r

    return sorted(raw_dirs, key=_dir_score)


def _solve_push_poses(
    settings: OrchestratorSettings,
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    pad_z: float,
    j5_deg: float,
    push_close_deg: float,
) -> Optional[_PushPoses]:
    """밀기 시작·끝(닫은 집게, 패드 중심) → 손끝 여유·J3/J4 하한 → 밀기 위(+5cm)·밀기 후 들기(+5.5cm)."""
    profile = settings.profile
    sx, sy = start_xy
    ex, ey = end_xy
    push_start = solve_continuous_pitch(
        sx, sy, pad_z, profile=profile, j5_deg=j5_deg, gripper_deg=push_close_deg, pad_offset_cm=settings.pad_mid_from_tip_cm
    )
    push_end = solve_continuous_pitch(
        ex, ey, pad_z, profile=profile, j5_deg=j5_deg, gripper_deg=push_close_deg, pad_offset_cm=settings.pad_mid_from_tip_cm
    )
    if push_start is None or push_end is None:
        return None
    if min(push_start.pad_low_cm, push_end.pad_low_cm) < REPOS_PAD_MIN_LOW_CM:
        return None
    if profile == "conservative" and (
        min(push_start.servo_deg[2], push_end.servo_deg[2]) < CONSERVATIVE_MIN_J34_DEG
        or min(push_start.servo_deg[3], push_end.servo_deg[3]) < CONSERVATIVE_MIN_J34_DEG
    ):
        return None
    above_start = solve_continuous_pitch(
        sx, sy, pad_z + 5.0, profile=profile, j5_deg=j5_deg, gripper_deg=push_close_deg, pad_offset_cm=settings.pad_mid_from_tip_cm
    )
    lift_clear = solve_continuous_pitch(
        ex, ey, pad_z + 5.5, profile=profile, j5_deg=j5_deg, gripper_deg=push_close_deg, pad_offset_cm=settings.pad_mid_from_tip_cm
    )
    if above_start is None or lift_clear is None:
        return None
    return above_start, push_start, push_end, lift_clear


def _check_push_path(
    start_servo: Sequence[float],
    poses: _PushPoses,
    others: Sequence[Obstacle],
    profile: str,
    park: Servo,
) -> None:
    """재배치 구간 안전 검사: 시작→밀기 위→밀기 시작→밀기 끝→들기→대기."""
    above_start, push_start, push_end, lift_clear = poses
    _check("시작→밀기 위", start_servo, above_start.servo_deg, others, profile)
    _check("밀기 위→시작점", above_start.servo_deg, push_start.servo_deg, others, profile)
    _check("사전 밀기", push_start.servo_deg, push_end.servo_deg, others, profile)
    _check("밀기 후 들기", push_end.servo_deg, lift_clear.servo_deg, others, profile)
    _check("재배치 후퇴→대기", lift_clear.servo_deg, park, others, profile)


def _reposition_pick_plan(
    target: DetectedObject,
    others: Tuple[Obstacle, ...],
    settings: OrchestratorSettings,
    push_close_deg: float,
    pad_z: float,
    end_xy: Tuple[float, float],
    poses: _PushPoses,
) -> PickPlan:
    """재배치 명령열(위 대기 → 밀기 시작 하강 → 1회 짧은 밀기 → 들기 → 대기 자세)과 놓기 자리표시 계획을 묶는다."""
    above_start, _push_start, push_end, lift_clear = poses
    ex, ey = end_xy
    open_deg = settings.open_deg
    park = tuple(settings.park_pose_deg)
    steps = (
        MoveStep("approach", "위 대기", tuple(above_start.servo_deg)),
        MoveStep("approach", "밀기 시작 하강", tuple(_push_start.servo_deg)),
        MoveStep("grasp", "1회 짧은 밀기", tuple(push_end.servo_deg)),
        MoveStep("lift", "들기", tuple(lift_clear.servo_deg)),
        MoveStep("retreat", "대기 자세", park),
    )
    drop_stub = DropPlan(
        ok=True,
        material=target.material,
        method="reposition",
        reason="1회 사전 재배치(B)",
        target_xy_cm=(round(ex, 2), round(ey, 2)),
        drop_z_cm=pad_z,
        carry_height_cm=round(pad_z + 5.5, 2),
        waypoints_servo=(
            tuple(lift_clear.servo_deg),
            tuple(lift_clear.servo_deg),
            tuple(push_end.servo_deg),
            tuple(lift_clear.servo_deg),
        ),
        gripper_open_deg=open_deg,
        drop_open_servo=park,
    )
    return PickPlan(
        target=target,
        neighbors=others,
        grasp_tip_cm=(round(ex, 2), round(ey, 2), round(float(push_end.tip_cm[2]), 2)),
        open_deg=open_deg,
        close_deg=push_close_deg,
        grasp=push_end,
        pregrasp=above_start,
        drop=drop_stub,
        steps=steps,
        strategy_primitive="reposition",
        profile=settings.profile,
    )


def _pull_object_corners_cm(
    target: DetectedObject,
    footprint_cm: Optional[Sequence[Sequence[float]]],
) -> np.ndarray:
    """대상 발자국 또는 직사각형 근사에서 XY 꼭짓점 점군(cm)을 구한다."""
    if footprint_cm is not None and len(footprint_cm) >= 3:
        arr = np.asarray(footprint_cm, dtype=float)[:, :2]
        if arr.ndim == 2 and len(arr) >= 3 and np.all(np.isfinite(arr)):
            return arr
    cx, cy = float(target.x_cm), float(target.y_cm)
    hw = 0.5 * max(float(target.width_cm), 1.0)
    hl = 0.5 * max(float(target.length_cm), 1.0)
    yaw_rad = math.radians(float(getattr(target, "grasp_yaw_deg", 0.0)))
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
    ux, uy = ca, sa
    vx, vy = -sa, ca
    return np.array(
        [
            [cx + sx * hw * ux + sy * hl * vx, cy + sx * hw * uy + sy * hl * vy]
            for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
        ],
        dtype=float,
    )


def _solve_pull_waypoints(
    settings: OrchestratorSettings,
    pts_xy: Sequence[Tuple[float, float]],
    tip_z: float,
    j5_deg: float,
    pull_close_deg: float,
    above_extra_cm: float,
    lift_extra_cm: float,
) -> Optional[Tuple[IKSolution, List[IKSolution], IKSolution]]:
    """끌기 경유점(위 대기 → 착지 → [중간] → 끝 → 들기) IK를 tip_z 기준(pad_offset=0)으로 푼다."""
    profile = settings.profile
    min_j34 = CONSERVATIVE_MIN_J34_DEG if profile == "conservative" else 0.0
    above_start = solve_continuous_pitch(
        pts_xy[0][0],
        pts_xy[0][1],
        tip_z + above_extra_cm,
        profile=profile,
        j5_deg=j5_deg,
        gripper_deg=pull_close_deg,
        pad_offset_cm=0.0,
        min_servo_j34_deg=min_j34,
    )
    if above_start is None:
        return None
    ground_sols: List[IKSolution] = []
    for px, py in pts_xy:
        sol = solve_continuous_pitch(
            px,
            py,
            tip_z,
            profile=profile,
            j5_deg=j5_deg,
            gripper_deg=pull_close_deg,
            pad_offset_cm=0.0,
            min_pad_low_cm=REPOS_PAD_MIN_LOW_CM,
            min_servo_j34_deg=min_j34,
        )
        if sol is None or sol.pad_low_cm < REPOS_PAD_MIN_LOW_CM:
            return None
        ground_sols.append(sol)
    lift_clear = solve_continuous_pitch(
        pts_xy[-1][0],
        pts_xy[-1][1],
        tip_z + lift_extra_cm,
        profile=profile,
        j5_deg=j5_deg,
        gripper_deg=pull_close_deg,
        pad_offset_cm=0.0,
        min_servo_j34_deg=min_j34,
    )
    if lift_clear is None:
        return None
    return above_start, ground_sols, lift_clear


def _plan_pull_or_lateral_rake(
    target: DetectedObject,
    scene: Sequence[DetectedObject],
    start_servo: Sequence[float],
    settings: OrchestratorSettings,
    *,
    footprint_cm: Optional[Sequence[Sequence[float]]] = None,
) -> PickPlan:
    """작업 호 밖·대형 물체를 뒤쪽 후크 또는 비어 있는 측면 대각선 긁기(Lateral Rake)로 작업 영역 안으로 당긴다."""
    cfg = dict(getattr(settings, "pull_into_workspace", {}) or {})
    hook_max_r = float(cfg.get("hook_max_radius_cm", 27.5))
    target_r = float(cfg.get("target_radius_cm", 17.5))
    tip_z = float(cfg.get("tip_z_cm", 1.5))
    above_extra = float(cfg.get("above_z_extra_cm", 5.0))
    lift_extra = float(cfg.get("lift_z_extra_cm", 5.5))
    edge_clear = float(cfg.get("lateral_edge_clear_cm", 1.8))

    profile = settings.profile
    park = tuple(settings.park_pose_deg)
    others = tuple(object_obstacle(o, settings) for o in scene if o.track_id != target.track_id)
    pull_close_deg = min(165.0, float(get_arm_profile(profile)["limits"][5][1]))

    cx, cy = float(target.x_cm), float(target.y_cm)
    r_c = max(math.hypot(cx, cy), 1e-6)
    ux, uy = cx / r_c, cy / r_c
    corners = _pull_object_corners_cm(target, footprint_cm)
    r_vals = np.hypot(corners[:, 0], corners[:, 1])
    r_far = float(r_vals.max())

    ex_base, ey_base = target_r * ux, target_r * uy
    candidates: List[Tuple[str, List[Tuple[float, float]]]] = []

    hook_r = r_far + 1.2
    if hook_r <= hook_max_r:
        sx, sy = hook_r * ux, hook_r * uy
        mx, my = 0.5 * (sx + ex_base), 0.5 * (sy + ey_base)
        candidates.append(("hook_pull", [(round(sx, 2), round(sy, 2)), (round(mx, 2), round(my, 2)), (round(ex_base, 2), round(ey_base, 2))]))

    u_left = (-uy, ux)
    u_right = (uy, -ux)
    rel = corners - np.array([cx, cy], dtype=float)
    for side_name, side_u in (("left", u_left), ("right", u_right)):
        lat_proj = rel[:, 0] * side_u[0] + rel[:, 1] * side_u[1]
        side_span = max(1.5, float(lat_proj.max()))
        for r_off in (0.0, -1.2, 1.0):
            r_anchor = min(max(r_c + r_off, 21.5), hook_max_r - 0.5)
            ax_lat = side_span + edge_clear
            px_s = r_anchor * ux + ax_lat * side_u[0]
            py_s = r_anchor * uy + ax_lat * side_u[1]
            if math.hypot(px_s, py_s) > hook_max_r + 0.3:
                continue
            r_mid = max(target_r + 2.5, min(r_c - 1.8, 23.5))
            px_m = r_mid * ux + 0.25 * ax_lat * side_u[0]
            py_m = r_mid * uy + 0.25 * ax_lat * side_u[1]
            candidates.append(
                (
                    f"lateral_rake_{side_name}",
                    [
                        (round(px_s, 2), round(py_s, 2)),
                        (round(px_m, 2), round(py_m, 2)),
                        (round(ex_base, 2), round(ey_base, 2)),
                    ],
                )
            )

    last_err = "원거리/대형 물체 끌어오기 안전 경로 해 없음"
    for method, pts_xy in candidates:
        dx = pts_xy[-1][0] - pts_xy[0][0]
        dy = pts_xy[-1][1] - pts_xy[0][1]
        drag_yaw = math.degrees(math.atan2(dy, dx)) % 180.0
        j5_raw = list(aligned_j5_candidates(pts_xy[0][0], pts_xy[0][1], (drag_yaw + 90.0) % 180.0, profile=profile, default_j5_deg=float(settings.default_j5_deg)))
        j5_cands = list(dict.fromkeys([float(settings.default_j5_deg)] + [float(j) for j in j5_raw[:2]]))
        for j5_deg in j5_cands:
            solved = _solve_pull_waypoints(
                settings,
                pts_xy,
                tip_z,
                j5_deg,
                pull_close_deg,
                above_extra,
                lift_extra,
            )
            if solved is None:
                continue
            above_start, ground_sols, lift_clear = solved
            try:
                _check("시작→끌기 위", start_servo, above_start.servo_deg, others, profile)
                _check("끌기 위→시작점", above_start.servo_deg, ground_sols[0].servo_deg, others, profile)
                for idx in range(len(ground_sols) - 1):
                    lbl = "측면 걸기" if idx == 0 else "안쪽 끌어오기"
                    _check(lbl, ground_sols[idx].servo_deg, ground_sols[idx + 1].servo_deg, others, profile)
                _check("끌기 후 들기", ground_sols[-1].servo_deg, lift_clear.servo_deg, others, profile)
                _check("끌기 후퇴→대기", lift_clear.servo_deg, park, others, profile)
            except PlanError as exc:
                last_err = str(exc)
                continue

            end_sol = ground_sols[-1]
            ex, ey = pts_xy[-1]
            steps_list: List[MoveStep] = [
                MoveStep("approach", "위 대기", tuple(above_start.servo_deg)),
                MoveStep("approach", "끌기 시작 하강", tuple(ground_sols[0].servo_deg)),
            ]
            for idx, g_sol in enumerate(ground_sols[1:]):
                lbl = "측면 걸기" if (idx == 0 and len(ground_sols) > 2) else "안쪽 끌어오기"
                steps_list.append(MoveStep("grasp", lbl, tuple(g_sol.servo_deg)))
            steps_list.extend(
                [
                    MoveStep("lift", "들기", tuple(lift_clear.servo_deg)),
                    MoveStep("retreat", "대기 자세", park),
                ]
            )
            drop_stub = DropPlan(
                ok=True,
                material=target.material,
                method=method.split("_")[0] if method.startswith("hook") else "lateral_rake",
                reason=f"원거리/대형 끌어오기({method})",
                target_xy_cm=(round(ex, 2), round(ey, 2)),
                drop_z_cm=tip_z,
                carry_height_cm=round(tip_z + lift_extra, 2),
                waypoints_servo=(
                    tuple(lift_clear.servo_deg),
                    tuple(lift_clear.servo_deg),
                    tuple(end_sol.servo_deg),
                    tuple(lift_clear.servo_deg),
                ),
                gripper_open_deg=settings.open_deg,
                drop_open_servo=park,
            )
            return PickPlan(
                target=target,
                neighbors=others,
                grasp_tip_cm=(round(ex, 2), round(ey, 2), round(float(end_sol.tip_cm[2]), 2)),
                open_deg=settings.open_deg,
                close_deg=pull_close_deg,
                grasp=end_sol,
                pregrasp=above_start,
                drop=drop_stub,
                steps=tuple(steps_list),
                strategy_primitive="reposition",
                profile=profile,
                plan_note=f"비파지 끌어오기({method})",
            )
    raise PlanError(last_err)


def _plan_near_field_paddle_nudge(
    target: DetectedObject,
    scene: Sequence[DetectedObject],
    start_servo: Sequence[float],
    settings: OrchestratorSettings,
) -> PickPlan:
    """근거리(`r = 8.2..12.5 cm`) 세운 병을 열린 패들(`J6=40°, J5_real=180°`) 접선-외향 스윕(S2)으로 밖(`r>=11~15cm`)으로 넘어뜨린다."""
    cfg = dict(getattr(settings, "near_field_paddle_nudge", {}) or {})
    r_b = math.hypot(float(target.x_cm), float(target.y_cm))
    az_deg = math.degrees(math.atan2(float(target.y_cm), float(target.x_cm)))
    r_tcp = max(
        r_b + float(cfg.get("tcp_radial_offset_cm", 2.2)),
        float(cfg.get("min_tcp_radius_cm", 11.2)),
    )
    sweep_z_cfg = float(cfg.get("sweep_z_cm", 4.0))
    above_z = float(cfg.get("above_z_cm", 8.5))
    app_off = float(cfg.get("approach_az_offset_deg", 42.0))
    ent_off = float(cfg.get("entry_az_offset_deg", 30.0))
    exit_off = float(cfg.get("exit_az_offset_deg", 24.0))
    push_extra = float(cfg.get("push_out_extra_r_cm", 3.0))
    min_push_r = float(cfg.get("min_push_out_r_cm", 15.0))
    az_lo, az_hi = [float(v) for v in (cfg.get("az_clamp_deg") or (12.0, 168.0))]
    paddle_j5 = float(cfg.get("paddle_j5_real_deg", 180.0))
    min_pad_low = float(cfg.get("min_pad_low_cm", 0.35))

    profile = settings.profile
    open_deg = float(settings.open_deg)
    park = tuple(settings.park_pose_deg)
    min_j34 = CONSERVATIVE_MIN_J34_DEG if profile == "conservative" else 0.0
    others = tuple(object_obstacle(o, settings) for o in scene if o.track_id != target.track_id)
    target_obs = object_obstacle(target, settings)
    all_obs = others + (target_obs,)

    def _pt(rad: float, az: float) -> Tuple[float, float]:
        az_c = max(az_lo, min(az_hi, az))
        return (
            round(rad * math.cos(math.radians(az_c)), 2),
            round(rad * math.sin(math.radians(az_c)), 2),
        )

    last_err = "근거리 방사 패들 스윕(S2) 안전 경로 해 없음"
    for z_sw in dict.fromkeys((sweep_z_cfg, 3.5)):
        for sign in (+1.0, -1.0):
            r_out = max(min_push_r, r_tcp + push_extra)
            wps = [
                ("위 대기", "approach", *_pt(max(14.0, r_tcp + 2.0), az_deg + sign * app_off), above_z, True),
                ("외측 하강", "approach", *_pt(max(13.5, r_tcp + 1.5), az_deg + sign * app_off), z_sw, True),
                ("접선 진입", "approach", *_pt(r_tcp, az_deg + sign * ent_off), z_sw, True),
                ("외향 전도 접촉", "grasp", *_pt(r_tcp, az_deg), z_sw, False),
                ("바깥 밀어내기", "grasp", *_pt(r_out, az_deg - sign * exit_off), z_sw, False),
                ("들기", "lift", *_pt(r_out, az_deg - sign * exit_off), above_z, False),
            ]
            sols: List[IKSolution] = []
            for _lbl, _ph, x, y, z, _need_tgt in wps:
                sol = solve_continuous_pitch(
                    x, y, z,
                    profile=profile,
                    j5_deg=paddle_j5,
                    gripper_deg=open_deg,
                    min_pad_low_cm=min_pad_low,
                    min_servo_j34_deg=min_j34,
                )
                if sol is None:
                    sols = []
                    break
                sols.append(sol)
            if not sols:
                continue

            try:
                _check("시작→패들 위 대기", start_servo, sols[0].servo_deg, all_obs, profile, steps=41)
                for i in range(len(sols) - 1):
                    obs_seg = all_obs if (wps[i][5] and wps[i + 1][5]) else others
                    _check(f"{wps[i][0]}→{wps[i + 1][0]}", sols[i].servo_deg, sols[i + 1].servo_deg, obs_seg, profile, steps=41)
                _check("들기→대기 자세", sols[-1].servo_deg, park, others, profile, steps=41)
            except PlanError as exc:
                last_err = str(exc)
                continue

            steps_tuple = tuple(
                MoveStep(wps[i][1], wps[i][0], tuple(sols[i].servo_deg))
                for i in range(len(sols))
            ) + (MoveStep("retreat", "대기 자세", park),)
            ex, ey = wps[4][2], wps[4][3]
            push_end = sols[4]
            lift_clear = sols[5]
            drop_stub = DropPlan(
                ok=True,
                material=target.material,
                method="near_paddle_nudge",
                reason="근거리 방사 패들 외향 전도 스윕(S2)",
                target_xy_cm=(round(ex, 2), round(ey, 2)),
                drop_z_cm=z_sw,
                carry_height_cm=above_z,
                waypoints_servo=(
                    tuple(lift_clear.servo_deg),
                    tuple(lift_clear.servo_deg),
                    tuple(push_end.servo_deg),
                    tuple(lift_clear.servo_deg),
                ),
                gripper_open_deg=open_deg,
                drop_open_servo=park,
            )
            return PickPlan(
                target=target,
                neighbors=others,
                grasp_tip_cm=(round(ex, 2), round(ey, 2), round(float(push_end.tip_cm[2]), 2)),
                open_deg=open_deg,
                close_deg=open_deg,
                grasp=push_end,
                pregrasp=sols[0],
                drop=drop_stub,
                steps=steps_tuple,
                strategy_primitive="reposition",
                profile=profile,
                plan_note="근거리 방사 패들 외향 전도 스윕(S2)",
            )
    raise PlanError(last_err)


def plan_reposition(
    target: DetectedObject,
    scene: Sequence[DetectedObject],
    start_servo: Sequence[float],
    settings: OrchestratorSettings,
    *,
    cup_obs: Optional[CupObservation] = None,
    footprint_cm: Optional[Sequence[Sequence[float]]] = None,
) -> PickPlan:
    """직접 파지 불가 근거리 병 전도(S2)·컵 짧은 밀기·원거리/대형 물체 끌어오기(후크/측면 긁기) 경로를 만든다."""
    r_obj = math.hypot(float(target.x_cm), float(target.y_cm))
    near_cfg = dict(getattr(settings, "near_field_paddle_nudge", {}) or {})
    if (
        str(target.material).lower().strip() == "plastic"
        and bool(near_cfg.get("enabled", True))
        and float(near_cfg.get("min_object_radius_cm", 8.2)) <= r_obj <= float(near_cfg.get("max_object_radius_cm", 12.5))
        and float(target.height_cm) >= float(near_cfg.get("min_object_height_cm", 5.0))
    ):
        try:
            return _plan_near_field_paddle_nudge(target, scene, start_servo, settings)
        except PlanError:
            pass

    pull_cfg = getattr(settings, "pull_into_workspace", {}) or {}
    direct_max_r = float(pull_cfg.get("direct_max_radius_cm", 25.5))
    use_pull_first = (r_obj > direct_max_r) or (str(target.material).lower().strip() != "plastic")
    if use_pull_first:
        return _plan_pull_or_lateral_rake(target, scene, start_servo, settings, footprint_cm=footprint_cm)

    profile = settings.profile
    park = tuple(settings.park_pose_deg)
    others = tuple(object_obstacle(o, settings) for o in scene if o.track_id != target.track_id)
    cx, cy = float(target.x_cm), float(target.y_cm)
    pad_z = round(max(2.6, min(float(target.height_cm) * 0.48, 3.2)), 2)
    push_close_deg = min(150.0, float(get_arm_profile(profile)["limits"][5][1]))

    last_err = "재배치 안전 경로 해 없음"
    for ux, uy in _reposition_dirs(target, settings, cup_obs):
        sx, sy = cx - 2.5 * ux, cy - 2.5 * uy
        ex, ey = cx + 2.0 * ux, cy + 2.0 * uy
        if not (10.0 <= math.hypot(sx, sy) <= 25.8 and 10.0 <= math.hypot(ex, ey) <= 25.8):
            continue
        yaw_deg = math.degrees(math.atan2(uy, ux)) % 180.0
        j5s = aligned_j5_candidates(sx, sy, yaw_deg, profile=profile, default_j5_deg=float(settings.default_j5_deg))
        for j5_deg in j5s[:2]:
            poses = _solve_push_poses(settings, (sx, sy), (ex, ey), pad_z, j5_deg, push_close_deg)
            if poses is None:
                continue
            try:
                _check_push_path(start_servo, poses, others, profile, park)
            except PlanError as exc:
                last_err = str(exc)
                continue
            return _reposition_pick_plan(target, others, settings, push_close_deg, pad_z, (ex, ey), poses)
    return _plan_pull_or_lateral_rake(target, scene, start_servo, settings, footprint_cm=footprint_cm)

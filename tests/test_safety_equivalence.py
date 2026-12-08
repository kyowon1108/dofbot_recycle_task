"""`check_segment`·FK/IK 배치 최적화(2026-12-08)의 판정 동등성 검증.

`_ref_*` 함수는 최적화 전 `safety.py`/`kinematics.py` 코드를 그대로 옮긴 참조 구현(표본별 스칼라 루프)이다.
최적화 대상이 아닌 보조 함수·상수(`_frame`, `ORIGINS`, `tcp_of`, `grip_hull_m`, `body_pts_m`, `_ik_planar`,
`rear_ok`, `_clear_or_retreat`, 상자 법선 등)는 바뀌지 않았으므로 모듈 것을 그대로 쓴다.

비교 기준(작업 지시): `ok`, 첫 위반 표본 번호, 위반 종류, `reason` 문자열은 완전히 같아야 하고 수치 필드는 1e-6 이내.
이 환경(numpy 2.2.6, macOS Accelerate)에서는 수치까지 비트 단위로 같아야 하므로 그것도 별도 테스트로 확인한다.
"""

from __future__ import annotations

import math
import re
import unittest
from collections import Counter
from typing import List, Optional, Sequence, Tuple

import numpy as np

from dofbot_hybrid import kinematics as K
from dofbot_hybrid import safety as S
from dofbot_hybrid.config import get_arm_profile, load_arm_limits, load_safety_config

PROFILES = ("conservative", "extended_verified")
NUM_FIELDS = ("min_body_z_cm", "min_pad_z_cm", "max_radius_cm", "max_shoulder_load", "min_neighbor_gap_cm")


# ---------------------------------------------------------------------------
# 참조 구현: kinematics.py (최적화 전 코드)
# ---------------------------------------------------------------------------
def _ref_rot_z(q_rad: float) -> np.ndarray:
    c, s = math.cos(q_rad), math.sin(q_rad)
    return K._frame(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), (0.0, 0.0, 0.0))


def _ref_fk_frames(real_deg_5: Sequence[float]) -> Tuple[np.ndarray, List[np.ndarray]]:
    t = np.eye(4)
    joints: List[np.ndarray] = []
    for origin, a_deg in zip(K.ORIGINS, real_deg_5):
        t = t @ origin
        joints.append(t)
        t = t @ _ref_rot_z(math.radians(a_deg - 90.0))
    return t, joints


def _ref_arm_points(real_deg: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    q5 = list(real_deg[:4]) + [90.0]
    t, joints = _ref_fk_frames(q5)
    tip_len = K.tcp_of(real_deg[5]) if len(real_deg) >= 6 else K.TCP_M
    pts = [j[:3, 3] for j in joints[1:]] + [t[:3, 3] + tip_len * t[:3, 2]]
    return np.array(pts), t[:3, 2]


def _ref_tip_state(real_deg: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, float]:
    pts, d = _ref_arm_points(real_deg)
    tilt = math.degrees(math.atan2(math.hypot(float(d[0]), float(d[1])), -float(d[2])))
    return pts[-1].astype(float), np.asarray(d, float), tilt


def _ref_gripper_low_points_cm(real_deg: Sequence[float]) -> Tuple[np.ndarray, float, float]:
    j5_mat, _ = _ref_fk_frames(real_deg[:5])
    j6 = float(real_deg[5]) if len(real_deg) >= 6 else 165.0
    hull_cm = (K.grip_hull_m(j6) @ j5_mat[:3, :3].T + j5_mat[:3, 3]) * 100.0
    pad_low_cm = float(hull_cm[:, 2].min())
    body = K.body_pts_m(j6)
    body_low_cm = float(((body @ j5_mat[:3, :3].T + j5_mat[:3, 3]) * 100.0)[:, 2].min()) if len(body) else pad_low_cm
    return hull_cm, body_low_cm, pad_low_cm


def _ref_shoulder_load(pts_m: np.ndarray) -> float:
    j2, j3, j4, j5, tip = pts_m
    xy = np.asarray(pts_m)[:, :2] - j2[:2]
    far = xy[int(np.argmax(np.linalg.norm(xy, axis=1)))]
    u = far / (np.linalg.norm(far) or 1.0)
    parts = ((j3, 1.0), ((j3 + j4) / 2.0, 0.3), (j4, 1.0), ((j4 + j5) / 2.0, 0.3), (j5, 1.5), (tip, 0.5))
    return abs(sum(w * float((q[:2] - j2[:2]).dot(u)) for q, w in parts)) * 100.0


def _ref_ik_grasp(x_m, y_m, z_m, tilt_from_vertical_deg, elbow_up=True, min_bend_deg=10.0):
    s = K._ik_planar(x_m, y_m, z_m, tilt_from_vertical_deg, elbow_up, min_bend_deg)
    if s is None:
        return None
    tx, ty, tz = x_m, y_m, z_m
    for _ in range(3):
        t, _ = _ref_fk_frames([a for a in s] + [90.0])
        p = t[:3, 3] + K.TCP_M * t[:3, 2]
        err = (x_m - float(p[0]), y_m - float(p[1]), z_m - float(p[2]))
        if max(abs(v) for v in err) < 1e-4:
            break
        tx, ty, tz = tx + err[0], ty + err[1], tz + err[2]
        s2 = K._ik_planar(tx, ty, tz, tilt_from_vertical_deg, elbow_up, min_bend_deg)
        if s2 is None:
            break
        s = s2
    return s


def _ref_solve_continuous_pitch(
    x_cm, y_cm, z_cm, *, profile="conservative", preferred_mode="auto", j5_deg=90.0, gripper_deg=40.0,
    pitch_candidates=None, apply_tip_corr=True, pad_offset_cm=0.0, min_pad_low_cm=0.0, min_servo_j34_deg=0.0,
    preferred_tilt_deg=None, also_check_open_deg=None,
) -> Optional[K.IKSolution]:
    prof = get_arm_profile(profile)
    limits = prof["limits"]
    load_limit = float(prof["max_shoulder_load"]) * float(prof["ik_load_ratio"])
    min_bend_deg = float(prof["min_bend_deg"])
    safety_cfg = load_safety_config()
    plan_body_cm = float(safety_cfg["body_floor_cm"]) + float(safety_cfg["planning_body_margin_cm"])
    plan_pad_cm = float(safety_cfg["pad_floor_cm"]) + float(safety_cfg["planning_pad_margin_cm"])
    eff_pad_floor = max(plan_pad_cm, float(min_pad_low_cm))
    corr_x, corr_y = K.TIP_CORR_CM if apply_tip_corr else (0.0, 0.0)
    tx_m = (x_cm + corr_x) / 100.0
    ty_m = (y_cm + corr_y) / 100.0
    tz_m = z_cm / 100.0
    radius_cm = math.hypot(x_cm, y_cm)
    pref_tilt, (t_lo, t_hi) = K._preferred_tilt_for_mode(radius_cm, preferred_mode)
    j5_rot_deg = abs(((float(j5_deg) - 90.0 + 90.0) % 180.0) - 90.0)
    if preferred_mode == "auto" and j5_rot_deg >= K.ROTATED_WRIST_J5_THRESH_DEG and radius_cm < K.ROTATED_WRIST_RADIUS_LIMIT_CM:
        pref_tilt = min(pref_tilt, K.PREF_TILT_ROTATED_WRIST_DEG)
    if preferred_tilt_deg is not None:
        pref_tilt = float(preferred_tilt_deg)
    if pitch_candidates is None:
        if radius_cm < K.NEAR_RADIUS_CM and preferred_mode in ("auto", "vertical"):
            raw_tilts = [float(t) for t in range(K.NEAR_INWARD_TILT_MIN_DEG, 85, K.DEFAULT_TILT_SWEEP_STEP_DEG)]
        else:
            raw_tilts = [float(t) for t in range(0, 85, K.DEFAULT_TILT_SWEEP_STEP_DEG)]
    else:
        raw_tilts = [float(t) for t in pitch_candidates]
    in_band = [t for t in raw_tilts if t_lo <= t <= t_hi]
    out_band = [t for t in raw_tilts if not (t_lo <= t <= t_hi)]
    ordered_tilts = sorted(in_band, key=lambda t: abs(t - pref_tilt)) + sorted(out_band, key=lambda t: abs(t - pref_tilt))
    best = None
    delta_m = (K.TCP_M - K.tcp_of(gripper_deg)) + float(pad_offset_cm) / 100.0
    base_r_m = max(math.hypot(tx_m, ty_m), 1e-9)
    for tilt in ordered_tilts:
        rad = math.radians(tilt)
        scale = 1.0 + delta_m * math.sin(rad) / base_r_m
        for up in (True, False):
            s4 = _ref_ik_grasp(tx_m * scale, ty_m * scale, tz_m - delta_m * math.cos(rad), tilt, elbow_up=up, min_bend_deg=min_bend_deg)
            if s4 is None:
                continue
            real = list(s4) + [float(j5_deg), float(gripper_deg)]
            servo = K.real_to_servo(real)
            if not all(lo <= a <= hi for a, (lo, hi) in zip(servo, limits)):
                continue
            if min_servo_j34_deg > 0.0 and (servo[2] < float(min_servo_j34_deg) or servo[3] < float(min_servo_j34_deg)):
                continue
            _, body_low, pad_low = _ref_gripper_low_points_cm(real)
            if body_low < plan_body_cm or pad_low < eff_pad_floor:
                continue
            if also_check_open_deg is not None:
                _, open_body_low, open_pad_low = _ref_gripper_low_points_cm(real[:5] + [float(also_check_open_deg)])
                if open_body_low < plan_body_cm or open_pad_low < eff_pad_floor:
                    continue
            pts, _ = _ref_arm_points(real)
            load = _ref_shoulder_load(pts)
            if load > load_limit:
                continue
            tip_m, d, actual_tilt = _ref_tip_state(real)
            radial_dot = (tx_m * float(d[0]) + ty_m * float(d[1])) / base_r_m
            signed_actual_tilt = math.degrees(math.atan2(radial_dot, -float(d[2])))
            band_penalty = 0.0 if (t_lo <= tilt <= t_hi) else 40.0
            cost = band_penalty + abs(tilt - pref_tilt) + 0.15 * load + (0.0 if up else 15.0)
            cand = K.IKSolution(
                servo_deg=tuple(round(v, 3) for v in servo),
                real_deg=tuple(round(v, 3) for v in real),
                tilt_from_vertical_deg=round(actual_tilt, 2),
                below_horizontal_deg=round(90.0 - actual_tilt, 2),
                approach_class=K.classify_approach(actual_tilt),
                shoulder_load=round(load, 2),
                body_low_cm=round(body_low, 3),
                pad_low_cm=round(pad_low, 3),
                tip_cm=(round(float(tip_m[0]) * 100.0, 2), round(float(tip_m[1]) * 100.0, 2), round(float(tip_m[2]) * 100.0, 2)),
                elbow_up=up,
                profile=prof["name"],
                signed_tilt_deg=round(signed_actual_tilt, 2),
            )
            if best is None or cost < best[0]:
                best = (cost, cand)
    return None if best is None else best[1]


# ---------------------------------------------------------------------------
# 참조 구현: safety.py (최적화 전 코드)
# ---------------------------------------------------------------------------
def _ref_cylinder_clearance(hull_cm, x_cm, y_cm, radius_cm, height_cm) -> float:
    center = np.array([x_cm, y_cm])
    xy = hull_cm[:, :2] - center
    az = xy.mean(0)
    az /= max(float(np.linalg.norm(az)), 1.0e-12)
    th = np.radians(np.arange(-80, 81, 10))
    directions = np.column_stack((az[0] * np.cos(th) - az[1] * np.sin(th), az[0] * np.sin(th) + az[1] * np.cos(th)))
    projected = np.einsum("ij,kj->ik", xy, directions) - radius_cm
    elev = np.linspace(0.0, math.pi / 2.0, 19)
    gap = (
        (projected[:, :, None] * np.cos(elev) + (hull_cm[:, 2] - height_cm)[:, None, None] * np.sin(elev))
        .min(axis=0)
        .max()
    )
    return float(gap)


def _ref_base_clearances(hull_cm) -> Tuple[float, float]:
    col_gap = _ref_cylinder_clearance(
        hull_cm, S.BASE_COLUMN["x"], S.BASE_COLUMN["y"], S.BASE_COLUMN["radius_cm"], S.BASE_COLUMN["height_cm"]
    )
    box_gap = float((np.einsum("ij,kj->ik", hull_cm, S._BOX_NORMALS).min(axis=0) - S._BOX_SUPPORT).max())
    return col_gap, box_gap


def _ref_check_segment(start_servo, goal_servo, neighbors=(), *, steps=41, profile="conservative", pad_floor_cm=None, observed=False):
    prof = get_arm_profile(profile)
    limits = prof["limits"]
    max_load = float(prof["max_shoulder_load"])
    reach_max = float(prof["reach_max_cm"])
    pad_lim = (
        S.OBSERVED_CONTACT_PAD_FLOOR_CM
        if observed and pad_floor_cm is None
        else (S.PAD_FLOOR_CM if pad_floor_cm is None else float(pad_floor_cm))
    )
    if len(start_servo) != 6 or len(goal_servo) != 6:
        return S.SafetyReport(False, "6개 관절값이 필요합니다", 0, 0.0, 0.0, 0.0, 0.0, 0.0, prof["name"])
    if not observed and not all(lo <= x <= hi for x, (lo, hi) in zip(goal_servo, limits)):
        return S.SafetyReport(False, "관절 목표가 프로필 한계 밖", 0, 0.0, 0.0, 0.0, 0.0, 0.0, prof["name"])
    samples_q = (
        np.asarray([goal_servo], dtype=float)
        if observed or steps <= 1
        else np.linspace(start_servo, goal_servo, max(11, int(steps)))
    )
    n_samples = len(samples_q)
    cam_pt = np.array(S._RIBBON_C_CM)
    prev = None
    min_body, min_pad = math.inf, math.inf
    max_r, max_l = 0.0, 0.0
    min_gap = math.inf
    lim_tuple = (S.BODY_FLOOR_CM, pad_lim, 1e-5, 1e-5)
    for idx, q in enumerate(samples_q):
        real = K.servo_to_real(q)
        arm_m, _ = _ref_arm_points(real)
        pts_cm = arm_m * 100.0
        tip_cm = pts_cm[-1]
        radius = math.hypot(float(tip_cm[0]), float(tip_cm[1]))
        load = _ref_shoulder_load(arm_m)
        hull_cm, body_low, pad_low = _ref_gripper_low_points_cm(real)
        min_body = min(min_body, body_low)
        min_pad = min(min_pad, pad_low)
        max_r = max(max_r, radius)
        max_l = max(max_l, load)
        rear_safe = S.rear_ok(float(tip_cm[0]), float(tip_cm[1])) and all(
            (float(pt[2]) >= S.REAR_LOW_Z_LIMIT_CM) or S.rear_ok(float(pt[0]), float(pt[1])) for pt in hull_cm
        )
        if not rear_safe or radius > reach_max or load > max_load:
            return S.SafetyReport(
                False,
                f"표본 {idx}/{n_samples-1}: 작업 범위/어깨 부하 한계 초과 (r={radius:.1f}, load={load:.1f}/{max_load:.1f})",
                idx + 1, min_body, min_pad, max_r, max_l, min_gap if math.isfinite(min_gap) else 0.0, prof["name"],
            )
        col_gap, box_gap = _ref_base_clearances(hull_cm)
        cur = (body_low, pad_low, col_gap, box_gap)
        if prev is None:
            prev = cur
        final = idx == n_samples - 1
        body_ok, pad_ok, col_ok, box_ok = (S._clear_or_retreat(v, p, lm, final) for v, p, lm in zip(cur, prev, lim_tuple))
        if not col_ok or not box_ok:
            return S.SafetyReport(
                False, f"표본 {idx}/{n_samples-1}: 베이스 기둥/앞 상자 간섭", idx + 1, min_body, min_pad, max_r, max_l,
                min_gap if math.isfinite(min_gap) else 0.0, prof["name"],
            )
        if not body_ok or not pad_ok:
            return S.SafetyReport(
                False, f"표본 {idx}/{n_samples-1}: 바닥 여유 위반 (body={body_low:.2f}, pad={pad_low:.2f})", idx + 1,
                min_body, min_pad, max_r, max_l, min_gap if math.isfinite(min_gap) else 0.0, prof["name"],
            )
        prev = cur
        if float(pts_cm[:, 2].max()) > S.TOP_CM:
            return S.SafetyReport(False, f"표본 {idx}: 팔 높이 {S.TOP_CM}cm 상한 초과", idx + 1, min_body, min_pad, max_r, max_l, 0.0, prof["name"])
        seg_pts = [
            pts_cm[i] + (pts_cm[i + 1] - pts_cm[i]) * f for i in range(len(pts_cm) - 1) for f in (0.0, 0.25, 0.5, 0.75)
        ] + [pts_cm[-1]]
        cam_gap = float(min(np.linalg.norm(p - cam_pt) for p in seg_pts))
        if cam_gap < S.CAM_CLEAR_CM:
            return S.SafetyReport(False, f"표본 {idx}: 리본 카메라 간격 {cam_gap:.1f}cm < {S.CAM_CLEAR_CM}cm", idx + 1, min_body, min_pad, max_r, max_l, 0.0, prof["name"])
        link_pts = [
            pts_cm[i] + (pts_cm[i + 1] - pts_cm[i]) * f for i in range(1, len(pts_cm) - 1) for f in (0.0, 0.25, 0.5, 0.75)
        ] + [pts_cm[-1]]
        link_arr = np.asarray(link_pts, dtype=float)
        for obs in neighbors:
            hull_gap = _ref_cylinder_clearance(hull_cm, obs.x_cm, obs.y_cm, obs.radius_cm, obs.height_cm)
            link_gap = _ref_cylinder_clearance(link_arr, obs.x_cm, obs.y_cm, obs.radius_cm + S.ARM_LINK_RADIUS_MARGIN_CM, obs.height_cm)
            gap = max(0.0, min(hull_gap, link_gap))
            min_gap = min(min_gap, gap)
            if gap <= 1e-5:
                return S.SafetyReport(
                    False, f"표본 {idx}/{n_samples-1}: 이웃 '{obs.name}' 충돌 위험", idx + 1, min_body, min_pad, max_r, max_l, gap, prof["name"],
                )
    return S.SafetyReport(
        ok=True, reason="OK", samples=n_samples, min_body_z_cm=round(min_body, 3), min_pad_z_cm=round(min_pad, 3),
        max_radius_cm=round(max_r, 2), max_shoulder_load=round(max_l, 2),
        min_neighbor_gap_cm=round(min_gap, 3) if math.isfinite(min_gap) else 999.0, profile=prof["name"],
    )


# ---------------------------------------------------------------------------
# 무작위 구간 생성(시드 고정): 정상 작업 / 바닥 근처 / 베이스 근처 / 관절 공간 무작위
# ---------------------------------------------------------------------------
def _violation_kind(reason: str) -> str:
    for key, name in (
        ("작업 범위", "range"), ("베이스", "base"), ("바닥", "floor"), ("상한", "top"),
        ("카메라", "camera"), ("충돌", "neighbor"), ("한계 밖", "limit"), ("6개", "arity"),
    ):
        if key in reason:
            return name
    return "ok" if reason == "OK" else "unknown"


def _first_sample(reason: str) -> Optional[int]:
    m = re.match(r"표본 (\d+)", reason)
    return int(m.group(1)) if m else None


def _make_cases(seed: int = 20261208) -> list:
    rng = np.random.default_rng(seed)
    park = list(load_arm_limits()["park_pose_deg"])
    cases: list = []

    def neighbors_near(xy, count, d_lo=2.5, d_hi=14.0):
        out = []
        for j in range(count):
            ang, dist = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(d_lo, d_hi)
            out.append(S.Obstacle(float(xy[0] + dist * math.cos(ang)), float(xy[1] + dist * math.sin(ang)),
                                  float(rng.uniform(1.5, 5.0)), float(rng.uniform(2.0, 15.0)), f"obs{j}"))
        return tuple(out)

    def options():
        kw = {"profile": PROFILES[int(rng.integers(2))], "steps": int(rng.choice([1, 11, 21, 31, 41]))}
        u = rng.random()
        if u < 0.2:
            kw["pad_floor_cm"] = 0.38
        elif u < 0.3:
            kw["pad_floor_cm"] = 0.0
        if rng.random() < 0.1:
            kw["observed"] = True
        return kw

    def ik_pose(x, y, z, profile, grip):
        sol = K.solve_continuous_pitch(x, y, z, profile=profile, gripper_deg=grip, j5_deg=float(rng.uniform(40, 140)))
        return None if sol is None else list(sol.servo_deg)

    def target_xy(r_lo, r_hi):
        r, th = rng.uniform(r_lo, r_hi), rng.uniform(math.radians(20), math.radians(160))
        return r * math.cos(th), r * math.sin(th)

    # (1) 정상 작업 구간 110개: 위 대기(또는 파크) → 목표 IK 자세, 집게 각도 변화 포함
    while len(cases) < 110:
        kw = options()
        x, y = target_xy(9, 25)
        a = ik_pose(x, y, rng.uniform(4, 12), kw["profile"], float(rng.choice([40.0, 70.0, 130.0])))
        b = ik_pose(x, y, rng.uniform(0.6, 4), kw["profile"], float(rng.choice([40.0, 70.0, 130.0])))
        if a is None or b is None:
            continue
        cases.append(("normal", park if rng.random() < 0.3 else a, b, neighbors_near((x, y), int(rng.integers(0, 4))), kw))
    # (2) 바닥 근처 90개: 낮은 목표 자세의 J2/J3를 흔들어 바닥 여유 경계 부근을 만든다
    while len(cases) < 200:
        kw = options()
        x, y = target_xy(9, 24)
        b = ik_pose(x, y, rng.uniform(0.2, 1.5), kw["profile"], float(rng.choice([40.0, 130.0])))
        if b is None:
            continue
        b[1] -= float(rng.uniform(0.0, 3.0))
        b[2] += float(rng.uniform(-1.5, 1.5))
        a = ik_pose(x, y, rng.uniform(3, 8), kw["profile"], b[5])
        if a is None:
            continue
        cases.append(("floor", a, b, neighbors_near((x, y), int(rng.integers(0, 4)), 1.0, 12.0), kw))
    # (3) 베이스 근처 70개: 집게 껍질이 베이스 기둥/앞 상자 1.5cm 안쪽까지 오는 자세를 기각 표집해 목표로 쓴다
    lim = np.array(get_arm_profile("conservative")["limits"], dtype=float)
    pool_q = rng.uniform(lim[:, 0], lim[:, 1], (6000, 6))
    real = pool_q + np.asarray(K.OFFSETS_DEG)
    pts, _, t_j5 = K.arm_geometry_batch(real)
    hull, counts, _, _ = K.gripper_low_points_cm_batch(real, t_j5)
    r_xy = np.hypot(hull[:, :, 0], hull[:, :, 1])
    near_col = np.any((r_xy < S.BASE_COLUMN["radius_cm"] + 1.5) & (hull[:, :, 2] < S.BASE_COLUMN["height_cm"] + 1.5), axis=1)
    near_box = np.any(
        (np.abs(hull[:, :, 0]) < S.BASE_BOX["x_half"] + 1.5) & (hull[:, :, 1] < S.BASE_BOX["y_front"] + 1.5)
        & (hull[:, :, 2] < S.BASE_BOX["z_top"] + 1.5), axis=1,
    )
    low_enough = (pts[:, :, 2] * 100.0).max(axis=1) <= S.TOP_CM
    pool = pool_q[(near_col | near_box) & low_enough]
    while len(cases) < 270:
        kw = options()
        b = [float(v) for v in pool[int(rng.integers(len(pool)))]]
        a = [float(v) for v in pool[int(rng.integers(len(pool)))]] if rng.random() < 0.5 else park
        cases.append(("base", a, b, neighbors_near((0.0, 8.0), int(rng.integers(0, 4))), kw))
    # (4) 관절 공간 무작위 60개(시작은 한계 밖 5° 허용, 목표 일부는 J2 한계 밖)
    while len(cases) < 330:
        kw = options()
        plim = get_arm_profile(kw["profile"])["limits"]
        a = [float(rng.uniform(lo - 5, hi + 5)) for lo, hi in plim]
        b = [float(rng.uniform(lo, hi)) for lo, hi in plim]
        if rng.random() < 0.15:
            b[1] = float(rng.uniform(155, 165))
        tip = K.arm_points(K.servo_to_real(b))[0][-1] * 100.0
        cases.append(("random", a, b, neighbors_near(tip[:2], int(rng.integers(0, 4)), 0.0, 10.0), kw))
    # (5) 경계 입력: 시작=목표, steps 0/2, 길이 오류, 비유한 값
    q = list(park)
    cases += [
        ("edge", q, q, (), {"steps": 31}),
        ("edge", q, q, (), {"steps": 0}),
        ("edge", park, cases[0][2], (), {"steps": 2}),
        ("edge", q[:5], q, (), {}),
        ("edge", [float("nan")] * 6, cases[0][2], (), {"steps": 31}),
        ("edge", q, [float("nan")] * 6, (), {"observed": True}),
    ]
    return cases


class TestSafetyEquivalence(unittest.TestCase):
    """기존 표본 루프 구현과 배치 구현의 판정 동등성."""

    @classmethod
    def setUpClass(cls) -> None:
        cfg_profiles = load_arm_limits()["profiles"]
        for name in PROFILES:
            assert name in cfg_profiles, f"configs/arm_limits.json에 프로필 {name} 없음"
        cls.cases = _make_cases()
        cls.results = []
        for cat, a, b, nb, kw in cls.cases:
            cls.results.append((cat, _ref_check_segment(a, b, nb, **kw), S.check_segment(a, b, nb, **kw), kw))

    def test_case_mix_covers_main_outcomes(self) -> None:
        kinds = Counter(_violation_kind(ref.reason) for _, ref, _, _ in self.results)
        cats = Counter(cat for cat, _, _, _ in self.results)
        self.assertGreaterEqual(sum(v for c, v in cats.items() if c != "edge"), 300, cats)
        for kind in ("ok", "range", "base", "floor", "top", "neighbor", "limit"):
            self.assertGreaterEqual(kinds[kind], 3, f"{kind} 표본 부족: {kinds}")
        self.assertTrue(any(len(nb) == 0 for _, _, _, nb, _ in self.cases))
        self.assertTrue(any(len(nb) == 3 for _, _, _, nb, _ in self.cases))

    def test_check_segment_matches_reference(self) -> None:
        for i, (cat, ref, new, kw) in enumerate(self.results):
            with self.subTest(case=i, cat=cat, kw=kw):
                self.assertEqual(new.ok, ref.ok)
                self.assertEqual(_violation_kind(new.reason), _violation_kind(ref.reason))
                self.assertEqual(_first_sample(new.reason), _first_sample(ref.reason))
                self.assertEqual(new.reason, ref.reason)
                self.assertEqual(new.samples, ref.samples)
                self.assertEqual(new.profile, ref.profile)
                for f in NUM_FIELDS:
                    a, b = getattr(new, f), getattr(ref, f)
                    if math.isnan(b):
                        self.assertTrue(math.isnan(a), f)
                    elif a != b:  # 무한대끼리는 같음으로 처리(inf - inf = nan)
                        self.assertLessEqual(abs(a - b), 1e-6, f)

    def test_check_segment_numeric_fields_bitwise_identical(self) -> None:
        # 이 환경에서 배치 구현은 원래 식과 같은 부동소수 연산 순서를 지키므로 수치도 비트 단위로 같아야 한다.
        diff = [
            (i, f, getattr(ref, f), getattr(new, f))
            for i, (_, ref, new, _) in enumerate(self.results)
            for f in NUM_FIELDS
            if not (getattr(ref, f) == getattr(new, f) or (math.isnan(getattr(ref, f)) and math.isnan(getattr(new, f))))
        ]
        self.assertEqual(diff, [])

    def test_check_pose_and_rim_path_follow_check_segment(self) -> None:
        park = list(load_arm_limits()["park_pose_deg"])
        self.assertEqual(S.check_pose(park), _ref_check_segment(park, park, steps=1))
        for cat, a, b, nb, kw in self.cases[:40]:
            with self.subTest(cat=cat):
                self.assertEqual(S.check_pose(b, nb, profile=kw["profile"]), _ref_check_segment(b, b, nb, steps=1, profile=kw["profile"]))


class TestClearanceBuildingBlocks(unittest.TestCase):
    """분기 한정 원기둥/상자 여유가 원래 전수 계산과 비트 단위로 같은지(임계 조기 종료 없이)."""

    def test_cylinder_and_box_bnb_bitwise_equal(self) -> None:
        rng = np.random.default_rng(7)
        q = rng.uniform([0, 0, -25, -25, 0, 10], [180, 152, 170, 170, 270, 165], (160, 6))
        real = q + np.asarray(K.OFFSETS_DEG)
        _, _, t_j5 = K.arm_geometry_batch(real)
        hull, counts, _, _ = K.gripper_low_points_cm_batch(real, t_j5)
        n = len(q)
        # 베이스 기둥 + 집게 근처 무작위 원기둥(안쪽·바깥 모두)
        cx = np.concatenate([np.zeros(n), hull[:, 0, 0] + rng.uniform(-8, 8, n)])
        cy = np.concatenate([np.zeros(n), hull[:, 0, 1] + rng.uniform(-8, 8, n)])
        rr = np.concatenate([np.full(n, S.BASE_COLUMN["radius_cm"]), rng.uniform(1.0, 5.0, n)])
        hh = np.concatenate([np.full(n, S.BASE_COLUMN["height_cm"]), rng.uniform(1.0, 15.0, n)])
        idx = np.concatenate([np.arange(n), np.arange(n)])
        sub = hull[idx]
        got = S._cylinder_clearance_bnb(sub[:, :, 0], sub[:, :, 1], sub[:, :, 2], counts[idx], cx, cy, rr, hh, np.full(2 * n, np.inf))
        box = S._box_clearance_bnb(hull, np.inf)
        for p in range(2 * n):
            h = hull[idx[p], : counts[idx[p]]]
            self.assertEqual(got[p], _ref_cylinder_clearance(h, cx[p], cy[p], rr[p], hh[p]), p)
        for i in range(n):
            self.assertEqual(box[i], _ref_base_clearances(hull[i, : counts[i]])[1], i)
        # 링크 점(13개) 전수 계산 경로
        link = hull[:, :13]
        dense = S._cylinder_clearance_dense(link, 3.0, 15.0, 2.5, 6.0)
        for i in range(n):
            self.assertEqual(dense[i], _ref_cylinder_clearance(link[i], 3.0, 15.0, 2.5, 6.0), i)


class TestKinematicsEquivalence(unittest.TestCase):
    """FK/IK 최적화가 기존 스칼라 함수 결과를 비트 단위로 유지하는지."""

    def test_rot_z_and_scalar_fk_family(self) -> None:
        rng = np.random.default_rng(11)
        for _ in range(300):
            q = rng.uniform(-60, 240, 6).tolist()
            a = rng.uniform(-7, 7)
            np.testing.assert_array_equal(K._rot_z(a), _ref_rot_z(a))
            t_new, j_new = K.fk_frames(q[:5])
            t_ref, j_ref = _ref_fk_frames(q[:5])
            np.testing.assert_array_equal(t_new, t_ref)
            for x, y in zip(j_new, j_ref):
                np.testing.assert_array_equal(x, y)
            for new_f, ref_f in ((K.arm_points, _ref_arm_points), (K.tip_state, _ref_tip_state), (K.gripper_low_points_cm, _ref_gripper_low_points_cm)):
                for x, y in zip(new_f(q), ref_f(q)):
                    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        # 반환 배열을 바꿔도 다음 호출이 오염되지 않아야 함(상수 _FK_BASE 공유 금지)
        _, joints = K.fk_frames([90.0] * 5)
        joints[0][:] = 0.0
        np.testing.assert_array_equal(K.fk_frames([90.0] * 5)[1][0], _ref_fk_frames([90.0] * 5)[1][0])

    def test_batch_functions_match_scalar_reference(self) -> None:
        rng = np.random.default_rng(12)
        q = rng.uniform(-60, 240, (300, 6))
        q[:, 5] = rng.uniform(0, 185, 300)
        pts, dirs, t_j5 = K.arm_geometry_batch(q)
        hull, counts, body, pad = K.gripper_low_points_cm_batch(q, t_j5)
        loads = K.shoulder_load_batch(pts)
        t_b, j_b = K.fk_frames_batch(q[:, :5])
        for i in range(len(q)):
            row = q[i].tolist()
            p_ref, d_ref = _ref_arm_points(row)
            h_ref, b_ref, pa_ref = _ref_gripper_low_points_cm(row)
            t_ref, j_ref = _ref_fk_frames(row[:5])
            np.testing.assert_array_equal(t_b[i], t_ref)
            np.testing.assert_array_equal(j_b[i], np.array(j_ref))
            np.testing.assert_array_equal(pts[i], p_ref)
            np.testing.assert_array_equal(dirs[i], d_ref)
            np.testing.assert_array_equal(hull[i, : counts[i]], h_ref)
            self.assertTrue(np.all(hull[i, counts[i]:] == h_ref[0]))
            self.assertEqual(body[i], b_ref)
            self.assertEqual(pad[i], pa_ref)
            self.assertEqual(loads[i], _ref_shoulder_load(p_ref))
            self.assertEqual(K.shoulder_load(p_ref), _ref_shoulder_load(p_ref))

    def test_ik_grasp_matches_reference(self) -> None:
        rng = np.random.default_rng(13)
        for _ in range(400):
            x, y, z = rng.uniform([-0.25, -0.05, -0.02], [0.25, 0.30, 0.15])
            tilt, up, bend = float(rng.uniform(0, 85)), bool(rng.integers(2)), float(rng.choice([6.0, 10.0]))
            self.assertEqual(K.ik_grasp(x, y, z, tilt, up, bend), _ref_ik_grasp(x, y, z, tilt, up, bend))

    def test_solve_continuous_pitch_matches_reference(self) -> None:
        rng = np.random.default_rng(14)
        found = 0
        for _ in range(150):
            x, y = float(rng.uniform(-22, 22)), float(rng.uniform(4, 30))
            z = float(rng.uniform(-0.5, 2.0) if rng.random() < 0.5 else rng.uniform(0, 12))
            kw = dict(
                profile=str(rng.choice(["conservative", "extended_verified", "extended_unverified"])),
                preferred_mode=str(rng.choice(["auto", "auto", "vertical", "angled", "frontal"])),
                j5_deg=float(rng.uniform(0, 180)),
                gripper_deg=float(rng.choice([40.0, 70.0, 130.0, rng.uniform(10, 165)])),
                pad_offset_cm=float(rng.choice([0.0, 1.46, 1.6])),
                min_pad_low_cm=float(rng.choice([0.0, 0.45])),
                min_servo_j34_deg=float(rng.choice([0.0, 5.0])),
                preferred_tilt_deg=None if rng.random() < 0.7 else float(rng.uniform(0, 80)),
                also_check_open_deg=None if rng.random() < 0.6 else float(rng.choice([40.0, 70.0])),
                apply_tip_corr=bool(rng.random() < 0.8),
            )
            if rng.random() < 0.2:
                kw["pitch_candidates"] = list(range(10, 65, 3))
            with self.subTest(x=x, y=y, z=z, kw=kw):
                ref = _ref_solve_continuous_pitch(x, y, z, **kw)
                self.assertEqual(K.solve_continuous_pitch(x, y, z, **kw), ref)
                found += ref is not None
        self.assertGreater(found, 30)


if __name__ == "__main__":
    unittest.main()

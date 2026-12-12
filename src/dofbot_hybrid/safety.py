"""3D 볼록 껍질·베이스·카메라·이웃 원기둥·어깨 부하 안전 게이트.

`wt/integ2/members/LKW/LKW_safety.py`의 기하 검사를 계승하되 `configs/arm_limits.json`의
프로필(`conservative` / `extended_unverified`)을 지원한다.
실행 환경: Mac Python 3.12 + numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import get_arm_profile, load_ribbon_pose, load_safety_config
from .kinematics import (
    OFFSETS_DEG,
    arm_geometry_batch,
    arm_points,
    gripper_low_points_cm,
    gripper_low_points_cm_batch,
    servo_to_real,
    shoulder_load_batch,
    tip_state,
)

_SAFETY = load_safety_config()
BODY_FLOOR_CM: float = float(_SAFETY["body_floor_cm"])  # 1.0cm (2026-11-18)
PAD_FLOOR_CM: float = float(_SAFETY["pad_floor_cm"])    # 0.2cm (2026-11-18)
OBSERVED_CONTACT_PAD_FLOOR_CM: float = float(_SAFETY.get("observed_contact_pad_floor_cm", PAD_FLOOR_CM))  # 실측 접촉 관측 시 적용할 패드 바닥 하한(cm)
TOP_CM: float = 33.0                                    # 2026-11-23 리본 카메라 받침 보호
CAM_CLEAR_CM: float = 7.0                               # 2026-11-23 팔 관절-카메라 최소 간격
ARM_LINK_RADIUS_MARGIN_CM: float = 0.0                  # 이웃 원기둥 검사 시 팔 링크(J2~J5) 외곽 추가 여유(cm)
REAR_LOW_Z_LIMIT_CM: float = 12.0                       # Pi 보드·배선 간섭 검사를 위해 hull_cm 후방 한계를 적용할 최대 높이(cm, 높은 대기/파크 자세 제외)

# 2026-11-23 베이스 기둥 및 앞 상자 실측/추정 모델 (`LKW_safety.py:76-85`)
BASE_COLUMN = {"x": 0.0, "y": 0.0, "radius_cm": 4.0, "height_cm": 10.7, "name": "베이스 기둥"}
BASE_BOX = {"x_half": 2.7 + 0.5, "y_front": 4.8 + 0.5, "z_top": 3.1 + 0.5}

_BOX_NORMALS = np.array(
    [
        (math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))
        for a in np.radians(range(0, 181, 10))
        for e in np.radians(range(0, 91, 10))
    ]
)
_BOX_NORMALS = np.maximum(_BOX_NORMALS, [float("-inf"), 0.0, 0.0])
_BOX_SUPPORT = (
    np.abs(_BOX_NORMALS[:, 0]) * BASE_BOX["x_half"]
    + _BOX_NORMALS[:, 1] * BASE_BOX["y_front"]
    + _BOX_NORMALS[:, 2] * BASE_BOX["z_top"]
)

_RIBBON_C_CM = tuple(float(v) for v in load_ribbon_pose()["robot"]["C_cm"])


def ribbon_camera_center_cm() -> tuple[float, ...]:
    """보정 교체 후 무효화되는 설정 캐시에서 현재 충돌 검사 기준점을 읽는다."""
    return tuple(float(v) for v in load_ribbon_pose()["robot"]["C_cm"])

# `_cylinder_clearance`가 호출마다 새로 만들던 방향 배열과 같은 값의 상수(방위 17칸 x 고도 19칸 = 323칸)
_CYL_TH = np.radians(np.arange(-80, 81, 10))
_CYL_COS_TH, _CYL_SIN_TH = np.cos(_CYL_TH), np.sin(_CYL_TH)
_CYL_ELEV = np.linspace(0.0, math.pi / 2.0, 19)
_CYL_COS_EL, _CYL_SIN_EL = np.cos(_CYL_ELEV), np.sin(_CYL_ELEV)
_CYL_N_EL = len(_CYL_ELEV)
_CYL_N_CELL = len(_CYL_TH) * _CYL_N_EL
# 분기 한정 시작 시 모든 점으로 정확히 계산하는 칸: 중앙 방위(az 방향) x 고도 0°/45°/90°
_CYL_INIT_CELLS = tuple((len(_CYL_TH) // 2) * _CYL_N_EL + l for l in (0, _CYL_N_EL // 2, _CYL_N_EL - 1))
_SEG_FRACS = np.array([0.0, 0.25, 0.5, 0.75])  # 링크 선분 표본 비율(원래 리스트 내포와 같은 순서)
_CAM_PT = np.array(_RIBBON_C_CM)


@dataclass(frozen=True)
class Obstacle:
    """작업판 위 수직 원기둥 장애물(이웃 물체) 정의(단위 cm)."""

    x_cm: float
    y_cm: float
    radius_cm: float
    height_cm: float
    name: str = "obstacle"


@dataclass(frozen=True)
class SafetyReport:
    """안전 검사 결과."""

    ok: bool
    reason: str
    samples: int
    min_body_z_cm: float
    min_pad_z_cm: float
    max_radius_cm: float
    max_shoulder_load: float
    min_neighbor_gap_cm: float
    profile: str


def _cylinder_clearance(hull_cm: np.ndarray, x_cm: float, y_cm: float, radius_cm: float, height_cm: float) -> float:
    center = np.array([x_cm, y_cm])
    xy = hull_cm[:, :2] - center
    az = xy.mean(0)
    az /= max(float(np.linalg.norm(az)), 1.0e-12)
    th = np.radians(np.arange(-80, 81, 10))
    directions = np.column_stack(
        (az[0] * np.cos(th) - az[1] * np.sin(th), az[0] * np.sin(th) + az[1] * np.cos(th))
    )
    projected = np.einsum("ij,kj->ik", xy, directions) - radius_cm
    elev = np.linspace(0.0, math.pi / 2.0, 19)
    gap = (
        (projected[:, :, None] * np.cos(elev) + (hull_cm[:, 2] - height_cm)[:, None, None] * np.sin(elev))
        .min(axis=0)
        .max()
    )
    return float(gap)


def base_clearances(hull_cm: np.ndarray) -> Tuple[float, float]:
    """베이스 기둥과 앞 상자 각각의 분리축 여유(cm)."""
    col_gap = _cylinder_clearance(
        hull_cm, BASE_COLUMN["x"], BASE_COLUMN["y"], BASE_COLUMN["radius_cm"], BASE_COLUMN["height_cm"]
    )
    box_gap = float((np.einsum("ij,kj->ik", hull_cm, _BOX_NORMALS).min(axis=0) - _BOX_SUPPORT).max())
    return col_gap, box_gap


def rear_ok(x_cm: float, y_cm: float) -> bool:
    """뒤쪽 Pi 보드·배선 보호 한계(`LKW_robot.py:56-67`)."""
    if x_cm <= -10.0:
        return y_cm >= -12.0
    return y_cm >= -3.0


def _clear_or_retreat(cur: float, prev: float, limit: float, final: bool) -> bool:
    return cur >= limit or (not final and prev < limit and cur >= prev - 1e-9)


# ---------------------------------------------------------------------------
# 표본 축 배치 검사 도구. 각 값은 위 스칼라 함수와 같은 순서의 원소별 연산으로 계산해 비트 단위로 같다
# (2원소 einsum = 곱 2개를 각각 반올림한 뒤 합, 3원소 상자 einsum은 einsum 그대로 사용).
# 동등성은 `tests/test_safety_equivalence.py`가 기존 구현(참조)과 비교해 검사한다.
# ---------------------------------------------------------------------------
def _rear_ok_array(x_cm: np.ndarray, y_cm: np.ndarray) -> np.ndarray:
    """`rear_ok`의 원소별 판정."""
    return np.where(x_cm <= -10.0, y_cm >= -12.0, y_cm >= -3.0)


def _retreat_ok_array(cur: np.ndarray, limit: float, final: np.ndarray) -> np.ndarray:
    """표본 순서대로 `_clear_or_retreat(cur[i], cur[i-1], limit, final[i])`(첫 표본은 prev=cur)를 계산한다."""
    prev = np.concatenate((cur[:1], cur[:-1]))
    return (cur >= limit) | (~final & (prev < limit) & (cur >= prev - 1e-9))


def _cylinder_setup(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    counts: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    height: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`_cylinder_clearance`의 중심 이동·평균 방위·탐색 방향을 문제(행)별로 계산한다.

    px/py/pz: (P, M) 점 좌표(cm). 각 행의 counts[p]개 뒤는 같은 행 첫 점 복제(패딩).
    반환: xs, ys(중심 기준 xy), z(높이 기준), d0, d1((P,17) 방위 단위벡터 성분).
    """
    rows = np.arange(len(px))
    xs = px - cx[:, None]
    ys = py - cy[:, None]
    z = pz - height[:, None]
    last = counts - 1
    # `xy.mean(0)`은 행 순서 누적합 / 점 수와 같다(cumsum 마지막 값과 비트 단위 동일, 패딩 행 제외).
    az0 = np.cumsum(xs, axis=1)[rows, last] / counts
    az1 = np.cumsum(ys, axis=1)[rows, last] / counts
    denom = np.maximum(np.sqrt(az0 * az0 + az1 * az1), 1.0e-12)
    az0 = az0 / denom
    az1 = az1 / denom
    d0 = az0[:, None] * _CYL_COS_TH - az1[:, None] * _CYL_SIN_TH
    d1 = az0[:, None] * _CYL_SIN_TH + az1[:, None] * _CYL_COS_TH
    return xs, ys, z, d0, d1


def _cylinder_clearance_dense(pts_cm: np.ndarray, x_cm: float, y_cm: float, radius_cm: float, height_cm: float) -> np.ndarray:
    """(N, L, 3) 점 집합 N개 각각의 `_cylinder_clearance` 값을 모든 칸 전수 계산으로 구한다(점 수가 적은 링크용)."""
    n, n_pts = pts_cm.shape[:2]
    full = np.full(n, 1.0)
    xs, ys, z, d0, d1 = _cylinder_setup(
        pts_cm[:, :, 0], pts_cm[:, :, 1], pts_cm[:, :, 2], np.full(n, n_pts), full * x_cm, full * y_cm, full * height_cm
    )
    proj = (xs[:, :, None] * d0[:, None, :] + ys[:, :, None] * d1[:, None, :]) - radius_cm
    gap = proj[:, :, :, None] * _CYL_COS_EL + z[:, :, None, None] * _CYL_SIN_EL
    return gap.min(axis=1).reshape(n, -1).max(axis=1)


def _cylinder_clearance_bnb(
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    counts: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    radius: np.ndarray,
    height: np.ndarray,
    stop_at: np.ndarray,
) -> np.ndarray:
    """여러 (점 집합, 원기둥) 문제의 `_cylinder_clearance` 값을 분기 한정(branch-and-bound)으로 함께 구한다.

    원래 함수는 323개 방향 칸 c마다 m_c = min_i T_ic (T = 투영거리·cos + 높이차·sin)를 구해 max_c m_c를 반환한다.
    - 한 점의 T 값은 그 칸 m_c의 상한(UB)이고, 모든 점으로 계산한 칸의 m_c는 정확값이다(LB = 정확값들의 최댓값).
    - 아직 계산하지 않은 칸의 UB 최댓값이 LB 이하이면 남은 칸은 최댓값을 바꿀 수 없으므로 LB가 정답이다.
    - 매 반복마다 UB가 가장 큰 칸을 모든 점으로 계산하고, 그 칸의 최소점을 새 씨앗으로 삼아 전 칸 UB를 낮춘다.
    T는 원래 식과 같은 원소별 연산 순서로 계산하므로 반환값은 원래 값과 비트 단위로 같다.

    반환 (P,): 값이 stop_at[p] 미만이면 정확값, 아니면 stop_at[p] 이상인 하한값(호출부는 "임계 이상"으로만 사용).
    """
    n_prob = len(px)
    xs, ys, z, d0, d1 = _cylinder_setup(px, py, pz, counts, cx, cy, height)

    def column(sel: np.ndarray, cells: np.ndarray) -> np.ndarray:
        k, l = np.divmod(cells, _CYL_N_EL)
        proj = (xs[sel] * d0[sel, k][:, None] + ys[sel] * d1[sel, k][:, None]) - radius[sel][:, None]
        return proj * _CYL_COS_EL[l][:, None] + z[sel] * _CYL_SIN_EL[l][:, None]

    def point_grid(sel: np.ndarray, idx: np.ndarray) -> np.ndarray:
        proj = (xs[sel, idx][:, None] * d0[sel] + ys[sel, idx][:, None] * d1[sel]) - radius[sel][:, None]
        grid = proj[:, :, None] * _CYL_COS_EL + z[sel, idx][:, None, None] * _CYL_SIN_EL
        return grid.reshape(len(sel), -1)

    rows = np.arange(n_prob)
    ub = np.full((n_prob, _CYL_N_CELL), np.inf)
    evaluated = np.zeros((n_prob, _CYL_N_CELL), dtype=bool)
    lb = np.full(n_prob, -np.inf)
    active = rows
    # 처음 3번은 시작 칸을 모든 문제에서 정확히 계산(LB·씨앗 확보), 이후 UB 최대 칸을 하나씩 계산(최대 323칸이면 종료)
    for it in range(len(_CYL_INIT_CELLS) + _CYL_N_CELL):
        if it < len(_CYL_INIT_CELLS):
            cells = np.full(n_prob, _CYL_INIT_CELLS[it])
        else:
            open_ub = np.where(evaluated, -np.inf, ub)
            best_cell = open_ub.argmax(axis=1)
            best_ub = open_ub[rows, best_cell]
            active = np.nonzero((best_ub > lb) & (lb < stop_at))[0]
            if not len(active):
                break
            cells = best_cell[active]
        vals = column(active, cells)
        i_min = vals.argmin(axis=1)
        lb[active] = np.maximum(lb[active], vals[np.arange(len(active)), i_min])
        evaluated[active, cells] = True
        ub[active] = np.minimum(ub[active], point_grid(active, i_min))
    return lb


def _box_clearance_bnb(hull_cm: np.ndarray, stop_at: float) -> np.ndarray:
    """(P, M, 3) 껍질 점마다 `base_clearances`의 앞 상자 여유를 분기 한정으로 구한다.

    원래 값 max_k (min_i einsum(h_i, n_k) - support_k)를 `_cylinder_clearance_bnb`와 같은 방식으로 구한다.
    einsum 결과는 행을 골라 계산해도 같은 원소값이므로(`tests/test_safety_equivalence.py`) 반환값은 원래 값과 같다.
    반환 (P,): stop_at 미만이면 정확값, 아니면 stop_at 이상인 하한값.
    """
    n_prob = len(hull_cm)
    rows = np.arange(n_prob)
    n_cell = len(_BOX_NORMALS)
    seeds = (
        hull_cm[:, :, 2].argmin(axis=1),
        hull_cm[:, :, 1].argmin(axis=1),
        hull_cm[:, :, 0].argmin(axis=1),
        hull_cm[:, :, 0].argmax(axis=1),
    )
    ub = np.full((n_prob, n_cell), np.inf)
    for idx in seeds:
        ub = np.minimum(ub, np.einsum("pj,kj->pk", hull_cm[rows, idx], _BOX_NORMALS))
    evaluated = np.zeros((n_prob, n_cell), dtype=bool)
    lb = np.full(n_prob, -np.inf)
    for _ in range(n_cell):
        open_ub = np.where(evaluated, -np.inf, ub - _BOX_SUPPORT)
        best_cell = open_ub.argmax(axis=1)
        best_ub = open_ub[rows, best_cell]
        active = np.nonzero((best_ub > lb) & (lb < stop_at))[0]
        if not len(active):
            break
        cells = best_cell[active]
        vals = np.einsum("pij,pj->pi", hull_cm[active], _BOX_NORMALS[cells])
        i_min = vals.argmin(axis=1)
        gap = vals[np.arange(len(active)), i_min] - _BOX_SUPPORT[cells]
        lb[active] = np.maximum(lb[active], gap)
        evaluated[active, cells] = True
        ub[active] = np.minimum(ub[active], np.einsum("pj,kj->pk", hull_cm[active, i_min], _BOX_NORMALS))
    return lb


def check_pose(
    servo_deg: Sequence[float],
    neighbors: Sequence[Obstacle] = (),
    *,
    profile: str = "conservative",
    pad_floor_cm: float | None = None,
    observed: bool = False,
) -> SafetyReport:
    """단일 서보 자세의 안전 여부를 검사한다."""
    return check_segment(
        servo_deg,
        servo_deg,
        neighbors=neighbors,
        steps=1,
        profile=profile,
        pad_floor_cm=pad_floor_cm,
        observed=observed,
    )


def check_segment(
    start_servo: Sequence[float],
    goal_servo: Sequence[float],
    neighbors: Sequence[Obstacle] = (),
    *,
    steps: int = 41,
    profile: str = "conservative",
    pad_floor_cm: float | None = None,
    observed: bool = False,
) -> SafetyReport:
    """시작~목표 관절 선형 보간 구간의 안전성을 검사한다."""
    prof = get_arm_profile(profile)
    limits = prof["limits"]
    max_load = float(prof["max_shoulder_load"])
    reach_max = float(prof["reach_max_cm"])
    pad_lim = (
        OBSERVED_CONTACT_PAD_FLOOR_CM
        if observed and pad_floor_cm is None
        else (PAD_FLOOR_CM if pad_floor_cm is None else float(pad_floor_cm))
    )

    if len(start_servo) != 6 or len(goal_servo) != 6:
        return SafetyReport(False, "6개 관절값이 필요합니다", 0, 0.0, 0.0, 0.0, 0.0, 0.0, prof["name"])

    if not observed and not all(lo <= x <= hi for x, (lo, hi) in zip(goal_servo, limits)):
        return SafetyReport(False, "관절 목표가 프로필 한계 밖", 0, 0.0, 0.0, 0.0, 0.0, 0.0, prof["name"])

    samples_q = (
        np.asarray([goal_servo], dtype=float)
        if observed or steps <= 1
        else np.linspace(start_servo, goal_servo, max(11, int(steps)))
    )
    n_samples = len(samples_q)
    neighbors = tuple(neighbors)
    n_obs = len(neighbors)
    lim_tuple = (BODY_FLOOR_CM, pad_lim, 1e-5, 1e-5)

    # 1) 모든 표본의 FK·집게 껍질·작업 범위·바닥·상한·카메라 값을 표본 축 배치로 계산한다.
    #    (원래 루프의 표본별 계산과 같은 값; 순수 계산이라 첫 위반 뒤 표본을 더 계산해도 판정에 영향 없음)
    real = samples_q + np.asarray(OFFSETS_DEG)  # servo_to_real
    arm_m, _, t_j5 = arm_geometry_batch(real)
    hull_cm, hull_counts, body_low, pad_low = gripper_low_points_cm_batch(real, t_j5)
    pts_cm = arm_m * 100.0
    tip_cm = pts_cm[:, -1]
    radius = [math.hypot(x, y) for x, y in tip_cm[:, :2].tolist()]
    load = shoulder_load_batch(arm_m)
    final = np.arange(n_samples) == n_samples - 1

    rear_safe = _rear_ok_array(tip_cm[:, 0], tip_cm[:, 1]) & np.all(
        (hull_cm[:, :, 2] >= REAR_LOW_Z_LIMIT_CM) | _rear_ok_array(hull_cm[:, :, 0], hull_cm[:, :, 1]), axis=1
    )
    fail_range = ~rear_safe | (np.asarray(radius) > reach_max) | (load > max_load)
    fail_floor = ~(_retreat_ok_array(body_low, lim_tuple[0], final) & _retreat_ok_array(pad_low, lim_tuple[1], final))
    fail_top = pts_cm[:, :, 2].max(axis=1) > TOP_CM
    seg_start = pts_cm[:, :-1]
    seg_pts = seg_start[:, :, None, :] + (pts_cm[:, 1:] - seg_start)[:, :, None, :] * _SEG_FRACS[:, None]
    cam_d = np.concatenate((seg_pts.reshape(n_samples, -1, 3), pts_cm[:, -1:]), axis=1) - ribbon_camera_center_cm()
    cam_gap = np.sqrt((cam_d[:, :, 0] * cam_d[:, :, 0] + cam_d[:, :, 1] * cam_d[:, :, 1]) + cam_d[:, :, 2] * cam_d[:, :, 2]).min(axis=1)
    fail_cam = cam_gap < CAM_CLEAR_CM

    # 2) 검사 순서(작업 범위 → 베이스 → 바닥 → 상한 → 카메라 → 이웃)상 첫 위반이 될 수 있는 표본까지만 비싼 검사를 한다.
    cheap_fail = fail_range | fail_floor | fail_top | fail_cam
    cheap_first = int(np.argmax(cheap_fail)) if cheap_fail.any() else n_samples
    base_end = cheap_first + 1 if cheap_first < n_samples and not fail_range[cheap_first] else cheap_first
    nb_end = cheap_first  # 이웃 검사는 앞선 검사가 모두 통과한 표본에서만 의미가 있다

    link_gaps: list = []
    if n_obs and nb_end:
        link_start = pts_cm[:nb_end, 1:-1]
        link_seg = link_start[:, :, None, :] + (pts_cm[:nb_end, 2:] - link_start)[:, :, None, :] * _SEG_FRACS[:, None]
        link_arr = np.concatenate((link_seg.reshape(nb_end, -1, 3), pts_cm[:nb_end, -1:]), axis=1)
        link_gaps = [
            _cylinder_clearance_dense(link_arr, obs.x_cm, obs.y_cm, obs.radius_cm + ARM_LINK_RADIUS_MARGIN_CM, obs.height_cm).tolist()
            for obs in neighbors
        ]

    # 베이스 기둥(임계 1e-5까지만) + 이웃 껍질(링크 여유를 넘는지까지만) 원기둥 문제를 한 번에 분기 한정으로 푼다.
    prob_sample: list = list(range(base_end))
    prob_param: list = [(BASE_COLUMN["x"], BASE_COLUMN["y"], BASE_COLUMN["radius_cm"], BASE_COLUMN["height_cm"], lim_tuple[2])] * base_end
    prob_obs: list = []
    for j, obs in enumerate(neighbors):
        for s in range(nb_end):
            lg = link_gaps[j][s]
            if lg <= 0.0:  # min(hull, link) <= 0 이므로 이웃 여유는 0.0으로 확정
                continue
            prob_obs.append((s, j, len(prob_sample)))
            prob_sample.append(s)
            prob_param.append((obs.x_cm, obs.y_cm, obs.radius_cm, obs.height_cm, lg if lg == lg else math.inf))
    cyl_vals = np.zeros(0)
    if prob_sample:
        ps = np.asarray(prob_sample)
        cx, cy, rr, hh, stop = (np.asarray(v, dtype=float) for v in zip(*prob_param))
        sub = hull_cm[ps]
        cyl_vals = _cylinder_clearance_bnb(sub[:, :, 0], sub[:, :, 1], sub[:, :, 2], hull_counts[ps], cx, cy, rr, hh, stop)

    base_first = n_samples
    if base_end:
        col_gap = cyl_vals[:base_end]
        box_gap = _box_clearance_bnb(hull_cm[:base_end], lim_tuple[3])
        fin = final[:base_end]
        fail_base = ~(_retreat_ok_array(col_gap, lim_tuple[2], fin) & _retreat_ok_array(box_gap, lim_tuple[3], fin))
        if fail_base.any():
            base_first = int(np.argmax(fail_base))
    bound = min(cheap_first, base_first)

    # 이웃 여유: 원래 식 gap = max(0.0, min(hull_gap, link_gap)) (껍질 값이 하한값이면 link_gap 이상이므로 결과 동일)
    hull_gap = {(s, j): float(cyl_vals[p]) for s, j, p in prob_obs}
    gaps = [
        [max(0.0, min(hull_gap.get((s, j), 0.0), link_gaps[j][s])) for j in range(n_obs)] for s in range(min(bound, nb_end))
    ]

    def _stats(idx: int) -> Tuple[float, float, float, float]:
        mb, mp, mr, ml = math.inf, math.inf, 0.0, 0.0
        for i in range(idx + 1):
            mb = min(mb, float(body_low[i]))
            mp = min(mp, float(pad_low[i]))
            mr = max(mr, radius[i])
            ml = max(ml, float(load[i]))
        return mb, mp, mr, ml

    def _min_gap(n_rows: int) -> float:
        mg = math.inf
        for row in gaps[:n_rows]:
            for g in row:
                mg = min(mg, g)
        return mg

    # 3) 이웃 충돌(F)이 A~E 첫 위반보다 앞선 표본에서 나면 그것이 첫 위반이다.
    for idx, row in enumerate(gaps):
        for j, g in enumerate(row):
            if g <= 1e-5:
                mb, mp, mr, ml = _stats(idx)
                return SafetyReport(
                    False, f"표본 {idx}/{n_samples-1}: 이웃 '{neighbors[j].name}' 충돌 위험", idx + 1, mb, mp, mr, ml, g, prof["name"]
                )

    if bound < n_samples:
        idx = bound
        mb, mp, mr, ml = _stats(idx)
        mg = _min_gap(idx)
        mg = mg if math.isfinite(mg) else 0.0
        if fail_range[idx]:
            r_i, l_i = radius[idx], float(load[idx])
            return SafetyReport(
                False,
                f"표본 {idx}/{n_samples-1}: 작업 범위/어깨 부하 한계 초과 (r={r_i:.1f}, load={l_i:.1f}/{max_load:.1f})",
                idx + 1, mb, mp, mr, ml, mg, prof["name"],
            )
        if idx == base_first:
            return SafetyReport(False, f"표본 {idx}/{n_samples-1}: 베이스 기둥/앞 상자 간섭", idx + 1, mb, mp, mr, ml, mg, prof["name"])
        if fail_floor[idx]:
            b_i, p_i = float(body_low[idx]), float(pad_low[idx])
            return SafetyReport(
                False, f"표본 {idx}/{n_samples-1}: 바닥 여유 위반 (body={b_i:.2f}, pad={p_i:.2f})", idx + 1, mb, mp, mr, ml, mg, prof["name"]
            )
        if fail_top[idx]:
            return SafetyReport(False, f"표본 {idx}: 팔 높이 {TOP_CM}cm 상한 초과", idx + 1, mb, mp, mr, ml, 0.0, prof["name"])
        c_i = float(cam_gap[idx])
        return SafetyReport(
            False, f"표본 {idx}: 리본 카메라 간격 {c_i:.1f}cm < {CAM_CLEAR_CM}cm", idx + 1, mb, mp, mr, ml, 0.0, prof["name"]
        )

    min_body, min_pad, max_r, max_l = _stats(n_samples - 1)
    min_gap = _min_gap(n_samples)
    return SafetyReport(
        ok=True,
        reason="OK",
        samples=n_samples,
        min_body_z_cm=round(min_body, 3),
        min_pad_z_cm=round(min_pad, 3),
        max_radius_cm=round(max_r, 2),
        max_shoulder_load=round(max_l, 2),
        min_neighbor_gap_cm=round(min_gap, 3) if math.isfinite(min_gap) else 999.0,
        profile=prof["name"],
    )


def check_rim_insertion_path(
    pre_insert_servo: Sequence[float],
    grasp_open_servo: Sequence[float],
    grasp_closed_servo: Sequence[float],
    *,
    mouth_xy_cm: Tuple[float, float],
    bottom_xy_cm: Tuple[float, float],
    cup_height_cm: float,
    profile: str = "conservative",
    neighbors: Sequence[Obstacle] = (),
    cup_ends_cm: Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float]] = None,
) -> SafetyReport:
    """개구부 림 삽입 경로(pre_insert → open → closed)를 컵의 막힌 바닥 금지 영역과 함께 검증한다."""
    ax_x = float(mouth_xy_cm[0]) - float(bottom_xy_cm[0])
    ax_y = float(mouth_xy_cm[1]) - float(bottom_xy_cm[1])
    ax_len = math.hypot(ax_x, ax_y)
    if ax_len >= 1.5:
        ux, uy = ax_x / ax_len, ax_y / ax_len
        p0, _, _ = tip_state(servo_to_real(pre_insert_servo))
        p1, _, _ = tip_state(servo_to_real(grasp_open_servo))
        vx, vy = float(p1[0] - p0[0]) * 100.0, float(p1[1] - p0[1]) * 100.0
        if vx * ux + vy * uy > 0.15:
            return SafetyReport(False, "림 삽입 방향이 개구부 안쪽(-axis)과 반대임", 1, 0.0, 0.0, 0.0, 0.0, 0.0, profile)
        if cup_ends_cm is not None:
            bot_end, _mouth_end, bot_r, _mouth_r = cup_ends_cm
            shell_x = float(bot_end[0]) + 0.8 * ux
            shell_y = float(bot_end[1]) + 0.8 * uy
            shell_r = round(min(1.8, max(1.0, float(bot_r) * 0.72)), 2)
        else:
            shell_x = float(bottom_xy_cm[0]) - 0.8 * ux
            shell_y = float(bottom_xy_cm[1]) - 0.8 * uy
            shell_r = 1.6
        bottom_shell = Obstacle(
            x_cm=shell_x,
            y_cm=shell_y,
            radius_cm=shell_r,
            height_cm=float(cup_height_cm),
            name="cup_closed_bottom",
        )
        ins_neighbors: Tuple[Obstacle, ...] = tuple(neighbors) + (bottom_shell,)
    else:
        ins_neighbors = tuple(neighbors)

    rep_ins = check_segment(pre_insert_servo, grasp_open_servo, neighbors=ins_neighbors, steps=21, profile=profile)
    if not rep_ins.ok:
        return rep_ins
    return check_segment(grasp_open_servo, grasp_closed_servo, neighbors=ins_neighbors, steps=21, profile=profile)


def spot_visible_fraction(
    servo_deg: Sequence[float],
    target_xy_cm: Tuple[float, float],
    radius_cm: float = 3.0,
    *,
    cam_pos_cm: Optional[Sequence[float]] = None,
) -> float:
    """FK 링크·집게·베이스 기둥을 리본 카메라 시점에서 매트(z=0)로 투영해 목표 원의 비차폐 면적비(0..1)를 계산한다."""
    real = servo_to_real(servo_deg)
    arm_m, _ = arm_points(real)
    pts_cm = arm_m * 100.0
    hull_cm, _, _ = gripper_low_points_cm(real)

    parts: list[np.ndarray] = []
    if len(hull_cm) >= 3:
        center_xy = hull_cm[:, :2].mean(axis=0)
        delta_xy = hull_cm[:, :2] - center_xy
        norms = np.maximum(np.linalg.norm(delta_xy, axis=1, keepdims=True), 1e-6)
        buf_hull = np.column_stack([hull_cm[:, :2] + 1.2 * (delta_xy / norms), hull_cm[:, 2]])
        parts.append(buf_hull)

    for i in range(min(3, len(pts_cm) - 2)):
        a, b = pts_cm[i], pts_cm[i + 1]
        d_xy = b[:2] - a[:2]
        n_xy = float(np.linalg.norm(d_xy))
        if n_xy > 1e-4:
            p = np.array([-d_xy[1] / n_xy, d_xy[0] / n_xy])
        else:
            p = np.array([1.0, 0.0])
        corners = []
        for end in (a, b):
            for sp in (-3.0, 3.0):
                for sz in (-2.5, 2.5):
                    corners.append([end[0] + sp * p[0], end[1] + sp * p[1], max(0.0, end[2] + sz)])
        parts.append(np.asarray(corners, dtype=float))

    th = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    cx_b, cy_b, r_b, h_b = BASE_COLUMN["x"], BASE_COLUMN["y"], BASE_COLUMN["radius_cm"], BASE_COLUMN["height_cm"]
    ring = np.column_stack([cx_b + r_b * np.cos(th), cy_b + r_b * np.sin(th)])
    base_pts = np.vstack([np.column_stack([ring, np.zeros(len(ring))]), np.column_stack([ring, np.full(len(ring), h_b)])])
    parts.append(base_pts)

    cam = np.asarray(ribbon_camera_center_cm() if cam_pos_cm is None else cam_pos_cm, dtype=float).ravel()
    projected_parts = []
    for pts in parts:
        dz = np.maximum(cam[2] - pts[:, 2:3], 1.0)
        projected_parts.append(cam[:2] + (cam[2] / dz) * (pts[:, :2] - cam[:2]))

    tx, ty = float(target_xy_cm[0]), float(target_xy_cm[1])
    rad = max(0.5, float(radius_cm))
    ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    disk = np.column_stack([tx + rad * np.cos(ang), ty + rad * np.sin(ang)])

    shift = np.array([tx - rad - 0.5, ty - rad - 0.5], dtype=float)
    scale = 10.0
    size = int(math.ceil((2.0 * rad + 1.0) * scale)) + 2
    target_mask = np.zeros((size, size), dtype=np.uint8)
    blocked_mask = np.zeros((size, size), dtype=np.uint8)

    def _to_poly(xy: np.ndarray) -> np.ndarray:
        coords = np.clip(np.rint((xy - shift) * scale), -8000, 8000).astype(np.int32)
        return cv2.convexHull(coords)

    cv2.fillConvexPoly(target_mask, _to_poly(disk), 1)
    for proj in projected_parts:
        cv2.fillConvexPoly(blocked_mask, _to_poly(proj), 1)

    total = max(1, int(np.count_nonzero(target_mask)))
    occluded = int(np.count_nonzero(target_mask & blocked_mask))
    return round(1.0 - occluded / total, 3)


def is_spot_visible(
    servo_deg: Sequence[float],
    target_xy_cm: Tuple[float, float],
    radius_cm: float = 3.0,
    *,
    min_visible: float = 0.90,
) -> bool:
    """오버헤드 리본 카메라 기준 해당 목표 지점이 팔 자기가림 없이 보이는지 반환한다."""
    return spot_visible_fraction(servo_deg, target_xy_cm, radius_cm) >= float(min_visible)

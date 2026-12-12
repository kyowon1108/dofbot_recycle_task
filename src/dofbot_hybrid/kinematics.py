"""DOFBOT 정기구학(FK), 역기구학(IK), 어깨 부하 및 연속-피치 통합 탐색기.

좌표계:
  - 원점 = 베이스 회전축 아래 아크릴판 면, +x 오른쪽, +y 앞, +z 위 (m 또는 *_cm)
  - 각도 = 서보 각도(도), real_deg = servo_deg + servo_zero_offsets_deg
  - 기울기(`tilt_from_vertical_deg`): 수직 아래 = 0°, 수평 정면 = 90° (`arm_model2.py` 규약)
    (`review_20261207_grip/README.md`의 "집게 아래로" 각도는 `90 - tilt_from_vertical_deg`)
실행 환경: Mac Python 3.12 + numpy.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import ASSETS_DIR, get_arm_profile, load_arm_limits, load_safety_config

# 2026-11-16 KDU/JYH URDF+ChArUco 실측 체인 (`wt/integ2/dofbot/kin/arm_model2.py` + `LKW_robot.py`)
_ARM_CFG = load_arm_limits()
BASE_Z_M: float = float(_ARM_CFG["base_z_m"])  # -0.0008 m (실측)
OFFSETS_DEG: Tuple[float, ...] = tuple(float(v) for v in _ARM_CFG["servo_zero_offsets_deg"])
TIP_CORR_CM: Tuple[float, float] = (float(_ARM_CFG["tip_corr_cm"][0]), float(_ARM_CFG["tip_corr_cm"][1]))

CHAIN = [
    ((0.0, 0.0, 0.06605 + BASE_Z_M), (0.0, -0.010805, 0.0)),
    ((0.0, 0.0, 0.0405), (0.0, 1.5708, 0.0)),
    ((-0.0829, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((-0.0829, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((-0.07385, -0.00215, 0.0), (0.0, -1.5708, 0.0)),
]
TCP_M: float = 0.1127  # J5 중심 -> 닫힌 손끝(m), 2026-11-07 JYH 실측
SHOULDER_Z_M: float = 0.06605 + BASE_Z_M + 0.0405  # 베이스 기준 J2 어깨 회전축 높이(m)
L2_M: float = 0.0829  # 상완 링크 길이(m)
L3_M: float = 0.0829  # 전완 링크 길이(m)
L4_M: float = 0.07385 + TCP_M  # 손목 링크 + 닫힌 TCP 총 길이(m)

# 패드 오프셋·연속-피치 탐색 전역 상수 (원인 파악·튜닝 용이성 확보)
OPEN_PAD_MID_OFFSET_CM: float = 1.46  # J6=40°(열림) 시 손끝(8.62cm)과 손바닥(5.70cm) 사이 패드 중앙 오프셋(cm)
CLOSED_PAD_MID_OFFSET_CM: float = 1.60  # J6≥120°(닫힘) 시 패드 중앙 오프셋(cm, 레거시 PAD_MID_CM)
PAD_OFFSET_REF_OPEN_DEG: float = 40.0  # 패드 오프셋 선형 보간 기준 열림 J6 각도(deg)
PAD_OFFSET_REF_CLOSED_DEG: float = 120.0  # 패드 오프셋 선형 보간 기준 닫힘 J6 각도(deg)
NEAR_RADIUS_CM: float = 14.0  # 근거리 수직 접근 반경 경계(cm)
MID_RADIUS_CM: float = 21.0  # 중거리 비스듬 접근 반경 경계(cm)
PREF_TILT_NEAR_DEG: float = 12.0  # 근거리(r<14cm) 기본 선호 기울기(수직 아래 기준, deg)
PREF_TILT_MID_DEG: float = 36.0  # 중거리(14<=r<21cm) 기본 선호 기울기(deg)
PREF_TILT_FAR_DEG: float = 58.0  # 원거리(r>=21cm) 기본 선호 기울기(deg)
ROTATED_WRIST_J5_THRESH_DEG: float = 25.0  # 중립 90° 대비 손목 회전량이 이 각도 이상이면 한쪽 손가락 처짐이 커짐(deg)
PREF_TILT_ROTATED_WRIST_DEG: float = 18.0  # 손목 회전 시 바닥 충돌을 줄이기 위한 수직 방향 선호 기울기(deg)
ROTATED_WRIST_RADIUS_LIMIT_CM: float = 22.0  # 회전 손목 수직 선호를 적용할 최대 작업 반경(cm)
VERTICAL_TILT_MAX_DEG: float = 25.0  # vertical 분류 상한(deg)
ANGLED_TILT_MAX_DEG: float = 50.0  # angled 분류 상한(deg)
DEFAULT_TILT_SWEEP_STEP_DEG: int = 2  # 연속-피치 스윕 각도 간격(deg)
NEAR_INWARD_TILT_MIN_DEG: int = -20  # 근거리(r<NEAR_RADIUS_CM)에서 안쪽 기울기로 반경 10cm 안쪽 도달을 허용하는 스윕 하한(deg)

_GRIP_GEOM = dict(np.load(str(ASSETS_DIR / "gripper_geom.npz")))


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    """롤·피치·요(rad) 오일러 각으로 3x3 회전 행렬을 만든다."""
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _frame(rot: np.ndarray, pos: Sequence[float]) -> np.ndarray:
    """3x3 회전 행렬과 3D 위치(m)로 4x4 동차 변환 행렬을 조립한다."""
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = pos
    return t


ORIGINS: List[np.ndarray] = [_frame(_rpy(*rpy), xyz) for xyz, rpy in CHAIN]
# `np.eye(4) @ ORIGINS[0]`을 한 번만 계산한 상수. 같은 BLAS 행렬곱 결과이므로 매 호출 계산과 비트 단위로 같다.
_FK_BASE: np.ndarray = np.eye(4) @ ORIGINS[0]


def _rot_z(q_rad: float) -> np.ndarray:
    """관절 로컬 Z축 회전(rad) 4x4 변환 행렬을 만든다(호출마다 새 배열)."""
    c, s = math.cos(q_rad), math.sin(q_rad)
    # `_frame(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), (0, 0, 0))`과 같은 원소값을 한 번에 만든다.
    return np.array(((c, -s, 0.0, 0.0), (s, c, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))


# J5=90°(arm_points 규약)의 회전 행렬 `_rot_z(math.radians(90.0 - 90.0))` 상수
_ROT_Z_J5_NEUTRAL: np.ndarray = _rot_z(math.radians(90.0 - 90.0))


def fk_frames(real_deg_5: Sequence[float]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """실제 관절각 5개(도)에 대한 4x4 끝단 변환행렬과 J1~J5 프레임 목록."""
    t = np.eye(4)
    joints: List[np.ndarray] = []
    for j, (origin, a_deg) in enumerate(zip(ORIGINS, real_deg_5)):
        t = _FK_BASE.copy() if j == 0 else t @ origin
        joints.append(t)
        t = t @ _rot_z(math.radians(a_deg - 90.0))
    return t, joints


def fk_frames_batch(real_deg_5: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """N개 자세의 FK를 한 번에 계산한다: (N,4,4) 끝단 변환, (N,K,4,4) J1~JK 프레임(K = min(5, 열 수)).

    `fk_frames`와 같은 순서의 4x4 행렬곱(적층 matmul은 자세마다 같은 BLAS 호출)과 같은 cos/sin을 쓰므로
    각 자세의 결과가 `fk_frames`와 비트 단위로 같다(`tests/test_safety_equivalence.py`에서 검증).
    """
    q = np.asarray(real_deg_5, dtype=float)
    q = q.reshape(q.shape[0], -1)[:, : len(ORIGINS)]
    n, n_joint = q.shape
    rad = np.radians(q - 90.0)
    c, s = np.cos(rad), np.sin(rad)
    rz = np.zeros((n, n_joint, 4, 4))
    rz[:, :, 0, 0] = c
    rz[:, :, 0, 1] = -s
    rz[:, :, 1, 0] = s
    rz[:, :, 1, 1] = c
    rz[:, :, 2, 2] = 1.0
    rz[:, :, 3, 3] = 1.0
    joints = np.empty((n, n_joint, 4, 4))
    t = np.broadcast_to(np.eye(4), (n, 4, 4))
    for j in range(n_joint):
        t = np.repeat(_FK_BASE[None], n, axis=0) if j == 0 else t @ ORIGINS[j]
        joints[:, j] = t
        t = t @ rz[:, j]
    return np.ascontiguousarray(t), joints


def servo_to_real(servo_deg: Sequence[float]) -> List[float]:
    """서보 각도 → 실제 물리 관절 각도."""
    return [float(a) + o for a, o in zip(servo_deg, OFFSETS_DEG)]


def real_to_servo(real_deg: Sequence[float]) -> List[float]:
    """실제 물리 관절 각도 → 서보 각도."""
    return [float(a) - o for a, o in zip(real_deg, OFFSETS_DEG)]


def tcp_of(j6_deg: float) -> float:
    """J6 각도(도)에 따른 J5->손끝 거리(m). 30°≈83.0mm ~ 175°≈112.7mm."""
    return float(np.interp(j6_deg, _GRIP_GEOM["j6"], _GRIP_GEOM["tcp"]))


def grip_hull_m(j6_deg: float) -> np.ndarray:
    """J6(도)에서 집게(몸체+손가락) 볼록 껍질 점(J5 프레임, m)."""
    k = int(np.argmin(np.abs(_GRIP_GEOM["j6"] - j6_deg)))
    return _GRIP_GEOM["pts"][_GRIP_GEOM["idx"][k] : _GRIP_GEOM["idx"][k + 1]]


def body_pts_m(j6_deg: float) -> np.ndarray:
    """J6(도)에서 손가락(패드)을 제외한 집게 몸체 점(J5 프레임, m)."""
    if "bidx" not in _GRIP_GEOM:
        return np.zeros((0, 3))
    k = int(np.argmin(np.abs(_GRIP_GEOM["j6"] - j6_deg)))
    return _GRIP_GEOM["bpts"][_GRIP_GEOM["bidx"][k] : _GRIP_GEOM["bidx"][k + 1]]


def arm_points(real_deg: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """실제각 기준 관절 2~5 위치 + 손끝(m)과 집게 방향 단위벡터."""
    q5 = list(real_deg[:4]) + [90.0]
    t, joints = fk_frames(q5)
    tip_len = tcp_of(real_deg[5]) if len(real_deg) >= 6 else TCP_M
    pts = [j[:3, 3] for j in joints[1:]] + [t[:3, 3] + tip_len * t[:3, 2]]
    return np.array(pts), t[:3, 2]


def tip_state(real_deg: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, float]:
    """손끝 위치(m), 집게 방향 단위벡터, 수직 아래 기준 기울기(도)."""
    pts, d = arm_points(real_deg)
    tilt = math.degrees(math.atan2(math.hypot(float(d[0]), float(d[1])), -float(d[2])))
    return pts[-1].astype(float), np.asarray(d, float), tilt


def pad_center_cm(real_deg: Sequence[float], pad_offset_cm: float = 1.6) -> Tuple[float, float, float]:
    """실제 관절각 기준 패드 중심 위치(cm). 손끝에서 공구 축 반대 방향으로 `pad_offset_cm` 이동."""
    tip_m, d, _ = tip_state(real_deg)
    pad_m = tip_m - (float(pad_offset_cm) / 100.0) * d
    return (
        round(float(pad_m[0]) * 100.0, 2),
        round(float(pad_m[1]) * 100.0, 2),
        round(float(pad_m[2]) * 100.0, 2),
    )


def gripper_low_points_cm(real_deg: Sequence[float]) -> Tuple[np.ndarray, float, float]:
    """실제각 기준 집게 볼록 껍질(cm), 몸체 최저 z(cm), 손끝 패드 포함 최저 z(cm)."""
    j5_mat, _ = fk_frames(real_deg[:5])
    j6 = float(real_deg[5]) if len(real_deg) >= 6 else 165.0
    hull_cm = (grip_hull_m(j6) @ j5_mat[:3, :3].T + j5_mat[:3, 3]) * 100.0
    pad_low_cm = float(hull_cm[:, 2].min())
    body = body_pts_m(j6)
    body_low_cm = float(((body @ j5_mat[:3, :3].T + j5_mat[:3, 3]) * 100.0)[:, 2].min()) if len(body) else pad_low_cm
    return hull_cm, body_low_cm, pad_low_cm


def base_angle(x: float, y: float) -> float:
    """(x, y) 방향의 J1 각도(도). 정면(+y)=90°, 왼쪽(x<0)으로 갈수록 커진다."""
    return 90.0 + math.degrees(math.atan2(-x, y))


def shoulder_load(pts_m: np.ndarray) -> float:
    """어깨(J2)에 걸리는 팔 무게 모멘트 상대값(cm 환산). `arm_points()` 출력(m)을 받는다."""
    j2, j3, j4, j5, tip = pts_m
    xy = np.asarray(pts_m)[:, :2] - j2[:2]
    far = xy[int(np.argmax(np.linalg.norm(xy, axis=1)))]
    u = far / (np.linalg.norm(far) or 1.0)
    parts = ((j3, 1.0), ((j3 + j4) / 2.0, 0.3), (j4, 1.0), ((j4 + j5) / 2.0, 0.3), (j5, 1.5), (tip, 0.5))
    return abs(sum(w * float((q[:2] - j2[:2]).dot(u)) for q, w in parts)) * 100.0


# ---------------------------------------------------------------------------
# 배치(표본 축) 기구학: 위 스칼라 함수들과 같은 연산 순서로 N개 자세를 한 번에 계산한다.
# 2원소 내적·노름은 numpy 1-D dot/norm과 같은 "곱 2개를 각각 반올림한 뒤 합" 순서로 풀어 쓴다
# (FMA 없음, `tests/test_safety_equivalence.py`가 스칼라 함수와 비트 단위 일치를 검사).
# ---------------------------------------------------------------------------
_GRIP_J6_GRID: np.ndarray = _GRIP_GEOM["j6"]
# J6 격자 칸별 껍질·몸체 점(`grip_hull_m`/`body_pts_m`이 돌려주는 것과 같은 슬라이스)
_GRIP_HULL_BY_K: List[np.ndarray] = [
    _GRIP_GEOM["pts"][_GRIP_GEOM["idx"][k] : _GRIP_GEOM["idx"][k + 1]] for k in range(len(_GRIP_J6_GRID))
]
_GRIP_HULL_COUNTS: np.ndarray = np.array([len(p) for p in _GRIP_HULL_BY_K], dtype=int)
_GRIP_BODY_BY_K: List[np.ndarray] = (
    [_GRIP_GEOM["bpts"][_GRIP_GEOM["bidx"][k] : _GRIP_GEOM["bidx"][k + 1]] for k in range(len(_GRIP_J6_GRID))]
    if "bidx" in _GRIP_GEOM
    else [np.zeros((0, 3)) for _ in range(len(_GRIP_J6_GRID))]
)


def arm_geometry_batch(real_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N,6) 실제각 → `arm_points` 점(N,5,3, m), 집게 방향(N,3), `gripper_low_points_cm`용 J5 끝단 변환(N,4,4).

    `arm_points`(J5=90°)와 `gripper_low_points_cm`(실제 J5)가 각자 하던 FK의 공통 앞부분(J1~J4 프레임)을 한 번만 계산한다.
    """
    real = np.asarray(real_deg, dtype=float)
    t_j5, joints = fk_frames_batch(real[:, :5])
    t_arm = joints[:, 4] @ _ROT_Z_J5_NEUTRAL
    if real.shape[1] >= 6:
        tip_len = np.interp(real[:, 5], _GRIP_J6_GRID, _GRIP_GEOM["tcp"])
    else:
        tip_len = np.full(len(real), TCP_M)
    pts = np.empty((len(real), 5, 3))
    pts[:, :4] = joints[:, 1:5, :3, 3]
    pts[:, 4] = t_arm[:, :3, 3] + tip_len[:, None] * t_arm[:, :3, 2]
    return pts, t_arm[:, :3, 2].copy(), t_j5


def gripper_low_points_cm_batch(
    real_deg: np.ndarray, t_j5: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """N개 자세의 `gripper_low_points_cm`를 한 번에 계산한다.

    반환: (집게 껍질 점 cm (N, Mmax, 3), 자세별 실제 점 수 (N,), 몸체 최저 z (N,), 패드 포함 최저 z (N,)).
    J6 격자 칸마다 점 수가 달라 Mmax까지 채운 행은 같은 자세의 첫 점을 복제한다(최솟값·포함 판정에 영향 없음).
    `t_j5`(J5 끝단 변환, `arm_geometry_batch` 세 번째 반환값)를 주면 FK를 다시 하지 않는다.
    주의: BLAS 행렬곱은 행 수에 따라 마지막 몇 행의 반올림이 달라질 수 있어(2026-12-08 실측: 357행 vs 400행 패딩),
    점 집합은 반드시 J6 칸별 원래 행 수 그대로 곱하고 결과만 패딩한다.
    """
    real = np.asarray(real_deg, dtype=float)
    n = len(real)
    if t_j5 is None:
        t_j5, _ = fk_frames_batch(real[:, :5])
    j6 = real[:, 5] if real.shape[1] >= 6 else np.full(n, 165.0)
    kidx = np.argmin(np.abs(_GRIP_J6_GRID[None, :] - j6[:, None]), axis=1)
    counts = _GRIP_HULL_COUNTS[kidx]
    hull = np.empty((n, int(counts.max()) if n else 0, 3))
    body_low = np.empty(n)
    pad_low = np.empty(n)
    for k in np.unique(kidx):
        sel = np.nonzero(kidx == k)[0]
        frames = t_j5[sel]
        rot_t = frames[:, :3, :3].transpose(0, 2, 1)  # 스칼라의 `j5_mat[:3, :3].T`와 같은 메모리 배치
        trans = frames[:, None, :3, 3]
        pts_k = _GRIP_HULL_BY_K[k]
        h = (pts_k @ rot_t + trans) * 100.0
        m_k = len(pts_k)
        hull[sel, :m_k] = h
        hull[sel, m_k:] = h[:, :1]
        pad_low[sel] = h[:, :, 2].min(axis=1)
        body_k = _GRIP_BODY_BY_K[k]
        if len(body_k):
            body_low[sel] = ((body_k @ rot_t + trans) * 100.0)[:, :, 2].min(axis=1)
        else:
            body_low[sel] = pad_low[sel]
    return hull, counts, body_low, pad_low


def shoulder_load_batch(pts_m: np.ndarray) -> np.ndarray:
    """(N,5,3) `arm_points` 점(m)에 대한 `shoulder_load` 값 (N,)."""
    pts = np.asarray(pts_m, dtype=float)
    n = len(pts)
    j2 = pts[:, 0]
    xy = pts[:, :, :2] - j2[:, None, :2]
    far = xy[np.arange(n), np.argmax(np.linalg.norm(xy, axis=2), axis=1)]
    far_norm = np.sqrt(far[:, 0] * far[:, 0] + far[:, 1] * far[:, 1])
    u = far / np.where(far_norm == 0.0, 1.0, far_norm)[:, None]
    j3, j4, j5, tip = pts[:, 1], pts[:, 2], pts[:, 3], pts[:, 4]
    parts = ((j3, 1.0), ((j3 + j4) / 2.0, 0.3), (j4, 1.0), ((j4 + j5) / 2.0, 0.3), (j5, 1.5), (tip, 0.5))
    terms = np.empty((n, len(parts)))
    for col, (q, w) in enumerate(parts):
        d = q[:, :2] - j2[:, :2]
        terms[:, col] = w * (d[:, 0] * u[:, 0] + d[:, 1] * u[:, 1])
    # Python 3.12+ 내장 sum()은 실수 합에 보정 합산(Neumaier)을 쓰므로 단순 누적과 마지막 자리가 다를 수 있다.
    # 스칼라 함수와 같은 값을 내기 위해 항 6개의 합은 표본별로 내장 sum()을 그대로 쓴다.
    return np.array([abs(sum(row)) * 100.0 for row in terms.tolist()])


def _ik_planar(
    x_m: float,
    y_m: float,
    z_m: float,
    tilt_deg: float,
    elbow_up: bool = True,
    min_bend_deg: float = 0.0,
) -> Optional[List[float]]:
    """목표 3D 좌표(m)와 수직 기준 기울기(deg)에 대한 해석적 2-링크 평면 IK(J1~J4)를 푼다."""
    r = math.hypot(x_m, y_m)
    a4 = math.radians(180.0 - tilt_deg)
    wf, wz = r - L4_M * math.sin(a4), z_m - L4_M * math.cos(a4)
    vf, vz = wf, wz - SHOULDER_Z_M
    d2 = vf * vf + vz * vz
    c = (d2 - L2_M * L2_M - L3_M * L3_M) / (2.0 * L2_M * L3_M)
    if abs(c) > 1.0:
        return None
    g = math.acos(c)
    if math.degrees(g) < min_bend_deg:
        return None
    g = g if elbow_up else -g
    b2 = math.atan2(vz, vf) + math.atan2(L3_M * math.sin(g), L2_M + L3_M * math.cos(g))
    b3 = b2 - g
    a2, a3 = math.pi / 2.0 - b2, math.pi / 2.0 - b3
    s2 = 90.0 - math.degrees(a2)
    s3 = 90.0 - math.degrees(a3 - a2)
    s4 = 90.0 - math.degrees(a4 - a3)
    return [base_angle(x_m, y_m), s2, s3, s4]


def ik_grasp(
    x_m: float,
    y_m: float,
    z_m: float,
    tilt_from_vertical_deg: float,
    elbow_up: bool = True,
    min_bend_deg: float = 10.0,
) -> Optional[List[float]]:
    """닫힌 손끝 `(x_m, y_m, z_m)`과 수직 기준 기울기에 대한 실제 관절각 J1~J4.

    J1 기울기(0.62°) 및 J5 오프셋(-2.15mm)을 FK 오차 반복 보정으로 0.1mm 이내로 맞춘다.
    """
    s = _ik_planar(x_m, y_m, z_m, tilt_from_vertical_deg, elbow_up, min_bend_deg)
    if s is None:
        return None
    tx, ty, tz = x_m, y_m, z_m
    for _ in range(3):
        t, _ = fk_frames([a for a in s] + [90.0])
        p = t[:3, 3] + TCP_M * t[:3, 2]
        err = (x_m - float(p[0]), y_m - float(p[1]), z_m - float(p[2]))
        if max(abs(v) for v in err) < 1e-4:
            break
        tx, ty, tz = tx + err[0], ty + err[1], tz + err[2]
        s2 = _ik_planar(tx, ty, tz, tilt_from_vertical_deg, elbow_up, min_bend_deg)
        if s2 is None:
            break
        s = s2
    return s


def _ik_grasp_many(
    targets: Sequence[Tuple[float, float, float, float, bool]], min_bend_deg: float
) -> List[Optional[List[float]]]:
    """여러 `(x_m, y_m, z_m, tilt, elbow_up)` 목표에 대한 `ik_grasp` 결과 목록.

    해석해(`_ik_planar`)·오차 판정은 목표별 스칼라 계산 그대로 두고, 보정 반복마다 필요한 FK만
    `fk_frames_batch` 한 번으로 묶는다. 각 목표의 반복·중단 조건이 `ik_grasp`와 같아 결과가 동일하다.
    """
    sols: List[Optional[List[float]]] = [
        _ik_planar(x, y, z, tilt, up, min_bend_deg) for x, y, z, tilt, up in targets
    ]
    shifted = [[x, y, z] for x, y, z, _, _ in targets]
    active = [i for i, s in enumerate(sols) if s is not None]
    for _ in range(3):
        if not active:
            break
        t, _ = fk_frames_batch(np.array([list(sols[i]) + [90.0] for i in active]))
        p = t[:, :3, 3] + TCP_M * t[:, :3, 2]
        still: List[int] = []
        for row, i in enumerate(active):
            x_m, y_m, z_m, tilt, up = targets[i]
            err = (x_m - float(p[row, 0]), y_m - float(p[row, 1]), z_m - float(p[row, 2]))
            if max(abs(v) for v in err) < 1e-4:
                continue
            tx, ty, tz = shifted[i]
            tx, ty, tz = tx + err[0], ty + err[1], tz + err[2]
            shifted[i] = [tx, ty, tz]
            s2 = _ik_planar(tx, ty, tz, tilt, up, min_bend_deg)
            if s2 is None:
                continue
            sols[i] = s2
            still.append(i)
        active = still
    return sols


@dataclass(frozen=True)
class IKSolution:
    """연속-피치 IK 해."""

    servo_deg: Tuple[float, ...]
    real_deg: Tuple[float, ...]
    tilt_from_vertical_deg: float
    below_horizontal_deg: float
    approach_class: str  # "vertical" | "angled" | "frontal"
    shoulder_load: float
    body_low_cm: float
    pad_low_cm: float
    tip_cm: Tuple[float, float, float]
    elbow_up: bool
    profile: str
    signed_tilt_deg: float = 0.0


def classify_approach(tilt_from_vertical_deg: float) -> str:
    """수직 아래(0°) 기준 기울기를 vertical / angled / frontal로 분류한다."""
    if tilt_from_vertical_deg <= VERTICAL_TILT_MAX_DEG:
        return "vertical"
    if tilt_from_vertical_deg <= ANGLED_TILT_MAX_DEG:
        return "angled"
    return "frontal"


def pad_mid_offset_cm(gripper_deg: float, max_offset_cm: float = CLOSED_PAD_MID_OFFSET_CM) -> float:
    """집게 각도(J6)에 따른 손끝→패드 중앙 오프셋(cm)을 단일 규약(SSOT)으로 반환한다."""
    span = max(1e-6, PAD_OFFSET_REF_CLOSED_DEG - PAD_OFFSET_REF_OPEN_DEG)
    alpha = max(0.0, min(1.0, (float(gripper_deg) - PAD_OFFSET_REF_OPEN_DEG) / span))
    val = OPEN_PAD_MID_OFFSET_CM + alpha * (CLOSED_PAD_MID_OFFSET_CM - OPEN_PAD_MID_OFFSET_CM)
    return round(min(float(max_offset_cm), max(OPEN_PAD_MID_OFFSET_CM, val)), 4)


def _preferred_tilt_for_mode(radius_cm: float, preferred_mode: str) -> Tuple[float, Tuple[float, float]]:
    """작업 반경과 접근 모드에 따른 선호 기울기(deg)와 탐색 허용 구간을 결정한다."""
    if preferred_mode == "vertical":
        return 10.0, (0.0, 35.0)
    if preferred_mode == "angled":
        return 38.0, (20.0, 60.0)
    if preferred_mode == "frontal":
        return 62.0, (45.0, 82.0)
    if preferred_mode != "auto":
        raise ValueError(f"지원하지 않는 preferred_mode: {preferred_mode}")
    # auto: 반경에 따른 자연스러운 선호 피치(전 범위 fallback 허용)
    if radius_cm < NEAR_RADIUS_CM:
        return PREF_TILT_NEAR_DEG, (0.0, 80.0)
    if radius_cm < MID_RADIUS_CM:
        return PREF_TILT_MID_DEG, (0.0, 80.0)
    return PREF_TILT_FAR_DEG, (0.0, 82.0)


# J1~J4 IK 결과 기억: 같은 목표(x·y·z·기울기·팔꿈치)를 손목 J5만 바꿔 다시 푸는 일이 많다(J5는 IK에 쓰이지 않음).
# 2026-12-12 녹화 장면 재현: solve_continuous_pitch_candidates 17,320회. 입력이 같으면 결과도 같아 판단은 바뀌지 않는다.
_IK_MEMO: "OrderedDict[tuple, Tuple[Optional[Tuple[float, ...]], ...]]" = OrderedDict()
_IK_MEMO_MAX = 20000


def _ik_grasp_many_memo(
    targets: Sequence[Tuple[float, float, float, float, bool]], min_bend_deg: float
) -> List[Optional[List[float]]]:
    key = (tuple(targets), float(min_bend_deg))
    hit = _IK_MEMO.get(key)
    if hit is None:
        hit = tuple(None if s4 is None else tuple(float(v) for v in s4) for s4 in _ik_grasp_many(targets, min_bend_deg))
        _IK_MEMO[key] = hit
        if len(_IK_MEMO) > _IK_MEMO_MAX:
            _IK_MEMO.popitem(last=False)
    else:
        _IK_MEMO.move_to_end(key)
    return [None if s4 is None else list(s4) for s4 in hit]


def clear_ik_memo() -> None:
    """IK 결과 기억을 비운다(테스트·프로필 재적재용)."""
    _IK_MEMO.clear()


def solve_continuous_pitch_candidates(
    x_cm: float,
    y_cm: float,
    z_cm: float,
    *,
    profile: str = "conservative",
    preferred_mode: str = "auto",
    j5_deg: float = 90.0,
    gripper_deg: float = 40.0,
    pitch_candidates: Optional[Iterable[float]] = None,
    apply_tip_corr: bool = True,
    pad_offset_cm: float = 0.0,
    min_pad_low_cm: float = 0.0,
    min_servo_j34_deg: float = 0.0,
    preferred_tilt_deg: Optional[float] = None,
    also_check_open_deg: Optional[float] = None,
    prefer_nonneg_j34: bool = False,
) -> List[Tuple[float, IKSolution]]:
    """거리·손목 회전각·모드에 따라 연속 피치 스윕으로 통과한 모든 `(cost, IKSolution)` 후보를 비용 오름차순 반환한다."""
    prof = get_arm_profile(profile)
    limits = prof["limits"]
    load_limit = float(prof["max_shoulder_load"]) * float(prof["ik_load_ratio"])
    min_bend_deg = float(prof["min_bend_deg"])

    safety_cfg = load_safety_config()
    plan_body_cm = float(safety_cfg["body_floor_cm"]) + float(safety_cfg["planning_body_margin_cm"])
    plan_pad_cm = float(safety_cfg["pad_floor_cm"]) + float(safety_cfg["planning_pad_margin_cm"])
    # 내부 안전 하한(0.30cm)과 호출부 요구 하한(예: 0.45/0.52cm) 중 더 엄격한 값을 적용
    eff_pad_floor = max(plan_pad_cm, float(min_pad_low_cm))

    corr_x, corr_y = TIP_CORR_CM if apply_tip_corr else (0.0, 0.0)
    tx_m = (x_cm + corr_x) / 100.0
    ty_m = (y_cm + corr_y) / 100.0
    tz_m = z_cm / 100.0

    radius_cm = math.hypot(x_cm, y_cm)
    pref_tilt, (t_lo, t_hi) = _preferred_tilt_for_mode(radius_cm, preferred_mode)
    # 손목(J5)이 90°에서 크게 돌아간 자세에서는 한쪽 손가락이 아래로 처지므로 가능한 한 수직 기울기를 선호한다.
    j5_rot_deg = abs(((float(j5_deg) - 90.0 + 90.0) % 180.0) - 90.0)
    if preferred_mode == "auto" and j5_rot_deg >= ROTATED_WRIST_J5_THRESH_DEG and radius_cm < ROTATED_WRIST_RADIUS_LIMIT_CM:
        pref_tilt = min(pref_tilt, PREF_TILT_ROTATED_WRIST_DEG)
    if preferred_tilt_deg is not None:
        pref_tilt = float(preferred_tilt_deg)

    if pitch_candidates is None:
        if radius_cm < NEAR_RADIUS_CM and preferred_mode in ("auto", "vertical"):
            raw_tilts = [float(t) for t in range(NEAR_INWARD_TILT_MIN_DEG, 85, DEFAULT_TILT_SWEEP_STEP_DEG)]
        else:
            raw_tilts = [float(t) for t in range(0, 85, DEFAULT_TILT_SWEEP_STEP_DEG)]
    else:
        raw_tilts = [float(t) for t in pitch_candidates]

    # 명시 모드 지정 시 선호 구간을 먼저 탐색하고, 못 찾으면 전체 구간 fallback
    in_band = [t for t in raw_tilts if t_lo <= t <= t_hi]
    out_band = [t for t in raw_tilts if not (t_lo <= t <= t_hi)]
    ordered_tilts = sorted(in_band, key=lambda t: abs(t - pref_tilt)) + sorted(
        out_band, key=lambda t: abs(t - pref_tilt)
    )

    delta_m = (TCP_M - tcp_of(gripper_deg)) + float(pad_offset_cm) / 100.0
    base_r_m = max(math.hypot(tx_m, ty_m), 1e-9)

    # 1) 모든 (기울기, 팔꿈치) 후보의 IK를 먼저 풀고(보정 반복 FK는 배치), 관절 한계를 통과한 후보만 모은다.
    targets: List[Tuple[float, float, float, float, bool]] = []
    for tilt in ordered_tilts:
        rad = math.radians(tilt)
        scale = 1.0 + delta_m * math.sin(rad) / base_r_m
        for up in (True, False):
            targets.append((tx_m * scale, ty_m * scale, tz_m - delta_m * math.cos(rad), tilt, up))
    feasible: List[Tuple[float, bool, List[float], List[float]]] = []
    for (_, _, _, tilt, up), s4 in zip(targets, _ik_grasp_many_memo(targets, min_bend_deg)):
        if s4 is None:
            continue
        real = list(s4) + [float(j5_deg), float(gripper_deg)]
        servo = real_to_servo(real)
        if not all(lo <= a <= hi for a, (lo, hi) in zip(servo, limits)):
            continue
        if min_servo_j34_deg > 0.0 and (servo[2] < float(min_servo_j34_deg) or servo[3] < float(min_servo_j34_deg)):
            continue
        feasible.append((tilt, up, real, servo))
    if not feasible:
        return []

    # 2) 바닥 여유·어깨 부하·손끝 상태를 배치로 계산(스칼라 함수와 같은 값). 판정·비용 순서는 기존 루프 그대로.
    real_arr = np.array([f[2] for f in feasible])
    arm_pts, arm_dir, t_j5 = arm_geometry_batch(real_arr)
    _, _, body_arr, pad_arr = gripper_low_points_cm_batch(real_arr, t_j5)
    if also_check_open_deg is not None:
        open_arr = real_arr.copy()
        open_arr[:, 5] = float(also_check_open_deg)
        _, _, open_body_arr, open_pad_arr = gripper_low_points_cm_batch(open_arr, t_j5)
    load_arr = shoulder_load_batch(arm_pts)

    scored: List[Tuple[float, IKSolution]] = []
    for row, (tilt, up, real, servo) in enumerate(feasible):
        body_low, pad_low = float(body_arr[row]), float(pad_arr[row])
        if body_low < plan_body_cm or pad_low < eff_pad_floor:
            continue
        if also_check_open_deg is not None:
            if float(open_body_arr[row]) < plan_body_cm or float(open_pad_arr[row]) < eff_pad_floor:
                continue
        load = float(load_arr[row])
        if load > load_limit:
            continue
        # `tip_state(real)`와 같은 계산(같은 FK 결과 재사용)
        tip_m = arm_pts[row, -1]
        d = arm_dir[row]
        actual_tilt = math.degrees(math.atan2(math.hypot(float(d[0]), float(d[1])), -float(d[2])))
        radial_dot = (tx_m * float(d[0]) + ty_m * float(d[1])) / base_r_m
        signed_actual_tilt = math.degrees(math.atan2(radial_dot, -float(d[2])))
        # 선호 피치 편차 + 어깨 부하 가중치로 부드러운 자세 우선
        band_penalty = 0.0 if (t_lo <= tilt <= t_hi) else 40.0
        nonneg_penalty = 25.0 if (prefer_nonneg_j34 and (servo[2] < 0.0 or servo[3] < 0.0)) else 0.0
        cost = band_penalty + nonneg_penalty + abs(tilt - pref_tilt) + 0.15 * load + (0.0 if up else 15.0)
        cand = IKSolution(
            servo_deg=tuple(round(v, 3) for v in servo),
            real_deg=tuple(round(v, 3) for v in real),
            tilt_from_vertical_deg=round(actual_tilt, 2),
            below_horizontal_deg=round(90.0 - actual_tilt, 2),
            approach_class=classify_approach(actual_tilt),
            shoulder_load=round(load, 2),
            body_low_cm=round(body_low, 3),
            pad_low_cm=round(pad_low, 3),
            tip_cm=(round(float(tip_m[0]) * 100.0, 2), round(float(tip_m[1]) * 100.0, 2), round(float(tip_m[2]) * 100.0, 2)),
            elbow_up=up,
            profile=prof["name"],
            signed_tilt_deg=round(signed_actual_tilt, 2),
        )
        scored.append((cost, cand))
    scored.sort(key=lambda item: item[0])
    return scored


def solution_with_gripper(sol: IKSolution, gripper_deg: float, *, min_pad_low_cm: float = 0.0) -> Optional[IKSolution]:
    """팔(J1~J5)은 그대로 두고 집게(J6)만 바꾼 자세의 IKSolution. 바닥·어깨 부하 한계를 넘으면 None.

    제자리 닫기(orchestrator.json close_in_place)용: 닫으며 손끝이 앞으로 나오는 만큼 팔을 뒤로 빼는 닫기 보상을 하지 않는다.
    """
    prof = get_arm_profile(sol.profile)
    limits = prof["limits"]
    load_limit = float(prof["max_shoulder_load"]) * float(prof["ik_load_ratio"])
    safety_cfg = load_safety_config()
    plan_body_cm = float(safety_cfg["body_floor_cm"]) + float(safety_cfg["planning_body_margin_cm"])
    eff_pad_floor = max(float(safety_cfg["pad_floor_cm"]) + float(safety_cfg["planning_pad_margin_cm"]), float(min_pad_low_cm))
    real = list(sol.real_deg[:5]) + [float(gripper_deg)]
    servo = real_to_servo(real)
    if not all(lo <= a <= hi for a, (lo, hi) in zip(servo, limits)):
        return None
    real_arr = np.array([real], dtype=float)
    arm_pts, arm_dir, t_j5 = arm_geometry_batch(real_arr)
    _, _, body_arr, pad_arr = gripper_low_points_cm_batch(real_arr, t_j5)
    body_low, pad_low = float(body_arr[0]), float(pad_arr[0])
    load = float(shoulder_load_batch(arm_pts)[0])
    if body_low < plan_body_cm or pad_low < eff_pad_floor or load > load_limit:
        return None
    tip_m = arm_pts[0, -1]
    d = arm_dir[0]
    actual_tilt = math.degrees(math.atan2(math.hypot(float(d[0]), float(d[1])), -float(d[2])))
    return IKSolution(
        servo_deg=tuple(round(v, 3) for v in servo),
        real_deg=tuple(round(v, 3) for v in real),
        tilt_from_vertical_deg=round(actual_tilt, 2),
        below_horizontal_deg=round(90.0 - actual_tilt, 2),
        approach_class=classify_approach(actual_tilt),
        shoulder_load=round(load, 2),
        body_low_cm=round(body_low, 3),
        pad_low_cm=round(pad_low, 3),
        tip_cm=(round(float(tip_m[0]) * 100.0, 2), round(float(tip_m[1]) * 100.0, 2), round(float(tip_m[2]) * 100.0, 2)),
        elbow_up=sol.elbow_up,
        profile=sol.profile,
        signed_tilt_deg=sol.signed_tilt_deg,
    )


def solve_continuous_pitch(
    x_cm: float,
    y_cm: float,
    z_cm: float,
    *,
    profile: str = "conservative",
    preferred_mode: str = "auto",
    j5_deg: float = 90.0,
    gripper_deg: float = 40.0,
    pitch_candidates: Optional[Iterable[float]] = None,
    apply_tip_corr: bool = True,
    pad_offset_cm: float = 0.0,
    min_pad_low_cm: float = 0.0,
    min_servo_j34_deg: float = 0.0,
    preferred_tilt_deg: Optional[float] = None,
    also_check_open_deg: Optional[float] = None,
    prefer_nonneg_j34: bool = False,
) -> Optional[IKSolution]:
    """거리·손목 회전각·모드에 따라 수직↔비스듬↔정면을 연속 스윕하여 바닥·부하 조건을 만족하는 최적 IK 해를 찾는다.

    호출부가 요구하는 `min_pad_low_cm`·`min_servo_j34_deg`를 스윕 내부에서 함께 검사하므로,
    바깥 루프 기준과 어긋나 유효한 J5 정렬 후보를 조기에 버리는 불일치를 막는다.
    """
    cands = solve_continuous_pitch_candidates(
        x_cm,
        y_cm,
        z_cm,
        profile=profile,
        preferred_mode=preferred_mode,
        j5_deg=j5_deg,
        gripper_deg=gripper_deg,
        pitch_candidates=pitch_candidates,
        apply_tip_corr=apply_tip_corr,
        pad_offset_cm=pad_offset_cm,
        min_pad_low_cm=min_pad_low_cm,
        min_servo_j34_deg=min_servo_j34_deg,
        preferred_tilt_deg=preferred_tilt_deg,
        also_check_open_deg=also_check_open_deg,
        prefer_nonneg_j34=prefer_nonneg_j34,
    )
    return None if not cands else cands[0][1]

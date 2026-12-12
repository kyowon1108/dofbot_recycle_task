"""물체 자세·폭 제약 기반 파지 전략 계획기 (J5 축 정렬 + 림 집기 + 외부 VLM 오버라이드).

물리 근거:
- `fk_frames` 기구학상 수직/경사 하강에서 평행 집게 개방 축(+X_local)의 세계 XY 방위각은 `J1_real - J5_real`.
  따라서 물체 목표 파지 방위각 `grasp_yaw_deg`에 두 집게를 맞추려면
  `J5_real ≡ base_angle(x, y) - grasp_yaw_deg (mod 180°)`로 정렬한다.
- 열린 집게 최대 간격(`finger_gap_cm(40°)` ≈ 5.82cm)을 넘는 컵/용기(`5.82 < w <= 9.2cm`)는
  중앙 통째 파지(`center_enclose`) 대신 가장자리 얇은 림(`rim_pinch`, 벽 두께 ~1.0cm)을 노린다.
- 누운 테이퍼 컵(입구 6.53cm·바닥 5.45cm, 이전 작업자 전달값)은 단면이 원이고 바닥 끝이 열린 간격보다 좁으므로,
  입구가 로봇 쪽이 아니어도 바닥 끝 근처 단면을 컵 축에 수직으로 감싸 쥔다(`lying_bottom_enclose`).
  폭·높이 규칙의 숫자는 `configs/orchestrator.json` materials.plastic.lying_bottom_enclose(전부 추정)에 있다.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Dict, Final, List, Mapping, Optional, Sequence, Tuple, assert_never

import cv2
import numpy as np

from .config import get_arm_profile, load_json_config, load_safety_config, load_task_spec
from .grasp_policies import (
    ChocopieCenterGraspPolicy, CupFallbackGuardPolicy, CupGraspPriorityPolicy,
    GraspRule, OverhaulConfig, PaperPackPolicy, load_grasp_table,
)
from .kinematics import OFFSETS_DEG, base_angle, body_pts_m, pad_mid_offset_cm, tcp_of
from .live_detector import CupObservation, analyze_cup_observation
from .placement import gripper_open_deg
from .vision_bridge import DetectedObject


# 파지 전략 전역 상수 (물체 폭·기울기·J5 정렬 한계와 근거)
DEFAULT_MAX_RIM_CUP_WIDTH_CM: float = 9.2  # 림 핀치를 허용할 컵형 용기 최대 폭(cm)
DEFAULT_RIM_CLOSE_WIDTH_CM: float = 0.25  # 얇은 컵 테두리(림) 안팎 핀치 시 목표 닫기 폭(cm)
MIN_BODY_SIDE_CLEARANCE_CM: float = 0.15  # 열린 집게 vs 테이퍼 몸통 편측 최소 여유(cm)
BODY_POSE_ERROR_CM: float = 0.0  # 테이퍼 몸통 정렬 파지 시 자세 오차 보수 마진(cm)
ELONGATED_STRICT_J5_MARGIN_CM: float = 0.35  # 긴 변이 (open_gap - 이 값)보다 크면 90° 오정렬 폴백 시 물체를 밀므로 strict_j5 강제(cm)
ISOTROPIC_ASPECT_MAX: float = 1.18  # 세장비가 이 값 미만이면 등방성(원형·정사각)으로 보고 minAreaRect 각도 튐 방지를 위해 중립 J5 우선
ISOTROPIC_GAP_MARGIN_CM: float = 0.20  # 등방성 물체의 최대 치수가 집게 간격보다 이 이상 작으면 중립 J5 허용(cm)
STRICT_J5_FINE_OFFSETS_DEG: Tuple[float, ...] = (-8.0, 8.0, -15.0, 15.0)  # 정렬된 J5 기준 +- 허용 미세 편차(deg, 90° 오정렬 폴백 금지)
CENTER_RIM_MARGIN_CM: float = 0.35  # allow_rim_pinch 활성 시 컵형 중앙 파지를 제한할 열림 폭 여유(cm)
RADIUS_MIN_CM: float = 10.0  # 로봇팔 파지 작업 최소 반경(cm)
RADIUS_MAX_CM: float = 25.5  # 직접 파지 작업 최대 반경(cm, pull_into_workspace direct_max_radius_cm 일치)
RIM_RADIUS_MAX_CM: float = 24.8  # 림 삽입/핀치 권장 최대 반경(cm, 파랑 색종이 23.4cm 포함)
PAPER_COMPRESS_MARGIN_CM: float = 0.65  # 연질 구긴 종이(비상자) 열린 패드 압축 허용 여유(cm, 최대 ~6.47cm)
PAPER_SMALL_WIDTH_CM: float = 3.5  # Step C C.2: 얇고 작은 종이 분류 폭
PAPER_LOW_HEIGHT_CM: float = 2.5  # Step C C.2: 접힌 종이 분류 높이
PAPER_SMALL_CLOSE_WIDTH_CM: float = 1.25  # Step C C.2: 닫기 폭 1.0~1.3cm 중 보수적 상한
SOFT_PAPER_MAX_HEIGHT_CM: float = 5.0  # 강체 상자와 구별할 구긴 종이 높이 상한(cm)
INVERTED_MAX_FLANGE_WIDTH_CM: float = 7.0  # 뒤집힌 컵의 바닥(z=0) 플랜지 최대 허용 폭(cm)
INVERTED_UPPER_BODY_RATIO: float = 0.79  # 뒤집힌 컵 바닥 플랜지 대비 상단 원통(z≈3.8cm) 실효 지름 비율
INVERTED_UPPER_BODY_MAX_CM: float = 5.15  # 뒤집힌 컵 상단 원통 파지 가능 최대 지름(cm)
INVERTED_PAD_Z_MIN_CM: float = 3.4  # 바닥 플랜지 간섭 없이 뒤집힌 컵 상단 원통을 잡는 최소 패드 높이(cm)
TAPER_BODY_SLICE_CANDIDATES: Tuple[float, ...] = (0.40, 0.35, 0.30)  # 누운 컵 바닥 끝 모서리를 피해 몸통 허리를 잡는 길이 비율 후보
SYMMETRY_AXIS_SLICE_FRACS: Tuple[float, ...] = (0.18, 0.30, 0.42, 0.54, 0.66, 0.76)  # 사다리꼴 빗변 왜곡 제거용 중심선 추출 단면 비율


@dataclass(frozen=True)
class GraspTargetSpec:
    """단일 물체에 대해 선택된 파지 전략 및 목표 기하."""

    grasp_primitive: str  # center_enclose | rim_pinch | taper_body_enclose | inverted_body_enclose | lying_bottom_enclose | edge_pinch | reposition | external_override | skip
    target_xy_cm: Tuple[float, float]
    pad_z_cm: float
    close_width_cm: float
    grasp_yaw_deg: float
    j5_candidates: Tuple[float, ...]  # solve_continuous_pitch(j5_deg=)에 전달되는 실제각(REAL deg)
    recommended_j5_deg: float
    reason: str
    n_aligned_j5: int = 1
    strict_j5: bool = False
    insertion_dir_xy: Optional[Tuple[float, float]] = None
    mouth_xy_cm: Optional[Tuple[float, float]] = None
    bottom_xy_cm: Optional[Tuple[float, float]] = None
    requires_wrist_check: bool = False
    requires_test_lift: bool = False
    cup_posture: str = ""
    # 누운 컵 림 삽입 검사용 실제 컵 형상: (실제 바닥 끝 xy, 실제 입구 끝 xy, 바닥 끝 반지름, 입구 끝 반지름) cm.
    # 관측에 실제 끝점이 없으면 None(림 삽입 검사는 종전대로 20%/80% 단면 중심 기준 원기둥만 쓴다).
    cup_ends_cm: Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float]] = None
    # 세운 단단한 물체 손바닥 여유 검사(계획기 IK 쌍 거르기): 물체 중심 xy, 반지름, 몸체 점이 지켜야 할 최저 z(cm). None이면 검사 안 함.
    top_clear_xy_cm: Optional[Tuple[float, float]] = None
    top_clear_radius_cm: float = 0.0
    top_clear_min_z_cm: Optional[float] = None
    allow_inward_pull: bool = False  # 외곽 종이 파지 실패 시 기존 끌어오기 계획에 위임할 수 있는지
    # 강체 직육면체 3D 몸체 충돌 검사용 치수 (width, length, height) cm 및 단축 yaw(deg).
    cuboid_dims_cm: Optional[Tuple[float, float, float]] = None
    cuboid_yaw_deg: Optional[float] = None
    # 2026-12-10 오버홀(초코파이 중앙 저손끝 파지 등): 수직 접근 우선, 닫힌 손끝 목표 z, 두 손끝 높이차 상한, 하강 도착 처짐 검사.
    prefer_vertical: bool = False
    target_closed_tip_z_cm: Optional[float] = None
    max_finger_dz_cm: Optional[float] = None
    check_descent_droop: bool = False
    max_closed_tip_z_cm: Optional[float] = None
    max_contact_pad_z_cm: Optional[float] = None  # 접촉 순간의 필수 패드 물림 구간 z 상한.
    keep_conservative_j34: bool = False  # 추가 파지 탐색에도 conservative의 J3·J4 여유 적용.
    near_carton_retry: bool = False  # 가까운 누운 팩의 하강 경로·개방 범위 재탐색.
    task1_pitch_hints_deg: tuple[float, ...] = ()  # 손교시 기반 후보만. 바닥·관절·충돌 기준은 그대로.
    level_side_tolerance_cm: Optional[float] = None  # 패드 중앙의 방사·수평 이동 오차 상한.
    level_side_max_pitch_deviation_deg: Optional[float] = None  # 실제 집게 축의 수평 이탈 상한.
    upright_drop_max_tilt_deg: Optional[float] = None  # 3D 부착 모델 기준 놓기 시 물체 축 기울기 상한.


def _j5_limits(profile: str) -> Tuple[float, float]:
    lo, hi = get_arm_profile(profile)["limits"][4]
    return float(lo), float(hi)


def _aligned_j5_with_count(
    x_cm: float,
    y_cm: float,
    grasp_yaw_deg: float,
    *,
    profile: str = "conservative",
    default_j5_deg: float = 90.0,
    strict: bool = False,
) -> Tuple[Tuple[float, ...], int]:
    """물체 `grasp_yaw_deg`에 집게 개방 축을 정렬하는 J5 실제각(REAL deg) 후보열과 주 정렬 개수를 반환한다."""
    j5_lo, j5_hi = _j5_limits(profile)
    b_deg = float(base_angle(float(x_cm), float(y_cm)))
    target_real_mod = (b_deg - float(grasp_yaw_deg)) % 180.0
    offset = float(OFFSETS_DEG[4])

    primary: List[float] = []
    for k in (-1, 0, 1, 2):
        real_cand = round(target_real_mod + 180.0 * k, 2)
        servo_cand = real_cand - offset
        if j5_lo <= servo_cand <= j5_hi:
            primary.append(real_cand)
    primary.sort(key=lambda deg: abs(deg - float(default_j5_deg)))

    ordered_primary: List[float] = []
    for deg in primary:
        if all(abs(deg - seen) > 0.5 for seen in ordered_primary):
            ordered_primary.append(deg)

    if strict:
        ordered = list(ordered_primary)
        for p_deg in ordered_primary:
            for d in STRICT_J5_FINE_OFFSETS_DEG:
                deg = round(p_deg + d, 2)
                servo_cand = deg - offset
                if j5_lo <= servo_cand <= j5_hi and all(abs(deg - seen) > 0.5 for seen in ordered):
                    ordered.append(deg)
        return tuple(ordered), len(ordered_primary)

    fallbacks = (
        float(default_j5_deg),
        90.0,
        45.0,
        135.0,
        round(j5_lo + offset, 2),
        180.0,
    )
    ordered = list(ordered_primary)
    for deg in fallbacks:
        servo_cand = deg - offset
        if j5_lo <= servo_cand <= j5_hi and all(abs(deg - seen) > 0.5 for seen in ordered):
            ordered.append(round(float(deg), 2))
    return tuple(ordered), len(ordered_primary)


def aligned_j5_candidates(
    x_cm: float,
    y_cm: float,
    grasp_yaw_deg: float,
    *,
    profile: str = "conservative",
    default_j5_deg: float = 90.0,
) -> Tuple[float, ...]:
    """물체 `grasp_yaw_deg`에 집게 개방 축을 정렬하는 J5 실제각(REAL deg) 후보열(폴백 포함)을 반환한다."""
    cands, _ = _aligned_j5_with_count(
        x_cm,
        y_cm,
        grasp_yaw_deg,
        profile=profile,
        default_j5_deg=default_j5_deg,
    )
    return cands


def _pick_taper_body_target(
    obj: DetectedObject,
    footprint_cm: Optional[Sequence[Sequence[float]]] = None,
    open_gap_cm: float = 5.82,
    *,
    min_side_clearance_cm: float = MIN_BODY_SIDE_CLEARANCE_CM,
    pose_error_cm: float = BODY_POSE_ERROR_CM,
    bottom_xy_cm: Optional[Sequence[float]] = None,
    slice_candidates: Sequence[float] | None = None,
) -> Optional[Tuple[Tuple[float, float], float, float, float, float]]:
    """눕혀진 테이퍼 컵의 플랜지 귀·빗변 왜곡을 제거한 진대칭축(중심선) 기준 허리 파지점을 계산한다."""
    if getattr(obj, "posture", "unknown") in ("standing", "upright"):
        return None
    if footprint_cm is None or len(footprint_cm) < 3:
        return None
    fp = np.asarray(footprint_cm, dtype=np.float32)
    if fp.ndim != 2 or fp.shape[1] < 2:
        return None
    fp = fp[:, :2]
    rect = cv2.minAreaRect(fp)
    box = cv2.boxPoints(rect)
    e0, e1 = box[1] - box[0], box[2] - box[1]
    n0, n1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    if n0 < 1e-4 or n1 < 1e-4:
        return None

    pts = np.asarray(
        [
            fp[i] * (1.0 - t) + fp[(i + 1) % len(fp)] * t
            for i in range(len(fp))
            for t in np.linspace(0.0, 1.0, 32, endpoint=False)
        ],
        dtype=np.float32,
    )
    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)
    _, eigvecs = np.linalg.eigh(cov)
    pca_minor = eigvecs[:, 0].astype(np.float32)
    pca_major = eigvecs[:, 1].astype(np.float32)
    axes_seed = [e0 / n0, e1 / n1, pca_major, pca_minor]

    def _refine_symmetry_axis(ax_init: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """단면 중점들의 주성분(PCA)으로 사다리꼴 양쪽 빗변이 대칭이 되는 진중심선 축을 보정한다."""
        ax_l = ax_init / max(float(np.linalg.norm(ax_init)), 1e-6)
        ax_c = np.array([-ax_l[1], ax_l[0]], dtype=np.float32)
        u0 = (pts - mean) @ ax_l
        v0 = (pts - mean) @ ax_c
        umin0, umax0 = float(u0.min()), float(u0.max())
        span0 = umax0 - umin0
        if span0 < 2.0:
            return ax_l, ax_c
        half0 = max(0.35, span0 * 0.08)

        def _mid(f: float) -> Optional[Tuple[float, np.ndarray]]:
            uc = umin0 + f * span0
            band = np.abs(u0 - uc) <= half0
            if not np.any(band):
                return None
            w_s = float(v0[band].max() - v0[band].min())
            vc = 0.5 * float(v0[band].max() + v0[band].min())
            return w_s, (mean + uc * ax_l + vc * ax_c)

        m_a, m_b = _mid(0.22), _mid(0.78)
        reverse_from_end = bool(m_a is not None and m_b is not None and m_a[0] > m_b[0])
        mid_pts: List[np.ndarray] = []
        for f in SYMMETRY_AXIS_SLICE_FRACS:
            res_m = _mid(1.0 - f if reverse_from_end else f)
            if res_m is not None:
                mid_pts.append(res_m[1])
        if len(mid_pts) >= 4:
            arr_m = np.asarray(mid_pts, dtype=np.float32)
            centered = arr_m - arr_m.mean(axis=0)
            _, mvecs = np.linalg.eigh(np.cov(centered.T))
            ax_sym = mvecs[:, 1].astype(np.float32)
            if float(ax_sym @ ax_l) < 0.0:
                ax_sym = -ax_sym
            ax_sym = ax_sym / max(float(np.linalg.norm(ax_sym)), 1e-6)
            return ax_sym, np.array([-ax_sym[1], ax_sym[0]], dtype=np.float32)
        return ax_l, ax_c

    max_allowed_w = float(open_gap_cm) - 2.0 * float(min_side_clearance_cm) - float(pose_error_cm)
    cands: List[Dict[str, Any]] = []
    seen_yaws: List[float] = []
    for ax_seed in axes_seed:
        ax_long, ax_cross = _refine_symmetry_axis(ax_seed)
        yaw_deg_l = math.degrees(math.atan2(float(ax_long[1]), float(ax_long[0]))) % 180.0
        if any(abs((yaw_deg_l - s + 90.0) % 180.0 - 90.0) < 3.0 for s in seen_yaws):
            continue
        seen_yaws.append(yaw_deg_l)

        u = (pts - mean) @ ax_long
        v = (pts - mean) @ ax_cross
        umin, umax = float(u.min()), float(u.max())
        span = umax - umin
        if span < 2.0:
            continue
        half = max(0.40, span * 0.09)

        def _slice(f: float) -> Optional[Tuple[float, float, float]]:
            uc = umin + f * span
            band = np.abs(u - uc) <= half
            if not np.any(band):
                return None
            return float(v[band].max() - v[band].min()), 0.5 * float(v[band].max() + v[band].min()), uc

        s_lo = _slice(0.22)
        s_hi = _slice(0.78)
        if s_lo is None or s_hi is None:
            continue
        asym = abs(s_lo[0] - s_hi[0])
        if bottom_xy_cm is not None and len(bottom_xy_cm) >= 2:
            xy_lo = mean + s_lo[2] * ax_long + s_lo[1] * ax_cross
            xy_hi = mean + s_hi[2] * ax_long + s_hi[1] * ax_cross
            d_lo = math.hypot(float(xy_lo[0]) - float(bottom_xy_cm[0]), float(xy_lo[1]) - float(bottom_xy_cm[1]))
            d_hi = math.hypot(float(xy_hi[0]) - float(bottom_xy_cm[0]), float(xy_hi[1]) - float(bottom_xy_cm[1]))
            bottom_is_lo = d_lo <= d_hi
        else:
            bottom_is_lo = s_lo[0] <= s_hi[0]

        chosen_slice = None
        for d_bot in (TAPER_BODY_SLICE_CANDIDATES if slice_candidates is None else slice_candidates):
            f_try = d_bot if bottom_is_lo else (1.0 - d_bot)
            s_try = _slice(f_try)
            if s_try is None:
                continue
            xy_try = mean + s_try[2] * ax_long + s_try[1] * ax_cross
            if s_try[0] <= max_allowed_w and RADIUS_MIN_CM <= math.hypot(float(xy_try[0]), float(xy_try[1])) <= RADIUS_MAX_CM:
                chosen_slice = (s_try, xy_try)
                break
        if chosen_slice is None:
            continue
        s_g, xy_g = chosen_slice
        yaw_cross = math.degrees(math.atan2(float(ax_cross[1]), float(ax_cross[0]))) % 180.0
        cands.append(
            {
                "asym": asym,
                "grasp_w": s_g[0],
                "xy": (float(xy_g[0]), float(xy_g[1])),
                "yaw": float(yaw_cross),
            }
        )

    if not cands:
        return None
    max_asym = max(c["asym"] for c in cands)
    if max_asym >= 0.25:
        best = max(cands, key=lambda c: c["asym"])
    else:
        best = min(cands, key=lambda c: c["grasp_w"])

    gx, gy = best["xy"]
    grasp_w = float(best["grasp_w"])
    pad_z = round(max(2.6, min(float(obj.height_cm) * 0.52, 3.3)), 2)
    close_w = round(max(2.2, min(grasp_w, float(open_gap_cm) - 0.35)), 2)
    return (round(gx, 2), round(gy, 2)), round(best["yaw"], 1), round(grasp_w, 2), pad_z, close_w


def _pick_upright_straight_rim_target(
    obj: DetectedObject,
    footprint_cm: Optional[Sequence[Sequence[float]]] = None,
) -> Optional[Tuple[Tuple[float, float], float, float]]:
    """서 있는 컵의 사각 플랜지 직선 변(모서리 제외) 중간에서 안팎 림 파지 좌표를 찾는다."""
    cx, cy = float(obj.x_cm), float(obj.y_cm)
    h = float(obj.height_cm)
    if h < 2.5:
        return None
    pad_z = round(max(2.5, min(h * 0.68, 4.8)), 2)
    if footprint_cm is not None and len(footprint_cm) >= 3:
        pts = np.asarray(footprint_cm, dtype=float)[:, :2]
        best_score = float("inf")
        best_res: Optional[Tuple[Tuple[float, float], float, float]] = None
        for i in range(len(pts)):
            p0 = pts[i]
            p1 = pts[(i + 1) % len(pts)]
            edge = p1 - p0
            edge_len = float(np.linalg.norm(edge))
            if edge_len < 2.0:
                continue
            mid = 0.5 * (p0 + p1)
            tx_e, ty_e = float(edge[0] / edge_len), float(edge[1] / edge_len)
            nx, ny = -ty_e, tx_e
            if nx * (cx - float(mid[0])) + ny * (cy - float(mid[1])) < 0.0:
                nx, ny = -nx, -ny
            rx, ry = float(mid[0]) + 0.40 * nx, float(mid[1]) + 0.40 * ny
            base_r = math.hypot(rx, ry)
            reach_pen = 0.0 if 10.0 <= base_r <= 23.0 else abs(base_r - 16.5) * 3.0
            score = base_r + reach_pen - min(edge_len, 7.0) * 0.5
            if score < best_score:
                best_score = score
                yaw_deg = math.degrees(math.atan2(ny, nx)) % 180.0
                best_res = ((round(rx, 2), round(ry, 2)), round(yaw_deg, 1), pad_z)
        if best_res is not None:
            return best_res
    r_base = math.hypot(cx, cy)
    ux, uy = (cx / r_base, cy / r_base) if r_base > 1e-6 else (0.0, 1.0)
    narrow = min(float(obj.width_cm), float(obj.length_cm))
    off = max(1.2, 0.5 * narrow - 0.45)
    rx, ry = round(cx - off * ux, 2), round(cy - off * uy, 2)
    if math.hypot(rx, ry) < RADIUS_MIN_CM:
        # 2026-12-12 Task1·Task2 실기: 베이스 가까운 세운 요플레(반경 10.9cm)의 베이스 쪽 벽(반경 8.8cm)은 IK 해가 없어
        # 입구 집기를 포기했다. 같은 위치에서 거의 수직(기울기 12°) 자세는 패드 z 3~7cm까지 닿으므로 바깥쪽 벽을 잡는다.
        rx, ry = round(cx + off * ux, 2), round(cy + off * uy, 2)
    yaw_deg = round(math.degrees(math.atan2(ry - cy, rx - cx)) % 180.0, 1)
    return (rx, ry), yaw_deg, pad_z


def _pick_verified_lying_rim_target(
    obj: DetectedObject,
    cup_obs: CupObservation,
) -> Optional[Tuple[Tuple[float, float], float, float, Tuple[float, float]]]:
    """개구부가 접근 방향을 향하는 누운 컵의 상부 림 안팎 파지 좌표를 계산한다.

    실제 입구 끝(`mouth_end_xy_cm`)이 관측되면 입술 끝에서 안쪽 0.70cm를 노리고(V2, 바닥과 거리 확보),
    없으면 기존 80% 단면(`mouth_xy_cm + 0.45*in`)으로 폴백한다.
    """
    if cup_obs.posture != "lying" or not cup_obs.mouth_facing_approach:
        return None
    ax_x, ax_y = float(cup_obs.axis_xy[0]), float(cup_obs.axis_xy[1])
    norm = math.hypot(ax_x, ax_y)
    if norm < 1e-6:
        return None
    ax_x, ax_y = ax_x / norm, ax_y / norm
    in_x, in_y = -ax_x, -ax_y
    if cup_obs.mouth_end_xy_cm is not None:
        mx, my = float(cup_obs.mouth_end_xy_cm[0]), float(cup_obs.mouth_end_xy_cm[1])
        rx, ry = mx + 0.70 * in_x, my + 0.70 * in_y
    elif cup_obs.mouth_xy_cm is not None:
        mx, my = float(cup_obs.mouth_xy_cm[0]), float(cup_obs.mouth_xy_cm[1])
        rx, ry = mx + 0.45 * in_x, my + 0.45 * in_y
    else:
        return None
    if not (RADIUS_MIN_CM <= math.hypot(rx, ry) <= RIM_RADIUS_MAX_CM):
        return None
    pad_z = round(max(2.6, min(float(obj.height_cm) * 0.60, 4.0)), 2)
    yaw_deg = round(math.degrees(math.atan2(ax_y, ax_x)) % 180.0, 1)
    return (round(rx, 2), round(ry, 2)), yaw_deg, pad_z, (round(in_x, 4), round(in_y, 4))


def _pick_compressible_paper_grasp(
    obj: DetectedObject,
    footprint_cm: Optional[Sequence[Sequence[float]]],
    open_gap_cm: float,
    *,
    compress_margin_cm: float = PAPER_COMPRESS_MARGIN_CM,
) -> Optional[Tuple[Tuple[float, float], float, float]]:
    """구긴 종이의 돌출 꼬리로 전역 폭이 부푼 경우 다각형 몸통 단면에서 최소 파지 현을 찾는다."""
    if footprint_cm is None or len(footprint_cm) < 3:
        return None
    fp = np.asarray(footprint_cm, dtype=np.float32)
    if fp.ndim != 2 or fp.shape[1] < 2:
        return None
    fp = fp[:, :2]
    if not np.all(np.isfinite(fp)):
        return None
    pts = np.asarray(
        [
            fp[i] * (1.0 - t) + fp[(i + 1) % len(fp)] * t
            for i in range(len(fp))
            for t in np.linspace(0.0, 1.0, 24, endpoint=False)
        ],
        dtype=np.float32,
    )
    if len(pts) < 12:
        return None
    mean = pts.mean(axis=0)
    cx_o, cy_o = float(obj.x_cm), float(obj.y_cm)
    major = max(float(obj.width_cm), float(obj.length_cm))
    max_w_allowed = float(open_gap_cm) + float(compress_margin_cm)

    best_score: Optional[Tuple[int, float, float]] = None
    best_res: Optional[Tuple[Tuple[float, float], float, float]] = None
    for deg in range(0, 180, 15):
        rad = math.radians(float(deg))
        nrm = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)
        ax = np.array([-nrm[1], nrm[0]], dtype=np.float32)
        u = (pts - mean) @ ax
        v = (pts - mean) @ nrm
        span_u = float(u.max() - u.min())
        if span_u < 1.5:
            continue
        u_lo = float(u.min())
        for frac in (0.25, 0.375, 0.50, 0.625, 0.75):
            uc = u_lo + frac * span_u
            band = np.abs(u - uc) <= 0.85
            if int(band.sum()) < 4:
                continue
            w_loc = float(v[band].max() - v[band].min())
            if w_loc < 1.2 or w_loc > max_w_allowed:
                continue
            vc = 0.5 * float(v[band].min() + v[band].max())
            xy = mean + uc * ax + vc * nrm
            tx, ty = float(xy[0]), float(xy[1])
            d_obj = math.hypot(tx - cx_o, ty - cy_o)
            if d_obj > max(1.8, 0.42 * major):
                continue
            if not (RADIUS_MIN_CM <= math.hypot(tx, ty) <= RADIUS_MAX_CM):
                continue
            needs_comp = 0 if w_loc <= float(open_gap_cm) - 0.15 else 1
            score = (needs_comp, round(w_loc, 3), round(d_obj, 3))
            if best_score is None or score < best_score:
                best_score = score
                best_res = ((round(tx, 2), round(ty, 2)), round(float(deg % 180), 1), round(w_loc, 2))
    return best_res


def _pick_flat_pouch_edge_pinch(
    obj: DetectedObject,
    footprint_cm: Optional[Sequence[Sequence[float]]],
    open_gap_cm: float,
    cfg: Mapping[str, Any],
) -> Optional[Tuple[Tuple[float, float], float, float]]:
    """`_flat_pouch_edge_candidates`의 최우선 후보 1개(없으면 None)."""
    cands = _flat_pouch_edge_candidates(obj, footprint_cm, open_gap_cm, cfg)
    return cands[0] if cands else None


def _flat_pouch_edge_candidates(
    obj: DetectedObject,
    footprint_cm: Optional[Sequence[Sequence[float]]],
    open_gap_cm: float,
    cfg: Mapping[str, Any],
) -> List[Tuple[Tuple[float, float], float, float]]:
    """넓은 납작 봉지의 모서리 쪽 국소 현(chord)을 집게가 걸쳐 쥘 지점 `((x, y), 닫힘 방향 yaw_deg, 현 길이)` 후보열.

    발자국(없으면 중심·폭·길이·yaw 직사각형)을 15° 간격 닫힘 방향마다 훑어, 축 방향 양 끝 쪽(전체 길이의 6~35%) 띠
    (±band_half_cm) 안 닫힘 방향 폭이 `min_chord_cm` 이상·`open_gap_cm - edge_margin_cm` 이하인 지점을 고른다.
    직사각형 봉지에서는 모서리 대각선 방향 현이 뽑힌다(모서리를 접어 쥐기). 우선순위: 작업 반경 안 → 현이 긴 것
    (봉지를 더 많이 물림) → 로봇 쪽(반경 작은) 지점. yaw 규약은 `_pick_compressible_paper_grasp`와 같다(닫힘 방향 각).
    작업 반경 밖 후보는 버린다. 호출부는 정렬 J5가 관절 한계 안에 있는 첫 후보를 쓴다.
    """
    edge_margin = float(cfg.get("edge_margin_cm", 0.6))
    min_chord = float(cfg.get("min_chord_cm", 2.0))
    band_half = float(cfg.get("band_half_cm", 0.6))
    max_chord = float(open_gap_cm) - edge_margin
    if max_chord <= min_chord:
        return []
    if footprint_cm is not None and len(footprint_cm) >= 3:
        fp = np.asarray(footprint_cm, dtype=np.float64)[:, :2]
    else:
        yaw = math.radians(float(getattr(obj, "grasp_yaw_deg", 0.0)))
        w2, l2 = 0.5 * float(obj.width_cm), 0.5 * float(obj.length_cm)
        u_w = np.array([math.cos(yaw), math.sin(yaw)])
        u_l = np.array([-u_w[1], u_w[0]])
        c = np.array([float(obj.x_cm), float(obj.y_cm)])
        fp = np.stack([c + sw * w2 * u_w + sl * l2 * u_l for sw, sl in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    if not np.all(np.isfinite(fp)):
        return []
    pts = np.asarray(
        [fp[i] * (1.0 - t) + fp[(i + 1) % len(fp)] * t for i in range(len(fp)) for t in np.linspace(0.0, 1.0, 32, endpoint=False)],
        dtype=np.float64,
    )
    mean = pts.mean(axis=0)
    found: List[Tuple[Tuple[float, float], Tuple[Tuple[float, float], float, float]]] = []
    for deg in range(0, 180, 15):
        rad = math.radians(float(deg))
        nrm = np.array([math.cos(rad), math.sin(rad)])  # 닫힘(현) 방향
        ax = np.array([-nrm[1], nrm[0]])
        u = (pts - mean) @ ax
        v = (pts - mean) @ nrm
        u_lo, u_hi = float(u.min()), float(u.max())
        span = u_hi - u_lo
        if span < 2.0 * band_half + 0.5:
            continue
        for frac in (0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.94):
            uc = u_lo + frac * span
            band = np.abs(u - uc) <= band_half
            if int(band.sum()) < 4:
                continue
            chord = float(v[band].max() - v[band].min())
            if chord < min_chord or chord > max_chord:
                continue
            vc = 0.5 * float(v[band].max() + v[band].min())
            xy = mean + uc * ax + vc * nrm
            r = math.hypot(float(xy[0]), float(xy[1]))
            if not (RADIUS_MIN_CM <= r <= RADIUS_MAX_CM):
                continue
            found.append(((-round(chord, 2), round(r, 2)),
                          ((round(float(xy[0]), 2), round(float(xy[1]), 2)), round(float(deg % 180), 1), round(chord, 2))))
    found.sort(key=lambda kc: kc[0])
    return [c for _, c in found]


def _pick_rim_pinch_target(
    obj: DetectedObject,
    footprint_cm: Optional[Sequence[Sequence[float]]] = None,
    rim_hint_xy_cm: Optional[Sequence[float]] = None,
) -> Optional[Tuple[Tuple[float, float], float, float]]:
    """서 있는 컵 또는 플랜지 가장자리 림 집기 좌표 `(rx, ry)`, `yaw_deg`, `pad_z_cm`를 계산한다."""
    cx, cy = float(obj.x_cm), float(obj.y_cm)
    narrow = min(float(obj.width_cm), float(obj.length_cm))
    major = max(float(obj.width_cm), float(obj.length_cm))
    if narrow > DEFAULT_MAX_RIM_CUP_WIDTH_CM or float(obj.height_cm) < 2.5:
        return None
    is_standing = getattr(obj, "posture", "unknown") in ("standing", "upright")
    pad_z = round(
        max(2.2, min(float(obj.height_cm) * 0.72, 5.5)) if is_standing else max(2.2, min(float(obj.height_cm) * 0.50, 3.0)),
        2,
    )

    if rim_hint_xy_cm is not None and len(rim_hint_xy_cm) >= 2:
        hx, hy = float(rim_hint_xy_cm[0]), float(rim_hint_xy_cm[1])
        dist_obj = math.hypot(hx - cx, hy - cy)
        base_r = math.hypot(hx, hy)
        if math.isfinite(hx) and math.isfinite(hy) and 10.0 <= base_r <= 23.0 and 1.0 <= dist_obj <= major * 0.75:
            ux, uy = (hx - cx) / dist_obj, (hy - cy) / dist_obj
            rx, ry = hx - 0.35 * ux, hy - 0.35 * uy
            yaw_deg = math.degrees(math.atan2(ry - cy, rx - cx)) % 180.0
            return (round(rx, 2), round(ry, 2)), round(yaw_deg, 1), pad_z

    pts: Optional[np.ndarray] = None
    if footprint_cm is not None and len(footprint_cm) >= 3:
        arr = np.asarray(footprint_cm, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            pts = arr[:, :2]

    if pts is not None and len(pts) >= 3:
        best_pt: Optional[np.ndarray] = None
        best_score = float("inf")
        for p in pts:
            dx_c, dy_c = float(p[0]) - cx, float(p[1]) - cy
            edge_r = math.hypot(dx_c, dy_c)
            if edge_r < 1.2:
                continue
            ux, uy = dx_c / edge_r, dy_c / edge_r
            rx, ry = float(p[0]) - 0.35 * ux, float(p[1]) - 0.35 * uy
            base_r = math.hypot(rx, ry)
            reach_pen = 0.0 if 10.0 <= base_r <= 23.0 else abs(base_r - 16.5) * 3.0
            score = base_r + reach_pen - (edge_r * 0.6 if not is_standing else 0.0)
            if score < best_score:
                best_score = score
                best_pt = np.array([rx, ry], dtype=float)
        if best_pt is not None:
            rx, ry = float(best_pt[0]), float(best_pt[1])
            yaw_deg = math.degrees(math.atan2(ry - cy, rx - cx)) % 180.0
            return (round(rx, 2), round(ry, 2)), round(yaw_deg, 1), pad_z

    r_base = math.hypot(cx, cy)
    ux, uy = (cx / r_base, cy / r_base) if r_base > 1e-6 else (0.0, 1.0)
    radial_offset = max(1.2, 0.5 * narrow - 0.45)
    rx = round(cx - radial_offset * ux, 2)
    ry = round(cy - radial_offset * uy, 2)
    yaw_deg = math.degrees(math.atan2(ry - cy, rx - cx)) % 180.0
    return (rx, ry), round(yaw_deg, 1), pad_z


def _lying_cup_rim_pitch_hints(material_cfg: Optional[Mapping[str, Any]]) -> tuple[float, ...]:
    """누운 컵 입구 림 파지의 손교시 기울기 후보. 설정 `materials.plastic.lying_cup_rim_taught`(없거나 꺼지면 빈 튜플)."""
    cfg = (material_cfg or {}).get("lying_cup_rim_taught") if material_cfg else None
    if not isinstance(cfg, Mapping):
        cfg = load_json_config("orchestrator.json")["materials"]["plastic"].get("lying_cup_rim_taught") or {}
    if not cfg.get("enabled", False):
        return ()
    base = float(cfg.get("tilt_deg", 30.8))
    return tuple(round(base + float(d), 1) for d in cfg.get("spread_deg", (0, -2, 2, -4, 4, -6, 6)))


def _lying_orientation_first_excludes(
    cup_obs: CupObservation, material_cfg: Optional[Mapping[str, Any]]
) -> frozenset[str]:
    """누운 컵 첫 시도에서 뺄 전략. 접근 각 Δ(0°=입구가 팔 쪽, 180°=바닥이 팔 쪽)로 고른다.

    설정 `materials.plastic.lying_cup_orientation`(mouth_facing_max_deg·bottom_facing_min_deg, 실기 조정 전 추정값).
    Δ를 모르면 빈 집합(기존 순서).
    """
    cfg = (material_cfg or {}).get("lying_cup_orientation") if material_cfg else None
    if not isinstance(cfg, Mapping):
        cfg = load_json_config("orchestrator.json")["materials"]["plastic"].get("lying_cup_orientation") or {}
    if not cfg.get("enabled", True) or cup_obs.approach_delta_deg is None:
        return frozenset()
    delta = float(cup_obs.approach_delta_deg)
    if delta <= float(cfg.get("mouth_facing_max_deg", 40.0)):
        return frozenset({"taper_body_enclose", "lying_bottom_enclose"})
    if delta >= float(cfg.get("bottom_facing_min_deg", 140.0)):
        return frozenset({"taper_body_enclose", "rim_pinch"})
    return frozenset()


def _lying_bottom_cfg(material_cfg: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    """`lying_bottom_enclose` 파라미터. 재질 설정에 있으면 그 값을, 없으면(시험·외부 호출) `orchestrator.json` plastic 값을 쓴다."""
    sub = material_cfg.get("lying_bottom_enclose") if material_cfg else None
    if isinstance(sub, Mapping):
        return sub
    return load_json_config("orchestrator.json")["materials"]["plastic"]["lying_bottom_enclose"]


def _strip_v_range(uv: np.ndarray, u0: float, u1: float) -> Optional[Tuple[float, float]]:
    """다각형(축 좌표 u, 수직 좌표 v)과 띠 `u0 <= u <= u1` 교집합의 v 최소·최대.

    교집합의 v 극값은 띠 안 꼭짓점이나 띠 경계선과 변의 교점에서만 나오므로 표본 없이 정확히 구한다.
    """
    vs: List[float] = []
    n = len(uv)
    for i in range(n):
        ua, va = float(uv[i, 0]), float(uv[i, 1])
        ub, vb = float(uv[(i + 1) % n, 0]), float(uv[(i + 1) % n, 1])
        if u0 <= ua <= u1:
            vs.append(va)
        for cut in (u0, u1):
            if (ua - cut) * (ub - cut) < 0.0:
                vs.append(va + (cut - ua) / (ub - ua) * (vb - va))
    if not vs:
        return None
    return min(vs), max(vs)


def _cup_ends_cm(
    cup_obs: CupObservation, footprint_cm: Optional[Sequence[Sequence[float]]]
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float]]:
    """림 삽입 검사용 실제 컵 형상 `(바닥 끝 xy, 입구 끝 xy, 바닥 끝 반지름, 입구 끝 반지름)`. 끝점·발자국이 없으면 None.

    반지름 = 각 끝에서 축 길이의 10% 띠 안 발자국 최대 폭의 절반(`_analyze_footprint_taper`의 ±10% 띠와 같은 비율,
    끝 꼭짓점 하나로 폭이 0이 되는 잡음 발자국을 피하고 테이퍼 컵에서는 약간 크게 잡는다).
    """
    if cup_obs.bottom_end_xy_cm is None or cup_obs.mouth_end_xy_cm is None or footprint_cm is None or len(footprint_cm) < 3:
        return None
    b = np.asarray(cup_obs.bottom_end_xy_cm, dtype=float)
    m = np.asarray(cup_obs.mouth_end_xy_cm, dtype=float)
    length = float(np.hypot(*(m - b)))
    if length < 1.5:
        return None
    ax = (m - b) / length
    nrm = np.array([-ax[1], ax[0]])
    fp = np.asarray(footprint_cm, dtype=float)[:, :2] - b
    uv = np.stack([fp @ ax, fp @ nrm], axis=1)
    band = 0.1 * length
    rb = _strip_v_range(uv, 0.0, band)
    rm = _strip_v_range(uv, length - band, length)
    if rb is None or rm is None:
        return None
    return (
        (round(float(b[0]), 2), round(float(b[1]), 2)),
        (round(float(m[0]), 2), round(float(m[1]), 2)),
        round(0.5 * (rb[1] - rb[0]), 3),
        round(0.5 * (rm[1] - rm[0]), 3),
    )


def _palm_clear_min_tip_z_cm(radius_cm: float, palm_clear_cm: float, open_deg: float) -> float:
    """수직 하강 시 열린 집게 몸체(손바닥·손가락 뿌리)가 누운 원통 윗면보다 `palm_clear_cm` 이상 위에 있게 하는 최소 손끝 높이(cm).

    원통: 반지름 r, 중심 높이 r(옆으로 누워 바닥에 닿음, 추정), 축 방향으로 무한하다고 보수적으로 둔다.
    몸체 점은 `gripper_geom.npz` body 점(J5 프레임, x = 집게 개방 축, z = 공구 축)이며 손끝 위 높이 = tcp - z.
    """
    r = float(radius_cm)
    tcp_cm = tcp_of(open_deg) * 100.0
    body = body_pts_m(open_deg) * 100.0
    if len(body) == 0:
        return 0.0
    x_abs = np.abs(body[:, 0])
    inside = x_abs < r
    if not np.any(inside):
        return 0.0
    top_z = r + np.sqrt(r * r - x_abs[inside] ** 2)
    above_tip = tcp_cm - body[inside, 2]
    return float(np.max(top_z + float(palm_clear_cm) - above_tip))


def _standing_top_min_pad_z_cm(top_z_cm: float, radius_cm: float, palm_clear_cm: float, open_deg: float) -> float:
    """세운 물체를 위에서 감싸 집을 때 열린 집게 몸체(손바닥·손가락 뿌리)가 물체 윗면보다 `palm_clear_cm` 위에 남는 최소 패드 중심 높이(cm).

    물체 윗면을 반지름 r 원판(높이 `top_z_cm`)으로 보고, 그 위(|x|<r, |y|<r)에 오는 `gripper_geom.npz` body 점 중
    손끝 위 높이가 가장 낮은 점(J6=40도에서 손바닥 3.22cm)이 윗면 + 여유 위에 오도록 손끝 높이를 정한 뒤 패드 오프셋을 더한다(수직 하강 기준).
    """
    r = max(0.1, float(radius_cm))
    tcp_cm = tcp_of(open_deg) * 100.0
    body = body_pts_m(open_deg) * 100.0
    if len(body) == 0:
        return 0.0
    over = (np.abs(body[:, 0]) < r) & (np.abs(body[:, 1]) < r)
    if not np.any(over):
        return 0.0
    above_tip_min = float(np.min(tcp_cm - body[over, 2]))
    tip_min = float(top_z_cm) + float(palm_clear_cm) - above_tip_min
    return tip_min + pad_mid_offset_cm(open_deg)


def _pick_lying_bottom_enclose_target(
    cup_obs: CupObservation,
    footprint_cm: Optional[Sequence[Sequence[float]]],
    open_gap_cm: float,
    cfg: Mapping[str, Any],
    *,
    open_deg: float,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """누운 테이퍼 컵의 좁은 끝(바닥) 근처 단면을 컵 축에 수직으로 감싸 쥐는 목표를 계산한다. 반환: (목표 dict | None, 실패 사유).

    좁은 조건에서만 내는 후보다(한쪽 여유 약 0.08cm). 한쪽 손가락이 먼저 닿으면 적도보다 위에서 컵을 밀어내므로
    "굴러서 가운데로 온다"는 가정은 쓰지 않고, 횡·축 오차를 모두 넣은 여유가 없으면 거절한다.
    - 컵 축: `CupObservation.axis_xy`(테이퍼 분석) 우선, 없으면 발자국 주축(변 표본 PCA)으로 폴백한다.
      끝 위치는 `bottom_xy_cm`(테이퍼 분석의 20% 단면 중심, 실제 끝에서 0.2 x 길이 안쪽)이 아니라 발자국의 축 방향 최소·최대 투영점이다.
    - 국소 폭: 끝에서 `end_margin`부터 `pad_span` 길이 띠와 발자국 교집합의 축 수직 범위(띠 안 최대 폭 = 손가락이 넘어야 할 폭).
      `CupObservation`의 바닥/입구 폭은 20%/80% 단면 띠에서 잰 값(끝 폭보다 넓음)이라 쓰지 않는다.
    - 여유: 한쪽 여유 = (열린 간격 - (국소 폭 + 띠 x sin(축 오차)))/2 >= 횡 오차.
    - 방향: 잡는 끝에서 몸통 쪽 방향과 로봇->목표 방사 방향의 코사인이 `min_axis_outward_cos` 미만이면 거절한다.
      팔은 J2~J4로 방사면 안에서만 기울므로, 몸통이 로봇 쪽이면 손바닥이 윗면을 침범하고, 컵 축이 방사 방향과 어긋나면
      집게 개방 축이 수평에서 기울어 손가락 면이 컵 옆면을 침범한다(한쪽 여유가 약 0.1cm뿐이라서).
    - 양 끝 중 국소 폭이 좁은 끝부터 검사한다(테이퍼 컵에서는 바닥 끝). 목표는 띠 중앙, 단면 범위의 가운데.
    - 패드 높이: 열린 집게 손바닥이 국소 윗면(높이 = 국소 지름)보다 `palm_clear` 위인 가장 낮은 손끝 높이. 이때 손끝이 단면 중심(적도)보다
      `tip_below_equator` 이상 아래가 아니면 평행 패드가 최대 폭에서 닿지 못하므로 거절한다.
    """
    if footprint_cm is None or len(footprint_cm) < 3:
        return None, "발자국 없음(바닥 끝 위치 불명)"
    fp = np.asarray(footprint_cm, dtype=float)
    if fp.ndim != 2 or fp.shape[1] < 2:
        return None, "발자국 형식 오류"
    fp = fp[:, :2]
    ax = np.asarray(cup_obs.axis_xy, dtype=float)
    axis_src = "테이퍼 축"
    if cup_obs.bottom_xy_cm is None or float(np.linalg.norm(ax)) < 0.5:
        edge_pts = np.asarray(
            [fp[i] * (1.0 - t) + fp[(i + 1) % len(fp)] * t for i in range(len(fp)) for t in np.linspace(0.0, 1.0, 16, endpoint=False)]
        )
        _, vecs = np.linalg.eigh(np.cov((edge_pts - edge_pts.mean(axis=0)).T))
        ax = vecs[:, 1]
        axis_src = "발자국 주축"
    ax = ax / float(np.linalg.norm(ax))
    nrm = np.array([-ax[1], ax[0]])
    c0 = fp.mean(axis=0)
    uv = np.stack([(fp - c0) @ ax, (fp - c0) @ nrm], axis=1)
    u_lo, u_hi = float(uv[:, 0].min()), float(uv[:, 0].max())
    end_m = float(cfg["end_margin_cm"])
    span = float(cfg["pad_span_along_axis_cm"])
    if u_hi - u_lo < 2.0 * (end_m + span):
        return None, f"발자국 축 길이 {u_hi - u_lo:.2f}cm가 패드 띠에 비해 짧음"
    lat_err = float(cfg["lateral_error_cm"])
    axis_widen = span * math.sin(math.radians(float(cfg["axis_error_deg"])))
    min_out_cos = float(cfg["min_axis_outward_cos"])
    close_w_in = float(cfg["close_gap_cm"]) / float(load_json_config("orchestrator.json")["close_width_ratio"])

    ends: List[Tuple[float, np.ndarray, np.ndarray, bool]] = []
    for end_u, sgn in ((u_lo, 1.0), (u_hi, -1.0)):
        a, b = end_u + sgn * end_m, end_u + sgn * (end_m + span)
        rng = _strip_v_range(uv, min(a, b), max(a, b))
        if rng is None:
            continue
        v_mid = 0.5 * (rng[0] + rng[1])
        # 테이퍼 축은 바닥 -> 입구 방향이므로 u_lo 끝이 관측상 바닥이다.
        ends.append((rng[1] - rng[0], c0 + 0.5 * (a + b) * ax + v_mid * nrm, c0 + end_u * ax + v_mid * nrm, sgn > 0.0))
    if not ends:
        return None, "끝 단면 없음"
    ends.sort(key=lambda e: e[0])

    fails: List[str] = []
    for w_loc, xy, end_xy, at_lo in ends:
        side_margin = 0.5 * (float(open_gap_cm) - (w_loc + axis_widen))
        if side_margin < lat_err:
            fails.append(f"끝 국소 폭 {w_loc:.2f}cm: 한쪽 여유 {side_margin:.3f}cm < 횡 오차 {lat_err:.2f}cm")
            continue
        r_base = math.hypot(float(xy[0]), float(xy[1]))
        if not (RADIUS_MIN_CM <= r_base <= RADIUS_MAX_CM):
            fails.append(f"목표 반경 {r_base:.1f}cm가 {RADIUS_MIN_CM:.1f}~{RADIUS_MAX_CM:.1f}cm 밖")
            continue
        body_dir = ax if at_lo else -ax  # 잡는 끝에서 컵 몸통 쪽
        out_cos = float(body_dir @ (xy / r_base))
        if out_cos < min_out_cos:
            why = "몸통이 로봇 쪽: 기울인 접근 시 손바닥이 윗면 침범" if out_cos < 0.0 else "컵 축이 방사 방향과 어긋남: 기울인 접근 시 손가락 면이 기울어 옆면 침범"
            fails.append(f"{why}(몸통 cos {out_cos:.2f} < {min_out_cos:.2f})")
            continue
        radius = 0.5 * w_loc
        tip_z = max(0.0, _palm_clear_min_tip_z_cm(radius, float(cfg["palm_clear_cm"]), open_deg))
        tip_max = radius - float(cfg["tip_below_equator_cm"])
        if tip_z > tip_max:
            fails.append(f"손바닥 여유 손끝 {tip_z:.2f}cm > 적도 아래 한계 {tip_max:.2f}cm")
            continue
        yaw_deg = math.degrees(math.atan2(float(nrm[1]), float(nrm[0]))) % 180.0
        return (
            {
                "xy": (round(float(xy[0]), 2), round(float(xy[1]), 2)),
                "end_xy": (round(float(end_xy[0]), 2), round(float(end_xy[1]), 2)),
                "yaw": round(yaw_deg, 1),
                "width": round(w_loc, 2),
                "side_margin": round(side_margin, 3),
                "out_cos": round(out_cos, 2),
                "pad_z": round(tip_z + pad_mid_offset_cm(open_deg), 2),
                "tip_z": round(tip_z, 2),
                "tip_max": round(tip_max, 2),
                "close_w": round(close_w_in, 2),
                "from_end": round(end_m + 0.5 * span, 2),
                "axis_src": axis_src,
                "end_label": ("바닥 끝" if at_lo else "좁은 끝(관측 바닥 반대쪽)") if axis_src == "테이퍼 축" else "좁은 끝",
            },
            "",
        )
    return None, "; ".join(fails)


def _default_pad_z(obj: DetectedObject, material_cfg: Optional[Mapping[str, Any]]) -> float:
    """재질 설정(`orchestrator.json`) 또는 물체 높이 비율에 따라 기본 파지 패드 높이(cm)를 계산한다."""
    if material_cfg and "pad_z" in material_cfg:
        kind, val = material_cfg["pad_z"]
        return float(obj.height_cm) * float(val) if kind == "frac" else float(val)
    return max(1.6, float(obj.height_cm) * 0.55)


def _kind_cup_observation(
    obj: DetectedObject,
    footprint_cm: Sequence[Sequence[float]] | None,
    observed: CupObservation | None,
) -> CupObservation:
    """클래스 자세가 같은 관측의 방향만 쓰고 형상 불신 표시는 보존한다."""
    posture = "upright" if obj.posture in ("standing", "upright") else obj.posture
    if observed is None:
        observed = analyze_cup_observation(obj, footprint_cm)
    if observed.is_cup_like and observed.posture == posture:
        return observed
    return CupObservation(
        is_cup_like=True, posture=posture, shape_untrusted=observed.shape_untrusted, reason=observed.reason,
    )


def select_grasp_strategy(
    obj: DetectedObject,
    *,
    open_gap_cm: float,
    material_cfg: Optional[Mapping[str, Any]] = None,
    profile: str = "conservative",
    default_j5_deg: float = 90.0,
    footprint_cm: Optional[Sequence[Sequence[float]]] = None,
    rim_hint_xy_cm: Optional[Sequence[float]] = None,
    allow_rim_pinch: bool = False,
    allow_reposition: bool = False,
    cup_obs: Optional[CupObservation] = None,
    strategy_override: Optional[Mapping[str, Any]] = None,
    exclude_primitives: Sequence[str] = (),
    edge_pinch_cfg: Optional[Mapping[str, Any]] = None,
) -> Optional[GraspTargetSpec]:
    """물체 기하·자세·외부 VLM 전략을 바탕으로 목표 좌표/파지 폭/J5 후보를 결정한다.

    `edge_pinch_cfg`: 넓은 납작 봉지 모서리 집기 설정(`OrchestratorSettings.flat_pouch_edge_pinch`). None이면
    `configs/orchestrator.json`의 `flat_pouch_edge_pinch`를 읽는다(대시보드·스크립트 호출 호환).

    `exclude_primitives`: 컵 전용 분기(allow_rim_pinch)에서 건너뛸 프리미티브. 계획기가 한 전략의 IK·충돌 계획에 실패했을 때
    같은 컵의 다른 전략(예: rim_pinch -> lying_bottom_enclose)으로 넘어가도록 다시 부르는 용도다.
    `obj.kind`가 있으면 표의 순서로 같은 기하 빌더를 호출한다. 없으면 이전 재질·이름 분기만 탄다.
    """
    excluded = frozenset(exclude_primitives)
    if strategy_override is not None:
        prim = str(strategy_override.get("grasp_primitive", "external_override"))
        raw_xy = strategy_override.get("target_xy_cm") or [obj.x_cm, obj.y_cm]
        tx, ty = float(raw_xy[0]), float(raw_xy[1])
        yaw_deg = float(strategy_override.get("grasp_yaw_deg", getattr(obj, "grasp_yaw_deg", 0.0)))
        pad_z = float(strategy_override.get("pad_z_cm", _default_pad_z(obj, material_cfg)))
        close_w = float(strategy_override.get("close_width_cm", DEFAULT_RIM_CLOSE_WIDTH_CM))
        j5s, n_aligned = _aligned_j5_with_count(tx, ty, yaw_deg, profile=profile, default_j5_deg=default_j5_deg)
        if not j5s:
            return None
        reason = str(strategy_override.get("reason", "외부 전략 오버라이드"))
        return GraspTargetSpec(
            grasp_primitive=prim,
            target_xy_cm=(round(tx, 2), round(ty, 2)),
            pad_z_cm=round(pad_z, 2),
            close_width_cm=round(close_w, 2),
            grasp_yaw_deg=round(yaw_deg, 1),
            j5_candidates=j5s,
            recommended_j5_deg=j5s[0],
            reason=reason,
            n_aligned_j5=n_aligned,
        )

    build = partial(
        _select_grasp_geometry, obj, open_gap_cm=open_gap_cm, material_cfg=material_cfg,
        profile=profile, default_j5_deg=default_j5_deg, footprint_cm=footprint_cm,
        rim_hint_xy_cm=rim_hint_xy_cm, allow_rim_pinch=allow_rim_pinch,
        allow_reposition=allow_reposition, edge_pinch_cfg=edge_pinch_cfg,
    )
    if not getattr(obj, "kind", ""):
        spec = build(cup_obs=cup_obs, excluded=excluded)
        checked = _task1_horizontal_carton_side(obj, spec, open_gap_cm, profile)
        if checked is None and spec is not None and spec.grasp_primitive == "side_enclose":
            return build(cup_obs=cup_obs, excluded=excluded | {"side_enclose"})
        return checked

    row = load_grasp_table().lookup(obj)
    if row is None:
        reason = f"파지표에 없는 종류·자세·재질({obj.kind}/{obj.posture}/{obj.material})"
    else:
        match row.kind:
            case "cup":
                cup_obs = _kind_cup_observation(obj, footprint_cm, cup_obs)
            case "bottle":
                cup_obs = CupObservation(False, obj.posture, reason="병 클래스")
            case "carton" | "snack_bag" | "paper_ball" | "vinyl_bundle":
                cup_obs = None
            case unreachable:
                assert_never(unreachable)
        rules = row.ordered(math.hypot(obj.x_cm, obj.y_cm))
        unavailable = []
        for rule in rules:
            if rule.primitive in excluded:
                continue
            other_primitives = frozenset(other.primitive for other in rules if other != rule)
            spec = build(cup_obs=cup_obs, excluded=excluded | other_primitives, kind_rule=rule)
            spec = _task1_horizontal_carton_side(obj, spec, open_gap_cm, profile)
            if spec is not None and spec.grasp_primitive == rule.primitive:
                return spec
            if rule.primitive != "reposition":
                unavailable.append(rule.primitive)
        reason = f"{row.kind}/{row.posture} 파지 후보 없음"
        if unavailable:
            reason += f" (폭·형상·정렬 또는 허용 조건: {', '.join(unavailable)})"
        if cup_obs is not None and cup_obs.shape_untrusted:
            reason += f" — 컵 형상 불신({cup_obs.reason})"
    # skip은 기존 계획기의 명시적 실패 경로다. 좌표·관절 명령으로 쓰이지 않는다.
    return GraspTargetSpec("skip", (obj.x_cm, obj.y_cm), 0.0, 0.0, obj.grasp_yaw_deg, (), default_j5_deg, reason)


_TASK1_MATERIALS: Final[Mapping[str, str]] = {
    "paper_pack": "paper", "chocopie": "vinyl", "vinyl_bundle": "vinyl",
    "paper_ball": "paper", "yakult": "plastic", "yoplait": "plastic",
}


def is_named_task1_object(obj: DetectedObject) -> bool:
    """명시 이름과 재질이 모두 맞을 때만 Task1 전용 경로를 사용한다."""
    return _TASK1_MATERIALS.get(obj.known_object) == obj.material


def _task1_horizontal_carton_side(
    obj: DetectedObject, spec: GraspTargetSpec | None, open_gap_cm: float, profile: str,
) -> GraspTargetSpec | None:
    """Task1 세운 보라 팩 옆잡기는 수평 벌림축만 쓴다. 실제 사선 투영 폭은 계속 검사한다."""
    if (
        spec is None or spec.grasp_primitive != "side_enclose" or obj.known_object != "paper_pack"
        or not is_named_task1_object(obj) or obj.posture not in ("standing", "upright")
    ):
        return spec
    j5 = 90.0  # J5 실제각 90°에서 닫힘 축의 수직 성분이 0인 생산 FK 규약
    wide = PaperPackPolicy.task1_side_wide_open()
    if wide is not None:  # 넓게 벌린 수평 옆잡기(사용자 지시): 사선 팩도 J5 90° 유지
        open_gap_cm = max(open_gap_cm, wide[1])
    lo, hi = _j5_limits(profile)
    if not lo <= j5 - OFFSETS_DEG[4] <= hi:
        return None
    yaw = (base_angle(*spec.target_xy_cm) - j5) % 180.0
    w, length = sorted((obj.width_cm, obj.length_cm))
    width = PaperPackPolicy.eff_width_cm(w, length, yaw, obj.grasp_yaw_deg)
    # 수평 옆잡기 실측 상한: 넓은 열림 간격(사용자 확인 6.6cm)은 자로 잰 값이 아니다. 2026-12-12 세운 팩 9회 기록에서 수평 유효 폭
    # 5.82·5.95cm는 잡혔고 6.06~6.10cm는 모두 빈손(대각선으로 모서리에 걸림, 추정) → 상한을 넘으면 팩 면에 맞춘 J5로 돌린다.
    h_max = OverhaulConfig.section("paper_pack").get("task1_side_horizontal_max_eff_width_cm")
    limit = open_gap_cm - PaperPackPolicy.side_eff_margin_cm()
    if h_max is not None:
        limit = min(limit, float(h_max))
    if width > limit:
        return _task1_rotated_carton_side(spec)
    # 기존 팩 닫기 폭 범위·유효폭 보정. 복합 피치에서의 실제 폭 검사는 IK 단계에서도 반복한다.
    close = max(PaperPackPolicy.lying_min_close_cm, min(width - 0.3, PaperPackPolicy.lying_max_close_cm))
    return replace(
        spec, grasp_yaw_deg=round(yaw, 2), j5_candidates=(j5,), recommended_j5_deg=j5,
        n_aligned_j5=1, strict_j5=True, close_width_cm=round(close, 2),
        reason=f"세운 보라 팩 수평 옆잡기 (J5 90°, 투영 폭 {width:.2f}cm)",
    )


def _task1_rotated_carton_side(spec: GraspTargetSpec) -> GraspTargetSpec | None:
    """J5 90°(수평 벌림)로 투영 폭이 열림을 넘는 사선 세운 팩: 정렬 쪽으로 돌린 J5 후보를 제한 회전 안에서 허용한다.

    2026-12-11 실기 19:23 Round: 세운 팩(-10.1,19.8)이 사선이라 J5 90° 투영 폭 > 열림-여유로 측면이 막히고 상단은 얕아
    계획 불가(같은 날 Codex 종이팩 검토 P0 #3). 후보는 `PaperPackPolicy.side_j5_candidates`가 이미 폭으로 거른 것이며,
    IK 단계(`ik_pair_solver` 측면 분기)가 FK 닫힘 축의 수직 성분까지 넣은 유효 폭(`fk_side_eff_width_cm`)으로 다시 검사한다.
    회전 상한은 `grasp_tamp_overhaul.paper_pack.task1_side_max_j5_rot_deg`(없거나 0이면 기존처럼 거부).
    """
    max_rot = float(OverhaulConfig.section("paper_pack").get("task1_side_max_j5_rot_deg", 0.0) or 0.0)
    if max_rot <= 0.0:
        return None
    j5s = tuple(j for j in spec.j5_candidates if 0.5 < abs(float(j) - 90.0) <= max_rot + 1e-9)
    if not j5s:
        return None
    return replace(
        spec, j5_candidates=j5s, recommended_j5_deg=j5s[0], n_aligned_j5=len(j5s), strict_j5=True,
        reason=f"세운 보라 팩 사선 옆잡기 (J5 {j5s[0]:.0f}°, 90°에서 {abs(j5s[0] - 90.0):.0f}° 회전, 후보 {len(j5s)}개)",
    )


def _is_wide_horizontal_side(spec: GraspTargetSpec) -> bool:
    """넓은 열림이 켜져 있고 J5 후보가 수평 90° 하나뿐인 옆잡기 사양인지."""
    return (
        PaperPackPolicy.task1_side_wide_open() is not None
        and tuple(round(float(j), 2) for j in spec.j5_candidates) == (90.0,)
    )


def task1_grasp_candidates(
    obj: DetectedObject,
    *,
    open_gap_cm: float,
    material_cfg: Mapping[str, Any],
    profile: str,
    default_j5_deg: float,
    footprint_cm: Sequence[Sequence[float]] | None,
    rim_hint_xy_cm: Sequence[float] | None,
    allow_rim_pinch: bool,
    cup_obs: CupObservation | None,
    edge_pinch_cfg: Mapping[str, Any] | None,
) -> tuple[GraspTargetSpec, ...]:
    """이름이 확인된 Task1 물체용 기하 후보. 검출 좌표·충돌 외곽은 바꾸지 않는다."""
    if not is_named_task1_object(obj):
        return ()
    named = replace(obj, kind="")
    if obj.known_object == "yakult":
        cup_obs = CupObservation(False, obj.posture, reason="Task1 야쿠르트")
    if obj.known_object == "yoplait":
        cup_obs = _kind_cup_observation(named, footprint_cm, cup_obs)
    build = partial(
        select_grasp_strategy, named, open_gap_cm=open_gap_cm, material_cfg=material_cfg,
        profile=profile, default_j5_deg=default_j5_deg, footprint_cm=footprint_cm,
        rim_hint_xy_cm=rim_hint_xy_cm, allow_rim_pinch=allow_rim_pinch, cup_obs=cup_obs,
        edge_pinch_cfg=edge_pinch_cfg,
    )

    candidates: list[GraspTargetSpec] = []
    used: list[str] = []
    for _ in range(2):
        spec = build(exclude_primitives=tuple(used))
        if spec is None or spec.grasp_primitive in (*used, "reposition", "skip"):
            break
        used.append(spec.grasp_primitive)
        if candidates or obj.known_object not in ("paper_pack", "yoplait"):
            candidates.append(spec)
            break
        if PaperPackPolicy.is_lying_pack(named):
            candidates.extend(carton_inner_candidates(named, spec, profile, default_j5_deg))
            candidates.append(spec)
            break
        candidates.append(spec)
        if (
            obj.known_object == "paper_pack" and spec.grasp_primitive == "side_enclose"
            and _is_wide_horizontal_side(spec)
        ):
            # 낮은 패드가 열린 집게-몸체 충돌로 막히는 자리용 예비: 설정된 더 높은 패드, 마지막으로 기존 꼭대기−3cm
            side_cfg = OverhaulConfig.section("paper_pack").get("task1_side_wide_open") or {}
            default_pad = round(max(PaperPackPolicy.standing_side_min_pad_z_cm,
                                    float(obj.height_cm) - PaperPackPolicy.standing_side_height_offset_cm), 2)
            shifts = [float(v) for v in side_cfg.get("low_pad_radial_shift_cm", ())]
            sx, sy = spec.target_xy_cm
            rad = math.hypot(sx, sy)
            low_pads = [spec.pad_z_cm, *[float(v) for v in side_cfg.get("pad_z_fallback_cm", ())]]
            low_pads = [pz for pz in low_pads if pz < default_pad - 1e-6 and pz <= float(obj.height_cm)]
            for i, pz in enumerate(low_pads):
                if i > 0:
                    candidates.append(replace(spec, pad_z_cm=round(pz, 2), reason=f"{spec.reason} (예비 패드 {pz:.1f}cm)"))
                for sh in shifts:  # 낮은 패드에서 손바닥이 몸체로 들어가는 자리: 팔 쪽으로 목표를 당긴다
                    if rad > 1e-6:
                        candidates.append(replace(
                            spec, pad_z_cm=round(pz, 2),
                            target_xy_cm=(round(sx + sx / rad * sh, 2), round(sy + sy / rad * sh, 2)),
                            reason=f"{spec.reason} (패드 {pz:.1f}cm, 팔 쪽 {abs(sh):.1f}cm)"))
            candidates.append(replace(spec, pad_z_cm=default_pad, reason=f"{spec.reason} (예비 패드 {default_pad:.1f}cm)"))
            # 넓은 열림 수평 옆잡기가 몸체 충돌·IK로 막히는 자리용 예비: 보통 열림 + 제한 회전 J5(기존 동작)
            with PaperPackPolicy.suspend_task1_side_wide_open():
                narrow_spec = build(exclude_primitives=tuple(used[:-1]))
            if (
                narrow_spec is not None and narrow_spec.grasp_primitive == "side_enclose"
                and not _is_wide_horizontal_side(narrow_spec)
            ):
                candidates.append(narrow_spec)
                candidates.extend(_rotated_side_pad_fallbacks(obj, narrow_spec))
        elif obj.known_object == "paper_pack" and spec.grasp_primitive == "side_enclose":
            # 회전 J5 옆잡기(수평 유효 폭 상한 초과): 패드 7cm는 정렬 J5에서 '제자리 닫힘' 접촉 J6가 커져 집게 몸체가 팩에
            # 들어간다고 판정되는 자리가 많다 → 더 높은 패드도 후보로 둔다(2026-12-12 6차 실기 팩 yaw 81°: 패드 7cm 0/4,
            # 8cm J5 38°, 9cm J5 38°·51° 계획 통과, 오프라인).
            candidates.extend(_rotated_side_pad_fallbacks(obj, spec))
    return tuple(
        replace(spec, reason=f"Task1 {obj.known_object}: {spec.reason}") for spec in candidates
    )


def _rotated_side_pad_fallbacks(obj: DetectedObject, spec: GraspTargetSpec) -> list[GraspTargetSpec]:
    """회전 J5 옆잡기의 더 높은 예비 패드 후보(`paper_pack.task1_side_wide_open.pad_z_fallback_cm` + 꼭대기 − 3cm)."""
    side_cfg = OverhaulConfig.section("paper_pack").get("task1_side_wide_open") or {}
    default_pad = round(max(PaperPackPolicy.standing_side_min_pad_z_cm,
                            float(obj.height_cm) - PaperPackPolicy.standing_side_height_offset_cm), 2)
    pads = [float(v) for v in side_cfg.get("pad_z_fallback_cm", ())] + [default_pad]
    out: list[GraspTargetSpec] = []
    for pz in pads:
        if pz > float(spec.pad_z_cm) + 1e-6 and pz <= float(obj.height_cm) and all(abs(c.pad_z_cm - pz) > 1e-6 for c in out):
            out.append(replace(spec, pad_z_cm=round(pz, 2), reason=f"{spec.reason} (예비 패드 {pz:.1f}cm)"))
    return out


def task1_taught_carton_spec(
    obj: DetectedObject, base: GraspTargetSpec, *, profile: str, default_j5_deg: float, upper: bool = False,
) -> GraspTargetSpec | None:
    """저장 손교시의 패드 위치와 피치만 일반화한다. 관절각 재사용과 접촉 완화는 하지 않는다."""
    if obj.known_object != "paper_pack" or not is_named_task1_object(obj) or base.cuboid_dims_cm is None:
        return None
    cx, cy = obj.x_cm, obj.y_cm
    w, length, _ = base.cuboid_dims_cm
    radius = math.hypot(cx, cy)
    if radius < 1e-6:
        return None
    ux, uy = cx / radius, cy / radius
    theta = math.radians(obj.grasp_yaw_deg)
    sx, sy = math.cos(theta), math.sin(theta)
    lx, ly = -sy, sx
    if obj.posture in ("standing", "upright"):
        # 023958: 추정 팩 앞면에 기대는 패드 z=3.90cm, 피치 43.93°. 수평 오프셋은 방사-앞면 교점.
        to_short = w / (2 * max(1e-6, abs(ux * sx + uy * sy)))
        to_long = length / (2 * max(1e-6, abs(ux * lx + uy * ly)))
        toward = min(to_short, to_long)
        xy = (round(cx - ux * toward, 2), round(cy - uy * toward, 2))
        axis = obj.grasp_yaw_deg if to_long <= to_short else obj.grasp_yaw_deg + 90
        # 세 번째 화면 시범은 팩 상단 약 2cm 아래, 피치 약 63°. 손교시 원각은 사용하지 않는다.
        z = obj.height_cm - 2.0 if upper else 3.90
        pitches = (63.0, 60.0, 55.0, 50.0, 45.0, 65.0) if upper else (44.0, 42.0, 46.0)
        direction = (ux, uy)
        primitive = "side_enclose"
        close_width = w if to_long <= to_short else length
    elif obj.posture == "lying" and not upper:
        # 023821: 집기점의 장축 성분은 중심보다 안쪽 2.62cm. 바닥 −0.52cm 보정분만큼 목표 z를 올린다.
        sense = -1.0 if lx * ux + ly * uy > 0 else 1.0
        shift = min(2.62, length / 3)
        xy = (round(cx + sense * shift * lx, 2), round(cy + sense * shift * ly, 2))
        axis = obj.grasp_yaw_deg
        z = 1.86 + float(load_safety_config()["pad_floor_cm"]) - (-0.52)  # 손교시 패드 및 FK 재현 최저점
        pitches = (28.5, 26.5, 30.5)
        direction = None
        primitive = "center_enclose"
        close_width = base.close_width_cm
    else:
        return None
    if direction is not None:
        lo, hi = _j5_limits(profile)
        if not lo <= 90.0 - OFFSETS_DEG[4] <= hi:
            return None
        j5s, count = (90.0,), 1
    else:
        j5s, count = _aligned_j5_with_count(
            *xy, axis, profile=profile, default_j5_deg=default_j5_deg, strict=True,
        )
        if not count:
            return None
    return replace(
        base, grasp_primitive=primitive, target_xy_cm=xy, pad_z_cm=z, close_width_cm=close_width,
        grasp_yaw_deg=axis % 180.0, j5_candidates=j5s[:count], recommended_j5_deg=j5s[0],
        n_aligned_j5=count, strict_j5=True, insertion_dir_xy=direction,
        top_clear_xy_cm=(cx, cy), top_clear_min_z_cm=None, check_descent_droop=True,
        task1_pitch_hints_deg=pitches, reason=f"Task1 보라 팩 손교시 후보 ({pitches[0]:.1f}°)",
    )


def carton_inner_candidates(
    obj: DetectedObject, spec: GraspTargetSpec, profile: str, default_j5_deg: float,
) -> tuple[GraspTargetSpec, ...]:
    """누운 팩의 안쪽 끝 파지. 경계 C 탐색의 패드 2.5cm·중심 이격 4.32cm를 규격에 비례시킨다."""
    if spec.cuboid_dims_cm is None:
        return ()
    x, y = obj.x_cm, obj.y_cm
    angle = math.radians(obj.grasp_yaw_deg - 90.0)
    ux, uy = math.cos(angle), math.sin(angle)
    if x * ux + y * uy > 0.0:
        ux, uy = -ux, -uy
    out: list[GraspTargetSpec] = []
    for fraction in (0.36, 0.25):
        offset = fraction * max(obj.length_cm, obj.width_cm)
        xy = (round(x + ux * offset, 2), round(y + uy * offset, 2))
        j5s, n = _aligned_j5_with_count(
            *xy, spec.grasp_yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=True,
        )
        if not n:
            continue
        out.append(replace(
            spec, target_xy_cm=xy, top_clear_xy_cm=(x, y), prefer_vertical=True,
            pad_z_cm=round(obj.height_cm * (2.5 / 3.5), 2), j5_candidates=j5s[:n],
            n_aligned_j5=n, recommended_j5_deg=j5s[0], reason=f"누운 팩 안쪽 끝({offset:.2f}cm) 단축 파지",
        ))
    return tuple(out)


def _select_grasp_geometry(
    obj: DetectedObject,
    *,
    open_gap_cm: float,
    material_cfg: Mapping[str, Any] | None,
    profile: str,
    default_j5_deg: float,
    footprint_cm: Sequence[Sequence[float]] | None,
    rim_hint_xy_cm: Sequence[float] | None,
    allow_rim_pinch: bool,
    allow_reposition: bool,
    edge_pinch_cfg: Mapping[str, Any] | None,
    cup_obs: CupObservation | None,
    excluded: frozenset[str],
    kind_rule: GraspRule | None = None,
) -> GraspTargetSpec | None:
    """선택된 후보를 검출 치수로 구체화한다. 표가 없으면 기존 우선순위를 적용한다."""
    if cup_obs is None and str(obj.material).lower().strip() == "plastic":
        cup_obs = analyze_cup_observation(obj, footprint_cm)

    cfg_close_w = material_cfg.get("close_width_cm") if material_cfg else None
    narrow = min(float(obj.width_cm), float(obj.length_cm))
    major = max(float(obj.width_cm), float(obj.length_cm))
    aspect = major / max(narrow, 0.1)

    def _reposition_spec(why: str) -> Optional[GraspTargetSpec]:
        """직접 파지가 불가능한 컵에 대해 1회 사전 재배치(밀기) 전략을 생성한다."""
        if not allow_reposition:
            return None
        yaw_deg = float(getattr(obj, "grasp_yaw_deg", 0.0))
        j5s, n_aligned = _aligned_j5_with_count(obj.x_cm, obj.y_cm, yaw_deg, profile=profile, default_j5_deg=default_j5_deg)
        if not j5s:
            return None
        pad_z = round(max(2.3, min(float(obj.height_cm) * 0.45, 3.2)), 2)
        close_w = 1.0
        if kind_rule is not None:
            pad_z = kind_rule.pad_height.resolve(height_cm=obj.height_cm, width_cm=narrow, geometry_cm=pad_z)
            close_w = kind_rule.close_width.resolve(height_cm=obj.height_cm, width_cm=narrow, geometry_cm=close_w)
        return GraspTargetSpec(
            grasp_primitive="reposition",
            target_xy_cm=(round(float(obj.x_cm), 2), round(float(obj.y_cm), 2)),
            pad_z_cm=pad_z,
            close_width_cm=close_w,
            grasp_yaw_deg=round(yaw_deg, 1),
            j5_candidates=j5s,
            recommended_j5_deg=j5s[0],
            reason=why,
            n_aligned_j5=n_aligned,
            cup_posture=cup_obs.posture if cup_obs else "unknown",
        )

    if kind_rule is not None and kind_rule.primitive == "reposition":
        return _reposition_spec(f"{obj.kind}/{obj.posture} 직접 파지 불가 → 재배치 후 재관측")
    if kind_rule is not None and obj.kind == "cup" and cup_obs is not None and cup_obs.shape_untrusted:
        return None

    def cup_measurements(
        pad_z: float, close_w: float, *, hint: bool = False,
    ) -> tuple[float, float]:
        """림 힌트용 높이 규칙이 지정되면 일반 림 높이보다 우선한다."""
        if kind_rule is None:
            return pad_z, close_w
        pad_rule = (kind_rule.hint_pad_height if hint else None) or kind_rule.pad_height
        return (
            pad_rule.resolve(height_cm=obj.height_cm, width_cm=narrow, geometry_cm=pad_z),
            kind_rule.close_width.resolve(height_cm=obj.height_cm, width_cm=narrow, geometry_cm=close_w),
        )

    cup_strict = kind_rule is None or kind_rule.j5 in ("strict", "exact")
    # 뒤집힌 컵(막힌 바닥·빨간 원 위): 바닥 플랜지(~6.1cm)가 아닌 상단 좁은 원통 몸통(z>=3.4cm, ~4.75cm)을 대칭 파지한다.
    if CupFallbackGuardPolicy.should_abort_excluded_inverted(cup_obs, excluded):
        return None
    if cup_obs is not None and cup_obs.is_cup_like and cup_obs.posture == "inverted":
        max_inv_w = float(open_gap_cm) - 2.0 * MIN_BODY_SIDE_CLEARANCE_CM - BODY_POSE_ERROR_CM
        upper_w = (
            float(cup_obs.bottom_width_cm)
            if (cup_obs.bottom_width_cm and 3.5 <= float(cup_obs.bottom_width_cm) <= INVERTED_UPPER_BODY_MAX_CM)
            else min(narrow, min(INVERTED_UPPER_BODY_MAX_CM, max(4.4, narrow * INVERTED_UPPER_BODY_RATIO)))
        )
        if narrow <= INVERTED_MAX_FLANGE_WIDTH_CM and upper_w <= max_inv_w:
            tx, ty = (
                (float(cup_obs.bottom_xy_cm[0]), float(cup_obs.bottom_xy_cm[1]))
                if cup_obs.bottom_xy_cm is not None
                else (float(obj.x_cm), float(obj.y_cm))
            )
            yaw_deg = float(getattr(obj, "grasp_yaw_deg", 0.0))
            is_elong = aspect >= 1.25
            j5s, n_aligned = _aligned_j5_with_count(
                tx, ty, yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=is_elong
            )
            if not is_elong:
                j5_lo, j5_hi = _j5_limits(profile)
                def_servo = float(default_j5_deg) - float(OFFSETS_DEG[4])
                if j5_lo <= def_servo <= j5_hi:
                    j5s = (round(float(default_j5_deg), 2),) + tuple(d for d in j5s if abs(d - float(default_j5_deg)) > 0.5)
                    n_aligned = max(1, n_aligned)
            if not j5s:
                return _reposition_spec(f"뒤집힌 컵 정렬 J5 한계 밖(yaw={yaw_deg:.1f}°)") if allow_reposition else None
            eff_yaw = round((base_angle(tx, ty) - float(j5s[0])) % 180.0, 1) if abs(float(j5s[0]) - float(default_j5_deg)) <= 0.5 else round(yaw_deg, 1)
            pad_z = round(max(INVERTED_PAD_Z_MIN_CM, min(float(obj.height_cm) * 0.65, 4.3)), 2)
            close_w = round(max(2.6, min(upper_w, float(open_gap_cm) - 0.35)), 2)
            pad_z, close_w = cup_measurements(pad_z, close_w)
            return GraspTargetSpec(
                grasp_primitive="inverted_body_enclose",
                target_xy_cm=(round(tx, 2), round(ty, 2)),
                pad_z_cm=pad_z,
                close_width_cm=close_w,
                grasp_yaw_deg=eff_yaw,
                j5_candidates=j5s,
                recommended_j5_deg=j5s[0],
                reason=f"뒤집힌 컵 상단 원통 대칭 파지 (몸통~{upper_w:.1f}cm, pad_z={pad_z:.1f}cm)",
                n_aligned_j5=n_aligned,
                strict_j5=is_elong,
                bottom_xy_cm=(round(tx, 2), round(ty, 2)),
                requires_test_lift=True,
                cup_posture="inverted",
            )
        if allow_reposition:
            return _reposition_spec(f"뒤집힌 컵 상단 폭 초과({upper_w:.2f}>{max_inv_w:.2f}cm)")
        return None

    # 컵형 플라스틱(정립/누운 요플레 등)은 allow_rim_pinch 활성 시 generic center_enclose가
    # 짧은 변(narrow<=5.47cm)만으로 가로채지 않도록 컵 전용 전략(테이퍼/직선림/검증림/재배치)을 먼저 평가한다.
    if allow_rim_pinch and cup_obs is not None and cup_obs.is_cup_like:
        # 0) 색종이 조각이 붙어 형상을 믿을 수 없는 컵(live_detector 형상 불신 표시)은 정밀 전략(테이퍼 몸통·림·바닥 끝 감싸기)을
        #    내지 않는다. 재배치가 허용되면 밀어서 색종이에서 떼고 다시 관측하고, 아니면 계획 실패로 넘긴다.
        if cup_obs.shape_untrusted:
            return _reposition_spec(f"컵 형상 불신({cup_obs.reason}) → 재배치 필요")
        if getattr(cup_obs, "axis_only", False):
            # 축만 확실한 누운 규격 컵: 입구·바닥 방향이 필요한 림·바닥 끝 전략은 빼고 몸통 감싸기만 본다.
            excluded = frozenset(excluded) | {"rim_pinch", "lying_bottom_enclose"}
        # 0b) 팔 기준 누운 방향별 우선순위(2026-12-11 사용자 규칙): 입구가 팔 쪽이면 아래쪽 림부터, 바닥(빨간 원)이 팔 쪽이면
        #     바닥 끝 감싸기부터 시도한다. 옆으로 누웠으면 기존대로 몸통(수직 하강)부터. 첫 시도가 안 되면 아래 기존 순서로 넘어간다.
        if cup_obs.posture == "lying":
            first_skip = _lying_orientation_first_excludes(cup_obs, material_cfg)
            if first_skip - excluded:
                first = _select_grasp_geometry(
                    obj, open_gap_cm=open_gap_cm, material_cfg=material_cfg, profile=profile,
                    default_j5_deg=default_j5_deg, footprint_cm=footprint_cm, rim_hint_xy_cm=rim_hint_xy_cm,
                    allow_rim_pinch=allow_rim_pinch, allow_reposition=False, edge_pinch_cfg=edge_pinch_cfg,
                    cup_obs=cup_obs, excluded=excluded | first_skip, kind_rule=kind_rule,
                )
                if first is not None and first.grasp_primitive not in ("reposition", "skip"):
                    return first
        # 1) 누운 컵은 대칭축 보정 + 40% 허리 몸통 파지(taper_body_enclose)를 우선 시도한다.
        if cup_obs.posture == "lying" and "taper_body_enclose" not in excluded:
            taper = _pick_taper_body_target(
                obj,
                footprint_cm=footprint_cm,
                open_gap_cm=open_gap_cm,
                bottom_xy_cm=cup_obs.bottom_xy_cm,
            )
            if taper is not None:
                (tx, ty), yaw_cross, grasp_w, pad_z, close_w = taper
                body_note = ""
                if getattr(cup_obs, "known_body", False):
                    # 2026-12-11 사용자 지시·측정: 규격 요플레는 곧은 원기둥이라 몸통 정가운데를 축과 직각으로 잡는다.
                    # 윤곽 기반 허리 40% 지점은 실기 2회 모두 맞춤 중심에서 약 0.5cm 어긋났다(색종이 측정상 비전 직각 오차는 ≤0.4cm).
                    ax, ay = cup_obs.axis_xy
                    tx, ty = round(float(obj.x_cm), 2), round(float(obj.y_cm), 2)
                    yaw_cross = round((math.degrees(math.atan2(ay, ax)) + 90.0) % 180.0, 1)
                    body_note = ", 규격 몸통 정가운데"
                    shift = float((load_json_config("orchestrator.json").get("lying_body_enclose_min_tilt") or {})
                                  .get("bottom_shift_cm", 0.0))
                    if shift > 0.0 and not getattr(cup_obs, "axis_only", False):
                        # 2026-12-11 사용자 관찰: 옆으로 누운 요플레는 가운데를 잡으면 손가락이 입구 뚜껑 판(6x6cm, 몸통보다
                        # 사방 0.75cm 큼)에 걸려 판을 밀고 컵이 움직였다. 입구 방향을 알면 바닥 쪽으로 옮겨 잡는다(축 직각 유지).
                        tx, ty = round(tx - shift * ax, 2), round(ty - shift * ay, 2)
                        body_note = f", 규격 몸통 바닥 쪽 {shift:.1f}cm(뚜껑 판 회피)"
                    deep = dict((load_json_config("orchestrator.json").get("lying_body_enclose_min_tilt") or {})
                                .get("reproduce_deep_middle") or {})
                    if deep.get("enabled", False):
                        # 깊은 가운데 파지 재현: 손끝을 몸통 중심에서 방사 방향으로 past_cm 더 보내 컵이 손가락 안쪽 깊이 들게 한다.
                        rr = max(math.hypot(tx, ty), 1e-6)
                        past = float(deep.get("past_cm", 0.0))
                        tx, ty = round(tx + past * tx / rr, 2), round(ty + past * ty / rr, 2)
                        body_note = f", 규격 몸통 가운데 깊게(방사 +{past:.1f}cm)"
                j5s, n_aligned = _aligned_j5_with_count(
                    tx, ty, yaw_cross, profile=profile, default_j5_deg=default_j5_deg, strict=cup_strict
                )
                if j5s:
                    pad_z, close_w = cup_measurements(pad_z, close_w)
                    if "깊게" in body_note:
                        pad_z = float(deep.get("pad_z_cm", pad_z))  # 깊게: 낮은 패드부터 시작(계획기가 닿는 곳까지 올림)
                    return GraspTargetSpec(
                        grasp_primitive="taper_body_enclose",
                        target_xy_cm=(tx, ty),
                        pad_z_cm=pad_z,
                        close_width_cm=close_w,
                        grasp_yaw_deg=yaw_cross,
                        j5_candidates=j5s,
                        recommended_j5_deg=j5s[0],
                        reason=f"여유 검증 테이퍼 몸통 파지 (폭 {grasp_w:.2f}cm, pad_z={pad_z:.2f}, J5={j5s[0]:.0f}°{body_note})",
                        n_aligned_j5=n_aligned,
                        strict_j5=cup_strict,
                        mouth_xy_cm=cup_obs.mouth_xy_cm,
                        bottom_xy_cm=cup_obs.bottom_xy_cm,
                        requires_test_lift=True,
                        cup_posture="lying",
                    )

        # 2) 명시적 림 힌트(MoGe-2 등): 입구 좌표 근처(<=4.5cm)만 허용
        if (
            rim_hint_xy_cm is not None
            and len(rim_hint_xy_cm) >= 2
            and "rim_pinch" not in excluded
            and CupGraspPriorityPolicy.rim_hint_allowed(cup_obs, rim_hint_xy_cm)
        ):
            hx, hy = float(rim_hint_xy_cm[0]), float(rim_hint_xy_cm[1])
            mouth_ok =cup_obs.mouth_xy_cm is None or math.hypot(hx - cup_obs.mouth_xy_cm[0], hy - cup_obs.mouth_xy_cm[1]) <= 4.5
            if mouth_ok:
                rim_h = _pick_rim_pinch_target(obj, footprint_cm=footprint_cm, rim_hint_xy_cm=rim_hint_xy_cm)
                if rim_h is not None:
                    (rx, ry), yaw_deg, pad_z = rim_h
                    j5s, n_aligned = _aligned_j5_with_count(rx, ry, yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=cup_strict)
                    strict_used = cup_strict
                    if not j5s:
                        j5s, n_aligned = _aligned_j5_with_count(rx, ry, yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=False)
                        strict_used = False
                    if j5s:
                        pad_z, close_w = cup_measurements(pad_z, DEFAULT_RIM_CLOSE_WIDTH_CM, hint=True)
                        return GraspTargetSpec(
                            grasp_primitive="rim_pinch",
                            target_xy_cm=(rx, ry),
                            pad_z_cm=pad_z,
                            close_width_cm=close_w,
                            grasp_yaw_deg=yaw_deg,
                            j5_candidates=j5s,
                            recommended_j5_deg=j5s[0],
                            reason=f"림 힌트 파지 ({rx:.1f},{ry:.1f})cm J5={j5s[0]:.0f}°",
                            n_aligned_j5=n_aligned,
                            strict_j5=bool(strict_used and n_aligned > 0),
                            mouth_xy_cm=cup_obs.mouth_xy_cm,
                            bottom_xy_cm=cup_obs.bottom_xy_cm,
                            requires_wrist_check=(cup_obs.posture == "lying"),
                            requires_test_lift=True,
                            cup_posture=cup_obs.posture,
                        )

        # 3) 정립 컵(입구 위): 6.8cm 플랜지 통째 파지 대신 직선 변 중간 안팎 림 핀치
        if cup_obs.posture == "upright":
            up_rim = _pick_upright_straight_rim_target(obj, footprint_cm=footprint_cm) if "rim_pinch" not in excluded else None
            if up_rim is not None:
                (rx, ry), yaw_deg, pad_z = up_rim
                j5s, n_aligned = _aligned_j5_with_count(rx, ry, yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=cup_strict)
                if j5s:
                    pad_z, close_w = cup_measurements(pad_z, DEFAULT_RIM_CLOSE_WIDTH_CM)
                    return GraspTargetSpec(
                        grasp_primitive="rim_pinch",
                        target_xy_cm=(rx, ry),
                        pad_z_cm=pad_z,
                        close_width_cm=close_w,
                        grasp_yaw_deg=yaw_deg,
                        j5_candidates=j5s,
                        recommended_j5_deg=j5s[0],
                        reason=f"정립 컵 직선 림 안팎 파지 ({rx:.1f},{ry:.1f})cm J5={j5s[0]:.0f}°",
                        n_aligned_j5=n_aligned,
                        strict_j5=cup_strict,
                        mouth_xy_cm=cup_obs.mouth_xy_cm,
                        requires_test_lift=True,
                        cup_posture="upright",
                    )
            return _reposition_spec("정립 컵 직선 림 IK 범위 밖")

        # 4) 누운 컵(몸통 여유 부족 시): 개구부가 접근 쪽을 향하면 검증된 상부 림(4a),
        #    아니면(또는 림 제외 시) 좁은 조건의 바닥 끝 단면 감싸기(4b), 둘 다 안 되면 재배치(허용 시 1회 밀고 재관측).
        #    림을 먼저 두는 이유: 림 핀치는 축 방향으로 ±2.5cm 안에 벽만 들어오면 되지만, 바닥 끝 감싸기는 한쪽 여유가
        #    약 0.08cm라 검출 위치·J5 오차에 훨씬 민감하다(아스트라 자문 2026-12-08, 실기 미검증, 추정).
        if cup_obs.posture == "lying":
            verified_rim = _pick_verified_lying_rim_target(obj, cup_obs) if "rim_pinch" not in excluded else None
            rim_hints = _lying_cup_rim_pitch_hints(material_cfg)
            if verified_rim is not None:
                (rx, ry), yaw_deg, pad_z, in_dir = verified_rim
                j5s, n_aligned = _aligned_j5_with_count(rx, ry, yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=cup_strict)
                if j5s:
                    pad_z, close_w = cup_measurements(pad_z, DEFAULT_RIM_CLOSE_WIDTH_CM)
                    return GraspTargetSpec(
                        grasp_primitive="rim_pinch",
                        target_xy_cm=(rx, ry),
                        pad_z_cm=pad_z,
                        close_width_cm=close_w,
                        grasp_yaw_deg=yaw_deg,
                        j5_candidates=j5s,
                        recommended_j5_deg=j5s[0],
                        reason=f"검증된 누운 컵 개구부 림 파지 (Δ={cup_obs.approach_delta_deg}°, ({rx:.1f},{ry:.1f})cm)"
                        + (f", 손교시 기울기 {rim_hints[0]:.1f}°" if rim_hints else ""),
                        task1_pitch_hints_deg=rim_hints,
                        n_aligned_j5=n_aligned,
                        strict_j5=cup_strict,
                        insertion_dir_xy=in_dir,
                        mouth_xy_cm=cup_obs.mouth_xy_cm,
                        bottom_xy_cm=cup_obs.bottom_xy_cm,
                        requires_wrist_check=True,
                        requires_test_lift=True,
                        cup_posture="lying",
                        cup_ends_cm=_cup_ends_cm(cup_obs, footprint_cm),
                    )

            why_lb = "제외됨"
            if "lying_bottom_enclose" not in excluded:
                lb_cfg = _lying_bottom_cfg(material_cfg)
                bottom, why_lb = _pick_lying_bottom_enclose_target(
                    cup_obs, footprint_cm, open_gap_cm, lb_cfg, open_deg=gripper_open_deg(profile=profile)
                )
                if bottom is not None:
                    bx, by = bottom["xy"]
                    j5s, n_aligned = _aligned_j5_with_count(
                        bx, by, bottom["yaw"], profile=profile, default_j5_deg=default_j5_deg, strict=True
                    )
                    # 폭 여유가 좁아 strict의 ±8°/±15° 미세 편차 후보도 쓰지 않는다(편차 θ면 유효 폭 ≈ 폭 + 패드 띠×sinθ).
                    if kind_rule is None or kind_rule.j5 == "exact":
                        j5s = j5s[:n_aligned]
                    if j5s:
                        pad_z, close_w = cup_measurements(bottom["pad_z"], bottom["close_w"])
                        return GraspTargetSpec(
                            grasp_primitive="lying_bottom_enclose",
                            target_xy_cm=(bx, by),
                            pad_z_cm=pad_z,
                            close_width_cm=close_w,
                            grasp_yaw_deg=bottom["yaw"],
                            j5_candidates=j5s,
                            recommended_j5_deg=j5s[0],
                            reason=(
                                f"누운 컵 {bottom['end_label']} 단면 감싸기({bottom['axis_src']}, 끝에서 {bottom['from_end']:.2f}cm, "
                                f"국소 폭 {bottom['width']:.2f}cm 한쪽 여유 {bottom['side_margin']:.3f}cm, 몸통 cos {bottom['out_cos']:.2f}, pad_z={bottom['pad_z']:.2f}cm, "
                                f"손끝 {bottom['tip_z']:.2f}<={bottom['tip_max']:.2f}cm, J5={j5s[0]:.0f}°)"
                            ),
                            n_aligned_j5=n_aligned,
                            strict_j5=True,
                            mouth_xy_cm=cup_obs.mouth_xy_cm,
                            bottom_xy_cm=bottom["end_xy"],
                            requires_test_lift=True,
                            cup_posture="lying",
                        )
                    why_lb = f"정렬 J5 한계 밖(yaw={bottom['yaw']:.1f}°)"

            # 입구 근거 없는 맹목적 최근접점 림 폴백은 컵형 플라스틱에서 금지한다.
            return _reposition_spec(f"누운 컵 직접 파지 불가({cup_obs.reason}; 바닥 끝 감싸기: {why_lb}) → 재배치 필요")

        # 5) unknown 자세: 맹목적 림 폴백 금지
        return _reposition_spec(f"컵 자세 불명({cup_obs.reason}) → 재배치 필요")

    # 넓은 납작 봉지(자세 flat_pouch, 과자봉지 등): 짧은 변이 열린 집게 간격보다 넓으면 중앙 파지 시 손가락이 봉지 윗면에
    # 내려앉으므로, 모서리 국소 현(<= 열린 간격 - 여유)을 걸쳐 집는다(edge_pinch). 닫힘 방향이 현에 정렬된 J5만 쓴다
    # (strict, ±8°/±15° 미세 편차도 제외): 정렬되지 않은 J5로 닫으면 실제 닫힘 방향 폭이 열린 간격을 넘는다.
    # 정렬 J5가 관절 한계 밖이면 다음 현 후보, 모두 안 되면 아래 기존 분기(비닐 중앙 파지·종이 재배치)로 넘어간다.
    edge_cfg = dict(
        edge_pinch_cfg if edge_pinch_cfg is not None else (load_json_config("orchestrator.json").get("flat_pouch_edge_pinch") or {})
    )
    # Task1 규격 물체가 중앙 파지 지정(`task_spec.json task1_known_objects.<이름>.grasp == "center"`)이면 모서리 집기를 건너뛴다.
    known_name = str(getattr(obj, "known_object", "") or "")
    known_center = kind_rule is None and bool(known_name) and (
        ((load_task_spec().get("task1_known_objects") or {}).get(known_name) or {}).get("grasp") == "center"
    )
    if (
        edge_cfg.get("enabled", False)
        and not known_center
        and (kind_rule is None or kind_rule.primitive == "edge_pinch")
        and "edge_pinch" not in excluded
        and (kind_rule is not None or str(getattr(obj, "posture", "")) == "flat_pouch")
        and str(obj.material).lower().strip() in tuple(edge_cfg.get("materials") or ())
        and narrow > float(open_gap_cm)
    ):
        for (ex, ey), e_yaw, chord in _flat_pouch_edge_candidates(obj, footprint_cm, open_gap_cm, edge_cfg):
            j5s, n_aligned = _aligned_j5_with_count(
                ex, ey, e_yaw, profile=profile, default_j5_deg=default_j5_deg, strict=True
            )
            if kind_rule is None or kind_rule.j5 == "exact":
                j5s = j5s[:n_aligned]
            if not j5s:
                continue
            pad_z = min(_default_pad_z(obj, material_cfg), float(edge_cfg.get("max_pad_z_cm", 1.2)))
            close_w = float(edge_cfg.get("close_width_cm", 1.4))
            if kind_rule is not None:
                pad_z = kind_rule.pad_height.resolve(height_cm=obj.height_cm, width_cm=chord, geometry_cm=pad_z)
                close_w = kind_rule.close_width.resolve(height_cm=obj.height_cm, width_cm=chord, geometry_cm=close_w)
            return GraspTargetSpec(
                grasp_primitive="edge_pinch",
                target_xy_cm=(ex, ey),
                pad_z_cm=round(pad_z, 2),
                close_width_cm=round(close_w, 2),
                grasp_yaw_deg=round(float(e_yaw), 1),
                j5_candidates=j5s,
                recommended_j5_deg=j5s[0],
                reason=(f"납작 봉지 모서리 집기 (짧은 변 {narrow:.1f}>{open_gap_cm:.2f}cm, 모서리 현 {chord:.1f}cm, "
                        f"({ex:.1f},{ey:.1f}) 정렬 J5={j5s[0]:.0f}°)"),
                n_aligned_j5=n_aligned,
                strict_j5=True,
            )

    # 보라 종이팩(paper_pack, 3.5×5.0×12.0cm) 전용 OOP 정책:
    # - 누운 상태: ±15° 모서리 충돌·구긴종이 과압착(2.4cm)·부유 상향을 금지하고 강체 짧은 변 정렬 파지
    # - 서 있는 상태: 1순위 수직 상단 파지(center_enclose) → 불가/얕음 시 2순위 측면 수평 파지(side_enclose)
    if PaperPackPolicy.is_lying_pack(obj) and (kind_rule is not None or cfg_close_w is None):
        pack_lying = PaperPackPolicy.build_lying_spec(
            obj,
            open_gap_cm=open_gap_cm,
            profile=profile,
            default_j5_deg=default_j5_deg,
            aligned_j5_fn=_aligned_j5_with_count,
            spec_cls=GraspTargetSpec,
            rule=kind_rule,
        )
        if pack_lying is not None or kind_rule is not None:
            return pack_lying
    if kind_rule is not None and PaperPackPolicy.is_standing_pack(obj):
        if kind_rule.j5 == "side_width":
            return PaperPackPolicy.build_standing_side_spec(
                obj, open_gap_cm=open_gap_cm, profile=profile, spec_cls=GraspTargetSpec, rule=kind_rule,
            )
        return PaperPackPolicy.build_standing_top_spec(
            obj, open_gap_cm=open_gap_cm, profile=profile, default_j5_deg=default_j5_deg,
            material_cfg=material_cfg, aligned_j5_fn=_aligned_j5_with_count, spec_cls=GraspTargetSpec, rule=kind_rule,
        )
    if PaperPackPolicy.is_standing_pack(obj) and cfg_close_w is None:
        # 반경 13cm 이상이면 측면 파지를 1순위로 평가한다(astra6 P1). 실패하면 계획기가 side_enclose를 제외하고 상단을 본다.
        if PaperPackPolicy.side_first(obj) and "side_enclose" not in excluded:
            pack_side_first = PaperPackPolicy.build_standing_side_spec(
                obj,
                open_gap_cm=open_gap_cm,
                profile=profile,
                spec_cls=GraspTargetSpec,
            )
            if pack_side_first is not None:
                return pack_side_first
        if "center_enclose" not in excluded:
            pack_top = PaperPackPolicy.build_standing_top_spec(
                obj,
                open_gap_cm=open_gap_cm,
                profile=profile,
                default_j5_deg=default_j5_deg,
                material_cfg=material_cfg,
                aligned_j5_fn=_aligned_j5_with_count,
                spec_cls=GraspTargetSpec,
            )
            if pack_top is not None:
                return pack_top
        if "side_enclose" not in excluded:
            pack_side = PaperPackPolicy.build_standing_side_spec(
                obj,
                open_gap_cm=open_gap_cm,
                profile=profile,
                spec_cls=GraspTargetSpec,
            )
            if pack_side is not None:
                return pack_side
        return None

    # 초코파이(사용자 결정 2026-12-10): 봉지 중앙을 최대 열림으로 수직 접근해 바닥 바로 위에서 최대 닫힘(task_spec center_low_grasp).
    if (
        ChocopieCenterGraspPolicy.is_chocopie(obj) and "center_enclose" not in excluded
        and (kind_rule is None or kind_rule.j5 == "neutral_then_cross")
    ):
        choco = ChocopieCenterGraspPolicy.build_spec(
            obj,
            profile=profile,
            default_j5_deg=default_j5_deg,
            close_width_ratio=float(load_json_config("orchestrator.json")["close_width_ratio"]),
            aligned_j5_fn=_aligned_j5_with_count,
            spec_cls=GraspTargetSpec,
            rule=kind_rule,
        )
        if choco is not None or kind_rule is not None:
            return choco

    if kind_rule is not None and (kind_rule.primitive != "center_enclose" or obj.kind == "snack_bag"):
        return None

    # 일반 물체(야쿠르트·종이·비닐 등): 짧은 변이 열린 집게 간격 안(또는 연질 구긴 종이 다각형 로컬 현<=6.47cm)이면 중앙 파지.
    # 단, 강체 길쭉한 물체는 90° 오정렬 J5 폴백을 엄격히 금지(strict_j5=True)한다.
    mat_l = str(obj.material).lower().strip()
    is_soft_paper = mat_l == "paper" and float(obj.height_cm) < 4.0 and narrow < 7.0
    paper_local_pick: Optional[Tuple[Tuple[float, float], float, float]] = None
    if is_soft_paper and narrow > float(open_gap_cm) and footprint_cm is not None:
        paper_local_pick = _pick_compressible_paper_grasp(obj, footprint_cm, open_gap_cm)
    center_gap_limit = float(open_gap_cm) - (CENTER_RIM_MARGIN_CM if (allow_rim_pinch and mat_l == "plastic") else 0.0)
    soft_vinyl = kind_rule is not None and obj.kind == "vinyl_bundle"
    if cfg_close_w is not None or soft_vinyl or narrow <= center_gap_limit or paper_local_pick is not None:
        eff_narrow = paper_local_pick[2] if paper_local_pick is not None else narrow
        close_w = float(cfg_close_w) if cfg_close_w is not None else eff_narrow
        cap_w = material_cfg.get("close_width_cap_cm") if material_cfg else None
        if cap_w is not None:
            close_w = min(close_w, float(cap_w))
        if kind_rule is not None:
            close_w = kind_rule.close_width.resolve(height_cm=obj.height_cm, width_cm=eff_narrow, geometry_cm=eff_narrow)
        if mat_l == "paper":
            small = kind_rule.small_paper if kind_rule is not None else None
            small_width = small.width_below_cm if small else PAPER_SMALL_WIDTH_CM
            small_height = small.height_below_cm if small else PAPER_LOW_HEIGHT_CM
            small_close = small.max_close_width_cm if small else PAPER_SMALL_CLOSE_WIDTH_CM
            if narrow < small_width or float(obj.height_cm) < small_height:
                close_w = min(close_w, small_close)
        yaw_deg = float(paper_local_pick[1]) if paper_local_pick is not None else float(getattr(obj, "grasp_yaw_deg", 0.0))
        tx, ty = (
            (float(paper_local_pick[0][0]), float(paper_local_pick[0][1]))
            if paper_local_pick is not None
            else (float(obj.x_cm), float(obj.y_cm))
        )
        orch_cfg = load_json_config("orchestrator.json")
        fixed_cyl_j5 = float(orch_cfg.get("standing_cylinder_fixed_j5_deg", default_j5_deg))
        is_standing_cyl = kind_rule.j5 == "fixed_cylinder" if kind_rule is not None else (
            mat_l == "plastic"
            and str(getattr(obj, "posture", "")) in ("standing", "upright")
            and (cup_obs is None or not cup_obs.is_cup_like)
        )
        is_elongated = (major > float(open_gap_cm) - ELONGATED_STRICT_J5_MARGIN_CM) and (aspect >= ISOTROPIC_ASPECT_MAX)
        standing_pack = known_name == "paper_pack" and str(getattr(obj, "posture", "")) in ("standing", "upright")
        # 비닐·연질 구긴 종이처럼 변형되는 물체는 정렬 J5 우선 후 한계 시 중립 J5(90°) 폴백을 허용해 깊은 바닥 파지를 유지한다.
        # 반면 서 있는 보라 종이팩(3.5x5.0x12cm)은 대각선 폭(6.1cm > 열린 간격)을 피하기 위해 짧은 변 정렬(strict_j5)을 강제한다.
        use_strict_j5 = standing_pack or (is_elongated and (mat_l != "vinyl") and (not (is_soft_paper and major <= 7.0)))
        if is_standing_cyl:
            j5_lo, j5_hi = _j5_limits(profile)
            fixed_servo = fixed_cyl_j5 - float(OFFSETS_DEG[4])
            if j5_lo <= fixed_servo <= j5_hi:
                j5s = (round(fixed_cyl_j5, 2),)
                n_aligned = 1
                use_strict_j5 = True
            else:
                j5s, n_aligned = _aligned_j5_with_count(
                    tx, ty, yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=use_strict_j5
                )
        else:
            j5s, n_aligned = _aligned_j5_with_count(
                tx, ty, yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=use_strict_j5
            )
            # 등방성 작은 물체(종이 공 등)는 minAreaRect 90° 각도 튐 영향을 줄이기 위해 중립 J5를 우선 후보로 둔다.
            # 단, 서 있는 보라 종이팩(paper_pack)은 짧은 3.5cm 변 정렬을 유지해야 하므로 중립 J5 우선 덮어쓰기를 건너뛴다.
            if (
                not standing_pack
                and (not is_elongated)
                and aspect < ISOTROPIC_ASPECT_MAX
                and major <= float(open_gap_cm) - ISOTROPIC_GAP_MARGIN_CM
            ):
                j5_lo, j5_hi = _j5_limits(profile)
                def_servo = float(default_j5_deg) - float(OFFSETS_DEG[4])
                if j5_lo <= def_servo <= j5_hi:
                    j5s = (round(float(default_j5_deg), 2),) + tuple(d for d in j5s if abs(d - float(default_j5_deg)) > 0.5)
                    n_aligned = max(1, n_aligned)
        if not j5s:
            return None
        eff_yaw = round((base_angle(tx, ty) - float(j5s[0])) % 180.0, 1) if abs(float(j5s[0]) - float(default_j5_deg)) <= 0.5 else round(yaw_deg, 1)
        pad_z = _default_pad_z(obj, material_cfg)
        if kind_rule is not None:
            pad_z = kind_rule.pad_height.resolve(height_cm=obj.height_cm, width_cm=narrow, geometry_cm=pad_z)
        # 세운 단단한 물체(야쿠르트 등): 손바닥이 윗면에 걸려 하강이 멈추고 병을 쓰러뜨리지 않도록 패드를 올린다(2026-12-08 실기).
        top_note = ""
        top_kw: Dict[str, Any] = {}
        top_cfg = material_cfg.get("standing_top_clear") if material_cfg else None
        if top_cfg and str(getattr(obj, "posture", "")) in ("standing", "upright"):
            top_eff = float(obj.height_cm) + float(top_cfg["height_margin_cm"])
            palm_clear = float(top_cfg["palm_clear_cm"])
            min_pad = _standing_top_min_pad_z_cm(top_eff, 0.5 * narrow, palm_clear, gripper_open_deg(profile=profile))
            if min_pad > pad_z:
                top_note = f", 윗면 {top_eff:.1f}cm 손바닥 여유로 패드 {pad_z:.2f}→{min_pad:.2f}cm"
                pad_z = min_pad
            # 상단 목 구간까지 패드가 올라간 세운 원통(야쿠르트 등)은 좁은 뚜껑/목에 맞춰 닫기 폭을 조여 empty_close 방지
            if is_standing_cyl and pad_z >= float(obj.height_cm) - 1.5:
                close_w = min(close_w, 3.0)
            # 기울어진 접근은 손바닥이 더 낮아지므로 계획기가 실제 IK 자세의 몸체 점으로 다시 검사한다.
            top_kw = dict(
                top_clear_xy_cm=(round(tx, 2), round(ty, 2)),
                top_clear_radius_cm=round(0.5 * narrow, 3),
                top_clear_min_z_cm=round(top_eff + palm_clear, 3),
            )
        return GraspTargetSpec(
            grasp_primitive="center_enclose",
            target_xy_cm=(round(tx, 2), round(ty, 2)),
            pad_z_cm=round(pad_z, 2),
            close_width_cm=round(close_w, 2),
            grasp_yaw_deg=eff_yaw,
            j5_candidates=j5s,
            recommended_j5_deg=j5s[0],
            reason=f"중앙 정렬 파지 (폭 {close_w:.1f}cm, {'strict_' if use_strict_j5 else ''}J5={j5s[0]:.0f}°{top_note})",
            n_aligned_j5=n_aligned,
            strict_j5=use_strict_j5,
            allow_inward_pull=allow_reposition and mat_l == "paper" and (not standing_pack),
            **top_kw,
        )

    if kind_rule is not None:
        return None

    allowed_rim_mats = tuple(
        str(m).lower().strip()
        for m in (load_json_config("orchestrator.json").get("rim_pinch_allowed_materials") or ("plastic",))
    )
    if mat_l not in allowed_rim_mats:
        if allow_reposition:
            return _reposition_spec(f"{mat_l} 폭 초과({narrow:.1f}>{open_gap_cm:.2f}cm, rim_pinch 금지) → 끌어오기/재배치 필요")
        return None

    if not allow_rim_pinch:
        return None

    taper = _pick_taper_body_target(obj, footprint_cm=footprint_cm, open_gap_cm=open_gap_cm)
    if taper is not None:
        (tx, ty), yaw_cross, grasp_w, pad_z, close_w = taper
        j5s, n_aligned = _aligned_j5_with_count(
            tx, ty, yaw_cross, profile=profile, default_j5_deg=default_j5_deg, strict=True
        )
        if j5s:
            return GraspTargetSpec(
                grasp_primitive="taper_body_enclose",
                target_xy_cm=(tx, ty),
                pad_z_cm=pad_z,
                close_width_cm=close_w,
                grasp_yaw_deg=yaw_cross,
                j5_candidates=j5s,
                recommended_j5_deg=j5s[0],
                reason=f"테이퍼 몸통 정렬 파지 (폭 {grasp_w:.1f}cm, J5={j5s[0]:.0f}°)",
                n_aligned_j5=n_aligned,
                strict_j5=True,
            )

    rim = _pick_rim_pinch_target(obj, footprint_cm=footprint_cm, rim_hint_xy_cm=rim_hint_xy_cm)
    if rim is None:
        return None
    (rx, ry), yaw_deg, pad_z = rim
    j5s, n_aligned = _aligned_j5_with_count(
        rx, ry, yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=True
    )
    if not j5s:
        j5s, n_aligned = _aligned_j5_with_count(
            rx, ry, yaw_deg, profile=profile, default_j5_deg=default_j5_deg, strict=False
        )
    if not j5s:
        return None
    return GraspTargetSpec(
        grasp_primitive="rim_pinch",
        target_xy_cm=(rx, ry),
        pad_z_cm=pad_z,
        close_width_cm=DEFAULT_RIM_CLOSE_WIDTH_CM,
        grasp_yaw_deg=yaw_deg,
        j5_candidates=j5s,
        recommended_j5_deg=j5s[0],
        reason=f"폭 초과({narrow:.1f}>{open_gap_cm:.2f}cm) → 림 핀치 ({rx:.1f},{ry:.1f})cm J5={j5s[0]:.0f}°",
        n_aligned_j5=n_aligned,
        strict_j5=bool(footprint_cm is not None and len(footprint_cm) >= 3 and getattr(obj, "posture", "unknown") == "standing"),
    )


def load_external_strategies(path: Optional[Path]) -> Dict[int, Dict[str, Any]]:
    """Astra 6 / 외부 VLM이 반환한 JSON 전략 파일을 `track_id -> 전략 dict`로 읽는다."""
    if path is None:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, Mapping):
        if "by_track_id" in raw and isinstance(raw["by_track_id"], Mapping):
            return {int(k): dict(v) for k, v in raw["by_track_id"].items()}
        items = raw.get("strategies") or raw.get("objects") or []
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"지원하지 않는 전략 JSON 형식: {type(raw).__name__}")

    out: Dict[int, Dict[str, Any]] = {}
    for entry in items:
        if isinstance(entry, Mapping) and "track_id" in entry:
            out[int(entry["track_id"])] = dict(entry)
    return out

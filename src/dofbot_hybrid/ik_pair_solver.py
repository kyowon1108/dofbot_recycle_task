"""집기 쌍 탐색·안전 평가·명령 조립기(`ik_pair_solver.py`).

`stage_plan.py`에서 핵심 연속-피치 IK 쌍 탐색(탐욕 피치 / 공동 피치 Co-Solve /
비닐 단축 정렬 비대칭-Z 핀치-스쿱 / 세운 물체 손바닥 여유 / 위 대기 / 림 삽입 / 구간 검사)을
단일 책임 모듈로 분리한다. `stage_plan`에 대한 순환 참조가 없다.
단위: cm·서보도. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable, List, Mapping, Optional, Sequence, Set, Tuple

from .config import get_arm_profile
from .drop_orientation import HeldObjectFootprint
from .grasp_policies import (
    AttachedObject,
    OverhaulConfig,
    PaperPackPolicy,
    RigidCuboidBodyChecker,
    VinylSteepWristFloorPolicy,
)
from .grasp_strategy import GraspTargetSpec, select_grasp_strategy
from .kinematics import (
    IKSolution,
    NEAR_INWARD_TILT_MIN_DEG,
    NEAR_RADIUS_CM,
    body_pts_m,
    fk_frames,
    grip_hull_m,
    pad_mid_offset_cm,
    solve_continuous_pitch,
    solve_continuous_pitch_candidates,
    tcp_of,
)
from .live_detector import CupObservation
from .orch_settings import (
    CLOSE_COMP_MIDPOINT_MIN_DELTA_DEG,
    CLOSE_TILT_TOL_DEG,
    COMPRESSIBLE_MATERIALS,
    CONSERVATIVE_MIN_J34_DEG,
    GRASP_HIGH_LOAD_THRESH,
    GRASP_MIN_PAD_LOW_HIGH_LOAD_CM,
    GRASP_MIN_PAD_LOW_LOW_LOAD_CM,
    GRASP_MIN_PAD_LOW_SOFT_CM,
    GRASP_MIN_PAD_LOW_SOFT_HIGH_LOAD_CM,
    MAX_IK_CANDIDATES_TO_CHECK,
    MIN_RELOCATE_SHIFT_CM,
    PAD_OFFSET_FALLBACK_CM,
    PAD_OFFSET_PRIMARY_CM,
    PREGRASP_MIN_TOP_CLEAR_CM,
    PREGRASP_PAD_Z_EXTRA_CM,
    VINYL_ALIGNED_CLOSE_OFFSETS_CM,
    VINYL_ALIGNED_CLOSE_TILT_TOL_DEG,
    VINYL_ALIGNED_MAX_CLOSED_TIP_Z_CM,
    VINYL_ALIGNED_OPEN_OFFSETS_CM,
    VINYL_ELONGATED_MIN_ASPECT,
    OrchestratorSettings,
    Servo,
    close_angle_for_width,
    finger_gap_cm,
)
from .placement import DropPlan, plan_center_drop
from .plan_types import (
    MoveStep,
    PlanError,
    RepositionRequired,
    _check,
    _droop_j34_for_load,
    _drooped_pose,
    _plan_close_path,
)
from .safety import Obstacle, check_rim_insertion_path
from .vision_bridge import DetectedObject

__all__ = [
    "_IKPair",
    "_Chosen",
    "_DIRECT_PRIMITIVES",
    "_GraspSearch",
    "_select_spec",
    "_close_deg_for",
    "_make_search",
    "_closed_min_pad_low",
    "_signed_tilt",
    "_close_tilt_candidates",
    "_vinyl_closed_pair",
    "_collect_vinyl_aligned_pairs",
    "_general_cost_key",
    "_top_clear_low_z",
    "_top_clear_violation",
    "_general_pair",
    "_later_tiers_cannot_rank",
    "_collect_general_pairs",
    "_solve_pregrasp",
    "_plan_rim_insert",
    "_check_pick_segments",
    "_evaluate_candidate",
    "_choose_candidate",
    "_assemble_steps",
]

# IK 후보 쌍: (비용 키, 닫힌 패드 z, 열린 집기 자세, 중간 닫기 자세|None, 닫힌 보상 자세)
_IKPair = Tuple[Tuple[Any, ...], float, IKSolution, Optional[Servo], IKSolution]
# 선택 결과: (닫힌 손끝 z, 닫힌 자세, 위 대기, 림 진입 대기|None, 놓기 계획, 닫힘 서보, 열림 서보, 중간 닫기|None, 패드 z)
_Chosen = Tuple[float, IKSolution, IKSolution, Optional[Servo], DropPlan, Servo, Servo, Optional[Servo], float]

_DIRECT_PRIMITIVES: Tuple[str, ...] = (
    "center_enclose",
    "side_enclose",
    "rim_pinch",
    "taper_body_enclose",
    "inverted_body_enclose",
    "lying_bottom_enclose",
    "external_override",
    "edge_pinch",
)

# Step C C.2의 paper#2·#5 실기 FK 감사에서 정한 미끄럼 판정 기준.
_OUTER_PAPER_R_CM = 22.0
_OUTER_PAPER_ISOTROPIC_ASPECT = 1.35
_FINGER_PENALTY_TILT_DEG = 40.0
_INWARD_PULL_TILT_DEG = 42.0
_MAX_FINGER_DZ_CM = 0.5
_UNSTABLE_PAD_RAISE_CM = 0.8
_MAX_INWARD_PULL_TARGET_CM = 19.5


@dataclass
class _GraspSearch:
    """`plan_pick` 후보 탐색 공통 값. 파지 사양에서 한 번 계산하고, 탐색 중에는 `last_err`만 갱신한다."""

    target: DetectedObject
    settings: OrchestratorSettings
    spec: GraspTargetSpec
    others: Tuple[Obstacle, ...]
    tx: float
    ty: float
    pad_z: float
    open_deg: float
    close_deg: float
    j5_all: List[float]
    soft_j5_groups: List[List[float]]
    pad_tiers: Tuple[Tuple[float, ...], ...]
    is_soft: bool
    is_elongated_vinyl: bool
    min_j34: float
    min_low_pad: float
    min_high_pad: float
    open_pad_cap: float
    close_pad_cap: float
    allow_mid: bool
    j6_mid: float
    mid_pad_cap: float
    n_aligned_cnt: int
    aligned_j5_set: Set[float]
    last_err: str
    regrasp_from_grasp: bool = False
    max_closed_tip_z: Optional[float] = None
    regrasp_ref_j5: Optional[float] = None
    use_cosolve: bool = False

    @property
    def profile(self) -> str:
        return self.settings.profile

    def closed_tip_too_high(self, closed_cand: IKSolution) -> bool:
        tip_z = float(closed_cand.tip_cm[2])
        if self.spec.max_closed_tip_z_cm is not None and tip_z > float(self.spec.max_closed_tip_z_cm):
            return True
        return self.max_closed_tip_z is not None and tip_z > self.max_closed_tip_z

    @property
    def outer_paper(self) -> bool:
        return (
            self.is_soft
            and self.target.material == "paper"
            and self.spec.grasp_primitive == "center_enclose"
            and math.hypot(self.tx, self.ty) > _OUTER_PAPER_R_CM
        )

    @property
    def outer_isotropic_paper(self) -> bool:
        w, length = self.target.width_cm, self.target.length_cm
        return self.outer_paper and max(w, length) < _OUTER_PAPER_ISOTROPIC_ASPECT * min(w, length)


def _select_spec(
    target: DetectedObject,
    settings: OrchestratorSettings,
    *,
    footprint_cm: Optional[Sequence[Sequence[float]]],
    rim_hint_xy_cm: Optional[Sequence[float]],
    allow_rim_pinch: bool,
    allow_reposition: bool,
    cup_obs: Optional[CupObservation],
    strategy_override: Optional[Mapping[str, Any]],
    exclude_primitives: Sequence[str] = (),
    select_strategy_fn: Callable[..., Optional[GraspTargetSpec]] = select_grasp_strategy,
) -> GraspTargetSpec:
    """3-1: 파지 사양(목표 좌표·패드 z·닫기 폭·J5 후보·프리미티브)을 고른다. 직접 집을 수 없으면 예외."""
    open_gap = finger_gap_cm(settings.open_deg)
    spec = select_strategy_fn(
        target,
        open_gap_cm=open_gap,
        material_cfg=settings.materials[target.material],
        profile=settings.profile,
        default_j5_deg=float(settings.default_j5_deg),
        footprint_cm=footprint_cm,
        rim_hint_xy_cm=rim_hint_xy_cm,
        allow_rim_pinch=allow_rim_pinch,
        allow_reposition=allow_reposition,
        cup_obs=cup_obs,
        strategy_override=strategy_override,
        exclude_primitives=tuple(exclude_primitives),
        edge_pinch_cfg=dict(getattr(settings, "flat_pouch_edge_pinch", None) or {}),
    )
    if spec is None:
        narrow = min(float(target.width_cm), float(target.length_cm))
        raise PlanError(f"물체 폭 {narrow:.1f}cm > 열린 집게 간격 {open_gap:.2f}cm")
    if spec.grasp_primitive == "reposition":
        raise RepositionRequired(spec, cup_obs=cup_obs)
    if spec.grasp_primitive == "skip":
        raise PlanError(f"전략 제외(skip): {spec.reason}")
    return spec


def _close_deg_for(spec: GraspTargetSpec, settings: OrchestratorSettings) -> float:
    """3-2: 닫기 폭 → 닫힘 J6(소수 2자리), J6 관절 한계로 자른다. 열림 각+3° 이하면 PlanError."""
    width = spec.close_width_cm
    try:
        close_deg = round(close_angle_for_width(width, settings.close_width_ratio), 2)
    except ValueError as exc:
        raise PlanError(str(exc)) from exc
    lo, hi = get_arm_profile(settings.profile)["limits"][5]
    close_deg = min(max(close_deg, float(lo)), float(hi))
    if close_deg <= settings.open_deg + 3.0:
        raise PlanError(f"닫힘 각 {close_deg}°가 열림 각 {settings.open_deg}°와 거의 같음")
    return close_deg


def _make_search(
    target: DetectedObject,
    settings: OrchestratorSettings,
    spec: GraspTargetSpec,
    others: Tuple[Obstacle, ...],
    target_xy: Tuple[float, float],
    close_deg: float,
    *,
    regrasp_ref_j5: Optional[float] = None,
) -> _GraspSearch:
    """3-3: 후보 탐색 공통 값을 계산한다."""
    mat = target.material
    profile = settings.profile
    open_deg = settings.open_deg
    pad_z = spec.pad_z_cm
    j5_all = list(spec.j5_candidates)
    if spec.strict_j5:
        j5_groups = [j5_all]
    else:
        split_idx = max(1, min(len(j5_all), int(spec.n_aligned_j5))) if spec.n_aligned_j5 > 0 else len(j5_all)
        j5_groups = [j5_all[:split_idx]] + ([j5_all[split_idx:]] if split_idx < len(j5_all) else [])

    is_soft = (mat in COMPRESSIBLE_MATERIALS) and (not PaperPackPolicy.is_rigid_paper_pack(target))
    soft_j5_groups = [j5_all] if is_soft else j5_groups
    if spec.grasp_primitive == "side_enclose":
        pad_tiers: Tuple[Tuple[float, ...], ...] = ((0.0, 0.35),)
    else:
        pad_tiers = (
            (PAD_OFFSET_PRIMARY_CM, PAD_OFFSET_FALLBACK_CM)
            if float(settings.pad_mid_from_tip_cm) > 0.0
            else ((0.0,),)
        )
    min_j34 = CONSERVATIVE_MIN_J34_DEG if profile == "conservative" else 0.0
    min_low_pad = GRASP_MIN_PAD_LOW_SOFT_CM if is_soft else GRASP_MIN_PAD_LOW_LOW_LOAD_CM
    min_high_pad = GRASP_MIN_PAD_LOW_SOFT_HIGH_LOAD_CM if is_soft else GRASP_MIN_PAD_LOW_HIGH_LOAD_CM
    open_pad_cap = pad_mid_offset_cm(open_deg, float(settings.pad_mid_from_tip_cm))
    close_pad_cap = pad_mid_offset_cm(close_deg, float(settings.pad_mid_from_tip_cm))
    allow_mid = (close_deg - open_deg) > CLOSE_COMP_MIDPOINT_MIN_DELTA_DEG
    j6_mid = round(0.5 * (open_deg + close_deg), 2)
    mid_pad_cap = pad_mid_offset_cm(j6_mid, float(settings.pad_mid_from_tip_cm))
    if regrasp_ref_j5 is not None and spec.n_aligned_j5 <= 0:
        n_aligned_cnt = 0
        aligned_j5_set: Set[float] = set()
    else:
        n_aligned_cnt = max(1, int(spec.n_aligned_j5)) if spec.n_aligned_j5 > 0 else len(j5_all)
        aligned_j5_set = {round(float(v), 2) for v in j5_all[:n_aligned_cnt]}
    last_err = (
        f"집기 IK 해 없음 (패드 z {pad_z:.2f}cm부터 +{settings.grasp_z_raise_steps_cm[-1]}cm까지, "
        f"pad_low>={min_low_pad:.2f}cm)"
    )
    narrow_obj = min(float(target.width_cm), float(target.length_cm))
    long_obj = max(float(target.width_cm), float(target.length_cm))
    is_elongated_vinyl = (mat == "vinyl") and (long_obj / max(narrow_obj, 0.1) >= VINYL_ELONGATED_MIN_ASPECT)
    return _GraspSearch(
        target=target, settings=settings, spec=spec, others=others, tx=target_xy[0], ty=target_xy[1],
        pad_z=pad_z, open_deg=open_deg, close_deg=close_deg, j5_all=j5_all, soft_j5_groups=soft_j5_groups,
        pad_tiers=pad_tiers, is_soft=is_soft, is_elongated_vinyl=is_elongated_vinyl, min_j34=min_j34,
        min_low_pad=min_low_pad, min_high_pad=min_high_pad, open_pad_cap=open_pad_cap, close_pad_cap=close_pad_cap,
        allow_mid=allow_mid, j6_mid=j6_mid, mid_pad_cap=mid_pad_cap, n_aligned_cnt=n_aligned_cnt,
        aligned_j5_set=aligned_j5_set, last_err=last_err, regrasp_ref_j5=regrasp_ref_j5,
    )


def _closed_min_pad_low(s: _GraspSearch, closed_cand: IKSolution) -> float:
    """닫힌 자세의 손끝 최저 여유 하한: 고부하(어깨 부하 >= GRASP_HIGH_LOAD_THRESH)면 처짐을 감안해 더 높인다."""
    return s.min_high_pad if closed_cand.shoulder_load >= GRASP_HIGH_LOAD_THRESH else s.min_low_pad


def _signed_tilt(cand: IKSolution) -> float:
    """방사 방향 부호 있는 실제 기울기(deg). 레거시/목업 객체에서 0이면 절댓값 각도로 폴백한다."""
    if cand.signed_tilt_deg == 0.0 and cand.tilt_from_vertical_deg > 0.0:
        return float(cand.signed_tilt_deg if False else cand.tilt_from_vertical_deg)
    return float(cand.signed_tilt_deg)


def _finger_dz_cm(cand: IKSolution) -> float:
    """실측 집게 메시에서 양쪽 패드 접촉부의 최저 높이 차를 FK로 계산한다."""
    j6 = cand.real_deg[5]
    points = grip_hull_m(j6)
    # J5 로컬 좌표계에서 x 부호로 양 손가락을 나누고 패드 중심부터 먼 쪽만 쓴다.
    pad_points = points[points[:, 2] >= tcp_of(j6) - pad_mid_offset_cm(j6) / 100.0]
    left, right = pad_points[pad_points[:, 0] < 0.0], pad_points[pad_points[:, 0] > 0.0]
    frame, _ = fk_frames(cand.real_deg[:5])
    z_axis = frame[2, :3]  # 동일 관절 원점 z는 차분에서 상쇄된다.
    return float(abs((left @ z_axis).min() - (right @ z_axis).min()) * 100.0)


def _close_tilt_candidates(
    open_cand: IKSolution,
    tol_deg: Sequence[float],
    radius_cm: float,
) -> List[float]:
    """열린 접근 기울기 기준 닫힘 보상 피치 후보 목록(근거리 안쪽 기울기 부호 보존)."""
    s_open = _signed_tilt(open_cand)
    t_open = round(s_open)
    if s_open < 0.0 or radius_cm < NEAR_RADIUS_CM:
        tols = VINYL_ALIGNED_CLOSE_TILT_TOL_DEG if s_open < 0.0 else tol_deg
        lo = float(NEAR_INWARD_TILT_MIN_DEG)
        seen: Set[float] = set()
        out: List[float] = []
        for dt in tols:
            val = max(lo, float(t_open + dt))
            if val not in seen:
                seen.add(val)
                out.append(val)
        return out
    return [max(0.0, t_open + dt) for dt in tol_deg]


def _vinyl_closed_pair(
    s: _GraspSearch,
    j5_deg: float,
    open_cand: IKSolution,
    open_off: float,
    *,
    open_pad_z: Optional[float] = None,
    close_pad_z: Optional[float] = None,
    close_offsets: Sequence[float] = VINYL_ALIGNED_CLOSE_OFFSETS_CM,
    allow_smaller_close_off: bool = False,
    preferred_mode: str = "vertical",
    plan_close_fn: Callable[..., Optional[Servo]] = _plan_close_path,
) -> Optional[_IKPair]:
    """3-4a 안쪽: 열린 자세 1개에 대해 닫힘 오프셋을 차례로 풀어 처음 통과한 비대칭 스쿱 쌍(비용 키 -1, 최우선)을 돌려준다."""
    open_pz = s.pad_z if open_pad_z is None else float(open_pad_z)
    close_pz = s.pad_z if close_pad_z is None else float(close_pad_z)
    mid_pz = 0.5 * (open_pz + close_pz)
    max_tip_z = float(getattr(s.settings, "vinyl_aligned_max_closed_tip_z_cm", VINYL_ALIGNED_MAX_CLOSED_TIP_Z_CM))
    t_open_signed = _signed_tilt(open_cand)
    close_tilts = _close_tilt_candidates(
        open_cand, VINYL_ALIGNED_CLOSE_TILT_TOL_DEG, math.hypot(s.tx, s.ty)
    )
    for close_off_raw in close_offsets:
        close_off = min(float(close_off_raw), s.close_pad_cap)
        if not allow_smaller_close_off and close_off < open_off - 1e-6:
            continue
        closed_cand = solve_continuous_pitch(
            s.tx,
            s.ty,
            close_pz,
            profile=s.profile,
            preferred_mode=preferred_mode,
            j5_deg=j5_deg,
            gripper_deg=s.close_deg,
            pitch_candidates=close_tilts,
            pad_offset_cm=close_off,
            min_pad_low_cm=s.min_low_pad,
            min_servo_j34_deg=s.min_j34,
            preferred_tilt_deg=t_open_signed,
        )
        if closed_cand is None:
            continue
        min_closed_pad_low = _closed_min_pad_low(s, closed_cand) + VinylSteepWristFloorPolicy.extra_margin_cm(
            s.target.material, j5_deg, s.close_deg
        )
        if (
            closed_cand.pad_low_cm < min_closed_pad_low
            or float(closed_cand.tip_cm[2]) > max_tip_z
            or s.closed_tip_too_high(closed_cand)
            or (s.spec.max_finger_dz_cm is not None and _finger_dz_cm(closed_cand) > float(s.spec.max_finger_dz_cm))
        ):
            continue
        mid_off_v = min(0.5 * (open_off + close_off), s.mid_pad_cap)
        dj34_v = _droop_j34_for_load(s.settings, open_cand.shoulder_load)
        try:
            mid_q_c = plan_close_fn(
                tuple(open_cand.servo_deg),
                tuple(closed_cand.servo_deg),
                s.others,
                s.profile,
                (
                    lambda: solve_continuous_pitch(
                        s.tx,
                        s.ty,
                        mid_pz,
                        profile=s.profile,
                        preferred_mode=preferred_mode,
                        j5_deg=j5_deg,
                        gripper_deg=s.j6_mid,
                        pitch_candidates=close_tilts,
                        pad_offset_cm=mid_off_v,
                        min_pad_low_cm=min_closed_pad_low,
                        min_servo_j34_deg=s.min_j34,
                        preferred_tilt_deg=t_open_signed,
                    )
                )
                if s.allow_mid
                else None,
                s.settings.j2_gravity_droop_deg,
                droop_j34_deg=dj34_v,
            )
        except PlanError as exc:
            s.last_err = str(exc)
            continue
        cost_key_v: Tuple[Any, ...] = (
            -1,
            0.0,
            0,
            round(float(closed_cand.tip_cm[2]), 3),
            float(closed_cand.shoulder_load),
        )
        return (cost_key_v, close_pz, open_cand, mid_q_c, closed_cand)
    return None


def _collect_vinyl_aligned_pairs(
    s: _GraspSearch,
    ik_pairs: List[_IKPair],
    *,
    plan_close_fn: Callable[..., Optional[Servo]] = _plan_close_path,
) -> None:
    """3-4a: 길쭉한 비닐은 단축 정렬 J5마다 수직 스쿱 → 실패 시 비대칭-Z 핀치-스쿱(open_pz > close_pz)을 수집한다."""
    asym_cfg = dict(getattr(s.settings, "vinyl_aligned_asym_z", {}) or {})
    asym_enabled = bool(asym_cfg.get("enabled", True))
    open_pzs = [float(v) for v in asym_cfg.get("open_pad_z_cm", (2.2, 2.5, 2.8, 3.0))]
    close_pzs = [float(v) for v in asym_cfg.get("close_pad_z_cm", (1.2, 1.3, 1.4, 1.5))]
    asym_open_offs = [float(v) for v in asym_cfg.get("open_pad_offsets_cm", (0.35, 0.2, 0.0))]
    asym_close_offs = [float(v) for v in asym_cfg.get("close_pad_offsets_cm", (0.75, 0.55, 0.35, 0.0))]

    for j5_deg in s.j5_all[: s.n_aligned_cnt]:
        found_j5 = False
        # 1) 동일 pad_z (dz=0.0 -> 0.2) 스쿱
        for dz_v in (0.0, 0.2):
            pz_v = s.pad_z + dz_v
            for open_off_raw in VINYL_ALIGNED_OPEN_OFFSETS_CM:
                open_off = min(float(open_off_raw), s.open_pad_cap)
                open_cand = solve_continuous_pitch(
                    s.tx,
                    s.ty,
                    pz_v,
                    profile=s.profile,
                    preferred_mode="vertical",
                    j5_deg=j5_deg,
                    gripper_deg=s.open_deg,
                    pitch_candidates=range(0, 65, 2),
                    pad_offset_cm=open_off,
                    min_pad_low_cm=s.min_low_pad,
                    min_servo_j34_deg=s.min_j34,
                )
                if open_cand is None:
                    continue
                pair = _vinyl_closed_pair(
                    s, j5_deg, open_cand, open_off,
                    open_pad_z=pz_v, close_pad_z=pz_v, plan_close_fn=plan_close_fn,
                )
                if pair is not None:
                    ik_pairs.append(pair)
                    found_j5 = True
                    break
            if found_j5:
                break
        if found_j5 or not asym_enabled:
            continue

        # 2) 비대칭-Z 핀치-스쿱 (J5 크게 회전 시 열린 하단 손가락 처짐 회피 → 닫힘과 동시에 하강; vertical→auto 순서)
        for pref_mode in ("vertical", "auto"):
            pitch_cands = range(0, 65, 2) if pref_mode == "vertical" else None
            for open_pz in open_pzs:
                for open_off_raw in asym_open_offs:
                    open_off = min(float(open_off_raw), s.open_pad_cap)
                    open_cand = solve_continuous_pitch(
                        s.tx,
                        s.ty,
                        open_pz,
                        profile=s.profile,
                        preferred_mode=pref_mode,
                        j5_deg=j5_deg,
                        gripper_deg=s.open_deg,
                        pitch_candidates=pitch_cands,
                        pad_offset_cm=open_off,
                        min_pad_low_cm=s.min_low_pad,
                        min_servo_j34_deg=s.min_j34,
                    )
                    if open_cand is None:
                        continue
                    for close_pz in close_pzs:
                        if close_pz >= open_pz - 1e-6:
                            continue
                        pair = _vinyl_closed_pair(
                            s,
                            j5_deg,
                            open_cand,
                            open_off,
                            open_pad_z=open_pz,
                            close_pad_z=close_pz,
                            close_offsets=asym_close_offs,
                            allow_smaller_close_off=True,
                            preferred_mode=pref_mode,
                            plan_close_fn=plan_close_fn,
                        )
                        if pair is not None:
                            ik_pairs.append(pair)
                            found_j5 = True
                            break
                    if found_j5:
                        break
                if found_j5:
                    break
            if found_j5:
                break


def _general_cost_key(
    s: _GraspSearch,
    tier_idx: int,
    dz: float,
    j5_deg: float,
    open_cand: IKSolution,
    closed_cand: IKSolution,
) -> Tuple[Any, ...]:
    """일반 쌍 비용 키(작을수록 먼저).

    길쭉한 비닐은 `tip_band` 직후 `is_aligned`를 `tier/dz`보다 먼저 두어 중립 J5=86° 역전을 막는다.
    일반 압축성(비닐·종이)은 `tier → dz → 정렬 J5`, 그 외 강체는 `정렬 J5 → tier → dz`.
    """
    is_aligned = round(float(j5_deg), 2) in s.aligned_j5_set
    if s.spec.target_closed_tip_z_cm is not None and s.regrasp_ref_j5 is None:
        # 목표 손끝 높이 사양: 목표 이상에서 가장 가까운 닫힌 손끝 → 중립에 가까운 J5(후보 순서) → tier → dz
        z_tip = float(closed_cand.tip_cm[2])
        tgt = float(s.spec.target_closed_tip_z_cm)
        j5_rank = min(range(len(s.j5_all)), key=lambda i: abs(float(s.j5_all[i]) - float(j5_deg))) if s.j5_all else 0
        return (
            0 if z_tip >= tgt - 0.05 else 1,
            round(abs(z_tip - tgt), 3),
            j5_rank,
            tier_idx,
            float(dz),
            float(closed_cand.shoulder_load),
        )
    penalty: tuple[float, ...] = ()
    if s.outer_isotropic_paper:
        dz_finger = _finger_dz_cm(closed_cand) if closed_cand.tilt_from_vertical_deg > _FINGER_PENALTY_TILT_DEG else 0.0
        penalty = (max(0.0, dz_finger - _MAX_FINGER_DZ_CM),)
    target_tip_ref = max(0.35, s.pad_z - s.open_pad_cap)
    tip_excess = max(0.0, float(open_cand.tip_cm[2]) - target_tip_ref)
    if s.regrasp_ref_j5 is not None:
        j5_delta = round(abs(float(j5_deg) - s.regrasp_ref_j5), 2)
        flip_pen = 0 if j5_delta < 90.0 else 1
        if s.is_soft:
            tip_band = 0 if float(closed_cand.tip_cm[2]) <= 1.55 else 1
            return (
                *penalty,
                tip_band,
                flip_pen,
                tier_idx,
                float(dz),
                0 if is_aligned else 1,
                j5_delta,
                round(tip_excess, 3),
                float(closed_cand.shoulder_load),
            )
        return (
            0 if is_aligned else 1,
            flip_pen,
            tier_idx,
            float(dz),
            j5_delta,
            round(tip_excess, 3),
            float(closed_cand.shoulder_load),
        )
    if s.is_soft:
        z_tip = float(closed_cand.tip_cm[2])
        # 3단계 tip_band: <=1.55 바닥 밀착, <=2.15 비닐/종이 몸통 높이, >2.15 허공 위험(정렬보다 낮은 손끝 우선)
        tip_band = 0 if z_tip <= 1.55 else (1 if z_tip <= 2.15 else 2)
        if s.is_elongated_vinyl:
            return (
                tip_band,
                0 if is_aligned else 1,
                round(z_tip, 3) if tip_band >= 2 else tier_idx,
                tier_idx,
                float(dz),
                round(tip_excess, 3),
                float(closed_cand.shoulder_load),
            )
        if tip_band >= 2:
            return (
                *penalty,
                tip_band,
                round(z_tip, 3),
                tier_idx,
                0 if is_aligned else 1,
                float(dz),
                round(tip_excess, 3),
                float(closed_cand.shoulder_load),
            )
        return (
            *penalty,
            tip_band,
            tier_idx,
            float(dz),
            0 if is_aligned else 1,
            round(tip_excess, 3),
            float(closed_cand.shoulder_load),
        )
    return (
        0 if is_aligned else 1,
        tier_idx,
        float(dz),
        round(tip_excess, 3),
        float(closed_cand.shoulder_load),
    )


def _top_clear_low_z(spec: GraspTargetSpec, cand: IKSolution, gripper_deg: float) -> Optional[float]:
    """세운 물체 위(중심 반지름 안)에 오는 집게 몸체 점의 최저 z(cm). 검사 대상이 아니거나 위에 오는 점이 없으면 None."""
    if spec.top_clear_min_z_cm is None or spec.top_clear_xy_cm is None:
        return None
    mat, _ = fk_frames(cand.real_deg[:5])
    pts = (body_pts_m(gripper_deg) @ mat[:3, :3].T + mat[:3, 3]) * 100.0
    if len(pts) == 0:
        return None
    cx, cy = float(spec.top_clear_xy_cm[0]), float(spec.top_clear_xy_cm[1])
    over = ((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2) < float(spec.top_clear_radius_cm) ** 2
    if not over.any():
        return None
    return float(pts[over, 2].min())


def _top_clear_violation(s: _GraspSearch, open_cand: IKSolution, closed_cand: IKSolution) -> Optional[str]:
    """열린·닫힌 집기 자세 모두 직육면체 3D 몸체(우선) 또는 세운 원통 윗면 여유를 지키는지 본다."""
    if s.spec.cuboid_dims_cm is not None and s.spec.cuboid_yaw_deg is not None:
        return RigidCuboidBodyChecker.violation(s.spec, open_cand, closed_cand, s.open_deg, s.close_deg)
    need = s.spec.top_clear_min_z_cm
    if need is None:
        return None
    for label, cand, j6 in (("열림", open_cand, s.open_deg), ("닫힘", closed_cand, s.close_deg)):
        low = _top_clear_low_z(s.spec, cand, j6)
        if low is not None and low < float(need):
            return f"손바닥 윗면 여유 부족({label}: 몸체 최저 {low:.2f}cm < {float(need):.2f}cm)"
    return None


def _side_fk_width_violation(s: _GraspSearch, open_cand: IKSolution) -> Optional[str]:
    """측면 파지(직육면체)의 실제 FK 닫힘 축 유효 폭이 열림 내폭 - 여유를 넘으면 사유 문자열(J5 회전 확장 검증)."""
    if s.spec.grasp_primitive != "side_enclose" or s.spec.cuboid_dims_cm is None or s.spec.cuboid_yaw_deg is None:
        return None
    narrow, major = float(s.spec.cuboid_dims_cm[0]), float(s.spec.cuboid_dims_cm[1])
    eff = PaperPackPolicy.fk_side_eff_width_cm(open_cand.real_deg[:5], narrow, major, float(s.spec.cuboid_yaw_deg))
    limit = finger_gap_cm(s.open_deg) - PaperPackPolicy.side_eff_margin_cm()
    if eff > limit + 1e-6:
        return f"측면 FK 유효 폭 {eff:.2f}cm > {limit:.2f}cm(J5={open_cand.real_deg[4]:.0f}°)"
    return None


def _general_pair(
    s: _GraspSearch,
    tier_idx: int,
    dz: float,
    pad_z_cand: float,
    j5_deg: float,
    pad_off: float,
    *,
    plan_close_fn: Callable[..., Optional[Servo]] = _plan_close_path,
) -> Optional[_IKPair]:
    """3-4b 안쪽: 조합 1개 = 열린 집기 IK → 같은 기울기 근처 닫힌 보상 IK → 닫힌 손끝 여유 → 닫기 경로 → 비용 키."""
    open_off = min(float(pad_off), s.open_pad_cap)
    close_off = min(float(pad_off), s.close_pad_cap)
    mid_off_g = min(float(pad_off), s.mid_pad_cap)

    def _eval_pair(
        pref_mode: str,
        open_cand: IKSolution,
        closed_cand: IKSolution,
        close_tilts: Sequence[float],
    ) -> Tuple[Optional[_IKPair], Optional[str]]:
        min_closed_pad_low = _closed_min_pad_low(s, closed_cand)
        steep_extra = VinylSteepWristFloorPolicy.extra_margin_cm(s.target.material, j5_deg, s.close_deg)
        if closed_cand.pad_low_cm < min_closed_pad_low + steep_extra or s.closed_tip_too_high(closed_cand):
            if steep_extra > 0.0 and closed_cand.pad_low_cm >= min_closed_pad_low:
                return None, (f"비닐 가파른 J5({j5_deg:.0f}°) 손끝 바닥 여유 부족"
                              f"(pad_low {closed_cand.pad_low_cm:.2f} < {min_closed_pad_low + steep_extra:.2f}cm)")
            return None, None
        if s.spec.max_finger_dz_cm is not None:
            fdz = _finger_dz_cm(closed_cand)
            if fdz > float(s.spec.max_finger_dz_cm):
                return None, f"두 손끝 높이차 {fdz:.2f}cm > {float(s.spec.max_finger_dz_cm):.2f}cm"
        side_err = _side_fk_width_violation(s, open_cand)
        if side_err is not None:
            return None, side_err
        top_err = _top_clear_violation(s, open_cand, closed_cand)
        if top_err is not None:
            return None, top_err

        t_open_signed = _signed_tilt(open_cand)
        dj34_g = _droop_j34_for_load(s.settings, open_cand.shoulder_load)
        try:
            mid_q_c = plan_close_fn(
                tuple(open_cand.servo_deg),
                tuple(closed_cand.servo_deg),
                s.others,
                s.profile,
                (
                    lambda: solve_continuous_pitch(
                        s.tx,
                        s.ty,
                        pad_z_cand,
                        profile=s.profile,
                        preferred_mode=pref_mode,
                        j5_deg=j5_deg,
                        gripper_deg=s.j6_mid,
                        pitch_candidates=close_tilts,
                        pad_offset_cm=mid_off_g,
                        min_pad_low_cm=min_closed_pad_low,
                        min_servo_j34_deg=s.min_j34,
                        preferred_tilt_deg=t_open_signed,
                    )
                )
                if s.allow_mid
                else None,
                s.settings.j2_gravity_droop_deg,
                droop_j34_deg=dj34_g,
            )
        except PlanError as exc:
            return None, str(exc)
        return (
            _general_cost_key(s, tier_idx, dz, j5_deg, open_cand, closed_cand),
            pad_z_cand,
            open_cand,
            mid_q_c,
            closed_cand,
        ), None

    def _try_mode(pref_mode: str) -> Tuple[Optional[_IKPair], Optional[str]]:
        is_side = s.spec.grasp_primitive == "side_enclose"
        open_cand = solve_continuous_pitch(
            s.tx,
            s.ty,
            pad_z_cand,
            profile=s.profile,
            preferred_mode="auto" if is_side else pref_mode,
            j5_deg=j5_deg,
            gripper_deg=s.open_deg,
            pitch_candidates=list(range(95, 34, -2)) if is_side else None,
            pad_offset_cm=open_off,
            min_pad_low_cm=s.min_low_pad,
            min_servo_j34_deg=s.min_j34,
            preferred_tilt_deg=85.0 if is_side else None,
        )
        if open_cand is None:
            return None, None
        t_open_signed = _signed_tilt(open_cand)
        close_tilts = (
            [float(round(t_open_signed) + dt) for dt in (0, -2, 2, -4, 4, -6, 6)]
            if is_side
            else _close_tilt_candidates(open_cand, CLOSE_TILT_TOL_DEG, math.hypot(s.tx, s.ty))
        )
        closed_cand = solve_continuous_pitch(
            s.tx,
            s.ty,
            pad_z_cand,
            profile=s.profile,
            preferred_mode="auto" if is_side else pref_mode,
            j5_deg=j5_deg,
            gripper_deg=s.close_deg,
            pitch_candidates=close_tilts,
            pad_offset_cm=close_off,
            min_pad_low_cm=s.min_low_pad,
            min_servo_j34_deg=s.min_j34,
            preferred_tilt_deg=t_open_signed,
        )
        if closed_cand is None:
            return None, None
        return _eval_pair("auto" if is_side else pref_mode, open_cand, closed_cand, close_tilts)

    def _try_cosolve_mode(pref_mode: str) -> Tuple[Optional[_IKPair], Optional[str]]:
        is_side = s.spec.grasp_primitive == "side_enclose"
        open_cands = solve_continuous_pitch_candidates(
            s.tx,
            s.ty,
            pad_z_cand,
            profile=s.profile,
            preferred_mode="auto" if is_side else pref_mode,
            j5_deg=j5_deg,
            gripper_deg=s.open_deg,
            pitch_candidates=list(range(95, 34, -2)) if is_side else None,
            pad_offset_cm=open_off,
            min_pad_low_cm=s.min_low_pad,
            min_servo_j34_deg=s.min_j34,
        )
        if not open_cands:
            return None, None
        closed_cands = solve_continuous_pitch_candidates(
            s.tx,
            s.ty,
            pad_z_cand,
            profile=s.profile,
            preferred_mode="auto" if is_side else pref_mode,
            j5_deg=j5_deg,
            gripper_deg=s.close_deg,
            pitch_candidates=list(range(95, 34, -2)) if is_side else None,
            pad_offset_cm=close_off,
            min_pad_low_cm=s.min_low_pad,
            min_servo_j34_deg=s.min_j34,
        )
        if not closed_cands:
            return None, None
        max_dt = float(getattr(s.settings, "close_tilt_co_solve_max_delta_deg", 6.0))
        paired: List[Tuple[float, float, IKSolution, IKSolution]] = []
        for o_cost, oc in open_cands:
            t_o = _signed_tilt(oc)
            for c_cost, cc in closed_cands:
                dt = abs(_signed_tilt(cc) - t_o)
                if dt <= max_dt + 1e-6:
                    paired.append((round(dt, 3), o_cost + c_cost, oc, cc))
        if not paired:
            return None, None
        paired.sort(key=lambda item: (item[0], item[1]))
        radius_cm = math.hypot(s.tx, s.ty)
        last_cosolve_err: Optional[str] = None
        for _, _, oc, cc in paired[:24]:
            t_o = round(_signed_tilt(oc))
            t_c = round(_signed_tilt(cc))
            mid_t = round(0.5 * (t_o + t_c))
            close_tilts = list(dict.fromkeys([t_o, mid_t, t_c] + _close_tilt_candidates(oc, CLOSE_TILT_TOL_DEG, radius_cm)))
            pair, err_c = _eval_pair(pref_mode, oc, cc, close_tilts)
            if pair is not None:
                return pair, None
            if err_c is not None:
                last_cosolve_err = err_c
        return None, last_cosolve_err

    if s.use_cosolve:
        pair_cs, err_cs = _try_cosolve_mode("auto")
        if pair_cs is not None:
            return pair_cs
        if err_cs is not None:
            s.last_err = err_cs
        if (s.others and (err_cs is None or "이웃" in err_cs)) or (err_cs is not None and "손바닥 윗면" in err_cs):
            pair_vcs, err_vcs = _try_cosolve_mode("vertical")
            if pair_vcs is not None:
                return pair_vcs
            if err_vcs is not None:
                s.last_err = err_vcs
        return None

    first_mode = "vertical" if s.spec.prefer_vertical else "auto"
    pair, err = _try_mode(first_mode)
    if pair is not None:
        return pair
    if err is not None:
        s.last_err = err
    if s.spec.prefer_vertical:
        # 수직 접근 우선 사양(초코파이 중앙 저손끝): 수직이 안 될 때만 auto를 본다.
        pair_a, err_a = _try_mode("auto")
        if pair_a is not None:
            return pair_a
        if err_a is not None:
            s.last_err = err_a
        return None
    if (s.others and (err is None or "이웃" in err)) or (err is not None and "손바닥 윗면" in err):
        pair_v, err_v = _try_mode("vertical")
        if pair_v is not None:
            return pair_v
        if err_v is not None:
            s.last_err = err_v
    return None


def _later_tiers_cannot_rank(s: _GraspSearch, ik_pairs: Sequence[_IKPair], next_tier: int) -> bool:
    """다음 tier(next_tier 이상)의 쌍이 정렬 뒤 상위 MAX_IK_CANDIDATES_TO_CHECK개에 들 수 없으면 True."""
    if s.outer_paper or (s.is_elongated_vinyl and s.regrasp_ref_j5 is None) or s.spec.target_closed_tip_z_cm is not None:
        # 외곽 종이의 대칭 손목과 길쭉한 비닐의 정렬 J5는 패드 tier보다 먼저 비교한다.
        return False
    bound: Tuple[Any, ...] = (0, next_tier)
    ahead = sum(1 for pair in ik_pairs if pair[0] < bound)
    return ahead >= MAX_IK_CANDIDATES_TO_CHECK


def _collect_general_pairs(
    s: _GraspSearch,
    ik_pairs: List[_IKPair],
    *,
    plan_close_fn: Callable[..., Optional[Servo]] = _plan_close_path,
    early_stop_fn: Callable[[_GraspSearch, Sequence[_IKPair], int], bool] = _later_tiers_cannot_rank,
) -> None:
    """3-4b: 패드 tier × J5 그룹 × 높이 상향 dz × J5 × 패드 오프셋 순서로 쌍을 수집한다."""
    for tier_idx, pad_tier in enumerate(s.pad_tiers):
        if tier_idx > 0 and early_stop_fn(s, ik_pairs, tier_idx):
            break
        is_lying_pack = PaperPackPolicy.is_lying_pack(s.target)
        for j5_group in s.soft_j5_groups:
            for dz in s.settings.grasp_z_raise_steps_cm:
                pad_z_cand = s.pad_z + dz
                if is_lying_pack and pad_z_cand > float(s.target.height_cm) - 0.5:
                    continue
                for j5_deg in j5_group:
                    for pad_off in pad_tier:
                        pair = _general_pair(
                            s, tier_idx, dz, pad_z_cand, j5_deg, pad_off, plan_close_fn=plan_close_fn
                        )
                        if pair is not None:
                            ik_pairs.append(pair)
                    if len(ik_pairs) >= MAX_IK_CANDIDATES_TO_CHECK * 2:
                        break
                if len(ik_pairs) >= MAX_IK_CANDIDATES_TO_CHECK * 2:
                    break
            if len(ik_pairs) >= MAX_IK_CANDIDATES_TO_CHECK * 2:
                break


def _solve_pregrasp(
    s: _GraspSearch,
    open_cand: IKSolution,
    j5_deg: float,
    open_off: float,
    tilts: List[float],
    *,
    pad_z_cm: Optional[float] = None,
) -> IKSolution:
    """3-5a 위 대기 자세: 측면 수평 파지는 방사 이격 대기 → 일반 파지는 손끝 기준 위 대기."""
    if s.spec.grasp_primitive == "side_enclose" and s.spec.insertion_dir_xy is not None:
        r_cm = math.hypot(s.tx, s.ty)
        ux, uy = float(s.spec.insertion_dir_xy[0]), float(s.spec.insertion_dir_xy[1])
        t_open = _signed_tilt(open_cand)
        side_tilts = [float(round(t_open) + dt) for dt in (0, -2, 2, -4, 4, -6, 6, -8, 8, -12, 12)]
        z_side = float(pad_z_cm) if pad_z_cm is not None else float(open_cand.tip_cm[2])
        dims = s.spec.cuboid_dims_cm
        yaw = s.spec.cuboid_yaw_deg
        xy = s.spec.top_clear_xy_cm or s.spec.target_xy_cm
        for dr in (5.5, 4.5, 3.5):
            r_pre = r_cm - dr
            if r_pre < 6.5:
                continue
            cand_pre = solve_continuous_pitch(
                round(ux * r_pre, 2),
                round(uy * r_pre, 2),
                z_side,
                profile=s.profile,
                preferred_mode="auto",
                j5_deg=j5_deg,
                gripper_deg=s.open_deg,
                pitch_candidates=side_tilts,
                pad_offset_cm=open_off,
                min_pad_low_cm=s.min_low_pad,
                min_servo_j34_deg=s.min_j34,
                preferred_tilt_deg=t_open,
            )
            if cand_pre is None:
                continue
            if dims is not None and yaw is not None:
                if not RigidCuboidBodyChecker.path_clear(
                    cand_pre.servo_deg,
                    open_cand.servo_deg,
                    s.open_deg,
                    float(xy[0]),
                    float(xy[1]),
                    float(yaw),
                    tuple(dims),
                ):
                    continue
                if OverhaulConfig.enabled("finger_path_check", True):
                    ok_f, _why_f = RigidCuboidBodyChecker.finger_path_clear(
                        cand_pre.servo_deg, open_cand.servo_deg, s.open_deg,
                        float(xy[0]), float(xy[1]), float(yaw), tuple(dims),
                    )
                    if not ok_f:
                        continue
            return cand_pre
        raise PlanError(f"측면 방사 이격 대기 IK 해 없음 (z={z_side:.1f}cm, J5={j5_deg}°)")

    actual_tip_z = float(open_cand.tip_cm[2])
    pre_z = max(
        actual_tip_z + s.settings.approach_above_tip_cm,
        float(s.target.height_cm) + s.settings.approach_clear_above_top_cm,
    )
    pref_tilt = _signed_tilt(open_cand)
    prefer_nonneg = (
        s.profile != "conservative" and s.settings.profile_fallback_server_check_profile == "conservative"
    )
    pre_cand = solve_continuous_pitch(
        s.tx,
        s.ty,
        pre_z,
        profile=s.profile,
        j5_deg=j5_deg,
        gripper_deg=s.open_deg,
        pitch_candidates=tilts,
        min_servo_j34_deg=s.min_j34,
        preferred_tilt_deg=pref_tilt,
        prefer_nonneg_j34=prefer_nonneg,
    )
    if pre_cand is None and open_off > 0.0:
        min_pre_pad_low = max(
            GRASP_MIN_PAD_LOW_LOW_LOAD_CM,
            float(s.target.height_cm) + PREGRASP_MIN_TOP_CLEAR_CM,
        )
        for dz_pre in PREGRASP_PAD_Z_EXTRA_CM:
            cand_pre = solve_continuous_pitch(
                s.tx,
                s.ty,
                pre_z + dz_pre,
                profile=s.profile,
                j5_deg=j5_deg,
                gripper_deg=s.open_deg,
                pitch_candidates=tilts,
                pad_offset_cm=open_off,
                min_pad_low_cm=min_pre_pad_low,
                min_servo_j34_deg=s.min_j34,
                preferred_tilt_deg=pref_tilt,
                prefer_nonneg_j34=prefer_nonneg,
            )
            if cand_pre is not None:
                pre_cand = cand_pre
                break
    if pre_cand is None:
        r_cm = math.hypot(s.tx, s.ty)
        if 1e-6 < r_cm < 12.0:
            ux, uy = s.tx / r_cm, s.ty / r_cm
            for dr in (1.5, 2.5, 3.5, 4.5):
                r_pre = r_cm + dr
                if r_pre > 15.0:
                    continue
                cand_pre = solve_continuous_pitch(
                    ux * r_pre,
                    uy * r_pre,
                    pre_z,
                    profile=s.profile,
                    j5_deg=j5_deg,
                    gripper_deg=s.open_deg,
                    pitch_candidates=tilts,
                    min_servo_j34_deg=s.min_j34,
                    preferred_tilt_deg=pref_tilt,
                    prefer_nonneg_j34=prefer_nonneg,
                )
                if cand_pre is not None:
                    pre_cand = cand_pre
                    break
    if pre_cand is None:
        raise PlanError(f"위 대기 IK 해 없음 (z={pre_z:.1f}cm, J5={j5_deg}°)")
    return pre_cand


def _plan_rim_insert(
    s: _GraspSearch,
    open_cand: IKSolution,
    closed_cand: IKSolution,
    pad_z_cand: float,
    j5_deg: float,
    open_off: float,
    tilts: List[float],
) -> Optional[Servo]:
    """3-5c 림 진입 대기 자세(삽입 방향이 있는 림 파지만): 입구 반대쪽으로 물러난 점에서 삽입 경로를 검사한다."""
    spec = s.spec
    if not (
        spec.grasp_primitive == "rim_pinch"
        and spec.insertion_dir_xy is not None
        and spec.mouth_xy_cm is not None
        and spec.bottom_xy_cm is not None
    ):
        return None
    in_x, in_y = float(spec.insertion_dir_xy[0]), float(spec.insertion_dir_xy[1])
    pi_x, pi_y = s.tx - MIN_RELOCATE_SHIFT_CM * in_x, s.ty - MIN_RELOCATE_SHIFT_CM * in_y
    if not (9.5 <= math.hypot(pi_x, pi_y) <= 24.8):
        return None
    pi_cand = solve_continuous_pitch(
        pi_x,
        pi_y,
        pad_z_cand + 1.2,
        profile=s.profile,
        j5_deg=j5_deg,
        gripper_deg=s.open_deg,
        pitch_candidates=tilts,
        pad_offset_cm=open_off,
        min_pad_low_cm=GRASP_MIN_PAD_LOW_LOW_LOAD_CM,
        min_servo_j34_deg=s.min_j34,
        preferred_tilt_deg=_signed_tilt(open_cand),
    )
    if pi_cand is None:
        return None
    rep_ins = check_rim_insertion_path(
        pi_cand.servo_deg,
        tuple(open_cand.servo_deg),
        tuple(closed_cand.servo_deg),
        mouth_xy_cm=spec.mouth_xy_cm,
        bottom_xy_cm=spec.bottom_xy_cm,
        cup_height_cm=float(s.target.height_cm),
        profile=s.profile,
        neighbors=s.others,
        cup_ends_cm=spec.cup_ends_cm,
    )
    if not rep_ins.ok:
        raise PlanError(f"림 삽입 검사 실패: {rep_ins.reason}")
    return tuple(pi_cand.servo_deg)


def _check_pick_segments(
    s: _GraspSearch,
    start_servo: Sequence[float],
    pre_cand: IKSolution,
    pre_insert_q: Optional[Servo],
    grasp_open_c: Servo,
    drop_cand: DropPlan,
    target_obs: Obstacle,
    *,
    object_obstacle_fn: Callable[..., Obstacle],
    check_fn: Callable[..., None] = _check,
) -> None:
    """3-5d 구간 안전 검사: 시작→위 대기(대상 포함) · 위 대기→림 진입 대기 또는 집기 · 후퇴→대기(놓인 대상 포함)."""
    placed_xy = drop_cand.target_xy_cm
    if drop_cand.orientation is not None:
        placed_xy = tuple(drop_cand.orientation["center_xy_cm"])
    placed_c = object_obstacle_fn(s.target, s.settings, x_cm=placed_xy[0], y_cm=placed_xy[1])
    retreat_q_c = drop_cand.waypoints_servo[3]
    park = tuple(s.settings.park_pose_deg)
    if s.regrasp_from_grasp:
        lift_q = tuple(pre_cand.servo_deg[:5]) + (float(start_servo[5]),)
        check_fn("재파지 상승", start_servo, lift_q, s.others, s.profile)
        check_fn("재파지 열기", lift_q, pre_cand.servo_deg, s.others, s.profile)
    else:
        check_fn("시작→위 대기", start_servo, pre_cand.servo_deg, s.others + (target_obs,), s.profile)
    if pre_insert_q is not None:
        check_fn("위 대기→림 진입 대기", pre_cand.servo_deg, pre_insert_q, s.others, s.profile)
    else:
        check_fn("위 대기→집기", pre_cand.servo_deg, grasp_open_c, s.others, s.profile)
    check_fn("후퇴→대기", retreat_q_c, park, s.others + (placed_c,), s.profile)


def _attached_for_drop(s: _GraspSearch, grasp_closed_c: Sequence[float]) -> Optional[AttachedObject]:
    """D2 부착물 검사·동적 운반 높이가 하나라도 켜졌을 때만 집은 물체 표본점을 만든다(기본 None = 기존 동작)."""
    if not (OverhaulConfig.enabled("held_object_sweep") or OverhaulConfig.enabled("dynamic_carry_height")):
        return None
    return AttachedObject.from_grasp(s.target, grasp_closed_c)


def _check_open_finger_descent(s: _GraspSearch, pre_cand: IKSolution, grasp_open_c: Sequence[float]) -> None:
    """직육면체(서 있는 종이팩) 상단/측면 파지: 위 대기→집기 하강 중 열린 손가락이 몸체를 뚫는지 FK로 검사(D1.1)."""
    spec = s.spec
    if spec.cuboid_dims_cm is None or spec.cuboid_yaw_deg is None or not OverhaulConfig.enabled("finger_path_check", True):
        return
    xy = spec.top_clear_xy_cm or spec.target_xy_cm
    ok, why = RigidCuboidBodyChecker.finger_path_clear(
        pre_cand.servo_deg, grasp_open_c, s.open_deg,
        float(xy[0]), float(xy[1]), float(spec.cuboid_yaw_deg), tuple(spec.cuboid_dims_cm),
    )
    if not ok:
        raise PlanError(f"위 대기→집기: {why}")


def _evaluate_candidate(
    s: _GraspSearch,
    pair: _IKPair,
    start_servo: Sequence[float],
    target_obs: Obstacle,
    *,
    object_obstacle_fn: Optional[Callable[..., Obstacle]] = None,
    check_fn: Callable[..., None] = _check,
) -> _Chosen:
    """3-5: IK 쌍 1개를 위 대기 → 놓기 계획 → 림 진입 대기 → 구간 안전 순으로 검사한다. 막히면 PlanError."""
    if object_obstacle_fn is None:
        from .stage_select import object_obstacle as object_obstacle_fn  # 지연 임포트로 모듈 계층 유지

    _, pad_z_cand, open_cand, mid_q_c, closed_cand = pair
    j5_deg = float(open_cand.real_deg[4])
    open_off = min(s.open_pad_cap, max(0.0, round(pad_z_cand - float(open_cand.tip_cm[2]), 2)))
    grasp_open_c = tuple(open_cand.servo_deg)
    grasp_closed_c = tuple(closed_cand.servo_deg)
    r_cm = math.hypot(s.tx, s.ty)
    t_ref = _signed_tilt(open_cand)
    min_t = NEAR_INWARD_TILT_MIN_DEG if r_cm < NEAR_RADIUS_CM else 0
    tilts = [
        float(t)
        for t in sorted(range(min_t, 85, 2), key=lambda t: abs(t - t_ref))
    ]
    pre_cand = _solve_pregrasp(s, open_cand, j5_deg, open_off, tilts, pad_z_cm=pad_z_cand)
    _check_open_finger_descent(s, pre_cand, grasp_open_c)
    if s.spec.check_descent_droop:
        # 하강 도착 자세가 실측 처짐(J2·고부하 J3/J4)만큼 내려가도 pad 0.2cm(safety.json)를 지키는지 확인한다.
        dj34_d = _droop_j34_for_load(s.settings, open_cand.shoulder_load)
        drooped_open = _drooped_pose(grasp_open_c, s.settings.j2_gravity_droop_deg, dj34_d)
        check_fn("처짐 하강 도착(열림)", drooped_open, drooped_open, s.others, s.profile, steps=1)

    # 집기 시점 물체 기하(장·단변, grasp_yaw, 중심↔집기점 오프셋)를 넘겨 놓인 뒤 OBB 기준으로 놓기 J5를 고른다.
    held = HeldObjectFootprint.from_detected(s.target, grasp_servo_deg=grasp_closed_c, grasp_xy_cm=(s.tx, s.ty))
    drop_cand = plan_center_drop(
        s.target.material,
        grasp_closed_c,
        neighbors=s.others,
        profile=s.profile,
        open_deg=s.open_deg,
        sheet_centers_cm=s.settings.sheet_centers_cm,
        held_footprint=held,
        attached=_attached_for_drop(s, grasp_closed_c),
    )
    if not drop_cand.ok:
        raise PlanError(f"놓기 계획 실패: {drop_cand.reason}")

    pre_insert_q = _plan_rim_insert(s, open_cand, closed_cand, pad_z_cand, j5_deg, open_off, tilts)
    _check_pick_segments(
        s,
        start_servo,
        pre_cand,
        pre_insert_q,
        grasp_open_c,
        drop_cand,
        target_obs,
        object_obstacle_fn=object_obstacle_fn,
        check_fn=check_fn,
    )
    return (
        float(closed_cand.tip_cm[2]),
        closed_cand,
        pre_cand,
        pre_insert_q,
        drop_cand,
        grasp_closed_c,
        grasp_open_c,
        mid_q_c,
        float(pad_z_cand),
    )


def _choose_candidate(
    s: _GraspSearch,
    ik_pairs: Sequence[_IKPair],
    start_servo: Sequence[float],
    target_obs: Obstacle,
    *,
    object_obstacle_fn: Optional[Callable[..., Obstacle]] = None,
    check_fn: Callable[..., None] = _check,
) -> _Chosen:
    """3-5: 비용 순 상위 후보부터 처음 통과한 것을 고른다. 모두 막히면 마지막 실패 사유로 PlanError."""
    unstable_reason: str | None = None
    eligible = 0
    for pair in ik_pairs:
        _, pad_z, _, _, closed = pair
        if s.outer_paper and not s.regrasp_from_grasp and _signed_tilt(closed) > _INWARD_PULL_TILT_DEG:
            pad_raise = round(pad_z - s.pad_z, 3)
            finger_dz = _finger_dz_cm(closed)
            if pad_raise >= _UNSTABLE_PAD_RAISE_CM or finger_dz > _MAX_FINGER_DZ_CM:
                unstable_reason = (
                    f"외곽 고경사 종이 파지 불안정(기울기 {_signed_tilt(closed):.2f}°, "
                    f"패드 상향 {pad_raise:.2f}cm, 양 패드 높이 차 {finger_dz:.2f}cm)"
                )
                continue
        if eligible >= MAX_IK_CANDIDATES_TO_CHECK:
            break
        eligible += 1
        try:
            return _evaluate_candidate(
                s,
                pair,
                start_servo,
                target_obs,
                object_obstacle_fn=object_obstacle_fn,
                check_fn=check_fn,
            )
        except PlanError as exc:
            s.last_err = str(exc)
    if unstable_reason is not None:
        # 원거리 종이는 기존 비파지 계획기가 후크를 먼저 시도하고 목표 반경·횟수 상한을 설정에서 읽는다.
        pull_r = float(s.settings.pull_into_workspace.get("target_radius_cm", 0.0))
        if s.spec.allow_inward_pull and 0.0 < pull_r <= _MAX_INWARD_PULL_TARGET_CM:
            raise RepositionRequired(replace(
                s.spec, grasp_primitive="reposition", reason=f"{unstable_reason} → 내향 끌어오기 우선",
            ))
        if eligible == 0:
            raise PlanError(unstable_reason)
    raise PlanError(s.last_err)


def _assemble_steps(chosen: _Chosen, park: Servo, regrasp_j6: Optional[float] = None) -> Tuple[MoveStep, ...]:
    """3-6: 위 대기 → (림 진입 대기) → 집기 하강 → (중간 닫기) → 닫기 → 들기 → 운반 → 놓는 높이 → 열기 → 후퇴 → 대기."""
    _tip_z0, _grasp, pregrasp, pre_insert_q, drop, grasp_closed, grasp_open, grasp_mid, _pad_z = chosen
    lift_q, above_q, drop_q, retreat_q = drop.waypoints_servo

    if regrasp_j6 is None:
        approach_steps: List[MoveStep] = [MoveStep("approach", "위 대기", tuple(pregrasp.servo_deg))]
        if pre_insert_q is not None:
            approach_steps.append(MoveStep("approach", "림 진입 대기", pre_insert_q))
        approach_steps.append(MoveStep("approach", "집기 하강", grasp_open))
    else:
        approach_steps = [
            MoveStep("grasp", "재파지 상승", tuple(pregrasp.servo_deg[:5]) + (float(regrasp_j6),)),
            MoveStep("grasp", "재파지 열기", tuple(pregrasp.servo_deg)),
        ]
        if pre_insert_q is not None:
            approach_steps.append(MoveStep("grasp", "재파지 림 진입 대기", pre_insert_q))
        approach_steps.append(MoveStep("grasp", "재파지 하강", grasp_open))

    grasp_seq: Tuple[MoveStep, ...] = (
        (
            MoveStep("grasp", "집게 중간 닫기", grasp_mid),
            MoveStep("grasp", "집게 닫기", grasp_closed, settle=True),
        )
        if grasp_mid is not None
        else (MoveStep("grasp", "집게 닫기", grasp_closed, settle=True),)
    )

    return tuple(approach_steps) + grasp_seq + (
        MoveStep("lift", "들기", tuple(lift_q)),
        MoveStep("carry", "색종이 위 운반", tuple(above_q)),
        MoveStep("drop", "놓는 높이 하강", tuple(drop_q)),
        MoveStep("drop", "집게 열기", tuple(drop.drop_open_servo), settle=True),
        MoveStep("retreat", "수직 후퇴", tuple(retreat_q)),
        MoveStep("retreat", "대기 자세", park),
    )

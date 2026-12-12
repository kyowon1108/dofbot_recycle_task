"""집기 쌍 탐색·안전 평가·명령 조립기(`ik_pair_solver.py`).

`stage_plan.py`에서 핵심 연속-피치 IK 쌍 탐색(탐욕 피치 / 공동 피치 Co-Solve /
비닐 단축 정렬 비대칭-Z 핀치-스쿱 / 세운 물체 손바닥 여유 / 위 대기 / 림 삽입 / 구간 검사)을
단일 책임 모듈로 분리한다. `stage_plan`에 대한 순환 참조가 없다.
단위: cm·서보도. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .config import get_arm_profile, load_json_config
from .drop_orientation import HeldObjectFootprint
from .grasp_policies import (
    AttachedObject,
    OverhaulConfig,
    PaperPackPolicy,
    RigidCuboidBodyChecker,
    TargetApproachGuard,
    VinylSteepWristFloorPolicy,
)
from .grasp_strategy import GraspTargetSpec, select_grasp_strategy
from .kinematics import (
    OFFSETS_DEG,
    TIP_CORR_CM,
    IKSolution,
    NEAR_INWARD_TILT_MIN_DEG,
    NEAR_RADIUS_CM,
    body_pts_m,
    fk_frames,
    grip_hull_m,
    pad_center_cm,
    pad_mid_offset_cm,
    solve_continuous_pitch,
    solution_with_gripper,
    solve_continuous_pitch_candidates,
    tcp_of,
    tip_state,
)
from .perception.arm_masker import servo_to_real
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
    DropInfeasible,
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
    drop_stage: Optional[str] = None  # 직전 후보의 놓기 단계 결과: None(놓기 전 실패)·"failed"·"ok"
    approach_via: Dict[int, Servo] = field(default_factory=dict)  # id(위 대기 IKSolution) → 높은 경유 자세(이웃 쓸림 회피)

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
    return _round_paper_j5_sweep(target, spec, settings.profile)


def _round_paper_j5_sweep(target: DetectedObject, spec: GraspTargetSpec, profile: str) -> GraspTargetSpec:
    """거의 둥근 종이공(mound): 기존 J5 후보 뒤에 일정 간격 J5를 덧붙인다(손가락 방향을 이웃 반대쪽으로 돌릴 여지).

    2026-12-11 16:35 라운드 재현: 종이공 옆 이웃 때문에 '집기 자세(열림) 이웃 충돌'로 계획 불가였지만 J5 160·170°는
    통과했다(기존 후보 90·45·135·4·180°에 없음). 공은 장단비가 1에 가까워 어느 J5로 잡아도 물림 폭이 거의 같다.
    설정 `materials.paper.round_ball_j5_sweep`(enabled·step_deg·max_aspect).
    """
    cfg = dict((load_json_config("orchestrator.json").get("materials") or {}).get("paper", {}).get("round_ball_j5_sweep") or {})
    if not cfg.get("enabled", False) or target.material != "paper" or target.posture not in ("mound", "mound_flat"):
        return spec
    if spec.grasp_primitive != "center_enclose" or spec.strict_j5:
        return spec
    w, l = sorted((float(target.width_cm), float(target.length_cm)))
    if w <= 0.0 or l / w > float(cfg.get("max_aspect", 1.3)):
        return spec
    lo, hi = (float(v) for v in get_arm_profile(profile)["limits"][4])
    off = float(OFFSETS_DEG[4])
    step = max(5.0, float(cfg.get("step_deg", 10.0)))
    extra = []
    deg = lo + off
    while deg - off <= hi + 1e-9:
        if all(abs(deg - float(c)) > step / 2.0 for c in (*spec.j5_candidates, *extra)):
            extra.append(round(deg, 2))
        deg += step
    if not extra:
        return spec
    return replace(spec, j5_candidates=tuple(spec.j5_candidates) + tuple(extra))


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
    if _task1_wide_side(target, spec) is not None:
        open_deg = _task1_wide_side(target, spec)[0]  # 세운 팩 옆잡기는 넓게 벌린다(사용자 지시)
    pad_z = spec.pad_z_cm
    j5_all = list(spec.j5_candidates)
    if spec.strict_j5:
        j5_groups = [j5_all]
    else:
        split_idx = max(1, min(len(j5_all), int(spec.n_aligned_j5))) if spec.n_aligned_j5 > 0 else len(j5_all)
        j5_groups = [j5_all[:split_idx]] + ([j5_all[split_idx:]] if split_idx < len(j5_all) else [])

    is_soft = (mat in COMPRESSIBLE_MATERIALS) and (not PaperPackPolicy.is_rigid_paper_pack(target))
    soft_j5_groups = [j5_all] if is_soft else j5_groups
    if spec.max_contact_pad_z_cm is not None:
        pad_tiers = ((float(settings.pad_mid_from_tip_cm),),)
    elif spec.level_side_tolerance_cm is not None:
        # 실제 패드 중심을 풀어야 한다. 손끝을 병 축에 맞추면 패드는 베이스 쪽에 남는다.
        pad_tiers = ((float(settings.pad_mid_from_tip_cm),),)
    elif spec.grasp_primitive == "side_enclose":
        pad_tiers: Tuple[Tuple[float, ...], ...] = ((0.0, 0.35),)
    else:
        pad_tiers = (
            (PAD_OFFSET_PRIMARY_CM, PAD_OFFSET_FALLBACK_CM)
            if float(settings.pad_mid_from_tip_cm) > 0.0
            else ((0.0,),)
        )
    min_j34 = CONSERVATIVE_MIN_J34_DEG if profile == "conservative" or spec.keep_conservative_j34 else 0.0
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
    in_place = _close_in_place(s)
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
        if in_place:
            # 제자리 닫기(2026-12-12 사용자 지시 '비닐·종이공도 빼'): 닫힌 스쿱 자세에서 팔은 그대로 두고 집게만 연 자세로
            # 내려간 뒤 집게만 닫는다. 열면 손끝이 짧아져 위로 물러나므로 바닥 쪽은 닫힌 자세 검사가 더 엄격하다.
            opened_ip = solution_with_gripper(closed_cand, s.open_deg, min_pad_low_cm=s.min_low_pad)
            if opened_ip is None:
                continue
            try:
                plan_close_fn(tuple(opened_ip.servo_deg), tuple(closed_cand.servo_deg), s.others, s.profile, None,
                              s.settings.j2_gravity_droop_deg, droop_j34_deg=dj34_v)
            except PlanError as exc:
                s.last_err = str(exc)
                continue
            cost_ip: Tuple[Any, ...] = (-1, 0.0, 0, round(float(closed_cand.tip_cm[2]), 3), float(closed_cand.shoulder_load))
            return (cost_ip, close_pz, opened_ip, None, closed_cand)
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


def _close_in_place(s: _GraspSearch) -> bool:
    """팔 고정·집게만 닫기(닫기 보상 생략) 대상인지. 설정 orchestrator.json close_in_place."""
    cfg = dict(getattr(s.settings, "close_in_place", {}) or {})
    if not bool(cfg.get("enabled", False)):
        return False
    if s.spec.grasp_primitive in tuple(cfg.get("primitives", ())):
        return True
    # 종이팩(carton)은 전략·자세와 상관없이 제자리 닫기(2026-12-12 누운 보라팩 사용자 지적).
    if str(getattr(s.target, "kind", "") or "") in tuple(cfg.get("kinds", ())):
        return True
    if str(getattr(s.target, "known_object", "") or "") in tuple(cfg.get("known_objects", ())):
        return True
    # 재질 단위(2026-12-12 플라스틱): 종류표 폴백은 kind를 비워 kinds 조건에 안 걸리므로 재질로도 고른다.
    if str(getattr(s.target, "material", "") or "") in tuple(cfg.get("materials", ())):
        return True
    # 멀리 있는 이름 확인 물체(야쿠르트 등): 비스듬히 잡을수록 닫기 보상이 팔을 로봇 쪽으로 빼므로 제자리 닫기.
    rule = dict(cfg.get("far_known_objects") or {}).get(str(getattr(s.target, "known_object", "") or ""))
    return bool(rule) and math.hypot(float(s.tx), float(s.ty)) >= float(rule["min_radius_cm"])


def _in_place_contact_j6(s: _GraspSearch, open_cand: IKSolution) -> float:
    """제자리 닫기에서 손가락이 물체에 처음 닿는 J6(물체를 잡으면 집게는 여기서 멈춘다).

    직육면체(팩)는 FK 닫힘선 방향 유효 폭, 그 밖(누운 원기둥 등)은 파지 사양 폭(지름)으로 구한다.
    """
    return contact_j6(s.spec, open_cand.real_deg[:5], s.open_deg, s.close_deg)


def contact_j6(spec: GraspTargetSpec, real_deg5: Sequence[float], open_deg: float, close_deg: float) -> float:
    """파지 사양과 팔 FK로 제자리 닫기의 첫 접촉 J6를 근사한다."""
    eff = spec.close_width_cm
    if spec.cuboid_dims_cm is not None and spec.cuboid_yaw_deg is not None:
        narrow, major, _ = spec.cuboid_dims_cm
        eff = PaperPackPolicy.fk_side_eff_width_cm(real_deg5, narrow, major, spec.cuboid_yaw_deg)
    if spec.near_carton_retry:
        # 넓은 열림의 간격은 확인값을 쓰되, 손끝 길이와 접촉 몸체는 가장 열린 실측 메시를 쓴다.
        eff = min(eff, finger_gap_cm(_near_carton_modeled_open()))
    try:
        j6 = float(close_angle_for_width(eff, 1.0))
    except (ValueError, TypeError):
        return float(close_deg)
    return min(max(j6, float(open_deg)), float(close_deg))


def _near_carton_modeled_open() -> float:
    return float(OverhaulConfig.section("paper_pack")["test2_lying_near"]["modeled_open_deg"])


def near_carton_open_limit_cm(open_deg: float) -> float:
    """열린 집게의 간격에서 기존 넓은 열림 여유를 뺀 허용 폭(cm)."""
    wide = OverhaulConfig.section("last_resort_wide_open")
    gap = finger_gap_cm(open_deg)
    if wide.get("enabled", False) and open_deg == float(wide["open_deg"]):
        gap = float(wide["gap_cm"])
    return gap - float(wide["real_margin_cm"])


def _top_clear_violation(s: _GraspSearch, open_cand: IKSolution, closed_cand: IKSolution) -> Optional[str]:
    """열린·닫힌 집기 자세 모두 직육면체 3D 몸체(우선) 또는 세운 원통 윗면 여유를 지키는지 본다."""
    if s.spec.cuboid_dims_cm is not None and s.spec.cuboid_yaw_deg is not None and _close_in_place(s):
        # 제자리 닫기: 팔이 움직이지 않으므로 닫힘 몸체 검사는 손가락이 팩에 닿는 J6에서 한다(끝까지 닫힌 빈손 모양이 아니라).
        xy = s.spec.top_clear_xy_cm or s.spec.target_xy_cm
        j6c = _in_place_contact_j6(s, open_cand)
        cnt = RigidCuboidBodyChecker.inside_count(
            closed_cand.real_deg[:5], j6c, float(xy[0]), float(xy[1]),
            float(s.spec.cuboid_yaw_deg), tuple(s.spec.cuboid_dims_cm),
        )
        return f"직육면체 몸체 침범(제자리 닫힘 접촉 J6 {j6c:.0f}°: 몸체 {cnt}점 충돌)" if cnt > 0 else None
    if s.spec.cuboid_dims_cm is not None and s.spec.cuboid_yaw_deg is not None:
        wide = _task1_wide_side(s.target, s.spec)
        if wide is not None and float(s.open_deg) < _GRIP_MODEL_MIN_J6 and bool(
            (OverhaulConfig.section("paper_pack").get("task1_side_wide_open") or {}).get("skip_open_body_check", False)
        ):
            # 집게 메시(gripper_geom.npz)는 J6 30° 미만 자료가 없어 5°도 30° 모양으로 계산된다(실제보다 좁게 열림).
            # 넓은 열림 옆잡기는 '열림' 침범 검사를 건너뛰고 '닫힘' 자세만 검사한다(2026-12-11 사용자 지시: 딱 붙어서 닫기).
            xy = s.spec.top_clear_xy_cm or s.spec.target_xy_cm
            cnt = RigidCuboidBodyChecker.inside_count(
                closed_cand.real_deg[:5], s.close_deg, float(xy[0]), float(xy[1]),
                float(s.spec.cuboid_yaw_deg), tuple(s.spec.cuboid_dims_cm),
            )
            return f"직육면체 몸체 침범(닫힘: 몸체 {cnt}점 충돌)" if cnt > 0 else None
        return RigidCuboidBodyChecker.violation(s.spec, open_cand, closed_cand, s.open_deg, s.close_deg)
    need = s.spec.top_clear_min_z_cm
    if need is None:
        return None
    for label, cand, j6 in (("열림", open_cand, s.open_deg), ("닫힘", closed_cand, s.close_deg)):
        low = _top_clear_low_z(s.spec, cand, j6)
        if low is not None and low < float(need):
            return f"손바닥 윗면 여유 부족({label}: 몸체 최저 {low:.2f}cm < {float(need):.2f}cm)"
    return None


_GRIP_MODEL_MIN_J6 = 30.0  # gripper_geom.npz 의 최소 J6 격자(그 아래는 30° 모양으로 계산됨)


def _task1_wide_side(target: DetectedObject, spec: GraspTargetSpec) -> Optional[Tuple[float, float]]:
    """Task1 세운 종이팩 옆잡기면 넓은 열림 `(J6, 간격)`을, 아니면 None을 돌려준다."""
    if (
        spec.grasp_primitive != "side_enclose" or getattr(target, "known_object", "") != "paper_pack"
        or target.posture not in ("standing", "upright")
        or tuple(round(float(j), 2) for j in spec.j5_candidates) != (90.0,)  # 회전 J5 예비 후보는 보통 열림
    ):
        return None
    return PaperPackPolicy.task1_side_wide_open()


def _side_fk_width_violation(s: _GraspSearch, open_cand: IKSolution) -> Optional[str]:
    """측면 파지(직육면체)의 실제 FK 닫힘 축 유효 폭이 열림 내폭 - 여유를 넘으면 사유 문자열(J5 회전 확장 검증)."""
    if s.spec.grasp_primitive != "side_enclose" or s.spec.cuboid_dims_cm is None or s.spec.cuboid_yaw_deg is None:
        return None
    narrow, major = float(s.spec.cuboid_dims_cm[0]), float(s.spec.cuboid_dims_cm[1])
    eff = PaperPackPolicy.fk_side_eff_width_cm(open_cand.real_deg[:5], narrow, major, float(s.spec.cuboid_yaw_deg))
    gap = finger_gap_cm(s.open_deg)
    wide = PaperPackPolicy.task1_side_wide_open()
    if wide is not None and abs(float(s.open_deg) - wide[0]) < 1e-6:
        gap = max(gap, wide[1])
    limit = gap - PaperPackPolicy.side_eff_margin_cm()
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
    side_pitches: Optional[Sequence[float]] = None,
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
        if (pad_limit := s.spec.max_contact_pad_z_cm) is not None:
            engagement = float(OverhaulConfig.section("paper_pack")["test2_lying"]["min_pad_engagement_cm"])
            pads = PaperPackPolicy.contact_pad_centers_cm(
                open_cand.real_deg[:5], _in_place_contact_j6(s, open_cand), engagement,
            )
            pad_high = float(pads[:, 2].max())
            if pad_high > pad_limit:
                return None, f"접촉 패드 높이 {pad_high:.2f}cm > 낮은 옆면 상한 {pad_limit:.2f}cm"
        if s.spec.near_carton_retry:
            frame, _ = fk_frames(open_cand.real_deg[:5])
            ax, ay = frame[:2, 0]
            projected_open = near_carton_open_limit_cm(s.open_deg) * math.hypot(ax, ay)
            yaw = math.degrees(math.atan2(ay, ax))
            narrow, major, _ = s.spec.cuboid_dims_cm
            needed = PaperPackPolicy.eff_width_cm(narrow, major, yaw, s.spec.cuboid_yaw_deg)
            if needed > projected_open:
                return None, f"누운 팩 FK 유효 폭 {needed:.2f}cm > 열린 집게 수평 여유 {projected_open:.2f}cm"
        if s.spec.level_side_tolerance_cm is not None:
            pitch_limit = s.spec.level_side_max_pitch_deviation_deg
            if any(abs(q.signed_tilt_deg - 90.0) > pitch_limit for q in (open_cand, closed_cand)):
                return None, "집게 실제 피치가 수평 허용 구간 밖"
            x, y, z = pad_center_cm(closed_cand.real_deg, close_off)
            if math.dist((x - TIP_CORR_CM[0], y - TIP_CORR_CM[1], z), (s.tx, s.ty, pad_z_cand)) > s.spec.level_side_tolerance_cm:
                return None, "닫힌 패드 중앙이 병 축에서 벗어남"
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

    close_in_place = _close_in_place(s)

    def _in_place_closed(open_cand: IKSolution) -> Optional[IKSolution]:
        # 제자리 닫기: 팔은 열린 자세 그대로, 집게(J6)만 닫는다(닫기 보상으로 팔이 뒤로 빠지며 팩을 놓치는 것 방지).
        return solution_with_gripper(open_cand, s.close_deg, min_pad_low_cm=s.min_low_pad)

    dims = s.spec.cuboid_dims_cm
    if s.spec.max_contact_pad_z_cm is not None and dims is not None and close_in_place:
        # 누운 팩은 접촉 J6의 실제 패드 오프셋으로 먼저 푼다. 저상 목표를 열린 J6의 더 짧은 TCP로
        # 먼저 풀면 바닥 검사 때문에 좋은 접촉 자세까지 사라지거나 후보가 패드 대신 손끝으로 올라간다.
        width = min(dims[:2])
        if s.spec.near_carton_retry:
            width = min(width, finger_gap_cm(_near_carton_modeled_open()))
        j6_seed = min(s.close_deg, max(s.open_deg, close_angle_for_width(width, 1.0)))
        max_offset = s.settings.pad_mid_from_tip_cm
        contacts = solve_continuous_pitch_candidates(
            s.tx, s.ty, pad_z_cand, profile=s.profile, j5_deg=j5_deg, gripper_deg=j6_seed,
            pad_offset_cm=pad_mid_offset_cm(j6_seed, max_offset), min_pad_low_cm=s.min_low_pad,
            min_servo_j34_deg=s.min_j34, preferred_tilt_deg=0.0,
        )
        if s.spec.near_carton_retry:
            contacts.sort(key=lambda item: abs(item[1].signed_tilt_deg))
        last_err = None
        for _, seed in contacts:
            j6_contact = _in_place_contact_j6(s, seed)
            contact = solution_with_gripper(seed, j6_contact, min_pad_low_cm=s.min_low_pad)
            opened = solution_with_gripper(seed, s.open_deg, min_pad_low_cm=s.min_low_pad)
            closed = _in_place_closed(seed)
            if contact is None or opened is None or closed is None:
                continue
            pair, err = _eval_pair("auto", opened, closed, ())
            if pair is not None:
                return pair
            last_err = err or last_err
        if last_err is not None:
            s.last_err = last_err
        return None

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
            pitch_candidates=(side_pitches or list(range(95, 34, -2))) if is_side else None,
            pad_offset_cm=open_off,
            min_pad_low_cm=s.min_low_pad,
            min_servo_j34_deg=s.min_j34,
            preferred_tilt_deg=85.0 if is_side else None,
        )
        if open_cand is None:
            return None, None
        if close_in_place:
            # 제자리 닫기: 손가락이 팩에 닿는 J6에서 패드가 목표점에 오도록 팔 자세를 풀고, 그 팔 자세로 열고 닫는다.
            j6c = _in_place_contact_j6(s, open_cand)
            t_sig = _signed_tilt(open_cand)
            contact = solve_continuous_pitch(
                s.tx, s.ty, pad_z_cand, profile=s.profile, preferred_mode="auto" if is_side else pref_mode,
                j5_deg=j5_deg, gripper_deg=j6c,
                pitch_candidates=[float(round(t_sig) + dt) for dt in (0, -2, 2, -4, 4, -6, 6)],
                pad_offset_cm=open_off, min_pad_low_cm=s.min_low_pad, min_servo_j34_deg=s.min_j34,
                preferred_tilt_deg=t_sig,
            )
            if contact is None:
                return None, None
            open_ip = solution_with_gripper(contact, s.open_deg, min_pad_low_cm=s.min_low_pad)
            closed_ip = _in_place_closed(contact)
            if open_ip is None or closed_ip is None:
                return None, None
            return _eval_pair("auto" if is_side else pref_mode, open_ip, closed_ip, [round(t_sig)])
        t_open_signed = _signed_tilt(open_cand)
        close_tilts = (
            (side_pitches or [float(round(t_open_signed) + dt) for dt in (0, -2, 2, -4, 4, -6, 6)])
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
        if close_in_place:
            return _try_mode(pref_mode)  # 제자리 닫기는 닫힘 기울기를 따로 풀지 않는다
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


def soft_ball_pad_cap_cm(target: Any) -> Optional[float]:
    """구긴 종이공(말랑한 mound)의 패드 높이 상한(cm). 해당 없으면 None.

    2026-12-11 실기: 이웃 회피로 패드가 1.5→3.3cm로 올라가 공 윗부분만 집혀 놓치기 실패.
    사용자 지시("과감하게 아래로")로 `configs/orchestrator.json` materials.paper.mound_max_pad_z_cm 이상은
    올리지 않고, 못 풀면 재배치·다른 대상으로 넘긴다.
    """
    if str(getattr(target, "material", "")) != "paper" or PaperPackPolicy.is_rigid_paper_pack(target):
        return None
    cap = (load_json_config("orchestrator.json").get("materials", {}).get("paper", {}) or {}).get("mound_max_pad_z_cm")
    return None if cap is None else float(cap)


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
        soft_cap = soft_ball_pad_cap_cm(s.target)
        for j5_group in s.soft_j5_groups:
            for dz in s.settings.grasp_z_raise_steps_cm:
                pad_z_cand = s.pad_z + dz
                if is_lying_pack and pad_z_cand > float(s.target.height_cm) - 0.5:
                    continue
                if soft_cap is not None and pad_z_cand > soft_cap:
                    continue
                for j5_deg in j5_group:
                    for pad_off in pad_tier:
                        if s.spec.level_side_tolerance_cm is not None:
                            # 기존 연속 피치 해상도를 사용한다. 서로 다른 피치는 이후 3D 놓기까지 각각 확인한다.
                            # 입력 피치는 J1 기울기로 실제 피치와 다르다. 입력에 같은 폭의 여유를 두고 실제 FK로 제한한다.
                            half_range = math.ceil(2 * s.spec.level_side_max_pitch_deviation_deg)
                            for pitch in sorted(range(90 - half_range, 91 + half_range), key=lambda t: abs(t - 90)):
                                pair = _general_pair(
                                    s, tier_idx, dz, pad_z_cand, j5_deg, pad_off,
                                    plan_close_fn=plan_close_fn, side_pitches=(float(pitch),),
                                )
                                if pair is not None:
                                    ik_pairs.append(((dz, pitch), *pair[1:]))
                                    if len(ik_pairs) >= MAX_IK_CANDIDATES_TO_CHECK:
                                        break
                            continue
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


def _axial_cfg() -> Mapping[str, Any]:
    return dict(load_json_config("orchestrator.json").get("axial_approach") or {})


def _line_deviation_cm(q0: Sequence[float], q1: Sequence[float], samples: int = 9) -> float:
    """관절 보간 q0→q1 동안 손끝이 두 끝점을 잇는 직선에서 벗어나는 최대 거리(cm)."""
    p0 = tip_state(servo_to_real(list(q0)))[0] * 100.0
    p1 = tip_state(servo_to_real(list(q1)))[0] * 100.0
    seg = p1 - p0
    n2 = float(seg @ seg) or 1e-9
    worst = 0.0
    for k in range(1, samples):
        t = k / samples
        q = [a + (b - a) * t for a, b in zip(q0, q1)]
        p = tip_state(servo_to_real(q))[0] * 100.0
        u = min(1.0, max(0.0, float((p - p0) @ seg) / n2))
        worst = max(worst, float(((p - p0) - u * seg) @ ((p - p0) - u * seg)) ** 0.5)
    return worst


def _solve_axial_pregrasp(
    s: _GraspSearch,
    open_cand: IKSolution,
    j5_deg: float,
    open_off: float,
    pad_z_cm: Optional[float],
) -> Optional[IKSolution]:
    """집기 자세와 같은 기울기·J5로 집게 축을 따라 뒤로 물러난 위 대기(2026-12-11 실기).

    손끝 수직 위 대기에서 기울어진 집기 자세로 관절 보간하면 손목이 13~34° 돌며 호를 그려 집게 아랫부분이
    비닐을 먼저 쳤다(20261211_171447 vinyl 밀어냄, 171522 윗부분 겨우 집음). 같은 기울기 축 방향 후퇴점이면
    하강이 집게 축을 따라 거의 직선이 된다. 직선 이탈이 `max_line_dev_cm` 이하인 해만 쓰고, 없으면 기존 수직 위 대기.
    설정: `configs/orchestrator.json` axial_approach.
    """
    cfg = _axial_cfg()
    if not cfg.get("enabled", False) or pad_z_cm is None:
        return None
    if s.spec.grasp_primitive == "taper_body_enclose" and getattr(s.spec, "cup_posture", "") == "lying":
        return None  # 누운 컵 몸통 감싸기는 컵 바로 위에서 수직 하강(사용자 지시 2026-12-11, 인형뽑기 방식)
    tilt = _signed_tilt(open_cand)
    if abs(tilt) < float(cfg.get("min_tilt_deg", 12.0)):
        return None  # 거의 수직이면 기존 수직 위 대기가 곧 축 방향이다
    _tip, tool_dir, _t = tip_state(open_cand.real_deg)
    min_rise = float(cfg.get("min_rise_cm", 2.5))
    max_dev = float(cfg.get("max_line_dev_cm", 0.8))
    for back in cfg.get("back_off_cm", (6.0, 5.0, 4.0)):
        dx, dy, dz = (-float(back) * float(v) for v in tool_dir)
        if dz < min_rise:
            continue
        cand = solve_continuous_pitch(
            s.tx + dx,
            s.ty + dy,
            float(pad_z_cm) + dz,
            profile=s.profile,
            j5_deg=j5_deg,
            gripper_deg=s.open_deg,
            pitch_candidates=[float(round(tilt) + d) for d in (0, -1, 1, -2, 2, -3, 3)],
            pad_offset_cm=open_off,
            min_servo_j34_deg=s.min_j34,
            preferred_tilt_deg=tilt,
        )
        if cand is None:
            continue
        if _line_deviation_cm(cand.servo_deg, open_cand.servo_deg) <= max_dev:
            return cand
    return None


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
            if s.spec.level_side_tolerance_cm is not None and not _level_side_path_ok(
                s, cand_pre.servo_deg, open_cand.servo_deg, z_side,
            ):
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

    axial = _solve_axial_pregrasp(s, open_cand, j5_deg, open_off, pad_z_cm)
    if axial is not None:
        return axial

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


def _rim_insert_axial(
    s: _GraspSearch,
    open_cand: IKSolution,
    closed_cand: IKSolution,
    pad_z_cand: float,
    j5_deg: float,
    open_off: float,
) -> Optional[Servo]:
    """림 진입 대기를 집기 자세와 같은 기울기로 집게 축 뒤쪽에 둔다(2026-12-11 실기: 수평 진입이 기울기 40→48°로 바뀌며
    집게 윗부분이 누운 요플레를 밀었다). 축 방향 진입 경로도 `check_rim_insertion_path`로 같은 검사를 한다. 없으면 None."""
    cfg = _axial_cfg()
    if not cfg.get("enabled", False):
        return None
    spec = s.spec
    tilt = _signed_tilt(open_cand)
    _tip, tool_dir, _t = tip_state(open_cand.real_deg)
    for back in cfg.get("rim_back_off_cm", (3.0, 2.5, 2.0)):
        dx, dy, dz = (-float(back) * float(v) for v in tool_dir)
        cand = solve_continuous_pitch(
            s.tx + dx, s.ty + dy, float(pad_z_cand) + dz,
            profile=s.profile, j5_deg=j5_deg, gripper_deg=s.open_deg,
            pitch_candidates=[float(round(tilt) + d) for d in (0, -1, 1, -2, 2)],
            pad_offset_cm=open_off, min_pad_low_cm=GRASP_MIN_PAD_LOW_LOW_LOAD_CM,
            min_servo_j34_deg=s.min_j34, preferred_tilt_deg=tilt,
        )
        if cand is None or _line_deviation_cm(cand.servo_deg, open_cand.servo_deg) > float(cfg.get("max_line_dev_cm", 0.8)):
            continue
        rep = check_rim_insertion_path(
            cand.servo_deg, tuple(open_cand.servo_deg), tuple(closed_cand.servo_deg),
            mouth_xy_cm=spec.mouth_xy_cm, bottom_xy_cm=spec.bottom_xy_cm,
            cup_height_cm=float(s.target.height_cm), profile=s.profile, neighbors=s.others,
            cup_ends_cm=spec.cup_ends_cm,
        )
        if rep.ok:
            return tuple(cand.servo_deg)
    return None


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
    axial = _rim_insert_axial(s, open_cand, closed_cand, pad_z_cand, j5_deg, open_off)
    if axial is not None:
        return axial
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
        try:
            check_fn("시작→위 대기", start_servo, pre_cand.servo_deg, s.others + (target_obs,), s.profile)
        except PlanError as exc:
            via = _approach_via_pose(s, pre_cand, drop_cand)
            if via is None or "이웃" not in str(exc):
                raise
            # 대기→위 대기 직선 경로가 이웃(세운 팩 등)을 쓸면: 대상 위 높은 자세(들기 자세)로 먼저 간 뒤 내려간다.
            check_fn("시작→높은 위 대기", start_servo, via, s.others + (target_obs,), s.profile)
            check_fn("높은 위 대기→위 대기", via, pre_cand.servo_deg, s.others + (target_obs,), s.profile)
            s.approach_via[id(pre_cand)] = via
    if pre_insert_q is not None:
        check_fn("위 대기→림 진입 대기", pre_cand.servo_deg, pre_insert_q, s.others, s.profile)
    else:
        check_fn("위 대기→집기", pre_cand.servo_deg, grasp_open_c, s.others, s.profile)
    check_fn("후퇴→대기", retreat_q_c, park, s.others + (placed_c,), s.profile)


def _lying_release_kwargs(s: _GraspSearch) -> dict:
    """누운 딱딱한 물체 놓기(친구 조 원리): 판 바로 위로 맞춰 내리고 활짝 열기. 설정 orchestrator.json lying_release."""
    cfg = dict(getattr(s.settings, "lying_release", {}) or {})
    if (not cfg.get("enabled", False) or s.spec.upright_drop_max_tilt_deg is not None
            or s.target.posture not in tuple(cfg.get("postures", ()))
            or s.target.material not in tuple(cfg.get("materials", ()))):
        return {}
    out: dict = {"release_open_deg": float(cfg.get("open_deg", 5.0))}
    if cfg.get("level_clear_cm") is not None:
        out["level_release_clear_cm"] = float(cfg["level_clear_cm"])
    if cfg.get("axial_retreat_cm"):
        out["release_retreat_cm"] = tuple(float(v) for v in cfg["axial_retreat_cm"])
    return out


def _approach_via_pose(s: _GraspSearch, pre_cand: IKSolution, drop_cand: DropPlan) -> Optional[Servo]:
    """접근 경유 자세: 이 후보의 들기 자세(집기점 위 운반 높이)에서 집게만 위 대기 열림으로. 설정 orchestrator.json approach_via_lift."""
    cfg = dict(getattr(s.settings, "approach_via_lift", {}) or {})
    if not cfg.get("enabled", False) or not drop_cand.waypoints_servo:
        return None
    lift_q = tuple(drop_cand.waypoints_servo[0])
    return tuple(float(v) for v in lift_q[:5]) + (float(pre_cand.servo_deg[5]),)


def _attached_for_drop(s: _GraspSearch, grasp_closed_c: Sequence[float]) -> Optional[AttachedObject]:
    """D2 부착물 검사·동적 운반 높이가 하나라도 켜졌을 때만 집은 물체 표본점을 만든다(기본 None = 기존 동작)."""
    if s.spec.upright_drop_max_tilt_deg is not None:
        # 놓기 자세에서는 가상 부풀림이 아닌 병의 실제 규격으로 바닥을 맞춘다.
        return AttachedObject.from_grasp(s.target, grasp_closed_c, xy_inflate_cm=0.0)
    if not (OverhaulConfig.enabled("held_object_sweep") or OverhaulConfig.enabled("dynamic_carry_height")):
        return None
    return AttachedObject.from_grasp(s.target, grasp_closed_c)


def _level_side_path_ok(s: _GraspSearch, a: Servo, b: Servo, z: float) -> bool:
    """열린 패드 중앙의 마지막 진입이 낮은 방사 직선에 머무는지 관절 보간 FK로 검사한다."""
    ux, uy = s.spec.insertion_dir_xy
    tol = s.spec.level_side_tolerance_cm
    radius = math.hypot(s.tx, s.ty)
    bottle_r = 0.5 * max(s.target.width_cm, s.target.length_cm)
    previous_r = 0.0
    for i in range(31):
        q = tuple(q0 + (q1 - q0) * i / 30 for q0, q1 in zip(a, b))
        x, y, pz = pad_center_cm(servo_to_real(q), s.open_pad_cap)
        x, y = x - TIP_CORR_CM[0], y - TIP_CORR_CM[1]
        r = x * ux + y * uy
        if math.hypot(x * uy - y * ux, pz - z) > tol or not previous_r - tol <= r <= radius + tol:
            return False
        previous_r = r
        real = servo_to_real(q)
        _, d, tilt = tip_state(real)
        if (float(d[0]) * ux + float(d[1]) * uy <= 0.0
                or abs(float(d[0]) * uy - float(d[1]) * ux) * tcp_of(real[5]) * 100.0 > tol
                or abs(tilt - 90.0) > s.spec.level_side_max_pitch_deviation_deg):
            return False
        frame, _ = fk_frames(real[:5])
        # 원통 침범을 검사한다. 검출 표면 부근의 모델 오차는 경로 허용치만큼만 뺀다.
        pts = (grip_hull_m(real[5]) @ frame[:3, :3].T + frame[:3, 3]) * 100.0
        dx, dy = pts[:, 0] - TIP_CORR_CM[0] - s.tx, pts[:, 1] - TIP_CORR_CM[1] - s.ty
        if ((dx**2 + dy**2 < (bottle_r - tol)**2) & (pts[:, 2] >= 0.0) & (pts[:, 2] <= s.target.height_cm)).any():
            return False
    return math.dist((x, y, pz), (s.tx, s.ty, z)) <= tol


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


def _check_near_carton_descent(
    s: _GraspSearch, pre: IKSolution, opened: IKSolution, check_fn: Callable[..., None],
) -> None:
    _check_open_finger_descent(s, pre, opened.servo_deg)
    spec = s.spec
    cx, cy = spec.top_clear_xy_cm or spec.target_xy_cm
    if not RigidCuboidBodyChecker.path_clear(
        pre.servo_deg, opened.servo_deg, s.open_deg, cx, cy, spec.cuboid_yaw_deg, spec.cuboid_dims_cm,
    ):
        raise PlanError("위 대기→집기: 집게 몸체 직육면체 침범")
    check_fn("위 대기→집기", pre.servo_deg, opened.servo_deg, s.others, s.profile)


def _near_carton_pregrasp(
    s: _GraspSearch, opened: IKSolution, j5_deg: float, check_fn: Callable[..., None],
) -> IKSolution:
    """같은 열린 집기 자세에 이르는 위 대기 위치와 기울기를 다시 찾는다."""
    cfg = OverhaulConfig.section("paper_pack")["test2_lying_near"]
    r = math.hypot(s.tx, s.ty)
    if r == 0.0:
        raise PlanError("근거리 누운 팩: 위 대기 이격 방향 없음")
    tip_z = max(opened.tip_cm[2] + s.settings.approach_above_tip_cm,
                s.target.height_cm + s.settings.approach_clear_above_top_cm)
    tilt = _signed_tilt(opened)
    pitches = tuple(tilt + float(d) for d in cfg["pregrasp_tilt_offsets_deg"])
    blocker: str | None = None
    for rise in cfg["pregrasp_extra_height_cm"]:
        for offset in cfg["pregrasp_radial_offsets_cm"]:
            scale = 1.0 + float(offset) / r
            candidates = solve_continuous_pitch_candidates(
                s.tx * scale, s.ty * scale, tip_z + float(rise),
                profile=s.profile, j5_deg=j5_deg, gripper_deg=s.open_deg,
                pitch_candidates=pitches, min_servo_j34_deg=s.min_j34,
                min_pad_low_cm=s.min_low_pad, preferred_tilt_deg=tilt,
            )
            for _, pre in candidates:
                try:
                    _check_near_carton_descent(s, pre, opened, check_fn)
                except PlanError as exc:
                    if "이웃" in str(exc):
                        blocker = str(exc)
                    continue
                return pre
    detail = f" ({blocker})" if blocker else ""
    raise PlanError(f"근거리 누운 팩 위 대기→집기: 이격·기울기 후보에도 무충돌 하강 해 없음{detail}")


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
    open_off = (
        s.open_pad_cap if s.spec.level_side_tolerance_cm is not None
        else min(s.open_pad_cap, max(0.0, round(pad_z_cand - float(open_cand.tip_cm[2]), 2)))
    )
    grasp_open_c = tuple(open_cand.servo_deg)
    grasp_closed_c = tuple(closed_cand.servo_deg)
    r_cm = math.hypot(s.tx, s.ty)
    t_ref = _signed_tilt(open_cand)
    min_t = NEAR_INWARD_TILT_MIN_DEG if r_cm < NEAR_RADIUS_CM else 0
    tilts = [
        float(t)
        for t in sorted(range(min_t, 85, 2), key=lambda t: abs(t - t_ref))
    ]
    try:
        pre_cand = _solve_pregrasp(s, open_cand, j5_deg, open_off, tilts, pad_z_cm=pad_z_cand)
        if s.spec.near_carton_retry:
            _check_near_carton_descent(s, pre_cand, open_cand, check_fn)
        else:
            _check_open_finger_descent(s, pre_cand, grasp_open_c)
    except PlanError as exc:
        if not s.spec.near_carton_retry:
            raise
        try:
            pre_cand = _near_carton_pregrasp(s, open_cand, j5_deg, check_fn)
        except PlanError as retry_exc:
            raise PlanError(f"{exc} / {retry_exc}") from retry_exc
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
        drop_above_grasp_tip_cm=s.settings.task1_drop_above_cm,
        held_footprint=held,
        attached=_attached_for_drop(s, grasp_closed_c),
        allow_collision_fallback=bool(
            dict(getattr(s.settings, "neighbor_contact_ok", {}) or {}).get("allow_collision_fallback", True)),
        **({"upright_max_tilt_deg": s.spec.upright_drop_max_tilt_deg}
           if s.spec.upright_drop_max_tilt_deg is not None else {}),
        **_lying_release_kwargs(s),
    )
    if not drop_cand.ok:
        s.drop_stage = "failed"
        blockers = tuple(getattr(drop_cand, "_blockers", ()) or ())
        who = (" (막은 " + ", ".join(f"이웃 '{n}'" for n in blockers) + ")") if blockers else ""
        raise PlanError(f"놓기 계획 실패: {drop_cand.reason}{who}")
    s.drop_stage = "ok"

    pre_insert_q = _plan_rim_insert(s, open_cand, closed_cand, pad_z_cand, j5_deg, open_off, tilts)
    _guard_candidate_approach(s, pre_cand, pre_insert_q, grasp_open_c)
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


def _guard_candidate_approach(
    s: _GraspSearch,
    pre_cand: IKSolution,
    pre_insert_q: Optional[Servo],
    grasp_open_c: Servo,
) -> None:
    """후보 단위 대상 접근 가드(`TargetApproachGuard`). 막히면 PlanError로 다음 IK 후보를 보게 한다.

    2026-12-11 Codex 6종 검토 공통 P0: 가드가 `plan_pick` 사후에만 있어 (1) Task1 이름 경로·R12 직접 경로에는 적용되지
    않았고 (2) 걸리면 다음 IK 후보 대신 전략 전체를 버렸다. 모든 경로가 지나는 후보 평가 안에서 검사한다.
    재파지(제자리 다시 잡기) 단계는 접근 단계가 아니어서 사후 가드와 같게 제외한다.
    """
    if s.regrasp_from_grasp:
        return
    deep = dict((dict(getattr(s.settings, "lying_body_enclose_min_tilt", {}) or {})).get("reproduce_deep_middle") or {})
    if (deep.get("enabled", False) and deep.get("skip_target_approach_guard", False)
            and s.spec.grasp_primitive == "taper_body_enclose" and "깊게" in str(s.spec.reason)):
        return  # 깊은 가운데 파지 재현 비교(2026-12-11 사용자 지시): 컵 접근 가드 없이 위에서 내려와 닫는다
    steps = [MoveStep("approach", "위 대기", tuple(pre_cand.servo_deg))]
    if pre_insert_q is not None:
        steps.append(MoveStep("approach", "림 진입 대기", tuple(pre_insert_q)))
    steps.append(MoveStep("approach", "집기 하강", tuple(grasp_open_c)))
    why = TargetApproachGuard.violation(SimpleNamespace(steps=steps, spec=s.spec), s.target, s.spec, None)
    if why is not None:
        raise PlanError(f"접근 가드: {why}")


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
    # 놓기 조기 포기: 놓기는 집기 후보마다 J5·높이를 스스로 다시 탐색하므로, 연속 N개가 놓기에서 막히고 놓기를
    # 통과한 후보가 하나도 없으면 놓을 자리 자체가 막힌 것으로 본다(설정 orchestrator.json drop_fail_fast).
    ff_cfg = dict(getattr(s.settings, "drop_fail_fast", {}) or {})
    ff_limit = int(ff_cfg.get("consecutive_drop_failures", 0)) if ff_cfg.get("enabled", False) else 0
    drop_fail_run = 0
    drop_ever_ok = False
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
        s.drop_stage = None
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
            if getattr(s, "drop_stage", None) == "failed":
                drop_fail_run += 1
                if ff_limit > 0 and not drop_ever_ok and drop_fail_run >= ff_limit:
                    raise DropInfeasible(f"{s.last_err} (집기 후보 {drop_fail_run}개 연속 놓기 막힘 → 조기 포기)") from exc
            elif getattr(s, "drop_stage", None) == "ok":
                drop_ever_ok = True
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


def _assemble_steps(
    chosen: _Chosen,
    park: Servo,
    regrasp_j6: Optional[float] = None,
    lying_place: Optional[Mapping[str, Any]] = None,
    approach_via: Optional[Servo] = None,
) -> Tuple[MoveStep, ...]:
    """3-6: 위 대기 → (림 진입 대기) → 집기 하강 → (중간 닫기) → 닫기 → 들기 → 운반 → 놓는 높이 → 열기 → 후퇴 → 대기."""
    _tip_z0, _grasp, pregrasp, pre_insert_q, drop, grasp_closed, grasp_open, grasp_mid, _pad_z = chosen
    lift_q, above_q, drop_q, retreat_q = drop.waypoints_servo

    if regrasp_j6 is None:
        approach_steps: List[MoveStep] = (
            [MoveStep("approach", "높은 위 대기", tuple(approach_via))] if approach_via is not None else []
        ) + [MoveStep("approach", "위 대기", tuple(pregrasp.servo_deg))]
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

    if lying_place is not None:
        # 누운 컵 림 파지: 색종이에 내려놓고(컵 최저점 바로 위) 연 뒤 집게 축 방향으로 빼서 손가락을 입구에서 뺀다.
        return tuple(approach_steps) + grasp_seq + (
            MoveStep("lift", "들기", tuple(lift_q)),
            MoveStep("carry", "색종이 위 운반", tuple(lying_place["above"])),
            MoveStep("drop", "컵 내려놓기", tuple(lying_place["place"])),
            MoveStep("drop", "집게 열기", tuple(lying_place["open"]), settle=True),
            MoveStep("retreat", "컵 빼기(집게 축 방향)", tuple(lying_place["withdraw"])),
            MoveStep("retreat", "수직 후퇴", tuple(lying_place["after"])),
            MoveStep("retreat", "대기 자세", park),
        )
    return tuple(approach_steps) + grasp_seq + (
        MoveStep("lift", "들기", tuple(lift_q)),
        MoveStep("carry", "색종이 위 운반", tuple(above_q)),
        MoveStep("drop", "놓는 높이 하강", tuple(drop_q)),
        MoveStep("drop", "집게 열기", tuple(drop.drop_open_servo), settle=True),
        *((MoveStep("retreat", "손가락 빼기(집게 축 방향)", tuple(drop.retreat_pre_servo)),)
          if getattr(drop, "retreat_pre_servo", ()) else ()),
        MoveStep("retreat", "수직 후퇴", tuple(retreat_q)),
        MoveStep("retreat", "대기 자세", park),
    )

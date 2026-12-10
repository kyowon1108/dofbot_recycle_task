"""단계 3: 파지 계획 오케스트레이터 파사드(`stage_plan.py`).

단일 책임 모듈 분해(비순환 의존 계층):
  `plan_types.py`     — 공용 타입(`PickPlan`, `MoveStep`, `PlanError`, `RepositionRequired`), `_check`, `_plan_close_path`, `move_ms`
  `ik_pair_solver.py` — 연속-피치 IK 쌍 탐색(Co-Solve · 비닐 비대칭-Z 스쿱 · 세운 물체 여유 · 위 대기 · 림 삽입)
  `non_prehensile.py` — 비파지 계획(근거리 S2 방사 패들 스윕 · 원거리 후크/측면 긁기 · 컵 짧은 밀기)
  `stage_plan.py`     — 상위 조율(`plan_pick`, `plan_pick_with_fallback`, `plan_regrasp`) 및 하위 호환 재내보내기

단위: cm·서보도. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

from .grasp_policies import PaperPackPolicy, VinylGraspGuardPolicy
from .grasp_strategy import GraspTargetSpec, select_grasp_strategy
from .ik_pair_solver import (
    _DIRECT_PRIMITIVES,
    _Chosen,
    _GraspSearch,
    _IKPair,
    _assemble_steps,
    _check_pick_segments,
    _choose_candidate,
    _close_deg_for,
    _close_tilt_candidates,
    _closed_min_pad_low,
    _collect_general_pairs,
    _collect_vinyl_aligned_pairs,
    _evaluate_candidate,
    _general_cost_key,
    _general_pair,
    _later_tiers_cannot_rank,
    _make_search,
    _plan_rim_insert,
    _select_spec,
    _signed_tilt,
    _solve_pregrasp,
    _top_clear_low_z,
    _top_clear_violation,
    _vinyl_closed_pair,
)
from .kinematics import IKSolution, solve_continuous_pitch
from .live_detector import CupObservation
from .non_prehensile import (
    _PushPoses,
    _check_push_path,
    _plan_near_field_paddle_nudge,
    _plan_pull_or_lateral_rake,
    _pull_object_corners_cm,
    _reposition_dirs,
    _reposition_pick_plan,
    _solve_pull_waypoints,
    _solve_push_poses,
    plan_reposition,
)
from .orch_settings import OrchestratorSettings, Servo
from .pipeline.stages import PIPELINE
from .plan_types import (
    MoveStep,
    PickPlan,
    PlanError,
    RepositionRequired,
    _check as _base_check,
    _droop_j34_for_load,
    _drooped_pose,
    _plan_close_path as _base_plan_close_path,
    move_ms,
)
from .safety import Obstacle, check_segment
from .grasp_policies import OverhaulConfig
from .stage_select import object_obstacle, object_obstacles
from .vision_bridge import DetectedObject

__all__ = [
    "PlanError",
    "RepositionRequired",
    "MoveStep",
    "PickPlan",
    "plan_pick",
    "plan_pick_with_fallback",
    "plan_regrasp",
    "plan_reposition",
    "move_ms",
]


def _check(
    label: str,
    a: Sequence[float],
    b: Sequence[float],
    neighbors: Sequence[Obstacle],
    profile: str,
    *,
    pad_floor_cm: Optional[float] = None,
    steps: int = 31,
) -> None:
    """`stage_plan._check` 패치 지점 호환 래퍼."""
    _base_check(label, a, b, neighbors, profile, pad_floor_cm=pad_floor_cm, steps=steps)


def _plan_close_path(
    open_q: Servo,
    closed_q: Servo,
    neighbors: Sequence[Obstacle],
    profile: str,
    solve_mid: Optional[Callable[[], Optional[IKSolution]]],
    droop_deg: float,
    *,
    droop_j34_deg: Tuple[float, float] = (0.0, 0.0),
) -> Optional[Servo]:
    """`stage_plan._plan_close_path` 및 `_check` 모킹 호환 래퍼."""
    return _base_plan_close_path(
        open_q,
        closed_q,
        neighbors,
        profile,
        solve_mid,
        droop_deg,
        droop_j34_deg=droop_j34_deg,
        check_fn=_check,
    )


def plan_pick(
    target: DetectedObject,
    scene: Sequence[DetectedObject],
    start_servo: Sequence[float],
    settings: OrchestratorSettings,
    *,
    allow_rim_pinch: bool = False,
    allow_reposition: bool = False,
    footprint_cm: Optional[Sequence[Sequence[float]]] = None,
    rim_hint_xy_cm: Optional[Sequence[float]] = None,
    cup_obs: Optional[CupObservation] = None,
    strategy_override: Optional[Mapping[str, Any]] = None,
) -> PickPlan:
    """대상 1개의 approach→grasp→lift→carry→drop→retreat 관절 명령열을 만든다(맥 쪽 안전 검사 포함)."""
    mat = target.material
    if mat not in settings.materials:
        raise PlanError(f"재질 설정 없음: {mat}")
    others = tuple(ob for o in scene if o.track_id != target.track_id for ob in object_obstacles(o, settings))
    target_obs = object_obstacle(target, settings)

    tried: List[Tuple[str, PlanError]] = []
    shallow_pack_fallback: Optional[PickPlan] = None
    for _ in range(len(_DIRECT_PRIMITIVES)):
        excluded = tuple(prim for prim, _exc in tried)
        try:
            spec = _select_spec(
                target,
                settings,
                footprint_cm=footprint_cm,
                rim_hint_xy_cm=rim_hint_xy_cm,
                allow_rim_pinch=allow_rim_pinch,
                allow_reposition=allow_reposition,
                cup_obs=cup_obs,
                strategy_override=strategy_override,
                exclude_primitives=excluded,
                select_strategy_fn=select_grasp_strategy,
            )
        except RepositionRequired as rep:
            if shallow_pack_fallback is not None and _return_shallow_top():
                return shallow_pack_fallback
            if not tried:
                raise
            why = f"{rep.spec.reason} (직접 파지 계획 실패 — {_tried_text(tried)})"
            raise RepositionRequired(replace(rep.spec, reason=why), cup_obs=rep.cup_obs) from rep
        except PlanError as sel_err:
            if shallow_pack_fallback is not None and _return_shallow_top():
                return shallow_pack_fallback
            if not tried:
                raise
            raise PlanError(f"{_tried_text(tried)} | 다음 전략 없음: {sel_err}") from sel_err
        if spec.grasp_primitive in excluded:
            break
        try:
            plan = _plan_with_spec(target, others, target_obs, start_servo, settings, spec)
        except PlanError as exc:
            tried.append((spec.grasp_primitive, exc))
            continue
        # 서 있는 종이팩: 수직 상단 파지가 지나치게 얕(< 1.2cm 물림 깊이)으면 측면 수평 파지(side_enclose)를 우선 확인한다.
        if (
            shallow_pack_fallback is None
            and spec.grasp_primitive == "center_enclose"
            and PaperPackPolicy.is_standing_pack(target)
            and float(plan.grasp.tip_cm[2]) > float(target.height_cm) - PaperPackPolicy.standing_top_grip_depth_cm
        ):
            shallow_pack_fallback = plan
            tried.append((spec.grasp_primitive, PlanError(f"상단 파지 얕음(tip_z={plan.grasp.tip_cm[2]:.2f}cm)")))
            continue
        if tried:
            plan = replace(plan, plan_note=f"전략 폴백: {_tried_text(tried)} → {spec.grasp_primitive}")
        return plan
    if shallow_pack_fallback is not None and _return_shallow_top():
        return shallow_pack_fallback
    if len(tried) == 1:
        raise tried[0][1]
    raise PlanError(_tried_text(tried))


def _return_shallow_top() -> bool:
    """얕은 상단 파지(물림 < 1.2cm) 계획을 대안이 없을 때 반환할지. 기본 False(R Attempt 13 tip 11.42cm 빈손 재발 방지)."""
    return bool(OverhaulConfig.section("paper_pack").get("return_shallow_top", False))


def _tried_text(tried: Sequence[Tuple[str, PlanError]]) -> str:
    """시도한 전략과 각 실패 사유."""
    if len(tried) == 1:
        return f"{tried[0][0]}: {tried[0][1]}"
    return f"전략 {len(tried)}개 모두 실패 — " + " / ".join(f"{prim}: {exc}" for prim, exc in tried)


def _plan_with_spec(
    target: DetectedObject,
    others: Tuple[Obstacle, ...],
    target_obs: Obstacle,
    start_servo: Sequence[float],
    settings: OrchestratorSettings,
    spec: GraspTargetSpec,
    *,
    regrasp_from_grasp: bool = False,
    max_closed_tip_z: Optional[float] = None,
    regrasp_ref_j5: Optional[float] = None,
) -> PickPlan:
    """전략 1개(3-2~3-6)의 계획. 1차 탐욕 피치 실패 시 공동 피치(Co-Solve) 2차 탐색을 수행한다."""
    tx, ty = spec.target_xy_cm
    close_deg = _close_deg_for(spec, settings)
    search = _make_search(target, settings, spec, others, (tx, ty), close_deg, regrasp_ref_j5=regrasp_ref_j5)
    search.regrasp_from_grasp = regrasp_from_grasp
    search.max_closed_tip_z = max_closed_tip_z

    search.use_cosolve = False
    ik_pairs: List[_IKPair] = []
    if search.is_elongated_vinyl:
        _collect_vinyl_aligned_pairs(search, ik_pairs, plan_close_fn=_plan_close_path)
    _collect_general_pairs(
        search,
        ik_pairs,
        plan_close_fn=_plan_close_path,
        early_stop_fn=_later_tiers_cannot_rank,
    )
    ik_pairs.sort(key=lambda item: item[0])

    try:
        chosen = PIPELINE.placement.run(lambda: _choose_candidate(
            search,
            ik_pairs,
            start_servo,
            target_obs,
            object_obstacle_fn=object_obstacle,
            check_fn=_check,
        ))
    except PlanError:
        if float(getattr(settings, "close_tilt_co_solve_max_delta_deg", 6.0)) < 0.0:
            raise
        search_cs = _make_search(target, settings, spec, others, (tx, ty), close_deg, regrasp_ref_j5=regrasp_ref_j5)
        search_cs.regrasp_from_grasp = regrasp_from_grasp
        search_cs.max_closed_tip_z = max_closed_tip_z
        search_cs.use_cosolve = True
        cs_pairs: List[_IKPair] = []
        _collect_general_pairs(
            search_cs,
            cs_pairs,
            plan_close_fn=_plan_close_path,
            early_stop_fn=_later_tiers_cannot_rank,
        )
        cs_pairs.sort(key=lambda item: item[0])
        chosen = PIPELINE.placement.run(lambda: _choose_candidate(
            search_cs,
            cs_pairs,
            start_servo,
            target_obs,
            object_obstacle_fn=object_obstacle,
            check_fn=_check,
        ))
    tip_z0, grasp, pregrasp, _, drop, _, _, _, pad_z_used = chosen
    return PickPlan(
        target=target,
        neighbors=others,
        grasp_tip_cm=(tx, ty, round(tip_z0, 2)),
        open_deg=search.open_deg,
        close_deg=close_deg,
        grasp=grasp,
        pregrasp=pregrasp,
        drop=drop,
        steps=_assemble_steps(
            chosen, tuple(settings.park_pose_deg), float(start_servo[5]) if regrasp_from_grasp else None
        ),
        strategy_primitive=spec.grasp_primitive,
        requires_wrist_check=bool(spec.requires_wrist_check),
        requires_test_lift=bool(spec.requires_test_lift),
        profile=settings.profile,
        spec=spec,
        grasp_pad_z_cm=round(pad_z_used, 3),
    )


def _fallback_allowed(exc: PlanError, settings: OrchestratorSettings) -> bool:
    """프로필 폴백 조건: 실패 사유에 config의 IK 해 없음 계열 문구가 있음."""
    text = str(exc)
    return any(marker and marker in text for marker in settings.profile_fallback_on_reasons)


def _server_equivalent_check(plan: PickPlan, start_servo: Sequence[float], check_profile: str) -> None:
    """폴백 계획의 실행 구간(시작→각 단계)을 서버 등가 프로필의 정적 검사로 다시 본다."""
    prev = tuple(float(v) for v in start_servo)
    for step in plan.steps:
        rep = check_segment(prev, step.servo_deg, (), steps=31, profile=check_profile)
        if not rep.ok:
            raise PlanError(f"'{step.label}' 서버 등가 검사({check_profile}) 불통: {rep.reason}")
        prev = tuple(step.servo_deg)


def plan_pick_with_fallback(
    target: DetectedObject,
    scene: Sequence[DetectedObject],
    start_servo: Sequence[float],
    settings: OrchestratorSettings,
    **kwargs: Any,
) -> PickPlan:
    """1판 진행이 부르는 계획 함수: 기본 프로필 `plan_pick`이 IK 해 없음 계열로 실패하거나 납작 연질 물체가 허공(>height)으로 뜨면 폴백 프로필로 다시 계획한다."""
    primary_plan: Optional[PickPlan] = None
    first: Optional[PlanError] = None
    try:
        primary_plan = plan_pick(target, scene, start_servo, settings, **kwargs)
    except PlanError as exc:
        first = exc

    soft_floating = bool(
        primary_plan is not None and VinylGraspGuardPolicy.is_floating_grasp(target, primary_plan)
    )
    if primary_plan is not None and not soft_floating:
        return primary_plan

    if first is not None and (not settings.profile_fallbacks or not _fallback_allowed(first, settings)):
        raise first
    notes: List[str] = []
    for fb_profile in settings.profile_fallbacks:
        if fb_profile == settings.profile:
            continue
        try:
            plan = plan_pick(target, scene, start_servo, replace(settings, profile=fb_profile), **kwargs)
            if settings.profile_fallback_server_check_profile:
                _server_equivalent_check(plan, start_servo, settings.profile_fallback_server_check_profile)
        except PlanError as fb_exc:
            notes.append(f"{fb_profile}: {fb_exc}")
            continue
        if primary_plan is not None:
            if not VinylGraspGuardPolicy.is_floating_grasp(target, plan) and float(plan.grasp.tip_cm[2]) < float(primary_plan.grasp.tip_cm[2]) - 0.15:
                why = f"허공 파지 회피 폴백 {settings.profile}({primary_plan.grasp.tip_cm[2]:.2f}cm)→{fb_profile}({plan.grasp.tip_cm[2]:.2f}cm)"
                return replace(plan, plan_note=f"{why}; {plan.plan_note}" if plan.plan_note else why)
            notes.append(f"{fb_profile}: 여전한 허공(tip_z={plan.grasp.tip_cm[2]:.2f}cm)")
            continue
        why = f"프로필 폴백 {settings.profile}→{fb_profile} (기본 실패: {first})"
        return replace(plan, plan_note=f"{why}; {plan.plan_note}" if plan.plan_note else why)
    if soft_floating and primary_plan is not None:
        detail = f" | 폴백: {' / '.join(notes)}" if notes else ""
        raise PlanError(
            f"허공 파지 차단: {target.material}#{target.track_id} tip_z={primary_plan.grasp.tip_cm[2]:.2f}cm > 높이 {float(target.height_cm):.2f}cm{detail}"
        )
    assert first is not None
    if isinstance(first, RepositionRequired) or not notes:
        raise first
    raise PlanError(f"{first} | 프로필 폴백 실패 — " + " / ".join(notes)) from first


def plan_regrasp(
    prev: PickPlan,
    current_servo: Sequence[float],
    settings: OrchestratorSettings,
    variant: Mapping[str, Any],
) -> PickPlan:
    """빈손 닫힘 뒤 제자리 재파지 계획."""
    if prev.spec is None:
        raise PlanError("재파지: 이전 계획의 파지 사양 없음")
    spec = prev.spec
    name = str(variant.get("name", "variant"))
    used_j5 = float(prev.grasp.real_deg[4])
    tx, ty = (float(v) for v in spec.target_xy_cm)
    advance = float(variant.get("advance_cm", 0.0))
    if advance:
        r = math.hypot(tx, ty)
        if r < 1e-6:
            raise PlanError(f"재파지({name}): 접근 방향 없음")
        tx, ty = tx + advance * tx / r, ty + advance * ty / r
    if bool(variant.get("skip_used_j5", False)):
        def _same_jaw_line(j: float) -> bool:
            return abs(((float(j) - used_j5 + 90.0) % 180.0) - 90.0) <= 0.5

        n_orig_aligned = max(0, int(spec.n_aligned_j5))
        aligned_rem = sorted(
            (float(j) for j in spec.j5_candidates[:n_orig_aligned] if not _same_jaw_line(j)),
            key=lambda j: abs(j - used_j5),
        )
        other_rem = sorted(
            (float(j) for j in spec.j5_candidates[n_orig_aligned:] if not _same_jaw_line(j)),
            key=lambda j: abs(j - used_j5),
        )
        j5s = tuple(aligned_rem + other_rem)
        n_aligned = len(aligned_rem)
        strict = bool(spec.strict_j5)
        if not j5s:
            raise PlanError(f"재파지({name}): 방금 쓴 J5={used_j5:.1f}° 말고 남은 J5 후보 없음")
        ref_j5: Optional[float] = used_j5
    else:
        j5s, n_aligned, strict = (round(used_j5, 2),), 1, True
        ref_j5 = None
    dz = float(variant.get("pad_z_delta_cm", 0.0))
    new_spec = replace(
        spec,
        target_xy_cm=(round(tx, 2), round(ty, 2)),
        pad_z_cm=round(float(prev.grasp_pad_z_cm) + dz, 3),
        j5_candidates=j5s,
        recommended_j5_deg=j5s[0],
        n_aligned_j5=n_aligned,
        strict_j5=strict,
    )
    st = replace(settings, profile=prev.profile or settings.profile, grasp_z_raise_steps_cm=(0.0,))
    max_tip = float(prev.grasp_tip_cm[2]) - 1e-3 if dz < 0.0 else None
    try:
        plan = _plan_with_spec(
            prev.target, tuple(prev.neighbors), object_obstacle(prev.target, st), current_servo, st, new_spec,
            regrasp_from_grasp=True, max_closed_tip_z=max_tip, regrasp_ref_j5=ref_j5,
        )
        srv_prof = settings.profile_fallback_server_check_profile
        if srv_prof and st.profile != srv_prof:
            _server_equivalent_check(plan, current_servo, srv_prof)
    except PlanError as exc:
        raise PlanError(f"재파지({name}): {exc}") from exc
    return replace(plan, regrasp_variant=name, plan_note=f"재파지 변형 {name}")

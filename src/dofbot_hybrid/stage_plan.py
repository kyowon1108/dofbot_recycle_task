"""단계 3: 파지 계획 오케스트레이터 파사드(`stage_plan.py`).

단일 책임 모듈 분해(비순환 의존 계층):
  `plan_types.py`     — 공용 타입(`PickPlan`, `MoveStep`, `PlanError`, `RepositionRequired`), `_check`, `_plan_close_path`, `move_ms`
  `ik_pair_solver.py` — 연속-피치 IK 쌍 탐색(Co-Solve · 비닐 비대칭-Z 스쿱 · 세운 물체 여유 · 위 대기 · 림 삽입)
  `non_prehensile.py` — 비파지 계획(근거리 S2 방사 패들 스윕 · 원거리 후크/측면 긁기 · 컵 짧은 밀기)
  `stage_plan.py`     — 상위 조율(`plan_pick`, `plan_pick_with_fallback`, `plan_regrasp`) 및 하위 호환 재내보내기

단위: cm·서보도. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import dataclasses

import math
from dataclasses import replace
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

from .grasp_policies import LyingCupPlacePolicy, PaperPackPolicy, TargetApproachGuard, VinylGraspGuardPolicy
from .grasp_strategy import GraspTargetSpec, is_named_task1_object, select_grasp_strategy, task1_grasp_candidates
from .ik_pair_solver import (
    soft_ball_pad_cap_cm,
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
    _side_fk_width_violation,
    finger_gap_cm,
    _solve_pregrasp,
    _top_clear_low_z,
    _top_clear_violation,
    _vinyl_closed_pair,
)
from .kinematics import IKSolution, solve_continuous_pitch, solve_continuous_pitch_candidates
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
    DropInfeasible,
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
    _named_task1_only: bool = False,
) -> PickPlan:
    """대상 1개의 approach→grasp→lift→carry→drop→retreat 관절 명령열을 만든다(맥 쪽 안전 검사 포함)."""
    from .task1_mujoco_policy import is_standing_yakult, plan_standing_yakult
    if is_standing_yakult(target):
        return plan_standing_yakult(target, scene, start_servo, settings)
    mat = target.material
    if mat not in settings.materials:
        raise PlanError(f"재질 설정 없음: {mat}")
    others = tuple(ob for o in scene if o.track_id != target.track_id for ob in object_obstacles(o, settings))
    target_obs = object_obstacle(target, settings)

    if _named_task1_only:
        named_target = replace(target, kind="")
        candidates = task1_grasp_candidates(
            named_target, open_gap_cm=finger_gap_cm(settings.open_deg), material_cfg=settings.materials[mat],
            profile=settings.profile, default_j5_deg=settings.default_j5_deg, footprint_cm=footprint_cm,
            rim_hint_xy_cm=rim_hint_xy_cm, allow_rim_pinch=allow_rim_pinch, cup_obs=cup_obs,
            edge_pinch_cfg=settings.flat_pouch_edge_pinch,
        )
        plan = _plan_named_task1(named_target, others, target_obs, start_servo, settings, candidates)
        return replace(plan, target=target)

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
        min_tilt = _lying_body_min_tilt_plan(target, others, target_obs, start_servo, settings, spec, cup_obs)
        if min_tilt is None and "바닥 쪽" in str(spec.reason) and cup_obs is not None and any(cup_obs.axis_xy):
            # 바닥 쪽으로 옮긴 파지점이 막히면(먼 자리 IK·가드) 0.5cm씩 가운데로 되돌려 다시 본다.
            ax, ay = cup_obs.axis_xy
            shift = float(dict(getattr(settings, "lying_body_enclose_min_tilt", {}) or {}).get("bottom_shift_cm", 0.0))
            back = 0.5
            while min_tilt is None and back <= shift + 1e-9:
                left = round(shift - back, 2)
                moved = replace(
                    spec, target_xy_cm=(round(spec.target_xy_cm[0] + back * ax, 2), round(spec.target_xy_cm[1] + back * ay, 2)),
                    reason=str(spec.reason).replace(f"바닥 쪽 {shift:.1f}cm", f"바닥 쪽 {left:.1f}cm"),
                )
                min_tilt = _lying_body_min_tilt_plan(target, others, target_obs, start_servo, settings, moved, cup_obs)
                back += 0.5
        if min_tilt is not None:
            plan, spec = min_tilt
        else:
            try:
                plan = _plan_with_spec(target, others, target_obs, start_servo, settings, spec)
            except PlanError as exc:
                tried.append((spec.grasp_primitive, exc))
                continue
        guard_why = None if _deep_reproduce_skip_guard(settings, spec) else TargetApproachGuard.violation(
            plan, target, spec, cup_obs)
        if guard_why is not None and spec.grasp_primitive == "taper_body_enclose":
            # 누운 컵 몸통 감싸기: 열린 집게가 컵 윗면에 걸리면 패드를 조금씩 올려 다시 본다(설정 근거 참조).
            for dz in getattr(settings, "lying_body_enclose_pad_raise_cm", ()) or ():
                raised = replace(spec, pad_z_cm=round(float(spec.pad_z_cm) + float(dz), 2),
                                 reason=f"{spec.reason} | 패드 +{float(dz):.1f}cm(집게 윗면 간섭 회피)")
                try:
                    cand = _plan_with_spec(target, others, target_obs, start_servo, settings, raised)
                except PlanError:
                    continue
                if TargetApproachGuard.violation(cand, target, raised, cup_obs) is None:
                    plan, spec, guard_why = cand, raised, None
                    break
        if guard_why is not None:
            tried.append((spec.grasp_primitive, PlanError(guard_why)))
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


def _plan_named_task1(
    target: DetectedObject,
    others: tuple[Obstacle, ...],
    target_obs: Obstacle,
    start_servo: Sequence[float],
    settings: OrchestratorSettings,
    candidates: tuple[GraspTargetSpec, ...],
) -> PickPlan:
    """모든 이름 후보는 통상 집기·놓기 계획 및 안전 검사로 다시 검증한다."""
    failed: list[tuple[str, PlanError]] = []
    for spec in candidates:
        try:
            plan = _plan_with_spec(target, others, target_obs, start_servo, settings, spec)
            if (
                spec.grasp_primitive == "center_enclose" and PaperPackPolicy.is_standing_pack(target)
                and plan.grasp.tip_cm[2] > target.height_cm - PaperPackPolicy.standing_top_grip_depth_cm
                and not _return_shallow_top()
            ):
                raise PlanError(f"상단 파지 얕음(tip_z={plan.grasp.tip_cm[2]:.2f}cm)")
        except PlanError as exc:
            failed.append((spec.grasp_primitive, exc))
            continue
        return replace(plan, plan_note=f"Task1 이름 규칙({target.known_object})")
    raise PlanError(_tried_text(failed) if failed else "Task1 이름에 맞는 직접 파지 후보 없음")


def _return_shallow_top() -> bool:
    """얕은 상단 파지(물림 < 1.2cm) 계획을 대안이 없을 때 반환할지. 기본 False(R Attempt 13 tip 11.42cm 빈손 재발 방지)."""
    return bool(OverhaulConfig.section("paper_pack").get("return_shallow_top", False))


def _tried_text(tried: Sequence[Tuple[str, PlanError]]) -> str:
    """시도한 전략과 각 실패 사유."""
    if len(tried) == 1:
        return f"{tried[0][0]}: {tried[0][1]}"
    return f"전략 {len(tried)}개 모두 실패 — " + " / ".join(f"{prim}: {exc}" for prim, exc in tried)


def _lying_body_min_tilt_plan(target, others, target_obs, start_servo, settings, spec, cup_obs):
    """누운 컵 몸통 감싸기를 가장 세운(수직에 가까운) 기울기부터 시도해 처음 통과한 계획을 돌려준다.

    2026-12-11 실기·사용자 관찰: 비스듬히 들어가면 원기둥과 바닥 사이 틈(≈0cm)에 아래 손가락이 끼어 컵을 밀었다.
    수직으로 내려오는 인형뽑기 방식이 맞지만, 팔이 닿는 범위 때문에 먼 곳(반경 16cm 이상)은 최소 기울기가 커진다
    (패드 z 3cm 기준 반경 18→12°, 20→20°, 22→26°, 24→34°). 설정 `lying_body_enclose_min_tilt`.
    """
    cfg = dict(getattr(settings, "lying_body_enclose_min_tilt", {}) or {})
    if (not cfg.get("enabled", False) or spec.grasp_primitive != "taper_body_enclose"
            or getattr(spec, "cup_posture", "") != "lying"):
        return None
    lo, hi, step = (float(v) for v in cfg.get("tilt_range_deg", (0.0, 50.0, 2.0)))
    raises = (0.0,) + tuple(float(v) for v in (getattr(settings, "lying_body_enclose_pad_raise_cm", ()) or ()))
    tilts = []
    t = lo
    while t <= hi + 1e-9:
        tilts.append(round(t, 2))
        t += step
    deep = dict(cfg.get("reproduce_deep_middle") or {})
    if deep.get("enabled", False) and "깊게" in str(spec.reason):
        # 깊은 가운데 파지 재현: 손교시 기울기(수직 기준 34°)에 가까운 순서로 본다.
        pref = float(deep.get("prefer_tilt_deg", 34.0))
        tilts.sort(key=lambda v: (abs(v - pref), v))
    for t in tilts:
        for dz in raises:
            cand_spec = replace(
                spec, pad_z_cm=round(float(spec.pad_z_cm) + dz, 2), task1_pitch_hints_deg=(float(t),),
                reason=f"{spec.reason} | 최소 기울기 {t:.0f}°" + (f", 패드 +{dz:.1f}cm" if dz else ""),
            )
            try:
                plan = _plan_with_spec(target, others, target_obs, start_servo, settings, cand_spec)
            except PlanError:
                break  # 이 기울기에서 IK가 없으면 패드를 올려도 대개 없다 → 다음 기울기
            if (_deep_reproduce_skip_guard(settings, cand_spec)
                    or TargetApproachGuard.violation(plan, target, cand_spec, cup_obs) is None):
                return plan, cand_spec
    return None


def _deep_reproduce_skip_guard(settings, spec) -> bool:
    """깊은 가운데 파지 재현 모드(친구 조 방식 비교)에서만 컵 접근 가드를 건너뛴다. 설정 reproduce_deep_middle."""
    cfg = dict((dict(getattr(settings, "lying_body_enclose_min_tilt", {}) or {})).get("reproduce_deep_middle") or {})
    return bool(cfg.get("enabled", False) and cfg.get("skip_target_approach_guard", False)
                and spec.grasp_primitive == "taper_body_enclose" and "깊게" in str(spec.reason))


def _task1_taught_pairs(search: _GraspSearch) -> list[_IKPair]:
    """손교시 피치 근방만 다시 IK로 풀고 정규 하한·폭·팜·닫기 경로를 재검사한다."""
    s = search
    pairs: list[_IKPair] = []
    pitches = s.spec.task1_pitch_hints_deg
    soft_cap = soft_ball_pad_cap_cm(s.target)
    for dz in s.settings.grasp_z_raise_steps_cm:
        z = s.pad_z + dz
        if soft_cap is not None and z > soft_cap:
            continue
        for j5 in s.j5_all:
            for pitch in pitches:
                common = dict(profile=s.profile, j5_deg=j5, pitch_candidates=(pitch,), min_servo_j34_deg=s.min_j34)
                open_candidates = solve_continuous_pitch_candidates(
                    s.tx, s.ty, z, gripper_deg=s.open_deg, pad_offset_cm=s.open_pad_cap,
                    min_pad_low_cm=s.min_low_pad, **common,
                )
                closed_candidates = solve_continuous_pitch_candidates(
                    s.tx, s.ty, z, gripper_deg=s.close_deg, pad_offset_cm=s.close_pad_cap,
                    min_pad_low_cm=s.min_low_pad, **common,
                )
                for _ko, opened in open_candidates:
                    for _kc, closed in closed_candidates:
                        if opened.elbow_up != closed.elbow_up or closed.pad_low_cm < _closed_min_pad_low(s, closed):
                            continue
                        rejection = _side_fk_width_violation(s, opened) or _top_clear_violation(s, opened, closed)
                        if rejection is not None:
                            s.last_err = rejection
                            continue
                        try:
                            mid = _plan_close_path(
                                opened.servo_deg, closed.servo_deg, s.others, s.profile, None,
                                s.settings.j2_gravity_droop_deg,
                                droop_j34_deg=_droop_j34_for_load(s.settings, opened.shoulder_load),
                            )
                        except PlanError as exc:
                            s.last_err = str(exc)
                            continue
                        pairs.append(((dz, abs(pitch - pitches[0]), opened.shoulder_load), z, opened, mid, closed))
        if pairs:
            # 나중 단계의 더 높은 후보까지 허용하되, 일반 탐색과 같이 상위 후보만 최종 경로 검사에서 본다.
            if len(pairs) >= 12:
                break
    return pairs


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
    _taught_only: bool = False,
) -> PickPlan:
    """전략 1개(3-2~3-6)의 계획. 1차 탐욕 피치 실패 시 공동 피치(Co-Solve) 2차 탐색을 수행한다."""
    is_lying_rim = spec.grasp_primitive == "rim_pinch" and getattr(spec, "cup_posture", "") == "lying"
    lying_cup_rim = is_lying_rim and not _taught_only
    is_lying_body = spec.grasp_primitive == "taper_body_enclose" and getattr(spec, "cup_posture", "") == "lying"
    if spec.task1_pitch_hints_deg and not is_lying_rim and not is_lying_body and (
        target.known_object not in ("paper_pack", "yakult") or not is_named_task1_object(target)
    ):
        raise PlanError("손교시 피치 후보는 Task1 보라 종이팩·세운 야쿠르트·누운 컵 림 전용")
    if lying_cup_rim and spec.task1_pitch_hints_deg:
        # 누운 컵 림: 손교시 기울기를 먼저 보고, 막히면(이웃·컵 바닥 충돌 등) 일반 피치 탐색으로 한 번 더 본다.
        try:
            return _plan_with_spec(
                target, others, target_obs, start_servo, settings, spec,
                regrasp_from_grasp=regrasp_from_grasp, max_closed_tip_z=max_closed_tip_z,
                regrasp_ref_j5=regrasp_ref_j5, _taught_only=True,
            )
        except PlanError as taught_exc:
            spec = dataclasses.replace(spec, task1_pitch_hints_deg=())
            try:
                return _plan_with_spec(
                    target, others, target_obs, start_servo, settings, spec,
                    regrasp_from_grasp=regrasp_from_grasp, max_closed_tip_z=max_closed_tip_z,
                    regrasp_ref_j5=regrasp_ref_j5,
                )
            except PlanError as general_exc:
                raise PlanError(f"손교시 기울기: {taught_exc} / 일반 탐색: {general_exc}") from general_exc
    tx, ty = spec.target_xy_cm
    close_deg = _close_deg_for(spec, settings)
    search = _make_search(target, settings, spec, others, (tx, ty), close_deg, regrasp_ref_j5=regrasp_ref_j5)
    search.regrasp_from_grasp = regrasp_from_grasp
    search.max_closed_tip_z = max_closed_tip_z

    search.use_cosolve = False
    ik_pairs: List[_IKPair] = []
    if spec.task1_pitch_hints_deg:
        ik_pairs = _task1_taught_pairs(search)
    else:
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
    except PlanError as first_exc:
        if (isinstance(first_exc, DropInfeasible) or spec.task1_pitch_hints_deg or spec.level_side_tolerance_cm is not None
                or float(getattr(settings, "close_tilt_co_solve_max_delta_deg", 6.0)) < 0.0):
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
    tip_z0, grasp, pregrasp, _, drop, grasp_closed_q, _, _, pad_z_used = chosen
    lying_place = None
    if LyingCupPlacePolicy.applies(spec) and not regrasp_from_grasp:
        # 컵 중심을 색종이 중심에 둔다(drop.target_xy_cm은 일반 놓기용 손끝 목표라 2026-12-11 실기에서 컵이 색종이 밖에 놓였다).
        sheet_xy = (getattr(settings, "sheet_centers_cm", {}) or {}).get(target.material, drop.target_xy_cm)
        if drop.method == "adjacent_occupied_sheet":
            sheet_xy = drop.target_xy_cm
        bias = LyingCupPlacePolicy._cfg().get("place_bias_cm") or (0.0, 0.0)
        sheet_xy = (float(sheet_xy[0]) + float(bias[0]), float(sheet_xy[1]) + float(bias[1]))
        lying_place = LyingCupPlacePolicy.plan(
            target, spec, grasp_closed_q, tuple(sheet_xy), float(drop.gripper_open_deg), settings.profile,
        )
        if lying_place is None:
            raise PlanError(f"누운 컵 내려놓기 자세 없음(컵 중심을 색종이 위·바닥 바로 위에 둘 자세를 못 찾음: {LyingCupPlacePolicy.last_reject})")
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
            chosen, tuple(settings.park_pose_deg), float(start_servo[5]) if regrasp_from_grasp else None,
            lying_place=lying_place,
            approach_via=None if regrasp_from_grasp else search.approach_via.get(id(pregrasp)),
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
    *,
    task1_mujoco: Optional[bool] = None,
    task1_confirmed_posture: Optional[str] = None,
    **kwargs: Any,
) -> PickPlan:
    """1판 진행의 계획 함수. Task1 이름 후보 뒤 종류(`kind`)와 자세 파지표로 계획하고,
    표의 후보가 모두 실패하면 같은 물체를 종류 없이(기존 재질·이름 규칙) 한 번 더 계획한다.

    사용자 결정(2026-12-11): 표가 기존 규칙보다 엄격해 거른 경우(넓은 누운 병, 큰 세운 팩 등)는
    포기하지 말고 기존 규칙으로 시도한 뒤 실기에서 보완한다. 둘 다 실패하면 표 쪽 오류를 올린다.
    """
    from .task1_mujoco_policy import is_standing_yakult, plan_standing_yakult
    if is_standing_yakult(target, task1_confirmed_posture):
        return plan_standing_yakult(target, scene, start_servo, settings)
    if task1_mujoco is None:
        # 명시 인자가 없으면 configs/task1_mujoco_proposed.json의 enabled로 켠다(2026-12-11 사용자 반영 지시).
        from .task1_mujoco_policy import policy_enabled
        task1_mujoco = policy_enabled()
    if task1_mujoco and kwargs.get("strategy_override") is None:
        from .task1_mujoco_policy import plan_if_configured
        policy_plan = plan_if_configured(target, scene, start_servo, settings, kwargs, task1_confirmed_posture)
        if policy_plan is not None:
            return policy_plan
    # 검출에서 이름과 종류가 모두 와도 Task1 이름 후보를 먼저 검사한다.
    # 명시 오버라이드와 종류표→기존 폴백 계약은 유지한다.
    named_failure: PlanError | None = None
    if is_named_task1_object(target) and kwargs.get("strategy_override") is None:
        try:
            return _plan_pick_profiles(target, scene, start_servo, settings, _named_task1_only=True, **kwargs)
        except PlanError as exc:
            named_failure = exc

    def note_named_fallback(plan: PickPlan) -> PickPlan:
        if named_failure is None:
            return plan
        prefix = f"Task1 이름 규칙 실패 → 일반 계획 ({named_failure})"
        return replace(plan, plan_note=f"{prefix}; {plan.plan_note}" if plan.plan_note else prefix)

    if not getattr(target, "kind", ""):
        return note_named_fallback(_plan_pick_profiles(target, scene, start_servo, settings, **kwargs))
    try:
        plan = _plan_pick_profiles(target, scene, start_servo, settings, **kwargs)
        return note_named_fallback(plan)
    except PlanError as table_exc:
        legacy_target = replace(target, kind="")
        legacy_scene = [legacy_target if obj is target else obj for obj in scene]
        try:
            plan = _plan_pick_profiles(legacy_target, legacy_scene, start_servo, settings, **kwargs)
        except PlanError:
            raise table_exc
        why = f"종류표 실패 → 기존 규칙 폴백 ({table_exc})"
        return note_named_fallback(replace(plan, plan_note=f"{why}; {plan.plan_note}" if plan.plan_note else why))


def _plan_pick_profiles(
    target: DetectedObject,
    scene: Sequence[DetectedObject],
    start_servo: Sequence[float],
    settings: OrchestratorSettings,
    **kwargs: Any,
) -> PickPlan:
    """기본 프로필 `plan_pick`이 IK 해 없음 계열로 실패하거나 납작 연질 물체가 허공(>height)으로 뜨면 폴백 프로필로 다시 계획한다."""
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
    if spec.level_side_tolerance_cm is not None:
        raise PlanError("세운 야쿠르트 재파지 생략: 병 축을 벗어나거나 정면 진입을 건너뛰지 않는다")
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

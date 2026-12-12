"""Task1 물체별 검증 후보와 세운 야쿠르트의 필수 저상 계획 분기."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Mapping, Sequence

from . import grasp_strategy as gs
from . import stage_plan as stages
from .config import load_json_config, load_task_spec
from .kinematics import base_angle
from .live_detector import CupObservation
from .orch_settings import OrchestratorSettings, finger_gap_cm
from .plan_types import PickPlan, PlanError
from .stage_select import object_obstacle, object_obstacles
from .vision_bridge import DetectedObject


def policy_enabled() -> bool:
    """`configs/task1_mujoco_proposed.json`의 `enabled`(기본 꺼짐)로 생산 연결 여부를 정한다."""
    try:
        return bool(load_json_config("task1_mujoco_proposed.json").get("enabled", False))
    except (FileNotFoundError, ValueError):
        return False


# 저상 후보가 모두 실패하면 기존 규칙(높은 옆집기 등)으로 한 번 더 계획할 때 재귀를 막는 표시.
_LEGACY_YAKULT_BYPASS = [False]


def is_standing_yakult(obj: DetectedObject, confirmed_posture: str | None = None) -> bool:
    """이름·재질이 확인되고 병 축이 서 있으면 꼭지 방향과 무관하게 낮은 옆집기를 강제한다."""
    if _LEGACY_YAKULT_BYPASS[0]:
        return False
    return (
        obj.known_object == "yakult" and gs.is_named_task1_object(obj)
        and (confirmed_posture or obj.posture) in ("standing", "upright", "inverted")
    )


def _shape(obj: DetectedObject, confirmed_posture: str | None) -> str:
    """Task1에서 이름으로 실제 확인된 물체만 분류한다."""
    if not gs.is_named_task1_object(obj):
        return ""
    if obj.known_object == "paper_pack":
        if obj.posture in ("standing", "upright", "inverted"):
            return "pack_standing"
        if obj.posture == "lying":
            boundary = float(load_task_spec()["task1_known_objects"]["paper_pack"]["lying_wide_face_min_width_cm"])
            return "pack_lying" if min(obj.width_cm, obj.length_cm) >= boundary else "pack_lying_narrow"
    if is_standing_yakult(obj, confirmed_posture):
        return "yakult_standing"
    lookup = {"standing": "standing", "upright": "standing", "inverted": "inverted", "lying": "lying"}
    posture = lookup.get(obj.posture)
    if obj.known_object in ("yakult", "yoplait") and posture:
        return f"{obj.known_object}_{posture}"
    return ""  # 나머지는 현재 규칙 유지


def _candidate(obj: DetectedObject, confirmed_posture: str | None) -> Mapping[str, Any] | None:
    policy = load_json_config("task1_mujoco_proposed.json")
    shape = _shape(obj, confirmed_posture)
    candidates = {r["id"]: r for r in policy["by_shape"].get(shape, ())}
    rules = policy["selection"].get(shape, ())
    if not rules:
        return next(iter(candidates.values()), None)
    x, y = obj.x_cm, obj.y_cm
    model_yaw = (obj.grasp_yaw_deg - 90.) % 180.
    for link in rules:
        when = link["when"]
        pos = all(lo <= v <= hi for key, v in (("x_cm", x), ("y_cm", y), ("radius_cm", math.hypot(x, y)))
                  if (interval := when.get(key)) is not None for lo, hi in (interval,))
        yaw = when.get("yaw_deg")
        if pos and (yaw is None or (model_yaw - yaw[0]) % 360. <= yaw[1] - yaw[0]):
            return candidates.get(link["candidate"])
    return None


def _native_spec(obj: DetectedObject, cfg: OrchestratorSettings, candidate: Mapping[str, Any],
                 options: Mapping[str, Any]) -> gs.GraspTargetSpec:
    primitive = str(candidate["primitive"])
    fp, cup = options.get("footprint_cm"), options.get("cup_obs")
    gap = finger_gap_cm(cfg.open_deg)
    spec = None
    if primitive == "taper_body_enclose":
        if not isinstance(cup, CupObservation) or not cup.is_cup_like or cup.posture != "lying" or cup.shape_untrusted:
            raise PlanError("Task1 컵 단면: 신뢰 가능한 누운 컵 관측 없음")
        taper = gs._pick_taper_body_target(
            obj, fp, gap, min_side_clearance_cm=float(candidate["min_side_clearance_cm"]),
            bottom_xy_cm=cup.bottom_xy_cm, slice_candidates=(float(candidate["slice_frac"]),),
        )
        if taper is None:
            raise PlanError("Task1 컵 단면: 양쪽 벌림 여유 부족")
        xy, yaw, _width, z, close = taper
        spec = gs.GraspTargetSpec(primitive, xy, z, close, yaw, (), cfg.default_j5_deg, "Task1 컵 검증 단면",
                                  mouth_xy_cm=cup.mouth_xy_cm, bottom_xy_cm=cup.bottom_xy_cm,
                                  requires_test_lift=True, cup_posture="lying")
    else:
        try:
            spec = stages._select_spec(
                obj, cfg, footprint_cm=fp, rim_hint_xy_cm=options.get("rim_hint_xy_cm"),
                allow_rim_pinch=bool(options.get("allow_rim_pinch")), allow_reposition=False,
                cup_obs=cup, strategy_override=None, exclude_primitives=tuple(p for p in stages._DIRECT_PRIMITIVES if p != primitive),
            )
        except PlanError:
            pass
    if spec is not None and spec.grasp_primitive == primitive:
        return spec
    if primitive not in ("center_enclose", "side_enclose"):
        raise PlanError(f"Task1 {primitive}: 생산 기하 없음")
    w, length = sorted((obj.width_cm, obj.length_cm))
    spec = gs.GraspTargetSpec(primitive, (obj.x_cm, obj.y_cm), obj.height_cm / 2., max(.3, w - .6),
                              obj.grasp_yaw_deg, (), cfg.default_j5_deg, "Task1 물체 규격 기반 후보")
    if obj.known_object == "paper_pack":
        spec = replace(spec, top_clear_xy_cm=(obj.x_cm, obj.y_cm),
                       cuboid_dims_cm=(w, length, obj.height_cm), cuboid_yaw_deg=obj.grasp_yaw_deg)
    return spec


def _configured_spec(obj: DetectedObject, cfg: OrchestratorSettings, row: Mapping[str, Any],
                     options: Mapping[str, Any]) -> gs.GraspTargetSpec:
    centered = row.get("level_side_tolerance_cm") is not None
    if centered:
        # 검출 발자국의 병 축을 그대로 쓴다. 기존 재질 규칙의 중심 이동은 합성하지 않는다.
        spec = gs.GraspTargetSpec("side_enclose", (obj.x_cm, obj.y_cm), 0.0,
                                  float(row["close_width_cm"]), obj.grasp_yaw_deg, (),
                                  cfg.default_j5_deg, "병 축에 패드 중앙 정렬")
    else:
        spec = _native_spec(obj, cfg, row, options)
    x, y = spec.target_xy_cm
    radius = math.hypot(x, y)
    if radius <= 0.:
        raise PlanError("Task1 접근 방향 없음")
    direct = (x / radius, y / radius)
    sh = float(row.get("radial_shift_cm", 0.))
    x, y = x + direct[0] * sh, y + direct[1] * sh
    wrist = row.get("j5", {"rule": "object_aligned"})
    if wrist["rule"] == "horizontal":
        js = (90.,)
        yaw = (base_angle(x, y) - js[0]) % 180.
    else:
        yaw = (spec.grasp_yaw_deg + float(wrist.get("value", 0.))) % 180.
        js, n = gs._aligned_j5_with_count(x, y, yaw, profile=cfg.profile, default_j5_deg=cfg.default_j5_deg, strict=True)
        js = js[:n]
    if not js:
        raise PlanError("Task1 정렬 J5 해 없음")
    ins = spec.insertion_dir_xy
    if row.get("approach") == "radial":
        ins = direct
    elif row.get("approach") == "top":
        if spec.grasp_primitive == "rim_pinch" and ins is not None:
            raise PlanError("Task1 검증 림 진입 순서는 유지")
        ins = None
    pad = row.get("pad_height")
    z = spec.pad_z_cm
    if pad:
        v = float(pad["value"])
        z = obj.height_cm - v if pad["rule"] == "below_top_cm" else v
    return replace(spec, target_xy_cm=(x, y), pad_z_cm=z, strict_j5=True, grasp_yaw_deg=yaw,
                   j5_candidates=js, recommended_j5_deg=js[0], n_aligned_j5=len(js),
                   close_width_cm=float(row.get("close_width_cm", spec.close_width_cm)), insertion_dir_xy=ins,
                   level_side_tolerance_cm=row.get("level_side_tolerance_cm"),
                   level_side_max_pitch_deviation_deg=row.get("level_side_max_pitch_deviation_deg"),
                   upright_drop_max_tilt_deg=row.get("upright_drop_max_tilt_deg"),
                   max_closed_tip_z_cm=row.get("max_closed_tip_z_cm", spec.max_closed_tip_z_cm),
                   reason=f"Task1 {'저상' if centered else 'R12'} {row['id']} / {spec.reason}")


def _slant_cfg() -> Mapping[str, Any]:
    return load_json_config("task1_mujoco_proposed.json").get("yakult_standing_slant") or {}


def _plan_yakult_slant(target: DetectedObject, others, start: Sequence[float], settings: OrchestratorSettings,
                       errors: list) -> PickPlan | None:
    """세운 야쿠르트 '비스듬히 위에서 감싸 쥐기'(반경 기반 근거리 규칙).

    상대 조 손교시(kang-jun-mo12 pick_place_calib.py OBJECTS['yakult'], UPRIGHT_NEAR) 기하를 참고:
    수직에서 약 43° 기울인 집게가 로봇 쪽 위에서 내려와 병 윗몸통을 좌우로 감싼다(J5 90°, 방사면 안에서 닫힘).
    패드 중심을 병 축(+past cm 바깥)·pad_z 높이에 두고, 피치는 손교시 기울기 근방만 푼다.
    """
    c = _slant_cfg()
    if not c.get("enabled", False):
        return None
    x, y = target.x_cm, target.y_cm
    r = math.hypot(x, y)
    if r <= 0.:
        return None
    ux, uy = x / r, y / r
    yaw = (base_angle(x, y) - 90.) % 180.
    tilts = tuple(float(t) for t in c.get("tilt_hints_deg", (43.0,)))
    # 2026-12-12 21:18 Test2 작은 야쿠르트(추정 높이 5.7cm) 실기: 고정 패드 z 6.0cm(Task1 8.5cm 병 기준)가 병 꼭대기보다
    # 높아 빈손 닫힘 2회. 패드 높이는 기준 병 높이에 대한 비율로 줄인다(기준 이상이면 그대로).
    ref_h = float(c.get("ref_height_cm", 0.0) or 0.0)
    h = float(getattr(target, "height_cm", 0.0) or 0.0)
    scale = min(1.0, h / ref_h) if (ref_h > 0.0 and h > 0.0) else 1.0
    for pad_z_raw in c.get("pad_z_cm", (6.0,)):
        pad_z = round(float(pad_z_raw) * scale, 2)
        for past in c.get("past_axis_cm", (0.0,)):
            spec = gs.GraspTargetSpec(
                "center_enclose", (x + ux * float(past), y + uy * float(past)), float(pad_z),
                float(c.get("close_width_cm", 2.8)), yaw, (90.,), 90.,
                f"Task1 세운 야쿠르트 비스듬 감싸기 (r {r:.1f}cm, 패드 z {float(pad_z):.1f}cm, 축 +{float(past):.1f}cm)",
                n_aligned_j5=1, strict_j5=True, task1_pitch_hints_deg=tilts,
            )
            cfg = replace(settings, grasp_z_raise_steps_cm=(0.0,))
            for profile in dict.fromkeys((cfg.profile, *cfg.profile_fallbacks)):
                try:
                    plan = stages._plan_with_spec(target, others, object_obstacle(target, cfg), start,
                                                  replace(cfg, profile=profile), spec)
                    stages._server_equivalent_check(plan, start, settings.profile_fallback_server_check_profile or settings.profile)
                    return plan
                except PlanError as exc:
                    errors.append(f"비스듬 z{pad_z}/+{past}/{profile}: {exc}")
    return None


def plan_standing_yakult(target: DetectedObject, scene: Sequence[DetectedObject], start: Sequence[float],
                        settings: OrchestratorSettings) -> PickPlan:
    """반경에 따라 규칙을 고른다: 가까우면(near_radius_cm 미만) 비스듬 감싸기 먼저, 멀면 저상 수평 옆잡기 먼저."""
    rows = load_json_config("task1_mujoco_proposed.json")["by_shape"]["yakult_standing"]
    errors = []
    others = tuple(ob for o in scene if o.track_id != target.track_id for ob in object_obstacles(o, settings))
    near = math.hypot(target.x_cm, target.y_cm) < float(_slant_cfg().get("near_radius_cm", 0.0))
    if near:
        plan = _plan_yakult_slant(target, others, start, settings, errors)
        if plan is not None:
            return plan
    for row in rows:
        spec = _configured_spec(target, settings, row, {})
        cfg = replace(settings, grasp_z_raise_steps_cm=(0.0,), task1_drop_above_cm=row["drop_above_grasp_tip_cm"])
        profiles = cfg.profile_fallbacks if row["profile_fallback"] else ()
        for profile in dict.fromkeys((cfg.profile, *profiles)):
            try:
                plan = stages._plan_with_spec(target, others, object_obstacle(target, cfg), start,
                                              replace(cfg, profile=profile), spec)
                stages._server_equivalent_check(plan, start, settings.profile_fallback_server_check_profile or settings.profile)
                return plan
            except PlanError as exc:
                errors.append(f"{row['id']}/{profile}: {exc}")
    if not near:
        plan = _plan_yakult_slant(target, others, start, settings, errors)
        if plan is not None:
            return plan
    if bool(load_json_config("task1_mujoco_proposed.json").get("yakult_standing_legacy_fallback", False)):
        # 2026-12-11 21:41 6물체 실기: 저상 후보 IK 해 없음 → 포기하며 이웃 놓기까지 막음.
        # 사용자 지시("조건 풀어버리고 진행")로 기존 규칙 계획을 한 번 더 시도한다.
        _LEGACY_YAKULT_BYPASS[0] = True
        try:
            return stages.plan_pick_with_fallback(target, scene, start, settings)
        except PlanError as exc:
            errors.append(f"기존 규칙: {exc}")
        finally:
            _LEGACY_YAKULT_BYPASS[0] = False
    raise PlanError("세운 야쿠르트 저상 정면 파지 포기 — " + " / ".join(errors))


def plan_if_configured(target: DetectedObject, scene: Sequence[DetectedObject], start: Sequence[float],
                       settings: OrchestratorSettings, options: Mapping[str, Any],
                       confirmed_posture: str | None) -> PickPlan | None:
    if is_standing_yakult(target, confirmed_posture):
        return plan_standing_yakult(target, scene, start, settings)
    selected = _candidate(target, confirmed_posture)
    if selected is None:
        return None
    real = replace(target, kind="")
    cfg = settings
    dx, dy = selected.get("drop_target_offset_cm", (0., 0.))
    mat = target.material
    hx, hy = cfg.sheet_half_cm[mat]
    if abs(dx) > hx or abs(dy) > hy:
        return None
    cx, cy = cfg.sheet_centers_cm[mat]
    cfg = replace(cfg, task1_drop_above_cm=selected.get("drop_above_grasp_tip_cm"),
                  grasp_z_raise_steps_cm=cfg.grasp_z_raise_steps_cm if selected.get("allow_z_raise", True) else (0.0,),
                  sheet_centers_cm={**cfg.sheet_centers_cm, mat: (cx + dx, cy + dy)})
    check_profile = settings.profile_fallback_server_check_profile or settings.profile
    try:
        if selected["primitive"] == "working":
            old_scene = [real if o.track_id == target.track_id else o for o in scene]
            plan = stages.plan_pick_with_fallback(real, old_scene, start, cfg, **options)
            stages._server_equivalent_check(plan, start, check_profile)
            return plan
        spec = _configured_spec(real, cfg, selected, options)
        others = tuple(ob for o in scene if o.track_id != target.track_id for ob in object_obstacles(o, cfg))
        for profile in dict.fromkeys((cfg.profile, *cfg.profile_fallbacks)):
            try:
                chosen = stages._plan_with_spec(real, others, object_obstacle(real, cfg), start,
                                                replace(cfg, profile=profile), spec)
                stages._server_equivalent_check(chosen, start, check_profile)
                return chosen
            except PlanError:
                continue
    except PlanError:
        return None  # 어떤 실제 움직임도 하기 전에 다음으로 원래 규칙을 사용한다.
    return None

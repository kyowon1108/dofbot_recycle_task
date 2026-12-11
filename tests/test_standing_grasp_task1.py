"""Task1 이름·종류표 폴백, 안전 기하, 생산 계획기 경계 계약."""
from dataclasses import replace
from unittest.mock import patch

import pytest

from dofbot_hybrid import grasp_strategy, stage_plan
from dofbot_hybrid.ik_pair_solver import finger_gap_cm
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.plan_types import PlanError
from dofbot_hybrid.vision_bridge import DetectedObject


def carton() -> DetectedObject:
    return DetectedObject(1, "paper", 1., -22.5, 6.8, 5., 12., 3.5, "synthetic",
                          "lying", 90., "paper_pack", "carton")


def test_inner_carton_targets_move_without_moving_rigid_obstacle() -> None:
    obj = carton()
    s = load_orchestrator_settings("conservative")

    candidates = grasp_strategy.task1_grasp_candidates(
        obj, open_gap_cm=finger_gap_cm(s.open_deg), material_cfg=s.materials[obj.material], profile=s.profile,
        default_j5_deg=s.default_j5_deg, footprint_cm=None, rim_hint_xy_cm=None, allow_rim_pinch=True,
        cup_obs=None, edge_pinch_cfg=s.flat_pouch_edge_pinch,
    )

    inner = candidates[0]
    assert inner.target_xy_cm[0] > obj.x_cm
    assert inner.top_clear_xy_cm == (obj.x_cm, obj.y_cm)
    assert inner.cuboid_dims_cm == (5., 12., 3.5)
    assert inner.prefer_vertical and inner.strict_j5


def test_name_with_mismatched_material_does_not_preempt_kind_table() -> None:
    obj = replace(carton(), material="plastic")
    assert not grasp_strategy.is_named_task1_object(obj)


def test_named_candidate_precedes_disagreeing_kind_in_real_planner() -> None:
    obj = replace(carton(), kind="paper_ball")
    s = load_orchestrator_settings("conservative")

    plan = stage_plan.plan_pick_with_fallback(obj, [obj], s.park_pose_deg, s, allow_rim_pinch=True)

    assert plan.target == obj
    assert plan.plan_note == "Task1 이름 규칙(paper_pack)"
    assert plan.spec is not None and plan.spec.cuboid_dims_cm == (5., 12., 3.5)


def test_name_kind_legacy_are_attempted_in_order() -> None:
    obj = carton()
    s = load_orchestrator_settings("conservative")

    with patch.object(stage_plan, "_plan_pick_profiles", side_effect=PlanError("검사용 계획 실패")) as calls:
        with pytest.raises(PlanError):
            stage_plan.plan_pick_with_fallback(obj, [obj], s.park_pose_deg, s)

    assert [(c.args[0].kind, c.kwargs.get("_named_task1_only", False)) for c in calls.call_args_list] == [
        ("carton", True), ("carton", False), ("", False),
    ]


def test_taught_carton_rule_keeps_carton_center_and_pitch_band() -> None:
    obj = replace(carton(), x_cm=0., y_cm=22., width_cm=3.5, length_cm=5., height_cm=12.,
                  posture="standing", grasp_yaw_deg=0.)
    s = load_orchestrator_settings("conservative")
    initial = grasp_strategy.task1_grasp_candidates(
        obj, open_gap_cm=finger_gap_cm(s.open_deg), material_cfg=s.materials[obj.material], profile=s.profile,
        default_j5_deg=s.default_j5_deg, footprint_cm=None, rim_hint_xy_cm=None, allow_rim_pinch=True,
        cup_obs=None, edge_pinch_cfg=s.flat_pouch_edge_pinch,
    )[0]

    taught = grasp_strategy.task1_taught_carton_spec(obj, initial, profile=s.profile, default_j5_deg=s.default_j5_deg, upper=True)

    assert taught is not None
    assert taught.top_clear_xy_cm == (0., 22.)
    assert taught.cuboid_dims_cm == (3.5, 5., 12.)
    assert taught.target_xy_cm == (0., 19.5)
    assert taught.pad_z_cm == 10.
    assert min(taught.task1_pitch_hints_deg) == 45. and max(taught.task1_pitch_hints_deg) == 65.


def test_only_terminal_body_front_surface_is_tolerated_in_contact_model() -> None:
    from importlib import import_module

    import numpy as np

    module = import_module("experiments.20261211_standing_grasp.teach_model")
    face = module.FrontContact((0., 20.), 0., (3.5, 5., 12.))
    cases = np.array([
        [0.0, 17.63, 5.0],  # 앞면 안 0.13cm
        [0.0, 17.72, 5.0],  # 앞면 안 0.22cm
        [1.75, 17.63, 5.0],  # 앞쪽 모서리
        [0.0, 17.63, 12.1],  # 위쪽 기존 여유 띠
        [0.0, 22.43, 5.0],  # 뒤쪽
    ])

    decisions = [face.forbidden(p[None]) for p in cases]

    assert decisions == [0, 1, 1, 1, 1]

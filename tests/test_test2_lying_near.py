"""가까운 Test2 누운 종이팩 계획 폴백. 단위 cm·서보도, Mac Python 3.12."""
from dataclasses import replace
import math

import pytest

from dofbot_hybrid import stage_plan
from dofbot_hybrid.grasp_policies import OverhaulConfig, RigidCuboidBodyChecker
from dofbot_hybrid.orch_settings import CONSERVATIVE_MIN_J34_DEG, load_orchestrator_settings
from dofbot_hybrid.pack_axis_grasp import contact_pads_cm
from dofbot_hybrid.vision_bridge import DetectedObject


def _settings():
    return replace(load_orchestrator_settings('conservative'), test2_carton_grasp=True)


def _carton(radius, yaw, width, height, name='paper_pack'):
    bearing = math.radians(108.)
    return DetectedObject(1, 'paper', .9, radius * math.cos(bearing), radius * math.sin(bearing), width, 10.7,
                          height, 'synthetic', 'lying', yaw, name, 'carton')


@pytest.mark.parametrize(('width', 'height', 'name'), [(5.7, 4.2, ''), (4.2, 4.7, 'paper_pack')])
def test_near_fallback_keeps_observed_box_and_rechecks_entire_descent(width, height, name):
    obj = _carton(9., 100., width, height, name)
    st = _settings()
    plan = stage_plan.plan_pick_with_fallback(obj, [obj], st.park_pose_deg, st)
    spec = plan.spec
    assert spec.near_carton_retry
    assert plan.target == obj
    assert spec.cuboid_dims_cm == (obj.width_cm, obj.length_cm, obj.height_cm)
    assert min(plan.grasp.servo_deg[2:4]) >= CONSERVATIVE_MIN_J34_DEG
    assert min(plan.pregrasp.servo_deg[2:4]) >= CONSERVATIVE_MIN_J34_DEG
    descending = next(step.servo_deg for step in plan.steps if step.label == '집기 하강')
    box = (*spec.top_clear_xy_cm, spec.cuboid_yaw_deg, spec.cuboid_dims_cm)
    assert RigidCuboidBodyChecker.path_clear(plan.pregrasp.servo_deg, descending, plan.open_deg, *box)
    assert RigidCuboidBodyChecker.finger_path_clear(plan.pregrasp.servo_deg, descending, plan.open_deg, *box)[0]
    cfg = OverhaulConfig.section('paper_pack')['test2_lying']
    pads = contact_pads_cm(plan, st, pad_offset_cm=cfg['min_pad_engagement_cm'])
    assert pads[:, 2].max() <= spec.max_contact_pad_z_cm
    stage_plan._server_equivalent_check(plan, st.park_pose_deg, 'conservative')


def test_wide_box_keeps_width_for_collision_check_and_uses_verified_opening_limit():
    obj = replace(_carton(12.8, 83., 6.1, 5.9), x_cm=-6.28, y_cm=11.14)
    st = _settings()
    plan = stage_plan.plan_pick_with_fallback(obj, [obj], st.park_pose_deg, st)
    wide = OverhaulConfig.section('last_resort_wide_open')
    assert plan.open_deg == wide['open_deg']
    assert plan.spec.cuboid_dims_cm == (obj.width_cm, obj.length_cm, obj.height_cm)
    assert min(plan.grasp.servo_deg[2:4]) >= CONSERVATIVE_MIN_J34_DEG


def test_near_width_beyond_supported_gap_keeps_explicit_failure():
    obj = _carton(11., 10., 6.8, 5.5)
    st = _settings()
    with pytest.raises(stage_plan.PlanError, match='관측 단변 .* 안전한 열린 집게 폭을 초과'):
        stage_plan.plan_pick_with_fallback(obj, [obj], st.park_pose_deg, st)


def test_near_retry_reports_tall_blocker_and_recovers_after_scene_changes():
    obj = replace(_carton(12.8, 83., 6.1, 5.9), x_cm=-6.28, y_cm=11.14)
    blocker = DetectedObject(2, 'paper', .92, -7.4, 17.8, 4.6, 5.4, 10.2,
                             'synthetic', 'standing', 78., '', 'carton')
    st = _settings()
    with pytest.raises(stage_plan.PlanError, match="이웃 'paper#2'"):
        stage_plan.plan_pick_with_fallback(obj, [obj, blocker], st.park_pose_deg, st)
    plan = stage_plan.plan_pick_with_fallback(obj, [obj], st.park_pose_deg, st)
    assert plan.target == obj


def test_task1_and_outside_radius_keep_existing_planning_route():
    obj = _carton(11., 10., 5.7, 4.2)
    st = _settings()
    assert not stage_plan._near_lying_carton_cfg(obj, replace(st, test2_carton_grasp=False))
    assert not stage_plan._near_lying_carton_cfg(_carton(14., 10., 5.7, 4.2), st)

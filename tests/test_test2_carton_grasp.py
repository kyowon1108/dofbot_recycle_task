"""Test2 종이팩 계획과 재관측 계약. 단위 cm·서보도, Mac Python 3.12 오프라인."""
from dataclasses import replace

import pytest

from dofbot_hybrid import pack_axis_grasp, stage_plan
from dofbot_hybrid.grasp_policies import OverhaulConfig
from dofbot_hybrid.orch_settings import CONSERVATIVE_MIN_J34_DEG, load_orchestrator_settings
from dofbot_hybrid.round_runner import _RoundMemory, _failed_pack_match, _spot_key
from dofbot_hybrid.stage_execute import _empty_check_applies
from dofbot_hybrid.vision_bridge import DetectedObject


def _settings():
    return replace(load_orchestrator_settings('conservative'), test2_carton_grasp=True)


def _standing():
    return DetectedObject(1, 'paper', .9, -4.4, 19.2, 4.3, 4.7, 11.4, 'synthetic', 'standing', 17., '', 'carton')


def _lying(name):
    return DetectedObject(2, 'paper', .9, -3.5, 12.9, 5., 10., 5., 'synthetic', 'lying', 111., name, 'carton')


@pytest.mark.parametrize('name', ['', 'paper_pack'])
def test_lying_carton_has_usable_contact_below_uncertain_top(name):
    obj = _lying(name)
    settings = _settings()
    plan = stage_plan.plan_pick_with_fallback(obj, [obj], settings.park_pose_deg, settings)
    cfg = OverhaulConfig.section('paper_pack')['test2_lying']
    pads = pack_axis_grasp.contact_pads_cm(plan, settings, pad_offset_cm=cfg['min_pad_engagement_cm'])

    assert plan.spec.cuboid_dims_cm == (obj.width_cm, obj.length_cm, obj.height_cm)
    assert plan.grasp.servo_deg[2] >= CONSERVATIVE_MIN_J34_DEG
    assert plan.grasp.servo_deg[3] >= CONSERVATIVE_MIN_J34_DEG
    assert pads[:, 2].max() <= obj.height_cm - cfg['height_overestimate_cm'] - cfg['top_inset_cm']
    assert _empty_check_applies(plan)
    stage_plan._server_equivalent_check(plan, settings.park_pose_deg, 'conservative')


def test_lying_task1_keeps_existing_named_height():
    obj = _lying('paper_pack')
    settings = replace(_settings(), test2_carton_grasp=False)
    plan = stage_plan.plan_pick_with_fallback(obj, [obj], settings.park_pose_deg, settings)
    assert plan.spec.max_contact_pad_z_cm is None
    assert plan.grasp_pad_z_cm == pytest.approx(round(obj.height_cm * 2.5 / 3.5, 2))


def test_far_carton_improves_depth_for_both_pads_under_same_safety_checks():
    obj = _standing()
    settings = _settings()
    old = stage_plan.plan_pick_with_fallback(obj, [obj], settings.park_pose_deg, replace(settings, test2_carton_grasp=False))
    plan = stage_plan.plan_pick_with_fallback(obj, [obj], settings.park_pose_deg, settings)
    cfg = pack_axis_grasp.test2_far_config(obj, settings)
    depth = obj.height_cm - pack_axis_grasp.contact_pads_cm(plan, settings)[:, 2].max()
    old_depth = obj.height_cm - pack_axis_grasp.contact_pads_cm(old, settings)[:, 2].max()

    assert depth >= cfg['min_high_pad_depth_cm']
    assert depth > old_depth
    assert min(plan.grasp.servo_deg[2:4]) >= CONSERVATIVE_MIN_J34_DEG
    stage_plan._server_equivalent_check(plan, settings.park_pose_deg, 'conservative')


def test_far_carton_retry_uses_fresh_observation_and_does_not_repeat_a_shallow_plan():
    obj = _standing()
    settings = _settings()
    old = stage_plan.plan_pick_with_fallback(obj, [obj], settings.park_pose_deg, replace(settings, test2_carton_grasp=False))
    observed = replace(obj, track_id=11, x_cm=obj.x_cm + .2, grasp_yaw_deg=obj.grasp_yaw_deg + 2.)
    retry = stage_plan.plan_pick_with_fallback(
        observed, [observed], settings.park_pose_deg, settings, failed_pack_plan=old,
    )
    old_depth = obj.height_cm - pack_axis_grasp.contact_pads_cm(old, settings)[:, 2].max()
    depth = observed.height_cm - pack_axis_grasp.contact_pads_cm(retry, settings)[:, 2].max()
    assert retry.target.track_id == observed.track_id
    assert retry.spec.top_clear_xy_cm == (observed.x_cm, observed.y_cm)
    assert '새 관측 재시도' in retry.plan_note
    assert depth >= old_depth + pack_axis_grasp.test2_far_config(observed, settings)['retry_depth_gain_cm']


def test_round_retry_matches_nearby_unique_carton_across_track_and_grid_changes():
    obj = _standing()
    settings = _settings()
    plan = stage_plan.plan_pick_with_fallback(obj, [obj], settings.park_pose_deg, settings)
    mem = _RoundMemory(failed_pack_plans={_spot_key(obj): (plan, 1)})
    fresh = replace(obj, track_id=10, x_cm=obj.x_cm + 1.2)
    elsewhere = replace(obj, track_id=12, x_cm=obj.x_cm + 8.)

    assert _spot_key(fresh) != _spot_key(obj)
    assert _failed_pack_match(mem, fresh, [fresh, elsewhere], settings) == _spot_key(obj)
    assert _failed_pack_match(mem, fresh, [fresh, obj], settings) is None
    assert _failed_pack_match(mem, elsewhere, [elsewhere], settings) is None

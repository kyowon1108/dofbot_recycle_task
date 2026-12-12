"""Step C 정적 장면·외곽 종이 파지 회귀. Pi나 로봇에 연결하지 않는다."""

from dataclasses import replace
import math

import pytest

from dofbot_hybrid.drop_orientation import DropOrientationOptimizer, HeldObjectFootprint
from dofbot_hybrid.grasp_strategy import select_grasp_strategy
from dofbot_hybrid.ik_pair_solver import _close_deg_for, _finger_dz_cm, _general_cost_key, _make_search
from dofbot_hybrid.kinematics import gripper_low_points_cm, servo_to_real, solve_continuous_pitch
from dofbot_hybrid.orch_settings import finger_gap_cm, load_orchestrator_settings
from dofbot_hybrid.placement import DROP_MIN_PAD_LOW_CM, plan_center_drop
from dofbot_hybrid.plan_types import PlanError, RepositionRequired
from dofbot_hybrid.safety import Obstacle
from dofbot_hybrid.stage_plan import plan_pick, plan_reposition
from dofbot_hybrid.stage_select import object_obstacle
from dofbot_hybrid.vision_bridge import DetectedObject


# jjamppong_static_v3.json #3(최종 융합)과 #1(검출치 그대로).
CHOCO = DetectedObject(3, "vinyl", 0.54, -9.23, 16.90, 8.95, 12.62, 1.93, "local_vlm", "flat_pouch", -67.47)
VINYL_1 = DetectedObject(1, "vinyl", 0.9485, 2.71, 15.56, 7.1, 13.49, 2.21, "yolo_v10", "flat", -48.0)
CHOCO_FOOTPRINT = (
    (-4.97, 23.10), (-5.85, 23.15), (-16.54, 18.72), (-16.23, 17.30),
    (-12.44, 11.34), (-11.27, 11.21), (-3.07, 16.51),
)
# 실패 좌표는 핸드오프의 실기 기록, paper#2 치수·yaw는 등방성 시험용이다.
PAPER_2 = DetectedObject(2, "paper", 0.94, 7.21, 22.91, 4.7, 5.2, 3.5, "yolo_v10", "mound", -36.0)
PAPER_5 = DetectedObject(5, "paper", 0.94, -8.07, 23.41, 2.4, 4.06, 2.04, "yolo_v10", "flat", 0.0)


@pytest.mark.parametrize("j5", [28.71, 208.71, 260.0])
def test_compensated_xy_places_eccentric_object_center_for_each_j5(j5: float) -> None:
    held = HeldObjectFootprint(12.62, 8.95, -67.47, (-4.24, 17.38), 28.71, (-9.23, 16.90))
    sheet = (11.33, 10.94)

    xy = held.drop_xy_for_object_center(sheet, j5)

    assert xy is not None
    assert math.dist(xy, sheet) == pytest.approx(5.013, abs=0.002)
    assert held.placed_box(xy, j5).center_xy_cm == pytest.approx(sheet, abs=0.001)


def test_edge_pinch_plans_drop_beside_recorded_vinyl_neighbor() -> None:
    from _edge_pinch_on import edge_pinch_enabled

    ctx = edge_pinch_enabled()
    ctx.__enter__()  # 2026-12-12 실기 설정은 꺼짐 — 기능 시험에서만 켠다
    try:
        _test_edge_pinch_plans_drop_beside_recorded_vinyl_neighbor_body()
    finally:
        ctx.__exit__(None, None, None)


def _test_edge_pinch_plans_drop_beside_recorded_vinyl_neighbor_body() -> None:
    settings = load_orchestrator_settings()
    sheet = settings.sheet_centers_cm["vinyl"]
    neighbor = object_obstacle(VINYL_1, settings)
    assert math.dist(sheet, (neighbor.x_cm, neighbor.y_cm)) > 4.5

    plan = plan_pick(CHOCO, (CHOCO, VINYL_1), settings.park_pose_deg, settings, footprint_cm=CHOCO_FOOTPRINT)

    assert plan.strategy_primitive == "edge_pinch"
    assert plan.grasp_tip_cm[:2] == pytest.approx((-4.24, 17.38), abs=0.01)
    assert plan.drop.ok and plan.drop.orientation is not None
    held = HeldObjectFootprint.from_detected(
        CHOCO, grasp_servo_deg=plan.grasp.servo_deg, grasp_xy_cm=plan.grasp_tip_cm[:2],
    )
    assert held is not None
    original_j5 = DropOrientationOptimizer().rank(held, sheet, neighbors=(neighbor,))
    assert original_j5 and not any(choice.collision_free for choice in original_j5)
    placed = plan.drop.orientation
    assert "center_compensate" in placed["tags"]
    assert placed["inside"] and placed["clearance_cm"] >= 0.5
    assert math.dist(placed["center_xy_cm"], sheet) <= 3.2  # 5cm 색종이 안쪽 모서리까지
    assert math.dist(placed["center_xy_cm"], plan.drop.target_xy_cm) == pytest.approx(5.01, abs=0.03)
    for servo in (plan.drop.waypoints_servo[2], plan.drop.drop_open_servo):
        assert gripper_low_points_cm(servo_to_real(servo))[2] >= DROP_MIN_PAD_LOW_CM


def test_adjacent_drop_remains_available_when_different_material_blocks_empty_sheet() -> None:
    sx, sy = load_orchestrator_settings().sheet_centers_cm["vinyl"]
    held = HeldObjectFootprint(8.0, 4.0, 0.0, (-10.0, 17.0), 90.0)
    grasp = solve_continuous_pitch(-10.0, 17.0, 1.2, gripper_deg=120.0)
    assert grasp is not None
    obstacle = Obstacle(sx, sy, 3.0, 2.0, "paper#9")

    drop = plan_center_drop("vinyl", grasp.servo_deg, neighbors=(obstacle,), held_footprint=held)

    assert drop.ok and drop.method == "adjacent_collision_fallback"
    assert math.dist(drop.target_xy_cm, (sx, sy)) == pytest.approx(6.8, abs=0.02)
    assert drop.orientation is not None and drop.orientation["clearance_cm"] >= 0.5


def test_outer_high_tilt_cost_prefers_symmetric_wrist_over_aligned_wrist() -> None:
    settings = load_orchestrator_settings("extended_verified")
    spec = select_grasp_strategy(
        PAPER_2, profile=settings.profile, open_gap_cm=finger_gap_cm(settings.open_deg),
        material_cfg=settings.materials["paper"],
    )
    assert spec is not None
    close = _close_deg_for(spec, settings)
    search = _make_search(PAPER_2, settings, spec, (), spec.target_xy_cm, close)
    search.aligned_j5_set = {253.0}
    good, bad = (
        solve_continuous_pitch(
            PAPER_2.x_cm, PAPER_2.y_cm, 2.50, profile=settings.profile,
            j5_deg=j5, gripper_deg=146.21, pitch_candidates=(50.0,), pad_offset_cm=0.7,
        )
        for j5 in (90.0, 253.0)
    )
    assert good is not None and bad is not None
    assert _finger_dz_cm(good) <= 0.5 < _finger_dz_cm(bad)

    good_cost = _general_cost_key(search, 0, 1.0, 90.0, good, good)
    bad_cost = _general_cost_key(search, 0, 1.0, 253.0, bad, bad)

    assert good_cost < bad_cost


def test_unstable_outer_paper_proposes_inward_pull() -> None:
    from unittest import mock
    from dofbot_hybrid import config
    from dofbot_hybrid.kinematics import clear_ik_memo

    # 실기에서 관측한 +1.0cm 상향만 허용 + 옛 conservative 부하 한계(65.1) 및 mound 상한 미적용 조건에서 불안정 전이를 재현한다.
    orig_limits = config.load_arm_limits()
    legacy_limits = {
        **orig_limits,
        "profiles": {
            **orig_limits["profiles"],
            "conservative": {
                **orig_limits["profiles"]["conservative"],
                "max_shoulder_load": 70.0,
                "ik_load_ratio": 0.93,
            },
        },
    }
    base_settings = load_orchestrator_settings()
    paper_cfg = {k: v for k, v in base_settings.materials["paper"].items() if k != "mound_max_pad_z_cm"}
    settings = replace(
        base_settings,
        grasp_z_raise_steps_cm=(1.0,),
        materials={**base_settings.materials, "paper": paper_cfg},
    )

    clear_ik_memo()
    try:
        with mock.patch.object(config, "load_arm_limits", return_value=legacy_limits), \
                mock.patch("dofbot_hybrid.ik_pair_solver.soft_ball_pad_cap_cm", return_value=None):
            with pytest.raises(RepositionRequired) as proposal:
                plan_pick(PAPER_2, (PAPER_2,), settings.park_pose_deg, settings, allow_reposition=True)
    finally:
        clear_ik_memo()

    assert proposal.value.spec.grasp_primitive == "reposition"
    reposition = plan_reposition(PAPER_2, (PAPER_2,), settings.park_pose_deg, settings)
    target_r = math.hypot(*reposition.grasp_tip_cm[:2])
    assert reposition.strategy_primitive == "reposition"
    assert target_r <= 19.5 < math.hypot(PAPER_2.x_cm, PAPER_2.y_cm)


def test_unstable_outer_paper_does_not_force_direct_grip_when_pull_disabled() -> None:
    from unittest import mock
    from dofbot_hybrid import config
    from dofbot_hybrid.kinematics import clear_ik_memo

    orig_limits = config.load_arm_limits()
    legacy_limits = {
        **orig_limits,
        "profiles": {
            **orig_limits["profiles"],
            "conservative": {
                **orig_limits["profiles"]["conservative"],
                "max_shoulder_load": 70.0,
                "ik_load_ratio": 0.93,
            },
        },
    }
    base_settings = load_orchestrator_settings()
    paper_cfg = {k: v for k, v in base_settings.materials["paper"].items() if k != "mound_max_pad_z_cm"}
    settings = replace(
        base_settings,
        grasp_z_raise_steps_cm=(1.0,),
        materials={**base_settings.materials, "paper": paper_cfg},
    )

    clear_ik_memo()
    try:
        with mock.patch.object(config, "load_arm_limits", return_value=legacy_limits), \
                mock.patch("dofbot_hybrid.ik_pair_solver.soft_ball_pad_cap_cm", return_value=None):
            with pytest.raises(PlanError) as rejected:
                plan_pick(PAPER_2, (PAPER_2,), settings.park_pose_deg, settings, allow_reposition=False)
    finally:
        clear_ik_memo()

    assert not isinstance(rejected.value, RepositionRequired)


def test_thin_folded_paper_uses_tighter_close_width_and_servo_gap() -> None:
    settings = load_orchestrator_settings()

    plan = plan_pick(PAPER_5, (PAPER_5,), settings.park_pose_deg, settings)

    assert plan.spec is not None and 1.0 <= plan.spec.close_width_cm <= 1.30
    assert finger_gap_cm(plan.close_deg) == pytest.approx(0.94, abs=0.02)

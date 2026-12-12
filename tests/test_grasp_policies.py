"""OOP 파지·놓기 정책(`grasp_policies.py`) 및 Task 1/6물체 실기 회귀 방지 테스트."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from dofbot_hybrid.drop_orientation import DropOrientationChoice, OrientedBox
from dofbot_hybrid.grasp_policies import (
    CupFallbackGuardPolicy,
    DropRelaxationPolicy,
    PaperPackPolicy,
    RigidCuboidBodyChecker,
    VinylGraspGuardPolicy,
)
from dofbot_hybrid.grasp_strategy import select_grasp_strategy
from dofbot_hybrid.ik_pair_solver import _general_cost_key, _make_search
from dofbot_hybrid.live_detector import CupObservation
from dofbot_hybrid.orchestrator import (
    PlanError,
    PickPlan,
    PickResult,
    finger_gap_cm,
    load_orchestrator_settings,
    plan_pick_with_fallback,
)
from dofbot_hybrid.placement import Obstacle, plan_center_drop
from dofbot_hybrid.round_runner import OracleOrchestrator, _RoundMemory
from dofbot_hybrid.stage_plan import _plan_with_spec
from dofbot_hybrid.stage_select import object_obstacle
from dofbot_hybrid.vision_bridge import DetectedObject


class PaperPackPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_orchestrator_settings()
        self.open_gap = finger_gap_cm(self.settings.open_deg)

    def test_lying_paper_pack_is_rigid_and_no_15deg_skew(self) -> None:
        pack = DetectedObject(
            track_id=1,
            material="paper",
            confidence=0.95,
            x_cm=11.0,
            y_cm=15.0,
            width_cm=5.0,
            length_cm=12.0,
            height_cm=3.5,
            source="yolo",
            posture="lying_wide",
            grasp_yaw_deg=110.0,
            known_object="paper_pack",
        )
        spec = select_grasp_strategy(
            pack,
            open_gap_cm=self.open_gap,
            material_cfg=self.settings.materials["paper"],
            profile="conservative",
            default_j5_deg=self.settings.default_j5_deg,
        )
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.grasp_primitive, "center_enclose")
        self.assertTrue(spec.strict_j5)
        self.assertLessEqual(spec.pad_z_cm, 1.50)
        self.assertGreaterEqual(spec.close_width_cm, 2.6)
        self.assertLessEqual(spec.close_width_cm, 4.4)
        j0 = spec.j5_candidates[0]
        for j in spec.j5_candidates[1:]:
            self.assertLessEqual(abs(j - j0), 4.1)

        search = _make_search(pack, self.settings, spec, (), spec.target_xy_cm, 95.0)
        self.assertFalse(search.is_soft)
        self.assertFalse(search.outer_paper)

        plan = plan_pick_with_fallback(pack, [pack], self.settings.park_pose_deg, self.settings)
        self.assertLess(float(plan.grasp.tip_cm[2]), 3.0)

    def test_standing_paper_pack_top_down_deep_grip_zero_body_penetration(self) -> None:
        pack = DetectedObject(
            track_id=1,
            material="paper",
            confidence=0.97,
            x_cm=-4.15,
            y_cm=11.92,
            width_cm=3.5,
            length_cm=5.0,
            height_cm=12.0,
            source="yolo",
            posture="standing",
            grasp_yaw_deg=135.0,
            known_object="paper_pack",
        )
        plan = plan_pick_with_fallback(pack, [pack], self.settings.park_pose_deg, self.settings)
        # 2026-12-12 사용자 지시: 세운 팩은 집게 축이 팩 중심축을 지나는 '축 관통 감싸기'(수직→비스듬)로 잡는다.
        self.assertIn("축 관통 감싸기", plan.plan_note)
        # 윗면(12.0cm)을 아슬아슬 스치지 않고 충분한 깊이(tip_z <= 10.6cm)로 파지
        self.assertLessEqual(float(plan.grasp.tip_cm[2]), 10.6)
        dims = (3.5, 5.0, 12.0)
        # 제자리 닫기: 집게는 손가락이 팩에 닿는 J6에서 멈추므로 그 J6 모양으로 몸체 침범을 본다(계획기와 같은 기준).
        from dofbot_hybrid.orch_settings import close_angle_for_width
        eff = PaperPackPolicy.fk_side_eff_width_cm(plan.grasp.real_deg[:5], 3.5, 5.0, pack.grasp_yaw_deg)
        contact_j6 = float(close_angle_for_width(eff, 1.0))
        self.assertEqual(
            RigidCuboidBodyChecker.inside_count(
                plan.grasp.real_deg[:5], contact_j6, pack.x_cm, pack.y_cm, pack.grasp_yaw_deg, dims
            ),
            0,
        )

    def test_standing_paper_pack_side_enclose_radial_standoff_zero_penetration(self) -> None:
        pack = DetectedObject(
            track_id=2,
            material="paper",
            confidence=0.96,
            x_cm=0.0,
            y_cm=20.0,
            width_cm=3.5,
            length_cm=5.0,
            height_cm=12.0,
            source="yolo",
            posture="standing",
            grasp_yaw_deg=90.0,
            known_object="paper_pack",
        )
        spec_side = select_grasp_strategy(
            pack,
            open_gap_cm=self.open_gap,
            material_cfg=self.settings.materials["paper"],
            profile="conservative",
            default_j5_deg=self.settings.default_j5_deg,
            exclude_primitives=("center_enclose",),
        )
        self.assertIsNotNone(spec_side)
        assert spec_side is not None
        self.assertEqual(spec_side.grasp_primitive, "side_enclose")
        self.assertEqual(spec_side.recommended_j5_deg, 90.0)
        self.assertIsNotNone(spec_side.insertion_dir_xy)

        plan = _plan_with_spec(
            pack, (), object_obstacle(pack, self.settings), self.settings.park_pose_deg, self.settings, spec_side
        )
        self.assertEqual(plan.strategy_primitive, "side_enclose")
        self.assertTrue(plan.drop.ok)
        self.assertLess(
            math.hypot(plan.pregrasp.tip_cm[0], plan.pregrasp.tip_cm[1]),
            math.hypot(pack.x_cm, pack.y_cm) - 2.0,
        )
        dims = (3.5, 5.0, 12.0)
        # close_in_place(side_enclose) 활성 시 팔은 고정되고 손가락이 팩에 닿는 접촉 J6에서 정지·몸체 검사를 수행한다.
        from dofbot_hybrid.orch_settings import close_angle_for_width

        eff_w = PaperPackPolicy.fk_side_eff_width_cm(plan.grasp.real_deg[:5], dims[0], dims[1], pack.grasp_yaw_deg)
        contact_j6 = min(max(float(close_angle_for_width(eff_w, 1.0)), float(plan.open_deg)), float(plan.close_deg))
        self.assertEqual(
            RigidCuboidBodyChecker.inside_count(
                plan.grasp.real_deg[:5], plan.open_deg, pack.x_cm, pack.y_cm, pack.grasp_yaw_deg, dims
            ),
            0,
        )
        self.assertEqual(
            RigidCuboidBodyChecker.inside_count(
                plan.grasp.real_deg[:5], contact_j6, pack.x_cm, pack.y_cm, pack.grasp_yaw_deg, dims
            ),
            0,
        )
        self.assertTrue(
            RigidCuboidBodyChecker.path_clear(
                plan.pregrasp.servo_deg,
                plan.steps[1].servo_deg,
                plan.open_deg,
                pack.x_cm,
                pack.y_cm,
                pack.grasp_yaw_deg,
                dims,
            )
        )


class VinylAndCupPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_orchestrator_settings()

    def test_vinyl_floating_guard_blocks_floating_return(self) -> None:
        vinyl = DetectedObject(
            track_id=6,
            material="vinyl",
            confidence=0.90,
            x_cm=0.0,
            y_cm=26.5,
            width_cm=4.5,
            length_cm=11.0,
            height_cm=2.21,
            source="yolo",
            posture="flat",
            grasp_yaw_deg=90.0,
        )
        fake_plan = SimpleNamespace(grasp=SimpleNamespace(tip_cm=(0.0, 26.5, 3.26)))
        self.assertTrue(VinylGraspGuardPolicy.is_floating_grasp(vinyl, fake_plan))

        floating_plan = SimpleNamespace(
            grasp=SimpleNamespace(tip_cm=(0.0, 26.5, 3.26)),
            plan_note="",
            steps=(),
        )
        with patch("dofbot_hybrid.stage_plan.plan_pick", return_value=floating_plan):
            with self.assertRaises(PlanError) as ctx:
                plan_pick_with_fallback(vinyl, [vinyl], self.settings.park_pose_deg, self.settings)
        self.assertIn("허공 파지 차단", str(ctx.exception))

    def test_elongated_vinyl_cost_key_prefers_aligned_over_z_tip_even_in_band2(self) -> None:
        vinyl = DetectedObject(
            track_id=3,
            material="vinyl",
            confidence=0.90,
            x_cm=-10.0,
            y_cm=18.0,
            width_cm=4.2,
            length_cm=11.0,
            height_cm=2.21,
            source="yolo",
            posture="flat",
            grasp_yaw_deg=25.0,
        )
        spec = select_grasp_strategy(
            vinyl,
            open_gap_cm=finger_gap_cm(self.settings.open_deg),
            material_cfg=self.settings.materials["vinyl"],
            profile="conservative",
            default_j5_deg=self.settings.default_j5_deg,
        )
        assert spec is not None
        search = _make_search(vinyl, self.settings, spec, (), (vinyl.x_cm, vinyl.y_cm), 120.0)
        cand_hi = SimpleNamespace(tip_cm=(-10.0, 18.0, 2.35), shoulder_load=35.0, tilt_from_vertical_deg=20.0)
        cand_lo = SimpleNamespace(tip_cm=(-10.0, 18.0, 2.25), shoulder_load=35.0, tilt_from_vertical_deg=20.0)
        aligned_j5 = spec.j5_candidates[0]
        misaligned_j5 = 90.0 if abs(aligned_j5 - 90.0) > 15.0 else 15.0
        k_aligned = _general_cost_key(search, 0, 0.0, aligned_j5, cand_hi, cand_hi)
        k_misaligned = _general_cost_key(search, 0, 0.0, misaligned_j5, cand_lo, cand_lo)
        self.assertLess(k_aligned, k_misaligned)

    def test_excluded_inverted_cup_returns_none_instead_of_unknown_posture(self) -> None:
        cup = DetectedObject(
            track_id=2,
            material="plastic",
            confidence=0.94,
            x_cm=5.6,
            y_cm=14.2,
            width_cm=5.9,
            length_cm=6.2,
            height_cm=5.3,
            source="yolo",
            posture="inverted",
            grasp_yaw_deg=45.0,
        )
        obs = CupObservation(is_cup_like=True, posture="inverted", reason="빨간 바닥 위")
        self.assertTrue(CupFallbackGuardPolicy.should_abort_excluded_inverted(obs, ("inverted_body_enclose",)))
        spec = select_grasp_strategy(
            cup,
            open_gap_cm=finger_gap_cm(self.settings.open_deg),
            material_cfg=self.settings.materials["plastic"],
            profile="conservative",
            default_j5_deg=self.settings.default_j5_deg,
            allow_rim_pinch=True,
            allow_reposition=True,
            cup_obs=obs,
            exclude_primitives=("inverted_body_enclose",),
        )
        self.assertIsNone(spec)

    def test_round_runner_does_not_lock_plastic_reposition_on_aborted_motion(self) -> None:
        planner = OracleOrchestrator.__new__(OracleOrchestrator)
        planner.settings = self.settings
        planner._note = lambda *_a, **_kw: None
        planner.decision_log = SimpleNamespace(active=lambda: None)
        planner.stop_event = SimpleNamespace(is_set=lambda: False)
        mem = _RoundMemory()
        cup = DetectedObject(
            track_id=2,
            material="plastic",
            confidence=0.9,
            x_cm=5.6,
            y_cm=14.2,
            width_cm=5.9,
            length_cm=6.2,
            height_cm=5.3,
            source="yolo",
            posture="lying",
        )
        fake_plan = PickPlan(
            target=cup,
            neighbors=(),
            grasp_tip_cm=(5.6, 14.2, 2.0),
            open_deg=40.0,
            close_deg=90.0,
            grasp=SimpleNamespace(),
            pregrasp=SimpleNamespace(),
            drop=SimpleNamespace(method="reposition_short_push", target_xy_cm=(5.6, 14.2)),
            steps=(),
            strategy_primitive="reposition",
        )
        aborted_res = PickResult(
            success=False,
            track_id=2,
            material="plastic",
            reason="중단",
            moves_done=0,
            moves_total=1,
            motion_ok=False,
            abandoned=True,
        )
        planner._record_outcome(fake_plan, aborted_res, mem)
        self.assertNotIn("plastic", mem.repositioned_materials)


class DropRelaxationPolicyTests(unittest.TestCase):
    def test_drop_relaxation_allows_minor_sheet_edge_overhang_only_when_neighbor_clear(self) -> None:
        box = OrientedBox(center_xy_cm=(-13.13, 8.34), length_cm=7.1, width_cm=4.0, major_deg=90.0)
        ok_choice = DropOrientationChoice(
            j5_real_deg=90.0,
            j5_servo_deg=86.0,
            box=box,
            clearance_cm=2.5,
            inside=False,
            outside_cm=0.8,
            align_err_deg=5.0,
            j5_delta_deg=0.0,
        )
        self.assertTrue(DropRelaxationPolicy.is_relaxed_acceptable(ok_choice, min_clearance_cm=0.5))

        collide_choice = DropOrientationChoice(
            j5_real_deg=90.0,
            j5_servo_deg=86.0,
            box=box,
            clearance_cm=0.2,
            inside=False,
            outside_cm=0.4,
            align_err_deg=5.0,
            j5_delta_deg=0.0,
        )
        self.assertFalse(DropRelaxationPolicy.is_relaxed_acceptable(collide_choice, min_clearance_cm=0.5))

        huge_outside = DropOrientationChoice(
            j5_real_deg=90.0,
            j5_servo_deg=86.0,
            box=box,
            clearance_cm=3.0,
            inside=False,
            outside_cm=2.2,
            align_err_deg=5.0,
            j5_delta_deg=0.0,
        )
        self.assertFalse(DropRelaxationPolicy.is_relaxed_acceptable(huge_outside, min_clearance_cm=0.5))

    def test_drop_relaxed_edge_off_by_default_and_separates_failure_reasons(self) -> None:
        from dofbot_hybrid.drop_orientation import HeldObjectFootprint

        settings = load_orchestrator_settings()
        yakult = DetectedObject(
            track_id=4,
            material="plastic",
            confidence=0.95,
            x_cm=9.61,
            y_cm=19.21,
            width_cm=4.01,
            length_cm=7.06,
            height_cm=8.4,
            source="yolo",
            posture="standing",
            grasp_yaw_deg=153.4,
        )
        plan = plan_pick_with_fallback(
            yakult, [yakult], settings.park_pose_deg, settings, allow_rim_pinch=True, allow_reposition=True
        )
        self.assertTrue(plan.drop.ok)

        # 주황 색종이와 인접 구역을 이웃이 모두 막고 있을 때 이웃 충돌 사유를 분리 보고해야 한다
        blockers = (
            Obstacle(x_cm=-13.13, y_cm=8.34, radius_cm=5.4, height_cm=4.5, name="vinyl#2"),
            Obstacle(x_cm=-6.5, y_cm=11.5, radius_cm=5.0, height_cm=4.5, name="paper#1"),
            Obstacle(x_cm=-19.5, y_cm=12.0, radius_cm=5.0, height_cm=4.5, name="vinyl#3"),
        )
        held = HeldObjectFootprint.from_detected(
            yakult, grasp_servo_deg=plan.grasp.servo_deg, grasp_xy_cm=(yakult.x_cm, yakult.y_cm)
        )
        blocked_drop = plan_center_drop(
            "plastic",
            plan.grasp.servo_deg,
            neighbors=blockers,
            profile="conservative",
            open_deg=settings.open_deg,
            sheet_centers_cm=settings.sheet_centers_cm,
            held_footprint=held,
        )
        self.assertFalse(blocked_drop.ok)
        self.assertIn("이웃", blocked_drop.failure_detail)


if __name__ == "__main__":
    unittest.main()

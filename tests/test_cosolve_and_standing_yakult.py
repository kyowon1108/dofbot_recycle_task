"""Round 2 세운 야쿠르트(2.55, 13.21) 공동 기울기 탐색(Co-solve), J5=90° 고정, extended pregrasp 비음수 J3/J4 우선 시험."""

import sys
import unittest
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import OrchestratorTestBase  # noqa: E402

from dofbot_hybrid.grasp_strategy import select_grasp_strategy  # noqa: E402
from dofbot_hybrid.kinematics import solve_continuous_pitch  # noqa: E402
from dofbot_hybrid.stage_plan import _top_clear_low_z, plan_pick_with_fallback  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402


class TestCosolveAndStandingYakult(OrchestratorTestBase):
    """열림×닫힘 공동 기울기 탐색·원통 J5=90° 고정·extended pregrasp 비음수 J3/J4 검증."""

    def test_round2_standing_yakult_recovers_under_conservative(self) -> None:
        paper1 = DetectedObject(1, "paper", 0.94, -7.91, 25.34, 5.79, 9.06, 4.36, "yolo_v10", "mound", -46.3)
        plastic2 = DetectedObject(2, "plastic", 0.9358, 2.55, 13.21, 4.32, 4.34, 8.4, "yolo_v10", "standing", -92.15)
        vinyl3 = DetectedObject(3, "vinyl", 0.92, 3.5, 22.1, 6.2, 8.1, 2.2, "yolo_v10", "flat", 12.0)
        paper4 = DetectedObject(4, "paper", 0.93, -6.3, 9.8, 4.7, 5.1, 3.6, "yolo_v10", "mound", 20.0)
        start_q = [170.2, 151.2, 9.9, 9.6, 85.9, 39.8]

        plan = plan_pick_with_fallback(
            plastic2,
            [paper1, plastic2, vinyl3, paper4],
            start_q,
            self.settings,
            allow_rim_pinch=True,
        )
        # 2026-12-12 플라스틱 제자리 닫기 뒤 이 장면은 실기 검증 프로필(extended_verified)로 풀린다(보상 닫기 시절 conservative).
        self.assertIn(plan.profile, ("conservative", "extended_verified"))
        self.assertEqual(plan.strategy_primitive, "center_enclose")
        self.assertAlmostEqual(plan.grasp.real_deg[4], 90.0, delta=0.5)
        self.assertIsNotNone(plan.spec)
        open_q = next(s.servo_deg for s in plan.steps if s.label == "집기 하강")
        open_sol = solve_continuous_pitch(
            plan.spec.target_xy_cm[0],
            plan.spec.target_xy_cm[1],
            plan.grasp_pad_z_cm,
            profile="conservative",
            j5_deg=90.0,
            gripper_deg=self.settings.open_deg,
            pitch_candidates=[round(plan.grasp.tilt_from_vertical_deg - 4), round(plan.grasp.tilt_from_vertical_deg)],
            pad_offset_cm=1.1,
        )
        c_low = _top_clear_low_z(plan.spec, plan.grasp, plan.close_deg)
        if c_low is not None and plan.spec.top_clear_min_z_cm is not None:
            self.assertGreaterEqual(c_low, plan.spec.top_clear_min_z_cm)
        self.assertIsNotNone(open_sol)
        self.assertEqual(len(open_q), 6)

    def test_standing_non_cup_plastic_locks_j5_90_despite_fisheye_elongation(self) -> None:
        for y_cm in (18.0, 21.0):
            with self.subTest(y_cm=y_cm):
                yakult_far = DetectedObject(5, "plastic", 0.94, 2.0, y_cm, 4.3, 6.5, 8.4, "yolo_v10", "standing", -12.0)
                spec = select_grasp_strategy(
                    yakult_far,
                    open_gap_cm=5.82,
                    material_cfg=self.settings.materials["plastic"],
                    allow_rim_pinch=True,
                )
                self.assertIsNotNone(spec)
                self.assertEqual(spec.j5_candidates, (90.0,))
                self.assertNotIn(180.0, spec.j5_candidates)

    def test_extended_pregrasp_prefers_nonneg_j34_when_feasible(self) -> None:
        sol = solve_continuous_pitch(
            2.55,
            13.21,
            12.0,
            profile="extended_verified",
            j5_deg=90.0,
            gripper_deg=40.0,
            prefer_nonneg_j34=True,
        )
        self.assertIsNotNone(sol)
        self.assertGreaterEqual(sol.servo_deg[2], 0.0)
        self.assertGreaterEqual(sol.servo_deg[3], 0.0)

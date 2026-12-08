"""5×5cm 색종이 중심 판정 기반 놓기 계획기 검증 테스트."""

import unittest

from dofbot_hybrid.kinematics import gripper_low_points_cm, servo_to_real, solve_continuous_pitch
from dofbot_hybrid.placement import DROP_MIN_PAD_LOW_CM, Obstacle, plan_center_drop


class TestPlacement5cm(unittest.TestCase):
    def test_all_three_materials_succeed_on_5cm_sheets(self):
        # 23cm 호 내부에서 집은 가상의 대표 자세 3개
        grasp_cases = [
            ("paper", (-10.0, 17.0, 1.8)),
            ("vinyl", (4.0, 16.0, 1.2)),
            ("plastic", (-3.0, 18.0, 2.0)),
        ]
        for material, (gx, gy, gz) in grasp_cases:
            grasp_sol = solve_continuous_pitch(gx, gy, gz, profile="conservative", gripper_deg=120.0)
            self.assertIsNotNone(grasp_sol, f"{material} 집기 자세 실패")
            plan = plan_center_drop(material, grasp_sol.servo_deg, neighbors=(), profile="conservative")
            self.assertTrue(plan.ok, f"{material} 5cm 놓기 계획 실패: {plan.reason}")
            self.assertEqual(len(plan.waypoints_servo), 4)
            self.assertGreaterEqual(plan.carry_height_cm, 10.0)
            drop_low = gripper_low_points_cm(servo_to_real(plan.waypoints_servo[2]))[2]
            open_low = gripper_low_points_cm(servo_to_real(plan.drop_open_servo))[2]
            self.assertGreaterEqual(drop_low, DROP_MIN_PAD_LOW_CM)
            self.assertGreaterEqual(open_low, DROP_MIN_PAD_LOW_CM)

    def test_obstacle_avoidance_picks_higher_carry_or_blocks(self):
        # plastic 왼쪽(-11.0, 12.5) -> vinyl 오른쪽(11.7, 10.9) 운반 경로 정중앙(0.0, 12.5)에 높이 8.4cm 야쿠르트 배치
        grasp_sol = solve_continuous_pitch(-11.0, 12.5, 1.5, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(grasp_sol)
        tall_neighbor = Obstacle(x_cm=0.0, y_cm=12.5, radius_cm=2.0, height_cm=8.4, name="yakult_middle")
        plan = plan_center_drop("vinyl", grasp_sol.servo_deg, neighbors=(tall_neighbor,), profile="conservative")
        # 14cm 또는 16cm 운반 높이로 중간 장애물을 넘어 회피 성공해야 함
        self.assertTrue(plan.ok, f"장애물 회피 계획 실패: {plan.reason}")
        self.assertGreaterEqual(plan.carry_height_cm, 14.0)

    def test_cross_quadrant_drop_no_floor_dip(self) -> None:
        from dofbot_hybrid.kinematics import tip_state
        from dofbot_hybrid.safety import check_segment

        # +x 영역에서 집은 뒤 -x 영역의 plastic 색종이(-11.0, 10.0)로 이동해 하강 시 바닥 침하/불일치 없음 검증
        grasp_sol = solve_continuous_pitch(10.0, 15.0, 1.8, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(grasp_sol)
        plan = plan_center_drop("plastic", grasp_sol.servo_deg, neighbors=(), profile="conservative")
        self.assertTrue(plan.ok, plan.reason)
        carry_q = plan.waypoints_servo[1]
        drop_q = plan.waypoints_servo[2]
        tip_m, _, _ = tip_state(servo_to_real(drop_q))
        self.assertAlmostEqual(float(tip_m[2]) * 100.0, plan.drop_z_cm, delta=0.25)
        seg = check_segment(carry_q, drop_q, neighbors=(), steps=41, profile="conservative")
        self.assertTrue(seg.ok, seg.reason)
        self.assertGreaterEqual(seg.min_pad_z_cm, 0.2)

    def test_plan_center_drop_custom_sheet_centers_override(self) -> None:
        from dofbot_hybrid.config import load_sheets_5cm

        default_paper = tuple(load_sheets_5cm()["bins"]["paper"]["center_cm"])
        custom_centers = {
            "paper": (-2.5, 20.5),
            "vinyl": (12.0, 11.5),
            "plastic": (-12.5, 9.5),
        }
        grasp_sol = solve_continuous_pitch(5.0, 17.0, 1.8, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(grasp_sol)
        plan_custom = plan_center_drop(
            "paper",
            grasp_sol.servo_deg,
            neighbors=(),
            profile="conservative",
            sheet_centers_cm=custom_centers,
        )
        self.assertTrue(plan_custom.ok, plan_custom.reason)
        self.assertAlmostEqual(plan_custom.target_xy_cm[0], custom_centers["paper"][0], delta=0.6)
        self.assertAlmostEqual(plan_custom.target_xy_cm[1], custom_centers["paper"][1], delta=0.6)

        plan_default = plan_center_drop("paper", grasp_sol.servo_deg, neighbors=(), profile="conservative")
        self.assertTrue(plan_default.ok, plan_default.reason)
        self.assertAlmostEqual(plan_default.target_xy_cm[0], default_paper[0], delta=0.6)
        self.assertAlmostEqual(plan_default.target_xy_cm[1], default_paper[1], delta=0.6)


if __name__ == "__main__":
    unittest.main()

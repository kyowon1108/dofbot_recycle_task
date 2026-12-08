"""안전 게이트(`safety.py`) 단위 및 회귀 검증 테스트."""

from __future__ import annotations

import math
import unittest

from dofbot_hybrid.kinematics import arm_points, gripper_low_points_cm, servo_to_real, solve_continuous_pitch
from dofbot_hybrid.orchestrator import load_orchestrator_settings
from dofbot_hybrid.safety import (
    OBSERVED_CONTACT_PAD_FLOOR_CM,
    PAD_FLOOR_CM,
    REAR_LOW_Z_LIMIT_CM,
    Obstacle,
    check_pose,
    check_segment,
    rear_ok,
)


class TestSafetyGate(unittest.TestCase):
    def test_park_pose_passes_check_pose(self) -> None:
        st = load_orchestrator_settings(profile="conservative")
        rep = check_pose(st.park_pose_deg, profile="conservative")
        self.assertTrue(rep.ok, rep.reason)

    def test_observed_segment_checks_goal_and_contact_floor(self) -> None:
        st = load_orchestrator_settings(profile="conservative")
        base_sol = solve_continuous_pitch(0.0, 14.0, 0.4, profile="conservative", gripper_deg=40.0)
        self.assertIsNotNone(base_sol)

        # observed_contact_pad_floor_cm(0.0) <= pad_low < pad_floor_cm(0.2): observed=True만 통과
        q_contact = list(base_sol.servo_deg)
        q_contact[1] -= 1.0
        _, _, pad_contact = gripper_low_points_cm(servo_to_real(q_contact))
        self.assertGreaterEqual(pad_contact, OBSERVED_CONTACT_PAD_FLOOR_CM)
        self.assertLess(pad_contact, PAD_FLOOR_CM)
        self.assertTrue(check_segment(st.park_pose_deg, q_contact, observed=True, profile="conservative").ok)
        self.assertFalse(check_segment(st.park_pose_deg, q_contact, observed=False, profile="conservative").ok)

        # pad_low < observed_contact_pad_floor_cm: observed=True라도 goal을 검사하므로 반드시 거부되어야 함
        q_floor = list(base_sol.servo_deg)
        q_floor[1] -= 2.0
        _, _, pad_floor = gripper_low_points_cm(servo_to_real(q_floor))
        self.assertLess(pad_floor, OBSERVED_CONTACT_PAD_FLOOR_CM)
        rep_bad = check_segment(st.park_pose_deg, q_floor, observed=True, profile="conservative")
        self.assertFalse(rep_bad.ok)
        self.assertIn("바닥 여유 위반", rep_bad.reason)

    def test_arm_link_collision_with_tall_neighbor_rejected(self) -> None:
        sol_reach = solve_continuous_pitch(0.0, 20.0, 2.5, profile="conservative", gripper_deg=40.0)
        self.assertIsNotNone(sol_reach)
        pts_cm = arm_points(servo_to_real(sol_reach.servo_deg))[0] * 100.0
        link_mid = (pts_cm[2] + pts_cm[3]) * 0.5
        tall_obs = Obstacle(
            float(link_mid[0]),
            float(link_mid[1]),
            radius_cm=3.5,
            height_cm=15.0,
            name="tall_link_blocker",
        )
        # 손끝(tip_cm)은 장애물에서 5cm 이상 떨어져 있어도 팔 링크 충돌로 차단되어야 함
        self.assertGreater(math.hypot(tall_obs.x_cm - pts_cm[-1][0], tall_obs.y_cm - pts_cm[-1][1]), 5.0)
        rep = check_pose(sol_reach.servo_deg, neighbors=(tall_obs,), profile="conservative")
        self.assertFalse(rep.ok)
        self.assertIn("충돌 위험", rep.reason)

    def test_rear_low_hull_rejected_while_high_rear_allowed(self) -> None:
        st = load_orchestrator_settings(profile="conservative")
        hull_park, _, _ = gripper_low_points_cm(servo_to_real(st.park_pose_deg))
        # park_pose_deg는 높은 위치(z >= REAR_LOW_Z_LIMIT_CM)이므로 통과해야 함
        self.assertTrue(any(float(pt[2]) >= REAR_LOW_Z_LIMIT_CM for pt in hull_park))
        self.assertTrue(check_pose(st.park_pose_deg, profile="conservative").ok)

        # 작업 범위·부하 한계 이내이면서 z < REAR_LOW_Z_LIMIT_CM 구간이 뒤쪽 보드 금지 구역에 걸리면 차단
        q_rear_low = (30.0, 130.0, 145.0, 135.0, 86.0, 40.0)
        hull_low, _, _ = gripper_low_points_cm(servo_to_real(q_rear_low))
        self.assertTrue(
            any(float(pt[2]) < REAR_LOW_Z_LIMIT_CM and not rear_ok(float(pt[0]), float(pt[1])) for pt in hull_low)
        )
        rep = check_pose(q_rear_low, profile="conservative")
        self.assertFalse(rep.ok)
        self.assertIn("작업 범위/어깨 부하 한계 초과", rep.reason)


if __name__ == "__main__":
    unittest.main()

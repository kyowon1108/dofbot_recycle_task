"""연속-피치 통합 IK 및 12/07 손 교시 FK 기준 검증 테스트."""

import math
import unittest

from dofbot_hybrid.kinematics import (
    TIP_CORR_CM,
    arm_points,
    pad_center_cm,
    pad_mid_offset_cm,
    servo_to_real,
    shoulder_load,
    solve_continuous_pitch,
    tip_state,
)


class TestKinematicsContinuous(unittest.TestCase):
    def test_hand_guided_fk_matches_20261207_measurements(self):
        # 12/07 근거리 손 교시: [123.1, 89.1, -15.0, 33.1, 172.1, 29.3] -> (-6.3, 9.6, 0.5), r=11.5
        near_q = [123.1, 89.1, -15.0, 33.1, 172.1, 29.3]
        tip_m, _, tilt = tip_state(servo_to_real(near_q))
        self.assertAlmostEqual(float(tip_m[0]) * 100.0, -6.28, places=1)
        self.assertAlmostEqual(float(tip_m[1]) * 100.0, 9.65, places=1)
        self.assertAlmostEqual(math.hypot(float(tip_m[0]) * 100.0, float(tip_m[1]) * 100.0), 11.51, places=1)
        self.assertAlmostEqual(90.0 - tilt, 79.3, places=1)

        # 12/07 원거리 손 교시: [93.7, 30.2, 27.8, 92.5, 84.4, 28.6] -> (-1.8, 26.8, 0.4), r=26.9, load=73.4
        far_q = [93.7, 30.2, 27.8, 92.5, 84.4, 28.6]
        real_far = servo_to_real(far_q)
        pts, _ = arm_points(real_far)
        tip_far, _, tilt_far = tip_state(real_far)
        self.assertAlmostEqual(float(tip_far[0]) * 100.0, -1.79, places=1)
        self.assertAlmostEqual(float(tip_far[1]) * 100.0, 26.82, places=1)
        self.assertAlmostEqual(shoulder_load(pts), 73.36, places=1)
        self.assertAlmostEqual(90.0 - tilt_far, 35.7, places=1)

    def test_near_pose_picks_vertical_in_conservative_profile(self):
        sol = solve_continuous_pitch(-6.3, 9.6, 1.0, profile="conservative", preferred_mode="auto")
        self.assertIsNotNone(sol)
        self.assertEqual(sol.approach_class, "vertical")
        self.assertLessEqual(sol.tilt_from_vertical_deg, 25.0)
        self.assertGreaterEqual(sol.pad_low_cm, 0.3)

    def test_far_pose_blocked_in_conservative_but_reachable_in_extended(self):
        from unittest import mock
        from dofbot_hybrid import config
        from dofbot_hybrid.kinematics import clear_ik_memo
        from dofbot_hybrid.safety import check_pose

        # 1) 옛 conservative(max_shoulder_load=70.0, ik_load_ratio=0.93 -> 65.1) 기준 부하 격리 검증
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
        clear_ik_memo()
        try:
            with mock.patch.object(config, "load_arm_limits", return_value=legacy_limits):
                sol_cons = solve_continuous_pitch(-1.8, 26.5, 1.5, profile="conservative", preferred_mode="auto")
                self.assertIsNone(sol_cons)

                sol_ext = solve_continuous_pitch(-1.8, 26.5, 1.5, profile="extended_unverified", preferred_mode="auto")
                self.assertIsNotNone(sol_ext)
                self.assertIn(sol_ext.approach_class, ("frontal", "angled"))
                self.assertGreater(sol_ext.shoulder_load, 65.1)
                self.assertLessEqual(sol_ext.shoulder_load, 78.0 * 0.98)
        finally:
            clear_ik_memo()

        # 2) 현행 설정(reach_max_cm: conservative=29.0 vs extended_unverified=30.5) 반경 경계 검증
        sol_far_cons = solve_continuous_pitch(0.0, 29.5, 4.5, profile="conservative", preferred_mode="auto")
        if sol_far_cons is not None:
            self.assertFalse(check_pose(sol_far_cons.servo_deg, profile="conservative").ok)
        sol_far_ext = solve_continuous_pitch(0.0, 29.5, 4.5, profile="extended_unverified", preferred_mode="auto")
        self.assertIsNotNone(sol_far_ext)
        self.assertTrue(check_pose(sol_far_ext.servo_deg, profile="extended_unverified").ok)

    def test_explicit_mode_switching_at_mid_range(self):
        # 중간 거리 (0, 20.5, 4.5)에서 vertical / angled / frontal 명시 전환 검증
        v = solve_continuous_pitch(0.0, 20.5, 4.5, profile="conservative", preferred_mode="vertical")
        a = solve_continuous_pitch(0.0, 20.5, 4.5, profile="conservative", preferred_mode="angled")
        f = solve_continuous_pitch(0.0, 20.5, 4.5, profile="conservative", preferred_mode="frontal")
        self.assertIsNotNone(v)
        self.assertIsNotNone(a)
        self.assertIsNotNone(f)
        self.assertEqual(v.approach_class, "vertical")
        self.assertEqual(a.approach_class, "angled")
        self.assertLess(v.tilt_from_vertical_deg, a.tilt_from_vertical_deg)
        self.assertLess(a.tilt_from_vertical_deg, f.tilt_from_vertical_deg)

        # 원거리/고지점 (0, 24.0, 5.0, extended_unverified)에서는 frontal(>50°) 선택 확인
        f_ext = solve_continuous_pitch(0.0, 24.0, 5.0, profile="extended_unverified", preferred_mode="frontal")
        self.assertIsNotNone(f_ext)
        self.assertEqual(f_ext.approach_class, "frontal")

    def test_pad_offset_aligns_pad_center_across_tilts(self):
        # 38도 근방 기울기(-5.0, 20.76, 2.65) 및 수직 근방(-6.0, 10.0, 2.5) 모두에서
        # 패드 중심이 수평·수직 모두 0.10cm 이내로 일치하는지 확인
        for tx, ty, pz in [(-5.0, 20.76, 2.65), (-6.0, 10.0, 2.5)]:
            sol = solve_continuous_pitch(
                tx, ty, pz, profile="conservative", gripper_deg=130.0, pad_offset_cm=1.6
            )
            self.assertIsNotNone(sol, f"해 없음: ({tx}, {ty}, {pz})")
            px, py, pzz = pad_center_cm(sol.real_deg, pad_offset_cm=1.6)
            self.assertAlmostEqual(px, tx + TIP_CORR_CM[0], delta=0.10)
            self.assertAlmostEqual(py, ty + TIP_CORR_CM[1], delta=0.10)
            self.assertAlmostEqual(pzz, pz, delta=0.10)

    def test_solve_continuous_pitch_honors_preferred_tilt(self):
        sol_steep = solve_continuous_pitch(
            0.0,
            20.5,
            4.5,
            profile="conservative",
            preferred_mode="auto",
            preferred_tilt_deg=15.0,
            pitch_candidates=range(10, 65, 2),
        )
        sol_flat = solve_continuous_pitch(
            0.0,
            20.5,
            4.5,
            profile="conservative",
            preferred_mode="auto",
            preferred_tilt_deg=50.0,
            pitch_candidates=range(10, 65, 2),
        )
        self.assertIsNotNone(sol_steep)
        self.assertIsNotNone(sol_flat)
        self.assertLess(sol_steep.tilt_from_vertical_deg, sol_flat.tilt_from_vertical_deg)
        self.assertLessEqual(abs(sol_steep.tilt_from_vertical_deg - 15.0), 10.0)
        self.assertLessEqual(abs(sol_flat.tilt_from_vertical_deg - 50.0), 10.0)

    def test_pad_mid_offset_cm_ssot(self):
        self.assertEqual(pad_mid_offset_cm(40.0, 0.0), 0.0)
        off_open = pad_mid_offset_cm(40.0, 1.6)
        off_closed = pad_mid_offset_cm(150.0, 1.6)
        self.assertGreater(off_open, 0.0)
        self.assertLessEqual(off_open, 1.6)
        self.assertLessEqual(off_closed, 1.6)
        self.assertGreaterEqual(off_closed, off_open)


if __name__ == "__main__":
    unittest.main()

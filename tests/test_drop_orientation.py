"""`HeldObjectFootprint`·`DropOrientationOptimizer` 및 `plan_center_drop(held_footprint=...)` 연동 테스트."""

import math
import unittest

from dofbot_hybrid.drop_orientation import (
    DropOrientationOptimizer,
    HeldObjectFootprint,
    OrientedBox,
    _axis_diff,
)
from dofbot_hybrid.kinematics import base_angle, servo_to_real, solve_continuous_pitch
from dofbot_hybrid.placement import plan_center_drop
from dofbot_hybrid.safety import Obstacle
from dofbot_hybrid.vision_bridge import DetectedObject


def _aligned_held(gx, gy, grasp_yaw, length=12.4, width=4.0):
    """단축(grasp_yaw)에 집게 축을 정렬한 집기(rel_yaw=0)."""
    j5_real = (base_angle(gx, gy) - grasp_yaw) % 180.0
    return HeldObjectFootprint(
        length_cm=length, width_cm=width, grasp_yaw_deg=grasp_yaw, grasp_xy_cm=(gx, gy), grasp_j5_real_deg=j5_real
    )


class TestHeldObjectFootprint(unittest.TestCase):
    def test_rel_yaw_zero_when_aligned_and_box_preserved_at_same_pose(self) -> None:
        h = _aligned_held(4.0, 16.0, grasp_yaw=30.0)
        self.assertAlmostEqual(h.rel_yaw_deg, 0.0, places=6)
        box = h.placed_box((4.0, 16.0), h.grasp_j5_real_deg)
        self.assertAlmostEqual(_axis_diff(box.major_deg, 120.0), 0.0, places=6)
        self.assertEqual(box.center_xy_cm, (4.0, 16.0))

    def test_polar_rotation_with_fixed_j5_rotates_object_with_base(self) -> None:
        # J1만 돌려 다른 방위로 옮기면(J5 실제각 고정) 물체 장축도 base_angle 차이만큼 같이 돈다.
        h = _aligned_held(-10.0, 17.0, grasp_yaw=0.0)
        drop = (11.33, 10.94)
        box = h.placed_box(drop, h.grasp_j5_real_deg)
        d_base = base_angle(*drop) - base_angle(-10.0, 17.0)
        self.assertAlmostEqual(_axis_diff(box.major_deg, 90.0 + d_base), 0.0, places=6)

    def test_center_offset_moves_with_jaw_frame(self) -> None:
        h = HeldObjectFootprint(
            length_cm=10.0, width_cm=4.0, grasp_yaw_deg=0.0, grasp_xy_cm=(0.0, 15.0),
            grasp_j5_real_deg=(base_angle(0.0, 15.0) - 0.0) % 180.0, center_xy_cm=(2.0, 15.0),
        )
        # 같은 집게 축으로 놓으면 오프셋도 그대로(+2cm x)
        box = h.placed_box((0.0, 18.0), (base_angle(0.0, 18.0) - 0.0) % 180.0)
        self.assertAlmostEqual(box.center_xy_cm[0], 2.0, places=3)
        self.assertAlmostEqual(box.center_xy_cm[1], 18.0, places=3)

    def test_from_detected(self) -> None:
        obj = DetectedObject(7, "vinyl", 0.9, 3.0, 16.0, 4.0, 12.4, 2.0, "open_world", "flat", 25.0)
        sol = solve_continuous_pitch(3.0, 16.0, 1.2, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(sol)
        h = HeldObjectFootprint.from_detected(obj, grasp_servo_deg=sol.servo_deg, grasp_xy_cm=(3.0, 16.0))
        self.assertIsNotNone(h)
        self.assertEqual((h.length_cm, h.width_cm), (12.4, 4.0))
        self.assertAlmostEqual(h.grasp_j5_real_deg, float(servo_to_real(sol.servo_deg)[4]), places=6)
        bad = DetectedObject(8, "vinyl", 0.9, 3.0, 16.0, 0.0, 0.0, 2.0, "open_world", "flat", None)
        self.assertIsNone(HeldObjectFootprint.from_detected(bad, grasp_servo_deg=sol.servo_deg))


class TestTallHoldLockJ5(unittest.TestCase):
    """2026-12-11 실기: 서 있는 종이팩(12cm)을 기울여 쥔 뒤 놓기에서 J5를 돌리자 색종이 중심에서 3.5cm 밀려 섰다."""

    # 실기 20261211_184506_paper 집기 닫힘 자세(기울기 53°, 실제 J5 90°)
    GRASP = [69.8, 106.1, 6.4, 36.7, 86.0, 119.7]

    def _pack(self, height):
        return DetectedObject(3, "paper", 0.87, 7.07, 19.54, 3.5, 5.0, height, "yolo_v10", "standing", 144.0)

    def test_tall_tilted_hold_keeps_grasp_j5_only(self) -> None:
        h = HeldObjectFootprint.from_detected(self._pack(12.0), grasp_servo_deg=self.GRASP, grasp_xy_cm=(7.07, 19.54))
        self.assertTrue(h.lock_j5)
        ranked = DropOrientationOptimizer("conservative").rank(h, (-0.1, 23.4))
        self.assertEqual({round(c.j5_real_deg, 2) for c in ranked}, {round(h.grasp_j5_real_deg, 2)})

    def test_short_object_still_rotates(self) -> None:
        h = HeldObjectFootprint.from_detected(self._pack(3.0), grasp_servo_deg=self.GRASP, grasp_xy_cm=(7.07, 19.54))
        self.assertFalse(h.lock_j5)
        ranked = DropOrientationOptimizer("conservative").rank(h, (-0.1, 23.4))
        self.assertGreater(len({round(c.j5_real_deg, 2) for c in ranked}), 1)


class TestDropOrientationOptimizer(unittest.TestCase):
    def setUp(self) -> None:
        self.opt = DropOrientationOptimizer("conservative")

    def test_oriented_box_distance(self) -> None:
        b = OrientedBox((0.0, 0.0), 0.0, 10.0, 4.0)
        self.assertAlmostEqual(b.distance_to_point(0.0, 0.0), 0.0)
        self.assertAlmostEqual(b.distance_to_point(8.0, 0.0), 3.0)
        self.assertAlmostEqual(b.distance_to_point(0.0, 5.0), 3.0)

    def test_long_object_turns_away_from_close_neighbor(self) -> None:
        drop = (11.33, 10.94)  # vinyl 색종이 중심
        nb = Obstacle(x_cm=11.33, y_cm=19.0, radius_cm=2.5, height_cm=3.0, name="paper#2")  # 바로 위쪽 이웃
        # 장축이 위아래(이웃 방향)로 놓이게 집은 물체
        h = _aligned_held(-10.0, 17.0, grasp_yaw=0.0)
        keep = self.opt.evaluate(h, drop, h.grasp_j5_real_deg, neighbors=(nb,))
        ranked = self.opt.rank(h, drop, neighbors=(nb,))
        best = ranked[0]
        self.assertGreaterEqual(best.clearance_cm, keep.clearance_cm)
        self.assertGreaterEqual(best.clearance_cm, 2.0)
        self.assertTrue(best.inside)
        # 최선 장축은 이웃 방향(90°)과 거의 수직
        self.assertGreater(_axis_diff(best.box.major_deg, 90.0), 60.0)
        lo, hi = self.opt.j5_servo_lo, self.opt.j5_servo_hi
        self.assertTrue(all(lo - 1e-6 <= c.j5_servo_deg <= hi + 1e-6 for c in ranked))

    def test_bounds_prefer_horizontal_near_front_edge(self) -> None:
        drop = (-13.13, 8.34)  # plastic 색종이: y=8.3 → 장축 세로면 y<5 침범
        h = _aligned_held(5.0, 18.0, grasp_yaw=30.0, length=10.0, width=3.0)
        best = self.opt.rank(h, drop)[0]
        self.assertTrue(best.inside, best.as_dict())
        self.assertLess(_axis_diff(best.box.major_deg, 0.0), 30.0)

    def test_no_neighbors_prefers_sheet_alignment_then_min_rotation(self) -> None:
        drop = (-0.1, 23.4)  # paper 색종이(먼 쪽이라 장축 길면 경계 침범 → 짧은 물체)
        h = _aligned_held(-0.1, 15.0, grasp_yaw=0.0, length=5.0, width=4.8)
        best = self.opt.rank(h, drop, sheet_yaw_deg=0.0)[0]
        self.assertTrue(best.inside)
        self.assertLessEqual(best.align_err_deg, 2.5)


class TestPlanCenterDropWithFootprint(unittest.TestCase):
    def test_backward_compatible_without_footprint(self) -> None:
        sol = solve_continuous_pitch(4.0, 16.0, 1.2, profile="conservative", gripper_deg=120.0)
        plan = plan_center_drop("vinyl", sol.servo_deg, neighbors=(), profile="conservative")
        self.assertTrue(plan.ok, plan.reason)
        self.assertIsNone(plan.orientation)
        self.assertAlmostEqual(plan.drop_j5_real_deg, float(servo_to_real(sol.servo_deg)[4]), places=2)

    def test_footprint_plan_reports_orientation_and_clears_neighbor(self) -> None:
        sol = solve_continuous_pitch(-10.0, 17.0, 1.2, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(sol)
        obj = DetectedObject(1, "vinyl", 0.9, -10.0, 17.0, 4.0, 12.4, 2.0, "open_world", "flat", 0.0)
        held = HeldObjectFootprint.from_detected(obj, grasp_servo_deg=sol.servo_deg, grasp_xy_cm=(-10.0, 17.0))
        nb = Obstacle(x_cm=11.33, y_cm=18.5, radius_cm=2.5, height_cm=3.0, name="paper#2")
        plan = plan_center_drop("vinyl", sol.servo_deg, neighbors=(nb,), profile="conservative", held_footprint=held)
        self.assertTrue(plan.ok, plan.reason)
        self.assertIsNotNone(plan.orientation)
        self.assertGreaterEqual(float(plan.orientation["clearance_cm"]), 0.5)
        self.assertTrue(plan.orientation["inside"])
        # 놓기 자세의 J5가 계획 결과와 일치
        drop_q = plan.waypoints_servo[2]
        self.assertAlmostEqual(float(servo_to_real(drop_q)[4]), float(plan.drop_j5_real_deg), places=1)
        # 운반 상공 자세(above)도 같은 놓기 J5로 미리 회전
        self.assertAlmostEqual(float(servo_to_real(plan.waypoints_servo[1])[4]), float(plan.drop_j5_real_deg), places=1)

    def test_polar_skipped_when_placed_box_collides(self) -> None:
        # 반경이 같은 지점(150°, z=1.2)에서 집고 drop_above=0으로 polar_j1 조건을 만족시킨 뒤(기준 계획 = polar_j1),
        # J1만 돌렸을 때 놓인 OBB 장축 끝에 이웃을 두면 polar_j1을 건너뛰어야 한다.
        tx, ty = 11.33, 10.94
        r = math.hypot(tx, ty)
        ang = math.radians(150.0)
        gx, gy = r * math.cos(ang), r * math.sin(ang)
        sol = solve_continuous_pitch(gx, gy, 1.2, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(sol)
        base_plan = plan_center_drop("vinyl", sol.servo_deg, neighbors=(), profile="conservative", drop_above_grasp_tip_cm=0.0)
        self.assertEqual(base_plan.method, "polar_j1", base_plan.reason)
        obj = DetectedObject(1, "vinyl", 0.9, gx, gy, 4.0, 14.0, 2.0, "open_world", "flat", 0.0)
        held = HeldObjectFootprint.from_detected(obj, grasp_servo_deg=sol.servo_deg, grasp_xy_cm=(gx, gy))
        # 장애물 없이도 방위 최적화가 polar_j1을 허용(경계·여유 만족)하면 그대로 유지된다.
        free_plan = plan_center_drop(
            "vinyl", sol.servo_deg, neighbors=(), profile="conservative", drop_above_grasp_tip_cm=0.0, held_footprint=held
        )
        polar_box = held.placed_box((tx, ty), held.grasp_j5_real_deg)
        a = math.radians(polar_box.major_deg)
        nb = Obstacle(x_cm=tx + 6.5 * math.cos(a), y_cm=ty + 6.5 * math.sin(a), radius_cm=1.5, height_cm=2.0, name="paper#9")
        plan = plan_center_drop(
            "vinyl", sol.servo_deg, neighbors=(nb,), profile="conservative", drop_above_grasp_tip_cm=0.0, held_footprint=held
        )
        self.assertNotEqual(plan.method, "polar_j1")
        self.assertTrue(plan.ok, plan.reason)
        self.assertTrue(any("polar_j1 건너뜀" in n for n in plan.orientation["notes"]), plan.orientation)
        self.assertGreaterEqual(float(plan.orientation["clearance_cm"]), 0.5)
        if free_plan.method == "polar_j1":
            self.assertIsNotNone(free_plan.orientation)

    def test_p1_09_eccentric_offset_no_180_flip_at_j5_200(self) -> None:
        # J5=200°에서도 raw 집게각을 유지해 물체 중심 오프셋(+2cm)이 180° 반전(-2cm)되지 않아야 한다.
        h = HeldObjectFootprint(
            length_cm=10.0,
            width_cm=4.0,
            grasp_yaw_deg=0.0,
            grasp_xy_cm=(0.0, 15.0),
            grasp_j5_real_deg=200.0,
            center_xy_cm=(2.0, 15.0),
        )
        box = h.placed_box((0.0, 18.0), base_angle(0.0, 18.0) - (base_angle(0.0, 15.0) - 200.0))
        self.assertAlmostEqual(box.center_xy_cm[0], 2.0, places=3)
        self.assertAlmostEqual(box.center_xy_cm[1], 18.0, places=3)

    def test_p0_05_rejects_drop_when_all_orientations_collide(self) -> None:
        sol = solve_continuous_pitch(-10.0, 17.0, 1.2, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(sol)
        obj = DetectedObject(1, "vinyl", 0.9, -10.0, 17.0, 4.0, 14.0, 2.0, "open_world", "flat", 0.0)
        held = HeldObjectFootprint.from_detected(obj, grasp_servo_deg=sol.servo_deg, grasp_xy_cm=(-10.0, 17.0))
        tx, ty = 11.33, 10.94
        ring = tuple(
            Obstacle(
                x_cm=tx + 4.0 * math.cos(math.radians(deg)),
                y_cm=ty + 4.0 * math.sin(math.radians(deg)),
                radius_cm=2.2,
                height_cm=3.5,
                name=f"block#{i}",
            )
            for i, deg in enumerate(range(0, 360, 45))
        )
        plan = plan_center_drop("vinyl", sol.servo_deg, neighbors=ring, profile="conservative", held_footprint=held)
        self.assertFalse(plan.ok)


if __name__ == "__main__":
    unittest.main()

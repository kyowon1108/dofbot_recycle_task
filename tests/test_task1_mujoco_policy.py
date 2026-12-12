"""MuJoCo R12에서 실기로 가져간 Task1 규칙(configs/task1_mujoco_proposed.json) 연결 회귀 테스트.

근거: experiments/20261211_mujoco/REAL_TAKEAWAYS.md 3절, 2026-12-11 사용자 지시("가져갈 것 가져가주세요").
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from dofbot_hybrid.config import load_task_spec
from dofbot_hybrid.drop_orientation import HeldObjectFootprint
from dofbot_hybrid.grasp_policies import AttachedObject
from dofbot_hybrid.kinematics import pad_mid_offset_cm, solve_continuous_pitch
from dofbot_hybrid.orchestrator import load_orchestrator_settings, plan_pick_with_fallback
from dofbot_hybrid.placement import plan_center_drop
from dofbot_hybrid.plan_types import PlanError
from dofbot_hybrid.safety import Obstacle
from dofbot_hybrid.stage_plan import plan_pick
from dofbot_hybrid.task1_mujoco_policy import _candidate, policy_enabled
from dofbot_hybrid.vision_bridge import DetectedObject


def _yakult(x: float, y: float) -> DetectedObject:
    rule = load_task_spec()["small_set_objects"]["plastic"]
    w, length, _ = rule["approx_size_cm"]
    return DetectedObject(track_id=7, material="plastic", confidence=0.95, x_cm=x, y_cm=y,
                          width_cm=w, length_cm=length, height_cm=rule["measured_height_cm"], source="yolo",
                          posture="standing", grasp_yaw_deg=90.0, known_object="yakult")


def _narrow_pack(x: float, y: float) -> DetectedObject:
    # 보라 팩 좁은 면 누움: 바닥 3.5×12cm, 높이 5cm(넓은 면 경계 4.4cm 미만)
    return DetectedObject(track_id=3, material="paper", confidence=0.95, x_cm=x, y_cm=y,
                          width_cm=3.5, length_cm=12.0, height_cm=5.0, source="yolo",
                          posture="lying", grasp_yaw_deg=90.0, known_object="paper_pack")


class Task1MujocoPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_orchestrator_settings()
        self.start = self.settings.park_pose_deg

    def test_policy_is_enabled_by_config(self) -> None:
        self.assertTrue(policy_enabled())

    def test_yakult_standing_is_not_filtered_by_radius_or_cap_direction(self) -> None:
        for r in (12.0, 20.0, 25.0):
            for posture in (None, "standing", "inverted"):
                row = _candidate(_yakult(0.0, r), posture)
                self.assertEqual(row["id"], "side_rad_center_z425")
                self.assertFalse(row["allow_z_raise"])
                self.assertNotIn("drop_target_offset_cm", row)

    def test_narrow_lying_pack_uses_center_grasp_plan(self) -> None:
        obj = _narrow_pack(0.0, 18.0)
        plan = plan_pick_with_fallback(obj, [obj], self.start, self.settings)
        self.assertIn("Task1 R12 center_fb_z20_c28", plan.spec.reason)

    def test_far_yakult_refuses_unsafe_legacy_even_when_experiment_is_off(self) -> None:
        from dofbot_hybrid import task1_mujoco_policy as tmp_mod
        from dofbot_hybrid.config import load_json_config

        # 1) 현행 설정(yakult_standing_slant.enabled=True)에서는 저상 실패 후 비스듬 감싸기(center_enclose)로 계획 성공
        for x, y in ((-9.12, 21.52), (8.1, 23.0)):
            obj = _yakult(x, y)
            plan = plan_pick_with_fallback(obj, [obj], self.start, self.settings, task1_mujoco=False)
            self.assertEqual(plan.strategy_primitive, "center_enclose")

        # 2) slant·legacy 폴백을 모두 끈 설정에서는 여전히 저상 정면 파지 포기(PlanError)
        orig_cfg = load_json_config("task1_mujoco_proposed.json")
        no_fallback_cfg = {
            **orig_cfg,
            "yakult_standing_legacy_fallback": False,
            "yakult_standing_slant": {**orig_cfg.get("yakult_standing_slant", {}), "enabled": False},
        }

        def _cfg(name: str):
            return no_fallback_cfg if name == "task1_mujoco_proposed.json" else load_json_config(name)

        with patch.object(tmp_mod, "load_json_config", side_effect=_cfg):
            for x, y in ((-9.12, 21.52), (8.1, 23.0)):
                obj = _yakult(x, y)
                with self.assertRaisesRegex(PlanError, "세운 야쿠르트 저상 정면 파지 포기"):
                    plan_pick_with_fallback(obj, [obj], self.start, self.settings, task1_mujoco=False)
            with self.assertRaisesRegex(PlanError, "세운 야쿠르트 저상 정면 파지 포기"):
                plan_pick(obj, [obj], self.start, self.settings)

    def test_yakult_rejection_only_retries_lower_centered_radial_candidates(self) -> None:
        from dofbot_hybrid import task1_mujoco_policy as tmp_mod
        from dofbot_hybrid.config import load_json_config

        obj = _yakult(-9.12, 21.52)
        # 1) 현행 설정: 저상 side_enclose(4.25, 3.85 × 프로필별) 우선 시도 후 실패 시 center_enclose(slant/legacy)로 이어짐
        with patch("dofbot_hybrid.stage_plan._plan_with_spec", side_effect=PlanError("계획 모의 거부")) as plan:
            with self.assertRaisesRegex(PlanError, "계획 모의 거부"):
                plan_pick_with_fallback(obj, [obj], self.start, self.settings)
        first_four = [c.args[5] for c in plan.call_args_list[:4]]
        self.assertEqual([s.grasp_primitive for s in first_four], ["side_enclose"] * 4)
        self.assertEqual(list(dict.fromkeys(s.pad_z_cm for s in first_four)), [4.25, 3.85])
        self.assertIn("center_enclose", [c.args[5].grasp_primitive for c in plan.call_args_list[4:]])

        # 2) slant·legacy 폴백을 끄면 오직 저상 side_enclose(4.25, 3.85)만 시도
        orig_cfg = load_json_config("task1_mujoco_proposed.json")
        no_fallback_cfg = {
            **orig_cfg,
            "yakult_standing_legacy_fallback": False,
            "yakult_standing_slant": {**orig_cfg.get("yakult_standing_slant", {}), "enabled": False},
        }

        def _cfg(name: str):
            return no_fallback_cfg if name == "task1_mujoco_proposed.json" else load_json_config(name)

        with patch.object(tmp_mod, "load_json_config", side_effect=_cfg):
            with patch("dofbot_hybrid.stage_plan._plan_with_spec", side_effect=PlanError("계획 모의 거부")) as plan2:
                with self.assertRaisesRegex(PlanError, "계획 모의 거부"):
                    plan_pick_with_fallback(obj, [obj], self.start, self.settings)
        heights = []
        for call in plan2.call_args_list:
            _, _, _, _, settings, spec = call.args
            heights.append(spec.pad_z_cm)
            self.assertEqual(spec.grasp_primitive, "side_enclose")
            self.assertEqual(spec.target_xy_cm, (obj.x_cm, obj.y_cm))
            self.assertEqual(spec.j5_candidates, (90.0,))
            self.assertTrue(spec.strict_j5)
            self.assertLess(spec.insertion_dir_xy[0], 0.0)
            self.assertGreater(spec.insertion_dir_xy[1], 0.0)
            self.assertEqual(settings.grasp_z_raise_steps_cm, (0.0,))
            self.assertEqual(settings.sheet_centers_cm, self.settings.sheet_centers_cm)
        self.assertEqual(list(dict.fromkeys(heights)), [4.25, 3.85])

    def test_upright_place_centers_bottle_bottom_and_refuses_occupied_sheet(self) -> None:
        # 3D 놓기만 독립 검증하는 도달 가능한 FK 자세. 수평 집기 계획으로 사용하지 않는다.
        obj = _yakult(0.0, 22.0)
        j6 = 141.19
        grasp = solve_continuous_pitch(
            obj.x_cm, obj.y_cm, 4.25, j5_deg=90.0, gripper_deg=j6,
            pad_offset_cm=pad_mid_offset_cm(j6, self.settings.pad_mid_from_tip_cm), pitch_candidates=(32.0,),
        )
        self.assertIsNotNone(grasp)
        attached = AttachedObject.from_grasp(obj, grasp.servo_deg, xy_inflate_cm=0.0)
        held = HeldObjectFootprint.from_detected(obj, grasp_servo_deg=grasp.servo_deg, grasp_xy_cm=(obj.x_cm, obj.y_cm))
        center = self.settings.sheet_centers_cm["plastic"]
        kwargs = dict(sheet_centers_cm=self.settings.sheet_centers_cm, attached=attached,
                      held_footprint=held, upright_max_tilt_deg=12.0, drop_above_grasp_tip_cm=0.3)
        drop = plan_center_drop("plastic", grasp.servo_deg, **kwargs)
        self.assertTrue(drop.ok, drop.reason)
        self.assertEqual(drop.method, "center_upright_ik")
        self.assertEqual(drop.drop_j5_real_deg, 90.0)
        self.assertNotEqual(drop.target_xy_cm, center)  # 손끝 목표와 병 바닥 중심은 다른 좌표다.
        bottom = attached.world_pts_cm(drop.waypoints_servo[2]).reshape(-1, 3, 3)[:, 0, :]
        for actual, expected in zip(bottom.mean(axis=0)[:2], center):
            self.assertAlmostEqual(actual, expected, delta=0.03)
        self.assertAlmostEqual(bottom[:, 2].min(), 0.3, delta=0.03)
        blocked = plan_center_drop("plastic", grasp.servo_deg,
                                   neighbors=(Obstacle(*center, 2.1, 8.5, "plastic#8"),), **kwargs)
        self.assertFalse(blocked.ok)
        self.assertIn("점유", blocked.reason)


if __name__ == "__main__":
    unittest.main()

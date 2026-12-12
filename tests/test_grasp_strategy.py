"""파지 전략(J5 축 정렬, 림 핀치, 외부 전략 JSON), 깊이 높이 융합, speed_config 연동 단위 시험."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from dofbot_hybrid.depth_height import find_rim_point_from_height_map, fuse_height_cm
from dofbot_hybrid.grasp_strategy import aligned_j5_candidates, load_external_strategies, select_grasp_strategy
from dofbot_hybrid.hw_client import HardwareClient
from dofbot_hybrid.kinematics import OFFSETS_DEG, fk_frames, servo_to_real, solve_continuous_pitch
from dofbot_hybrid.live_detector import analyze_cup_observation
from dofbot_hybrid.orchestrator import PlanError, finger_gap_cm, load_orchestrator_settings, plan_pick, select_candidates
from dofbot_hybrid.vision_bridge import DetectedObject


class TestGraspStrategy(unittest.TestCase):
    def test_aligned_j5_matches_finger_opening_axis_in_fk(self) -> None:
        settings = load_orchestrator_settings("conservative")
        for x_cm, y_cm, yaw in [(9.2, 19.4, 125.0), (-12.0, 17.4, 35.0), (2.8, 13.4, 70.0)]:
            cands = aligned_j5_candidates(x_cm, y_cm, yaw, profile="conservative")
            self.assertGreaterEqual(len(cands), 1)
            sol = solve_continuous_pitch(x_cm, y_cm, 2.0, profile="conservative", j5_deg=cands[0], gripper_deg=80.0)
            self.assertIsNotNone(sol, f"({x_cm}, {y_cm}) yaw={yaw} J5={cands[0]} 해 없음")
            t_tcp, _ = fk_frames(servo_to_real(sol.servo_deg))
            # T_tcp 로컬 +X_local 이 평행 집게 개방 벡터
            x_world = t_tcp[:3, 0]
            actual_yaw = math.degrees(math.atan2(float(x_world[1]), float(x_world[0]))) % 180.0
            diff = abs((actual_yaw - (yaw % 180.0) + 90.0) % 180.0 - 90.0)
            self.assertLess(diff, 15.0, f"yaw={yaw}, actual={actual_yaw:.1f}, diff={diff:.1f}")
            self.assertGreater(finger_gap_cm(40.0), 5.5)

    def test_rim_pinch_for_oversized_cup_plans_safely(self) -> None:
        settings = load_orchestrator_settings("conservative")
        cup = DetectedObject(
            track_id=2,
            material="plastic",
            confidence=0.95,
            x_cm=-12.0,
            y_cm=17.4,
            width_cm=6.8,
            length_cm=7.0,
            height_cm=6.5,
            source="yolo",
            posture="standing",
            grasp_yaw_deg=42.0,
        )
        footprint = [[-15.4, 14.0], [-8.8, 14.2], [-8.6, 20.8], [-15.2, 20.6]]

        self.assertIsNone(select_grasp_strategy(cup, open_gap_cm=5.82, allow_rim_pinch=False))
        spec = select_grasp_strategy(cup, open_gap_cm=5.82, footprint_cm=footprint, allow_rim_pinch=True)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.grasp_primitive, "rim_pinch")
        self.assertEqual(spec.close_width_cm, 0.25)
        # 림 목표가 베이스 방향 가까운 경계 안쪽에 선택되는지 확인
        self.assertLess(math.hypot(*spec.target_xy_cm), math.hypot(cup.x_cm, cup.y_cm))

        plan = plan_pick(cup, (cup,), settings.park_pose_deg, settings, allow_rim_pinch=True, footprint_cm=footprint)
        self.assertEqual(plan.strategy_primitive, "rim_pinch")
        self.assertGreaterEqual(plan.grasp.pad_low_cm, 0.55)

    def test_external_strategy_override_and_skip(self) -> None:
        settings = load_orchestrator_settings("conservative")
        cup = DetectedObject(2, "plastic", 0.95, -12.0, 17.4, 6.8, 7.0, 6.5, "yolo")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "strategies.json"
            p.write_text(
                json.dumps(
                    [
                        {
                            "track_id": 2,
                            "grasp_primitive": "rim_pinch",
                            "target_xy_cm": [-9.2, 14.6],
                            "grasp_yaw_deg": 45.0,
                            "pad_z_cm": 3.8,
                            "close_width_cm": 1.2,
                            "reason": "Astra 6 컵 림 지정",
                        },
                        {
                            "track_id": 9,
                            "grasp_primitive": "skip",
                            "reason": "전복 위험",
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            loaded = load_external_strategies(p)
        plan = plan_pick(cup, (cup,), settings.park_pose_deg, settings, strategy_override=loaded[2])
        self.assertEqual(plan.strategy_primitive, "rim_pinch")
        self.assertEqual(plan.grasp_tip_cm[:2], (-9.2, 14.6))
        with self.assertRaises(PlanError):
            plan_pick(cup, (cup,), settings.park_pose_deg, settings, strategy_override=loaded[9])

    def test_depth_height_fusion_and_rim_peak(self) -> None:
        self.assertEqual(fuse_height_cm(4.5, 6.1, material="plastic", posture="upright", mask_area_px=1200), 5.7)
        self.assertEqual(fuse_height_cm(4.8, 2.5, material="vinyl", posture="mound"), 4.8)
        self.assertEqual(fuse_height_cm(5.0, None, material="paper"), 5.0)

        h_map = np.zeros((40, 40), dtype=np.float32)
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[8:32, 8:32] = 1
        h_map[8:32, 8:32] = 2.5
        h_map[10:13, 18:22] = 6.2  # 림 가장자리 최상단 피크
        gy, gx = np.mgrid[0:40, 0:40]
        peak = find_rim_point_from_height_map(h_map, mask, world_xy_grid=(gx.astype(float), gy.astype(float)))
        self.assertIsNotNone(peak)
        self.assertAlmostEqual(peak["rim_height_cm"], 6.2, places=1)
        self.assertEqual(len(peak["world_xy_cm"]), 2)

    def test_hw_client_set_speed_config_payload_whitelist(self) -> None:
        cli = HardwareClient(robot_base_url="http://127.0.0.1:5560", dry_run=False)
        with mock.patch.object(cli, "_post_json", return_value={"ok": True, "stage_policy": "off"}) as m:
            res = cli.set_speed_config(stage_policy="off", note="smooth")
        self.assertTrue(res["ok"])
        m.assert_called_once_with(
            "http://127.0.0.1:5560/speed_config",
            {"stage_policy": "off", "note": "smooth"},
            timeout_s=5.0,
        )

    def test_j5_preserved_and_aligned_first_across_dz_raise(self) -> None:
        settings = load_orchestrator_settings("conservative")
        obj = DetectedObject(2, "plastic", 0.95, 2.69, 14.43, 4.06, 8.98, 3.7, "yolo", "lying", -92.74)
        spec = select_grasp_strategy(
            obj,
            open_gap_cm=finger_gap_cm(settings.open_deg),
            material_cfg=settings.materials["plastic"],
            profile=settings.profile,
        )
        self.assertIsNotNone(spec)
        plan = plan_pick(obj, (obj,), settings.park_pose_deg, settings)
        # 정렬 J5 후보(aligned 구간)를 dz 상향 뒤에도 끝까지 유지하고 drop/lift에도 -4° 점프 없이 동일 유지
        self.assertIn(round(plan.grasp.real_deg[4], 2), spec.j5_candidates[: spec.n_aligned_j5])
        self.assertAlmostEqual(plan.grasp.servo_deg[4], plan.drop.waypoints_servo[0][4], places=2)
        # 2026-12-09 놓기 방위 최적화(drop_orientation): 놓기·후퇴 J5는 '선택된 놓기 J5'와 정확히 일치해야 하며(-4° 같은 잔떨림 금지),
        # 집기 J5와 다르면 그 이유(집기 J5 유지 시 놓인 OBB 경계 침범 등)가 기록돼야 한다.
        drop_j5_servo = round(float(plan.drop.drop_j5_real_deg) - float(OFFSETS_DEG[4]), 2)
        self.assertAlmostEqual(plan.drop.waypoints_servo[2][4], drop_j5_servo, places=2)
        self.assertAlmostEqual(plan.drop.waypoints_servo[3][4], drop_j5_servo, places=2)
        if abs(plan.grasp.servo_deg[4] - drop_j5_servo) > 0.01:
            from dofbot_hybrid.drop_orientation import DropOrientationOptimizer, HeldObjectFootprint

            held = HeldObjectFootprint.from_detected(obj, grasp_servo_deg=plan.grasp.servo_deg)
            opt = DropOrientationOptimizer(settings.profile)
            keep = opt.evaluate(held, plan.drop.target_xy_cm, held.grasp_j5_real_deg)
            chosen = opt.evaluate(held, plan.drop.target_xy_cm, float(plan.drop.drop_j5_real_deg))
            self.assertTrue(chosen.inside)
            self.assertFalse(keep.inside and keep.clearance_cm >= chosen.clearance_cm and keep.align_err_deg <= chosen.align_err_deg)

    def test_near_base_outward_lift_and_multi_plastic_adjacent_drop(self) -> None:
        settings = load_orchestrator_settings("conservative")
        cx, cy = settings.sheet_centers_cm["plastic"]
        placed_plastic = DetectedObject(2, "plastic", 0.95, cx, cy, 4.06, 8.98, 3.7, "yolo", "lying", -90.0)
        second_cup = DetectedObject(3, "plastic", 0.95, -6.85, 20.79, 5.78, 6.64, 5.38, "yolo", "standing", -167.0)
        near_paper = DetectedObject(4, "paper", 0.94, -6.03, 10.48, 4.77, 5.34, 3.56, "yolo", "mound", -1.7)
        scene = (placed_plastic, second_cup, near_paper)
        cup_fp = [[-9.7, 17.5], [-4.0, 17.5], [-4.0, 24.0], [-9.7, 24.0]]

        p_cup = plan_pick(second_cup, scene, settings.park_pose_deg, settings, allow_rim_pinch=True, footprint_cm=cup_fp)
        self.assertEqual(p_cup.drop.method, "adjacent_occupied_sheet")
        self.assertGreaterEqual(math.hypot(p_cup.drop.target_xy_cm[0] - cx, p_cup.drop.target_xy_cm[1] - cy), 4.5)

        placed_second = DetectedObject(
            3, "plastic", 0.95, p_cup.drop.target_xy_cm[0], p_cup.drop.target_xy_cm[1],
            5.78, 6.64, 5.38, "yolo", "lying", -167.0,
        )
        cands_after = select_candidates(
            (placed_plastic, placed_second, near_paper),
            settings,
            placed_adjacent_spots=[("plastic", p_cup.drop.target_xy_cm[0], p_cup.drop.target_xy_cm[1])],
        )
        self.assertEqual([c.track_id for c in cands_after], [4])

        p_paper = plan_pick(near_paper, (placed_plastic, placed_second, near_paper), settings.park_pose_deg, settings)
        self.assertTrue(p_paper.drop.ok)

    def test_rim_hint_xy_guides_rim_pinch(self) -> None:
        cup = DetectedObject(2, "plastic", 0.95, -12.0, 17.4, 6.8, 7.0, 6.5, "yolo", "lying", 42.0)
        spec = select_grasp_strategy(
            cup,
            open_gap_cm=5.82,
            rim_hint_xy_cm=(-9.5, 14.5),
            allow_rim_pinch=True,
        )
        self.assertIsNotNone(spec)
        self.assertEqual(spec.grasp_primitive, "rim_pinch")
        self.assertLess(math.hypot(spec.target_xy_cm[0] - (-9.5), spec.target_xy_cm[1] - 14.5), 0.5)

    def test_taper_body_enclose_selects_narrow_cup_body_strict_j5(self) -> None:
        settings = load_orchestrator_settings("conservative")
        # 등변 사다리꼴: 좁은 바닥쪽(폭 4.0cm, 여유 >= 3.5mm/side)이 좌하단(-7.6,16.5), 입구(폭 6.8cm)가 우상단(-2.8,21.3, 비접근쪽)
        tapered_cup = DetectedObject(1, "plastic", 0.95, -5.2, 18.9, 5.8, 7.6, 5.5, "yolo", "lying", -45.0)
        footprint = [
            [-9.0, 17.9],
            [-6.2, 15.1],
            [-0.4, 18.9],
            [-5.2, 23.7],
        ]
        spec = select_grasp_strategy(
            tapered_cup,
            open_gap_cm=finger_gap_cm(settings.open_deg),
            material_cfg=settings.materials["plastic"],
            profile=settings.profile,
            footprint_cm=footprint,
            allow_rim_pinch=True,
        )
        self.assertIsNotNone(spec)
        self.assertEqual(spec.grasp_primitive, "taper_body_enclose")
        self.assertTrue(spec.strict_j5)
        # 넓은 우상단 대신 좁은 좌하단 몸통 쪽(-x/-y)으로 이동해야 함
        self.assertLess(spec.target_xy_cm[0], tapered_cup.x_cm)
        self.assertLess(spec.target_xy_cm[1], tapered_cup.y_cm)

        plan = plan_pick(
            tapered_cup,
            (tapered_cup,),
            settings.park_pose_deg,
            settings,
            allow_rim_pinch=True,
            footprint_cm=footprint,
        )
        self.assertEqual(plan.strategy_primitive, "taper_body_enclose")
        self.assertGreaterEqual(plan.grasp.servo_deg[2], 1.2)
        self.assertIn(round(plan.grasp.real_deg[4], 2), spec.j5_candidates)

    def test_real_failure_footprints_block_blind_rim_and_tight_belly(self) -> None:
        settings = load_orchestrator_settings("conservative")
        gap = finger_gap_cm(settings.open_deg)

        # (a) 넓은 누운 컵(좁은쪽도 6.2cm > 5.52cm)이 입구 비접근 방향이면 맹목적 rim_pinch 차단 -> reposition/None
        cup_wide_away = DetectedObject(3, "plastic", 0.93, -6.87, 20.85, 6.2, 7.6, 5.9, "yolo", "lying", -168.3)
        fp_wide_away = [[-10.4, 23.6], [-10.0, 17.4], [-3.8, 17.8], [-3.5, 24.4]]
        obs_a = analyze_cup_observation(cup_wide_away, fp_wide_away)
        self.assertTrue(obs_a.is_cup_like)
        self.assertEqual(obs_a.posture, "lying")
        self.assertFalse(obs_a.mouth_facing_approach)
        self.assertIsNone(select_grasp_strategy(cup_wide_away, open_gap_cm=gap, footprint_cm=fp_wide_away, allow_rim_pinch=True, allow_reposition=False))
        spec_a = select_grasp_strategy(cup_wide_away, open_gap_cm=gap, footprint_cm=fp_wide_away, allow_rim_pinch=True, allow_reposition=True)
        self.assertIsNotNone(spec_a)
        self.assertEqual(spec_a.grasp_primitive, "reposition")

        # (b) 20261207_195456_plastic 실제 5.14cm 몸통: 1.6cm FK 수정 후에는 taper_body_enclose(pad_z>=2.8, strict_j5) 선택
        cup_b = DetectedObject(1, "plastic", 0.95, -6.26, 20.22, 6.19, 7.54, 5.79, "yolo", "lying", -140.87)
        fp_b = [[-4.87, 23.42], [-5.72, 23.47], [-9.41, 20.85], [-10.28, 21.81], [-9.85, 19.74], [-6.38, 15.47], [-6.05, 15.53], [-6.02, 16.7], [-2.65, 19.51], [-2.93, 20.91]]
        spec_b = select_grasp_strategy(cup_b, open_gap_cm=gap, footprint_cm=fp_b, allow_rim_pinch=True, allow_reposition=True)
        self.assertIsNotNone(spec_b)
        self.assertEqual(spec_b.grasp_primitive, "taper_body_enclose")
        self.assertGreaterEqual(spec_b.pad_z_cm, 2.8)
        self.assertTrue(spec_b.strict_j5)

    def test_cup_posture_strategies_upright_inverted_and_lying_mouth_toward(self) -> None:
        gap = 5.824
        # 1) 뒤집힘: 삽입/rim_pinch 금지, 좁은 바닥 대칭 감싸기
        inv_cup = DetectedObject(10, "plastic", 0.95, 2.0, 17.0, 4.9, 5.0, 6.2, "yolo", "inverted", 15.0)
        spec_inv = select_grasp_strategy(inv_cup, open_gap_cm=gap, allow_rim_pinch=True, rim_hint_xy_cm=(1.0, 15.0))
        self.assertIsNotNone(spec_inv)
        self.assertEqual(spec_inv.grasp_primitive, "inverted_body_enclose")

        # 2) 누움 + 넓은 몸통(5.7cm > 5.52cm) + 입구가 접근 쪽(로봇 원점 방향): 검증된 rim_pinch가 입구 좌표 근처에 생성
        toward_cup = DetectedObject(11, "plastic", 0.95, -5.0, 18.0, 6.1, 7.6, 5.8, "yolo", "lying", -105.0)
        fp_toward = [
            [-7.4, 14.2], [-0.8, 15.9],  # 입구(넓은 쪽, 폭 ~6.8cm, 원점 방향)
            [-3.3, 21.8], [-8.7, 20.4],  # 바닥(폭 ~5.6cm > 5.52cm)
        ]
        obs_t = analyze_cup_observation(toward_cup, fp_toward)
        self.assertTrue(obs_t.mouth_facing_approach)
        spec_t = select_grasp_strategy(toward_cup, open_gap_cm=gap, footprint_cm=fp_toward, allow_rim_pinch=True)
        self.assertIsNotNone(spec_t)
        self.assertEqual(spec_t.grasp_primitive, "rim_pinch")
        self.assertTrue(spec_t.requires_wrist_check)
        self.assertIsNotNone(spec_t.insertion_dir_xy)
        self.assertLess(math.hypot(spec_t.target_xy_cm[0] - obs_t.mouth_xy_cm[0], spec_t.target_xy_cm[1] - obs_t.mouth_xy_cm[1]), 1.2)

    def test_lying_yakult_enforces_strict_j5_and_cup_not_hijacked_by_center_enclose(self) -> None:
        settings = load_orchestrator_settings("conservative")
        gap = finger_gap_cm(settings.open_deg)

        # 1) 실기 213800 재현: (5.9, 20.12) 누운 야쿠르트(4.33×9.0cm, yaw=65°)
        #    90° 오정렬(J5=90°)로 폴백하지 않고 strict_j5 정렬 해 + 열린 하강 보상(tip_z<=2.4cm)이 선택되어야 함
        yakult = DetectedObject(1, "plastic", 0.94, 5.9, 20.12, 4.33, 9.0, 3.95, "yolo", "lying", 65.0)
        spec_y = select_grasp_strategy(yakult, open_gap_cm=gap, material_cfg=settings.materials["plastic"], profile=settings.profile)
        self.assertIsNotNone(spec_y)
        self.assertTrue(spec_y.strict_j5)
        self.assertNotIn(90.0, spec_y.j5_candidates)
        plan_y = plan_pick(yakult, (yakult,), settings.park_pose_deg, settings)
        self.assertIn(round(plan_y.grasp.real_deg[4], 2), spec_y.j5_candidates[: spec_y.n_aligned_j5])
        # 열린 접근 자세("집기 하강")의 손끝 z가 병(3.95cm) 위 공중(>=3.2cm)에 뜨지 않고 감싸 내려가야 함
        approach_step = next(s for s in plan_y.steps if s.label == "집기 하강")
        from dofbot_hybrid.kinematics import tip_state
        tip_open_m, _, _ = tip_state(servo_to_real(approach_step.servo_deg))
        # 2026-12-12 플라스틱 제자리 닫기: 팔을 고정하고 집게만 닫으므로 열린 손끝은 닫힐 때보다 높다. 병 윗면(3.95cm)보다
        # 아래로 내려가 옆을 감싸면 된다(종전 보상 닫기 기준 2.5cm).
        self.assertLess(float(tip_open_m[2]) * 100.0, float(yakult.height_cm))

        # 2) 짧은 변(5.3cm <= 5.47cm)인 누운 컵도 allow_rim_pinch 시 center_enclose가 가로채지 않고 컵 전략을 선택해야 함
        narrow_lying_cup = DetectedObject(2, "plastic", 0.94, -6.0, 18.0, 5.3, 6.9, 5.6, "yolo", "lying", 130.0)
        fp_cup = [[-8.8, 15.0], [-4.2, 14.8], [-2.8, 21.0], [-9.2, 21.2]]
        spec_c = select_grasp_strategy(narrow_lying_cup, open_gap_cm=gap, footprint_cm=fp_cup, allow_rim_pinch=True)
        self.assertIsNotNone(spec_c)
        self.assertNotEqual(spec_c.grasp_primitive, "center_enclose")

    def test_inverted_wide_flange_and_symmetry_axis_lying_cup_grasp(self) -> None:
        settings = load_orchestrator_settings("conservative")
        gap = finger_gap_cm(settings.open_deg)

        # 1) 바닥 플랜지(6.1×6.6cm)가 넓더라도 뒤집힌 컵 상단 원통(~4.8cm)에 대해 rim_pinch가 아닌 inverted_body_enclose 선택
        inv_obj = DetectedObject(1, "plastic", 0.95, -8.02, 13.09, 6.10, 6.66, 6.2, "yolo", "inverted", -2.6)
        inv_obs = analyze_cup_observation(inv_obj, red_marker_xy_cm=(-8.32, 13.95), red_ratio=0.085)
        spec_inv = select_grasp_strategy(inv_obj, open_gap_cm=gap, cup_obs=inv_obs, allow_rim_pinch=True)
        self.assertIsNotNone(spec_inv)
        self.assertEqual(spec_inv.grasp_primitive, "inverted_body_enclose")
        self.assertEqual(spec_inv.target_xy_cm, (-8.32, 13.95))
        self.assertGreaterEqual(spec_inv.pad_z_cm, 3.4)
        plan_inv = plan_pick(inv_obj, (inv_obj,), settings.park_pose_deg, settings, allow_rim_pinch=True, cup_obs=inv_obs)
        self.assertEqual(plan_inv.strategy_primitive, "inverted_body_enclose")

        # 2) 상단 플랜지 귀(ear)가 돌출된 대각선 사다리꼴 누운 컵도 대칭 중심선(45°)에 수직(-45°/135°)으로 몸통 40% 부근 파지
        lying_cup = DetectedObject(2, "plastic", 0.96, -10.5, 13.5, 6.3, 8.2, 5.8, "yolo", "lying", 20.0)
        # 실제 대각선(45° 방향) 대칭 사다리꼴 + 상단 우측 돌출 플랜지 귀
        fp_skew = [
            [-12.8, 12.6], [-11.0, 10.8],  # 좁은 바닥쪽 (폭 ~2.5cm -> 중점 (-11.9, 11.7))
            [-6.5, 13.8],                  # 상단 한쪽 코너
            [-7.2, 17.8],                  # 상단 플랜지 돌출 귀
            [-10.2, 17.2],                 # 상단 반대쪽 코너
        ]
        spec_l = select_grasp_strategy(lying_cup, open_gap_cm=gap, footprint_cm=fp_skew, allow_rim_pinch=True)
        self.assertIsNotNone(spec_l)
        self.assertEqual(spec_l.grasp_primitive, "taper_body_enclose")
        diff_axis = abs(((spec_l.grasp_yaw_deg - 135.0 + 90.0) % 180.0) - 90.0)
        self.assertLess(diff_axis, 18.0, f"skewed yaw={spec_l.grasp_yaw_deg}")

    def test_select_grasp_strategy_handles_none_material_cfg(self) -> None:
        obj = DetectedObject(1, "paper", 0.95, 2.0, 15.0, 4.6, 5.1, 3.4, "yolo_v10", "mound", 25.0)
        spec = select_grasp_strategy(obj, open_gap_cm=9.5, material_cfg=None)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.grasp_primitive, "center_enclose")

    def test_neutral_j5_prepend_syncs_grasp_yaw_deg(self) -> None:
        from dofbot_hybrid.kinematics import base_angle

        settings = load_orchestrator_settings("conservative")
        obj = DetectedObject(2, "paper", 0.95, 2.0, 15.0, 4.6, 5.1, 2.5, "yolo_v10", "mound", 30.0)
        spec = select_grasp_strategy(
            obj,
            open_gap_cm=finger_gap_cm(settings.open_deg),
            material_cfg=settings.materials["paper"],
            default_j5_deg=90.0,
        )
        self.assertIsNotNone(spec)
        self.assertEqual(spec.recommended_j5_deg, spec.j5_candidates[0])
        self.assertAlmostEqual(spec.recommended_j5_deg, 90.0, places=2)
        expected_yaw = (base_angle(obj.x_cm, obj.y_cm) - float(spec.j5_candidates[0])) % 180.0
        self.assertAlmostEqual(spec.grasp_yaw_deg, round(expected_yaw, 1), places=1)


if __name__ == "__main__":
    unittest.main()

"""Task 1 6물체 Full Run 전 블로커 2건(인접 스킵·외곽 뒤집힌 컵) 회귀 테스트."""

from __future__ import annotations

import unittest

from dofbot_hybrid.grasp_strategy import select_grasp_strategy
from dofbot_hybrid.live_detector import (
    _known_object_duplicates,
    analyze_cup_observation,
    fit_cuboid_postures_3d,
    fit_standing_cuboid_3d,
)
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.stage_plan import plan_pick_with_fallback
from dofbot_hybrid.stage_select import select_candidates
from dofbot_hybrid.vision_bridge import DetectedObject


class Task1SixObjFixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_orchestrator_settings("conservative")

    def test_placed_vinyl_does_not_skip_unplaced_chocopie_in_9cm(self) -> None:
        # 초록 색종이 (11.33, 10.94)로부터 9.06cm 떨어진 초코파이 (2.27, 10.89)
        chocopie = DetectedObject(
            6, "vinyl", 0.93, 2.27, 10.89, 8.82, 10.89, 4.5, "yolo_v10", "flat_pouch", -60.6, known_object="chocopie"
        )
        # 실제 인접 구역(예: (6.0, 11.0))에 이미 배치된 비닐
        placed_adj = DetectedObject(
            9, "vinyl", 0.94, 6.2, 11.1, 6.0, 9.0, 2.2, "yolo_v10", "flat", 0.0
        )

        kept = select_candidates(
            [chocopie],
            self.settings,
            placed_materials={"vinyl"},
        )
        self.assertEqual([o.track_id for o in kept], [6])

        notes: list[str] = []
        kept_with_adj = select_candidates(
            [chocopie, placed_adj],
            self.settings,
            log=notes,
            placed_materials={"vinyl"},
            placed_adjacent_spots=[("vinyl", 6.0, 11.0)],
        )
        self.assertEqual([o.track_id for o in kept_with_adj], [6])
        self.assertTrue(any("인접 구역에 정렬됨" in n for n in notes), notes)

    def test_outer_distorted_inverted_cup_detected_and_planned(self) -> None:
        # 외곽 어안 시차로 aspect=1.336(>1.32)이나 대칭(asym=0.06) + 적색 마커(7.25%)인 뒤집힌 컵
        cup = DetectedObject(
            5, "plastic", 0.935, -18.94, 10.79, 5.74, 7.67, 6.2, "yolo_v10", "inverted", -83.7
        )
        # 대칭 사각형 발자국 (asym ≈ 0)
        fp = [[-21.8, 7.0], [-16.1, 7.0], [-16.1, 14.6], [-21.8, 14.6]]
        obs = analyze_cup_observation(
            cup,
            fp,
            red_ratio=0.0725,
            red_marker_xy_cm=(-18.9, 10.8),
            latent_posture="cup_upright_inv",
        )
        self.assertTrue(obs.is_cup_like)
        self.assertEqual(obs.posture, "inverted")
        spec = select_grasp_strategy(
            cup,
            open_gap_cm=5.82,
            material_cfg=self.settings.materials["plastic"],
            profile="conservative",
            footprint_cm=fp,
            allow_rim_pinch=True,
            cup_obs=obs,
        )
        self.assertIsNotNone(spec)
        self.assertEqual(spec.grasp_primitive, "inverted_body_enclose")

    def test_chocopie_duplicate_keeps_larger_full_mask_over_red_half(self) -> None:
        full_bag = DetectedObject(6, "vinyl", 0.92, 3.0, 12.0, 9.1, 11.3, 4.5, "yolo_v10", "flat_pouch", 0.0, known_object="chocopie")
        half_frag = DetectedObject(7, "vinyl", 0.57, 4.0, 12.0, 6.2, 7.5, 4.5, "yolo_v10", "flat_pouch", 0.0, known_object="chocopie")
        footprints = {
            6: [[-1.5, 6.3], [7.6, 6.3], [7.6, 17.6], [-1.5, 17.6]],
            7: [[0.9, 8.2], [7.1, 8.2], [7.1, 15.7], [0.9, 15.7]],
        }
        overlaps = {
            6: [{"other_id": 7, "overlap_cm2": 46.5}],
            7: [{"other_id": 6, "overlap_cm2": 46.5}],
        }
        known_tids = {6: ("chocopie", 0.53), 7: ("chocopie", 0.63)}
        known_cfg = {"chocopie": {"duplicate_min_overlap_ratio": 0.3}}

        removed = _known_object_duplicates([full_bag, half_frag], footprints, overlaps, known_tids, known_cfg)
        self.assertIn(7, removed)
        self.assertNotIn(6, removed)

    def test_standing_paper_pack_cuboid_fit_and_narrow_face_alignment(self) -> None:
        import numpy as np

        def _proj(pts_3d: np.ndarray) -> np.ndarray:
            pts = np.asarray(pts_3d, dtype=float)
            x = pts[:, 0]
            y = pts[:, 1]
            z = pts[:, 2]
            cx_cam, cy_cam, h_cam = -1.765, 9.436, 40.111
            scale = h_cam / np.maximum(h_cam - z, 5.0)
            px = 648.0 + (x - cx_cam) * scale * 12.0
            py = 486.0 - (y - cy_cam) * scale * 12.0
            return np.stack([px, py], axis=1)

        # 실제 포즈 (cx=9.0, cy=17.0, yaw=32°)로 투영된 다각형 생성 후 복원 검증
        import cv2, math

        true_cx, true_cy, true_yaw = 9.0, 17.0, 32.0
        yr = math.radians(true_yaw)
        hw, hl, h_box = 1.75, 2.5, 12.0
        pts = []
        for sw in (-hw, hw):
            for sl in (-hl, hl):
                for z in (0.0, h_box):
                    pts.append([
                        true_cx + sw * math.cos(yr) - sl * math.sin(yr),
                        true_cy + sw * math.sin(yr) + sl * math.cos(yr),
                        z,
                    ])
        proj = _proj(np.array(pts, dtype=float))
        hull = cv2.convexHull(proj.astype(np.float32)).reshape(-1, 2)
        fit = fit_standing_cuboid_3d(hull, (5.0, 3.5, 12.0), (9.5, 17.4), _proj)
        self.assertIsNotNone(fit)
        fx, fy, fw, fl, fyaw, _, _, iou = fit  # type: ignore[misc]
        self.assertEqual((fw, fl), (3.5, 5.0))
        self.assertGreaterEqual(iou, 0.80)
        self.assertLess(abs(fx - true_cx), 0.5)
        self.assertLess(abs(fy - true_cy), 0.5)
        yaw_diff = abs((fyaw - true_yaw + 90.0) % 180.0 - 90.0)
        self.assertLess(yaw_diff, 10.0)

        pack = DetectedObject(
            1, "paper", 0.96, fx, fy, 3.5, 5.0, 12.0, "yolo_v10", "standing", fyaw, known_object="paper_pack"
        )
        spec = select_grasp_strategy(
            pack,
            open_gap_cm=5.82,
            material_cfg=self.settings.materials["paper"],
            profile="conservative",
        )
        self.assertIsNotNone(spec)
        # 중립 90°로 덮어쓰지 않고 짧은 변 정렬 각도가 1순위가 되어야 함
        self.assertNotAlmostEqual(spec.recommended_j5_deg, 90.0, delta=3.0)

    def test_standing_paper_pack_strict_narrow_face_no_90deg_diagonal(self) -> None:
        # 현행 paper_pack 정책(task1_side_wide_open: J6=5°, pad_z=7.0cm / task1_side_horizontal_max_eff_width_cm=5.95cm):
        # 1) yaw=10.0°는 수평 유효 폭(5.91 <= 5.95cm) 안이라 넓은 열림 수평 옆잡기(open=5°, pad_z=7.0cm)를 쓴다.
        far_pack_horiz = DetectedObject(
            1, "paper", 0.96, 12.0, 20.3, 3.5, 5.0, 12.0, "yolo_v10", "standing", 10.0, known_object="paper_pack"
        )
        plan_horiz = plan_pick_with_fallback(
            far_pack_horiz,
            [far_pack_horiz],
            self.settings.park_pose_deg,
            self.settings,
            allow_rim_pinch=True,
            allow_reposition=False,
        )
        self.assertTrue(plan_horiz.drop.ok)
        self.assertEqual(plan_horiz.strategy_primitive, "side_enclose")
        from dofbot_hybrid import pack_axis_grasp
        if pack_axis_grasp.enabled_for(far_pack_horiz):
            # 2026-12-12 축 관통 감싸기가 세운 팩 옆잡기를 대체했다(1물체 실기 040752, 사용자 관찰). 수평 넓은 열림 기대는 꺼졌을 때만.
            self.assertTrue(str(plan_horiz.plan_note).startswith("세운 팩 축 관통"), plan_horiz.plan_note)
            return
        self.assertAlmostEqual(float(plan_horiz.open_deg), 5.0, places=1)
        self.assertAlmostEqual(float(plan_horiz.grasp_pad_z_cm), 7.0, places=1)

        # 2) 대각선 유효 폭이 5.95cm를 넘는 yaw=25.0°에서는 90° 중립으로 빠지지 않고 회전 J5 옆잡기를 선택한다.
        far_pack_diag = DetectedObject(
            1, "paper", 0.96, 12.0, 20.3, 3.5, 5.0, 12.0, "yolo_v10", "standing", 25.0, known_object="paper_pack"
        )
        plan_diag = plan_pick_with_fallback(
            far_pack_diag,
            [far_pack_diag],
            self.settings.park_pose_deg,
            self.settings,
            allow_rim_pinch=True,
            allow_reposition=False,
        )
        self.assertTrue(plan_diag.drop.ok)
        self.assertEqual(plan_diag.strategy_primitive, "side_enclose")
        self.assertNotAlmostEqual(float(plan_diag.grasp.real_deg[4]), 90.0, delta=10.0)

    def test_yoplait_cup_high_red_and_asym_045_stays_inverted(self) -> None:
        cup = DetectedObject(5, "plastic", 0.94, -18.5, 10.8, 5.6, 7.8, 6.2, "yolo_v10", "lying", -82.0)
        fp = [[-21.2, 7.0], [-16.2, 7.2], [-15.8, 14.5], [-21.5, 14.5]]  # asym≈0.43 (>0.35, <0.55)
        obs = analyze_cup_observation(cup, fp, red_ratio=0.065, red_marker_xy_cm=(-18.5, 10.8), latent_posture=None)
        self.assertEqual(obs.posture, "inverted")
        spec = select_grasp_strategy(
            cup,
            open_gap_cm=5.82,
            material_cfg=self.settings.materials["plastic"],
            profile="conservative",
            footprint_cm=fp,
            allow_rim_pinch=True,
            cup_obs=obs,
        )
        self.assertIsNotNone(spec)
        self.assertEqual(spec.grasp_primitive, "inverted_body_enclose")

    def test_outer_standing_paper_pack_beats_lying_hypotheses_in_3d_fit(self) -> None:
        import cv2
        import math
        import numpy as np

        cx_cam, cy_cam, h_cam = -1.765, 9.436, 40.111

        def _robot_to_px(pts_3d: np.ndarray) -> np.ndarray:
            pts = np.asarray(pts_3d, dtype=float)
            scale = h_cam / np.maximum(h_cam - pts[:, 2], 5.0)
            px = 648.0 + (pts[:, 0] - cx_cam) * scale * 12.0
            py = 486.0 - (pts[:, 1] - cy_cam) * scale * 12.0
            return np.stack([px, py], axis=1)

        def _px_to_robot(pts_px: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
            pts = np.asarray(pts_px, dtype=float)
            scale = h_cam / max(h_cam - float(z_cm), 5.0)
            rx = cx_cam + (pts[:, 0] - 648.0) / (scale * 12.0)
            ry = cy_cam - (pts[:, 1] - 486.0) / (scale * 12.0)
            return np.stack([rx, ry], axis=1)

        # 외곽 d_cam ≈ 15cm 위치에 서 있는 보라 종이팩 (기존 2D 투영 aspect > 1.8 오판 구간)
        true_cx, true_cy, true_yaw = 10.5, 18.0, 22.0
        yr = math.radians(true_yaw)
        hw, hl, h_box = 1.75, 2.5, 12.0
        pts = np.array(
            [
                [
                    true_cx + sw * math.cos(yr) - sl * math.sin(yr),
                    true_cy + sw * math.sin(yr) + sl * math.cos(yr),
                    z,
                ]
                for sw in (-hw, hw)
                for sl in (-hl, hl)
                for z in (0.0, h_box)
            ],
            dtype=float,
        )
        hull = cv2.convexHull(_robot_to_px(pts).astype(np.float32)).reshape(-1, 2)
        res = fit_cuboid_postures_3d(hull, (5.0, 3.5, 12.0), _px_to_robot, _robot_to_px)
        self.assertIsNotNone(res)
        posture_std, h_cm, fx, fy, fw, fl, fyaw, _, _, iou, _ = res  # type: ignore[misc]
        self.assertEqual(posture_std, "standing")
        self.assertEqual(h_cm, 12.0)
        self.assertEqual((fw, fl), (3.5, 5.0))
        self.assertGreaterEqual(iou, 0.85)
        self.assertLess(math.hypot(fx - true_cx, fy - true_cy), 0.5)
        yaw_diff = abs((fyaw - true_yaw + 90.0) % 180.0 - 90.0)
        self.assertLess(yaw_diff, 10.0)

    def test_lying_wide_and_narrow_paper_pack_postures_in_3d_fit(self) -> None:
        import cv2
        import math
        import numpy as np

        cx_cam, cy_cam, h_cam = -1.765, 9.436, 40.111

        def _robot_to_px(pts_3d: np.ndarray) -> np.ndarray:
            pts = np.asarray(pts_3d, dtype=float)
            scale = h_cam / np.maximum(h_cam - pts[:, 2], 5.0)
            px = 648.0 + (pts[:, 0] - cx_cam) * scale * 12.0
            py = 486.0 - (pts[:, 1] - cy_cam) * scale * 12.0
            return np.stack([px, py], axis=1)

        def _px_to_robot(pts_px: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
            pts = np.asarray(pts_px, dtype=float)
            scale = h_cam / max(h_cam - float(z_cm), 5.0)
            rx = cx_cam + (pts[:, 0] - 648.0) / (scale * 12.0)
            ry = cy_cam - (pts[:, 1] - 486.0) / (scale * 12.0)
            return np.stack([rx, ry], axis=1)

        for expected_h, w_box, l_box, yaw_true in (
            (3.5, 5.0, 12.0, 38.0),
            (5.0, 3.5, 12.0, 118.0),
        ):
            yr = math.radians(yaw_true)
            hw, hl = 0.5 * w_box, 0.5 * l_box
            pts = np.array(
                [
                    [
                        4.0 + sw * math.cos(yr) - sl * math.sin(yr),
                        16.5 + sw * math.sin(yr) + sl * math.cos(yr),
                        z,
                    ]
                    for sw in (-hw, hw)
                    for sl in (-hl, hl)
                    for z in (0.0, expected_h)
                ],
                dtype=float,
            )
            hull = cv2.convexHull(_robot_to_px(pts).astype(np.float32)).reshape(-1, 2)
            res = fit_cuboid_postures_3d(hull, (5.0, 3.5, 12.0), _px_to_robot, _robot_to_px)
            self.assertIsNotNone(res)
            posture_std, h_cm, _, _, fw, fl, fyaw, _, _, iou, _ = res  # type: ignore[misc]
            self.assertEqual(posture_std, "lying")
            self.assertEqual(h_cm, expected_h)
            self.assertEqual((fw, fl), (w_box, l_box))
            self.assertGreaterEqual(iou, 0.85)
            yaw_diff = abs((fyaw - yaw_true + 90.0) % 180.0 - 90.0)
            self.assertLess(yaw_diff, 10.0)

    def test_cup_on_orange_sheet_min_red_ratio_and_low_prob_latent_guard(self) -> None:
        cup = DetectedObject(5, "plastic", 0.94, -18.5, 10.8, 5.6, 7.8, 6.2, "yolo_v10", "lying", -82.0)
        fp = [[-21.2, 7.0], [-16.2, 7.2], [-15.8, 14.5], [-21.5, 14.5]]  # aspect=1.39, asym≈0.43
        # 주황 색종이 위(min_red_ratio=0.05): 0.045는 거절되어야 함
        obs_low = analyze_cup_observation(
            cup, fp, red_ratio=0.045, red_marker_xy_cm=(-18.5, 10.8), latent_posture=None, min_red_ratio=0.05
        )
        self.assertNotEqual(obs_low.posture, "inverted")
        # 일반 구역(min_red_ratio=0.018): red=0.045 + asym<0.55면 inverted
        obs_ok = analyze_cup_observation(
            cup, fp, red_ratio=0.045, red_marker_xy_cm=(-18.5, 10.8), latent_posture=None, min_red_ratio=0.018
        )
        self.assertEqual(obs_ok.posture, "inverted")


if __name__ == "__main__":
    unittest.main()

"""픽셀 세그멘테이션 · 자세별 높이 추정 · footprint 겹침 · 오탐 색종이 회수 우선순위 테스트."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import pytest

from dofbot_hybrid.config import load_task_spec
from dofbot_hybrid.live_detector import _compute_footprint_overlaps, analyze_cup_observation, estimate_height_and_posture
from dofbot_hybrid.orchestrator import load_orchestrator_settings, select_candidates
from dofbot_hybrid.vision_bridge import DetectedObject


@pytest.fixture(autouse=True)
def _nadir_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    """기존 정지 사진·합성 마스크는 작성 당시 직하방 보정에서 해석한다."""
    path = Path(__file__).resolve().parents[1] / "configs/calib/ribbon_pose_nadir_20261207.json"
    pose = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.setattr("dofbot_hybrid.live_detector.load_ribbon_pose", lambda: pose)


class TestLiveDetectorGeometry(unittest.TestCase):
    def test_posture_and_height_estimates(self):
        cam = (-1.765, 9.436, 40.111)

        # 누운 야쿠르트 (접선 방향 긴 직사각형, 폭 ~4.3cm) -> lying ~3.96cm
        posture, h = estimate_height_and_posture("plastic", 7.0, 19.0, 4.3, 9.1, (0.9, -0.44), cam)
        self.assertEqual(posture, "lying")
        self.assertAlmostEqual(h, round(4.3 * 0.92, 2), places=2)

        # 세워진 야쿠르트 (정위/원형 비율 1.1) -> standing 8.4cm
        posture_st, h_st = estimate_height_and_posture("plastic", 5.0, 15.0, 3.8, 4.2, (0.0, 1.0), cam)
        self.assertEqual(posture_st, "standing")
        self.assertEqual(h_st, 8.4)

        # 누운 넓은 플라스틱 컵 (폭 6.84cm) -> lying <= 6.6cm
        posture_cup, h_cup = estimate_height_and_posture("plastic", -12.3, 17.8, 6.84, 7.36, (0.7, 0.7), cam)
        self.assertEqual(posture_cup, "lying")
        self.assertLessEqual(h_cup, 6.6)
        self.assertGreater(h_cup, 5.5)

        # 뭉친 종이 & 납작한 비닐
        p_paper, h_paper = estimate_height_and_posture("paper", 2.8, 13.5, 4.6, 5.1, (1.0, 0.0), cam)
        self.assertEqual(p_paper, "mound")
        self.assertTrue(2.4 <= h_paper <= 4.8)

        p_vinyl, h_vinyl = estimate_height_and_posture("vinyl", -3.3, 20.0, 6.6, 14.0, (0.0, 1.0), cam)
        self.assertEqual(p_vinyl, "flat")
        # 2026-12-10 사용자 실측: 투명 비닐 봉지 중앙 4.5cm(task_spec.json height_rules.vinyl.measured_height_cm)
        self.assertAlmostEqual(h_vinyl, float(load_task_spec()["height_rules"]["vinyl"]["measured_height_cm"]))

    def test_footprint_overlaps_and_clearance(self):
        fps = {
            1: [[0.0, 10.0], [4.0, 10.0], [4.0, 14.0], [0.0, 14.0]],
            2: [[3.0, 11.0], [6.0, 11.0], [6.0, 14.0], [3.0, 14.0]],  # 1x3 cm overlap with #1
            3: [[5.0, 11.0], [8.0, 11.0], [8.0, 14.0], [5.0, 14.0]],  # 1.0cm clear from #1
            4: [[12.0, 20.0], [15.0, 20.0], [15.0, 23.0], [12.0, 23.0]],  # far away
        }
        ov = _compute_footprint_overlaps(fps)
        pair_1_2 = next(x for x in ov[1] if x["other_id"] == 2)
        self.assertGreater(pair_1_2["overlap_cm2"], 2.0)
        self.assertEqual(pair_1_2["clearance_cm"], 0.0)

        pair_1_3 = next(x for x in ov[1] if x["other_id"] == 3)
        self.assertEqual(pair_1_3["overlap_cm2"], 0.0)
        self.assertTrue(math.isclose(pair_1_3["clearance_cm"], 1.0, abs_tol=0.1))

        self.assertEqual(ov[4], [])

    def test_select_candidates_prioritizes_wrong_sheet_blocker(self):
        st = load_orchestrator_settings(profile="conservative")
        px, py = st.sheet_centers_cm["paper"]
        gx, gy = st.sheet_centers_cm["vinyl"]

        # vinyl이 파란 종이 색종이를 덮고 있는 상황 -> 최우선 회수
        wrong_vinyl = DetectedObject(4, "vinyl", 0.88, px, py, 5.0, 9.0, 2.2, "yolo_v10", "flat", 0.0)
        clean_paper = DetectedObject(3, "paper", 0.96, 3.0, 13.5, 4.5, 5.0, 3.4, "yolo_v10", "mound", 0.0)
        sorted_vinyl = DetectedObject(5, "vinyl", 0.99, gx, gy, 5.0, 8.0, 2.2, "yolo_v10", "flat", 0.0)

        log = []
        cands = select_candidates([clean_paper, wrong_vinyl, sorted_vinyl], st, log=log)
        self.assertEqual([c.track_id for c in cands], [4, 3])
        self.assertTrue(any("우선 회수" in m for m in log))

    def test_hw_client_uses_target_deg_and_waypoints(self):
        import io
        import json
        from unittest.mock import patch
        from dofbot_hybrid.hw_client import HardwareClient

        captured = []

        class _FakeResp:
            def __init__(self, body: bytes):
                self._buf = io.BytesIO(body)

            def read(self):
                return self._buf.read()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=3.0):
            captured.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _FakeResp(b'{"ok": true}')

        cli = HardwareClient(dry_run=False)
        with patch("dofbot_hybrid.hw_client.urlopen", side_effect=fake_urlopen):
            cli.move_joints([1, 2, 3, 4, 5, 6], 800, tol_deg=1.5, max_corrections=2)
            cli.move_stream([[1, 2, 3, 4, 5, 6]], [800])
            cli.move_gripper(40.0, 900)

        self.assertTrue(captured[0][0].endswith("/joints"))
        self.assertEqual(captured[0][1]["target_deg"], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(captured[0][1]["tol_deg"], 1.5)
        self.assertEqual(captured[0][1]["max_corrections"], 2)
        self.assertTrue(captured[1][0].endswith("/stream"))
        self.assertIn("waypoints", captured[1][1])
        self.assertTrue(captured[2][0].endswith("/gripper"))
        self.assertEqual(captured[2][1]["target_deg"], 40.0)

    def test_orchestrator_fast_hw_stream_and_gripper_and_fallback(self):
        from dofbot_hybrid.hw_client import HardwareClient
        from dofbot_hybrid.orchestrator import HardwareArm, OracleOrchestrator, plan_pick

        st = load_orchestrator_settings(profile="conservative")
        # 보상 닫기 /joints 경로 검사: 재질 단위 제자리 닫기(2026-12-12)를 뺀 설정
        from dataclasses import replace as _replace
        st = _replace(st, close_in_place={k: v for k, v in dict(st.close_in_place).items() if k != "materials"})
        paper = DetectedObject(3, "paper", 0.95, 2.9, 14.0, 4.5, 4.8, 3.4, "yolo_v10", "mound", 0.0)
        plan = plan_pick(paper, [paper], st.park_pose_deg, st)

        class FakeFastClient(HardwareClient):
            def __init__(self, fail_stream: bool = False):
                super().__init__(dry_run=False)
                self.calls = []
                self.fail_stream = fail_stream

            def get_robot_state(self):
                return {"actual_deg": list(st.park_pose_deg)}

            def move_joints(self, servo_deg, ms, **kw):
                self.calls.append(("joints", kw))
                act = list(servo_deg)
                if len(act) >= 6 and act[5] > 80.0:
                    act[5] = min(float(act[5]), 108.0)
                return {"ok": True, "actual_deg": act}

            def move_gripper(self, target_deg, ms, **kw):
                self.calls.append(("gripper", float(target_deg), int(ms)))
                # 물체 접촉 시 stopped_deg < target_deg 흉내
                stopped = min(float(target_deg), 108.0) if target_deg > 80.0 else float(target_deg)
                return {"ok": True, "stopped_deg": stopped}

            def move_stream(self, points, ms_list, **kw):
                self.calls.append(("stream", len(points), kw))
                if self.fail_stream:
                    return {"ok": False, "reason": "mock stream refused"}
                return {"ok": True}

        cli_ok = FakeFastClient(fail_stream=False)
        orch = OracleOrchestrator(HardwareArm(cli_ok), lambda: [paper], settings=st, sleep=lambda _: None)
        r = orch.execute(plan, st.park_pose_deg)
        self.assertTrue(r.motion_ok, r.reason)
        calls_ok = [c[0] for c in cli_ok.calls]
        self.assertGreaterEqual(len(calls_ok), 8)
        self.assertEqual(calls_ok[-2], "gripper")  # drop_open
        self.assertEqual(calls_ok[-1], "stream")   # retreat, park
        self.assertEqual(cli_ok.calls[-1][1], 2)   # retreat, park
        self.assertTrue(all(k == "joints" for k in calls_ok[:-2]))  # approach, grasp, lift, carry, drop_descend 개별 /joints
        self.assertEqual(cli_ok.calls[1][1].get("tol_deg"), 1.5)

        # /stream 실패 시 순차 /joints 폴백 확인
        cli_fb = FakeFastClient(fail_stream=True)
        orch_fb = OracleOrchestrator(HardwareArm(cli_fb), lambda: [paper], settings=st, sleep=lambda _: None)
        r_fb = orch_fb.execute(plan, st.park_pose_deg)
        self.assertTrue(r_fb.motion_ok, r_fb.reason)
        self.assertGreaterEqual(sum(1 for c in cli_fb.calls if c[0] == "joints"), 8)

    def test_plan_pick_uses_j5_roll_to_avoid_neighbor(self):
        from dofbot_hybrid.orchestrator import plan_pick

        st = load_orchestrator_settings(profile="conservative")
        paper = DetectedObject(3, "paper", 0.94, 2.94, 13.53, 4.64, 5.26, 3.46, "yolo_v10", "mound", -138.0)
        vinyl_placed = DetectedObject(4, "vinyl", 0.93, 10.22, 10.75, 6.59, 14.42, 2.21, "yolo_v10", "flat", -59.0)
        cup = DetectedObject(1, "plastic", 0.95, -12.33, 17.86, 6.83, 7.36, 6.45, "yolo_v10", "lying", -141.0)
        plan = plan_pick(paper, [paper, vinyl_placed, cup], st.park_pose_deg, st)
        self.assertNotAlmostEqual(plan.grasp.servo_deg[4], 90.0, delta=5.0)
        self.assertGreaterEqual(plan.grasp.pad_low_cm, 0.55)

    def test_analyze_cup_observation_postures_and_yakult_exclusion(self):
        yakult = DetectedObject(1, "plastic", 0.94, 2.6, 14.3, 4.1, 8.9, 3.7, "yolo_v10", "lying", -92.0)
        self.assertFalse(analyze_cup_observation(yakult).is_cup_like)

        upright = DetectedObject(2, "plastic", 0.95, -5.0, 18.0, 6.7, 6.9, 6.4, "yolo_v10", "standing", 10.0)
        obs_up = analyze_cup_observation(upright)
        self.assertTrue(obs_up.is_cup_like)
        self.assertEqual(obs_up.posture, "upright")
        self.assertTrue(obs_up.mouth_facing_approach)

        inverted = DetectedObject(3, "plastic", 0.95, -5.0, 18.0, 4.9, 5.1, 6.2, "yolo_v10", "standing", 10.0)
        obs_inv = analyze_cup_observation(inverted)
        self.assertTrue(obs_inv.is_cup_like)
        self.assertEqual(obs_inv.posture, "inverted")
        self.assertFalse(obs_inv.mouth_facing_approach)

    def test_upright_yoplait_posture_and_sheet_tape_glare_filter(self):
        import cv2
        import numpy as np
        from dofbot_hybrid.live_detector import LiveRibbonDetector

        # 1) 서 있는 요플레 컵(6.6×6.8cm, aspect<=1.22)이 lying이 아닌 standing(6.2cm)으로 분류되는지 검증
        posture_cup, h_cup = estimate_height_and_posture("plastic", -7.0, 22.0, 6.6, 6.8, (1.0, 0.0))
        self.assertEqual(posture_cup, "standing")
        self.assertAlmostEqual(h_cup, 6.2, places=1)

        # 2) 주황 플라스틱 색종이(-12.2, 8.4)가 occupied_sheets에 있어도, 테이프 반사+주황 스티커를
        #    저신뢰(0.53) paper로 오검출한 경우 차단되는지 검증
        det = LiveRibbonDetector()
        bx, by = det.sheets["plastic"]["center_cm"]
        pts_z0 = np.array(
            [
                [bx - 2.2, by - 2.0],
                [bx + 1.8, by - 2.0],
                [bx + 1.8, by + 3.2],
                [bx - 2.2, by + 3.2],
            ],
            dtype=float,
        )
        # 상단 40%는 스카치테이프 백색 반사, 하단 60%는 주황 색종이색 합성 크롭
        bgr = np.zeros((40, 40, 3), dtype=np.uint8)
        bgr[:16, :] = (230, 230, 230)
        bgr[16:, :] = (30, 140, 240)  # 주황색 BGR
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        self.assertTrue(
            det._is_empty_sheet_false_positive(
                hsv, pts_z0, {"plastic"}, detected_mat="paper", score=0.53
            )
        )

    def test_red_bottom_circle_marker_forces_inverted_and_footprint_overlap_prioritized(self):
        import numpy as np
        from dofbot_hybrid.live_detector import _detect_red_bottom_marker

        # 1) 흰 컵 바닥에 순수 적색 원이 있으면(>=1.8%) 바닥 플랜지가 6.1×6.6cm라도 inverted 확정
        crop = np.full((60, 60, 3), 240, dtype=np.uint8)
        crop[15:25, 15:45] = (20, 20, 225)  # BGR 순수 적색 (H≈0)
        red_ratio, red_cnt, red_px = _detect_red_bottom_marker(crop, (100, 200, 160, 260))
        self.assertGreaterEqual(red_ratio, 0.08)
        self.assertGreaterEqual(red_cnt, 250)
        self.assertIsNotNone(red_px)

        cup_wide_flange = DetectedObject(1, "plastic", 0.95, -8.0, 13.1, 6.10, 6.66, 6.2, "yolo_v10", "standing", -2.6)
        obs = analyze_cup_observation(cup_wide_flange, crop_bgr=crop, red_marker_xy_cm=(-8.32, 13.95))
        self.assertTrue(obs.is_cup_like)
        self.assertEqual(obs.posture, "inverted")
        self.assertEqual(obs.bottom_xy_cm, (-8.32, 13.95))

        # 2) 다각형 footprint가 타 색종이를 덮고 있으면 중심이 밖에 있어도 최우선 회수
        st = load_orchestrator_settings(profile="conservative")
        plastic_sx, plastic_sy = st.sheet_centers_cm["plastic"]
        vinyl_overlap = DetectedObject(4, "vinyl", 0.83, plastic_sx + 4.4, plastic_sy - 0.8, 7.2, 14.3, 2.2, "yolo_v10", "flat", -60.0)
        other_cup = DetectedObject(3, "plastic", 0.94, 4.5, 16.5, 4.2, 9.0, 3.8, "yolo_v10", "lying", -110.0)
        fp_map = {4: [[plastic_sx + 0.5, plastic_sy + 0.5], [plastic_sx + 7.5, plastic_sy - 2.0], [plastic_sx + 6.0, plastic_sy + 3.0]]}
        cands = select_candidates([other_cup, vinyl_overlap], st, footprint_fn=lambda o: fp_map.get(o.track_id))
        self.assertEqual([c.track_id for c in cands], [4, 3])

    def test_tapered_lying_cup_with_square_aspect_not_upright(self) -> None:
        from dofbot_hybrid.live_detector import CUP_UPRIGHT_MAX_ASPECT

        cx, cy = -6.0, 18.0
        # (a) 누운 사다리꼴 컵: 6.5×6.72cm(aspect≈1.034 <= 1.06)라 1차 standing이지만 입구 6.5 vs 바닥 5.0cm 테이퍼
        tapered = DetectedObject(1, "plastic", 0.93, cx, cy, 6.5, 6.72, 6.2, "yolo_v10", "standing", 0.0)
        self.assertLessEqual(tapered.length_cm / tapered.width_cm, CUP_UPRIGHT_MAX_ASPECT)
        fp_tapered = [[cx - 3.36, cy - 3.25], [cx + 3.36, cy - 2.5], [cx + 3.36, cy + 2.5], [cx - 3.36, cy + 3.25]]
        obs_t = analyze_cup_observation(tapered, fp_tapered)
        self.assertTrue(obs_t.is_cup_like)
        self.assertGreaterEqual(obs_t.taper_asym_cm, 0.8)
        self.assertEqual(obs_t.posture, "lying")
        self.assertIsNotNone(obs_t.mouth_xy_cm)
        self.assertLess(obs_t.mouth_xy_cm[0], cx)  # 넓은 쪽(x 음방향)이 입구

        # (c) 정립 컵: 위에서 본 사각 플랜지(6.62 vs 6.52cm, asym≈0.06cm)는 여전히 upright
        upright = DetectedObject(2, "plastic", 0.95, cx, cy, 6.6, 6.8, 6.2, "yolo_v10", "standing", 0.0)
        fp_square = [[cx - 3.4, cy - 3.31], [cx + 3.4, cy - 3.26], [cx + 3.4, cy + 3.26], [cx - 3.4, cy + 3.31]]
        obs_u = analyze_cup_observation(upright, fp_square)
        self.assertLess(obs_u.taper_asym_cm, 0.15)
        self.assertEqual(obs_u.posture, "upright")
        self.assertTrue(obs_u.mouth_facing_approach)

    def test_detect_frame_tapered_lying_cup_no_posture_height_flicker(self) -> None:
        import math as _m
        from types import SimpleNamespace

        import numpy as np
        from dofbot_hybrid.live_detector import LiveRibbonDetector, _rect_geometry

        det = LiveRibbonDetector()
        frame = np.full((972, 1296, 3), 128, dtype=np.uint8)  # 적색 마커·색종이 색 없는 회색 합성 프레임

        def trapezoid_px(cx, cy, axis_deg, length, mouth_w, bottom_w, z_cm):
            # 로봇 평면(z_cm) 사다리꼴 [입구 2점, 바닥 2점]을 어안 픽셀 마스크로 투영
            a = _m.radians(axis_deg)
            u, v = np.array([_m.cos(a), _m.sin(a)]), np.array([-_m.sin(a), _m.cos(a)])
            m, b = np.array([cx, cy]) - 0.5 * length * u, np.array([cx, cy]) + 0.5 * length * u
            rob = np.array([m - 0.5 * mouth_w * v, m + 0.5 * mouth_w * v, b + 0.5 * bottom_w * v, b - 0.5 * bottom_w * v])
            return det.robot_to_pixel_3d(np.column_stack([rob, np.full(4, z_cm)]))

        def jitter_ends_px(poly_px, px):
            # 입구·바닥 양 끝 변을 축 방향 바깥으로 px 픽셀씩 흔든 마스크
            ax = 0.5 * (poly_px[2] + poly_px[3]) - 0.5 * (poly_px[0] + poly_px[1])
            ax = ax / np.linalg.norm(ax)
            out = poly_px.copy()
            out[0:2] -= px * ax
            out[2:4] += px * ax
            return out

        def detect_one(poly_px):
            # 이 테스트는 한 프레임 기하 판정을 보므로, 같은 자리 다른 합성 물체 사이에 자세 이력(2프레임 확인)이 끼지 않게 지운다.
            det.reset_posture_history()
            x1, y1 = poly_px.min(axis=0) - 3.0
            x2, y2 = poly_px.max(axis=0) + 3.0
            box = SimpleNamespace(cls=np.array([2.0]), conf=np.array([0.93]), xyxy=np.array([[x1, y1, x2, y2]]))
            res = SimpleNamespace(
                names={0: "paper", 1: "vinyl", 2: "plastic", 3: "other"},
                boxes=[box],
                masks=SimpleNamespace(xy=[poly_px.astype(np.float32)]),
            )
            det._model = SimpleNamespace(predict=lambda *_a, **_k: [res])
            batch = det.detect_frame(frame, use_state_judge=False)
            self.assertEqual(len(batch.objects), 1)
            obj = batch.objects[0]
            return obj, batch.cup_observations[obj.track_id]

        # 누운 사다리꼴 컵(1차 평면 z=2.25cm에서 7.0×7.24cm, 입구 7.0 vs 바닥 5.4cm)과 양 끝을 2px씩 흔든 마스크
        base = trapezoid_px(-6.0, 18.0, 35.0, 7.24, 7.0, 5.4, 2.25)
        shaken = jitter_ends_px(base, 2.0)

        # 전제: 1차 기하 판정만으로는 두 입력이 standing(6.2) ↔ lying(폭×0.92)으로 갈린다(깜빡임 원인)
        first = []
        for poly in (base, shaken):
            cx0, cy0, w0, l0, u0, _, _ = _rect_geometry(det.pixel_to_robot_plane(poly, z_cm=2.25))
            first.append(estimate_height_and_posture("plastic", cx0, cy0, w0, l0, u0, det.c_rob))
        self.assertEqual(first[0], ("standing", 6.2))
        self.assertEqual(first[1][0], "lying")

        # (a)+(b) 수정 후: 두 입력 모두 lying, 높이 동일, 컵 관측도 upright가 아닌 lying
        obj_a, obs_a = detect_one(base)
        obj_b, obs_b = detect_one(shaken)
        self.assertEqual((obj_a.posture, obj_a.height_cm), (obj_b.posture, obj_b.height_cm))
        self.assertEqual(obj_a.posture, "lying")
        self.assertEqual(obj_a.height_cm, first[1][1])  # 누움 1차 판정과 같은 높이 식(폭×0.92)
        self.assertNotEqual(obj_a.height_cm, 6.2)
        self.assertEqual(obs_a.posture, "lying")
        self.assertEqual(obs_b.posture, "lying")
        self.assertGreaterEqual(obs_a.taper_asym_cm, 0.8)

        # (c) 정립 컵: z=6.2cm 상단 사각 플랜지(6.62 vs 6.52cm, asym≈0.06cm)는 standing(6.2)/upright 유지
        obj_u, obs_u = detect_one(trapezoid_px(-6.0, 18.0, 35.0, 6.8, 6.62, 6.52, 6.2))
        self.assertEqual((obj_u.posture, obj_u.height_cm), ("standing", 6.2))
        self.assertEqual(obs_u.posture, "upright")
        self.assertLess(obs_u.taper_asym_cm, 0.15)

    def test_standing_yakult_excluded_from_cup_observation(self) -> None:
        yakult_stand = DetectedObject(10, "plastic", 0.94, 4.0, 15.0, 4.7, 4.8, 8.4, "yolo_v10", "standing", 0.0)
        obs = analyze_cup_observation(yakult_stand)
        self.assertFalse(obs.is_cup_like)

    def test_pixel_to_robot_plane_handles_empty_and_horizontal_rays(self) -> None:
        import numpy as np
        from dofbot_hybrid.live_detector import LiveRibbonDetector

        det = LiveRibbonDetector()
        empty_out = det.pixel_to_robot_plane(np.empty((0, 2), dtype=float))
        self.assertEqual(empty_out.shape, (0, 2))

        # 시야 지평선 바깥 어안 코너(0,0) -> d_rob_z > 0 역방향 광선이 되어 NaN 반환
        px_bad = np.array([[0.0, 0.0]], dtype=float)
        horiz_out = det.pixel_to_robot_plane(px_bad, z_cm=0.0)
        self.assertEqual(horiz_out.shape, (1, 2))
        self.assertFalse(math.isfinite(float(horiz_out[0, 0])))
        self.assertFalse(det._in_workspace(float(horiz_out[0, 0]), float(horiz_out[0, 1])))

    def test_high_conf_same_material_paper_on_blue_sheet_not_filtered_while_cross_mat_blocked(self) -> None:
        import cv2
        import numpy as np
        from dofbot_hybrid.live_detector import LiveRibbonDetector

        det = LiveRibbonDetector()
        px, py = det.sheets["paper"]["center_cm"]
        pts_paper = np.array(
            [[px - 2.0, py - 2.0], [px + 2.0, py - 2.0], [px + 2.0, py + 2.0], [px - 2.0, py + 2.0]],
            dtype=float,
        )
        # 파랑 색종이 위 흰 종이공(고신뢰 0.92): 크롭 가운데는 흰 종이, 가장자리 35%만 파랑.
        # (크롭 전체가 파랑이면 R1 순색 규칙상 색종이 자체로 본다. 실측 종이공 마스크 내부 파랑 비율 최대 0.69, fable 1.3절)
        blue_bgr = np.full((40, 40, 3), (220, 120, 40), dtype=np.uint8)
        blue_bgr[6:34, 6:34] = (235, 235, 235)
        blue_hsv = cv2.cvtColor(blue_bgr, cv2.COLOR_BGR2HSV)
        self.assertFalse(
            det._is_empty_sheet_false_positive(blue_hsv, pts_paper, set(), detected_mat="paper", score=0.92)
        )

        ox, oy = det.sheets["plastic"]["center_cm"]
        pts_orange = np.array(
            [[ox - 2.0, oy - 2.0], [ox + 2.0, oy - 2.0], [ox + 2.0, oy + 2.0], [ox - 2.0, oy + 2.0]],
            dtype=float,
        )
        orange_bgr = np.full((40, 40, 3), (30, 140, 240), dtype=np.uint8)
        orange_hsv = cv2.cvtColor(orange_bgr, cv2.COLOR_BGR2HSV)
        self.assertTrue(
            det._is_empty_sheet_false_positive(orange_hsv, pts_orange, set(), detected_mat="paper", score=0.86)
        )

    def test_sheet_fp_filters_partial_contained_and_occupied_high_conf_cross_mat(self) -> None:
        import cv2
        import numpy as np
        from dofbot_hybrid.live_detector import LiveRibbonDetector

        det = LiveRibbonDetector()
        ox, oy = det.sheets["plastic"]["center_cm"]
        # 64% 내포(11점 중 7점 안쪽, 하단 4점 바깥): 230821_vinyl f04 회귀
        pts_partial = np.array(
            [[ox - 1.5, oy + 0.5]] * 7 + [[ox - 1.5, oy - 4.5]] * 4,
            dtype=float,
        )
        orange_bgr = np.zeros((40, 40, 3), dtype=np.uint8)
        orange_bgr[:16, :] = (230, 230, 230)
        orange_bgr[16:, :] = (30, 140, 240)
        orange_hsv = cv2.cvtColor(orange_bgr, cv2.COLOR_BGR2HSV)
        self.assertTrue(
            det._is_empty_sheet_false_positive(orange_hsv, pts_partial, set(), detected_mat="paper", score=0.59)
        )
        # 점유 상태에서도 주황 색종이->종이 0.85(224023_paper) 차단
        pts_inside = np.array(
            [[ox - 2.0, oy - 2.0], [ox + 2.0, oy - 2.0], [ox + 2.0, oy + 2.0], [ox - 2.0, oy + 2.0]],
            dtype=float,
        )
        self.assertTrue(
            det._is_empty_sheet_false_positive(orange_hsv, pts_inside, {"plastic"}, detected_mat="paper", score=0.85)
        )

    def test_side_lying_cup_narrow_w0_and_small_red_edge_not_misclassified(self) -> None:
        import math as _m
        from types import SimpleNamespace
        import numpy as np
        from dofbot_hybrid.live_detector import LiveRibbonDetector

        det = LiveRibbonDetector()
        frame = np.full((972, 1296, 3), 128, dtype=np.uint8)

        # 1) 1차 평면 z=2.25cm에서 폭 5.8cm, 길이 6.0cm인 측면 누운 컵 -> standing/inverted가 아니라 lying
        cx, cy, half_w, half_l = -6.0, 18.0, 2.9, 3.0
        rob = np.array(
            [[cx - half_w, cy - half_l], [cx + half_w, cy - half_l], [cx + half_w, cy + half_l], [cx - half_w, cy + half_l]]
        )
        poly_px = det.robot_to_pixel_3d(np.column_stack([rob, np.full(4, 2.25)]))
        x1, y1 = poly_px.min(axis=0) - 3.0
        x2, y2 = poly_px.max(axis=0) + 3.0
        box = SimpleNamespace(cls=np.array([2.0]), conf=np.array([0.93]), xyxy=np.array([[x1, y1, x2, y2]]))
        res = SimpleNamespace(
            names={0: "paper", 1: "vinyl", 2: "plastic", 3: "other"},
            boxes=[box],
            masks=SimpleNamespace(xy=[poly_px.astype(np.float32)]),
        )
        det._model = SimpleNamespace(predict=lambda *_a, **_k: [res])
        batch = det.detect_frame(frame, use_state_judge=False)
        self.assertEqual(len(batch.objects), 1)
        self.assertEqual(batch.objects[0].posture, "lying")
        self.assertEqual(batch.cup_observations[batch.objects[0].track_id].posture, "lying")

        # 2) 작은 빨간 바닥 모서리(>=30px, <1.8%)가 보여도 테이퍼가 큰 1:1 사다리꼴이면 lying으로 강등
        a = _m.radians(35.0)
        u, v = np.array([_m.cos(a), _m.sin(a)]), np.array([-_m.sin(a), _m.cos(a)])
        m, b = np.array([cx, cy]) - 0.5 * 7.24 * u, np.array([cx, cy]) + 0.5 * 7.24 * u
        trap_rob = np.array([m - 3.5 * v, m + 3.5 * v, b + 2.7 * v, b - 2.7 * v])
        trap_px = det.robot_to_pixel_3d(np.column_stack([trap_rob, np.full(4, 2.25)]))
        tx1, ty1 = [int(round(q)) for q in (trap_px.min(axis=0) - 3.0)]
        tx2, ty2 = [int(round(q)) for q in (trap_px.max(axis=0) + 3.0)]
        frame_red = frame.copy()
        # 다각형 내부에 8x8=64px(<1.8%) 순수 적색 패치 삽입
        rcx, rcy = int(round(trap_px[:, 0].mean())), int(round(trap_px[:, 1].mean()))
        frame_red[rcy - 4 : rcy + 4, rcx - 4 : rcx + 4] = (20, 20, 225)
        box2 = SimpleNamespace(cls=np.array([2.0]), conf=np.array([0.93]), xyxy=np.array([[tx1, ty1, tx2, ty2]]))
        res2 = SimpleNamespace(
            names={0: "paper", 1: "vinyl", 2: "plastic", 3: "other"},
            boxes=[box2],
            masks=SimpleNamespace(xy=[trap_px.astype(np.float32)]),
        )
        det._model = SimpleNamespace(predict=lambda *_a, **_k: [res2])
        batch2 = det.detect_frame(frame_red, use_state_judge=False)
        self.assertEqual(batch2.objects[0].posture, "lying")
        self.assertEqual(batch2.cup_observations[batch2.objects[0].track_id].posture, "lying")

    def test_lying_cup_strong_taper_not_inverted_by_orange_sheet_red_bleed(self) -> None:
        from dofbot_hybrid.grasp_strategy import select_grasp_strategy

        # 주황 색종이 위 누운 요플레 컵 실측 기하: 넓은 입구(-13.25, 9.72, 폭~6.58)가 밖을 향하고,
        # 좁은 바닥(-10.55, 7.42, 폭~5.20)이 로봇 쪽을 향하는 사다리꼴 footprint.
        mouth_c = (-13.25, 9.72)
        bot_c = (-10.55, 7.42)
        # 사다리꼴 꼭짓점 생성 (축: bot_c -> mouth_c, 폭 6.6 vs 4.8)
        import math as _m
        dx, dy = mouth_c[0] - bot_c[0], mouth_c[1] - bot_c[1]
        norm = _m.hypot(dx, dy)
        ux, uy = dx / norm, dy / norm
        vx, vy = -uy, ux
        m_end = (mouth_c[0] + 1.0 * ux, mouth_c[1] + 1.0 * uy)
        b_end = (bot_c[0] - 1.0 * ux, bot_c[1] - 1.0 * uy)
        footprint_cm = [
            [m_end[0] - 3.3 * vx, m_end[1] - 3.3 * vy],
            [m_end[0] + 3.3 * vx, m_end[1] + 3.3 * vy],
            [b_end[0] + 2.4 * vx, b_end[1] + 2.4 * vy],
            [b_end[0] - 2.4 * vx, b_end[1] - 2.4 * vy],
        ]
        obj = DetectedObject(4, "plastic", 0.857, -11.46, 9.10, 5.91, 9.27, 5.51, "yolo_v10", "lying", 139.6)
        # 주황 색종이 번짐으로 인해 적색 중심이 넓은 입구 쪽(-14.02, 7.10)에 잡힌 상황
        obs = analyze_cup_observation(
            obj,
            footprint_cm,
            red_marker_xy_cm=(mouth_c[0] - 0.3, mouth_c[1] - 0.5),
            red_ratio=0.0252,
        )
        self.assertTrue(obs.is_cup_like)
        self.assertEqual(obs.posture, "lying")
        self.assertGreater(obs.mouth_width_cm, obs.bottom_width_cm)
        self.assertFalse(obs.mouth_facing_approach)

        strat = select_grasp_strategy(
            obj,
            open_gap_cm=5.82,
            footprint_cm=footprint_cm,
            cup_obs=obs,
            allow_rim_pinch=True,
        )
        self.assertIsNotNone(strat)
        # 2026-12-11 사용자 규칙(lying_cup_orientation): 바닥(빨간 원)이 팔 쪽인 누운 컵은 바닥 끝 감싸기부터 시도한다.
        self.assertIn(strat.grasp_primitive, ("lying_bottom_enclose", "taper_body_enclose"))
        if obs.approach_delta_deg is not None and obs.approach_delta_deg >= 140.0:
            self.assertEqual(strat.grasp_primitive, "lying_bottom_enclose")

    def test_white_plastic_cup_on_unoccupied_orange_sheet_not_filtered(self) -> None:
        import cv2
        import numpy as np
        from dofbot_hybrid.live_detector import LiveRibbonDetector

        det = LiveRibbonDetector()
        bx, by = det.sheets["plastic"]["center_cm"]
        pts_inside = np.array(
            [[bx - 2.2, by - 2.0], [bx + 2.2, by - 2.0], [bx + 2.2, by + 2.5], [bx - 2.2, by + 2.5]],
            dtype=float,
        )
        # 1) 비점유 주황 색종이 위 흰 요플레 컵(고명도·저채도 광택 ~35%, 주황 ~2%, conf=0.857) -> 삭제되면 안 됨
        cup_bgr = np.full((60, 60, 3), 235, dtype=np.uint8)  # 밝은 흰색(V=235, S=0)
        cup_bgr[:2, :20] = (30, 140, 240)  # 약 ~1.1% 주황 색종이 가장자리 노출
        cup_hsv = cv2.cvtColor(cup_bgr, cv2.COLOR_BGR2HSV)
        self.assertFalse(
            det._is_empty_sheet_false_positive(
                cup_hsv, pts_inside, set(), detected_mat="plastic", score=0.857
            )
        )

        # 2) 실제 빈 주황 색종이(주황 ~25%) + 테이프 반사(광택 ~75%)를 타 재질(paper, 0.80)로 오검출 -> 차단
        empty_bgr = np.full((60, 60, 3), 230, dtype=np.uint8)
        empty_bgr[:15, :] = (30, 140, 240)  # 25% 주황
        empty_hsv = cv2.cvtColor(empty_bgr, cv2.COLOR_BGR2HSV)
        self.assertTrue(
            det._is_empty_sheet_false_positive(
                empty_hsv, pts_inside, set(), detected_mat="paper", score=0.80
            )
        )

    def test_latent_modes_never_drop_outside_sheet_and_assist_refines_cup_lying(self) -> None:
        # 2026-12-08 정책 변경: 분류기는 기본 shadow(기록만), 색종이 구역 밖 물체는 어떤 모드에서도 is_bg_fp·is_ood로 버리지 않는다.
        # 누운 컵 자세 보정은 assist + cup_lying 확률 0.70 이상일 때만 한다(이전: 분류기만 붙으면 무조건 차단·보정).
        from types import SimpleNamespace
        import numpy as np
        from dataclasses import replace as dc_replace
        from dofbot_hybrid.latent_classifier import LatentClassification
        from dofbot_hybrid.live_detector import LiveRibbonDetector, _lying_plastic_height_cm

        frame = np.full((972, 1296, 3), 128, dtype=np.uint8)
        cx, cy, half_w, half_l = -6.0, 18.0, 3.3, 3.4  # 세장비 1.03 -> 1차 기하로는 standing(6.2cm), 색종이 구역 밖
        rob = np.array(
            [[cx - half_w, cy - half_l], [cx + half_w, cy - half_l], [cx + half_w, cy + half_l], [cx - half_w, cy + half_l]]
        )

        class _FakeLatent:
            def __init__(self, res: LatentClassification):
                self._res = res
                self.calls = 0

            def classify(self, _crop):
                self.calls += 1
                return self._res

        def _run_with(res_obj: LatentClassification, mode: str = "shadow", cls_id: float = 2.0, conf: float = 0.93):
            fake = _FakeLatent(res_obj)
            det = LiveRibbonDetector(latent_classifier=fake, latent_mode=mode)
            poly_px = det.robot_to_pixel_3d(np.column_stack([rob, np.full(4, 2.25)]))
            x1, y1 = poly_px.min(axis=0) - 3.0
            x2, y2 = poly_px.max(axis=0) + 3.0
            box = SimpleNamespace(cls=np.array([cls_id]), conf=np.array([conf]), xyxy=np.array([[x1, y1, x2, y2]]))
            yolo_res = SimpleNamespace(
                names={0: "paper", 1: "vinyl", 2: "plastic", 3: "other"},
                boxes=[box],
                masks=SimpleNamespace(xy=[poly_px.astype(np.float32)]),
            )
            det._model = SimpleNamespace(predict=lambda *_a, **_k: [yolo_res])
            return det.detect_frame(frame, use_state_judge=False), fake

        with self.assertRaises(ValueError):
            LiveRibbonDetector(latent_mode="always")

        # 1) is_bg_fp=True·is_ood=True여도 색종이 구역 밖 물체는 모든 모드에서 남는다
        bg_res = LatentClassification(
            material="other",
            posture="mound_flat",
            probs_mat={"paper": 0.01, "vinyl": 0.01, "plastic": 0.01, "other": 0.97},
            probs_pos={"mound_flat": 0.9, "standing_cyl": 0.02, "lying_cyl": 0.02, "cup_upright_inv": 0.03, "cup_lying": 0.03},
            energy_target=-1.5,
            knn_sim=0.40,
            mahalanobis=-30.0,
            is_ood=True,
            is_bg_fp=True,
            ood_reason="pred_other(0.97)",
            latency_ms=8.5,
        )
        for mode in ("off", "shadow", "assist"):
            batch_bg, fake_bg = _run_with(bg_res, mode)
            self.assertEqual(len(batch_bg.objects), 1, mode)
            if mode == "off":
                self.assertEqual(fake_bg.calls, 0)
                self.assertEqual(batch_bg.latent_results, {})
            else:
                self.assertIn(batch_bg.objects[0].track_id, batch_bg.latent_results)
                self.assertTrue(any("bg_fp=True" in n for n in batch_bg.latent_notes), mode)

        # 2) cup_lying(0.94): off·shadow는 1차 standing(6.2cm) 그대로(서로 완전히 같음), assist만 lying으로 보정
        cup_lying_res = LatentClassification(
            material="plastic",
            posture="cup_lying",
            probs_mat={"paper": 0.01, "vinyl": 0.01, "plastic": 0.97, "other": 0.01},
            probs_pos={"mound_flat": 0.01, "standing_cyl": 0.01, "lying_cyl": 0.02, "cup_upright_inv": 0.02, "cup_lying": 0.94},
            energy_target=4.2,
            knn_sim=0.92,
            mahalanobis=-5.0,
            is_ood=False,
            is_bg_fp=False,
            ood_reason="id_pass",
            latency_ms=9.1,
        )
        batch_off, _ = _run_with(cup_lying_res, "off")
        batch_shadow, _ = _run_with(cup_lying_res, "shadow")
        self.assertEqual(batch_off.objects, batch_shadow.objects)
        self.assertEqual(batch_off.cup_observations, batch_shadow.cup_observations)
        self.assertEqual(batch_off.footprints_cm, batch_shadow.footprints_cm)
        self.assertEqual((batch_shadow.objects[0].posture, batch_shadow.objects[0].height_cm), ("standing", 6.2))

        batch_cup, _ = _run_with(cup_lying_res, "assist")
        self.assertEqual(len(batch_cup.objects), 1)
        obj = batch_cup.objects[0]
        self.assertEqual(obj.posture, "lying")
        self.assertEqual(obj.height_cm, _lying_plastic_height_cm(6.6))
        self.assertEqual(batch_cup.cup_observations[obj.track_id].posture, "lying")
        self.assertIn(obj.track_id, batch_cup.latent_results)
        self.assertTrue(any("cup_lying" in n for n in batch_cup.latent_notes))

        # 3) assist라도 cup_lying 확률이 0.70 미만이면 보정하지 않는다
        weak = dc_replace(cup_lying_res, probs_pos={**cup_lying_res.probs_pos, "cup_lying": 0.60, "standing_cyl": 0.35})
        batch_weak, _ = _run_with(weak, "assist")
        self.assertEqual(batch_weak.objects[0].posture, "standing")

        # 4) 재질 보정: YOLO other(0.93) + 분류기 vinyl 0.90 → assist만 vinyl. 고신뢰 YOLO plastic은 분류기 paper 0.95여도 유지
        vinyl_res = dc_replace(
            bg_res, material="vinyl", is_bg_fp=False, is_ood=False,
            probs_mat={"paper": 0.03, "vinyl": 0.90, "plastic": 0.02, "other": 0.05},
        )
        b_sh, _ = _run_with(vinyl_res, "shadow", cls_id=3.0)
        b_as, _ = _run_with(vinyl_res, "assist", cls_id=3.0)
        self.assertEqual(b_sh.objects[0].material, "other")
        self.assertEqual(b_as.objects[0].material, "vinyl")
        paper_res = dc_replace(vinyl_res, material="paper", probs_mat={"paper": 0.95, "vinyl": 0.02, "plastic": 0.02, "other": 0.01})
        b_hi, _ = _run_with(paper_res, "assist", cls_id=2.0, conf=0.93)
        self.assertEqual(b_hi.objects[0].material, "plastic")

    def test_detect_sheets_and_update_sheets_respects_size_and_drift(self) -> None:
        import cv2
        import numpy as np
        from dofbot_hybrid.live_detector import LiveRibbonDetector

        det = LiveRibbonDetector()
        frame = np.full((972, 1296, 3), 220, dtype=np.uint8)  # 밝은 회색 배경

        # paper(+1.5, -1.2), vinyl(-1.0, +1.5), plastic(+0.8, +0.9) 5x5cm 색종이 이동 렌더링
        shifts = {"paper": (1.5, -1.2), "vinyl": (-1.0, 1.5), "plastic": (0.8, 0.9)}
        bgr_colors = {"paper": (220, 110, 20), "vinyl": (50, 200, 60), "plastic": (25, 130, 240)}
        expected = {}
        for mat, (dx, dy) in shifts.items():
            bx, by = det.sheets[mat]["center_cm"]
            nx, ny = bx + dx, by + dy
            expected[mat] = (nx, ny)
            rob_sq = np.array(
                [[nx - 2.5, ny - 2.5], [nx + 2.5, ny - 2.5], [nx + 2.5, ny + 2.5], [nx - 2.5, ny + 2.5]],
                dtype=float,
            )
            px_sq = det.robot_to_pixel(rob_sq).astype(np.int32)
            cv2.fillPoly(frame, [px_sq], bgr_colors[mat])

        detected = det.detect_sheets(frame, max_drift_cm=5.0)
        for mat, (ex, ey) in expected.items():
            self.assertTrue(detected[mat]["detected"], f"{mat} 미검출: {detected[mat]}")
            cx, cy = detected[mat]["center_cm"]
            self.assertAlmostEqual(cx, ex, delta=0.4)
            self.assertAlmostEqual(cy, ey, delta=0.4)

        # max_drift_cm=1.0 으로 제한하면 1.92cm 이동한 paper는 거부되고 이전 좌표 유지
        strict = det.detect_sheets(frame, max_drift_cm=1.0)
        self.assertFalse(strict["paper"]["detected"])
        self.assertEqual(strict["paper"]["center_cm"], det.sheets["paper"]["center_cm"])

        # update_sheets 로 detector 내부 좌표 갱신 검증
        det.update_sheets(detected)
        for mat, (ex, ey) in expected.items():
            self.assertAlmostEqual(det.sheets[mat]["center_cm"][0], ex, delta=0.4)
            self.assertAlmostEqual(det.sheets[mat]["center_cm"][1], ey, delta=0.4)


if __name__ == "__main__":
    unittest.main()

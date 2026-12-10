"""대시보드 API, 3D 트윈 엔드포인트, 오프라인 폴백, better-* 정적 규칙 검증 테스트."""

import json
import threading
import unittest
from urllib.request import ProxyHandler, build_opener

from dofbot_hybrid.dashboard.server import STATIC_DIR, create_server

_NO_PROXY = build_opener(ProxyHandler({}))


class TestDashboard(unittest.TestCase):
    def test_status_twin_and_assets_routes(self):
        srv = create_server(
            "127.0.0.1",
            0,
            cam_base_url="http://127.0.0.1:59991",
            robot_base_url="http://127.0.0.1:59992",
            enable_vision=False,
        )
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with _NO_PROXY.open(f"http://127.0.0.1:{port}/api/status", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
            self.assertFalse(data["cameras"]["online"])
            self.assertFalse(data["robot"]["online"])
            self.assertIn("calibration", data)
            self.assertGreaterEqual(len(data["tasks"]), 6)
            self.assertGreaterEqual(len(data["models"]), 4)

            with _NO_PROXY.open(f"http://127.0.0.1:{port}/api/twin/scene", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                scene = json.loads(resp.read().decode("utf-8"))
            self.assertIn("bins", scene)
            self.assertGreaterEqual(len(scene["sim_body"]["meshes"]), 20)
            self.assertIn("rlink1", scene["available_meshes"])
            self.assertTrue(scene["ribbon_overlay"]["ready"])
            self.assertEqual(len(scene["ribbon_overlay"]["sheets"]), 3)

            with _NO_PROXY.open(f"http://127.0.0.1:{port}/api/twin/pose", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                pose = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(pose["ok"])
            self.assertFalse(pose["live"])
            self.assertEqual(len(pose["geometry"]["link_matrices"]), 5)
            self.assertIn("rlink1", pose["geometry"]["gripper_local"])

            with _NO_PROXY.open(f"http://127.0.0.1:{port}/api/twin/vision", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                vis = json.loads(resp.read().decode("utf-8"))
            self.assertFalse(vis["ok"])
            self.assertFalse(vis["live"])
            self.assertEqual(vis["objects"], [])
            self.assertIn("decision", vis)
            self.assertIn("run_state", vis)
            self.assertEqual(vis["reason"], "vision_disabled")

            with _NO_PROXY.open(
                f"http://127.0.0.1:{port}/api/twin/preview?x=-13.13&y=8.34&z=3.5&profile=extended_verified&mode=auto",
                timeout=5.0,
            ) as resp:
                self.assertEqual(resp.status, 200)
                prev = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(prev["path_ok"])
            self.assertEqual(len(prev["servo_deg"]), 6)
            self.assertEqual(len(prev["path_cm"]), 25)

            for path in (
                "/static/vendor/three.module.min.js",
                "/assets/body/body_base_link_green.obj",
                "/assets/gripper/rlink1.STL",
            ):
                with _NO_PROXY.open(f"http://127.0.0.1:{port}{path}", timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertGreater(len(resp.read(64)), 0)

            with _NO_PROXY.open(f"http://127.0.0.1:{port}/", timeout=3.0) as resp:
                html = resp.read().decode("utf-8")
                self.assertIn('lang="ko"', html)
                self.assertIn("skip-link", html)

            with _NO_PROXY.open(f"http://127.0.0.1:{port}/api/twin/vision_mode", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                vm = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(vm["vision_mode"], "task1_yolo")
            # 기본 CLIP 모델은 configs/vision.json siglip2_judge.model을 따른다(2026-12-10 openai_clip으로 변경).
            self.assertEqual(vm["clip_model"], "openai_clip")

            from urllib.request import Request

            req = Request(
                f"http://127.0.0.1:{port}/api/twin/vision_mode",
                data=json.dumps({"vision_mode": "task2_yolo_clip", "clip_model": "openai_clip"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _NO_PROXY.open(req, timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                vm2 = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(vm2["vision_mode"], "task2_yolo_clip")
            self.assertEqual(vm2["proposal_backend"], "yolo_clip")
            self.assertEqual(vm2["clip_model"], "openai_clip")

            with _NO_PROXY.open(f"http://127.0.0.1:{port}/favicon.ico", timeout=3.0) as resp:
                self.assertEqual(resp.status, 204)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_better_skills_static_rules(self):
        styles = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
        tokens = (STATIC_DIR / "tokens.css").read_text(encoding="utf-8")
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

        self.assertNotRegex(styles, r"#[0-9a-fA-F]{3,8}")
        self.assertIn("#1b64da", tokens)
        self.assertNotIn("100vw", styles)
        self.assertIn("tabular-nums", styles)
        self.assertEqual(styles.count("-webkit-font-smoothing"), 1)
        self.assertIn("@media (hover: hover)", styles)
        self.assertIn("--color-img-outline: oklch(0 0 0 / 0.1)", tokens)
        self.assertIn("overscroll-behavior: contain", styles)
        self.assertIn("@media (prefers-reduced-motion: no-preference)", styles)
        self.assertIn("100dvh", styles)
        self.assertIn("overflow: hidden", styles)
        self.assertIn("ribbon-overlay", html)
        self.assertIn("ov-objects", html)
        self.assertIn("live-decision-box", html)
        self.assertIn("live-objects-list", html)
        self.assertIn("viewport", html)
        self.assertIn("ik-form", html)
        self.assertIn('role="tablist"', html)
        self.assertIn('role="tab"', html)
        self.assertIn('role="tabpanel"', html)
        self.assertIn('role="status"', html)

    def test_read_experiment_markdown_blocks_dot_traversal(self) -> None:
        from dofbot_hybrid.dashboard.state_provider import read_experiment_markdown

        self.assertIsNone(read_experiment_markdown(".."))
        self.assertIsNone(read_experiment_markdown("."))
        self.assertIsNone(read_experiment_markdown("../configs"))

    def test_dashboard_projector_and_parity_rules(self) -> None:
        import numpy as np
        from dofbot_hybrid.dashboard.server import PRIMITIVE_KO_LABELS
        from dofbot_hybrid.dashboard.vision_projector import DashboardVisionProjector
        from dofbot_hybrid.kinematics import solve_continuous_pitch
        from dofbot_hybrid.vision_bridge import DetectedObject

        self.assertIn("lying_bottom_enclose", PRIMITIVE_KO_LABELS)
        self.assertIn("side_enclose", PRIMITIVE_KO_LABELS)

        # CLIP 재라벨 시 장축(grasp_yaw_deg + 90°) 기준으로 세운 야쿠르트가 standing(8.4cm) 유지
        other_yakult = DetectedObject(
            track_id=4,
            material="other",
            confidence=0.80,
            x_cm=0.0,
            y_cm=18.0,
            width_cm=4.0,
            length_cm=7.0,
            height_cm=3.0,
            source="yolo",
            posture="lying",
            grasp_yaw_deg=0.0,  # short axis along x -> long axis 90° (radial from 0,0)
        )
        relabeled = DashboardVisionProjector.relabel_detected_object(other_yakult, "plastic")
        self.assertEqual(relabeled.material, "plastic")
        self.assertEqual(relabeled.posture, "standing")
        self.assertGreater(relabeled.height_cm, 6.0)

        # 3D FK 손가락 끝 투영은 경사 접근 시 단순 수평 proj_z 투영과 구분되는 3D 좌표를 생성
        sol = solve_continuous_pitch(0.0, 22.0, 2.0, profile="conservative", j5_deg=110.0, gripper_deg=40.0)
        self.assertIsNotNone(sol)
        jaw_3d = DashboardVisionProjector.jaw_axis_world_cm(
            sol, (0.0, 22.0, DashboardVisionProjector.jaw_yaw_deg(0.0, 22.0, sol.real_deg[4]), 2.0)
        )
        self.assertEqual(jaw_3d.shape, (2, 3))
        self.assertGreater(float(np.linalg.norm(jaw_3d[1] - jaw_3d[0])), 2.5)

        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn('<option value="conservative" selected>', html)

    def test_background_ik_worker_nonblocking_and_jitter_tolerant(self) -> None:
        import time
        from types import SimpleNamespace
        from dofbot_hybrid.dashboard.ik_worker import BackgroundIKWorker
        from dofbot_hybrid.grasp_strategy import GraspTargetSpec
        from dofbot_hybrid.kinematics import solve_continuous_pitch
        from dofbot_hybrid.orchestrator import load_orchestrator_settings
        from dofbot_hybrid.vision_bridge import DetectedObject

        settings = load_orchestrator_settings()
        sol = solve_continuous_pitch(0.0, 18.0, 2.0, profile="conservative", j5_deg=90.0, gripper_deg=40.0)
        self.assertIsNotNone(sol)
        calls: list[int] = []

        def fake_planner(obj, scene, start_q, orch_settings, **_kw):
            calls.append(obj.track_id)
            return SimpleNamespace(
                grasp=sol,
                strategy_primitive="center_enclose",
                grasp_tip_cm=(obj.x_cm, obj.y_cm, float(sol.tip_cm[2])),
                grasp_pad_z_cm=2.0,
                profile="conservative",
            )

        worker = BackgroundIKWorker(auto_start=True, planner_fn=fake_planner)
        try:
            obj = DetectedObject(1, "plastic", 0.95, 0.0, 18.0, 4.0, 4.5, 8.4, "yolo", posture="standing", grasp_yaw_deg=90.0)
            spec = GraspTargetSpec("center_enclose", (0.0, 18.0), 6.8, 3.0, 90.0, (90.0,), 90.0, "test")
            worker.submit([{"obj": obj, "spec": spec, "cup_obs": None}], [obj], settings.park_pose_deg, settings)
            deadline = time.monotonic() + 2.0
            hit = None
            while time.monotonic() < deadline and hit is None:
                hit = worker.lookup(obj, None)
                time.sleep(0.02)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertTrue(hit["ik_ok"])
            self.assertEqual(len(calls), 1)
            # 0.3cm·4° 미세 지터는 동일 캐시 키/스팟으로 즉시 히트해야 한다
            jitter_obj = DetectedObject(2, "plastic", 0.94, 0.25, 18.2, 4.1, 4.4, 8.4, "yolo", posture="standing", grasp_yaw_deg=94.0)
            self.assertIsNotNone(worker.lookup(jitter_obj, None))
            worker.clear()
            self.assertIsNone(worker.lookup(obj, None))
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()

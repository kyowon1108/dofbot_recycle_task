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
            self.assertEqual(vm["clip_model"], "siglip2")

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


if __name__ == "__main__":
    unittest.main()

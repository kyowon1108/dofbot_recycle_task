"""대시보드 손 교시 제어(힘 빼기/넣기·이동 재개·정답 자세 저장) 시험(2026-12-10).

로봇 서버(5560)와 카메라 서버(5558)는 이 시험 안에서 띄우는 http.server 가짜로 대신한다. 실제 Pi·로봇에는 요청하지 않는다.
실행 상태(experiments/live_run_state.json)는 실제 파일 대신 가짜 값으로 바꿔 끼운다.
"""

import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from dofbot_hybrid.dashboard.robot_control import load_pose_label_config, pose_fk, request_block_reason
from dofbot_hybrid.dashboard.server import DashboardHandler, create_server
from dofbot_hybrid.hw_client import TORQUE_ON_STOP_REASON

_NO_PROXY = build_opener(ProxyHandler({}))
POSE = [100.0, 70.0, 25.0, 45.0, 80.0, 40.0]
FAKE_JPEG = b"\xff\xd8FAKE-TOP-FRAME\xff\xd9"


class FakeRobot:
    """Pi 로봇 서버 가짜. new_server=False 면 /torque 가 없는 옛 서버(/state 에 torque_released 없음)."""

    def __init__(self, *, new_server=True):
        self.new_server = new_server
        self.state = {"actual_deg": list(POSE), "busy": False, "stop_reason": None, "supervised": True,
                      "torque_released": False}
        self.requests = []
        robot = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def _reply(self, code, value):
                data = json.dumps(value, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                robot.requests.append(("GET", self.path, None))
                if self.path != "/state":
                    return self._reply(404, {"reason": "없는 경로입니다."})
                state = dict(robot.state)
                if not robot.new_server:
                    state.pop("torque_released", None)
                self._reply(200, state)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                robot.requests.append(("POST", self.path, body))
                self._reply(*robot.handle_post(self.path, body))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def handle_post(self, path, body):
        st = self.state
        if path == "/torque" and self.new_server:
            if body.get("on") is False:
                st.update(torque_released=True, stop_reason="힘 빼기(손 교시)")
                return 200, {"ok": True, "status": "힘 빠짐", "torque_released": True}
            if body.get("confirm") != "힘 넣기":
                return 400, {"ok": False, "reason": 'confirm 에 "힘 넣기" 가 필요합니다.'}
            if not st["torque_released"]:
                return 400, {"ok": False, "reason": "힘이 빠진 상태가 아닙니다."}
            st.update(torque_released=False, stop_reason=TORQUE_ON_STOP_REASON)
            return 200, {"ok": True, "status": "힘 넣음", "torque_released": False, "resume_needed": True,
                         "drift_max_deg": 0.3}
        if path == "/stop":
            st.update(stop_reason="사용자 정지", torque_released=bool(body.get("torque_off")))
            return 200, {"ok": True, "result": "토크 해제 요청"}
        if path == "/resume":
            if st["torque_released"]:
                return 400, {"ok": False, "reason": "힘이 빠진 상태입니다."}
            st.update(stop_reason=None)
            return 200, {"ok": True, "resumed_from": TORQUE_ON_STOP_REASON}
        return 404, {"reason": "없는 경로입니다."}

    def posted(self):
        return [(p, b) for m, p, b in self.requests if m == "POST"]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeCamera:
    def __init__(self):
        self.requests = []
        cam = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_GET(self):
                cam.requests.append(("GET", self.path))
                if self.path != "/cam/ribbon/frame.jpg":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("X-Seq", "42")
                self.send_header("Content-Length", str(len(FAKE_JPEG)))
                self.end_headers()
                self.wfile.write(FAKE_JPEG)

            def do_HEAD(self):
                cam.requests.append(("HEAD", self.path))
                self.send_error(405)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class _DashboardCase(unittest.TestCase):
    new_server = True

    def setUp(self):
        self.robot = FakeRobot(new_server=self.new_server)
        self.addCleanup(self.robot.close)
        self.cam = FakeCamera()
        self.addCleanup(self.cam.close)
        self.run_state = None
        patcher = mock.patch.object(DashboardHandler, "_read_live_run_state", staticmethod(lambda: self.run_state))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.srv = create_server("127.0.0.1", 0, cam_base_url=self.cam.url, robot_base_url=self.robot.url,
                                 enable_vision=False)
        self.srv.pose_label_root = Path(self.tmp.name)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def post(self, path, body, headers=None):
        req = Request(self.base + path, data=json.dumps(body).encode("utf-8"),
                      headers=headers or {"Content-Type": "application/json"}, method="POST")
        try:
            with _NO_PROXY.open(req, timeout=10.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def status_robot(self):
        with _NO_PROXY.open(self.base + "/api/status", timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))["robot"]


class TestTorqueToggle(_DashboardCase):
    def test_off_success(self):
        code, body = self.post("/api/robot/torque", {"on": False})
        self.assertEqual(code, 200, body)
        self.assertTrue(body["ok"])
        self.assertTrue(body["torque_released"])
        self.assertFalse(body["resume_needed"])
        self.assertEqual(self.robot.posted(), [("/torque", {"on": False})])
        robot = self.status_robot()
        self.assertIs(robot["torque_released"], True)
        self.assertFalse(robot["resume_needed"])

    def test_on_success_then_resume(self):
        self.robot.state.update(torque_released=True, stop_reason="힘 빼기(손 교시)")
        code, body = self.post("/api/robot/resume", {"confirm": "재개"})
        self.assertEqual(code, 409)   # 힘을 넣기 전에는 재개하지 않는다
        self.assertIn("힘을 넣은 뒤에만", body["reason"])
        code, body = self.post("/api/robot/torque", {"on": True})
        self.assertEqual(code, 200, body)
        self.assertFalse(body["torque_released"])
        self.assertTrue(body["resume_needed"])
        self.assertEqual(body["drift_max_deg"], 0.3)
        self.assertIn("이동 재개", body["message"])
        self.assertIn(("/torque", {"on": True, "confirm": "힘 넣기"}), self.robot.posted())
        self.assertNotIn("/resume", [p for p, _ in self.robot.posted()])   # 자동 재개하지 않는다
        self.assertTrue(self.status_robot()["resume_needed"])
        code, body = self.post("/api/robot/resume", {"confirm": "재개"})
        self.assertEqual(code, 200, body)
        self.assertEqual(self.robot.posted()[-1], ("/resume", {"confirm": "재개"}))
        self.assertFalse(self.status_robot()["resume_needed"])

    def test_pi_refusal_reason_is_passed_through(self):
        code, body = self.post("/api/robot/torque", {"on": True})   # 힘이 들어가 있는데 넣기
        self.assertEqual(code, 409)
        self.assertEqual(body["reason"], "힘이 빠진 상태가 아닙니다.")
        self.assertEqual(body["robot_status"], 400)

    def test_round_running_or_busy_is_409(self):
        self.run_state = {"phase": "detect", "age_s": 3.0}
        code, body = self.post("/api/robot/torque", {"on": False})
        self.assertEqual(code, 409)
        self.assertIn("실기 판 진행 중", body["reason"])
        code, _ = self.post("/api/robot/resume", {"confirm": "재개"})
        self.assertEqual(code, 409)
        self.assertEqual(self.robot.posted(), [])
        self.run_state = {"phase": "executing", "age_s": 500.0}   # 오래된 진행 단계 = 멈춘 실행기
        self.robot.state["busy"] = True
        code, body = self.post("/api/robot/torque", {"on": False})
        self.assertEqual(code, 409)
        self.assertIn("이동 요청을 처리 중", body["reason"])
        self.assertEqual(self.robot.posted(), [])
        self.robot.state["busy"] = False
        self.run_state = {"phase": "done", "age_s": 1.0}
        code, _ = self.post("/api/robot/torque", {"on": False})
        self.assertEqual(code, 200)

    def test_bad_requests(self):
        code, _ = self.post("/api/robot/torque", {"on": "false"})
        self.assertEqual(code, 400)
        code, body = self.post("/api/robot/torque", {"on": False}, headers={"Content-Type": "text/plain"})
        self.assertEqual(code, 415)
        code, body = self.post("/api/robot/torque", {"on": False},
                               headers={"Content-Type": "application/json", "Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        self.assertEqual(self.robot.posted(), [])

    def test_request_block_reason_remote_clients(self):
        cfg = dict(load_pose_label_config()["robot_control"])
        headers = {"Content-Type": "application/json", "Host": "100.64.0.9:8795"}
        blocked = request_block_reason("100.64.0.2", headers, cfg)
        self.assertEqual(blocked[0], 403)
        cfg["allow_remote_clients"] = True
        self.assertIsNone(request_block_reason("100.64.0.2", headers, cfg))
        self.assertIsNone(request_block_reason("127.0.0.1", {**headers, "Origin": "http://100.64.0.9:8795"}, cfg))


class TestOldServerFallback(_DashboardCase):
    new_server = False

    def test_off_falls_back_to_stop_and_on_is_clear_error(self):
        self.assertIsNone(self.status_robot()["torque_released"])   # 옛 서버: 알 수 없음
        code, body = self.post("/api/robot/torque", {"on": False})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["fallback"], "stop_torque_off")
        self.assertIn("재시작", body["warning"])
        self.assertEqual(self.robot.posted(), [("/torque", {"on": False}), ("/stop", {"torque_off": True})])
        code, body = self.post("/api/robot/torque", {"on": True})
        self.assertEqual(code, 501)
        self.assertIn("지원하지 않습니다", body["reason"])
        self.assertIn("재시작", body["reason"])
        self.assertEqual(self.robot.posted()[-1], ("/torque", {"on": True, "confirm": "힘 넣기"}))


class TestPoseLabel(_DashboardCase):
    def test_none_angle_refuses_and_writes_nothing(self):
        self.robot.state["actual_deg"] = [100.0, None, 25.0, 45.0, 80.0, 40.0]
        code, body = self.post("/api/robot/pose_label", {"note": "x"})
        self.assertEqual(code, 409)
        self.assertFalse(body["saved"])
        self.assertIn("J2", body["reason"])
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])
        self.assertEqual(self.cam.requests, [])

    def test_saved_bundle_contents(self):
        self.robot.state.update(torque_released=True, stop_reason="힘 빼기(손 교시)")
        objects = [{"track_id": 3, "material": "paper", "posture": "lying", "x_cm": 1.0, "y_cm": 20.0}]
        self.srv._vision_cache = {"updated_at": "12:00:00", "vision_mode": "task2_yolo_clip", "objects": objects,
                                  "decision": {"next_track_id": 3}}
        self.srv._vision_ts = time.monotonic()
        code, body = self.post("/api/robot/pose_label", {"note": "누운 종이팩 긴 변 집기", "target": "#3 paper"})
        self.assertEqual(code, 200, body)
        self.assertTrue(body["saved"])
        self.assertEqual(body["warnings"], [])
        dirs = list(Path(self.tmp.name).iterdir())
        self.assertEqual(len(dirs), 1)
        self.assertRegex(dirs[0].name, r"^\d{8}_\d{6}$")
        self.assertEqual(sorted(p.name for p in dirs[0].iterdir()), ["label.json", "top.jpg"])
        self.assertEqual((dirs[0] / "top.jpg").read_bytes(), FAKE_JPEG)
        label = json.loads((dirs[0] / "label.json").read_text(encoding="utf-8"))
        self.assertEqual(label["schema"], "dofbot_grasp_label_v1")
        self.assertEqual(label["note"], "누운 종이팩 긴 변 집기")
        self.assertEqual(label["target"], "#3 paper")
        self.assertEqual(label["servo_deg"], POSE)
        expected_fk = pose_fk(POSE)
        self.assertEqual(label["fk"], json.loads(json.dumps(expected_fk)))
        self.assertGreater(label["fk"]["finger_gap_cm"], 0.0)
        self.assertEqual(len(label["fk"]["tip_cm"]), 3)
        self.assertIs(label["robot"]["torque_released"], True)
        self.assertEqual(label["top_image"]["file"], "top.jpg")
        self.assertEqual(label["top_image"]["bytes"], len(FAKE_JPEG))
        self.assertEqual(label["top_image"]["meta"]["X-Seq"], "42")
        self.assertEqual(label["vision"]["objects"], objects)
        self.assertEqual(label["vision"]["vision_mode"], "task2_yolo_clip")
        self.assertLess(label["vision"]["age_s"], 60.0)
        self.assertEqual(self.cam.requests, [("GET", "/cam/ribbon/frame.jpg")])   # HEAD 없음, GET 한 번
        self.assertEqual(self.robot.posted(), [])   # 저장은 로봇에 명령을 보내지 않는다

    def test_camera_down_still_saves_joints_with_warning(self):
        self.cam.close()
        code, body = self.post("/api/robot/pose_label", {"note": ""})
        self.assertEqual(code, 200, body)
        self.assertEqual(len(body["warnings"]), 2)   # 사진 없음 + 비전 캐시 없음
        saved = Path(self.tmp.name) / Path(body["dir"]).name
        self.assertEqual(sorted(p.name for p in saved.iterdir()), ["label.json"])
        label = json.loads((saved / "label.json").read_text(encoding="utf-8"))
        self.assertIsNone(label["top_image"]["file"])
        self.assertIn("error", label["top_image"])
        self.assertFalse(label["vision"]["available"])


if __name__ == "__main__":
    unittest.main()

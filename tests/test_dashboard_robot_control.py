"""대시보드 손 교시 제어(힘 빼기/넣기·이동 재개·정답 자세 저장) 시험(2026-12-10, 같은 날 독립 검토 반영).

로봇 서버(5560)와 카메라 서버(5558)는 이 시험 안에서 띄우는 http.server 가짜로 대신한다. 실제 Pi·로봇에는 요청하지 않는다.
실행 상태(experiments/live_run_state.json)는 실제 파일 대신 가짜 값으로 바꿔 끼운다.
"""

import json
import os
import re
import signal
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from dofbot_hybrid.dashboard import robot_control
from dofbot_hybrid.dashboard.robot_control import (
    TORQUE_OFF_CONFIRM,
    load_pose_label_config,
    pose_fk,
    request_block_reason,
)
from dofbot_hybrid.dashboard.server import DashboardHandler, create_server
from dofbot_hybrid.dashboard.state_provider import joint_limit_check
from dofbot_hybrid.hw_client import (
    RESUME_CONFIRM,
    TORQUE_ON_STOP_REASON,
    TORQUE_UNSUPPORTED_REASON,
    HardwareClient,
    RobotHTTPError,
)

REPO = Path(__file__).resolve().parents[1]
_NO_PROXY = build_opener(ProxyHandler({}))
POSE = [100.0, 70.0, 25.0, 45.0, 80.0, 40.0]
LIMITS = [[0, 180], [0, 152], [0, 170], [0, 170], [0, 270], [10, 165]]   # pi/LKW_robot_server.py LIMITS
FAKE_JPEG = b"\xff\xd8FAKE-TOP-FRAME\xff\xd9"
OFF = {"on": False, "confirm": TORQUE_OFF_CONFIRM}


class FakeRobot:
    """Pi 로봇 서버 가짜. new_server=False 면 /torque 가 없는 옛 서버(/state 에 torque_released·torque_state 없음).
    torque_reply=(코드, 본문) 을 주면 다음 /torque 한 번은 그 응답을 그대로 돌려준다. stop_ok=False 면 /stop 이 ok:false."""

    def __init__(self, *, new_server=True):
        self.new_server = new_server
        self.state = {"actual_deg": list(POSE), "busy": False, "stop_reason": None, "supervised": True,
                      "torque_released": False, "torque_state": "on", "i2c_fault": False, "limits_deg": LIMITS,
                      "held_deg": None, "hold_watch": None}
        self.torque_reply = None
        self.recovery_reply = None
        self.stop_ok = True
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
                    for key in ("torque_released", "torque_state", "i2c_fault", "limits_deg"):
                        state.pop(key, None)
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
            if self.torque_reply is not None:
                reply, self.torque_reply = self.torque_reply, None
                return reply
            if body.get("on") is False:
                held = None
                if st["held_deg"] is not None:
                    held = {"held_deg": st["held_deg"], "hold_watch": st["hold_watch"]}
                st.update(torque_released=True, torque_state="off", stop_reason="힘 빼기(손 교시)",
                          held_deg=None, hold_watch=None)
                return 200, {"ok": True, "status": "힘 빠짐", "torque_released": True, "torque_state": "off",
                             "hold_released": held}
            if body.get("confirm") != "힘 넣기":
                return 400, {"ok": False, "reason": 'confirm 에 "힘 넣기" 가 필요합니다.'}
            if not st["torque_released"]:
                return 400, {"ok": False, "reason": "힘이 빠진 상태가 아닙니다."}
            st.update(torque_released=False, torque_state="on", stop_reason=TORQUE_ON_STOP_REASON)
            return 200, {"ok": True, "status": "힘 넣음", "torque_released": False, "torque_state": "on",
                         "resume_needed": True, "drift_max_deg": 0.3, "drift_limit_deg": 3.0, "check_after_s": 0.1}
        if path == "/stop":
            if not self.stop_ok:
                return 200, {"ok": False, "result": "I2C 오류 잠금 · 유지 명령 불가"}
            st.update(stop_reason="사용자 정지", torque_released=bool(body.get("torque_off")))
            return 200, {"ok": True, "result": "토크 해제 요청"}
        if path == "/resume":
            if st["torque_released"]:
                return 400, {"ok": False, "reason": "힘이 빠진 상태입니다."}
            st.update(stop_reason=None)
            return 200, {"ok": True, "resumed_from": TORQUE_ON_STOP_REASON}
        if path == "/recover_torque" and self.recovery_reply is not None:
            code, result = self.recovery_reply
            if code == 200 and result.get("ok") is True:
                st.update(stop_reason=None, recovery_needed=False, actual_deg=result["actual_deg"])
            return code, result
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
        self.port = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"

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
    def test_off_requires_confirm(self):
        code, body = self.post("/api/robot/torque", {"on": False})
        self.assertEqual(code, 400)
        self.assertIn(TORQUE_OFF_CONFIRM, body["reason"])
        code, _ = self.post("/api/robot/torque", {"on": False, "confirm": "빼기"})
        self.assertEqual(code, 400)
        self.assertEqual(self.robot.posted(), [])

    def test_off_success(self):
        code, body = self.post("/api/robot/torque", OFF)
        self.assertEqual(code, 200, body)
        self.assertTrue(body["ok"])
        self.assertIs(body["torque_released"], True)
        self.assertEqual(body["torque_state"], "off")
        self.assertFalse(body["resume_needed"])
        self.assertNotIn("hold_released", body)
        self.assertEqual(self.robot.posted(), [("/torque", {"on": False})])   # Pi 에는 확인 문구 없이
        robot = self.status_robot()
        self.assertIs(robot["torque_released"], True)
        self.assertEqual(robot["torque_state"], "off")
        self.assertFalse(robot["resume_needed"])

    def test_off_while_holding_reports_released_watch(self):
        self.robot.state.update(held_deg=31.0, hold_watch={"base_deg": 31.0, "margin_deg": 2.0})
        robot = self.status_robot()
        self.assertEqual(robot["held_deg"], 31.0)
        self.assertEqual(robot["hold_watch"]["base_deg"], 31.0)
        code, body = self.post("/api/robot/torque", OFF)
        self.assertEqual(code, 200, body)
        self.assertEqual(body["hold_released"]["held_deg"], 31.0)
        self.assertIn("쥔 물체 감시를 해제", body["message"])
        self.assertIsNone(self.status_robot()["held_deg"])

    def test_on_success_then_resume(self):
        self.robot.state.update(torque_released=True, torque_state="off", stop_reason="힘 빼기(손 교시)")
        code, body = self.post("/api/robot/resume", {"confirm": "재개"})
        self.assertEqual(code, 409)   # 힘을 넣기 전에는 재개하지 않는다
        self.assertIn("힘을 넣은 뒤에만", body["reason"])
        code, body = self.post("/api/robot/torque", {"on": True})
        self.assertEqual(code, 200, body)
        self.assertIs(body["torque_released"], False)
        self.assertTrue(body["resume_needed"])
        self.assertEqual(body["drift_max_deg"], 0.3)
        self.assertIn("천천히 손을 떼며", body["message"])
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

    def test_outside_hold_response_requires_explicit_recovery_click(self):
        self.robot.state.update(torque_released=True, torque_state="off")
        self.robot.torque_reply = (200, {"ok": True, "torque_released": False, "torque_state": "on",
                                         "recovery_needed": True})
        code, body = self.post("/api/robot/torque", {"on": True})
        self.assertEqual(code, 200, body)
        self.assertTrue(body["recovery_needed"] and body["resume_needed"])
        self.assertEqual([path for path, _ in self.robot.posted()], ["/torque"])

    def test_human_resume_routes_pending_recovery_to_dedicated_endpoint(self):
        self.robot.state.update(recovery_needed=True, stop_reason=TORQUE_ON_STOP_REASON)
        self.robot.recovery_reply = (200, {"ok": True, "recovered_axes": [2], "actual_deg": POSE})
        code, body = self.post("/api/robot/resume", {"confirm": RESUME_CONFIRM})
        self.assertEqual(code, 200, body)
        self.assertFalse(body["recovery_needed"] or body["resume_needed"])
        self.assertEqual(body["robot"]["recovered_axes"], [2])
        self.assertEqual(self.robot.posted(), [("/recover_torque", {"confirm": RESUME_CONFIRM})])

    def test_recovery_refusal_never_retries_or_falls_back_to_resume(self):
        self.robot.state.update(recovery_needed=True, stop_reason=TORQUE_ON_STOP_REASON)
        self.robot.recovery_reply = (409, {"ok": False, "reason": "복귀 경로 거부", "torque_state": "unknown"})
        code, body = self.post("/api/robot/resume", {"confirm": RESUME_CONFIRM})
        self.assertEqual(code, 409, body)
        self.assertEqual(body["reason"], "복귀 경로 거부")
        self.assertEqual(body["robot"]["torque_state"], "unknown")
        self.assertEqual(self.robot.posted(), [("/recover_torque", {"confirm": RESUME_CONFIRM})])

    def test_unsupported_recovery_returns_501_without_resume_fallback(self):
        self.robot.state.update(recovery_needed=True, stop_reason=TORQUE_ON_STOP_REASON)
        code, body = self.post("/api/robot/resume", {"confirm": RESUME_CONFIRM})
        self.assertEqual(code, 501, body)
        self.assertEqual(self.robot.posted(), [("/recover_torque", {"confirm": RESUME_CONFIRM})])

    def test_server_ok_false_is_409_with_reason(self):
        self.robot.torque_reply = (200, {"ok": False, "reason": "가짜 서버 거부 사유", "torque_released": True})
        code, body = self.post("/api/robot/torque", OFF)
        self.assertEqual(code, 409)
        self.assertEqual(body["reason"], "가짜 서버 거부 사유")
        self.assertFalse(body["ok"])

    def test_torque_released_mismatch_is_409(self):
        self.robot.torque_reply = (200, {"ok": True, "torque_released": False, "reason": "힘 빼기(손 교시)"})
        code, body = self.post("/api/robot/torque", OFF)
        self.assertEqual(code, 409)
        self.assertIn("확인하지 않았습니다", body["reason"])
        self.assertIn("힘 빼기(손 교시)", body["reason"])
        self.robot.state.update(torque_released=True, torque_state="off")
        self.robot.torque_reply = (200, {"ok": True})   # torque_released 없음
        code, body = self.post("/api/robot/torque", {"on": True})
        self.assertEqual(code, 409)

    def test_drift_409_reason_and_unknown_state(self):
        reason = "힘 넣은 뒤 0.1초 사이 3° 넘게 움직임: J2 -5.0°. 팔을 받친 채 힘 빼기 → 힘 넣기를 다시 하세요."
        self.robot.state.update(torque_released=True, torque_state="off")
        self.robot.torque_reply = (409, {"ok": False, "reason": reason, "torque_state": "unknown",
                                         "torque_released": False})
        self.robot.state.update(torque_released=False, torque_state="unknown", stop_reason=TORQUE_ON_STOP_REASON)
        code, body = self.post("/api/robot/torque", {"on": True})
        self.assertEqual(code, 409)
        self.assertEqual(body["reason"], reason)
        self.assertEqual(body["robot"]["torque_state"], "unknown")
        robot = self.status_robot()
        self.assertEqual(robot["torque_state"], "unknown")
        self.assertFalse(robot["resume_needed"])   # 정지 사유가 같아도 힘 상태가 on 이 아니면 재개 버튼을 열지 않는다
        code, _ = self.post("/api/robot/resume", {"confirm": "재개"})
        self.assertEqual(code, 409)
        self.assertNotIn("/resume", [p for p, _ in self.robot.posted()])

    def test_i2c_fault_exposed(self):
        self.robot.state.update(torque_state="unknown", i2c_fault=True, stop_reason="I2C 쓰기 실패: 토크 적용 여부 미확인")
        robot = self.status_robot()
        self.assertEqual(robot["torque_state"], "unknown")
        self.assertIs(robot["i2c_fault"], True)

    def test_joint_limits_in_status(self):
        self.robot.state.update(actual_deg=[92.0, 160.0, -15.0, 40.0, 90.0, 35.0], torque_released=True)
        rows = self.status_robot()["joint_limits"]
        self.assertEqual([r["status"] for r in rows], ["in", "above", "below", "in", "in", "in"])
        self.assertEqual(rows[1]["need_deg"], 8.0)
        self.assertEqual(rows[2]["need_deg"], 15.0)

    def test_round_running_or_busy_is_409(self):
        self.run_state = {"phase": "detect", "age_s": 3.0}
        code, body = self.post("/api/robot/torque", OFF)
        self.assertEqual(code, 409)
        self.assertIn("실기 판 진행 중", body["reason"])
        code, _ = self.post("/api/robot/resume", {"confirm": "재개"})
        self.assertEqual(code, 409)
        self.assertEqual(self.robot.posted(), [])
        self.run_state = {"phase": "executing", "age_s": 500.0}   # 오래된 진행 단계 = 멈춘 실행기
        self.robot.state["busy"] = True
        code, body = self.post("/api/robot/torque", OFF)
        self.assertEqual(code, 409)
        self.assertIn("이동 요청을 처리 중", body["reason"])
        self.assertEqual(self.robot.posted(), [])
        self.robot.state["busy"] = False
        self.run_state = {"phase": "done", "age_s": 1.0}
        code, _ = self.post("/api/robot/torque", OFF)
        self.assertEqual(code, 200)

    def test_bad_requests(self):
        code, _ = self.post("/api/robot/torque", {"on": "false"})
        self.assertEqual(code, 400)
        code, _ = self.post("/api/robot/torque", OFF, headers={"Content-Type": "text/plain"})
        self.assertEqual(code, 415)
        code, _ = self.post("/api/robot/torque", OFF,
                            headers={"Content-Type": "application/json", "Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        self.assertEqual(self.robot.posted(), [])

    def test_host_rebinding_rejected(self):
        json_ct = {"Content-Type": "application/json"}
        for host in (f"evil.example:{self.port}", "127.0.0.1", f"127.0.0.1:{self.port + 1}", f"localhost.evil:{self.port}"):
            code, body = self.post("/api/robot/torque", OFF, headers={**json_ct, "Host": host})
            self.assertEqual(code, 403, host)
            self.assertIn("Host", body["reason"])
        for origin in (f"http://evil.example:{self.port}", f"http://127.0.0.1:{self.port + 1}", "null",
                       f"https://localhost:{self.port}"):
            code, _ = self.post("/api/robot/torque", OFF, headers={**json_ct, "Origin": origin})
            self.assertEqual(code, 403, origin)
        self.assertEqual(self.robot.posted(), [])
        code, _ = self.post("/api/robot/torque", OFF, headers={**json_ct, "Host": f"localhost:{self.port}",
                                                               "Origin": f"http://localhost:{self.port}"})
        self.assertEqual(code, 200)
        code, _ = self.post("/api/robot/pose_label", {"note": "x"},
                            headers={**json_ct, "Host": f"[::1]:{self.port}", "Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(code, 200)

    def test_request_block_reason_unit(self):
        cfg = dict(load_pose_label_config()["robot_control"])
        self.assertFalse(cfg["allow_remote_clients"])
        ok_headers = {"Content-Type": "application/json", "Host": "127.0.0.1:8795"}
        self.assertIsNone(request_block_reason("127.0.0.1", ok_headers, cfg, 8795))
        self.assertEqual(request_block_reason("100.64.0.2", ok_headers, cfg, 8795)[0], 403)
        self.assertEqual(request_block_reason("127.0.0.1", {**ok_headers, "Host": "rebind.example:8795"}, cfg, 8795)[0], 403)
        self.assertEqual(request_block_reason("::1", {**ok_headers, "Host": "[::1]:8796"}, cfg, 8795)[0], 403)
        cfg["allow_remote_clients"] = True
        remote = {"Content-Type": "application/json", "Host": "100.64.0.9:8795"}
        self.assertIsNone(request_block_reason("100.64.0.2", remote, cfg, 8795))
        self.assertIsNone(request_block_reason("100.64.0.2", {**remote, "Origin": "http://100.64.0.9:8795"}, cfg, 8795))
        self.assertEqual(request_block_reason("100.64.0.2", {**remote, "Origin": "http://evil.example"}, cfg, 8795)[0], 403)

    def test_confirm_strings_match_ui(self):
        app_js = (REPO / "src/dofbot_hybrid/dashboard/static/app.js").read_text(encoding="utf-8")
        self.assertRegex(app_js, r'postRobot\("/api/robot/torque",[^)]*\{ on: false, confirm: "'
                         + re.escape(TORQUE_OFF_CONFIRM) + r'" \}')
        self.assertIn('postRobot("/api/robot/resume", { confirm: "' + RESUME_CONFIRM + '" })', app_js)


class TestOldServerRefusal(_DashboardCase):
    new_server = False

    def test_old_server_404_is_501_without_stop_fallback(self):
        robot = self.status_robot()
        self.assertIsNone(robot["torque_released"])   # 옛 서버: 알 수 없음 → UI 토글 꺼짐
        self.assertIsNone(robot["torque_state"])
        self.assertIsNone(robot["joint_limits"])
        for stop_ok in (True, False):
            self.robot.stop_ok = stop_ok
            code, body = self.post("/api/robot/torque", OFF)
            self.assertEqual(code, 501)
            self.assertEqual(body["reason"], TORQUE_UNSUPPORTED_REASON)
        code, body = self.post("/api/robot/torque", {"on": True})
        self.assertEqual(code, 501)
        self.assertEqual(body["reason"], TORQUE_UNSUPPORTED_REASON)
        paths = [p for p, _ in self.robot.posted()]
        self.assertEqual(paths, ["/torque", "/torque", "/torque"])   # /stop torque_off 로 대신하지 않는다
        self.assertEqual(self.robot.posted()[-1], ("/torque", {"on": True, "confirm": "힘 넣기"}))

    def test_hw_client_set_torque_raises_for_both(self):
        cli = HardwareClient(robot_base_url=self.robot.url, dry_run=False, timeout_s=5.0)
        for on in (False, True):
            with self.assertRaises(RobotHTTPError) as cm:
                cli.set_torque(on)
            self.assertEqual(cm.exception.code, 404)
            self.assertEqual(cm.exception.detail, TORQUE_UNSUPPORTED_REASON)
        self.assertEqual([p for p, _ in self.robot.posted()], ["/torque", "/torque"])


class TestJointLimitCheck(unittest.TestCase):
    def test_rows(self):
        rows = joint_limit_check([0.0, 152.0, -0.1, 170.1, None, 10.0], LIMITS)
        self.assertEqual([r["status"] for r in rows], ["in", "in", "below", "above", "unread", "in"])
        self.assertEqual(rows[2]["need_deg"], 0.1)
        self.assertEqual(rows[3]["need_deg"], 0.1)
        self.assertIsNone(rows[4]["need_deg"])
        self.assertIsNone(joint_limit_check(None, LIMITS))
        self.assertIsNone(joint_limit_check(POSE, None))
        self.assertIsNone(joint_limit_check(POSE, [[0, 1]] * 5))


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
        self.robot.state.update(torque_released=True, torque_state="off", stop_reason="힘 빼기(손 교시)")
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


class TestPickObject(_DashboardCase):
    """'이 물체 집기': 실행기 프로세스(Popen 모킹)만 띄우고 로봇 서버에는 요청하지 않는다."""

    def setUp(self):
        super().setUp()
        robot_control._PICK.clear()
        self.addCleanup(robot_control._PICK.clear)
        root = mock.patch.object(robot_control, "PACKAGE_ROOT", Path(self.tmp.name))
        root.start()
        self.addCleanup(root.stop)
        self.proc = mock.Mock(pid=4321)
        self.proc.poll.return_value = None   # 실행 중
        popen = mock.patch.object(robot_control.subprocess, "Popen", return_value=self.proc)
        self.popen = popen.start()
        self.addCleanup(popen.stop)

    def test_success_command_and_log(self):
        code, body = self.post("/api/robot/pick", {"x_cm": -1.2, "y_cm": 16.3, "label": "#3 종이"})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["pid"], 4321)
        self.popen.assert_called_once()
        cmd = self.popen.call_args.args[0]
        self.assertIn("--approved", cmd)
        self.assertEqual(cmd[cmd.index("--n-objects") + 1], "1")
        self.assertEqual(cmd[cmd.index("--target-xy") + 1], "-1.2,16.3")
        self.assertIs(self.popen.call_args.kwargs["start_new_session"], True)
        self.assertTrue((Path(self.tmp.name) / body["log"]).is_file())
        self.assertEqual(self.robot.posted(), [])   # 대시보드가 로봇에 직접 요청하지 않는다
        with _NO_PROXY.open(self.base + "/api/status", timeout=10.0) as resp:
            pick = json.loads(resp.read().decode("utf-8"))["pick"]
        self.assertTrue(pick["running"])
        self.assertEqual(pick["pid"], 4321)

    def test_round_running_rejected(self):
        self.run_state = {"phase": "executing", "age_s": 3.0}
        code, body = self.post("/api/robot/pick", {"x_cm": 0.0, "y_cm": 10.0})
        self.assertEqual(code, 409)
        self.assertIn("실기 판 진행 중", body["reason"])
        self.popen.assert_not_called()

    def test_out_of_workspace_and_bad_values_rejected(self):
        # task_spec workspace_arc 중심 (0,4.8) 반경 23 + 여유 3 = 26cm
        code, body = self.post("/api/robot/pick", {"x_cm": 0.0, "y_cm": 31.0})   # 거리 26.2
        self.assertEqual(code, 400)
        self.assertIn("작업 범위 밖", body["reason"])
        code, _ = self.post("/api/robot/pick", {"x_cm": 0.0, "y_cm": 30.5})   # 거리 25.7 → 허용
        self.assertEqual(code, 200)
        robot_control._PICK.clear()
        self.popen.reset_mock()
        for bad in ({"x_cm": "1", "y_cm": 5.0}, {"x_cm": 1.0}, {"x_cm": True, "y_cm": 5.0},
                    {"x_cm": 1.0, "y_cm": 5.0, "label": 7}):
            code, _ = self.post("/api/robot/pick", bad)
            self.assertEqual(code, 400, bad)
        self.popen.assert_not_called()

    def test_duplicate_rejected_until_process_ends(self):
        self.assertEqual(self.post("/api/robot/pick", {"x_cm": 0.0, "y_cm": 10.0})[0], 200)
        code, body = self.post("/api/robot/pick", {"x_cm": 5.0, "y_cm": 10.0})
        self.assertEqual(code, 409)
        self.assertIn("이미 집기를 실행 중", body["reason"])
        self.assertEqual(self.popen.call_count, 1)
        self.proc.poll.return_value = 0   # 종료
        self.assertEqual(self.post("/api/robot/pick", {"x_cm": 5.0, "y_cm": 10.0})[0], 200)
        self.assertEqual(self.popen.call_count, 2)

    def test_non_local_origin_rejected(self):
        code, _ = self.post("/api/robot/pick", {"x_cm": 0.0, "y_cm": 10.0},
                            {"Content-Type": "application/json", "Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        self.popen.assert_not_called()

    def test_stop_sends_sigint_to_process_group(self):
        code, _ = self.post("/api/robot/pick_stop", {})
        self.assertEqual(code, 409)   # 실행 중인 pick 없음
        self.post("/api/robot/pick", {"x_cm": 0.0, "y_cm": 10.0})
        with mock.patch.object(os, "getpgid", return_value=4321), mock.patch.object(os, "killpg") as killpg:
            code, body = self.post("/api/robot/pick_stop", {})
        self.assertEqual(code, 200, body)
        killpg.assert_called_once_with(4321, signal.SIGINT)


if __name__ == "__main__":
    unittest.main()

"""Pi 로봇 서버 사본(pi/LKW_robot_server.py)의 힘 빼기·넣기 /torque 상태 기계 시험(2026-12-10).

- 서버는 모의(driver None) 또는 가짜 I2C 버스를 꽂은 ArmLibI2C 로만 돌린다. Pi·실제 서보에는 접속하지 않는다.
- 서버가 import 하는 LKW_robot·LKW_safety·dofbot.kin 은 읽기 전용 원본(wt/integ2)에서 읽는다(pi/README.md 표).
  바이트코드를 쓰지 않도록 import 동안 sys.dont_write_bytecode 를 켠다.
- 코드는 Pi 규약(Python 3.8 문법)을 지켜야 한다: ast feature_version=(3, 8) 파싱과 3.9+ 런타임 표기 검사를 한다.
"""

import ast
import importlib
import json
import os
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

REPO = Path(__file__).resolve().parents[1]
PI_DIR = REPO / "pi"
# 읽기 전용 원본 저장소(서버 의존성 위치). 다른 위치면 환경변수로 바꾼다.
INTEG2_ROOT = Path(os.environ.get("DOFBOT_INTEG2_ROOT", "/Users/kapr/Projects/University/dofbot/wt/integ2"))
_NO_PROXY = build_opener(ProxyHandler({}))


def _load_server():
    if not (INTEG2_ROOT / "members" / "LKW" / "LKW_robot.py").is_file():
        raise RuntimeError(f"서버 의존성 원본이 없습니다: {INTEG2_ROOT} (DOFBOT_INTEG2_ROOT 로 지정)")
    saved_path, saved_flag = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(INTEG2_ROOT / "members" / "LKW"))
    sys.path.insert(0, str(REPO))
    try:
        server = importlib.import_module("pi.LKW_robot_server")
        armlib = importlib.import_module("pi.LKW_armlib_i2c")
    finally:
        sys.path[:] = saved_path
        sys.dont_write_bytecode = saved_flag
    if Path(server.__file__).resolve().parent != PI_DIR.resolve():
        raise RuntimeError(f"사본이 아닌 서버를 읽었습니다: {server.__file__}")
    return server, armlib


S, A = _load_server()


class FakeBus:
    """ArmLibI2C 에 꽂는 가짜 I2C 버스. 읽기는 angles 를 돌려주고 쓰기는 (레지스터, 바이트) 로 기록한다."""

    def __init__(self, angles, fail_register=None):
        self.angles = list(angles)
        self.writes = []
        self.fail_register = fail_register

    def write_byte_data(self, address, register, value):
        if A.READ_BASE < register <= A.READ_BASE + 6:
            return  # 읽기 요청 프레임은 기록하지 않는다
        if register == self.fail_register:
            raise OSError(121, "Remote I/O error")
        self.writes.append((register, [value]))

    def write_i2c_block_data(self, address, register, data):
        self.writes.append((register, list(data)))

    def read_word_data(self, address, register):
        sid = register - A.READ_BASE
        pos = A._counts(sid, self.angles[sid - 1])
        return ((pos & 0xFF) << 8) | (pos >> 8)


def _decode_goal(data):
    return [A.counts_to_deg(sid, (data[2 * sid - 2] << 8) | data[2 * sid - 1]) for sid in range(1, 7)]


HOLD_POSE = [92.0, 60.0, 30.0, 40.0, 90.0, 35.0]   # 명령 한계 안 (LIMITS)


def _servos(**kw):
    servos = S.Servos(**kw)
    servos.supervised = True   # __main__ 의 --dry-run/--supervised 와 같게
    return servos


class TestTorqueDryRun(unittest.TestCase):
    def test_state_reports_torque_released(self):
        servos = _servos()
        self.assertIs(servos.state()["torque_released"], False)
        servos.torque({"on": False})
        self.assertIs(servos.state()["torque_released"], True)

    def test_off_on_resume_cycle(self):
        servos = _servos()
        off = servos.torque({"on": False})
        self.assertTrue(off["ok"])
        self.assertEqual(off["status"], "힘 빠짐")
        self.assertTrue(servos.torque_released and servos.read_only and servos.stop_event.is_set())
        self.assertEqual(servos.reason, S.TORQUE_OFF_REASON)
        self.assertEqual(servos.torque({"on": False})["status"], "이미 힘 빠짐")
        with self.assertRaisesRegex(ValueError, "힘이 빠진 상태"):
            servos.resume({"confirm": "재개"})
        servos.angles = list(HOLD_POSE)   # 사람이 손으로 팔을 옮긴 자세(모의)
        on = servos.torque({"on": True, "confirm": "힘 넣기"})
        self.assertTrue(on["ok"])
        self.assertTrue(on["resume_needed"])
        self.assertEqual(on["hold_deg"], HOLD_POSE)
        self.assertFalse(servos.torque_released)
        self.assertEqual(servos.angles, HOLD_POSE)
        # 힘을 넣어도 정지(읽기 전용) 상태를 유지한다
        self.assertTrue(servos.read_only and servos.stop_event.is_set())
        self.assertEqual(servos.state()["stop_reason"], S.TORQUE_ON_REASON)
        with self.assertRaisesRegex(ValueError, "읽기 전용 또는 정지"):
            servos.move("/joints", {"target_deg": HOLD_POSE, "ms": 1000})
        res = servos.resume({"confirm": "재개"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["resumed_from"], S.TORQUE_ON_REASON)
        self.assertFalse(servos.read_only)

    def test_on_requires_confirm_and_released_state(self):
        servos = _servos()
        with self.assertRaisesRegex(ValueError, "on 은"):
            servos.torque({"on": 1})
        with self.assertRaisesRegex(ValueError, "confirm"):
            servos.torque({"on": True})
        with self.assertRaisesRegex(ValueError, "힘이 빠진 상태가 아닙니다"):
            servos.torque({"on": True, "confirm": "힘 넣기"})

    def test_on_refuses_outside_limits_and_names_joint(self):
        servos = _servos()
        servos.torque({"on": False})
        servos.angles = [123.1, 89.1, -15.0, 33.1, 172.1, 29.3]   # 12-07 손 교시 '앞 가까이' 자세(J3 음수)
        with self.assertRaisesRegex(ValueError, r"J3 -15\.0°"):
            servos.torque({"on": True, "confirm": "힘 넣기"})
        self.assertTrue(servos.torque_released)
        servos.angles[2] = None
        with self.assertRaisesRegex(ValueError, "읽지 못해.*J3"):
            servos.torque({"on": True, "confirm": "힘 넣기"})

    def test_guards_match_resume(self):
        for attr, value in (("supervised", False), ("motion_authorized", False), ("auto", True), ("once", ([0] * 6, [0] * 6, 1000))):
            servos = _servos()
            setattr(servos, attr, value)
            with self.assertRaisesRegex(ValueError, "감독 모드"):
                servos.torque({"on": False})
            self.assertFalse(servos.torque_released)
        servos = _servos()
        servos.command_lock.acquire()
        try:
            with self.assertRaises(S.MotionBusy):
                servos.torque({"on": False})
        finally:
            servos.command_lock.release()
        self.assertFalse(servos.torque_released)


class TestTorqueFakeBus(unittest.TestCase):
    def setUp(self):
        for name in ("TORQUE_GAP_S", "TORQUE_ON_CHECK_S"):
            patcher = mock.patch.object(S, name, 0.0)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _hardware_servos(self, bus):
        servos = _servos()
        servos.driver = A.ArmLibI2C(S.LIMITS, bus=bus)
        return servos

    def test_off_sends_torque_off_twice(self):
        bus = FakeBus(HOLD_POSE)
        servos = self._hardware_servos(bus)
        servos.torque({"on": False})
        self.assertEqual(bus.writes, [(A.TORQUE, [0])] * S.TORQUE_REPEAT)

    def test_on_writes_current_pose_before_torque_on(self):
        bus = FakeBus(HOLD_POSE)
        servos = self._hardware_servos(bus)
        servos.torque({"on": False})
        bus.writes.clear()
        bus.angles = [100.0, 70.0, 25.0, 45.0, 80.0, 40.0]   # 손으로 옮긴 자세
        out = servos.torque({"on": True, "confirm": "힘 넣기"})
        regs = [reg for reg, _ in bus.writes]
        self.assertEqual(regs, [A.GROUP_TIME, A.GROUP_GOAL] + [A.TORQUE] * S.TORQUE_REPEAT)
        self.assertEqual(bus.writes[0][1], [S.TORQUE_ON_HOLD_MS >> 8, S.TORQUE_ON_HOLD_MS & 0xFF])
        for got, want in zip(_decode_goal(bus.writes[1][1]), bus.angles):
            self.assertAlmostEqual(got, want, delta=0.25)
        self.assertEqual(bus.writes[2:], [(A.TORQUE, [1])] * S.TORQUE_REPEAT)
        self.assertFalse(servos.torque_released)
        self.assertEqual(out["drift_max_deg"], 0.0)
        self.assertEqual(len(out["after_deg"]), 6)

    def test_on_outside_limits_writes_nothing(self):
        bus = FakeBus(HOLD_POSE)
        servos = self._hardware_servos(bus)
        servos.torque({"on": False})
        bus.writes.clear()
        bus.angles[1] = 160.0   # J2 한계 152 밖
        with self.assertRaisesRegex(ValueError, "J2 160.0°"):
            servos.torque({"on": True, "confirm": "힘 넣기"})
        self.assertEqual(bus.writes, [])
        self.assertTrue(servos.torque_released)

    def test_fault_lock_refuses(self):
        bus = FakeBus(HOLD_POSE)
        servos = self._hardware_servos(bus)
        servos.driver.fault = A.BusWriteError(A.GROUP_GOAL, OSError(121, "x"))
        with self.assertRaisesRegex(ValueError, "I2C"):
            servos.torque({"on": False})
        self.assertEqual(bus.writes, [])

    def test_torque_on_write_failure_keeps_released(self):
        bus = FakeBus(HOLD_POSE)
        servos = self._hardware_servos(bus)
        servos.torque({"on": False})
        bus.fail_register = A.TORQUE
        with self.assertRaises(A.BusWriteError):
            servos.torque({"on": True, "confirm": "힘 넣기"})
        self.assertTrue(servos.torque_released)
        self.assertEqual(servos.last_hold, "힘 넣기 여부 미확인")
        with self.assertRaisesRegex(ValueError, "I2C"):
            servos.resume({"confirm": "재개"})


class TestTorqueHTTP(unittest.TestCase):
    def setUp(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
        self.httpd.servos = _servos()
        self.httpd.servos.angles = list(HOLD_POSE)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _post(self, path, body, headers=None):
        req = Request(self.base + path, data=json.dumps(body).encode("utf-8"),
                      headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
        try:
            with _NO_PROXY.open(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def _state(self):
        with _NO_PROXY.open(self.base + "/state", timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_routes(self):
        self.assertIs(self._state()["torque_released"], False)
        code, body = self._post("/torque", {"on": False})
        self.assertEqual((code, body["torque_released"]), (200, True))
        self.assertIs(self._state()["torque_released"], True)
        code, body = self._post("/resume", {"confirm": "재개"})
        self.assertEqual(code, 400)
        self.assertIn("힘이 빠진", body["reason"])
        code, body = self._post("/torque", {"on": True, "confirm": "힘 넣기"})
        self.assertEqual(code, 200)
        self.assertTrue(body["resume_needed"])
        self.assertEqual(self._state()["stop_reason"], S.TORQUE_ON_REASON)
        code, body = self._post("/resume", {"confirm": "재개"})
        self.assertEqual((code, body["ok"]), (200, True))
        code, _ = self._post("/torque", {"on": False}, headers={"Origin": "http://evil.example"})
        self.assertEqual(code, 400)   # 기존 규칙: 브라우저(Origin) 요청은 받지 않는다


_RUNTIME_GENERICS = {"list", "dict", "tuple", "set", "frozenset", "type"}


def _py38_violations(path):
    """ast 3.8 문법 파싱 + 3.9 이상에서만 런타임에 되는 표기(내장 제네릭 첨자, 주석 밖 X | None 은 대상 아님) 탐지."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path), feature_version=(3, 8))
    postponed = "from __future__ import annotations" in src
    annotation_nodes = set()
    for node in ast.walk(tree):
        anns = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            anns = [a.annotation for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs] + [node.returns]
            anns += [node.args.vararg.annotation if node.args.vararg else None,
                     node.args.kwarg.annotation if node.args.kwarg else None]
        elif isinstance(node, ast.AnnAssign):
            anns = [node.annotation]
        for ann in anns:
            if ann is not None:
                annotation_nodes.update(id(n) for n in ast.walk(ann))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Match):
            bad.append(f"{node.lineno}: match 문")
        in_ann = id(node) in annotation_nodes
        if in_ann and postponed:
            continue
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in _RUNTIME_GENERICS:
            bad.append(f"{node.lineno}: 내장 제네릭 {node.value.id}[...]")
        if in_ann and isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            bad.append(f"{node.lineno}: 주석의 X | Y")
        if isinstance(node, ast.Attribute) and node.attr in ("removeprefix", "removesuffix"):
            bad.append(f"{node.lineno}: str.{node.attr}(3.9+)")
    return bad


class TestPython38Syntax(unittest.TestCase):
    def test_pi_files_are_py38_compatible(self):
        for name in ("LKW_robot_server.py", "LKW_armlib_i2c.py"):
            with self.subTest(name=name):
                self.assertEqual(_py38_violations(PI_DIR / name), [])


if __name__ == "__main__":
    unittest.main()

"""Pi 로봇 서버 사본(pi/LKW_robot_server.py)의 힘 빼기·넣기 /torque 상태 기계 시험(2026-12-10, 같은 날 독립 검토 반영).

- 서버는 모의(driver None) 또는 가짜 I2C 버스를 꽂은 ArmLibI2C 로만 돌린다. Pi·실제 서보에는 접속하지 않는다.
- 쓰기 간격(TORQUE_GAP_S)·확인 대기(TORQUE_ON_CHECK_S)는 0으로 바꾸지 않고 실제 시각으로 간격을 검사한다.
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
import time
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from dofbot_hybrid import hw_client as H

REPO = Path(__file__).resolve().parents[1]
PI_DIR = REPO / "pi"
# 읽기 전용 원본 저장소(서버 의존성 위치). 다른 위치면 환경변수로 바꾼다.
INTEG2_ROOT = Path(os.environ.get("DOFBOT_INTEG2_ROOT", "/Users/kapr/Projects/University/dofbot/wt/integ2"))
_NO_PROXY = build_opener(ProxyHandler({}))
GAP_TOL_S = 0.003   # time.sleep·monotonic 해상도 여유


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
GAP = S.TORQUE_GAP_S


class _StopReader(BaseException):
    """읽기 스레드(reader_loop, 무한 반복)를 시험 끝에 멈추는 신호. 드라이버는 OSError 만 잡는다."""


class FakeBus:
    """ArmLibI2C 에 꽂는 가짜 I2C 버스. 모든 버스 호출을 (시각, 종류, 레지스터, 데이터) 로 남긴다.
    종류: R 읽기 요청, W 쓰기 성공, F 쓰기 실패(주입). fail[레지스터]=n 이면 그 레지스터의 n번째 쓰기에서 OSError."""

    def __init__(self, angles):
        self.angles = list(angles)
        self.ops = []
        self.fail = {}
        self.counts = {}
        self.read_fail = False
        self.kill = False
        self.on_write = None

    def _write(self, register, data):
        n = self.counts.get(register, 0) + 1
        self.counts[register] = n
        if self.fail.get(register) == n:
            self.ops.append((time.monotonic(), "F", register, data))
            raise OSError(121, "Remote I/O error")
        self.ops.append((time.monotonic(), "W", register, data))
        if self.on_write is not None:
            self.on_write(register, data, n)

    def write_byte_data(self, address, register, value):
        if A.READ_BASE < register <= A.READ_BASE + 6:   # 관절 읽기 요청
            if self.kill:
                raise _StopReader()
            self.ops.append((time.monotonic(), "R", register, None))
            if self.read_fail:
                raise OSError(121, "Remote I/O error")
            return
        self._write(register, [value])

    def write_i2c_block_data(self, address, register, data):
        self._write(register, list(data))

    def read_word_data(self, address, register):
        sid = register - A.READ_BASE
        pos = A._counts(sid, self.angles[sid - 1])
        return ((pos & 0xFF) << 8) | (pos >> 8)

    def writes(self, since=0):
        return [(reg, data) for _, kind, reg, data in self.ops[since:] if kind == "W"]

    def write_ops(self, since=0):
        return [op for op in self.ops[since:] if op[1] in ("W", "F")]


def _decode_goal(data):
    return [A.counts_to_deg(sid, (data[2 * sid - 2] << 8) | data[2 * sid - 1]) for sid in range(1, 7)]


HOLD_POSE = [92.0, 60.0, 30.0, 40.0, 90.0, 35.0]   # 명령 한계 안 (LIMITS)
MOVED_POSE = [100.0, 70.0, 25.0, 45.0, 80.0, 40.0]   # 손으로 옮긴 자세(한계 안)
RECOVERY_POSE = [176.4, 169.0, 4.3, 10.8, 95.5, 73.5]   # 12-11 대시보드 캡처


def _servos(**kw):
    servos = S.Servos(**kw)
    servos.supervised = True   # __main__ 의 --dry-run/--supervised 와 같게
    return servos


def _hardware_servos(bus):
    servos = _servos()
    servos.driver = A.ArmLibI2C(S.LIMITS, bus=bus)
    return servos


def _start_reader(testcase, servos, bus, hz=100.0):
    def run():
        try:
            servos.reader_loop(hz=hz)
        except _StopReader:
            pass

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    def stop():
        bus.kill = True
        thread.join(2.0)

    testcase.addCleanup(stop)
    return thread


def _serve(testcase, servos):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    httpd.servos = servos
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    testcase.addCleanup(httpd.server_close)
    testcase.addCleanup(httpd.shutdown)
    return f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(base, path, body, headers=None):
    req = Request(base + path, data=json.dumps(body).encode("utf-8"),
                  headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    try:
        with _NO_PROXY.open(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _get_state(base):
    with _NO_PROXY.open(base + "/state", timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TestTorqueDryRun(unittest.TestCase):
    def test_state_reports_torque_fields(self):
        servos = _servos()
        st = servos.state()
        self.assertIs(st["torque_released"], False)
        self.assertEqual(st["torque_state"], "on")
        self.assertIs(st["i2c_fault"], False)
        self.assertEqual(st["limits_deg"], [list(b) for b in S.LIMITS])
        servos.torque({"on": False})
        st = servos.state()
        self.assertIs(st["torque_released"], True)
        self.assertEqual(st["torque_state"], "off")

    def test_off_on_resume_cycle(self):
        servos = _servos()
        off = servos.torque({"on": False})
        self.assertTrue(off["ok"])
        self.assertEqual(off["status"], "힘 빠짐")
        self.assertIsNone(off["hold_released"])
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
        self.assertIs(on["torque_released"], servos.torque_released)   # 고정값이 아니라 잠금 안에서 읽은 값
        self.assertIs(on["torque_released"], False)
        self.assertEqual(on["torque_state"], "on")
        self.assertEqual(on["drift_max_deg"], 0.0)
        self.assertEqual(servos.angles, HOLD_POSE)
        self.assertEqual(servos.torque_on_pose, HOLD_POSE)
        # 힘을 넣어도 정지(읽기 전용) 상태를 유지한다
        self.assertTrue(servos.read_only and servos.stop_event.is_set())
        self.assertEqual(servos.state()["stop_reason"], S.TORQUE_ON_REASON)
        with self.assertRaisesRegex(ValueError, "읽기 전용 또는 정지"):
            servos.move("/joints", {"target_deg": HOLD_POSE, "ms": 1000})
        res = servos.resume({"confirm": "재개"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["resumed_from"], S.TORQUE_ON_REASON)
        self.assertFalse(servos.read_only)
        self.assertIsNone(servos.torque_on_pose)

    def test_resume_refuses_when_pose_moved_since_torque_on(self):
        servos = _servos()
        servos.torque({"on": False})
        servos.angles = list(HOLD_POSE)
        servos.torque({"on": True, "confirm": "힘 넣기"})
        servos.angles[2] += S.TORQUE_ON_DRIFT_MAX_DEG + 1.0   # J3 가 처짐(모의)
        with self.assertRaisesRegex(ValueError, r"J3 \+4\.0°"):
            servos.resume({"confirm": "재개"})
        self.assertTrue(servos.read_only)
        servos.angles[2] = HOLD_POSE[2] + S.TORQUE_ON_DRIFT_MAX_DEG - 0.5
        self.assertTrue(servos.resume({"confirm": "재개"})["ok"])

    def test_off_releases_hold_watch(self):
        servos = _servos()
        servos.set_hold({"base_deg": 30.0, "margin_deg": 2.0})
        self.assertEqual(servos.held_deg, 30.0)
        out = servos.torque({"on": False})
        self.assertEqual(out["hold_released"]["held_deg"], 30.0)
        self.assertEqual(out["hold_released"]["hold_watch"]["base_deg"], 30.0)
        st = servos.state()
        self.assertIsNone(st["held_deg"])
        self.assertIsNone(st["hold_watch"])
        self.assertEqual(st["hold_extra_deg"], S.HOLD_EXTRA_DEFAULT)

    def test_on_requires_confirm_and_released_state(self):
        servos = _servos()
        with self.assertRaisesRegex(ValueError, "on 은"):
            servos.torque({"on": 1})
        with self.assertRaisesRegex(ValueError, "confirm"):
            servos.torque({"on": True})
        with self.assertRaisesRegex(ValueError, "힘이 빠진 상태가 아닙니다"):
            servos.torque({"on": True, "confirm": "힘 넣기"})

    def test_on_refuses_outside_nominal_range_and_names_joint(self):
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

    def test_confirm_strings_match_mac_client(self):
        self.assertEqual(S.TORQUE_ON_CONFIRM, H.TORQUE_ON_CONFIRM)
        self.assertEqual(S.TORQUE_ON_REASON, H.TORQUE_ON_STOP_REASON)
        servos = _servos()
        servos.torque({"on": False})
        servos.angles = list(HOLD_POSE)
        servos.torque({"on": True, "confirm": H.TORQUE_ON_CONFIRM})
        self.assertEqual(servos.state()["stop_reason"], H.TORQUE_ON_STOP_REASON)
        self.assertTrue(servos.resume({"confirm": H.RESUME_CONFIRM})["ok"])   # /resume 확인 문구는 원본 그대로


class TestTorqueFakeBus(unittest.TestCase):
    def assert_gap_before(self, bus, index):
        """bus.ops[index] 쓰기가 바로 앞 버스 호출(읽기·쓰기)에서 TORQUE_GAP_S 이상 떨어졌는지."""
        self.assertGreater(index, 0, "앞선 버스 호출이 없음")
        gap = bus.ops[index][0] - bus.ops[index - 1][0]
        self.assertGreaterEqual(gap, GAP - GAP_TOL_S, f"op {index} {bus.ops[index][1:3]} 간격 {gap * 1000:.1f}ms")

    def test_off_sends_torque_off_twice_with_gaps(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        servos.read_angles()   # 직전 읽기(읽기 스레드 대신)
        start = len(bus.ops)
        servos.torque({"on": False})
        self.assertEqual(bus.writes(start), [(A.TORQUE, [0])] * S.TORQUE_REPEAT)
        for i, op in enumerate(bus.ops):
            if i >= start and op[1] == "W":
                self.assert_gap_before(bus, i)   # 첫 토크 끄기도 마지막 읽기에서 띄운다(검토 지적 7)
        self.assertEqual(servos.torque_state, "off")

    def test_on_writes_pose_twice_then_torque_with_gaps(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        servos.torque({"on": False})
        bus.angles = list(MOVED_POSE)
        start = len(bus.ops)
        out = servos.torque({"on": True, "confirm": "힘 넣기"})
        regs = [reg for reg, _ in bus.writes(start)]
        self.assertEqual(regs, [A.GROUP_TIME, A.GROUP_GOAL] * S.TORQUE_REPEAT + [A.TORQUE] * S.TORQUE_REPEAT)
        for reg, data in bus.writes(start):
            if reg == A.GROUP_TIME:
                self.assertEqual(data, [S.TORQUE_ON_HOLD_MS >> 8, S.TORQUE_ON_HOLD_MS & 0xFF])
            elif reg == A.GROUP_GOAL:
                for got, want in zip(_decode_goal(data), MOVED_POSE):
                    self.assertAlmostEqual(got, want, delta=0.25)
            else:
                self.assertEqual(data, [1])
        for i, op in enumerate(bus.ops):
            if i >= start and op[1] == "W" and op[2] != A.GROUP_GOAL:   # 0x1D 는 0x1E 와 한 묶음(간격 없음)
                self.assert_gap_before(bus, i)
        self.assertTrue(out["ok"])
        self.assertIs(out["torque_released"], False)
        self.assertEqual(out["torque_state"], "on")
        self.assertLessEqual(out["drift_max_deg"], 0.3)
        self.assertEqual(out["check_after_s"], S.TORQUE_ON_CHECK_S)

    def test_reader_thread_does_not_interleave_and_gaps_hold(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        _start_reader(self, servos, bus, hz=100.0)
        time.sleep(0.1)
        for body in ({"on": False}, {"on": True, "confirm": "힘 넣기"}):
            start = len(bus.ops)
            servos.torque(body)
            ops = bus.ops[start:]
            idx = [i for i, op in enumerate(ops) if op[1] == "W"]
            self.assertTrue(idx)
            inside = [op for op in ops[idx[0]:idx[-1] + 1] if op[1] == "R"]
            self.assertEqual(inside, [], f"{body}: 쓰기 사이에 읽기가 끼었다")
            for i in idx:
                if ops[i][2] != A.GROUP_GOAL:
                    self.assert_gap_before(bus, start + i)
        self.assertEqual(servos.torque_state, "on")

    def test_drift_after_torque_on_holds_in_place_and_marks_unknown(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        base = _serve(self, servos)
        self.assertEqual(_post(base, "/torque", {"on": False})[0], 200)
        bus.angles = list(MOVED_POSE)

        on_writes = []

        def sag(register, data, n):   # 두 번째 토크 켬 직후 J2 가 5° 처짐(모의)
            if register == A.TORQUE and data == [1]:
                on_writes.append(n)
                if len(on_writes) == S.TORQUE_REPEAT:
                    bus.angles[1] -= 5.0

        bus.on_write = sag
        start = len(bus.ops)
        code, body = _post(base, "/torque", {"on": True, "confirm": "힘 넣기"})
        self.assertEqual(code, 409)
        self.assertFalse(body["ok"])
        self.assertEqual(body["torque_state"], "unknown")
        self.assertIs(body["torque_released"], False)
        self.assertIn("J2 -5.0°", body["reason"])
        self.assertEqual(body["stop_reason"], S.TORQUE_DRIFT_REASON)
        self.assertEqual(body["result"], "움직인 자리 유지 요청")
        writes = bus.writes(start)
        self.assertEqual([r for r, _ in writes[-2:]], [A.GROUP_TIME, A.GROUP_GOAL])   # 그 자리 유지
        for got, want in zip(_decode_goal(writes[-1][1]), bus.angles):
            self.assertAlmostEqual(got, want, delta=0.25)
        st = _get_state(base)
        self.assertEqual(st["torque_state"], "unknown")
        self.assertTrue(st["read_only"])
        code, body = _post(base, "/resume", {"confirm": "재개"})
        self.assertEqual(code, 400)
        self.assertIn("힘 상태 미확인", body["reason"])
        # 받친 채 다시 빼고 넣으면 회복
        bus.on_write = None
        self.assertEqual(_post(base, "/torque", {"on": False})[0], 200)
        self.assertEqual(_get_state(base)["torque_state"], "off")
        self.assertEqual(_post(base, "/torque", {"on": True, "confirm": "힘 넣기"})[0], 200)
        self.assertEqual(_post(base, "/resume", {"confirm": "재개"})[0], 200)

    def test_resume_refuses_after_sag_on_hardware(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        servos.torque({"on": False})
        servos.torque({"on": True, "confirm": "힘 넣기"})
        bus.angles[2] -= 4.0
        start = len(bus.ops)
        with self.assertRaisesRegex(ValueError, r"J3 -4\.0°"):
            servos.resume({"confirm": "재개"})
        self.assertEqual(bus.write_ops(start), [])
        bus.angles[2] = HOLD_POSE[2]
        self.assertTrue(servos.resume({"confirm": "재개"})["ok"])

    def test_on_outside_nominal_range_writes_nothing(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        servos.torque({"on": False})
        start = len(bus.ops)
        bus.angles[1] = 184.7   # 명령 한계뿐 아니라 제조사 공칭 범위도 벗어남
        with self.assertRaisesRegex(ValueError, "J2 184.7°"):
            servos.torque({"on": True, "confirm": "힘 넣기"})
        self.assertEqual(bus.write_ops(start), [])
        self.assertTrue(servos.torque_released)
        self.assertEqual(servos.torque_state, "off")

    def test_outside_command_limit_holds_exact_wire_counts_without_moving(self):
        bus = FakeBus(RECOVERY_POSE)
        servos = _hardware_servos(bus)
        base = _serve(self, servos)
        self.assertEqual(_post(base, "/torque", {"on": False})[0], 200)
        start = len(bus.ops)
        code, body = _post(base, "/torque", {"on": True, "confirm": "힘 넣기"})
        self.assertEqual(code, 200, body)
        self.assertTrue(body["recovery_needed"])
        payload = [byte for sid, deg in enumerate(RECOVERY_POSE, 1) for byte in A._word(A._counts(sid, deg))]
        writes = bus.writes(start)
        self.assertEqual([data for reg, data in writes if reg == A.GROUP_GOAL], [payload] * S.TORQUE_REPEAT)
        self.assertEqual(writes[-S.TORQUE_REPEAT:], [(A.TORQUE, [1])] * S.TORQUE_REPEAT)
        self.assertEqual(_post(base, "/resume", {"confirm": "재개"})[0], 400)
        self.assertEqual(_post(base, "/joints", {"target_deg": HOLD_POSE, "ms": 1000})[0], 403)
        self.assertEqual(bus.writes(start), writes)
        self.assertTrue(_get_state(base)["read_only"])

    def test_outside_command_limit_unstable_read_never_applies_torque(self):
        bus = FakeBus(RECOVERY_POSE)
        servos = _hardware_servos(bus)
        servos.torque({"on": False})
        original = bus.read_word_data
        scans = 0

        def moving(address, register):
            nonlocal scans
            if register == A.READ_BASE + 1:
                scans += 1
                if scans == 2:
                    bus.angles[1] -= 2
            return original(address, register)

        start = len(bus.ops)
        with patch.object(bus, "read_word_data", side_effect=moving):
            with self.assertRaises(S.TorquePoseError):
                servos.torque({"on": True, "confirm": "힘 넣기"})
        self.assertEqual(bus.write_ops(start), [])
        self.assertTrue(servos.torque_released)

    def test_stale_pose_is_rejected_before_any_write(self):
        bus = FakeBus(RECOVERY_POSE)
        servos = _hardware_servos(bus)
        servos.torque({"on": False})
        read = servos.read_angles

        def stale():
            result = read()
            servos.last_read_at -= S.TORQUE_SCAN_MAX_S
            return result

        start = len(bus.ops)
        with patch.object(servos, "read_angles", side_effect=stale):
            with self.assertRaises(S.TorquePoseError):
                servos.torque({"on": True, "confirm": "힘 넣기"})
        self.assertEqual(bus.write_ops(start), [])

    def prepared(self, pose=RECOVERY_POSE, *, dry_run=False):
        bus = FakeBus(pose)
        servos = _servos(initial=pose) if dry_run else _hardware_servos(bus)
        servos.torque({"on": False})
        servos.torque({"on": True, "confirm": "힘 넣기"})
        return servos, bus

    def test_recovery_only_writes_outside_axis_slowly_and_unlocks_after_arrival(self):
        servos, bus = self.prepared()

        def follow(reg, data, _):
            if reg == A.SINGLE_BASE + 2:
                self.assertTrue(servos.read_only and servos.stop_event.is_set())
                bus.angles[1] = A.counts_to_deg(2, data[0] * 256 + data[1])

        bus.on_write = follow
        start = len(bus.ops)
        base = _serve(self, servos)
        code, body = _post(base, "/recover_torque", {"confirm": "재개"})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["recovered_axes"], [2])
        writes = bus.writes(start)
        self.assertGreater(len(writes), 1)
        previous = 169.0
        for reg, frame in writes:
            self.assertEqual(reg, A.SINGLE_BASE + 2)
            target = A.counts_to_deg(2, frame[0] * 256 + frame[1])
            ms = frame[2] * 256 + frame[3]
            self.assertGreater(previous, target)
            self.assertLessEqual(previous - target, 3.15)   # 0.1° 판독·raw 양자화 여유
            self.assertGreaterEqual(ms, 4 * S.R.MS_PER_DEG * (previous - target - 0.05))
            previous = target
        self.assertLessEqual(body["actual_deg"][1], S.LIMITS[1][1])
        self.assertEqual(bus.angles[:1] + bus.angles[2:], RECOVERY_POSE[:1] + RECOVERY_POSE[2:])
        self.assertFalse(_get_state(base)["read_only"])

    def test_multiple_outside_axes_recover_without_changing_in_limit_axes(self):
        pose = list(RECOVERY_POSE)
        pose[5] = S.LIMITS[5][0] - 2.0   # J6 하한 바깥(2026-12-11 하한 10→5° 이후에도 바깥이 되도록 한계에서 계산)
        servos, _ = self.prepared(pose, dry_run=True)
        result = servos.recover_torque({"confirm": "재개"})
        self.assertEqual(result["recovered_axes"], [2, 6])
        self.assertEqual(result["actual_deg"][2:5], pose[2:5])
        self.assertGreaterEqual(result["actual_deg"][5], S.LIMITS[5][0])

    def test_camera_guard_rejects_recovery_before_motion(self):
        servos, bus = self.prepared()
        tip = S.R.geometry(RECOVERY_POSE)["points_cm"][-1]
        start = len(bus.ops)
        with patch.object(S.SF, "CAM_XY_CM", tuple(tip[:2])), patch.object(S.SF, "CAM_Z_CM", float(tip[2])):
            with self.assertRaisesRegex(ValueError, "카메라"):
                servos.recover_torque({"confirm": "재개"})
        self.assertEqual(bus.writes(start), [])
        self.assertTrue(servos.read_only)

    def test_recovery_stall_sends_no_second_step_and_holds_current_counts(self):
        servos, bus = self.prepared()
        start = len(bus.ops)
        result = servos.recover_torque({"confirm": "재개"})   # 모터가 실제로 따라가지 않는 가짜 버스
        self.assertFalse(result["ok"])
        self.assertEqual(result["torque_state"], "unknown")
        self.assertEqual([r for r, _ in bus.writes(start)], [A.SINGLE_BASE + 2, A.GROUP_TIME, A.GROUP_GOAL])
        self.assertTrue(servos.read_only and servos.stop_event.is_set())
        with self.assertRaisesRegex(ValueError, "힘 상태 미확인"):
            servos.recover_torque({"confirm": "재개"})

    def test_recovery_read_failure_does_not_send_a_guessed_hold(self):
        servos, bus = self.prepared()

        def lose_read(reg, *_):
            if reg == A.SINGLE_BASE + 2:
                bus.read_fail = True

        bus.on_write = lose_read
        start = len(bus.ops)
        result = servos.recover_torque({"confirm": "재개"})
        self.assertFalse(result["ok"])
        self.assertEqual([r for r, _ in bus.writes(start)], [A.SINGLE_BASE + 2])
        self.assertTrue(servos.read_only)

    def test_stop_interrupts_recovery_without_another_motion_step(self):
        servos, bus = self.prepared()
        stops = []

        def interrupt(reg, *_):
            if reg == A.SINGLE_BASE + 2:
                worker = threading.Thread(target=lambda: stops.append(servos.stop()), daemon=True)
                worker.start()
                self.addCleanup(worker.join, 2.0)
                self.assertTrue(servos.torque_cancel.wait(1.0))

        bus.on_write = interrupt
        start = len(bus.ops)
        result = servos.recover_torque({"confirm": "재개"})
        self.assertFalse(result["ok"])
        self.assertTrue(servos.read_only and servos.stop_event.is_set())
        self.doCleanups()
        self.assertTrue(stops[0]["ok"])
        self.assertEqual([r for r, _ in bus.writes(start)], [A.SINGLE_BASE + 2, A.GROUP_TIME, A.GROUP_GOAL])

    def test_fault_lock_refuses(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        servos.driver.fault = A.BusWriteError(A.GROUP_GOAL, OSError(121, "x"))
        with self.assertRaisesRegex(ValueError, "I2C"):
            servos.torque({"on": False})
        self.assertEqual(bus.write_ops(), [])
        self.assertIs(servos.state()["i2c_fault"], True)

    def test_first_torque_off_failure_shows_unknown(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        base = _serve(self, servos)
        bus.fail[A.TORQUE] = 1
        code, body = _post(base, "/torque", {"on": False})
        self.assertEqual(code, 503)
        self.assertEqual(body["applied"], "미확인")
        st = _get_state(base)
        self.assertEqual(st["torque_state"], "unknown")
        self.assertIs(st["i2c_fault"], True)
        self.assertIs(st["torque_released"], False)
        self.assertEqual(st["stop_reason"], "I2C 쓰기 실패: 토크 적용 여부 미확인")
        self.assertEqual(st["stop_result"], "토크 해제 여부 미확인")
        self.assertEqual(len(bus.write_ops()), 1)   # 두 번째 끄기는 보내지 않음
        # 잠긴 뒤에는 /stop 도 버스에 쓰지 않는다
        start = len(bus.ops)
        for stop_body in ({}, {"torque_off": True}):
            _post(base, "/stop", stop_body)
        self.assertEqual(bus.write_ops(start), [])
        self.assertEqual(_post(base, "/resume", {"confirm": "재개"})[0], 400)

    def test_second_torque_on_failure_shows_unknown(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        servos.torque({"on": False})
        bus.fail[A.TORQUE] = bus.counts[A.TORQUE] + 2   # 힘 넣기의 두 번째 0x1A=1
        with self.assertRaises(A.BusWriteError):
            servos.torque({"on": True, "confirm": "힘 넣기"})
        st = servos.state()
        self.assertEqual(st["torque_state"], "unknown")
        self.assertIs(st["i2c_fault"], True)
        self.assertIs(st["torque_released"], True)
        self.assertEqual(st["stop_result"], "힘 넣기 여부 미확인")
        with self.assertRaisesRegex(ValueError, "I2C"):
            servos.resume({"confirm": "재개"})

    def test_goal_write_failure_before_torque_on(self):
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        servos.torque({"on": False})
        start = len(bus.ops)
        bus.fail[A.GROUP_GOAL] = 1
        with self.assertRaises(A.BusWriteError):
            servos.torque({"on": True, "confirm": "힘 넣기"})
        ops = bus.write_ops(start)
        self.assertEqual([(kind, reg) for _, kind, reg, _ in ops], [("W", A.GROUP_TIME), ("F", A.GROUP_GOAL)])
        st = servos.state()
        self.assertEqual(st["torque_state"], "unknown")
        self.assertIs(st["i2c_fault"], True)
        self.assertIs(st["torque_released"], True)
        self.assertEqual(st["stop_reason"], "I2C 쓰기 실패: 힘 넣기 여부 미확인")

    def test_nothing_written_while_released(self):
        """힘이 빠진 동안 /stop·읽기 실패 정지·놓침 감시는 버스에 쓰지 않는다(읽기만)."""
        bus = FakeBus(HOLD_POSE)
        servos = _hardware_servos(bus)
        base = _serve(self, servos)
        self.assertEqual(_post(base, "/torque", {"on": False})[0], 200)
        start = len(bus.ops)
        _start_reader(self, servos, bus, hz=100.0)
        # 놓침 감시: 힘 빠진 뒤 /hold 로 감시를 걸고 J6 가 기준+여유 넘게 닫힘
        self.assertEqual(_post(base, "/hold", {"base_deg": 30.0, "margin_deg": 2.0})[0], 200)
        bus.angles[5] = 40.0
        time.sleep(0.15)
        self.assertIsNotNone(servos.slip)
        # 읽기 실패 정지: 명령 잠금을 쥔 채(이동 중처럼) 읽기를 연속 실패시킨다
        #   읽기 스레드는 8회 연속 실패 + 정지 아님 + (자동 또는 이동 중)일 때 stop() 을 부른다. 힘이 빠진 동안은 이미 정지라
        #   부르지 않는다. 실패 스캔(1회 약 0.1s, 6축×3회)이 8회 넘게 돈 것을 확인하고, stop() 도 직접 불러 본다.
        servos.command_lock.acquire()
        fail_start = len(bus.ops)
        try:
            bus.read_fail = True
            deadline = time.monotonic() + 5.0
            while sum(op[1] == "R" for op in bus.ops[fail_start:]) < 8 * 6 * 3 + 1 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertGreater(sum(op[1] == "R" for op in bus.ops[fail_start:]), 8 * 6 * 3)
            self.assertEqual(servos.reason, S.TORQUE_OFF_REASON)
            out = servos.stop("관절 읽기 연속 실패")
            self.assertTrue(out["ok"])
        finally:
            servos.command_lock.release()
            bus.read_fail = False
        for stop_body in ({}, {"torque_off": True}):
            code, _ = _post(base, "/stop", stop_body)
            self.assertEqual(code, 200)
        self.assertEqual(bus.write_ops(start), [])
        self.assertTrue(any(op[1] == "R" for op in bus.ops[start:]))   # 읽기 스레드는 돌았다
        self.assertTrue(servos.torque_released)


class TestTorqueHTTP(unittest.TestCase):
    def test_routes(self):
        servos = _servos()
        servos.angles = list(HOLD_POSE)
        base = _serve(self, servos)
        st = _get_state(base)
        self.assertIs(st["torque_released"], False)
        self.assertEqual(st["torque_state"], "on")
        code, body = _post(base, "/torque", {"on": False})
        self.assertEqual((code, body["torque_released"], body["torque_state"]), (200, True, "off"))
        self.assertIs(_get_state(base)["torque_released"], True)
        code, body = _post(base, "/resume", {"confirm": "재개"})
        self.assertEqual(code, 400)
        self.assertIn("힘이 빠진", body["reason"])
        code, body = _post(base, "/torque", {"on": True, "confirm": "힘 넣기"})
        self.assertEqual(code, 200)
        self.assertTrue(body["resume_needed"])
        self.assertEqual(_get_state(base)["stop_reason"], S.TORQUE_ON_REASON)
        code, body = _post(base, "/resume", {"confirm": "재개"})
        self.assertEqual((code, body["ok"]), (200, True))
        code, _ = _post(base, "/torque", {"on": False}, headers={"Origin": "http://evil.example"})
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

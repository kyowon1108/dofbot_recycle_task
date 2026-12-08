"""팔·카메라 포트(`arm_ports.py`)와 실기 연결 가드 시험: 승인 없는 실기 생성 거부·HardwareArm 어댑터·HTTP 오류 본문 보존.

원본 `tests/test_orchestrator.py`(2026-12-08 단계 모듈 분리 전)에서 시험 본문을 바꾸지 않고 옮겼다.
공용 장면·모의 세계·녹화기·기반 클래스는 `tests/_orch_helpers.py`. Pi·로봇팔·카메라 미접속(네트워크 시도 시 실패).
실행: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $PY -m pytest -q -p no:cacheprovider tests/test_arm_ports.py   (Mac Python 3.12)
"""

import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:  # pytest --import-mode=importlib처럼 tests 폴더를 경로에 넣지 않는 실행기 대비
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import FLOOR_400, OrchestratorTestBase  # noqa: E402  (src 경로도 여기서 추가)

from dofbot_hybrid.hw_client import HardwareClient, RobotHTTPError  # noqa: E402
from dofbot_hybrid.move_faults import PATH_REJECT  # noqa: E402
from dofbot_hybrid.orchestrator import HardwareArm, MoveAck, build_hardware_orchestrator  # noqa: E402


class TestHardwareGuard(OrchestratorTestBase):

    def test_hardware_builder_requires_explicit_approval(self):
        with self.assertRaises(PermissionError):
            build_hardware_orchestrator(self.tmp / "latest.json")

    def test_hardware_arm_adapter_without_network(self):
        # dry_run 클라이언트: 네트워크 없이 '이동 실패'로 변환
        ack = HardwareArm(HardwareClient(dry_run=True)).move(self.settings.park_pose_deg, 700)
        self.assertFalse(ack.ok)
        self.assertIn("dry_run", ack.reason)

        class FakeClient:
            def __init__(self, state, resp):
                self.state, self.resp = state, resp

            def get_robot_state(self):
                return {"actual_deg": self.state}

            def move_joints(self, servo, ms):
                return self.resp

        arm = HardwareArm(FakeClient([1, 2, 3, 4, 5, 6], {"ok": False, "status": "집게 부정확 도착"}))
        self.assertEqual(arm.read_state(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(arm.move([0] * 6, 700).reason, "집게 부정확 도착")
        self.assertIsNone(HardwareArm(FakeClient([1, None, 3, 4, 5, 6], {"ok": True})).read_state())
        self.assertTrue(HardwareArm(FakeClient([0] * 6, {"ok": True})).move([0] * 6, 700).ok)
        self.assertFalse(HardwareArm(FakeClient([0] * 6, {"ok": "yes"})).move([0] * 6, 700).ok)

    def test_simulated_arm_ok_fault_reports_stopped_gripper(self):
        """모의 팔 `ok` 고장: 성공 응답에 서버 모양 본문(stopped_deg·status)을 붙이고 팔은 그 실측까지 움직인다."""
        from dofbot_hybrid.orchestrator import SimulatedArm

        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=0.0,
                           faults={0: {"ok": True, "stopped_deg": 101.5, "status": "접촉 유지"}})
        goal = list(self.settings.park_pose_deg[:5]) + [120.0]
        ack = arm.move(goal, 500)
        self.assertTrue(ack.ok)
        self.assertEqual(ack.raw["stopped_deg"], 101.5)
        self.assertEqual(ack.raw["status"], "접촉 유지")
        self.assertEqual(ack.raw["actual_deg"][5], 101.5)
        self.assertEqual(arm.read_state()[5], 101.5)
        self.assertEqual(ack.fault().kind, "ok")


class TestHardwareClientErrorBody(unittest.TestCase):

    def test_http_error_keeps_code_and_json_body(self):
        body = {"ok": False, "reason": FLOOR_400}

        def fake_urlopen(req, timeout=None):
            raise HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(json.dumps(body).encode("utf-8")))

        cli = HardwareClient(dry_run=False)
        with mock.patch("dofbot_hybrid.hw_client.urlopen", side_effect=fake_urlopen):
            with self.assertRaises(RuntimeError) as cm:  # 기존 호출자 호환: 여전히 RuntimeError
                cli.move_joints([90, 60, 20, 70, 90, 40], 700)
        err = cm.exception
        self.assertIsInstance(err, RobotHTTPError)
        self.assertEqual(err.code, 400)
        self.assertEqual(err.body, body)
        self.assertEqual(str(err), f"HTTP 400 (http://127.0.0.1:5560/joints): {FLOOR_400}")
        ack = MoveAck.from_exception(err)
        self.assertEqual(ack.http_status, 400)
        self.assertEqual(ack.fault().kind, PATH_REJECT)


if __name__ == "__main__":
    unittest.main()

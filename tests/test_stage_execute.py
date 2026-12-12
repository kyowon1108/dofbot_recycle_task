"""단계 4(실행, `stage_execute.py`) 시험: 단계별 확인(시험 리프트·운반·빈손), 고속 경로 phase·허용 잔차, 이동 실패 처리.

원본 `tests/test_orchestrator.py`(2026-12-08 단계 모듈 분리 전)에서 시험 본문을 바꾸지 않고 옮겼다.
공용 장면·모의 세계·녹화기·기반 클래스는 `tests/_orch_helpers.py`. Pi·로봇팔·카메라 미접속(네트워크 시도 시 실패).
실행: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $PY -m pytest -q -p no:cacheprovider tests/test_stage_execute.py   (Mac Python 3.12)
"""

import io
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:  # pytest --import-mode=importlib처럼 tests 폴더를 경로에 넣지 않는 실행기 대비
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import FAST_SCALE, FLOOR_400, OrchestratorTestBase, SCENE, TIME_SCALE, patch_round_loop  # noqa: E402  (src 경로도 여기서 추가)

from dofbot_hybrid.hw_client import HardwareClient  # noqa: E402
from dofbot_hybrid.kinematics import servo_to_real, solve_continuous_pitch  # noqa: E402
from dofbot_hybrid.move_faults import RECOVERY_LIFT_J2_DEG  # noqa: E402
from dofbot_hybrid.orch_settings import MAX_OBJECT_ATTEMPTS  # noqa: E402
from dofbot_hybrid.orchestrator import HardwareArm, OracleOrchestrator, SimulatedArm, move_ms, plan_pick  # noqa: E402
from dofbot_hybrid.safety import is_spot_visible  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402


class TestStepwiseVerification(OrchestratorTestBase):
    """물체 1개 실행 중 단계별 확인과 고속 경로(`_execute_fast_hw`) phase 경계."""

    def test_test_lift_abort_skips_carry_and_records_failure_mode(self):
        cup_toward = DetectedObject(11, "plastic", 0.95, -5.0, 18.0, 6.0, 7.6, 5.8, "yolo_v10", "lying", -105.0)
        fp_toward = [[-7.2, 14.2], [-1.0, 15.9], [-3.9, 21.6], [-8.1, 20.5]]
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=TIME_SCALE)
        success_fn_calls = []

        def abort_lift(_plan, _j6, _frames):
            return False, "cup_pushed"

        orch = OracleOrchestrator(
            arm,
            lambda: [cup_toward],
            settings=self.settings,
            allow_rim_pinch=True,
            footprint_fn=lambda _o: fp_toward,
            test_lift_check_fn=abort_lift,
            success_fn=lambda p: success_fn_calls.append(p) or True,
        )
        with patch_round_loop(False):
            res = orch.run_round(max_picks=1)
        # 판 종료는 성공 수 기준(2026-12-08): 실패한 1회는 목표에 안 세므로 같은 물체를 1회 더 시도(총 시도 상한 1×MAX_OBJECT_ATTEMPTS)
        self.assertEqual(len(res.picks), MAX_OBJECT_ATTEMPTS)
        p = res.picks[0]
        self.assertTrue(p.motion_ok, p.reason)
        self.assertFalse(p.success)
        self.assertEqual(p.failure_mode, "cup_pushed")
        self.assertEqual(success_fn_calls, [])
        labels = [lbl for lbl, _, _ in p.commands]
        self.assertIn("들기", labels)
        self.assertNotIn("색종이 위 운반", labels)
        self.assertEqual(labels[-1], "대기 자세")

    def test_fk_visibility_gate_distinguishes_park_grasp_and_carry(self):
        cup_xy = (-7.2, 23.0)
        # 대기 자세에서는 목표가 완전히 보임
        self.assertTrue(is_spot_visible(self.settings.park_pose_deg, cup_xy))
        # 손 교시 파지 자세([112.3, 57.4, ...])에서는 팔에 의해 자기가림
        hand_pose = (112.3, 57.4, 16.2, 64.5, 86.0, 65.0)
        self.assertFalse(is_spot_visible(hand_pose, cup_xy))
        # 색종이 위(carry)로 이동하면 다시 비차폐 가시(실제 placement.py와 동일한 J3/J4 비음수 여유 적용)
        from dofbot_hybrid.placement import PLACEMENT_CONSERVATIVE_MIN_J34_DEG

        px, py = self.settings.sheet_centers_cm["plastic"]
        carry_sol = solve_continuous_pitch(
            px, py, 14.0, profile="conservative", gripper_deg=65.0, min_servo_j34_deg=PLACEMENT_CONSERVATIVE_MIN_J34_DEG
        )
        self.assertIsNotNone(carry_sol)
        self.assertTrue(is_spot_visible(carry_sol.servo_deg, cup_xy))

    def test_carry_check_abort_skips_drop_and_records_failure_mode(self):
        cup = DetectedObject(1, "plastic", 0.95, -6.26, 20.22, 6.19, 7.54, 5.79, "yolo_v10", "lying", -140.87)
        fp = [[-4.87, 23.42], [-5.72, 23.47], [-9.41, 20.85], [-10.28, 21.81], [-9.85, 19.74], [-6.38, 15.47], [-6.05, 15.53], [-6.02, 16.7], [-2.65, 19.51], [-2.93, 20.91]]
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=TIME_SCALE)
        success_calls = []

        orch = OracleOrchestrator(
            arm,
            lambda: [cup],
            settings=self.settings,
            allow_rim_pinch=True,
            footprint_fn=lambda _o: fp,
            carry_check_fn=lambda _p, _q, _j6: (False, "empty_close"),
            success_fn=lambda p: success_calls.append(p) or True,
        )
        with patch_round_loop(False):
            res = orch.run_round(max_picks=1)
        self.assertEqual(len(res.picks), MAX_OBJECT_ATTEMPTS)  # 실패는 성공 목표에 안 셈 → 총 시도 상한까지 재시도
        p = res.picks[0]
        self.assertTrue(p.motion_ok, p.reason)
        self.assertFalse(p.success)
        self.assertEqual(p.failure_mode, "empty_close")
        self.assertEqual(success_calls, [])
        labels = [lbl for lbl, _, _ in p.commands]
        self.assertIn("색종이 위 운반", labels)
        self.assertNotIn("놓는 높이 하강", labels)
        self.assertEqual(labels[-1], "대기 자세")

    def test_empty_close_at_110deg_and_universal_carry_check_and_spatial_key(self):
        # 1) close_deg=110°(기존 120° 미만 구간)라도 실제 J6이 끝까지 닫히면 empty_close 조기 차단
        yakult = DetectedObject(1, "plastic", 0.95, 2.6, 14.3, 4.1, 8.9, 3.7, "yolo_v10", "lying", -92.0)

        class EmptyCloseClient:
            def __init__(self, arm_start):
                self.q = list(arm_start)

            def get_robot_state(self):
                return {"actual_deg": list(self.q)}

            def move_joints(self, servo_deg, ms, **kw):
                self.q = list(servo_deg)
                return {"ok": True, "actual_deg": list(servo_deg)}

            def move_gripper(self, target_deg, ms, **kw):
                self.q[5] = float(target_deg)
                return {"ok": True, "stopped_deg": float(target_deg), "actual_deg": list(self.q)}

            def move_stream(self, wps, ms_list, **kw):
                self.q = list(wps[-1])
                return {"ok": True}

        from dofbot_hybrid.hw_client import HardwareClient

        cli = EmptyCloseClient(self.settings.park_pose_deg)
        hw_cli = HardwareClient(dry_run=False)
        hw_cli.get_robot_state = cli.get_robot_state
        hw_cli.move_joints = cli.move_joints
        hw_cli.move_gripper = cli.move_gripper
        hw_cli.move_stream = cli.move_stream
        orch = OracleOrchestrator(
            HardwareArm(hw_cli),
            lambda: [yakult],
            settings=self.settings,
            sleep=lambda _: None,
        )
        with patch_round_loop(False):
            res = orch.run_round(max_picks=1)
        self.assertEqual(len(res.picks), MAX_OBJECT_ATTEMPTS)  # 실패는 성공 목표에 안 셈 → 총 시도 상한까지 재시도
        self.assertEqual(res.picks[0].failure_mode, "empty_close")
        self.assertFalse(res.picks[0].success)

        # 2) 일반 paper 물체에도 carry_check_fn이 작동하여 빈손 운반 시 놓기를 건너뛰는지 검증
        paper = DetectedObject(1, "paper", 0.95, 4.0, 13.0, 5.2, 4.8, 4.5, "yolo_v10")
        orch2 = OracleOrchestrator(
            SimulatedArm(self.settings.park_pose_deg, time_scale=TIME_SCALE),
            lambda: [paper],
            settings=self.settings,
            carry_check_fn=lambda _p, _q, _j6: (False, "empty_close"),
        )
        with patch_round_loop(False):
            res2 = orch2.run_round(max_picks=1)
        self.assertEqual(res2.picks[0].failure_mode, "empty_close")
        self.assertNotIn("놓는 높이 하강", [lbl for lbl, _, _ in res2.picks[0].commands])

        # 3) 프레임마다 track_id가 바뀌어도 unplannable이 같은 물체의 위치 키로 막는지 검증
        wide = replace(paper, width_cm=8.0, length_cm=8.0)
        call_n = {"i": 0}

        def shifting_id_vision():
            call_n["i"] += 1
            return [replace(wide, track_id=call_n["i"])]

        orch3 = OracleOrchestrator(
            SimulatedArm(self.settings.park_pose_deg, time_scale=TIME_SCALE),
            shifting_id_vision,
            settings=self.settings,
        )
        with patch_round_loop(False):
            res3 = orch3.run_round(max_picks=2)
        self.assertEqual(res3.stop_reason, "계획 가능한 대상 없음")

    def test_execute_fast_hw_preserves_distinct_lift_carry_drop_phases_and_tols(self) -> None:
        from dofbot_hybrid.kinematics import fk_frames
        from dofbot_hybrid.orchestrator import _PhaseTicker

        paper = DetectedObject(3, "paper", 0.95, 2.9, 14.0, 4.5, 4.8, 3.4, "yolo_v10", "mound", 0.0)
        plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)

        class FakeFastClient(HardwareClient):
            def __init__(self) -> None:
                super().__init__(dry_run=False)
                self.calls = []

            def get_robot_state(self):
                return {"actual_deg": list(plan.steps[-1].servo_deg)}

            def move_joints(self, servo_deg, ms, **kw):
                self.calls.append(("joints", tuple(round(float(v), 2) for v in servo_deg), dict(kw)))
                act = list(servo_deg)
                if len(act) >= 6 and act[5] > 80.0:
                    act[5] = min(float(act[5]), 108.0)
                return {"ok": True, "actual_deg": act}

            def move_gripper(self, target_deg, ms, **kw):
                self.calls.append(("gripper", float(target_deg), dict(kw)))
                stopped = min(float(target_deg), 108.0) if target_deg > 80.0 else float(target_deg)
                return {"ok": True, "stopped_deg": stopped}

            def move_stream(self, points, ms_list, **kw):
                self.calls.append(("stream", len(points), dict(kw)))
                return {"ok": True}

        cli = FakeFastClient()
        phases_seen = []

        class PhaseSpyRecorder:
            def start(self, *_a, **_k) -> str:
                return "ep_test"

            def set_phase(self, _phase: str) -> None:
                return None

            def record_step(self, *_a, **_k) -> None:
                return None

            def finish(self, **_k) -> str:
                return "/tmp/ep_test"

            def discard(self) -> None:
                return None

        orig_set_target = _PhaseTicker.set_target

        def spy_set_target(ticker_self, phase: str, action) -> None:
            if not phases_seen or phases_seen[-1] != phase:
                phases_seen.append(phase)
            orig_set_target(ticker_self, phase, action)

        orch = OracleOrchestrator(
            HardwareArm(cli),
            lambda: [paper],
            settings=self.settings,
            recorder=PhaseSpyRecorder(),
            sleep=lambda _: None,
        )
        with mock.patch.object(_PhaseTicker, "set_target", spy_set_target):
            res = orch.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res.motion_ok, res.reason)
        self.assertEqual(phases_seen, ["approach", "grasp", "lift", "carry", "drop", "retreat"])

        # lift, carry, drop_descend가 각각 개별 /joints 로 실행되며 tol_deg를 명시해야 함
        joint_calls = [c for c in cli.calls if c[0] == "joints"]
        self.assertGreaterEqual(len(joint_calls), 6)
        self.assertEqual(joint_calls[0][2].get("tol_deg"), 2.0)  # pregrasp coarse tol
        self.assertEqual(joint_calls[1][2].get("tol_deg"), 1.5)  # grasp descend fine tol
        self.assertEqual(joint_calls[-3][2].get("tol_deg"), 2.0)  # lift
        self.assertEqual(joint_calls[-2][2].get("tol_deg"), 2.0)  # carry
        self.assertEqual(joint_calls[-1][2].get("tol_deg"), 1.5)  # drop descend
        self.assertIsNotNone(fk_frames(servo_to_real(joint_calls[-1][1])))

    def test_execute_fast_hw_empty_close_lifts_before_open_and_uses_retreat_phase(self) -> None:
        from dofbot_hybrid.orchestrator import _PhaseTicker

        yakult = DetectedObject(1, "plastic", 0.95, 5.9, 20.12, 4.33, 9.0, 3.95, "yolo_v10", "lying", 65.0)
        plan = plan_pick(yakult, [yakult], self.settings.park_pose_deg, self.settings)

        class EmptyCloseFastClient(HardwareClient):
            def __init__(self) -> None:
                super().__init__(dry_run=False)
                self.calls = []

            def get_robot_state(self):
                return {"actual_deg": list(self.calls[-1][1]) if self.calls and self.calls[-1][0] == "joints" else list(plan.steps[-1].servo_deg)}

            def move_joints(self, servo_deg, ms, **kw):
                act = list(servo_deg)
                # 빈손 끝까지 닫힘 시뮬레이션
                self.calls.append(("joints", list(act), dict(kw)))
                return {"ok": True, "actual_deg": act}

            def move_gripper(self, target_deg, ms, **kw):
                self.calls.append(("gripper", float(target_deg), dict(kw)))
                return {"ok": True, "stopped_deg": float(target_deg)}

            def move_stream(self, points, ms_list, **kw):
                self.calls.append(("stream", len(points), dict(kw)))
                return {"ok": True}

        phases_seen = []

        class PhaseSpyRecorder:
            def start(self, *_a, **_k) -> str:
                return "ep_test"

            def set_phase(self, _phase: str) -> None:
                return None

            def record_step(self, *_a, **_k) -> None:
                return None

            def finish(self, **_k) -> str:
                return "/tmp/ep_test"

            def discard(self) -> None:
                return None

        orig_set_target = _PhaseTicker.set_target

        def spy_set_target(ticker_self, phase: str, action) -> None:
            phases_seen.append(phase)
            orig_set_target(ticker_self, phase, action)

        cli = EmptyCloseFastClient()
        orch = OracleOrchestrator(
            HardwareArm(cli),
            lambda: [yakult],
            settings=self.settings,
            recorder=PhaseSpyRecorder(),
            sleep=lambda _: None,
        )
        with mock.patch.object(_PhaseTicker, "set_target", spy_set_target):
            res = orch.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res.motion_ok, res.reason)
        self.assertEqual(res.failure_mode, "empty_close")
        labels = [cmd[0] for cmd in res.commands]
        self.assertIn("안전 상승", labels)
        self.assertIn("집게 열기", labels)
        self.assertLess(labels.index("안전 상승"), labels.index("집게 열기"))
        self.assertEqual(phases_seen[-1], "retreat")
        self.assertEqual(res.commands[-1][0], "대기 자세")

    def test_execute_fast_hw_carry_check_exception_does_not_abort_crash(self) -> None:
        paper = DetectedObject(3, "paper", 0.95, 2.9, 14.0, 4.5, 4.8, 3.4, "yolo_v10", "mound", 0.0)
        plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)

        class HappyFastClient(HardwareClient):
            def get_robot_state(self):
                return {"actual_deg": list(self.settings.park_pose_deg)}

            def move_joints(self, servo_deg, ms, **kw):
                act = list(servo_deg)
                if len(act) >= 6 and act[5] > 80.0:
                    act[5] = min(float(act[5]), 108.0)
                return {"ok": True, "actual_deg": act}

            def move_gripper(self, target_deg, ms, **kw):
                stopped = min(float(target_deg), 108.0) if target_deg > 80.0 else float(target_deg)
                return {"ok": True, "stopped_deg": stopped}

            def move_stream(self, points, ms_list, **kw):
                return {"ok": True}

        def _boom(*_a, **_k):
            raise RuntimeError("boom")

        orch = OracleOrchestrator(
            HardwareArm(HappyFastClient()),
            lambda: [paper],
            settings=self.settings,
            carry_check_fn=_boom,
            sleep=lambda _: None,
        )
        with self.assertLogs("dofbot_hybrid.orchestrator", level="WARNING") as cm:
            res = orch.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res.motion_ok, res.reason)
        self.assertTrue(any("운반 비차폐 확인 콜백 예외" in msg for msg in cm.output))


class TestMoveFaultHandling(OrchestratorTestBase):
    """이동 실패 분류별 회귀: (가) 연성 도착 계속, (나) 경로 거부 복구·포기 후 재시도, (다) 집게 접촉, (라) 치명 중단. 이 중 포기 후 재시도 판 흐름은 `test_round_runner.py`."""

    _first_plan = None

    def first_plan(self):
        """첫 물체(SCENE[0], 대기 자세 시작) 계획. 결정적이라 클래스에서 한 번만 푼다(시험 시간 단축)."""
        if TestMoveFaultHandling._first_plan is None:
            TestMoveFaultHandling._first_plan = plan_pick(SCENE[0], SCENE, self.settings.park_pose_deg, self.settings)
        return TestMoveFaultHandling._first_plan

    def test_soft_residual_continues_from_actual_pose(self):
        plan = self.first_plan()
        idx = [s.label for s in plan.steps].index("집기 하강")
        offset = (1.4, 0.0, -0.6, 0.0, 0.0, 0.0)  # 잔차 1.4°: 서버 '부정확 도착'(≤3°)
        faults = {idx: {"status": "부정확 도착", "reason": "도착 잔차 1.0° 초과", "offset": offset}}
        orch, arm, _, _ = self.make(faults=faults, recorder=False, time_scale=FAST_SCALE)
        result = orch.run_round(max_picks=1)
        self.assertEqual(result.stop_reason, "목표 1개 성공 완료", result.log)
        pick = result.picks[0]
        self.assertTrue(pick.motion_ok and pick.success, pick.reason)
        self.assertFalse(pick.fatal or pick.abandoned)
        self.assertTrue(any("soft_arrival" in w for w in pick.warnings), pick.warnings)
        self.assertEqual(len(pick.commands), pick.moves_total)  # 복구·재시도 명령 없이 그대로 진행
        # 다음 명령의 속도 규칙(ms)은 계획 목표가 아니라 서버가 알려 준 실측에서 계산
        actual = tuple(g + o for g, o in zip(plan.steps[idx].servo_deg, offset))
        _, next_goal, next_ms = pick.commands[idx + 1]
        self.assertEqual(next_ms, move_ms(actual, next_goal, self.settings))

    def test_path_reject_400_recovers_by_lift_and_retry(self):
        plan = self.first_plan()
        idx = next(i for i, s in enumerate(plan.steps) if s.phase == "grasp")
        faults = {idx: {"http": 400, "reason": FLOOR_400}}
        orch, arm, _, _ = self.make(faults=faults, recorder=False, time_scale=FAST_SCALE)
        result = orch.run_round(max_picks=1)
        pick = result.picks[0]
        self.assertTrue(pick.motion_ok and pick.success, pick.reason)
        self.assertFalse(pick.abandoned or pick.fatal)
        labels = [c[0] for c in pick.commands]
        g_label = plan.steps[idx].label
        self.assertEqual(labels[idx:idx + 3], [g_label, f"{g_label} 복구 상승", f"{g_label} 재시도"])
        prev_goal = plan.steps[idx - 1].servo_deg  # 거부된 명령은 보내지지 않았으므로 실측 = 직전 목표
        lift = pick.commands[idx + 1][1]
        self.assertAlmostEqual(lift[1], prev_goal[1] + RECOVERY_LIFT_J2_DEG, places=6)
        self.assertEqual(tuple(lift[:1]) + tuple(lift[2:]), tuple(prev_goal[:1]) + tuple(prev_goal[2:]))
        self.assertEqual(pick.commands[idx + 2][1], plan.steps[idx].servo_deg)  # 같은 닫기 목표를 들어 올린 자세에서 재시도
        self.assertTrue(any("path_reject" in w for w in pick.warnings), pick.warnings)

    def test_gripper_contact_short_close_is_normal_grasp(self):
        plan = self.first_plan()
        idx = max(i for i, s in enumerate(plan.steps) if s.phase == "grasp")
        stopped = round(plan.close_deg - 20.0, 2)  # 물체에 막혀 20° 덜 닫힘
        # 서버 사실(LKW_robot_server.py 1535~1544행): 물체에 막혀 덜 닫힌 정상 파지는 ok=True '접촉 정체'(또는 '접촉 유지')다.
        # 예전 모의 응답의 '집게 부정확 도착'은 서버가 열림 실패에서만 내는 상태라 고쳤다(독립 검토 #1).
        faults = {idx: {"ok": True, "status": "접촉 정체", "stopped_deg": stopped, "offset": (0, 0, 0, 0, 0, -20.0)}}
        orch, arm, _, _ = self.make(faults=faults, recorder=False, time_scale=FAST_SCALE)
        result = orch.run_round(max_picks=1)
        pick = result.picks[0]
        self.assertTrue(pick.motion_ok and pick.success, pick.reason)
        self.assertEqual(pick.failure_mode, "")
        self.assertEqual(len(pick.commands), pick.moves_total)
        self.assertEqual(pick.warnings, [])  # 서버가 ok=True로 주는 접촉은 경고 대상이 아니다(정상 파지)

    def test_fatal_hard_residual_stops_round(self):
        plan = self.first_plan()
        idx = [s.label for s in plan.steps].index("들기")
        faults = {idx: {"status": "잔차 초과", "reason": "도착 잔차 12.5°", "residual_max_deg": 12.5,
                        "offset": (0, -12.5, 0, 0, 0, 0)}}
        orch, arm, _, _ = self.make(faults=faults, recorder=False, time_scale=FAST_SCALE)
        result = orch.run_round()
        self.assertEqual(len(result.picks), 1)
        self.assertTrue(result.picks[0].fatal)
        self.assertEqual(len(arm.commands), idx + 1)  # 치명 뒤 추가 명령 없음(복귀도 하지 않음)
        self.assertIn("충돌·끼임 의심", result.stop_reason)

    def test_fast_hw_path_400_over_http_recovers(self):
        """실기 경로(HardwareArm + /joints·/gripper·/stream) 끝까지: 서버 400 본문이 RobotHTTPError로 보존돼 복구된다."""
        paper = SCENE[0]
        plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)
        first_grasp = next(s for s in plan.steps if s.phase == "grasp").servo_deg
        q = list(self.settings.park_pose_deg)
        sent = []

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_server(req, timeout=None):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/state"):
                return Resp(json.dumps({"actual_deg": q}).encode())
            body = json.loads(req.data)
            path = url.rsplit("/", 1)[-1]
            sent.append((path, body.get("target_deg")))
            if path == "joints" and body["target_deg"] == list(first_grasp) and sum(p == "joints" and t == list(first_grasp) for p, t in sent) == 1:
                raise HTTPError(url, 400, "Bad Request", {}, io.BytesIO(json.dumps({"ok": False, "reason": FLOOR_400}).encode()))
            if path == "stream":  # 서버 기본값 stream_chain=false → 400, 실행기는 한 점씩 잇는다
                stream_off = {"ok": False, "reason": "경유점 연쇄(/stream) 꺼짐: config/lkw_server_speed.json stream_chain"}
                raise HTTPError(url, 400, "Bad Request", {}, io.BytesIO(json.dumps(stream_off).encode()))
            if path == "joints":
                q[:] = body["target_deg"]
            elif path == "gripper":
                q[5] = body["target_deg"]
            elif path == "stream":
                q[:] = body["waypoints"][-1]
            return Resp(json.dumps({"ok": True, "status": "도착", "actual_deg": q, "stopped_deg": q[5]}).encode())

        orch = OracleOrchestrator(HardwareArm(HardwareClient(dry_run=False)), lambda: [paper],
                                  settings=self.settings, sleep=lambda _: None)
        with mock.patch("dofbot_hybrid.hw_client.urlopen", side_effect=fake_server):
            res = orch.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res.motion_ok and res.success, res.reason)
        labels = [c[0] for c in res.commands]
        self.assertTrue(any(lbl.endswith("복구 상승") for lbl in labels), labels)
        self.assertTrue(any(lbl.endswith("재시도") for lbl in labels), labels)
        self.assertTrue(any("path_reject" in w and "HTTP 400" in w for w in res.warnings), res.warnings)
        self.assertEqual(labels[-2:], ["수직 후퇴", "대기 자세"])  # /stream 거부 → /joints 한 점씩
        self.assertEqual([p for p, _ in sent[-2:]], ["joints", "joints"])
        self.assertEqual(q, list(self.settings.park_pose_deg))


# 빈손 재파지 시험용 누운 야쿠르트(center_enclose, 닫기 >= EMPTY_CLOSE_MIN_CMD_DEG → 빈손 판정 대상)
LYING_YAKULT = DetectedObject(1, "plastic", 0.95, 5.9, 20.12, 4.33, 9.0, 3.95, "yolo_v10", "lying", 65.0)


class _CloseFastClient(HardwareClient):
    """고속 경로 가짜 서버: 닫기 명령(J6 < 100 → >= 100)마다 `close_results` 순서대로 멈춤각을 정한다.
    값이 None이면 목표까지 닫힘(빈손), 숫자면 목표 - 그 값에서 멈춤(물체 접촉)."""

    def __init__(self, start, close_results, *, fail_reread=False):
        super().__init__(dry_run=False)
        self.q = list(start)
        self.close_results = list(close_results)
        self.closes = 0
        self.fail_reread = fail_reread
        self.calls = []

    def _closing(self, target):
        if float(target) >= 100.0 and self.q[5] < 100.0:
            short = self.close_results[min(self.closes, len(self.close_results) - 1)]
            self.closes += 1
            return float(target) - (short or 0.0)
        return None

    def get_robot_state(self):
        if self.fail_reread and self.closes:
            raise OSError("상태 읽기 실패(시험)")
        return {"actual_deg": list(self.q)}

    def move_joints(self, servo_deg, ms, **kw):
        act = [float(v) for v in servo_deg]
        stop = self._closing(act[5])
        if stop is not None:
            act[5] = stop
        self.q = act
        self.calls.append(("joints", tuple(act), dict(kw)))
        return {"ok": True, "actual_deg": list(act)}

    def move_gripper(self, target_deg, ms, **kw):
        stop = self._closing(target_deg)
        self.q[5] = float(target_deg) if stop is None else stop
        self.calls.append(("gripper", self.q[5], dict(kw)))
        return {"ok": True, "stopped_deg": self.q[5], "actual_deg": list(self.q)}

    def move_stream(self, points, ms_list, **kw):
        self.q = [float(v) for v in points[-1]]
        self.calls.append(("stream", len(points), dict(kw)))
        return {"ok": True}


class _PhaseSpyRecorder:
    def __init__(self):
        self.finished = []

    def start(self, *_a, **_k) -> str:
        return "ep_test"

    def set_phase(self, _phase: str) -> None:
        return None

    def record_step(self, *_a, **_k) -> None:
        return None

    def finish(self, **k) -> str:
        self.finished.append(("finish", k))
        return "/tmp/ep_test"

    def discard(self) -> None:
        self.finished.append(("discard", {}))


class TestPlanExecFixes(OrchestratorTestBase):
    """빈손 즉시 재파지(두 경로)·검사 콜백·재판독 예외 보호·모르는 실패 1회 복구·이동 재전송 금지·예상 밖 예외 마무리."""

    _yakult_plan = None

    def yakult_plan(self):
        if TestPlanExecFixes._yakult_plan is None:
            TestPlanExecFixes._yakult_plan = plan_pick(LYING_YAKULT, [LYING_YAKULT], self.settings.park_pose_deg, self.settings)
        return TestPlanExecFixes._yakult_plan

    def _run_fast(self, close_results, *, settings=None, fail_reread=False):
        from dofbot_hybrid.orchestrator import _PhaseTicker

        plan = self.yakult_plan()
        phases = []
        orig = _PhaseTicker.set_target

        def spy(ticker_self, phase, action):
            if not phases or phases[-1] != phase:
                phases.append(phase)
            orig(ticker_self, phase, action)

        cli = _CloseFastClient(self.settings.park_pose_deg, close_results, fail_reread=fail_reread)
        orch = OracleOrchestrator(HardwareArm(cli), lambda: [LYING_YAKULT], settings=settings or self.settings,
                                  recorder=_PhaseSpyRecorder(), sleep=lambda _: None)
        with mock.patch.object(_PhaseTicker, "set_target", spy):
            res = orch.execute(plan, self.settings.park_pose_deg)
        return plan, res, cli, orch, phases

    def test_fast_empty_close_regrasps_in_place_within_grasp_phase(self):
        plan, res, cli, orch, phases = self._run_fast([None, 10.0])
        self.assertTrue(res.motion_ok, res.reason)
        self.assertEqual(res.failure_mode, "")
        self.assertTrue(res.success)
        self.assertEqual(res.regrasps, 1)
        self.assertEqual(cli.closes, 2)
        self.assertEqual(phases, ["approach", "grasp", "lift", "carry", "drop", "retreat"])  # 6단계 순서 유지
        labels = [c[0] for c in res.commands]
        i_up, i_open, i_down = labels.index("재파지 상승"), labels.index("재파지 열기"), labels.index("재파지 하강")
        self.assertLess(labels.index("집게 닫기"), i_up)
        self.assertLess(i_up, i_open)
        self.assertLess(i_open, i_down)
        self.assertEqual(labels.count("집게 닫기"), 2)
        self.assertNotIn("안전 상승", labels)
        self.assertIsNot(res.plan, plan)
        self.assertEqual(res.plan.regrasp_variant, "next_j5")
        n_regrasp = sum(1 for s in res.plan.steps if s.phase == "grasp")
        self.assertEqual(res.moves_total, len(plan.steps) + n_regrasp)
        # 들기 이후는 재파지 계획의 경로
        lift_cmd = next(c for c in res.commands if c[0] == "들기")
        lift_plan = next(s for s in res.plan.steps if s.phase == "lift")
        self.assertEqual(tuple(lift_cmd[1][:5]), tuple(lift_plan.servo_deg[:5]))
        notes = [m for m in orch.log if m.startswith("재파지 1/1")]
        self.assertTrue(notes and "추정 소요" in notes[0], orch.log)

    def test_fast_regrasp_still_empty_then_existing_empty_close(self):
        _plan, res, cli, _orch, phases = self._run_fast([None, None])
        self.assertTrue(res.motion_ok, res.reason)
        self.assertEqual(res.failure_mode, "empty_close")
        self.assertEqual(res.regrasps, 1)
        self.assertEqual(cli.closes, 2)
        labels = [c[0] for c in res.commands]
        self.assertLess(labels.index("재파지 하강"), labels.index("안전 상승"))
        self.assertLess(labels.index("안전 상승"), len(labels) - 1 - labels[::-1].index("집게 열기"))
        self.assertEqual(labels[-1], "대기 자세")
        self.assertEqual(phases[-1], "retreat")

    def test_regrasp_skipped_without_passing_variant_or_time_budget(self):
        st_far = replace(self.settings, regrasp_variants=({"name": "far", "advance_cm": 40.0},))
        _plan, res, cli, orch, _ = self._run_fast([None, 10.0], settings=st_far)
        self.assertEqual(res.failure_mode, "empty_close")
        self.assertEqual(res.regrasps, 0)
        self.assertEqual(cli.closes, 1)
        self.assertTrue(any("생략(통과하는 변형 없음" in m and "재파지(far)" in m for m in orch.log), orch.log)

        st_budget = replace(self.settings, regrasp_object_time_budget_s=0.5)
        _plan, res2, cli2, orch2, _ = self._run_fast([None, 10.0], settings=st_budget)
        self.assertEqual(res2.failure_mode, "empty_close")
        self.assertEqual(res2.regrasps, 0)
        self.assertTrue(any("예산 초과" in m for m in orch2.log), orch2.log)

    def test_fast_empty_reread_exception_is_guarded(self):
        _plan, res, _cli, _orch, _ = self._run_fast([5.0], fail_reread=True)
        self.assertTrue(res.motion_ok, res.reason)
        self.assertEqual(res.failure_mode, "")
        self.assertTrue(any("빈손 재판독 예외" in w for w in res.warnings), res.warnings)

    def test_sequential_empty_close_regrasp_with_stopped_deg(self):
        plan = self.yakult_plan()
        state = {"j6": float(self.settings.park_pose_deg[5]), "closes": 0}

        def fault_fn(_idx, goal):
            prev_j6, state["j6"] = state["j6"], float(goal[5])
            if goal[5] >= 100.0 and prev_j6 < 100.0:
                state["closes"] += 1
                stop = float(goal[5]) if state["closes"] == 1 else float(goal[5]) - 10.0
                state["j6"] = stop
                return {"ok": True, "stopped_deg": stop}
            return None

        orch, _arm, _rec, _world = self.make(faults=fault_fn, recorder=False, time_scale=FAST_SCALE)
        orch.success_fn = None
        res = orch.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res.motion_ok, res.reason)
        self.assertEqual(res.failure_mode, "")
        self.assertEqual(res.regrasps, 1)
        self.assertEqual(state["closes"], 2)
        labels = [c[0] for c in res.commands]
        for lbl in ("재파지 상승", "재파지 열기", "재파지 하강"):
            self.assertIn(lbl, labels)
        self.assertEqual(labels[-1], "대기 자세")

    def test_sequential_check_callback_exceptions_warn_and_episode_finishes(self):
        def _boom(*_a, **_k):
            raise RuntimeError("boom")

        plan = replace(self.yakult_plan(), requires_test_lift=True)  # 시험 리프트 검사를 거는 계획(컵 림·테이퍼 파지와 같은 표시)
        rec = _PhaseSpyRecorder()
        orch = OracleOrchestrator(SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE), lambda: [LYING_YAKULT],
                                  settings=self.settings, recorder=rec, test_lift_check_fn=_boom)
        with self.assertLogs("dofbot_hybrid.orchestrator", level="WARNING") as cm:
            res = orch.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res.motion_ok, res.reason)
        self.assertTrue(any("시험 리프트 콜백 예외" in m for m in cm.output))
        self.assertEqual(len(rec.finished), 1)

        paper_plan = plan_pick(SCENE[0], SCENE, self.settings.park_pose_deg, self.settings)
        rec2 = _PhaseSpyRecorder()
        orch2 = OracleOrchestrator(SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE), lambda: list(SCENE),
                                   settings=self.settings, recorder=rec2, carry_check_fn=_boom)
        with self.assertLogs("dofbot_hybrid.orchestrator", level="WARNING") as cm2:
            res2 = orch2.execute(paper_plan, self.settings.park_pose_deg)
        self.assertTrue(res2.motion_ok, res2.reason)
        self.assertIn("놓는 높이 하강", [c[0] for c in res2.commands])
        self.assertTrue(any("운반 비차폐 확인 콜백 예외" in m for m in cm2.output))
        self.assertEqual(len(rec2.finished), 1)

    def test_unexpected_exception_is_fatal_and_episode_still_finishes(self):
        rec = _PhaseSpyRecorder()
        orch = OracleOrchestrator(SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE), lambda: list(SCENE),
                                  settings=self.settings, recorder=rec)
        plan = plan_pick(SCENE[0], SCENE, self.settings.park_pose_deg, self.settings)
        with mock.patch.object(orch, "_execute_sequential", side_effect=KeyError("버그 흉내")):
            with self.assertLogs("dofbot_hybrid.orchestrator", level="ERROR"):
                res = orch.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res.fatal)
        self.assertFalse(res.motion_ok)
        self.assertIn("예상 밖 예외", res.reason)
        self.assertEqual(len(rec.finished), 1)  # 저장 또는 버림으로 반드시 마무리

    def test_move_kw_exception_after_send_is_not_resent(self):
        from dofbot_hybrid.orchestrator import PickAbort, PickResult
        from dofbot_hybrid.stage_execute import MoveStep, _StepRunner

        class KwArm:
            def __init__(self, start):
                self.start = list(start)
                self.sent = []

            def read_state(self):
                return list(self.start)

            def move(self, servo_deg, ms, *, tol_deg=None, max_corrections=None):
                self.sent.append((tuple(servo_deg), tol_deg))
                raise TypeError("응답 해석 중 내부 TypeError(명령은 이미 나감)")

        plan = plan_pick(SCENE[0], SCENE, self.settings.park_pose_deg, self.settings)
        arm = KwArm(self.settings.park_pose_deg)
        orch = OracleOrchestrator(arm, lambda: list(SCENE), settings=self.settings)
        res = PickResult("paper", 1, False, False, "", 0, 1)
        run = _StepRunner(orch, plan, res, None, self.settings.park_pose_deg)
        step = plan.steps[0]
        with self.assertRaises(PickAbort) as cm:
            run.joints(step, step.servo_deg, tol=1.5)
        self.assertTrue(cm.exception.fatal)
        self.assertEqual(len(arm.sent), 1)  # 예전 TypeError 대체 경로는 같은 이동을 키워드 없이 한 번 더 보냈다
        self.assertEqual(arm.sent[0][1], 1.5)

        sim = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)  # 키워드를 안 받는 팔: 처음부터 목표·시간만
        orch2 = OracleOrchestrator(sim, lambda: list(SCENE), settings=self.settings)
        run2 = _StepRunner(orch2, plan, PickResult("paper", 1, False, False, "", 0, 1), None, self.settings.park_pose_deg)
        run2.joints(MoveStep("approach", "x", step.servo_deg), step.servo_deg, tol=1.5)
        self.assertEqual(len(sim.commands), 1)

    def test_unknown_status_recovers_once_then_abandons_object(self):
        plan = plan_pick(SCENE[0], SCENE, self.settings.park_pose_deg, self.settings)
        descend = next(s for s in plan.steps if s.label == "집기 하강").servo_deg
        unknown = {"status": "처음 보는 상태", "reason": "모르는 응답(시험)"}

        once = {"n": 0}

        def fault_once(_idx, goal):
            if goal == tuple(descend) and once["n"] == 0:
                once["n"] += 1
                return unknown
            return None

        orch, _arm, _rec, _ = self.make(faults=fault_once, recorder=False, time_scale=FAST_SCALE)
        res = orch.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res.motion_ok, res.reason)
        self.assertTrue(any("모르는 실패 복구 1/1" in w for w in res.warnings), res.warnings)

        def fault_always(_idx, goal):
            return unknown if goal == tuple(descend) else None

        orch2, _arm2, _rec2, _ = self.make(faults=fault_always, recorder=False, time_scale=FAST_SCALE)
        res2 = orch2.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res2.abandoned, res2.reason)
        self.assertFalse(res2.fatal)
        self.assertEqual(res2.failure_mode, "step_abort")
        self.assertIn("모르는 실패 복구 1회 실패", res2.reason)
        labels = [c[0] for c in res2.commands]
        self.assertEqual(labels.count("집기 하강 재시도"), 1)
        self.assertEqual(labels[-1], "대기 자세")

    def test_gripper_open_failure_does_not_resend_joints_and_escalates_to_fatal(self):
        paper = SCENE[0]
        plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)

        class DropOpenFailClient(HardwareClient):
            def __init__(self, start):
                super().__init__(dry_run=False)
                self.q = list(start)
                self.calls = []

            def get_robot_state(self):
                return {"actual_deg": list(self.q)}

            def move_joints(self, servo_deg, ms, **kw):
                self.calls.append(("joints", tuple(round(float(v), 2) for v in servo_deg)))
                act = list(servo_deg)
                if len(act) >= 6 and act[5] > 80.0:
                    act[5] = min(float(act[5]), 108.0)
                self.q = act
                return {"ok": True, "actual_deg": list(act)}

            def move_gripper(self, target_deg, ms, **kw):
                self.calls.append(("gripper", float(target_deg)))
                if float(target_deg) <= 60.0 and self.q[5] >= 90.0:
                    return {
                        "ok": False,
                        "status": "집게 부정확 도착",
                        "reason": "집게 열림 확인 실패",
                        "actual_deg": list(self.q),
                    }
                self.q[5] = float(target_deg)
                return {"ok": True, "stopped_deg": float(target_deg), "actual_deg": list(self.q)}

            def move_stream(self, points, ms_list, **kw):
                return {"ok": True}

        cli = DropOpenFailClient(self.settings.park_pose_deg)
        orch = OracleOrchestrator(HardwareArm(cli), lambda: [paper], settings=self.settings, sleep=lambda _: None)
        res = orch.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res.fatal, res.reason)
        self.assertFalse(res.abandoned)
        self.assertIn("집게 열림 복구", res.reason)
        gripper_calls = [c for c in cli.calls if c[0] == "gripper"]
        self.assertEqual(len(gripper_calls), 3)
        first_open_fail_idx = next(i for i, c in enumerate(cli.calls) if c[0] == "gripper" and c[1] <= 60.0)
        calls_after_open_fail = cli.calls[first_open_fail_idx + 1 :]
        self.assertFalse(any(c[0] == "joints" and abs(c[1][5] - float(plan.open_deg)) < 1.0 for c in calls_after_open_fail))

    def test_recover_on_park_does_not_strip_arm_joints(self):
        from dofbot_hybrid.arm_ports import MoveAck
        from dofbot_hybrid.orchestrator import PickResult
        from dofbot_hybrid.stage_execute import MoveStep, _StepRunner

        paper = SCENE[0]
        plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)
        start_held = tuple(plan.steps[-2].servo_deg[:5]) + (110.0,)
        park = tuple(self.settings.park_pose_deg)
        sent = []
        state = {"n": 0, "q": list(start_held)}

        class ParkRejectArm:
            def read_state(self):
                return list(state["q"])

            def move(self, servo_deg, ms, **_kw):
                sent.append(tuple(float(v) for v in servo_deg))
                if tuple(round(v, 2) for v in servo_deg) == tuple(round(v, 2) for v in park) and state["n"] == 0:
                    state["n"] += 1
                    return MoveAck(False, FLOOR_400, http_status=400)
                state["q"] = list(servo_deg)
                return MoveAck(True, "도착", raw={"ok": True, "status": "도착", "actual_deg": list(servo_deg)})

        orch = OracleOrchestrator(ParkRejectArm(), lambda: [paper], settings=self.settings, sleep=lambda _: None)
        run = _StepRunner(orch, plan, PickResult("paper", 1, False, False, "", 0, 1), None, start_held)
        run.joints(MoveStep("retreat", "대기 자세", park), park)
        self.assertEqual(sent[-1], park)

    def test_chain_soft_arrival_skips_already_reached_waypoints(self):
        from dofbot_hybrid.arm_ports import MoveAck
        from dofbot_hybrid.orchestrator import PickResult
        from dofbot_hybrid.stage_execute import MoveStep, _StepRunner

        paper = SCENE[0]
        plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)
        wp1, wp2 = plan.steps[-2], plan.steps[-1]
        joint_calls = []

        class ChainSoftArm:
            supports_stream_and_gripper = True

            def read_state(self):
                return list(wp1.servo_deg)

            def move_stream(self, wps, ms_list, **_kw):
                return MoveAck(False, "경유 중단", raw={"ok": False, "status": "경유 중단", "actual_deg": list(wp1.servo_deg)})

            def move(self, servo_deg, ms, **_kw):
                joint_calls.append(tuple(float(v) for v in servo_deg))
                return MoveAck(True, "도착", raw={"ok": True, "status": "도착", "actual_deg": list(servo_deg)})

        orch = OracleOrchestrator(ChainSoftArm(), lambda: [paper], settings=self.settings, sleep=lambda _: None)
        run = _StepRunner(orch, plan, PickResult("paper", 1, False, False, "", 0, 2), None, plan.steps[-3].servo_deg)
        run.chain([(wp1, wp1.servo_deg, 2.0), (wp2, wp2.servo_deg, 2.0)])
        self.assertEqual(joint_calls, [tuple(wp2.servo_deg)])

    def test_safe_retreat_clamps_and_checks_pose(self):
        from dofbot_hybrid.arm_ports import MoveAck
        from dofbot_hybrid.orchestrator import PickResult
        from dofbot_hybrid.stage_execute import _StepRunner

        paper = SCENE[0]
        plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)
        low_near_limit = (90.0, 20.0, 2.0, 5.0, 86.0, 110.0)
        sent = []

        class ClampArm:
            def read_state(self):
                return list(low_near_limit)

            def move(self, servo_deg, ms, **_kw):
                sent.append(tuple(float(v) for v in servo_deg))
                return MoveAck(True, "도착", raw={"ok": True, "status": "도착", "actual_deg": list(servo_deg)})

        orch = OracleOrchestrator(ClampArm(), lambda: [paper], settings=self.settings, sleep=lambda _: None)
        run = _StepRunner(orch, plan, PickResult("paper", 1, False, False, "", 0, 1), None, low_near_limit)
        run.safe_retreat(110.0, lift_first=True)
        for q in sent:
            for val, (lo, hi) in zip(q, run._limits):
                self.assertGreaterEqual(val, float(lo))
                self.assertLessEqual(val, float(hi))

    def test_empty_close_skips_reread_sleep_when_clearly_blocked_below_10deg(self):
        from dofbot_hybrid.orch_settings import J6_SETTLE_REREAD_WAIT_S

        plan = self.yakult_plan()
        # 1) close_deg - 20.0 (< close_deg - 10.0): 명백히 물체에 막힘 → 0.4s 재판독 대기 생략
        sleeps_blocked = []
        cli_blocked = _CloseFastClient(self.settings.park_pose_deg, [20.0])
        orch_blocked = OracleOrchestrator(
            HardwareArm(cli_blocked),
            lambda: [LYING_YAKULT],
            settings=self.settings,
            sleep=lambda s: sleeps_blocked.append(s),
        )
        res_blocked = orch_blocked.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res_blocked.motion_ok, res_blocked.reason)
        self.assertEqual(res_blocked.failure_mode, "")
        self.assertNotIn(J6_SETTLE_REREAD_WAIT_S, sleeps_blocked)

        # 2) close_deg - 5.0 (모호 구간 [close-10, close-EMPTY_CLOSE_TOL_DEG)): 0.4s 재판독 대기 수행
        sleeps_ambig = []
        cli_ambig = _CloseFastClient(self.settings.park_pose_deg, [5.0])
        orch_ambig = OracleOrchestrator(
            HardwareArm(cli_ambig),
            lambda: [LYING_YAKULT],
            settings=self.settings,
            sleep=lambda s: sleeps_ambig.append(s),
        )
        res_ambig = orch_ambig.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res_ambig.motion_ok, res_ambig.reason)
        self.assertIn(J6_SETTLE_REREAD_WAIT_S, sleeps_ambig)

    def test_fast_grasp_j6_stall_retries_gripper_once_and_recovers_or_aborts(self):
        # 6축 보상 닫기(/joints) 첫 닫기 stall을 재현하는 테스트: 플라스틱 재질 단위 제자리 닫기를 뺀 설정으로 계획한다.
        from dataclasses import replace as _replace
        cip = {k: v for k, v in dict(self.settings.close_in_place).items() if k != "materials"}
        plan = plan_pick(LYING_YAKULT, [LYING_YAKULT], self.settings.park_pose_deg,
                         _replace(self.settings, close_in_place=cip))

        class StallClient(HardwareClient):
            def __init__(self, recover_on_retry: bool) -> None:
                super().__init__(dry_run=False)
                self.q = list(self.settings_park)
                self.recover_on_retry = recover_on_retry
                self.gripper_calls = 0

            settings_park = list(self.settings.park_pose_deg)

            def get_robot_state(self):
                return {"actual_deg": list(self.q)}

            def move_joints(self, servo_deg, ms, **kw):
                act = list(servo_deg)
                # 첫 닫기(6축 보상 이동)에서 stall(open_deg + 1.0) 시뮬레이션
                if act[5] >= 100.0 and self.gripper_calls == 0:
                    act[5] = float(plan.open_deg) + 1.0
                self.q = act
                return {"ok": True, "actual_deg": list(act)}

            def move_gripper(self, target_deg, ms, **kw):
                self.gripper_calls += 1
                if float(target_deg) >= 100.0:
                    if self.gripper_calls == 1 and not self.recover_on_retry:
                        self.q[5] = float(plan.open_deg) + 1.0
                    elif self.gripper_calls == 1 and self.recover_on_retry:
                        self.q[5] = float(target_deg) - 14.0
                    else:
                        self.q[5] = float(plan.open_deg) + 1.0
                else:
                    self.q[5] = float(target_deg)
                return {"ok": True, "stopped_deg": self.q[5], "actual_deg": list(self.q)}

            def move_stream(self, points, ms_list, **kw):
                self.q = list(points[-1])
                return {"ok": True}

        # 1) stall 후 즉시 /gripper 재시도 1회로 정상 파지 복구
        cli_ok = StallClient(recover_on_retry=True)
        orch_ok = OracleOrchestrator(HardwareArm(cli_ok), lambda: [LYING_YAKULT], settings=self.settings, sleep=lambda _: None)
        res_ok = orch_ok.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res_ok.motion_ok, res_ok.reason)
        self.assertEqual(res_ok.failure_mode, "")
        self.assertTrue(res_ok.success)
        self.assertTrue(any("j6_stall 재시도" in w for w in res_ok.warnings), res_ok.warnings)
        self.assertGreaterEqual(cli_ok.gripper_calls, 1)

        # 2) 재시도 후에도 stall이면 j6_stall로 안전 복귀
        cli_fail = StallClient(recover_on_retry=False)
        orch_fail = OracleOrchestrator(HardwareArm(cli_fail), lambda: [LYING_YAKULT], settings=self.settings, sleep=lambda _: None)
        res_fail = orch_fail.execute(plan, self.settings.park_pose_deg)
        self.assertTrue(res_fail.motion_ok, res_fail.reason)
        self.assertFalse(res_fail.success)
        self.assertEqual(res_fail.failure_mode, "j6_stall")
        self.assertIn("집게 닫기 재시도", [c[0] for c in res_fail.commands])

    def test_try_regrasp_respects_135_overhead_and_global_round_deadline(self):
        plan = self.yakult_plan()
        cli = _CloseFastClient(self.settings.park_pose_deg, [None, 10.0])
        now = {"t": 100.0}
        # 물체당 예산(60s)에는 여유가 있지만 전체 판 남은 시간이 5.0s뿐이라 1.35 * (est_s + rest_s)가 초과
        orch = OracleOrchestrator(
            HardwareArm(cli),
            lambda: [LYING_YAKULT],
            settings=self.settings,
            clock=lambda: now["t"],
            sleep=lambda _: None,
        )
        res = orch.execute(plan, self.settings.park_pose_deg, round_deadline=105.0)
        self.assertEqual(res.failure_mode, "empty_close")
        self.assertEqual(res.regrasps, 0)
        self.assertEqual(cli.closes, 1)
        self.assertTrue(any("판 남은 시간 부족" in m for m in orch.log), orch.log)


class TestSafeRetreatSegments(OrchestratorTestBase):
    """`safe_retreat` 구간 검사: 높은 이웃(세운 야쿠르트 h=8.4) 옆 빈손 복귀가 `check_segment`를 통과하는 경로만 쓰고,
    통과 후보가 없으면 기존 동작(최소 상승 + 제자리 열기 → 대기)으로 폴백하며 경고를 남긴다."""

    _plan = None

    def tall_neighbor_plan(self):
        # 대상 종이(4,13) 오른쪽 위 (8.5,16)에 세운 야쿠르트. 이 배치에서 예전 상승 후보(J2+25 등, 끝점만 검사)는 구간이 이웃과 충돌
        if TestSafeRetreatSegments._plan is None:
            paper = DetectedObject(1, "paper", 0.95, 4.0, 13.0, 5.2, 4.8, 4.5, "yolo_v10")
            yakult = DetectedObject(2, "plastic", 0.9, 8.5, 16.0, 4.2, 4.2, 8.4, "yolo_v10", "upright", 0.0)
            TestSafeRetreatSegments._plan = plan_pick(paper, [paper, yakult], self.settings.park_pose_deg, self.settings)
        return TestSafeRetreatSegments._plan

    def _runner_at_grasp(self):
        from dofbot_hybrid.arm_ports import MoveAck
        from dofbot_hybrid.orchestrator import PickResult
        from dofbot_hybrid.stage_execute import _StepRunner

        plan = self.tall_neighbor_plan()
        closed = tuple(next(s for s in plan.steps if s.label == "집게 닫기").servo_deg)
        sent = []

        class RecArm:
            def read_state(self):
                return list(sent[-1] if sent else closed)

            def move(self, servo_deg, ms, **_kw):
                sent.append(tuple(float(v) for v in servo_deg))
                return MoveAck(True, "도착", raw={"ok": True, "status": "도착", "actual_deg": list(servo_deg)})

        orch = OracleOrchestrator(RecArm(), lambda: [plan.target], settings=self.settings, sleep=lambda _: None)
        res = PickResult(plan.target.material, plan.target.track_id, False, False, "", 0, len(plan.steps), plan=plan)
        run = _StepRunner(orch, plan, res, None, closed)
        run.last_phase = "grasp"  # 집게 닫기(빈손) 직후
        return plan, run, res, sent, closed

    def test_retreat_next_to_tall_neighbor_uses_only_segment_checked_moves(self):
        from dofbot_hybrid.safety import check_pose, check_segment

        plan, run, res, sent, closed = self._runner_at_grasp()
        self.assertTrue(any(o.height_cm >= 8.4 for o in plan.neighbors), plan.neighbors)
        j6 = float(closed[5])
        # 회귀 전제: 예전 규칙(끝점 check_pose 통과 첫 후보)이 고른 상승은 이 이웃과 구간 충돌한다
        p = closed
        old_cands = (
            (p[0], min(145.0, p[1] + 25.0), max(10.0, p[2] + 5.0), max(10.0, p[3] - 12.0), p[4], j6),
            (p[0], min(145.0, p[1] + 15.0), p[2], p[3], p[4], j6),
            (p[0], min(145.0, p[1] + 8.0), p[2], p[3], p[4], j6),
        )
        old_pick = next(c for c in old_cands if check_pose(c, profile=run.profile).ok)
        self.assertFalse(check_segment(closed, old_pick, plan.neighbors, profile=run.profile).ok)

        run.safe_retreat(j6, lift_first=True)
        labels = [c[0] for c in res.commands]
        self.assertEqual(labels[0], "안전 상승")
        self.assertEqual(labels[-1], "대기 자세")
        self.assertIn("집게 열기", labels)
        # 상승은 계획이 검사한 위 대기 자세(집게는 닫힌 J6 그대로)
        self.assertEqual(sent[0], tuple(plan.pregrasp.servo_deg[:5]) + (j6,))
        a = closed
        for b in sent:  # 보낸 모든 이동 구간이 이웃 포함 구간 검사를 통과
            rep = check_segment(a, b, plan.neighbors, profile=run.profile)
            self.assertTrue(rep.ok, f"{a} -> {b}: {rep.reason}")
            a = b
        self.assertEqual(sent[-1], tuple(self.settings.park_pose_deg))
        self.assertFalse(any("복귀 폴백" in w for w in res.warnings), res.warnings)

    def test_retreat_falls_back_to_minimal_lift_and_open_with_warning_when_no_segment_passes(self):
        from dofbot_hybrid import stage_execute
        from dofbot_hybrid.safety import SafetyReport

        plan, run, res, sent, closed = self._runner_at_grasp()
        j6 = float(closed[5])
        blocked = SafetyReport(False, "표본 3/40: 이웃 'plastic#2' 충돌 위험", 4, 0.0, 0.0, 0.0, 0.0, 0.0, run.profile)
        with mock.patch.object(stage_execute, "check_segment", return_value=blocked):
            run.safe_retreat(j6, lift_first=True)
        labels = [c[0] for c in res.commands]
        self.assertEqual(labels, ["안전 상승", "집게 열기", "대기 자세"])
        # 기존 동작 폴백: 끝점만 통과한 가장 작은 상승(J2+8), 그 자리에서 열고 대기 자세
        lift = sent[0]
        self.assertAlmostEqual(lift[1], closed[1] + 8.0, places=6)
        self.assertEqual(tuple(lift[2:5]), tuple(closed[2:5]))
        self.assertEqual(sent[1], tuple(lift[:5]) + (float(plan.open_deg),))
        self.assertEqual(sent[2], tuple(self.settings.park_pose_deg))
        warns = [w for w in res.warnings if "복귀 폴백" in w]
        self.assertEqual(len(warns), 2, res.warnings)
        self.assertTrue(any("상승 구간 검사 통과 후보 없음" in w for w in warns))
        self.assertTrue(any("열기→대기 구간 검사 통과 경로 없음" in w for w in warns))


if __name__ == "__main__":
    unittest.main()

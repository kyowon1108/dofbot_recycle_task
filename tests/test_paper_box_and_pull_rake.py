"""Round 2 종이상자(`paper#1`) 실패 방지: `rim_pinch` 금지, `placement` J3/J4>=1.2°, `/gripper`->`/joints` 폴백, 측면 긁기(Lateral Rake), `round_runner` 180s 예산 시험."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import FAST_SCALE, OrchestratorTestBase, SimulatedArm, patch_round_loop  # noqa: E402

from dofbot_hybrid.arm_ports import MoveAck  # noqa: E402
from dofbot_hybrid.grasp_strategy import select_grasp_strategy  # noqa: E402
from dofbot_hybrid.kinematics import solve_continuous_pitch  # noqa: E402
from dofbot_hybrid.placement import PLACEMENT_CONSERVATIVE_MIN_J34_DEG, plan_center_drop  # noqa: E402
from dofbot_hybrid.round_runner import OracleOrchestrator  # noqa: E402
from dofbot_hybrid.safety import check_segment  # noqa: E402
from dofbot_hybrid.stage_execute import PickResult, _StepRunner  # noqa: E402
from dofbot_hybrid.stage_plan import MoveStep, PickPlan, plan_reposition  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402


class TestPaperBoxAndPullRake(OrchestratorTestBase):
    """종이/비닐 rim_pinch 금지, 놓기 J3/J4 마진, /gripper 폴백, 측면 긁기 및 예산 관리."""

    def test_paper_and_vinyl_never_trigger_rim_pinch(self) -> None:
        for mat in ("paper", "vinyl"):
            obj = DetectedObject(1, mat, 0.94, -7.91, 20.0, 6.2, 9.0, 4.3, "yolo_v10", "mound" if mat == "paper" else "flat", -45.0)
            self.assertIsNone(select_grasp_strategy(obj, open_gap_cm=5.82, allow_rim_pinch=True, allow_reposition=False))
            spec_repo = select_grasp_strategy(obj, open_gap_cm=5.82, allow_rim_pinch=True, allow_reposition=True)
            self.assertIsNotNone(spec_repo)
            self.assertEqual(spec_repo.grasp_primitive, "reposition")
            self.assertNotEqual(spec_repo.grasp_primitive, "rim_pinch")

    def test_placement_enforces_conservative_j34_margin(self) -> None:
        grasp = solve_continuous_pitch(-7.9, 24.5, 2.0, profile="conservative", gripper_deg=136.0)
        self.assertIsNotNone(grasp)
        drop = plan_center_drop("paper", grasp.servo_deg, profile="conservative", open_deg=40.0)
        self.assertTrue(drop.ok, drop.reason)
        for wp in drop.waypoints_servo:
            self.assertGreaterEqual(wp[2], PLACEMENT_CONSERVATIVE_MIN_J34_DEG)
            self.assertGreaterEqual(wp[3], PLACEMENT_CONSERVATIVE_MIN_J34_DEG)

    def test_gripper_falls_back_to_joints_when_server_rejects_drifted_start(self) -> None:
        class _GripperLimitArm:
            supports_stream_and_gripper = True

            def __init__(self) -> None:
                self.gripper_calls = 0
                self.move_calls = []

            def move(self, deg, ms, **kw):
                self.move_calls.append((tuple(deg), int(ms)))
                return MoveAck(True, "도착", raw={"actual_deg": list(deg)})

            def move_gripper(self, j6_deg, ms):
                self.gripper_calls += 1
                return MoveAck(False, "HTTP 400: 관절 목표의 개수 또는 각도가 명령 한계 밖입니다.", http_status=400)

            def read_state(self):
                return [90.2, 77.1, 1.3, 62.7, 236.8, 40.0]

        arm = _GripperLimitArm()
        orch = OracleOrchestrator(arm, lambda: [], settings=self.settings)
        valid_goal = (90.2, 77.1, 1.3, 62.7, 236.8, 40.0)
        dummy_sol = solve_continuous_pitch(0.0, 18.0, 2.0, profile="conservative")
        step = MoveStep("drop", "집게 열기", valid_goal)
        plan = PickPlan(
            target=DetectedObject(1, "paper", 0.9, 0.0, 18.0, 4.5, 5.0, 3.0, "yolo_v10", "mound", 0.0),
            neighbors=(),
            grasp_tip_cm=(0.0, 18.0, 1.5),
            open_deg=40.0,
            close_deg=136.0,
            grasp=dummy_sol,
            pregrasp=dummy_sol,
            drop=plan_center_drop("paper", dummy_sol.servo_deg, open_deg=40.0),
            steps=(step, MoveStep("retreat", "대기 자세", tuple(self.settings.park_pose_deg))),
        )
        res = PickResult("paper", 1, False, False, "", 0, 2, plan=plan, profile="conservative")
        run = _StepRunner(orch, plan, res, None, [90.2, 77.1, 1.3, 62.7, 236.8, 136.0])
        j6 = run.gripper(step, valid_goal, tol=2.0)
        self.assertEqual(arm.gripper_calls, 1)
        self.assertEqual(len(arm.move_calls), 1)
        self.assertAlmostEqual(j6, 40.0, places=1)

    def test_round2_paper_box_plans_conservative_lateral_rake_avoiding_vinyl3(self) -> None:
        paper1 = DetectedObject(1, "paper", 0.94, -7.91, 25.34, 5.79, 9.06, 4.36, "yolo_v10", "mound", -46.3)
        plastic2 = DetectedObject(2, "plastic", 0.9358, 2.55, 13.21, 4.32, 4.34, 8.4, "yolo_v10", "standing", -92.15)
        vinyl3 = DetectedObject(3, "vinyl", 0.92, 3.5, 22.1, 6.2, 8.1, 2.2, "yolo_v10", "flat", 12.0)
        paper4 = DetectedObject(4, "paper", 0.93, -6.3, 9.8, 4.7, 5.1, 3.6, "yolo_v10", "mound", 20.0)
        scene = [paper1, plastic2, vinyl3, paper4]

        plan = plan_reposition(paper1, scene, self.settings.park_pose_deg, self.settings)
        self.assertEqual(plan.strategy_primitive, "reposition")
        self.assertEqual(plan.drop.method, "lateral_rake")
        self.assertEqual(plan.profile, "conservative")
        self.assertIn("lateral_rake_left", plan.plan_note)

        prev = tuple(self.settings.park_pose_deg)
        for st in plan.steps:
            rep = check_segment(prev, st.servo_deg, neighbors=plan.neighbors, profile="conservative")
            self.assertTrue(rep.ok, f"{st.label}: {rep.reason}")
            prev = tuple(st.servo_deg)

    def test_round_runner_pull_budget_and_retry_cap(self) -> None:
        paper_far = DetectedObject(1, "paper", 0.94, -7.91, 25.34, 5.79, 9.06, 4.36, "yolo_v10", "mound", -46.3)
        paper_near = DetectedObject(1, "paper", 0.95, -5.2, 16.7, 4.5, 5.2, 3.2, "yolo_v10", "mound", -20.0)

        # (a) 남은 시간이 36s 미만이면 끌어오기를 시작하지 않음
        arm_t = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        t_vals = iter([0.0, 150.0, 150.0])  # remaining=30.0 < 36.0
        orch_t = OracleOrchestrator(
            arm_t,
            lambda: [paper_far],
            settings=self.settings,
            allow_reposition=True,
            clock=lambda: next(t_vals, 150.0),
        )
        res_t = orch_t.run_round(max_picks=2)
        self.assertEqual(res_t.picks, [])
        self.assertEqual(res_t.stop_reason, "계획 가능한 대상 없음")

        # (b) 1회 끌어오기 뒤 이동된 상자를 성공적으로 집기
        state = {"pulled": False}

        def vision_move():
            if not state["pulled"]:
                return [paper_far]
            return [paper_near]

        arm_ok = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        orch_ok = OracleOrchestrator(
            arm_ok,
            vision_move,
            settings=self.settings,
            allow_reposition=True,
            success_fn=lambda p: True,
        )
        orig_exec = orch_ok.execute

        def wrap_exec(plan, st, **kw):
            r = orig_exec(plan, st, **kw)
            if plan.strategy_primitive == "reposition":
                state["pulled"] = True
            return r

        orch_ok.execute = wrap_exec  # type: ignore[method-assign]
        res_ok = orch_ok.run_round(max_picks=1)
        self.assertEqual([p.plan.strategy_primitive for p in res_ok.picks], ["reposition", "center_enclose"])
        self.assertEqual(res_ok.n_success, 1)

        # (c) until_deadline=False 기준: 움직이지 않아도 위치별 끌어오기는 최대 2회까지만 허용
        arm_cap = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        orch_cap = OracleOrchestrator(
            arm_cap,
            lambda: [paper_far],
            settings=self.settings,
            allow_reposition=True,
        )
        with patch_round_loop(False):
            res_cap = orch_cap.run_round(max_picks=1)
        self.assertEqual([p.plan.strategy_primitive for p in res_cap.picks], ["reposition", "reposition"])
        self.assertEqual(res_cap.stop_reason, "남은 대상 없음")

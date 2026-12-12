"""단계 5(1판 반복, `round_runner.py`) 시험: 표준 3에피소드 녹화·녹화 격리·치명 중단·시간 제한/정지·재배치·포기 후 재시도.

원본 `tests/test_orchestrator.py`(2026-12-08 단계 모듈 분리 전)에서 시험 본문을 바꾸지 않고 옮겼다.
공용 장면·모의 세계·녹화기·기반 클래스는 `tests/_orch_helpers.py`. Pi·로봇팔·카메라 미접속(네트워크 시도 시 실패).
실행: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $PY -m pytest -q -p no:cacheprovider tests/test_round_runner.py   (Mac Python 3.12)
"""

import importlib.util
import inspect
import os
import sys
import unittest
import urllib.request
from unittest import mock
from dataclasses import replace
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:  # pytest --import-mode=importlib처럼 tests 폴더를 경로에 넣지 않는 실행기 대비
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import (  # noqa: E402  (src 경로도 여기서 추가)
    FAST_SCALE,
    FLOOR_400,
    OrchestratorTestBase,
    RaisingRecorder,
    SCENE,
    SimWorld,
    TIME_SCALE,
    HangingRecorder,
    patch_round_loop,
)

from dofbot_hybrid.collector import load_episode  # noqa: E402
from dofbot_hybrid.move_faults import MAX_STEP_RECOVERIES  # noqa: E402
from dofbot_hybrid.orchestrator import OracleOrchestrator, SimulatedArm  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402


class TestDryRunRound(OrchestratorTestBase):

    def test_full_round_records_three_standard_episodes(self):
        orch, arm, rec, world = self.make()
        result = orch.run_round()
        self.assertEqual(result.stop_reason, "목표 3개 성공 완료", result.log)
        self.assertEqual([p.material for p in result.picks], ["paper", "vinyl", "plastic"])
        self.assertEqual(result.n_success, 3)
        self.assertEqual(len(arm.commands), sum(p.moves_total for p in result.picks))
        for pick in result.picks:
            self.assertTrue(pick.motion_ok, pick.reason)
            self.assertEqual(pick.record.errors, 0, pick.record.error_samples)
            self.assertIsNotNone(pick.record.episode_dir)
            meta, frames = load_episode(Path(pick.record.episode_dir))
            self.assertEqual(meta["fps"], self.settings.record_fps)
            self.assertTrue(meta["success"])
            self.assertTrue(meta["phase_order_ok"], meta["phase_segments"])
            self.assertEqual(meta["missing_phases"], [])
            self.assertEqual(meta["material"], pick.material)
            # action은 항상 그 시점의 명령 목표(계획 자세) 중 하나
            targets = {tuple(round(v, 6) for v in s.servo_deg) for s in pick.plan.steps}
            for f in frames:
                self.assertIn(tuple(round(v, 6) for v in f.action_deg), targets)
            # 명령 순서 = 계획 순서, 속도 규칙 준수
            self.assertEqual([c[1] for c in pick.commands], [s.servo_deg for s in pick.plan.steps])
            self.assertTrue(all(ms >= self.settings.move_min_ms for _, _, ms in pick.commands))
        # 세 번째 물체 뒤 모든 물체가 색종이 위 → 다시 돌리면 대상 없음
        orch2, _, _, _ = self.make(world=world, recorder=False)
        self.assertEqual(orch2.run_round().stop_reason, "남은 대상 없음")

    def test_record_exceptions_do_not_stop_arm(self):
        orch, arm, rec, _ = self.make(RaisingRecorder)
        result = orch.run_round()
        self.assertEqual(result.n_success, 3, result.log)
        self.assertEqual(len(arm.commands), sum(p.moves_total for p in result.picks))
        for pick in result.picks:
            self.assertTrue(pick.motion_ok)
            self.assertGreater(pick.record.errors, 0)
            self.assertEqual(pick.record.frames, 0)
            self.assertIsNone(pick.record.episode_dir)
        self.assertEqual(list((self.tmp / "real_raw").iterdir()), [])

    def test_hanging_recorder_does_not_block_arm(self):
        orch, arm, rec, _ = self.make(HangingRecorder)
        try:
            result = orch.run_round(max_picks=1)
        finally:
            rec.release.set()
        pick = result.picks[0]
        self.assertTrue(pick.motion_ok)
        self.assertEqual(pick.moves_done, pick.moves_total)
        self.assertIsNone(pick.record.episode_dir)
        self.assertIn("시간 초과", pick.record.disabled_reason)

    def test_fatal_arm_failure_stops_round_and_saves_failed_episode(self):
        # 2026-12-08 규칙 변경: 이동 실패 중 (라) 치명(서버 불통)만 판을 멈춘다. 예전 '어떤 실패든 즉시 중단' 전제를
        # 치명 고장 주입으로 바꿨다. 4번째 명령에서 서버 불통 → 추가 명령 없이 판 중단, 실패 에피소드 저장.
        orch, arm, rec, _ = self.make(faults={3: {"exc": ConnectionRefusedError("모의 서버 불통")}})
        result = orch.run_round()
        self.assertEqual(len(result.picks), 1)
        pick = result.picks[0]
        self.assertFalse(pick.motion_ok)
        self.assertFalse(pick.success)
        self.assertTrue(pick.fatal)
        self.assertFalse(pick.abandoned)
        self.assertEqual(pick.moves_done, 3)
        self.assertEqual(len(arm.commands), 4)  # 실패 뒤 추가 명령 없음
        self.assertIn("치명 실패로 판 중단", result.stop_reason)
        self.assertIn("서버 불통", result.stop_reason)
        meta, _ = load_episode(Path(pick.record.episode_dir))
        self.assertFalse(meta["success"])
        self.assertIn("lift", meta["missing_phases"])
        # 본문 없는 실패(SimulatedArm fail_at)는 분류 불가 → 치명: TestMoveFaultClassification 표 마지막 행

    def test_time_limit_and_external_stop(self):
        world = SimWorld()
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=TIME_SCALE)
        ticks = iter([0.0, self.settings.time_limit_s + 1.0, self.settings.time_limit_s + 1.0])
        orch = OracleOrchestrator(arm, world.vision, settings=self.settings, clock=lambda: next(ticks))
        self.assertIn("시간 제한", orch.run_round().stop_reason)
        self.assertEqual(arm.commands, [])
        orch2, arm2, _, _ = self.make(recorder=False)
        orch2.stop_event.set()
        self.assertEqual(orch2.run_round().stop_reason, "외부 정지 요청")
        self.assertEqual(arm2.commands, [])


class TestRepositionRound(OrchestratorTestBase):
    """사전 1회 재배치 뒤 다시 인식해 집는 판 흐름."""

    def test_single_reposition_executes_once_then_reperceives(self):
        # 넓은 누운 컵(입구 비접근) -> 1회 재배치 -> 개선된 프레임에서 성공
        cup_bad = DetectedObject(1, "plastic", 0.93, -6.87, 20.85, 6.2, 7.6, 5.9, "yolo_v10", "lying", -168.3)
        fp_bad = [[-10.4, 23.6], [-10.0, 17.4], [-3.8, 17.8], [-3.5, 24.4]]
        cup_good = DetectedObject(1, "plastic", 0.95, -5.0, 18.0, 6.0, 7.6, 5.8, "yolo_v10", "lying", -105.0)
        fp_good = [[-7.2, 14.2], [-1.0, 15.9], [-3.9, 21.6], [-8.1, 20.5]]

        state = {"step": 0}

        def vision():
            if state["step"] == 0:
                return [cup_bad]
            if state["step"] == 1:
                return [cup_good]
            return [replace(cup_good, x_cm=self.settings.sheet_centers_cm["plastic"][0], y_cm=self.settings.sheet_centers_cm["plastic"][1])]

        def footprint(o):
            return fp_bad if state["step"] == 0 else fp_good

        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=TIME_SCALE)
        orch = OracleOrchestrator(
            arm,
            vision,
            settings=self.settings,
            allow_rim_pinch=True,
            allow_reposition=True,
            footprint_fn=footprint,
            success_fn=lambda p: (state.__setitem__("step", 2) or True),
        )
        orig_exec = orch.execute

        def wrapped_exec(plan, st):
            r = orig_exec(plan, st)
            if plan.strategy_primitive == "reposition":
                state["step"] = 1
            return r

        orch.execute = wrapped_exec  # type: ignore[method-assign]
        res = orch.run_round(max_picks=3)
        # 2026-12-11 사용자 규칙(lying_cup_orientation): 재배치 뒤 입구가 팔 쪽이면 림 잡기부터 시도한다.
        self.assertEqual([p.plan.strategy_primitive for p in res.picks], ["reposition", "rim_pinch"])
        self.assertEqual(res.n_success, 1)

        # 개선되지 않으면 같은 방향 반복 밀기 금지 (딱 1회만 실행 후 종료)
        # 1) until_deadline=False(옛 조기 종료) 계약 유지
        arm2 = SimulatedArm(self.settings.park_pose_deg, time_scale=TIME_SCALE)
        orch2 = OracleOrchestrator(
            arm2,
            lambda: [cup_bad],
            settings=self.settings,
            allow_rim_pinch=True,
            allow_reposition=True,
            footprint_fn=lambda _o: fp_bad,
        )
        with patch_round_loop(False):
            res2 = orch2.run_round(max_picks=3)
        self.assertEqual([p.plan.strategy_primitive for p in res2.picks], ["reposition"])
        self.assertEqual(res2.stop_reason, "계획 가능한 대상 없음")

        # 2) until_deadline=True(기본값) + 고정 시계에서도 무한 반복 없이 1회만 실행 후 종료
        arm3 = SimulatedArm(self.settings.park_pose_deg, time_scale=TIME_SCALE)
        orch3 = OracleOrchestrator(
            arm3,
            lambda: [cup_bad],
            settings=self.settings,
            allow_rim_pinch=True,
            allow_reposition=True,
            footprint_fn=lambda _o: fp_bad,
            clock=lambda: 0.0,
        )
        res3 = orch3.run_round(max_picks=3)
        self.assertEqual([p.plan.strategy_primitive for p in res3.picks], ["reposition"])
        self.assertEqual(res3.stop_reason, "계획 가능한 대상 없음")
        self.assertTrue(any("제외 기억 초기화 1회째" in line for line in res3.log), res3.log)


class TestRoundMoveFaultRecovery(OrchestratorTestBase):
    """복구 불가 물체를 포기하고 나머지를 처리한 뒤 1회 재시도하는 판 흐름."""

    def test_unrecoverable_reject_skips_object_then_retries_after_others(self):
        state = {"material": None, "grasp": None, "rejects": 0}

        def fault_fn(_idx, goal):
            if state["material"] == "vinyl" and state["rejects"] < 1 + MAX_STEP_RECOVERIES and goal == state["grasp"]:
                state["rejects"] += 1
                return {"http": 400, "reason": FLOOR_400}
            return None

        orch, arm, _, world = self.make(faults=fault_fn, recorder=False, time_scale=FAST_SCALE)
        orig_exec = orch.execute

        def tracking_exec(plan, start):
            state["material"] = plan.target.material
            state["grasp"] = next(s for s in plan.steps if s.phase == "grasp").servo_deg
            return orig_exec(plan, start)

        orch.execute = tracking_exec  # type: ignore[method-assign]
        result = orch.run_round()
        self.assertEqual([p.material for p in result.picks], ["paper", "vinyl", "plastic", "vinyl"], result.log)
        skipped = result.picks[1]
        self.assertTrue(skipped.abandoned)
        self.assertFalse(skipped.fatal)
        self.assertEqual(skipped.failure_mode, "step_abort")
        self.assertEqual(state["rejects"], 1 + MAX_STEP_RECOVERIES)
        labels = [c[0] for c in skipped.commands]
        # 포기 복귀: 바닥에서 바로 열지 않고 먼저 들어 올린 뒤 열고 대기 자세
        self.assertLess(labels.index("안전 상승"), len(labels) - labels[::-1].index("집게 열기") - 1)
        self.assertEqual(labels[-1], "대기 자세")
        self.assertEqual(skipped.commands[-1][1], tuple(self.settings.park_pose_deg))
        self.assertTrue(result.picks[3].success, result.picks[3].reason)
        self.assertEqual(result.n_success, 3)
        self.assertEqual(result.stop_reason, "목표 3개 성공 완료")



class TestRoundWiring(OrchestratorTestBase):
    """판 진행 배선: 판 VLM 캐시 전달, 프로필 폴백 계획 함수 사용과 프로필 기록."""

    def test_vlm_cache_is_passed_to_candidate_selection(self):
        from dofbot_hybrid import round_runner

        orch, _arm, _rec, _world = self.make(recorder=False, time_scale=FAST_SCALE)
        self.assertIsNone(orch.vlm_cache)
        seen = []
        real = round_runner.select_candidates

        def spy(*a, **k):
            seen.append(k.get("vlm_cache", "누락"))
            return real(*a, **k)

        with mock.patch.object(round_runner, "select_candidates", side_effect=spy):
            orch.run_round(max_picks=1)
            cache = {}
            orch.vlm_cache = cache  # run_real_round.py가 판 시작 때 넣는 dict
            orch.run_round(max_picks=1)
        self.assertIsNone(seen[0])
        self.assertIs(seen[-1], cache)

    def test_round_plans_with_profile_fallback_and_logs_profile(self):
        from dofbot_hybrid import round_runner

        orch, _arm, _rec, _world = self.make(recorder=False, time_scale=FAST_SCALE)
        with mock.patch.object(round_runner, "plan_pick_with_fallback", wraps=round_runner.plan_pick_with_fallback) as spy:
            result = orch.run_round(max_picks=1)
        self.assertGreaterEqual(spy.call_count, 1)
        self.assertEqual(result.picks[0].profile, "conservative")
        self.assertTrue(any(m.startswith("실행[") and "프로필=conservative" in m for m in result.log), result.log)
        self.assertTrue(any(m.startswith("결과:") and "프로필=conservative 재파지=0" in m for m in result.log), result.log)

    def test_motion_ok_failure_retries_once_after_others_then_blacklists_on_second_failure(self):
        # 2026-12-08 Stage 4 수정: motion_ok=True & success=False(empty_close/검증 실패 등)도 첫 실패에서
        # 즉시 missed_spots에 넣지 않고 abandoned_spots를 올려 다른 물체 처리 후 1회 재시도하고, 2회차 실패 시 블랙리스트.
        world = SimWorld()
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        paper_attempts = {"n": 0}

        def fail_paper_once(plan):
            if plan.target.material == "paper":
                paper_attempts["n"] += 1
                if paper_attempts["n"] == 1:
                    return False  # 첫 시도만 실패
            return world.on_success(plan)

        orch = OracleOrchestrator(arm, world.vision, settings=self.settings, success_fn=fail_paper_once)
        res = orch.run_round(max_picks=4)
        self.assertEqual([p.material for p in res.picks], ["paper", "vinyl", "plastic", "paper"], res.log)
        self.assertFalse(res.picks[0].success)
        self.assertTrue(res.picks[3].success, res.picks[3].reason)
        self.assertEqual(res.n_success, 3)

        # until_deadline=False일 때: 2회 연속 motion_ok=True & success=False 실패 시 MAX_OBJECT_ATTEMPTS(2)에 도달해 블랙리스트 종료
        world2 = SimWorld()
        arm2 = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)

        def fail_paper_always(plan):
            if plan.target.material == "paper":
                return False
            return world2.on_success(plan)

        orch2 = OracleOrchestrator(arm2, world2.vision, settings=self.settings, success_fn=fail_paper_always)
        with patch_round_loop(False):
            res2 = orch2.run_round(max_picks=5)
        self.assertEqual([p.material for p in res2.picks], ["paper", "vinyl", "plastic", "paper"], res2.log)
        self.assertEqual(res2.stop_reason, "남은 대상 없음")
        self.assertEqual(res2.n_success, 2)

    def test_empty_hand_failure_does_not_end_round_early_and_three_successes_end_it(self):
        # 2026-12-08 판 조기 종료 수정: motion_ok=True·success=False(빈손·검증 실패)는 성공 목표(max_picks=3)에 세지 않는다.
        # 예전(포기 아닌 시도 수 기준)이면 [paper 실패, vinyl, plastic] 3회에서 '최대 3개 시도 완료'로 끝나 paper가 남았다.
        world = SimWorld()
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        n = {"paper": 0}

        def empty_paper_once(plan):
            if plan.target.material == "paper":
                n["paper"] += 1
                if n["paper"] == 1:
                    return False  # 빈손(물체는 원래 자리에 그대로)
            return world.on_success(plan)

        orch = OracleOrchestrator(arm, world.vision, settings=self.settings, success_fn=empty_paper_once)
        res = orch.run_round()
        self.assertEqual([p.material for p in res.picks], ["paper", "vinyl", "plastic", "paper"], res.log)
        self.assertTrue(res.picks[0].motion_ok)
        self.assertFalse(res.picks[0].success)
        self.assertFalse(res.picks[0].abandoned)
        self.assertEqual(res.n_success, 3)
        self.assertEqual(res.stop_reason, "목표 3개 성공 완료")

    def test_total_attempt_cap_counts_failures(self):
        # until_deadline=False(옛 총 시도 상한): 계속 실패하면 성공이 없어도 max_picks × MAX_OBJECT_ATTEMPTS에서 끝난다
        from dofbot_hybrid.orch_settings import MAX_OBJECT_ATTEMPTS

        world = SimWorld()
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        orch = OracleOrchestrator(arm, world.vision, settings=self.settings, success_fn=lambda _p: False)
        with patch_round_loop(False):
            res = orch.run_round(max_picks=1)
        self.assertEqual(len(res.picks), 1 * MAX_OBJECT_ATTEMPTS, res.log)
        self.assertEqual(res.n_success, 0)
        self.assertEqual(res.stop_reason, f"실패 포함 총 시도 {MAX_OBJECT_ATTEMPTS}회 도달(성공 0개)")
        self.assertTrue(world.vision())  # 물체는 남아 있다

    def test_endgame_guard_blocks_new_pick_when_remaining_time_short(self):
        from dofbot_hybrid.round_runner import _ENDGAME_MIN_REMAINING_S

        self.assertIsNotNone(_ENDGAME_MIN_REMAINING_S)  # configs/orchestrator.json endgame_min_remaining_s
        limit_s = self.settings.time_limit_s
        # 1) 바퀴 시작에서 남은 시간이 부족하면 비전·명령 없이 끝
        world = SimWorld()
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        ticks = iter([0.0, limit_s - _ENDGAME_MIN_REMAINING_S + 1.0, limit_s])
        orch = OracleOrchestrator(arm, world.vision, settings=self.settings, clock=lambda: next(ticks))
        res = orch.run_round()
        self.assertIn("엔드게임 보호", res.stop_reason)
        self.assertEqual(res.picks, [])
        self.assertEqual(arm.commands, [])
        # 2) 비전·계획에 시간이 걸려 실행 직전에 남은 시간이 부족해지면 새 집기를 보내지 않는다
        world2 = SimWorld()
        arm2 = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        now = {"t": 0.0}

        def slow_vision():
            now["t"] = limit_s - _ENDGAME_MIN_REMAINING_S + 1.0
            return world2.vision()

        orch2 = OracleOrchestrator(arm2, slow_vision, settings=self.settings, clock=lambda: now["t"])
        res2 = orch2.run_round()
        self.assertIn("엔드게임 보호", res2.stop_reason)
        self.assertEqual(res2.picks, [])
        self.assertEqual(arm2.commands, [])
        # 3) 끄면(None) 같은 남은 시간에서도 집기를 시작한다
        world3 = SimWorld()
        arm3 = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        late = limit_s - _ENDGAME_MIN_REMAINING_S + 1.0
        ticks3 = iter([0.0])
        orch3 = OracleOrchestrator(arm3, world3.vision, settings=self.settings, success_fn=world3.on_success,
                                   clock=lambda: next(ticks3, late))
        orch3.endgame_min_remaining_s = None
        self.assertEqual(orch3.run_round(max_picks=1).n_success, 1)

    def test_run_round_passes_round_deadline_to_execute(self):
        orch, _arm, _rec, _world = self.make(recorder=False, time_scale=FAST_SCALE)
        seen_deadlines = []
        orig_exec = orch.execute

        def spy_exec(plan, start, round_deadline=None):
            seen_deadlines.append(round_deadline)
            return orig_exec(plan, start, round_deadline=round_deadline)

        orch.execute = spy_exec  # type: ignore[method-assign]
        res = orch.run_round(max_picks=1)
        self.assertEqual(len(res.picks), 1)
        self.assertEqual(len(seen_deadlines), 1)
        self.assertIsNotNone(seen_deadlines[0])

    def test_run_real_round_after_pick_prior_same_xy_low_conf_and_stationary_cache(self):
        import numpy as np
        from dofbot_hybrid.live_detector import DetectionBatch
        from dofbot_hybrid.stage_plan import plan_pick

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_real_round.py"
        saved_env = dict(os.environ)
        saved_opener = urllib.request._opener  # type: ignore[attr-defined]
        try:
            spec = importlib.util.spec_from_file_location("run_real_round_trackb_test", script_path)
            assert spec is not None and spec.loader is not None
            rrr = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rrr)
        finally:
            os.environ.clear()
            os.environ.update(saved_env)
            urllib.request.install_opener(saved_opener)

        # 1) DROP_VERIFY_MIN_CONF=0.35: 0.40 신뢰도 안착 검출 통과
        self.assertAlmostEqual(rrr.DROP_VERIFY_MIN_CONF, 0.35, places=6)
        target = DetectedObject(1, "paper", 0.92, 0.0, 14.0, 4.8, 5.2, 3.6, "yolo_v10", "mound", 0.0)
        neighbor = DetectedObject(2, "paper", 0.90, 3.0, 14.0, 4.8, 5.2, 3.6, "yolo_v10", "mound", 0.0)
        plan = plan_pick(target, [target], self.settings.park_pose_deg, self.settings)
        tx, ty = plan.drop.target_xy_cm

        prev_batch = DetectionBatch(objects=[target, neighbor], boxes_px={}, crops_bgr={})
        placed_low_conf = DetectedObject(10, "paper", 0.40, tx, ty, 4.8, 5.2, 3.6, "yolo_v10", "mound", 0.0)
        # 직전 이웃(3.0, 14.0)이 여전히 원래 자리 반경 3.5cm 안에 있어도 prior_same_xy로 제외되어 verified=True
        v_batch = DetectionBatch(objects=[placed_low_conf, neighbor], boxes_px={}, crops_bgr={})
        verified, reason = rrr._evaluate_after_pick(v_batch, plan, prev_batch)
        self.assertTrue(verified, reason)

        # 대상 자체가 원래 자리(0.0, 14.0)에 남아 있으면 제외되지 않고 verified=False
        v_batch_unmoved = DetectionBatch(objects=[placed_low_conf, target, neighbor], boxes_px={}, crops_bgr={})
        verified_unmoved, reason_unmoved = rrr._evaluate_after_pick(v_batch_unmoved, plan, prev_batch)
        self.assertFalse(verified_unmoved, reason_unmoved)

        # 2) 정지 비전 캐시 TTL(1.2s) 재사용·만료·팔 이동 무효화(서명 보존 포함)
        now = {"t": 10.0}
        cache = rrr._StationaryVisionCache(ttl_s=1.2, clock=lambda: now["t"])
        dummy_frame = np.zeros((4, 4, 3), dtype=np.uint8)
        cache.store(dummy_frame, v_batch, {"paper"})
        now["t"] = 10.6
        f1, b1 = cache.consume_if_fresh({"paper"}, state_judge_enabled=False)
        self.assertIs(f1, dummy_frame)
        self.assertIs(b1, v_batch)
        # 1회 소비 후 비워짐
        f_empty, b_empty = cache.consume_if_fresh({"paper"}, state_judge_enabled=False)
        self.assertIsNone(f_empty)
        self.assertIsNone(b_empty)

        # TTL 초과 시 만료
        cache.store(dummy_frame, v_batch, {"paper"})
        now["t"] = 11.9
        f_exp, b_exp = cache.consume_if_fresh({"paper"}, state_judge_enabled=False)
        self.assertIsNone(f_exp)
        self.assertIsNone(b_exp)

        # 팔 이동 시 무효화 & inspect.signature 보존
        class DummyArm:
            def move(self, servo_deg, ms, *, tol_deg=None, max_corrections=None):
                return True

            def move_gripper(self, target_deg, ms):
                return True

            def move_stream(self, wps, ms_list, **kw):
                return True

        darm = DummyArm()
        rrr._attach_arm_move_invalidation(darm, cache.invalidate)
        inspect.signature(darm.move).bind((0.0,) * 6, 500, tol_deg=1.5, max_corrections=2)
        cache.store(dummy_frame, v_batch, {"paper"})
        darm.move((0.0,) * 6, 500)
        self.assertIsNone(cache.frame)
        cache.store(dummy_frame, v_batch, {"paper"})
        darm.move_gripper(40.0, 500)
        self.assertIsNone(cache.frame)
        cache.store(dummy_frame, v_batch, {"paper"})
        darm.move_stream([(0.0,) * 6], [500])
        self.assertIsNone(cache.frame)


class TestRoundLoopUntilDeadline(OrchestratorTestBase):
    """`round_loop.until_deadline=True` 새 규칙: 시간 초과·대상 없음 전 무한 루프, 제외 초기화, 고정 시계 안전."""

    def test_until_deadline_ignores_total_attempt_cap_and_stops_on_deadline(self):
        from dofbot_hybrid.orch_settings import MAX_OBJECT_ATTEMPTS

        world = SimWorld(SCENE[:1])
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        settings = replace(self.settings, time_limit_s=180.0)
        now = {"t": 0.0}

        def fail_and_advance(_plan):
            now["t"] += 40.0
            return False

        orch = OracleOrchestrator(
            arm, world.vision, settings=settings, success_fn=fail_and_advance, clock=lambda: now["t"]
        )
        res = orch.run_round(max_picks=1)
        self.assertGreater(len(res.picks), 1 * MAX_OBJECT_ATTEMPTS, res.log)
        self.assertEqual(res.n_success, 0)
        self.assertNotIn("실패 포함 총 시도", res.stop_reason)
        self.assertTrue("시간 제한" in res.stop_reason or "엔드게임 보호" in res.stop_reason, res.stop_reason)

    def test_until_deadline_resets_exclusions_and_retries_after_all_excluded(self):
        world = SimWorld(SCENE[:1])
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        now = {"t": 0.0}
        attempts = {"n": 0}

        def fail_twice_then_ok(plan):
            attempts["n"] += 1
            now["t"] += 1.0
            if attempts["n"] <= 2:
                return False
            return world.on_success(plan)

        orch = OracleOrchestrator(
            arm, world.vision, settings=self.settings, success_fn=fail_twice_then_ok, clock=lambda: now["t"]
        )
        res = orch.run_round(max_picks=1)
        self.assertEqual(res.n_success, 1, res.log)
        self.assertEqual(res.stop_reason, "목표 1개 성공 완료")
        self.assertEqual(len(res.picks), 3)
        self.assertTrue(any("제외 기억 초기화 1회째(남은 물체가 모두 제외됨)" in line for line in res.log), res.log)

    def test_until_deadline_fixed_clock_stops_without_infinite_loop_and_isolated_across_rounds(self):
        # (a) 모두 제외됨 + 고정 시계: 1회 초기화 후 같은 시계값에서 2번째 초기화를 막아 종료, 재실행에도 격리 유지
        world = SimWorld(SCENE[:1])
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        orch = OracleOrchestrator(
            arm, world.vision, settings=self.settings, success_fn=lambda _p: False, clock=lambda: 0.0
        )
        res1 = orch.run_round(max_picks=1)
        self.assertEqual(res1.stop_reason, "남은 대상 없음")
        self.assertEqual(sum("제외 기억 초기화" in line for line in res1.log), 1, res1.log)

        # 같은 인스턴스로 2판째 실행 시 이전 판의 last_reset_clock이 누수되지 않아야 한다
        res2 = orch.run_round(max_picks=1)
        self.assertEqual(res2.stop_reason, "남은 대상 없음")
        res2_only_log = res2.log[len(res1.log):]
        self.assertEqual(sum("제외 기억 초기화" in line for line in res2_only_log), 1, res2_only_log)

        # (b) 모두 계획 불가 + 고정 시계: 1회 초기화 후 무한 반복 없이 종료
        wide = replace(SCENE[0], width_cm=8.0, length_cm=8.0)
        arm_wide = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        orch_wide = OracleOrchestrator(arm_wide, lambda: [wide], settings=self.settings, clock=lambda: 0.0)
        res_wide = orch_wide.run_round(max_picks=1)
        self.assertEqual(res_wide.stop_reason, "계획 가능한 대상 없음")
        self.assertEqual(sum("제외 기억 초기화" in line for line in res_wide.log), 1, res_wide.log)

    def test_successful_placement_releases_only_plan_missed_spots(self):
        from dofbot_hybrid.round_runner import PickResult, _RoundMemory
        from dofbot_hybrid.stage_plan import plan_pick

        orch, _, _, _ = self.make(recorder=False, time_scale=FAST_SCALE)
        plan = plan_pick(SCENE[0], SCENE, self.settings.park_pose_deg, self.settings)
        mem = _RoundMemory()
        spot_plan = ("vinyl", 1, 2)
        spot_exec = ("plastic", 3, 4)
        mem.plan_missed_spots.add(spot_plan)
        mem.plan_failures[spot_plan] = 2
        mem.missed_spots.update((spot_plan, spot_exec))

        res = PickResult(
            success=True,
            track_id=SCENE[0].track_id,
            material=SCENE[0].material,
            reason="완료",
            moves_done=1,
            moves_total=1,
            motion_ok=True,
        )
        stop_reason = orch._record_outcome(plan, res, mem)
        self.assertEqual(stop_reason, "")
        self.assertNotIn(spot_plan, mem.missed_spots)
        self.assertNotIn(spot_plan, mem.plan_missed_spots)
        self.assertEqual(mem.plan_failures, {})
        self.assertIn(spot_exec, mem.missed_spots)

    def test_until_deadline_stops_immediately_when_no_visible_candidates(self):
        arm_empty = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        orch_empty = OracleOrchestrator(arm_empty, lambda: [], settings=self.settings)
        res_empty = orch_empty.run_round(max_picks=1)
        self.assertEqual(res_empty.stop_reason, "남은 대상 없음")
        self.assertFalse(any("제외 기억 초기화" in line for line in res_empty.log), res_empty.log)

        sx, sy = self.settings.sheet_centers_cm["paper"]
        on_sheet = replace(SCENE[0], x_cm=sx, y_cm=sy)
        arm_sheet = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        orch_sheet = OracleOrchestrator(arm_sheet, lambda: [on_sheet], settings=self.settings)
        res_sheet = orch_sheet.run_round(max_picks=1)
        self.assertEqual(res_sheet.stop_reason, "남은 대상 없음")
        self.assertFalse(any("제외 기억 초기화" in line for line in res_sheet.log), res_sheet.log)


if __name__ == "__main__":
    unittest.main()

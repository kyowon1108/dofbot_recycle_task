"""단계 2·3(집기·놓기 계획, `stage_plan.py`·`orch_settings.py`) 시험: 집게 각·표준 phase 순서·속도 규칙·깊은 패드 파지.

원본 `tests/test_orchestrator.py`(2026-12-08 단계 모듈 분리 전)에서 시험 본문을 바꾸지 않고 옮겼다.
공용 장면·모의 세계·녹화기·기반 클래스는 `tests/_orch_helpers.py`. Pi·로봇팔·카메라 미접속(네트워크 시도 시 실패).
실행: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $PY -m pytest -q -p no:cacheprovider tests/test_stage_plan.py   (Mac Python 3.12)
"""

import math
import sys
import unittest
from unittest import mock
from dataclasses import replace
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:  # pytest --import-mode=importlib처럼 tests 폴더를 경로에 넣지 않는 실행기 대비
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import OrchestratorTestBase, SCENE  # noqa: E402  (src 경로도 여기서 추가)

from dofbot_hybrid.collector import STANDARD_PHASES  # noqa: E402
from dofbot_hybrid.config import load_arm_limits  # noqa: E402
from dofbot_hybrid.kinematics import pad_center_cm, servo_to_real, solve_continuous_pitch  # noqa: E402
from dofbot_hybrid.orchestrator import (  # noqa: E402
    J2_GRAVITY_DROOP_DEG,
    PlanError,
    close_angle_for_width,
    finger_gap_cm,
    move_ms,
    plan_pick,
)
from dofbot_hybrid.placement import DEFAULT_GRIPPER_OPEN_DEG, gripper_open_deg, plan_center_drop  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402
from dofbot_hybrid import stage_plan  # noqa: E402
from dofbot_hybrid.config import load_json_config  # noqa: E402
from dofbot_hybrid.safety import check_segment  # noqa: E402
from dofbot_hybrid.stage_plan import RepositionRequired, plan_pick_with_fallback, plan_regrasp  # noqa: E402


class TestGripperOpenAngle(unittest.TestCase):

    def test_reads_park_pose_j6_with_40_default(self):
        self.assertEqual(gripper_open_deg({"park_pose_deg": [170, 150, 10, 10, 86, 40.0]}), 40.0)
        self.assertEqual(gripper_open_deg({"park_pose_deg": [170, 150, 10, 10, 86, 35.5]}), 35.5)
        self.assertEqual(gripper_open_deg({}), DEFAULT_GRIPPER_OPEN_DEG)
        self.assertEqual(gripper_open_deg({"park_pose_deg": [170, 150]}), 40.0)
        with self.assertRaises(ValueError):  # J6 한계 [5, 165] 밖은 조용히 자르지 않음
            gripper_open_deg({"park_pose_deg": [170, 150, 10, 10, 86, 4.0]})
        # 실제 설정 파일 값과 일치
        self.assertEqual(gripper_open_deg(), float(load_arm_limits()["park_pose_deg"][5]))

    def test_drop_plan_uses_open_angle_for_release_and_retreat(self):
        grasp = solve_continuous_pitch(-10.0, 17.0, 1.8, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(grasp)
        for open_deg in (40.0, None):
            plan = plan_center_drop("paper", grasp.servo_deg, open_deg=open_deg)
            self.assertTrue(plan.ok, plan.reason)
            expect = 40.0 if open_deg is not None else gripper_open_deg()
            self.assertEqual(plan.gripper_open_deg, expect)
            self.assertEqual(plan.waypoints_servo[3][5], expect)  # 후퇴 자세 J6
            self.assertEqual(plan.drop_open_servo[5], expect)
            self.assertEqual(tuple(plan.drop_open_servo[:5]), tuple(plan.waypoints_servo[2][:5]))
            self.assertEqual(len(plan.waypoints_servo), 4)  # 기존 계약 유지


class TestPlanning(OrchestratorTestBase):

    def test_close_angle_rule(self):
        # 폭×0.75 간격, 좁을수록 더 닫힘, 열림 각 간격(≈5.82cm) 이상은 거부
        self.assertGreater(close_angle_for_width(2.0, 0.75), close_angle_for_width(4.8, 0.75))
        self.assertAlmostEqual(finger_gap_cm(close_angle_for_width(4.8, 0.75)), 3.6, delta=0.05)
        with self.assertRaises(ValueError):
            close_angle_for_width(9.0, 0.75)

    def test_plan_has_standard_phase_order_and_gripper_angles(self):
        plan = plan_pick(SCENE[0], SCENE, self.settings.park_pose_deg, self.settings)
        phases = [s.phase for s in plan.steps]
        dedup = [p for i, p in enumerate(phases) if i == 0 or phases[i - 1] != p]
        self.assertEqual(tuple(dedup), STANDARD_PHASES)
        by_label = {s.label: s.servo_deg for s in plan.steps}
        open_deg = self.settings.open_deg
        self.assertEqual(by_label["위 대기"][5], open_deg)
        self.assertEqual(by_label["집기 하강"][5], open_deg)
        self.assertEqual(by_label["집게 닫기"][5], plan.close_deg)
        self.assertGreater(plan.close_deg, open_deg + 3.0)
        # 닫기는 J5 각도를 유지하며 J1·J2~J4 팔 보상으로 패드 중심을 고정한다(레거시 close_comp 규약)
        self.assertAlmostEqual(by_label["집게 닫기"][0], by_label["집기 하강"][0], delta=0.5)
        self.assertAlmostEqual(by_label["집게 닫기"][4], by_label["집기 하강"][4], places=2)
        pad_open = pad_center_cm(servo_to_real(by_label["집기 하강"]), 1.46)
        pad_closed = pad_center_cm(servo_to_real(by_label["집게 닫기"]), 1.50)
        self.assertLess(math.hypot(pad_open[0] - pad_closed[0], pad_open[1] - pad_closed[1]), 0.6)
        self.assertLess(abs(pad_open[2] - pad_closed[2]), 0.6)
        self.assertGreaterEqual(plan.grasp.pad_low_cm, 0.45)
        self.assertEqual(by_label["집게 열기"][5], open_deg)
        self.assertEqual(plan.steps[-1].servo_deg, tuple(self.settings.park_pose_deg))
        # 이웃 = 대상 제외 2개
        self.assertEqual({o.name for o in plan.neighbors}, {"vinyl#2", "plastic#3"})

    def test_too_wide_object_is_rejected(self):
        wide = replace(SCENE[0], width_cm=7.5, length_cm=7.0)
        with self.assertRaises(PlanError):
            plan_pick(wide, (wide,), self.settings.park_pose_deg, self.settings)

    def test_move_ms_follows_server_speed_rule(self):
        park = self.settings.park_pose_deg
        self.assertEqual(move_ms(park, park, self.settings), self.settings.move_min_ms)
        goal = tuple(park[:5]) + (park[5] + 80.0,)
        self.assertEqual(move_ms(park, goal, self.settings), int(80 * self.settings.ms_per_deg) + self.settings.move_extra_ms)


class TestPlanPickGraspDepth(OrchestratorTestBase):
    """`plan_pick` 근·원거리 종이·비닐 파지 깊이와 닫기 경로(처짐 포함) 회귀."""

    def test_plan_pick_close_radius_paper_pregrasp_pad_offset_fallback(self) -> None:
        paper = DetectedObject(4, "paper", 0.93, 1.63, 10.74, 5.06, 5.36, 3.78, "yolo_v10", "mound", 0.0)
        plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)
        self.assertEqual(plan.strategy_primitive, "center_enclose")
        self.assertGreaterEqual(plan.pregrasp.pad_low_cm, paper.height_cm + 1.0)
        self.assertLessEqual(plan.grasp.tip_cm[2], 0.65)
        self.assertGreaterEqual(plan.grasp.pad_low_cm, 0.40)
        self.assertGreaterEqual(plan.close_deg, 130.0)

    def test_far_paper_and_vinyl_use_deep_full_pad_grasp(self) -> None:
        paper_far = DetectedObject(2, "paper", 0.94, 6.14, 18.99, 4.95, 5.45, 3.7, "yolo_v10", "mound", 0.0)
        p_paper = plan_pick(paper_far, [paper_far], self.settings.park_pose_deg, self.settings)
        self.assertLessEqual(p_paper.grasp.tip_cm[2], 0.80)
        self.assertGreaterEqual(p_paper.grasp.pad_low_cm, 0.40)

        vinyl_far = DetectedObject(3, "vinyl", 0.94, -9.68, 17.94, 6.76, 14.76, 2.21, "yolo_v10", "flat", 64.0)
        p_vinyl = plan_pick(vinyl_far, [vinyl_far], self.settings.park_pose_deg, self.settings)
        self.assertLessEqual(p_vinyl.grasp.tip_cm[2], self.settings.vinyl_aligned_max_closed_tip_z_cm)
        self.assertGreaterEqual(p_vinyl.grasp.pad_low_cm, 0.48)

    def test_near_radius_vinyl_deep_grasp(self) -> None:
        v_near = DetectedObject(1, "vinyl", 0.94, -1.37, 11.34, 6.75, 14.09, 2.21, "yolo_v10", "flat", 0.0)
        plan = plan_pick(v_near, [v_near], self.settings.park_pose_deg, self.settings)
        self.assertLessEqual(plan.grasp.tip_cm[2], 0.85)
        self.assertGreaterEqual(plan.grasp.pad_low_cm, 0.40)

    def test_elongated_vinyl_prefers_short_axis_aligned_j5_with_deep_close(self) -> None:
        from dofbot_hybrid.grasp_strategy import select_grasp_strategy
        from dofbot_hybrid.safety import check_segment

        gap = finger_gap_cm(self.settings.open_deg)
        live_vinyl = DetectedObject(1, "vinyl", 0.94, 2.99, 19.16, 7.24, 13.75, 2.21, "yolo_v10", "flat", -122.99)
        far_vinyl = DetectedObject(3, "vinyl", 0.94, -9.68, 17.94, 6.76, 14.76, 2.21, "yolo_v10", "flat", 64.0)
        max_tip = self.settings.vinyl_aligned_max_closed_tip_z_cm
        for v_obj, max_tip_z in ((live_vinyl, max_tip), (far_vinyl, max_tip)):
            spec = select_grasp_strategy(
                v_obj,
                open_gap_cm=gap,
                material_cfg=self.settings.materials["vinyl"],
                profile=self.settings.profile,
                default_j5_deg=self.settings.default_j5_deg,
            )
            self.assertIsNotNone(spec)
            plan = plan_pick(v_obj, [v_obj], self.settings.park_pose_deg, self.settings)
            self.assertIn(round(plan.grasp.real_deg[4], 2), spec.j5_candidates[: spec.n_aligned_j5])
            self.assertNotAlmostEqual(plan.grasp.real_deg[4], 90.0, delta=5.0)
            self.assertLessEqual(plan.grasp.tip_cm[2], max_tip_z)
            self.assertGreaterEqual(plan.grasp.pad_low_cm, 0.48)

            # 실기 하강 직후 J2 처짐(J2_GRAVITY_DROOP_DEG, README §4 |ΔJ2|≤0.94°)에서 첫 닫기 목표(중간 닫기 있으면 그것)까지
            # 서버와 같은 201점(200구간) 경로 검사로 바닥 0.20cm 아래로 꺼지지 않는지 검증(12-08 실기 400 회귀)
            approach_q = next(s for s in plan.steps if s.label == "집기 하강").servo_deg
            drooped = list(approach_q)
            drooped[1] += J2_GRAVITY_DROOP_DEG
            first_grasp = next(s for s in plan.steps if s.phase == "grasp")
            rep_droop = check_segment(drooped, first_grasp.servo_deg, steps=201, profile=self.settings.profile)
            self.assertTrue(rep_droop.ok, rep_droop.reason)


# 보수 프로필은 '집기 IK 해 없음', 확장 프로필은 성공하는 원거리 위치(종이공, r=28.0cm)
FAR_PAPER = DetectedObject(1, "paper", 0.9, 0.0, 28.0, 4.8, 5.2, 3.6, "yolo_v10", "mound", 90.0)
# 빈손 재파지 시험용 누운 야쿠르트(center_enclose, 닫기 >= EMPTY_CLOSE_MIN_CMD_DEG)
LYING_YAKULT = DetectedObject(1, "plastic", 0.95, 5.9, 20.12, 4.33, 9.0, 3.95, "yolo_v10", "lying", 65.0)


class TestPlanFallbacks(OrchestratorTestBase):
    """프로필 폴백(바깥)·전략 폴백(안쪽)·재파지 계획·처짐 상수 config·IK 후보 상한 조기 종료 회귀."""

    def test_droop_constant_comes_from_config_and_reaches_close_path(self):
        cfg = load_json_config("orchestrator.json")
        self.assertEqual(self.settings.j2_gravity_droop_deg, float(cfg["j2_gravity_droop_deg"]))
        self.assertAlmostEqual(self.settings.j2_gravity_droop_deg, -0.94)
        seen = []
        real = stage_plan._plan_close_path

        def spy(*a, **k):
            seen.append(k.get("droop_deg", a[5] if len(a) > 5 else None))
            return real(*a, **k)

        st = replace(self.settings, j2_gravity_droop_deg=-0.5)
        with mock.patch.object(stage_plan, "_plan_close_path", side_effect=spy):
            plan_pick(SCENE[0], SCENE, st.park_pose_deg, st)
        self.assertTrue(seen)
        self.assertTrue(all(abs(float(v) + 0.5) < 1e-9 for v in seen), seen)

    def test_strategy_fallback_tries_next_primitive_and_reports_all(self):
        real_select = stage_plan.select_grasp_strategy
        calls = []

        def fake_select(obj, **kw):
            calls.append(tuple(kw.get("exclude_primitives") or ()))
            spec = real_select(obj, **kw)
            if "rim_pinch" not in calls[-1]:  # 첫 전략: 닿지 않는 곳의 림 핀치 → 계획 실패
                return replace(spec, grasp_primitive="rim_pinch", target_xy_cm=(60.0, 60.0))
            return spec

        paper = SCENE[0]
        with mock.patch.object(stage_plan, "select_grasp_strategy", side_effect=fake_select):
            plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)
        self.assertEqual(plan.strategy_primitive, "center_enclose")
        self.assertEqual(calls, [(), ("rim_pinch",)])
        self.assertIn("전략 폴백", plan.plan_note)
        self.assertIn("rim_pinch:", plan.plan_note)

        # 다음 전략도 실패하면 시도한 전략과 사유가 모두 오류에 남는다
        def fake_select_all_far(obj, **kw):
            ex = tuple(kw.get("exclude_primitives") or ())
            spec = real_select(obj, **kw)
            prim = "rim_pinch" if "rim_pinch" not in ex else ("taper_body_enclose" if "taper_body_enclose" not in ex else None)
            if prim is None:
                return None  # 선택기: 남은 전략 없음
            return replace(spec, grasp_primitive=prim, target_xy_cm=(60.0, 60.0))

        with mock.patch.object(stage_plan, "select_grasp_strategy", side_effect=fake_select_all_far):
            with self.assertRaises(PlanError) as cm:
                plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)
        msg = str(cm.exception)
        self.assertIn("전략 2개 모두 실패", msg)
        self.assertIn("rim_pinch:", msg)
        self.assertIn("taper_body_enclose:", msg)
        self.assertIn("다음 전략 없음", msg)

    def test_strategy_fallback_reposition_comes_after_direct_strategies(self):
        real_select = stage_plan.select_grasp_strategy

        def fake_select(obj, **kw):
            spec = real_select(obj, **kw)
            if not kw.get("exclude_primitives"):
                return replace(spec, grasp_primitive="rim_pinch", target_xy_cm=(60.0, 60.0))
            return replace(spec, grasp_primitive="reposition", reason="시험 재배치")

        paper = SCENE[0]
        with mock.patch.object(stage_plan, "select_grasp_strategy", side_effect=fake_select):
            with self.assertRaises(RepositionRequired) as cm:
                plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)
        self.assertIn("직접 파지 계획 실패", cm.exception.spec.reason)
        self.assertIn("rim_pinch:", cm.exception.spec.reason)

    def test_profile_fallback_only_for_ik_failures_and_recorded(self):
        from dofbot_hybrid import config
        from dofbot_hybrid.kinematics import clear_ik_memo

        st = self.settings
        self.assertEqual(st.profile, "conservative")
        self.assertEqual(st.profile_fallback_server_check_profile, "conservative")
        # conservative 부하(80*0.985=78.8)·J3/J4(-25°) 완화와 무관하게 폴백·서버 등가 검사 계약을 격리 검증한다.
        orig_limits = config.load_arm_limits()
        cons_limits = list(orig_limits["profiles"]["conservative"]["limits"])
        cons_limits[2] = [0, 170]
        cons_limits[3] = [0, 170]
        legacy_limits = {
            **orig_limits,
            "profiles": {
                **orig_limits["profiles"],
                "conservative": {
                    **orig_limits["profiles"]["conservative"],
                    "limits": cons_limits,
                    "max_shoulder_load": 70.0,
                    "ik_load_ratio": 0.93,
                },
            },
        }
        clear_ik_memo()
        try:
            with mock.patch.object(config, "load_arm_limits", return_value=legacy_limits):
                with self.assertRaises(PlanError) as cm:
                    plan_pick(FAR_PAPER, [FAR_PAPER], st.park_pose_deg, st)
                self.assertIn("IK 해 없음", str(cm.exception))
                # 기본 설정(server_check=conservative) → 서버가 거부할 폴백 계획(J3/J4<0·부하 초과 등)은 버린다
                with self.assertRaises(PlanError) as cm2:
                    plan_pick_with_fallback(FAR_PAPER, [FAR_PAPER], st.park_pose_deg, st)
                self.assertIn("프로필 폴백 실패", str(cm2.exception))
                self.assertIn("서버 등가 검사", str(cm2.exception))

                # server_check=None이면 extended_verified 폴백 계획을 그대로 돌려준다
                plan = plan_pick_with_fallback(
                    FAR_PAPER, [FAR_PAPER], st.park_pose_deg, replace(st, profile_fallback_server_check_profile=None)
                )
                self.assertEqual(plan.profile, "extended_verified")
                self.assertIn("프로필 폴백 conservative→extended_verified", plan.plan_note)

                # 폴백 끔 → 원래 실패 그대로
                with self.assertRaises(PlanError):
                    plan_pick_with_fallback(FAR_PAPER, [FAR_PAPER], st.park_pose_deg, replace(st, profile_fallbacks=()))
                # IK 계열이 아닌 실패(폭 초과)는 폴백하지 않는다
                wide = replace(SCENE[0], width_cm=8.0, length_cm=8.0)
                with mock.patch.object(stage_plan, "plan_pick", wraps=stage_plan.plan_pick) as spy:
                    with self.assertRaises(PlanError):
                        plan_pick_with_fallback(wide, [wide], st.park_pose_deg, st)
                self.assertEqual(spy.call_count, 1)
        finally:
            clear_ik_memo()

    def test_regrasp_variants_replan_with_all_checks(self):
        st = self.settings
        plan = plan_pick(LYING_YAKULT, [LYING_YAKULT], st.park_pose_deg, st)
        close_step = [s for s in plan.steps if s.phase == "grasp"][-1]
        current = tuple(close_step.servo_deg[:5]) + (float(plan.close_deg),)
        used = float(plan.grasp.real_deg[4])
        variants = {str(v["name"]): v for v in st.regrasp_variants}

        nxt = plan_regrasp(plan, current, st, variants["next_j5"])
        new_j5 = float(nxt.grasp.real_deg[4])
        self.assertGreater(abs(((new_j5 - used + 90.0) % 180.0) - 90.0), 0.5)  # 같은 손가락 선(180° 차이)도 아님
        self.assertEqual(nxt.regrasp_variant, "next_j5")
        labels = [s.label for s in nxt.steps]
        self.assertEqual(labels[:2], ["재파지 상승", "재파지 열기"])
        self.assertIn("재파지 하강", labels)
        self.assertTrue(all(s.phase == "grasp" for s in nxt.steps if s.label.startswith("재파지")))
        # 누운 물체 놓기의 선택 단계 '손가락 빼기(집게 축 방향)'는 IK가 풀릴 때만 생긴다.
        self.assertEqual([s.phase for s in nxt.steps
                          if not s.label.startswith("재파지") and not s.label.startswith("손가락 빼기")][-6:],
                         ["lift", "carry", "drop", "drop", "retreat", "retreat"])
        self.assertAlmostEqual(nxt.steps[0].servo_deg[5], current[5])  # 닫힌 채 들어 올린다
        # 재파지 상승·열기 구간도 계획 프로필의 구간 검사를 통과한다
        prev = current
        for step in nxt.steps[:2]:
            self.assertTrue(check_segment(prev, step.servo_deg, (), profile=nxt.profile).ok)
            prev = tuple(step.servo_deg)

        adv = plan_regrasp(plan, current, st, variants["advance"])
        self.assertGreater(math.hypot(*adv.grasp_tip_cm[:2]), math.hypot(*plan.grasp_tip_cm[:2]))
        with self.assertRaises(PlanError) as cm:  # 패드를 더 낮출 IK 해가 없으면 계획 함수가 거부한다(지름길 없음)
            plan_regrasp(plan, current, st, {"name": "too_low", "pad_z_delta_cm": -5.0})
        self.assertIn("재파지(too_low)", str(cm.exception))

    def test_ik_candidate_cap_early_stop_keeps_results(self):
        st = self.settings
        objs = list(SCENE) + [
            LYING_YAKULT,
            DetectedObject(9, "vinyl", 0.9, -6.0, 24.0, 7.0, 10.0, 2.21, "yolo_v10", "flat", 30.0),
            DetectedObject(9, "paper", 0.9, 10.0, 22.0, 4.8, 5.2, 3.6, "yolo_v10", "mound", 0.0),
        ]
        for obj in objs:
            with self.subTest(obj=obj.material, x=obj.x_cm, y=obj.y_cm):
                fast = plan_pick(obj, [obj], st.park_pose_deg, st)
                with mock.patch.object(stage_plan, "_later_tiers_cannot_rank", return_value=False):
                    full = plan_pick(obj, [obj], st.park_pose_deg, st)
                self.assertEqual([s.servo_deg for s in fast.steps], [s.servo_deg for s in full.steps])

    def test_plan_close_path_checks_drooped_mid_to_closed(self):
        paper = SCENE[0]
        plan = plan_pick(paper, [paper], self.settings.park_pose_deg, self.settings)
        open_q = next(s for s in plan.steps if s.label == "집기 하강").servo_deg
        closed_q = [s for s in plan.steps if s.phase == "grasp"][-1].servo_deg
        mid_sol = stage_plan.solve_continuous_pitch(
            paper.x_cm, paper.y_cm, plan.grasp_pad_z_cm,
            profile=self.settings.profile,
            j5_deg=plan.grasp.real_deg[4],
            gripper_deg=0.5 * (plan.open_deg + plan.close_deg),
        )
        self.assertIsNotNone(mid_sol)
        calls = []
        real_check = stage_plan._check

        def spy_check(label, a, b, *args, **kwargs):
            calls.append((label, tuple(round(float(v), 3) for v in a)))
            if label == "처짐 시작→집게 닫기":
                raise stage_plan.PlanError("강제 바닥 여유 위반")
            return real_check(label, a, b, *args, **kwargs)

        with mock.patch.object(stage_plan, "_check", side_effect=spy_check):
            mid_q = stage_plan._plan_close_path(
                open_q,
                closed_q,
                (),
                self.settings.profile,
                lambda: mid_sol,
                -0.94,
                droop_j34_deg=(-0.64, -0.66),
            )
        self.assertIsNotNone(mid_q)
        mid_droop = [a for lbl, a in calls if lbl == "처짐 중간→집게 마무리 닫기"]
        self.assertEqual(len(mid_droop), 1)
        self.assertAlmostEqual(mid_droop[0][1], round(mid_q[1] - 0.94, 3), places=2)
        self.assertAlmostEqual(mid_droop[0][2], round(mid_q[2] - 0.64, 3), places=2)
        self.assertAlmostEqual(mid_droop[0][3], round(mid_q[3] - 0.66, 3), places=2)

    def test_paper_behind_placed_vinyl_uses_vertical_pitch_instead_of_air_grasp(self):
        # 20261208_030532_paper 실기 회귀: 초록 색종이 위 vinyl#1 이웃 때문에
        # 종이공이 pad_z=3.00/tip_z=2.13 허공으로 뜨지 않고 수직 피치로 1.30cm 이하 깊은 파지를 찾는다.
        vinyl1 = DetectedObject(1, "vinyl", 0.94, 11.29, 10.12, 7.75, 13.52, 2.21, "yolo_v10", "flat", -121.7)
        paper2 = DetectedObject(2, "paper", 0.94, 8.14, 19.63, 4.88, 5.25, 3.65, "yolo_v10", "mound", -36.98)
        plastic3 = DetectedObject(3, "plastic", 0.93, -2.69, 28.53, 4.08, 7.86, 8.4, "yolo_v10", "standing", -1.09)
        plastic4 = DetectedObject(4, "plastic", 0.92, -12.74, 7.82, 6.23, 6.77, 5.84, "yolo_v10", "lying", -34.92)
        plan = plan_pick(paper2, [vinyl1, paper2, plastic3, plastic4], self.settings.park_pose_deg, self.settings)
        self.assertLessEqual(plan.grasp.tip_cm[2], 1.55)
        self.assertLessEqual(plan.grasp_pad_z_cm, 2.10)
        self.assertGreaterEqual(plan.grasp.pad_low_cm, 0.48)

    def test_near_radius_below_10cm_uses_inward_tilt_under_conservative(self):
        from dofbot_hybrid.ik_pair_solver import CONSERVATIVE_MIN_J34_DEG
        from dofbot_hybrid.kinematics import solve_continuous_pitch
        from dofbot_hybrid.safety import check_pose

        sol = solve_continuous_pitch(
            0.0, 9.0, 2.0, profile="conservative", j5_deg=90.0, gripper_deg=40.0,
            min_servo_j34_deg=CONSERVATIVE_MIN_J34_DEG,
        )
        self.assertIsNotNone(sol)
        self.assertLess(sol.signed_tilt_deg, 0.0)
        self.assertGreaterEqual(sol.servo_deg[2], 0.0)
        self.assertGreaterEqual(sol.servo_deg[3], 0.0)
        self.assertTrue(check_pose(sol.servo_deg, profile="conservative").ok)

        paper_near = DetectedObject(1, "paper", 0.94, 0.0, 9.5, 4.8, 5.2, 3.6, "yolo_v10", "mound", 0.0)
        plan = plan_pick(paper_near, [paper_near], self.settings.park_pose_deg, self.settings)
        self.assertEqual(plan.strategy_primitive, "center_enclose")
        self.assertGreaterEqual(plan.grasp.servo_deg[2], 0.0)
        self.assertGreaterEqual(plan.grasp.servo_deg[3], 0.0)

    def test_near_radius_8cm_succeeds_under_extended_verified(self):
        from dataclasses import replace

        paper_8 = DetectedObject(1, "paper", 0.94, 0.0, 8.0, 4.8, 5.2, 3.6, "yolo_v10", "mound", 0.0)
        ext_settings = replace(self.settings, profile="extended_verified")
        plan = plan_pick(paper_8, [paper_8], ext_settings.park_pose_deg, ext_settings)
        self.assertEqual(plan.strategy_primitive, "center_enclose")
        self.assertEqual(plan.profile, "extended_verified")

    def test_lying_yogurt_cup_flanged_footprint_uses_taper_body_enclose(self):
        cx, cy, l = 0.0, 16.5, 9.27
        fp = [
            [cx - l / 2, cy - 5.07 / 2],
            [cx + l / 2 - 1.2, cy - 5.75 / 2],
            [cx + l / 2, cy - 6.58 / 2],
            [cx + l / 2, cy + 6.58 / 2],
            [cx + l / 2 - 1.2, cy + 5.75 / 2],
            [cx - l / 2, cy + 5.07 / 2],
        ]
        cup = DetectedObject(1, "plastic", 0.94, cx, cy, 5.91, l, 5.51, "yolo_v10", "lying", 90.0)
        plan = plan_pick(
            cup,
            [cup],
            self.settings.park_pose_deg,
            self.settings,
            allow_rim_pinch=True,
            allow_reposition=False,
            footprint_cm=fp,
        )
        self.assertEqual(plan.strategy_primitive, "taper_body_enclose")

    def test_next_j5_regrasp_prefers_near_j5_over_180deg_flip_when_n_aligned_drops_to_zero(self):
        st = self.settings
        plan = plan_pick(LYING_YAKULT, [LYING_YAKULT], st.park_pose_deg, st)
        assert plan.spec is not None
        # strict_j5 + primary 2개(8.2°, 188.2°)가 모두 _same_jaw_line으로 제거되어 n_aligned=0이 되는 상황 재현:
        # 정렬 후보 뒤에 ±8° 미세 편차가 8.2°쪽(0.2°, 16.2°) 먼저, 188.2°쪽(180.2°, 196.2°) 나중에 온다.
        used_j5 = 188.2
        spec_with_180 = replace(
            plan.spec,
            j5_candidates=(8.2, 188.2, 0.2, 16.2, 180.2, 196.2),
            recommended_j5_deg=188.2,
            n_aligned_j5=2,
            strict_j5=True,
        )
        grasp_188 = replace(
            plan.grasp,
            real_deg=tuple(plan.grasp.real_deg[:4]) + (used_j5,) + tuple(plan.grasp.real_deg[5:]),
        )
        plan_188 = replace(plan, spec=spec_with_180, grasp=grasp_188)
        close_step = [s for s in plan.steps if s.phase == "grasp"][-1]
        current = tuple(close_step.servo_deg[:5]) + (float(plan.close_deg),)
        variant_next = next(v for v in st.regrasp_variants if v.get("name") == "next_j5")

        nxt = plan_regrasp(plan_188, current, st, variant_next)
        new_j5 = float(nxt.grasp.real_deg[4])
        # ~188° 역방향 회전(0.2°/16.2°)이 아니라 직전 J5(188.2°) 근처(180.2°/196.2°)를 골라야 한다
        self.assertLess(abs(new_j5 - used_j5), 30.0)
        self.assertGreater(abs(((new_j5 - used_j5 + 90.0) % 180.0) - 90.0), 0.5)

        # 비-strict 일반 물체에서도 n_aligned=0이 되면 가장 가까운 J5 후보를 우선한다
        paper = SCENE[0]
        p_plan = plan_pick(paper, [paper], st.park_pose_deg, st)
        assert p_plan.spec is not None
        p_used = 185.0
        p_spec = replace(
            p_plan.spec,
            j5_candidates=(185.0, 45.0, 90.0, 135.0, 180.0),
            recommended_j5_deg=185.0,
            n_aligned_j5=1,
            strict_j5=False,
        )
        p_grasp = replace(
            p_plan.grasp,
            real_deg=tuple(p_plan.grasp.real_deg[:4]) + (p_used,) + tuple(p_plan.grasp.real_deg[5:]),
        )
        p_plan_185 = replace(p_plan, spec=p_spec, grasp=p_grasp)
        p_close = [s for s in p_plan.steps if s.phase == "grasp"][-1]
        p_cur = tuple(p_close.servo_deg[:5]) + (float(p_plan.close_deg),)
        p_nxt = plan_regrasp(p_plan_185, p_cur, st, variant_next)
        self.assertLess(abs(float(p_nxt.grasp.real_deg[4]) - p_used), 60.0)


if __name__ == "__main__":
    unittest.main()

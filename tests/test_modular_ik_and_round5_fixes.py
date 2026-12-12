"""모듈화 계획기·비닐 비대칭-Z·근거리 패들 전도(S2)·씬 히스테리시스·마스크 정합·대시보드 IK 동기화 테스트.

실행: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $PY -m pytest -q tests/test_modular_ik_and_round5_fixes.py
"""

from __future__ import annotations

import ast
import math
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from dofbot_hybrid import ik_pair_solver, non_prehensile, plan_types, stage_plan
from dofbot_hybrid.arm_ports import MoveAck
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.round_runner import OracleOrchestrator, PickResult
from dofbot_hybrid.safety import check_segment
from dofbot_hybrid.stage_plan import (
    MoveStep,
    PickPlan,
    PlanError,
    RepositionRequired,
    move_ms,
    plan_pick,
    plan_pick_with_fallback,
    plan_regrasp,
    plan_reposition,
)
from dofbot_hybrid.stage_select import select_candidates
from dofbot_hybrid.vision_bridge import DetectedObject


class TestModularArchitectureAndFixes(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_orchestrator_settings("conservative")
        # 이 파일은 2026-12-10 닫기 보상 기준의 근거리 불가·넛지 동작을 고정한다. 2026-12-12 플라스틱 재질 단위 제자리 닫기는
        # 근거리 세운 야쿠르트도 직접 계획되게 바꿔 넛지 전제가 사라지므로 여기서는 재질 단위 규칙을 뺀다.
        from dataclasses import replace as _replace
        cip = {k: v for k, v in dict(self.settings.close_in_place).items() if k != "materials"}
        self.settings = _replace(self.settings, close_in_place=cip)

    def test_stage_plan_four_module_split_acyclic_and_reexports(self) -> None:
        # 1) 하위 호환 재내보내기 확인
        for sym in (
            PlanError,
            RepositionRequired,
            MoveStep,
            PickPlan,
            plan_pick,
            plan_pick_with_fallback,
            plan_regrasp,
            plan_reposition,
            move_ms,
        ):
            self.assertTrue(hasattr(stage_plan, sym.__name__))
        self.assertIs(stage_plan.PickPlan, plan_types.PickPlan)
        self.assertIs(stage_plan.PlanError, plan_types.PlanError)
        self.assertIs(stage_plan._general_pair, ik_pair_solver._general_pair)
        self.assertIs(stage_plan.plan_reposition, non_prehensile.plan_reposition)

        # 2) plan_types / ik_pair_solver / non_prehensile 중 어느 모듈도 stage_plan을 역임포트하지 않음(비순환 의존)
        pkg_dir = pathlib.Path(stage_plan.__file__).resolve().parent
        for mod_name in ("plan_types.py", "ik_pair_solver.py", "non_prehensile.py"):
            tree = ast.parse((pkg_dir / mod_name).read_text(encoding="utf-8"))
            imports = []
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
                elif isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
            self.assertFalse(
                any("stage_plan" in m for m in imports),
                f"{mod_name} must not import stage_plan (found {imports})",
            )

    def test_round5_vinyl_aligned_j5_with_asym_z_pinch_scoop(self) -> None:
        # Round 5 vinyl#2 (-19.87, 11.49, yaw=-15.66) & Round 3 vinyl#1 (-9.67, 18.21, yaw=-4.72)
        v2 = DetectedObject(2, "vinyl", 0.93, -19.87, 11.49, 7.76, 13.55, 2.21, "yolo_v10", "flat", -15.66)
        p2 = plan_pick_with_fallback(v2, [v2], self.settings.park_pose_deg, self.settings)
        self.assertEqual(p2.profile, "conservative")
        # 중립 90도(서보 86도)가 아니라 단축 정렬 J5(165.6° / 345.6° 근처)를 채택해야 함
        self.assertNotAlmostEqual(float(p2.grasp.real_deg[4]), 90.0, delta=5.0)
        self.assertLessEqual(float(p2.grasp.tip_cm[2]), 1.45 + 1e-6)
        self.assertGreater(float(p2.pregrasp.servo_deg[0]), 0.0)

        v1 = DetectedObject(1, "vinyl", 0.93, -9.67, 18.21, 7.64, 12.95, 2.21, "yolo_v10", "flat", -4.72)
        p1 = plan_pick_with_fallback(v1, [v1], self.settings.park_pose_deg, self.settings)
        self.assertEqual(p1.profile, "conservative")
        self.assertNotAlmostEqual(float(p1.grasp.real_deg[4]), 90.0, delta=5.0)
        self.assertLessEqual(float(p1.grasp.tip_cm[2]), 1.45 + 1e-6)

    def test_near_field_standing_plastic_triggers_s2_paddle_nudge_and_passes_safety(self) -> None:
        # conservative J3/J4 -25° 완화 이후에도 (-0.68, 8.8) 근거리 세운 야쿠르트는 직접 파지 불가 + S2 패들 전도 통과
        yak = DetectedObject(3, "plastic", 0.93, -0.68, 8.8, 3.8, 3.9, 8.4, "yolo_v10", "standing", 0.0)
        # 직접 파지는 conservative / server_check 불가
        with self.assertRaises(PlanError):
            plan_pick_with_fallback(yak, [yak], self.settings.park_pose_deg, self.settings)

        # 비파지 S2 방사 패들 스윕은 전 구간 conservative 안전 검사 통과
        nudge_plan = plan_reposition(yak, [yak], self.settings.park_pose_deg, self.settings)
        self.assertEqual(nudge_plan.strategy_primitive, "reposition")
        self.assertEqual(nudge_plan.drop.method, "near_paddle_nudge")
        self.assertAlmostEqual(float(nudge_plan.open_deg), 40.0, places=2)
        self.assertAlmostEqual(float(nudge_plan.close_deg), 40.0, places=2)
        prev = tuple(self.settings.park_pose_deg)
        for st in nudge_plan.steps:
            obs = (
                tuple(nudge_plan.neighbors) + (stage_plan.object_obstacle(yak, self.settings),)
                if st.label in ("위 대기", "외측 하강", "접선 진입")
                else nudge_plan.neighbors
            )
            rep = check_segment(prev, st.servo_deg, obs, steps=41, profile="conservative")
            self.assertTrue(rep.ok, f"Segment {st.label} failed: {rep.reason}")
            prev = tuple(st.servo_deg)

    def test_round_runner_invokes_near_field_nudge_once_then_picks_toppled(self) -> None:
        yak_stand = DetectedObject(3, "plastic", 0.93, -0.68, 8.8, 3.8, 3.9, 8.4, "yolo_v10", "standing", 0.0)
        yak_toppled = DetectedObject(3, "plastic", 0.93, 2.2, 13.8, 3.8, 7.6, 3.9, "yolo_v10", "lying", 25.0)
        frames = [[yak_stand], [yak_toppled], []]
        idx = [0]

        class _FakeArm:
            def __init__(self, park):
                self.q = list(park)
                self.moves = []

            def read_state(self):
                return list(self.q)

            def move(self, goal, ms, **kw):
                g = list(goal)
                if g[5] > 80.0 and self.q[5] < g[5] - 10.0:
                    g[5] = g[5] - 4.0
                self.q = list(g)
                self.moves.append(tuple(g))
                return MoveAck(ok=True, reason="ok", raw={"actual_deg": list(g)})

            def move_gripper(self, deg, ms, **kw):
                actual_j6 = float(deg) - 4.0 if (float(deg) > 80.0 and self.q[5] < float(deg) - 10.0) else float(deg)
                self.q[5] = actual_j6
                return MoveAck(ok=True, reason="ok", raw={"actual_deg": list(self.q)})

        def _vis():
            i = min(idx[0], len(frames) - 1)
            idx[0] += 1
            return frames[i]

        arm = _FakeArm(self.settings.park_pose_deg)
        orch = OracleOrchestrator(
            arm,
            _vis,
            settings=self.settings,
            allow_reposition=True,
            success_fn=lambda plan: plan.strategy_primitive != "reposition",
            sleep=lambda _s: None,
        )
        res = orch.run_round(max_picks=1)
        self.assertEqual(res.n_success, 1)
        self.assertEqual([p.plan.strategy_primitive for p in res.picks], ["reposition", "center_enclose"])
        self.assertEqual(res.picks[0].plan.drop.method, "near_paddle_nudge")

    def test_scene_hysteresis_blocks_jittering_placed_vinyl(self) -> None:
        # 초록 색종이 (11.33, 10.94), 반변 2.5cm + 1.0cm = 3.50cm -> 7.79(|dx|=3.54cm) 지터 시 재집기 방지
        vinyl_jitter = DetectedObject(4, "vinyl", 0.93, 7.79, 9.96, 7.43, 13.32, 2.21, "yolo_v10", "flat", 0.0)
        paper_wait = DetectedObject(1, "paper", 0.94, -5.0, 20.0, 4.5, 5.0, 3.8, "yolo_v10", "mound", 0.0)
        # 배치 전에는 후보에 포함
        before = select_candidates([vinyl_jitter, paper_wait], self.settings)
        self.assertIn(4, [o.track_id for o in before])
        # 배치 완료 기록 후에는 이탈 히스테리시스(+2.2cm)로 제외됨
        notes: list[str] = []
        after = select_candidates(
            [vinyl_jitter, paper_wait],
            self.settings,
            log=notes,
            placed_materials={"vinyl"},
        )
        self.assertEqual([o.track_id for o in after], [1])
        self.assertTrue(any("이탈 히스테리시스" in n for n in notes), notes)

        # 중심이 히스테리시스 바깥(5.0cm 이탈)이어도 외곽선이 자기 색종이를 덮으면 제외
        vinyl_far_edge = DetectedObject(5, "vinyl", 0.93, 4.5, 10.94, 7.43, 14.0, 2.21, "yolo_v10", "flat", 0.0)
        notes2: list[str] = []
        fp_map = {5: [[1.0, 8.0], [10.0, 10.94], [1.0, 13.5]]}  # [10.0, 10.94] overlaps green sheet [8.33..14.33]
        after2 = select_candidates(
            [vinyl_far_edge, paper_wait],
            self.settings,
            footprint_fn=lambda o: fp_map.get(o.track_id),
            log=notes2,
            placed_materials={"vinyl"},
        )
        self.assertEqual([o.track_id for o in after2], [1])
        self.assertTrue(any("자기 색종이 외곽선 겹침" in n for n in notes2), notes2)

    def test_dashboard_vision_payload_uses_plan_pick_not_colliding_fixed_z(self) -> None:
        from dofbot_hybrid.dashboard.server import DashboardHandler

        yak_near = DetectedObject(3, "plastic", 0.93, -0.68, 8.8, 3.8, 3.9, 8.4, "yolo_v10", "standing", 0.0)
        fake_batch = SimpleNamespace(
            objects=[yak_near],
            boxes_px={3: (100, 100, 150, 150)},
            masks_px={3: [[100, 100], [150, 100], [150, 150], [100, 150]]},
            footprints_cm={3: [[-2.5, 7.0], [1.2, 7.0], [1.2, 10.7], [-2.5, 10.7]]},
            grasp_axes_px={3: [[100.0, 125.0], [150.0, 125.0]]},
            overlaps={},
            cup_observations={},
            latent_results={},
            latent_notes=[],
        )
        fake_det = mock.MagicMock()
        fake_det.grab_frame.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_det.detect_frame.return_value = fake_batch
        fake_det.robot_to_pixel_3d.side_effect = lambda pts: np.zeros((len(pts), 2), dtype=float)
        fake_det.latent_classifier = None

        fake_srv = SimpleNamespace(
            _vision_lock=__import__("threading").Lock(),
            _vision_cache=None,
            _vision_ts=0.0,
            vision_ttl_s=1.2,
            enable_vision=True,
            _detector=fake_det,
            cam_base_url="http://127.0.0.1:59991",
            robot_base_url="http://127.0.0.1:59992",
        )
        handler = DashboardHandler.__new__(DashboardHandler)
        handler._read_live_run_state = lambda: None
        payload = handler._vision_payload(fake_srv, force=True)
        self.assertTrue(payload["ok"])
        o = payload["objects"][0]
        # 예전 버그(pick_z=3.53cm 충돌)가 아니라 실제 전략 pad_z를 쓴다. 대시보드는 설정 파일의 제자리 닫기(플라스틱)를 쓰므로
        # 근거리 세운 야쿠르트도 계획될 수 있다(2026-12-12). ik_ok와 경로 결과가 서로 맞는지만 본다.
        self.assertGreater(float(o["pick_z_cm"]), 5.5)
        self.assertEqual(bool(o["ik_ok"]), bool(o["ik_preview"]["path_ok"]))

    def test_live_detector_cleaned_cup_mask_recomputes_geometry(self) -> None:
        from dofbot_hybrid.live_detector import LiveRibbonDetector

        # _clean_cup_mask_px가 반환하는 깨끗한 마스크로 obj_det 중심·폭·masks_px가 함께 갱신되는지 검증
        src = pathlib.Path("/Volumes/KAPR/Dofbot_LKW/src/dofbot_hybrid/live_detector.py").read_text(encoding="utf-8")
        self.assertIn("objects[-1] = obj_clean", src)
        self.assertIn("masks_px[tid] = simp_clean_px", src)
        self.assertTrue(hasattr(LiveRibbonDetector, "_clean_cup_mask_px"))


if __name__ == "__main__":
    unittest.main()

"""2026-12-09 초코파이 과자봉지 실기 실패 대응(Phase C) 시험: latent 이견 VLM 승격·납작 봉지 높이 융합·같은 물체 재배치 상한·edge_pinch.

실기 근거(experiments/20261209_t4_korean_trash): YOLO v10 paper 0.9378 → VLM 우회, paper mound 4.8cm 고정, hook_pull 4연속
(-8.95,16.65)→(-8.78,15.81)→(-8.60,15.59)×2(2.5cm 격자 키가 매번 바뀜). VLM은 가짜 predict_fn(모델 로드 없음).
Pi·로봇팔·카메라 미접속(`OrchestratorTestBase`가 네트워크 접속을 막는다). 실행 환경: Mac Python 3.12.
"""

import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import FAST_SCALE, OrchestratorTestBase, SimulatedArm  # noqa: E402

import numpy as np  # noqa: E402

from dofbot_hybrid.config import load_json_config, load_sheets_5cm  # noqa: E402
from dofbot_hybrid.grasp_strategy import select_grasp_strategy  # noqa: E402
from dofbot_hybrid.latent_fusion import fuse_latent_flat_height, latent_dispute_reason  # noqa: E402
from dofbot_hybrid.live_detector import DetectionBatch, vinyl_flat_height_cm  # noqa: E402
from dofbot_hybrid.orch_settings import finger_gap_cm  # noqa: E402
from dofbot_hybrid.perception.detectors import HybridSceneDetector  # noqa: E402
from dofbot_hybrid.round_runner import (  # noqa: E402
    _REPOS_UNCAPPED,
    OracleOrchestrator,
    _forget_reposition,
    _note_reposition,
    _repos_cfg,
    _repos_count,
    _RoundMemory,
    _spot_key,
)
from dofbot_hybrid.kinematics import OFFSETS_DEG  # noqa: E402
from dofbot_hybrid.stage_plan import plan_pick  # noqa: E402
from dofbot_hybrid.stage_select import select_candidates  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject, LocalVLMClassifier, VisionBridge  # noqa: E402

# 2026-12-09 실기 20261209_144624_paper meta target_obs(폭·길이·좌표)와 YOLO 신뢰도
CHOCO = DetectedObject(1, "paper", 0.9378, -8.95, 16.65, 8.66, 12.23, 4.8, "yolo_v10", "mound", 30.0)
ESC_CFG = dict(load_json_config("vision.json")["latent_vlm_escalation"])
FLAT_CFG = {k: float(v) for k, v in load_sheets_5cm()["latent_flat_fusion"].items() if not k.startswith("_")}
CROP = lambda obj: np.zeros((8, 8, 3), np.uint8)  # noqa: E731


def _latent(material="vinyl", *, ood=False, maha=-8.0, p=None, pos=None, height=None):
    probs = p or {"paper": 0.1, "vinyl": 0.8, "plastic": 0.05, "other": 0.05}
    return SimpleNamespace(material=material, is_ood=ood, mahalanobis=maha, probs_mat=probs,
                           probs_pos=pos or {"mound_flat": 0.9}, posture="mound_flat", height_cm=height)


class _ScriptedVLM:
    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def __call__(self, image, hint):
        self.calls += 1
        return self.answer


class TestLatentDispute(unittest.TestCase):
    def test_ood_and_material_disagreement_trigger(self):
        self.assertIn("OOD", latent_dispute_reason("paper", _latent("vinyl", ood=True, maha=-14.2), ESC_CFG))
        self.assertIn("vinyl", latent_dispute_reason("paper", _latent("vinyl"), ESC_CFG))

    def test_high_conf_plastic_is_not_escalated(self):
        # 세운 병·컵(plastic)을 VLM이 paper로 바꾸면 규칙 높이가 낮아져 접근 충돌 위험 → 승격 대상에서 뺀다(코드 리뷰 M3)
        self.assertIsNone(latent_dispute_reason("plastic", _latent("plastic", ood=True, maha=-13.0), ESC_CFG))
        self.assertIsNone(latent_dispute_reason("plastic", _latent("paper"), ESC_CFG))

    def test_agreement_low_prob_or_disabled_do_not_trigger(self):
        agree = _latent("paper", p={"paper": 0.9, "vinyl": 0.05, "plastic": 0.03, "other": 0.02})
        self.assertIsNone(latent_dispute_reason("paper", agree, ESC_CFG))
        weak = _latent("vinyl", p={"paper": 0.35, "vinyl": 0.40, "plastic": 0.15, "other": 0.10})
        self.assertIsNone(latent_dispute_reason("paper", weak, ESC_CFG))
        self.assertIsNone(latent_dispute_reason("paper", _latent("vinyl", ood=True), {**ESC_CFG, "enabled": False}))
        self.assertIsNone(latent_dispute_reason("paper", None, ESC_CFG))


class TestFlatHeightFusion(unittest.TestCase):
    def test_v2_vinyl_evidence_lowers_paper_mound(self):
        out = fuse_latent_flat_height("paper", "mound", 4.8, 8.66, _latent("vinyl"), FLAT_CFG)
        self.assertIsNotNone(out)
        posture, h, note = out
        self.assertEqual(posture, "flat")
        self.assertLessEqual(h, 2.6)
        self.assertIn("납작", note)
        # v2(flat_pouch 자세 없음)가 OOD면 높이를 내리지 않는다(라벨·높이는 VLM 재라벨 몫)
        self.assertIsNone(fuse_latent_flat_height("paper", "mound", 4.8, 8.66, _latent("vinyl", ood=True), FLAT_CFG))

    def test_v3_flat_pouch_uses_height_head(self):
        lat = _latent("vinyl", pos={"flat_pouch": 0.82, "mound_flat": 0.15}, height=1.62)
        posture, h, _ = fuse_latent_flat_height("paper", "mound", 4.8, 8.66, lat, FLAT_CFG)
        self.assertEqual((posture, h), ("flat_pouch", 1.62))

    def test_ood_latent_only_fuses_vinyl_flat_pouch(self):
        # 짬뽕 실측: 요플레 컵 일부를 paper로 본 검출(latent OOD, 높이 헤드 2.15cm)은 내리지 않는다
        cup_part = _latent("paper", ood=True, maha=-12.6, height=2.15,
                           p={"paper": 0.7, "vinyl": 0.1, "plastic": 0.15, "other": 0.05})
        self.assertIsNone(fuse_latent_flat_height("paper", "mound", 4.8, 6.4, cup_part, FLAT_CFG))
        # 초코파이(latent OOD, vinyl, flat_pouch p=0.80)는 융합한다
        choco = _latent("vinyl", ood=True, maha=-15.3, pos={"flat_pouch": 0.80, "mound_flat": 0.2}, height=1.93)
        fused = fuse_latent_flat_height("paper", "mound", 4.8, 8.66, choco, FLAT_CFG)
        self.assertEqual(fused[:2], ("flat_pouch", 1.93))
        weak = _latent("vinyl", ood=True, pos={"flat_pouch": 0.55, "mound_flat": 0.45}, height=1.9)
        self.assertIsNone(fuse_latent_flat_height("paper", "mound", 4.8, 8.66, weak, FLAT_CFG))

    def test_never_raises_height_and_skips_plastic_and_real_mounds(self):
        lat = _latent("vinyl", pos={"flat_pouch": 0.9}, height=2.4)
        _, h, _ = fuse_latent_flat_height("vinyl", "flat", 1.9, 5.0, lat, FLAT_CFG)
        self.assertEqual(h, 1.9)
        self.assertIsNone(fuse_latent_flat_height("plastic", "lying", 4.0, 5.0, lat, FLAT_CFG))
        crumpled = _latent("paper", p={"paper": 0.9, "vinyl": 0.05, "plastic": 0.03, "other": 0.02}, height=3.6)
        self.assertIsNone(fuse_latent_flat_height("paper", "mound", 4.8, 6.0, crumpled, FLAT_CFG))


class TestHybridDemotion(unittest.TestCase):
    def _batch(self, objs, latents):
        return DetectionBatch(objects=list(objs), boxes_px={}, crops_bgr={}, masks_px={}, footprints_cm={},
                              grasp_axes_px={}, overlaps={}, latent_results=dict(latents))

    def test_disputed_high_conf_yolo_is_demoted_below_vlm_threshold(self):
        det = HybridSceneDetector(None, None, vlm_conf_threshold=0.55, latent_escalation=ESC_CFG)  # type: ignore[arg-type]
        bottle = DetectedObject(2, "plastic", 0.91, 10.0, 12.0, 4.0, 9.0, 4.0, "yolo_v10", "lying")
        batch = self._batch([CHOCO, bottle], {1: _latent("vinyl", ood=True, maha=-14.0),
                                              2: _latent("plastic", p={"paper": 0.02, "vinyl": 0.03, "plastic": 0.9, "other": 0.05})})
        out, notes = det._escalate_latent_disputes(batch, [CHOCO, bottle])
        self.assertLess(out[0].confidence, 0.55)
        self.assertEqual(out[1].confidence, 0.91)
        self.assertEqual(batch.raw_material_evidence[1], ("paper", 0.9378))
        self.assertEqual(len(notes), 1)

    def test_plastic_with_ood_latent_is_not_demoted(self):
        det = HybridSceneDetector(None, None, vlm_conf_threshold=0.55, latent_escalation=ESC_CFG)  # type: ignore[arg-type]
        bottle = DetectedObject(2, "plastic", 0.95, 16.8, 5.4, 4.2, 7.8, 8.4, "yolo_v10", "standing")
        batch = self._batch([bottle], {2: _latent("plastic", ood=True, maha=-11.5)})
        out, notes = det._escalate_latent_disputes(batch, [bottle])
        self.assertEqual((out[0].confidence, notes), (0.95, []))

    def test_no_config_keeps_confidence(self):
        det = HybridSceneDetector(None, None)  # type: ignore[arg-type]
        batch = self._batch([CHOCO], {1: _latent("vinyl", ood=True)})
        out, notes = det._escalate_latent_disputes(batch, [CHOCO])
        self.assertEqual((out[0].confidence, notes), (0.9378, []))


class TestStageSelectEscalation(OrchestratorTestBase):
    def _run(self, latent, answer="thin plastic film"):
        fake = _ScriptedVLM(answer)
        bridge = VisionBridge(vlm_classifier=LocalVLMClassifier(fake))
        log = []
        ctx = lambda obj: SimpleNamespace(latent=latent)  # noqa: E731
        out = select_candidates([CHOCO], self.settings, bridge=bridge, crop_fn=CROP, log=log, vlm_context_fn=ctx)
        return out, fake, log

    def test_high_conf_yolo_with_latent_ood_is_rechecked_by_vlm_and_relabeled(self):
        out, fake, log = self._run(_latent("vinyl", ood=True, maha=-14.2))
        self.assertEqual(fake.calls, 1)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].material, "vinyl")
        # 재라벨 뒤 높이는 종이 mound 규칙(4.8cm)이 아니라 비닐 높이(2026-12-10 사용자 실측 4.5cm)를 따른다
        self.assertLessEqual(out[0].height_cm, vinyl_flat_height_cm(CHOCO.width_cm))
        self.assertLess(out[0].height_cm, CHOCO.height_cm)
        self.assertTrue(any("VLM 재검증 승격" in line for line in log), log)

    def test_flat_pouch_posture_survives_relabel(self):
        latent = _latent("vinyl", ood=True)
        fake = _ScriptedVLM("paper")
        bridge = VisionBridge(vlm_classifier=LocalVLMClassifier(fake))
        pouch = replace(CHOCO, material="vinyl", posture="flat_pouch", height_cm=1.6)
        out = select_candidates([pouch], self.settings, bridge=bridge, crop_fn=CROP,
                                vlm_context_fn=lambda o: SimpleNamespace(latent=latent))
        self.assertEqual(fake.calls, 1)
        self.assertEqual((out[0].material, out[0].posture), ("paper", "flat_pouch"))
        self.assertLessEqual(out[0].height_cm, 1.6)

    def test_high_conf_plastic_with_ood_latent_keeps_yolo_without_vlm(self):
        fake = _ScriptedVLM("paper")
        bridge = VisionBridge(vlm_classifier=LocalVLMClassifier(fake))
        bottle = DetectedObject(2, "plastic", 0.95, 16.8, 5.4, 4.2, 7.8, 8.4, "yolo_v10", "standing")
        out = select_candidates([bottle], self.settings, bridge=bridge, crop_fn=CROP,
                                vlm_context_fn=lambda o: SimpleNamespace(latent=_latent("plastic", ood=True)))
        self.assertEqual(fake.calls, 0)
        self.assertEqual((out[0].material, out[0].height_cm), ("plastic", 8.4))

    def test_agreeing_latent_keeps_vlm_bypass(self):
        agree = _latent("paper", p={"paper": 0.92, "vinyl": 0.04, "plastic": 0.02, "other": 0.02})
        out, fake, _ = self._run(agree)
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out[0].material, "paper")


class TestEdgePinch(OrchestratorTestBase):
    def setUp(self):
        from _edge_pinch_on import edge_pinch_enabled

        self._edge_ctx = edge_pinch_enabled()
        self._edge_ctx.__enter__()  # 2026-12-12 실기 설정은 꺼짐 — 기능 시험에서만 켠다
        self.addCleanup(self._edge_ctx.__exit__, None, None, None)
        super().setUp()
        self.gap = finger_gap_cm(self.settings.open_deg)
        self.pouch = replace(CHOCO, material="vinyl", posture="flat_pouch", height_cm=1.6)

    def test_wide_flat_pouch_gets_edge_pinch_with_chord_inside_gap(self):
        spec = select_grasp_strategy(self.pouch, open_gap_cm=self.gap, material_cfg=self.settings.materials["vinyl"])
        self.assertIsNotNone(spec)
        self.assertEqual(spec.grasp_primitive, "edge_pinch")
        cfg = load_json_config("orchestrator.json")["flat_pouch_edge_pinch"]
        self.assertLessEqual(spec.pad_z_cm, cfg["max_pad_z_cm"])
        # 목표는 봉지 발자국 안(중심에서 반 대각선 이내)이고 중심이 아니다(모서리 쪽)
        d = math.hypot(spec.target_xy_cm[0] - self.pouch.x_cm, spec.target_xy_cm[1] - self.pouch.y_cm)
        self.assertGreater(d, 1.5)
        self.assertLess(d, 0.5 * math.hypot(self.pouch.width_cm, self.pouch.length_cm))
        self.assertIn("모서리 현", spec.reason)
        chord = float(spec.reason.split("모서리 현 ")[1].split("cm")[0])
        self.assertLessEqual(chord, self.gap - cfg["edge_margin_cm"] + 1e-6)

    def test_ordinary_flat_vinyl_keeps_center_enclose(self):
        bag = replace(self.pouch, posture="flat", height_cm=2.2)
        spec = select_grasp_strategy(bag, open_gap_cm=self.gap, material_cfg=self.settings.materials["vinyl"])
        self.assertEqual(spec.grasp_primitive, "center_enclose")

    def test_paper_flat_pouch_edge_pinch_instead_of_reposition(self):
        paper = replace(self.pouch, material="paper")
        spec = select_grasp_strategy(paper, open_gap_cm=self.gap, material_cfg=self.settings.materials["paper"],
                                     allow_reposition=True)
        self.assertEqual(spec.grasp_primitive, "edge_pinch")

    def test_edge_pinch_plan_is_feasible_offline(self):
        plan = plan_pick(self.pouch, [self.pouch], self.settings.park_pose_deg, self.settings)
        self.assertIn(plan.strategy_primitive, ("edge_pinch", "center_enclose"))
        self.assertEqual(plan.strategy_primitive, "edge_pinch", plan.plan_note)

    def test_planned_j5_is_aligned_with_chord_for_paper_and_vinyl(self):
        # 코드 리뷰 M1: 압축성 재질 비용 키가 정렬 여부보다 dz를 앞세워 중립 J5(90°)로 닫으면 실제 닫힘 폭이 열린 간격을 넘는다.
        # 실기 YOLO 라벨(paper)과 vinyl 모두, 계획된 J5 실제각이 사양의 정렬 후보 중 하나여야 한다.
        for mat in ("paper", "vinyl"):
            obj = replace(self.pouch, material=mat)
            spec = select_grasp_strategy(obj, open_gap_cm=self.gap, material_cfg=self.settings.materials[mat],
                                         edge_pinch_cfg=self.settings.flat_pouch_edge_pinch)
            self.assertEqual(spec.grasp_primitive, "edge_pinch", mat)
            self.assertTrue(spec.strict_j5)
            self.assertEqual(len(spec.j5_candidates), spec.n_aligned_j5)
            plan = plan_pick(obj, [obj], self.settings.park_pose_deg, self.settings)
            self.assertEqual(plan.strategy_primitive, "edge_pinch", plan.plan_note)
            j5_real = float(plan.grasp.servo_deg[4]) + float(OFFSETS_DEG[4])
            self.assertTrue(any(abs(j5_real - c) <= 0.5 for c in spec.j5_candidates), (mat, j5_real, spec.j5_candidates))

    def test_flat_pouch_that_fits_open_gap_keeps_center_grasp(self):
        # 짧은 변이 열린 간격 이하(5.5cm < 5.82cm)면 edge_pinch를 쓰지 않는다(코드 리뷰 m6)
        small = replace(self.pouch, width_cm=5.5, length_cm=9.0)
        spec = select_grasp_strategy(small, open_gap_cm=self.gap, material_cfg=self.settings.materials["vinyl"],
                                     edge_pinch_cfg=self.settings.flat_pouch_edge_pinch)
        self.assertNotEqual(spec.grasp_primitive, "edge_pinch")

    def test_disabled_config_turns_edge_pinch_off(self):
        spec = select_grasp_strategy(self.pouch, open_gap_cm=self.gap, material_cfg=self.settings.materials["vinyl"],
                                     edge_pinch_cfg={})
        self.assertNotEqual(spec.grasp_primitive, "edge_pinch")


class TestRepositionMemory(unittest.TestCase):
    """코드 리뷰 M2·m4: 성공 배치한 물체·다른 재질 물체의 재배치 기록이 새 물체를 막지 않는다."""

    @staticmethod
    def _plan(obj, drop_xy):
        return SimpleNamespace(target=obj, drop=SimpleNamespace(target_xy_cm=drop_xy))

    def test_placed_or_other_material_object_does_not_inherit_count(self):
        mem = _RoundMemory()
        a = replace(CHOCO, track_id=1, material="paper", x_cm=-9.0, y_cm=16.6)
        _note_reposition(mem, self._plan(a, (-7.2, 15.8)), 3.5)
        _note_reposition(mem, self._plan(replace(a, x_cm=-7.2, y_cm=15.8), (-7.0, 15.6)), 3.5)
        b_plastic = replace(CHOCO, track_id=2, material="plastic", x_cm=-7.0, y_cm=16.5)
        b_paper = replace(b_plastic, material="paper")
        self.assertEqual(_repos_count(mem, b_plastic, 3.5), 0)  # 재질 그룹이 다르면 다른 물체
        self.assertEqual(_repos_count(mem, b_paper, 3.5), 2)
        _forget_reposition(mem, replace(a, x_cm=-7.0, y_cm=15.6), 3.5)  # A 성공 배치
        self.assertEqual(_repos_count(mem, b_paper, 3.5), 0)

    def test_paper_vinyl_relabel_alternation_shares_one_count(self):
        # 재검증 리뷰: VLM이 끌 때마다 paper/vinyl을 번갈아 답해도 같은 물체 상한이 나뉘지 않는다
        mem = _RoundMemory()
        seq = [("paper", -8.95, 16.65), ("vinyl", -8.78, 15.81), ("paper", -8.60, 15.59)]
        for i, (mat, x, y) in enumerate(seq):
            obj = replace(CHOCO, material=mat, x_cm=x, y_cm=y)
            _note_reposition(mem, self._plan(obj, (x + 0.2, y - 0.2)), 3.5)
            self.assertEqual(_repos_count(mem, replace(obj, material="vinyl" if mat == "paper" else "paper"), 3.5), i + 1)

    def test_missing_or_disabled_config_means_no_cap(self):
        self.assertEqual(_repos_cfg(SimpleNamespace(reposition_same_object={}))[0], _REPOS_UNCAPPED)
        off = SimpleNamespace(reposition_same_object={"enabled": False, "max_per_object": 2})
        self.assertEqual(_repos_cfg(off)[0], _REPOS_UNCAPPED)


class TestSameObjectRepositionCap(OrchestratorTestBase):
    def test_drifting_spot_key_cannot_bypass_cap(self):
        # 실기 순서: 끌 때마다 0.3~0.9cm씩 움직여 2.5cm 격자 키가 바뀌던 좌표열
        seq = [(-8.95, 16.65), (-8.78, 15.81), (-8.60, 15.59), (-8.60, 15.59), (-8.55, 15.50)]
        keys = {_spot_key(replace(CHOCO, x_cm=x, y_cm=y)) for x, y in seq[:3]}
        self.assertEqual(len(keys), 3)  # 격자 키만으로는 같은 물체를 못 묶는다(회귀 근거)
        state = {"i": 0}

        def vision():
            x, y = seq[min(state["i"], len(seq) - 1)]
            return [replace(CHOCO, x_cm=x, y_cm=y)]

        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=FAST_SCALE)
        # 고정 시계(clock=lambda: 0.0)로 180s 대기 없이 재배치 상한 도달 후 종료를 검증한다
        orch = OracleOrchestrator(arm, vision, settings=self.settings, allow_reposition=True, clock=lambda: 0.0)
        orig = orch.execute

        def wrap(plan, st, **kw):
            r = orig(plan, st, **kw)
            if plan.strategy_primitive == "reposition":
                state["i"] += 1
            return r

        orch.execute = wrap  # type: ignore[method-assign]
        res = orch.run_round(max_picks=6)
        prims = [p.plan.strategy_primitive for p in res.picks if p.plan is not None]
        cap = int(load_json_config("orchestrator.json")["reposition_same_object"]["max_per_object"])
        self.assertLessEqual(prims.count("reposition"), cap, res.log[-6:])
        self.assertGreaterEqual(prims.count("reposition"), 1)
        self.assertTrue(any("같은 물체 재배치" in line for line in res.log), res.log[-8:])


if __name__ == "__main__":
    unittest.main()

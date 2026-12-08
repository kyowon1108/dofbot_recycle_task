"""자오선 블로킹 그래프, 상자 옆면 시차 폭 보정, DINOv2 밀집 패치 어포던스 헤드 및 스모크 학습 시험."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import OrchestratorTestBase  # noqa: E402

from dofbot_hybrid.dense_patch_head import (  # noqa: E402
    DensePatchAffordanceHead,
    decode_dense_outputs,
    extract_top_point,
)
from dofbot_hybrid.depth_height import correct_box_sidewall_width_cm  # noqa: E402
from dofbot_hybrid.stage_select import select_candidates  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402


class TestMeridianBlockingAndDenseHead(OrchestratorTestBase):
    """5-DOF 자오선 차단 우선순위·시차 폭 보정·16x16 밀집 패치 헤드 검증."""

    def test_select_candidates_prioritizes_tall_meridian_blocker_over_blocked_targets(self) -> None:
        paper1 = DetectedObject(1, "paper", 0.94, -7.91, 25.34, 5.79, 9.06, 4.36, "yolo_v10", "mound", -46.3)
        plastic2 = DetectedObject(2, "plastic", 0.9358, 2.55, 13.21, 4.32, 4.34, 8.4, "yolo_v10", "standing", -92.15)
        vinyl3 = DetectedObject(3, "vinyl", 0.92, 3.5, 22.1, 6.2, 8.1, 2.2, "yolo_v10", "flat", 12.0)
        paper4 = DetectedObject(4, "paper", 0.93, -6.3, 9.8, 4.7, 5.1, 3.6, "yolo_v10", "mound", 20.0)

        log = []
        ordered = select_candidates([vinyl3, paper1, paper4, plastic2], self.settings, log=log)
        ids = [o.track_id for o in ordered]
        self.assertLess(ids.index(2), ids.index(3))
        self.assertTrue(any("자오선 차단 우선: plastic#2" in msg for msg in log), log)

    def test_low_flat_front_object_does_not_trigger_meridian_blocking(self) -> None:
        front_flat = DetectedObject(1, "vinyl", 0.90, 2.0, 12.0, 5.0, 8.0, 2.2, "yolo_v10", "flat", 0.0)
        back_paper = DetectedObject(2, "paper", 0.96, 3.5, 21.0, 4.5, 5.0, 3.5, "yolo_v10", "mound", 0.0)
        log = []
        ordered = select_candidates([front_flat, back_paper], self.settings, log=log)
        self.assertEqual([o.track_id for o in ordered], [2, 1])
        self.assertFalse(any("자오선 차단 우선" in msg for msg in log), log)

    def test_correct_box_sidewall_width_cm_removes_parallax_inflation(self) -> None:
        corrected = correct_box_sidewall_width_cm(5.88, -7.91, 25.34, 3.0)
        self.assertLess(corrected, 5.0)
        self.assertGreater(corrected, 4.0)

    def test_dense_patch_affordance_head_shapes_decode_and_smoke_train(self) -> None:
        head = DensePatchAffordanceHead(embed_dim=384, hidden_dim=192)
        patch = torch.randn(2, 256, 384)
        cls_tok = torch.randn(2, 384)
        out = head(patch, cls_tok)
        self.assertEqual(tuple(out["material_logits"].shape), (2, 4))
        self.assertEqual(tuple(out["structure_logits"].shape), (2, 3))
        self.assertEqual(tuple(out["posture_logits"].shape), (2, 5))
        self.assertEqual(tuple(out["affordance_maps"].shape), (2, 2, 16, 16))

        decoded = decode_dense_outputs(out, (100.0, 200.0, 260.0, 360.0), index=0)
        self.assertIsNotNone(decoded.grasp_point_px)
        self.assertIsNotNone(decoded.pull_point_px)
        hm = torch.zeros(16, 16)
        hm[8, 4] = 5.0
        pt = extract_top_point(hm, (0.0, 0.0, 160.0, 160.0))
        self.assertEqual(pt, (45.0, 85.0))

        # train_dense_patch.py 스모크 학습 확인
        colab_dir = str(Path(__file__).resolve().parents[1] / "experiments" / "20261208_colab_a100")
        if colab_dir not in sys.path:
            sys.path.insert(0, colab_dir)
        from train_dense_patch import run_smoke  # noqa: E402

        with tempfile.TemporaryDirectory() as tmpd:
            metrics = run_smoke(Path(tmpd), steps=2)
            self.assertEqual(metrics["steps"], 2)
            self.assertEqual(len(metrics["losses"]), 2)
            self.assertTrue(Path(metrics["checkpoint"]).exists())

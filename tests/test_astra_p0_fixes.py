"""Codex Astra P0 치명 결함 수정 사항 단위 검증 테스트."""

from __future__ import annotations

import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dofbot_hybrid.depth_height import estimate_moge2_scene_details, project_z0_xy_to_height_xy
from dofbot_hybrid.latent_classifier import (
    LatentMaterialPostureClassifier,
    _evaluate_classification_decisions,
    _mahalanobis_scores,
)
from dofbot_hybrid.stage_select import _relabeled
from dofbot_hybrid.vision_bridge import DetectedObject

import importlib.util

_RUN_REAL_ROUND_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_real_round.py"
_SPEC = importlib.util.spec_from_file_location("run_real_round_mod", _RUN_REAL_ROUND_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RRR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RRR)


class _DummyBackbone(torch.nn.Module):
    feat_dim = 768
    backbone_source = "models--Ruicheng--moge-2-vits-normal"

    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], self.feat_dim), dtype=torch.float32)


class TestAstraP0Fixes(unittest.TestCase):
    def test_mahalanobis_uses_full_quadratic_form_including_off_diagonal(self) -> None:
        # 비대각 성분이 있는 2D 정밀도 행렬에서 대각 버그(-4.0) vs 완전 이차형식(-6.0) 검증
        z = np.array([[1.0, 1.0]], dtype=np.float32)
        means = np.zeros((3, 2), dtype=np.float32)
        inv_cov = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float32)
        score = float(_mahalanobis_scores(z, means, inv_cov)[0])
        self.assertAlmostEqual(score, -6.0, places=5)

    def test_missing_ft_delta_file_raises_instead_of_silent_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            head_p = td / "head.pt"
            stats_p = td / "ood_stats.npz"
            torch.save(
                {
                    "backbone": "dinov2_vits14",
                    "mode": "lora_last2",
                    "in_dim": 768,
                    "hidden_dim": 256,
                    "ft_delta_file": "missing_ft_delta.pt",
                    "head_state_dict": {},
                },
                head_p,
            )
            np.savez(
                stats_p,
                id_latents_norm=np.zeros((2, 128), dtype=np.float32),
                prototypes=np.zeros((3, 128), dtype=np.float32),
                means=np.zeros((3, 128), dtype=np.float32),
                inv_cov=np.eye(128, dtype=np.float32),
                thr95_energy=1.0,
                thr95_maha=-10.0,
            )
            with patch(
                "dofbot_hybrid.latent_classifier.load_local_moge_dinov2",
                return_value=_DummyBackbone(),
            ):
                with self.assertRaises(FileNotFoundError):
                    LatentMaterialPostureClassifier(td)

    def test_softmax_maha_gate_requires_and_acceptance_and_separates_bg_fp(self) -> None:
        # [0] ID 수락(softmax>=0.34 AND maha>=-10.4), [1] low softmax -> OOD,
        # [2] low maha -> OOD, [3] pred_other p_other=0.40 (<0.50) -> OOD but not bg_fp,
        # [4] pred_other p_other=0.65 (>=0.50) -> OOD and bg_fp
        probs = np.array(
            [
                [0.70, 0.15, 0.10, 0.05],
                [0.30, 0.25, 0.25, 0.20],
                [0.80, 0.10, 0.05, 0.05],
                [0.35, 0.15, 0.10, 0.40],
                [0.20, 0.10, 0.05, 0.65],
            ],
            dtype=np.float32,
        )
        energy = np.zeros(5, dtype=np.float32)
        maha = np.array([-5.0, -5.0, -15.0, -5.0, -5.0], dtype=np.float32)
        is_ood, is_bg_fp = _evaluate_classification_decisions(
            probs,
            energy,
            thr95_energy=1.5,
            mahalanobis=maha,
            ood_maha_threshold=-10.4,
            softmax_target_threshold=0.34,
            ood_gate_mode="softmax_maha",
        )
        self.assertEqual(is_ood.tolist(), [False, True, True, True, True])
        self.assertEqual(is_bg_fp.tolist(), [False, False, False, False, True])

    def test_rim_world_xy_projects_along_ray_to_rim_height(self) -> None:
        # r0=20cm, c_rob=(0,0,40.111), z_rim=6cm -> 수평 시차 보정 ~2.99cm
        rx, ry = project_z0_xy_to_height_xy(20.0, 0.0, 6.0, cam_pos_cm=(0.0, 0.0, 40.111))
        self.assertAlmostEqual(20.0 - rx, 2.99, delta=0.02)
        self.assertAlmostEqual(ry, 0.0, places=4)

    def test_cup_observation_recomputed_on_posture_or_height_change(self) -> None:
        from dofbot_hybrid.live_detector import CupObservation, DetectionBatch

        det_obj = DetectedObject(
            track_id=1, material="plastic", confidence=0.9,
            x_cm=0.0, y_cm=15.0, width_cm=6.8, length_cm=7.0, height_cm=8.4,
            source="yolo", posture="standing",
        )
        fused_obj = DetectedObject(
            track_id=1, material="plastic", confidence=0.9,
            x_cm=0.0, y_cm=15.0, width_cm=6.8, length_cm=10.2, height_cm=6.2,
            source="yolo", posture="lying",
        )
        stale_obs = CupObservation(is_cup_like=True, posture="upright")
        # 길쭉한 사다리꼴(입구 쪽 넓고 바닥 쪽 좁은 컵) footprint로 재계산 시 lying 관찰이 새로 만들어져야 한다.
        fp = [[-2.0, 9.9], [2.0, 9.9], [3.5, 20.1], [-3.5, 20.1]]
        batch = DetectionBatch(
            objects=[det_obj],
            boxes_px={1: (0, 0, 50, 50)},
            crops_bgr={},
            footprints_cm={1: fp},
            cup_observations={1: stale_obs},
        )
        obs = _RRR._cup_observation_for(batch, fused_obj)
        self.assertIsNotNone(obs)
        assert obs is not None
        self.assertEqual(obs.posture, "lying")

    def test_relabeled_other_tall_box_to_paper_preserves_measured_height(self) -> None:
        box_other = DetectedObject(
            track_id=7, material="other", confidence=0.25,
            x_cm=2.0, y_cm=16.0, width_cm=7.5, length_cm=9.0, height_cm=8.0,
            source="yolo", posture="mound", grasp_yaw_deg=10.0,
        )
        notes = []
        rel = _relabeled(box_other, "paper", 0.9, "vlm_test2", footprint_fn=None, notes=notes)
        self.assertEqual(rel.material, "paper")
        self.assertAlmostEqual(rel.height_cm, 8.0, places=2)

    def test_estimate_moge2_scene_details_honors_expired_deadline_immediately(self) -> None:
        res = estimate_moge2_scene_details(
            Path("/tmp/nonexistent_ignored.jpg"),
            [{"track_id": 1, "mask_px": [[0, 0], [10, 0], [10, 10]]}],
            deadline_monotonic=time.monotonic() - 1.0,
        )
        self.assertEqual(res, {})

    def test_parse_args_open_world_backend_and_vlm_prompt(self) -> None:
        args_default = _RRR._parse_args(["--approved"])
        self.assertEqual(args_default.proposal_backend, "yolo")
        self.assertFalse(args_default.open_world_fast)
        self.assertTrue(args_default.allow_rim_pinch)
        # 2026-12-11 사용자 지시: 밀기·끌어오기 기본 꺼짐(orchestrator.json non_grasp_motions.enabled=false)
        self.assertFalse(args_default.allow_reposition)

        args_yolo = _RRR._parse_args(
            [
                "--approved",
                "--proposal-backend",
                "yolo",
                "--open-world-fast",
                "--no-allow-rim-pinch",
                "--no-allow-reposition",
                "--vlm-prompt",
                "MATERIAL_PROMPT",
            ]
        )
        self.assertEqual(args_yolo.proposal_backend, "yolo")
        self.assertTrue(args_yolo.open_world_fast)
        self.assertFalse(args_yolo.allow_rim_pinch)
        self.assertFalse(args_yolo.allow_reposition)
        self.assertEqual(args_yolo.vlm_prompt, "MATERIAL_PROMPT")

    def test_evaluate_after_pick_accepts_low_conf_open_world_object_at_drop(self) -> None:
        from types import SimpleNamespace
        from dofbot_hybrid.live_detector import DetectionBatch

        target = DetectedObject(
            track_id=1, material="plastic", confidence=0.56,
            x_cm=-15.5, y_cm=15.7, width_cm=4.1, length_cm=7.6, height_cm=4.2,
            source="open_world", posture="lying", grasp_yaw_deg=-148.0,
        )
        plan = SimpleNamespace(target=target, drop=SimpleNamespace(target_xy_cm=(-13.13, 8.34)))
        low_conf_ow = DetectedObject(
            track_id=2, material="other", confidence=0.28,
            x_cm=-12.45, y_cm=8.60, width_cm=4.2, length_cm=6.0, height_cm=4.0,
            source="open_world", posture="lying", grasp_yaw_deg=-140.0,
        )
        low_conf_yolo = DetectedObject(
            track_id=2, material="other", confidence=0.28,
            x_cm=-12.45, y_cm=8.60, width_cm=4.2, length_cm=6.0, height_cm=4.0,
            source="yolo", posture="lying", grasp_yaw_deg=-140.0,
        )
        v_batch_ow = DetectionBatch(objects=[low_conf_ow], boxes_px={}, crops_bgr={})
        v_batch_yolo = DetectionBatch(objects=[low_conf_yolo], boxes_px={}, crops_bgr={})
        ok_ow, reason_ow = _RRR._evaluate_after_pick(v_batch_ow, plan, None)
        ok_yolo, reason_yolo = _RRR._evaluate_after_pick(v_batch_yolo, plan, None)
        self.assertTrue(ok_ow, reason_ow)
        self.assertFalse(ok_yolo, reason_yolo)

"""Carbon v2 P0 단위·통합 검증 테스트."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torch.nn as nn

from dofbot_hybrid.depth_height import correct_box_sidewall_geometry, fuse_cylinder_posture_log_odds
from dofbot_hybrid.latent_classifier import (
    BACKBONE_NAME,
    BACKBONE_SOURCE,
    LatentClassification,
    LatentMaterialPostureClassifier,
    MultiTaskStudentMLP,
    VisionBackboneWrapper,
    _evaluate_classification_decisions,
    apply_lora_last2,
    preprocess_crop_bgr,
)
from dofbot_hybrid.live_detector import LiveRibbonDetector, mask_crop_with_polygon
from dofbot_hybrid.qwen3_mlx_classifier import PROMPTS, Qwen3MLXClassifier, Qwen3MLXSettings
from dofbot_hybrid.qwen_material_classifier import OPEN_WORLD_JSON_PROMPT, QwenProfile, TwoStageMaterialClassifier, make_two_panel_crop


class TestDepthAndPostureP0(unittest.TestCase):
    def test_directional_sidewall_geometry_reduces_radial_dimension_only(self) -> None:
        # 카메라 (-1.765, 9.436, 40.111) 기준 +x 방사 방향 상자
        cx, cy, w, l = correct_box_sidewall_geometry(
            18.235, 9.436, 6.0, 9.0, (1.0, 0.0), (0.0, 1.0), 4.0, cam_pos_cm=(-1.765, 9.436, 40.111)
        )
        # 단축(u_min=(1,0))은 방사 정렬이므로 줄고, 장축(u_maj=(0,1))은 접선 정렬이므로 불변
        self.assertLess(w, 6.0)
        self.assertEqual(l, 9.0)
        self.assertLess(cx, 18.235)
        self.assertEqual(cy, 9.44)

    def test_fuse_cylinder_posture_log_odds_resolves_round7_and_near_standing(self) -> None:
        # Round 7: (-15.42, 16.15), d=15.22 cm, w0=3.96 cm, MoGe depth=3.53 cm, DINOv2 lying_cyl=0.92
        s_lying, p_lying = fuse_cylinder_posture_log_odds(
            3.96, 15.22, 2.29,
            depth_height_cm=3.53,
            depth_valid=True,
            probs_pos={"standing_cyl": 0.05, "lying_cyl": 0.92, "cup_upright_inv": 0.01, "cup_lying": 0.02},
        )
        self.assertLess(s_lying, -0.6)
        self.assertEqual(p_lying, "lying")

        # 근거리 세운 병: r=9.5 cm, aspect=1.08, MoGe depth=8.1 cm
        s_st, p_st = fuse_cylinder_posture_log_odds(
            4.1, 9.5, 1.08,
            depth_height_cm=8.1,
            depth_valid=True,
            probs_pos={"standing_cyl": 0.88, "lying_cyl": 0.06, "cup_upright_inv": 0.04, "cup_lying": 0.02},
        )
        self.assertGreater(s_st, 0.6)
        self.assertEqual(p_st, "standing")


class TestLiveDetectorRound7P0(unittest.TestCase):
    def test_mask_crop_with_polygon_zeros_background_to_pad114(self) -> None:
        crop = np.full((30, 30, 3), 200, dtype=np.uint8)
        crop[0:5, 0:5] = (0, 255, 0)  # 녹색 로봇 베이스 모서리 모의
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[10:22, 10:22] = 1
        masked = mask_crop_with_polygon(crop, mask, dilate_px=1, pad_val=114)
        self.assertTrue(np.all(masked[0:5, 0:5] == 114))
        self.assertTrue(np.all(masked[12:20, 12:20] == 200))

    def test_assist_demotes_radial_lying_yakult_even_when_material_ood(self) -> None:
        # Round 7 실측 상황 모의: plastic(-15.42, 16.15), radial lying 야쿠르트인데 1차 기하는 standing(8.4)로 오판,
        # DINOv2는 pos=lying_cyl(0.95)이지만 is_ood=True인 경우에도 assist 모드는 자세를 lying으로 교정해야 한다.
        class _FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = [torch.tensor(cls_id)]
                self.conf = [torch.tensor(conf)]
                self.xyxy = [torch.tensor(xyxy, dtype=torch.float32)]

        # (-15.42, 16.15) 주변 3.96 x 9.05 cm 방사 직사각형 픽셀 역투영 생성
        det_tmp = LiveRibbonDetector(latent_mode="off")
        dx, dy = -15.42 - float(det_tmp.c_rob[0]), 16.15 - float(det_tmp.c_rob[1])
        d = float(np.hypot(dx, dy))
        ur = np.array([dx / d, dy / d])
        ut = np.array([-ur[1], ur[0]])
        c_cm = np.array([-15.42, 16.15])
        poly_cm = np.array([
            c_cm - 4.5 * ur - 1.95 * ut,
            c_cm + 4.5 * ur - 1.95 * ut,
            c_cm + 4.5 * ur + 1.95 * ut,
            c_cm - 4.5 * ur + 1.95 * ut,
        ])
        poly_px = det_tmp.robot_to_pixel_3d(np.column_stack([poly_cm, np.full(4, 2.25)]))
        x1, y1 = int(poly_px[:, 0].min()) - 4, int(poly_px[:, 1].min()) - 4
        x2, y2 = int(poly_px[:, 0].max()) + 4, int(poly_px[:, 1].max()) + 4

        class _FakeRes:
            names = {0: "paper", 1: "vinyl", 2: "plastic", 3: "other"}
            boxes = [_FakeBox(2, 0.91, [x1, y1, x2, y2])]
            masks = SimpleNamespace(xy=[poly_px])

        class _FakeModel:
            def predict(self, *_a, **_k):
                return [_FakeRes()]

        class _FakeLatent:
            preprocess_mode = "raw"

            def classify(self, _crop):
                return LatentClassification(
                    material="plastic",
                    posture="lying_cyl",
                    probs_mat={"paper": 0.25, "vinyl": 0.15, "plastic": 0.55, "other": 0.05},
                    probs_pos={"mound_flat": 0.01, "standing_cyl": 0.03, "lying_cyl": 0.94, "cup_upright_inv": 0.01, "cup_lying": 0.01},
                    energy_target=1.22,
                    knn_sim=0.73,
                    mahalanobis=-30.0,
                    is_ood=True,
                    is_bg_fp=False,
                    ood_reason="low_energy",
                    latency_ms=13.0,
                )

        det = LiveRibbonDetector(latent_classifier=_FakeLatent(), latent_mode="assist")
        det._model = _FakeModel()
        frame = np.full((972, 1296, 3), 80, dtype=np.uint8)
        batch = det.detect_frame(frame, use_state_judge=False)
        self.assertEqual(len(batch.objects), 1)
        obj = batch.objects[0]
        self.assertEqual(obj.posture, "lying")
        self.assertLess(obj.height_cm, 5.0)


class TestLatentAndVlmP0(unittest.TestCase):
    def test_mahalanobis_and_hybrid_gate_modes(self) -> None:
        probs = np.array([[0.85, 0.05, 0.05, 0.05], [0.85, 0.05, 0.05, 0.05]], dtype=np.float32)
        energy = np.array([1.2, 2.5], dtype=np.float32)
        maha = np.array([-40.0, -90.0], dtype=np.float32)
        ood_m, _ = _evaluate_classification_decisions(
            probs, energy, 1.95, 1.47, mahalanobis=maha, ood_maha_threshold=-60.0, ood_gate_mode="mahalanobis"
        )
        self.assertEqual(ood_m.tolist(), [False, True])
        ood_h, _ = _evaluate_classification_decisions(
            probs, energy, 1.95, 1.47, mahalanobis=maha, ood_maha_threshold=-60.0, ood_gate_mode="hybrid"
        )
        self.assertEqual(ood_h.tolist(), [True, True])

    def test_lora_last2_checkpoint_roundtrip_loads_cleanly(self) -> None:
        class _ToyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = nn.Module()
                self.attn.qkv = nn.Linear(8, 8)
                self.attn.proj = nn.Linear(8, 8)

        class _ToyViT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([_ToyBlock(), _ToyBlock()])

            def forward_features(self, x: torch.Tensor) -> torch.Tensor:
                b = x.shape[0]
                return torch.ones((b, 5, 384), dtype=x.dtype, device=x.device)

        bb = VisionBackboneWrapper(BACKBONE_NAME, _ToyViT(), 768, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "dinov2", backbone_source=BACKBONE_SOURCE)
        apply_lora_last2(bb, r=4, alpha=8.0)
        head = MultiTaskStudentMLP(768, 256)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            torch.save({
                "backbone": BACKBONE_NAME,
                "backbone_source": BACKBONE_SOURCE,
                "mode": "lora_last2",
                "lora_r": 4,
                "lora_alpha": 8.0,
                "in_dim": 768,
                "hidden_dim": 256,
                "ood_gate_mode": "mahalanobis",
                "ood_maha_threshold": -55.0,
                "preprocess_mode": "masked_wb",
                "ft_delta_file": "ft_delta.pt",
                "head_state_dict": head.state_dict(),
            }, d / "head.pt")
            torch.save({k: v for k, v in bb.state_dict().items() if "lora_" in k}, d / "ft_delta.pt")
            np.savez_compressed(
                d / "ood_stats.npz",
                id_latents_norm=np.eye(3, 768, dtype=np.float32),
                prototypes=np.eye(3, 768, dtype=np.float32),
                means=np.zeros((3, 768), dtype=np.float32),
                inv_cov=np.eye(768, dtype=np.float32),
                thr95_energy=np.float32(1.5),
                thr95_knn=np.float32(0.8),
                thr95_maha=np.float32(-55.0),
            )
            bb2 = VisionBackboneWrapper(BACKBONE_NAME, _ToyViT(), 768, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "dinov2", backbone_source=BACKBONE_SOURCE)
            with patch("dofbot_hybrid.latent_classifier.load_local_moge_dinov2", return_value=bb2):
                clf = LatentMaterialPostureClassifier(d, device="cpu")
            self.assertEqual(clf.ood_gate_mode, "mahalanobis")
            self.assertEqual(clf.preprocess_mode, "masked_wb")
            res = clf.classify(preprocess_crop_bgr(np.full((40, 40, 3), 120, dtype=np.uint8), apply_gray_world=True))
            self.assertIn(res.material, ("paper", "vinyl", "plastic", "other"))

    def test_open_world_json_decoding_and_two_panel_crop(self) -> None:
        self.assertIn("OPEN_WORLD_JSON_PROMPT", PROMPTS)
        crop = np.full((24, 30, 3), 100, dtype=np.uint8)
        m = np.zeros((24, 30), dtype=np.uint8)
        m[6:18, 8:22] = 1
        panel = make_two_panel_crop(crop, m)
        self.assertEqual(panel.shape, (24, 64, 3))

        class _JsonStage(TwoStageMaterialClassifier):
            def load(self) -> None:
                pass

            def _generate(self, image, prompt: str) -> str:
                return '{"object_noun": "metal screwdriver", "surface_clues": "metal shaft", "material": "other"}'

        clf = _JsonStage(profile=QwenProfile(prompt=OPEN_WORLD_JSON_PROMPT, answer_format="json", verify_film=False))
        res = clf.classify_crop(panel)
        self.assertEqual(res.label, "other")

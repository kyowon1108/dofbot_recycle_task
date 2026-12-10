"""Frozen MoGe-2 DINOv2 + MultiTaskStudentMLP + Dual OOD Gate 테스트."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

import torch.nn as nn

from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.latent_classifier import (
    BACKBONE_NAME,
    BACKBONE_SOURCE,
    MAT_TO_IDX,
    MATERIALS,
    POSTURES,
    LatentClassification,
    LatentMaterialPostureClassifier,
    _evaluate_classification_decisions,
    build_latent_classifier,
    latent_detector_kwargs,
    letterbox_256,
)

MODEL_DIR = Path("/Volumes/KAPR/Dofbot_LKW/models/latent_distill")
DISTILL_DIR = Path("/Volumes/KAPR/Dofbot_LKW/experiments/20261208_latent_distill")


class _FixedBackbone(nn.Module):
    """입력과 무관하게 고정 특징을 내는 가짜 백본."""

    def __init__(self, feat: np.ndarray) -> None:
        super().__init__()
        self.feat = torch.from_numpy(feat.astype(np.float32))[None, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.feat


class _FixedHead(nn.Module):
    """고정 재질 로짓·자세 로짓·정규화 잠재를 내는 가짜 헤드."""

    def __init__(self, logits_mat: list, z: np.ndarray) -> None:
        super().__init__()
        self.lm = torch.tensor([logits_mat], dtype=torch.float32)
        self.lp = torch.tensor([[3.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        self.z = torch.from_numpy(z.astype(np.float32))[None, :]

    def forward(self, x: torch.Tensor):
        return self.lm, self.lp, self.z


def _fake_classifier(logits_mat: list, *, ood_energy_threshold: float = 1.95) -> LatentMaterialPostureClassifier:
    """모델 파일 없이 classify() 경로만 시험하는 분류기. ID 뱅크는 잠재와 직교라 kNN 유사도가 0이다."""
    clf = object.__new__(LatentMaterialPostureClassifier)
    z = np.array([1.0, 0.0, 0.0, 0.0])
    clf.device = torch.device("cpu")
    clf.input_size = 256
    clf.pad_val = 114
    clf.backbone = _FixedBackbone(z)
    clf.head = _FixedHead(logits_mat, z)
    clf.id_latents_norm = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    clf.means = np.zeros((3, 4), dtype=np.float32)
    clf.inv_cov = np.eye(4, dtype=np.float32)
    clf.thr95_energy = 1.95
    clf.thr95_knn = 0.809
    clf.thr95_maha = -12.0
    clf.knn_k = 1
    clf.ood_energy_threshold = float(ood_energy_threshold)
    return clf


class TestOodPolicy(unittest.TestCase):
    """새 OOD 정책: is_ood = pred_other OR energy < 문턱. kNN은 정보용."""

    CROP = np.full((40, 30, 3), 90, dtype=np.uint8)

    def test_low_knn_with_passing_energy_is_not_ood(self) -> None:
        res = _fake_classifier([4.0, 0.0, 0.0, -2.0]).classify(self.CROP)
        self.assertEqual(res.material, "paper")
        self.assertGreater(res.energy_target, 1.95)
        self.assertLess(res.knn_sim, 0.809)  # kNN 낮음
        self.assertFalse(res.is_ood)
        self.assertFalse(res.is_bg_fp)
        self.assertTrue(res.ood_reason.startswith("id_pass"))
        self.assertIn("info:low_knn", res.ood_reason)

    def test_low_energy_is_ood(self) -> None:
        res = _fake_classifier([0.5, 0.4, 0.3, -3.0]).classify(self.CROP)
        self.assertLess(res.energy_target, 1.95)
        self.assertTrue(res.is_ood)
        self.assertIn("low_energy", res.ood_reason)

    def test_pred_other_is_ood_and_bg_fp(self) -> None:
        res = _fake_classifier([0.0, 0.0, 0.0, 5.0]).classify(self.CROP)
        self.assertEqual(res.material, "other")
        self.assertTrue(res.is_ood)
        self.assertTrue(res.is_bg_fp)
        self.assertIn("pred_other", res.ood_reason)

    def test_configured_energy_threshold_overrides_stats(self) -> None:
        # 에너지 약 1.50: thr95(1.95)로는 OOD, 재보정 문턱 1.0이면 통과.
        logits = [0.5, 0.4, 0.3, -3.0]
        self.assertTrue(_fake_classifier(logits).classify(self.CROP).is_ood)
        res = _fake_classifier(logits, ood_energy_threshold=1.0).classify(self.CROP)
        self.assertFalse(res.is_ood)
        self.assertEqual(res.ood_reason.split(" ")[0], "id_pass")

    def test_bg_fp_definition_unchanged_and_uses_stats_threshold(self) -> None:
        # p_other 0.3, 에너지 0.2 < thr95(1.95)-1.5 → is_bg_fp. OOD 문턱을 아주 낮춰도 is_bg_fp는 그대로.
        probs = np.array([[0.4, 0.2, 0.1, 0.3]], dtype=np.float32)
        energy = np.array([0.2], dtype=np.float32)
        is_ood, is_bg = _evaluate_classification_decisions(probs, energy, 1.95, ood_energy_threshold=0.0)
        self.assertFalse(bool(is_ood[0]))
        self.assertTrue(bool(is_bg[0]))
        # p_other ≥ 0.5 이면 pred_other가 아니어도 is_bg_fp(기존 정의)
        probs2 = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        _, is_bg2 = _evaluate_classification_decisions(probs2, np.array([5.0], dtype=np.float32), 1.95)
        self.assertTrue(bool(is_bg2[0]))

    def test_policy_vector_ignores_knn(self) -> None:
        probs = np.eye(4, dtype=np.float32)[[MAT_TO_IDX["plastic"], MAT_TO_IDX["paper"], MAT_TO_IDX["other"]]]
        energy = np.array([3.0, 1.0, 3.0], dtype=np.float32)
        is_ood, _ = _evaluate_classification_decisions(probs, energy, 1.95, ood_energy_threshold=1.5)
        self.assertEqual(is_ood.tolist(), [False, True, True])


class TestLatentFactory(unittest.TestCase):
    def test_off_mode_returns_none(self) -> None:
        self.assertIsNone(build_latent_classifier({"latent": {"mode": "off", "model_dir": str(MODEL_DIR)}}))

    def test_unknown_mode_returns_none(self) -> None:
        with self.assertLogs("dofbot_hybrid.latent_classifier", level="WARNING"):
            self.assertIsNone(build_latent_classifier({"latent": {"mode": "always"}}))

    def test_missing_model_dir_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertLogs("dofbot_hybrid.latent_classifier", level="WARNING") as cm:
                clf = build_latent_classifier({"latent": {"mode": "shadow", "model_dir": str(Path(tmp) / "none")}})
        self.assertIsNone(clf)
        self.assertIn("로드 실패", cm.output[0])

    def test_corrupt_model_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "head.pt").write_bytes(b"not a torch file")
            (Path(tmp) / "ood_stats.npz").write_bytes(b"not a npz file")
            with self.assertLogs("dofbot_hybrid.latent_classifier", level="WARNING"):
                self.assertIsNone(build_latent_classifier({"latent": {"mode": "assist", "model_dir": tmp}}))

    def test_mode_argument_overrides_config(self) -> None:
        self.assertIsNone(build_latent_classifier({"latent": {"mode": "shadow"}}, mode="off"))

    def test_vision_config_latent_block(self) -> None:
        lat = load_json_config("vision.json")["latent"]
        self.assertEqual(lat["mode"], "assist")
        self.assertTrue((Path(__file__).resolve().parents[1] / lat["model_dir"] / "head.pt").is_file())
        self.assertIsInstance(lat["ood_energy_threshold"], float)

    def test_factory_loads_configured_threshold_and_rotations_stay_id(self) -> None:
        """설정 문턱으로 로드한 분류기에서 real_33 3재질 대표 크롭 × 회전·반전 8종: 빈 색종이 판정(is_bg_fp) 0건, OOD ≤ 1/24.

        OOD 1건 허용 근거(실측): ep_20261207_184352_plastic_f000을 270° 돌리면 vinyl 0.43·energy 1.30 < 1.47로 OOD가 된다.
        재보정 기준 자체가 회전 8종 오거절 ≤2%(4680개 중 93개)라 소수 표본에서 0건을 요구할 수 없다.
        """
        clf = build_latent_classifier(load_json_config("vision.json"))
        self.assertIsNotNone(clf)
        assert clf is not None
        self.assertAlmostEqual(clf.ood_energy_threshold, load_json_config("vision.json")["latent"]["ood_energy_threshold"])
        self.assertGreater(clf.warmup(), 0.0)
        rows = json.loads((DISTILL_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))["rows"]
        picked = {}
        for r in rows:
            if r["in_real_33"] and r["material"] in ("paper", "vinyl", "plastic") and r["material"] not in picked:
                picked[r["material"]] = r
        self.assertEqual(set(picked), {"paper", "vinyl", "plastic"})
        ood_cases = []
        for mat, r in picked.items():
            crop = cv2.imread(str(DISTILL_DIR / r["crop_path"]))
            self.assertIsNotNone(crop)
            for flip in (False, True):
                base = cv2.flip(crop, 1) if flip else crop
                for k in range(4):
                    res = clf.classify(np.ascontiguousarray(np.rot90(base, k)))
                    self.assertFalse(res.is_bg_fp, f"{r['sample_id']} flip={flip} rot={k * 90}: {res}")
                    if res.is_ood:
                        ood_cases.append(f"{r['sample_id']} flip={flip} rot={k * 90}: {res.ood_reason}")
        self.assertLessEqual(len(ood_cases), 1, ood_cases)

    def test_detector_kwargs_with_latent_mode_support(self) -> None:
        class _NewDet:
            def __init__(self, *, state_judge=None, latent_classifier=None, latent_mode="shadow") -> None:
                pass

        clf = object()
        self.assertEqual(latent_detector_kwargs(_NewDet, clf, "shadow"),
                         {"latent_classifier": clf, "latent_mode": "shadow"})
        self.assertEqual(latent_detector_kwargs(_NewDet, None, "shadow"), {})
        self.assertEqual(latent_detector_kwargs(_NewDet, clf, "off"), {})

    def test_detector_kwargs_without_latent_mode_support(self) -> None:
        class _OldDet:
            def __init__(self, *, state_judge=None, latent_classifier=None) -> None:
                pass

        clf = object()
        # 예전 검출기는 분류기를 받으면 곧바로 거르기·자세 보정을 하므로 shadow에서는 연결하지 않는다.
        with self.assertLogs("dofbot_hybrid.latent_classifier", level="WARNING"):
            self.assertEqual(latent_detector_kwargs(_OldDet, clf, "shadow"), {})
        self.assertEqual(latent_detector_kwargs(_OldDet, clf, "assist"), {"latent_classifier": clf})


class TestLatentClassifier(unittest.TestCase):
    def test_letterbox_256_preserves_aspect_and_pads_114(self) -> None:
        crop = np.full((60, 120, 3), 200, dtype=np.uint8)
        lb = letterbox_256(crop, size=256, pad_val=114)
        self.assertEqual(lb.shape, (256, 256, 3))
        self.assertEqual(lb.dtype, np.uint8)
        # 상단/하단 여백(64px)은 정확히 pad=114
        self.assertTrue(np.all(lb[:60, :, :] == 114))
        self.assertTrue(np.all(lb[-60:, :, :] == 114))
        # 중앙 영역은 리사이즈된 200 값 유지
        self.assertTrue(np.all(lb[100:156, 40:216, :] == 200))

    def test_exported_model_metrics_meet_targets(self) -> None:
        metrics_path = MODEL_DIR / "export_metrics.json"
        self.assertTrue(metrics_path.is_file(), f"모델 export_metrics.json 없음: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(metrics["backbone"], BACKBONE_NAME)
        self.assertEqual(metrics["backbone_source"], BACKBONE_SOURCE)

        real33 = metrics["cv_loeo"]["real_33_material"]
        sheet_fp = metrics["cv_loeo"]["sheet_fp_rejection"]
        self.assertGreaterEqual(real33["correct"], 32)
        self.assertEqual(real33["total"], 33)
        self.assertGreaterEqual(sheet_fp["correct"], 265)
        self.assertEqual(sheet_fp["total"], 267)

        bg_det = metrics["ood_calibration"]["bg_fp_detector"]
        self.assertGreaterEqual(bg_det["sheet_fp_detected"], 265)

    def test_classifier_loads_validates_backbone_source_and_infers(self) -> None:
        clf = LatentMaterialPostureClassifier(model_dir=MODEL_DIR)
        self.assertEqual(clf.backbone_name, BACKBONE_NAME)
        self.assertEqual(clf.backbone_source, BACKBONE_SOURCE)

        # 잘못된 backbone_source 검증 실패 확인
        with self.assertRaises(ValueError):
            LatentMaterialPostureClassifier(
                model_dir=MODEL_DIR,
                expected_backbone_source="wrong-backbone-source",
                backbone=clf.backbone,
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            payload = torch.load(MODEL_DIR / "head.pt", map_location="cpu", weights_only=False)
            payload["backbone_source"] = "timm_lvd142m_mismatch"
            torch.save(payload, tmp_dir / "head.pt")
            shutil.copy2(MODEL_DIR / "ood_stats.npz", tmp_dir / "ood_stats.npz")
            with self.assertRaises(ValueError):
                LatentMaterialPostureClassifier(model_dir=tmp_dir, backbone=clf.backbone)

        # 합성 빈 주황 색종이 크롭: OOD / bg_fp 또는 valid LatentClassification 반환 확인
        dummy = np.full((80, 80, 3), 120, dtype=np.uint8)
        res = clf.classify(dummy)
        self.assertIsInstance(res, LatentClassification)
        self.assertIn(res.material, MATERIALS)
        self.assertIn(res.posture, POSTURES)
        self.assertAlmostEqual(sum(res.probs_mat.values()), 1.0, places=3)
        self.assertAlmostEqual(sum(res.probs_pos.values()), 1.0, places=3)
        self.assertGreater(res.latency_ms, 0.0)
        self.assertIsInstance(res.is_ood, bool)
        self.assertIsInstance(res.is_bg_fp, bool)
        self.assertTrue(len(res.ood_reason) > 0)

    def test_classifier_real_crops_id_sheet_fp_and_ood(self) -> None:
        manifest_path = DISTILL_DIR / "dataset_manifest.json"
        if not manifest_path.is_file():
            self.skipTest("dataset_manifest.json 없음")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = manifest["rows"]

        clf = LatentMaterialPostureClassifier(model_dir=MODEL_DIR)

        # 1) real_33 대표 샘플 3개 (paper, vinyl, plastic)
        seen_mats = set()
        for r in rows:
            if r["in_real_33"] and r["material"] not in seen_mats:
                crop = cv2.imread(str(DISTILL_DIR / r["crop_path"]))
                self.assertIsNotNone(crop)
                res = clf.classify(crop)
                self.assertEqual(res.material, r["material"], f"{r['sample_id']} -> {res}")
                self.assertFalse(res.is_bg_fp, f"{r['sample_id']} false bg_fp: {res}")
                self.assertFalse(res.is_ood, f"{r['sample_id']} false ood: {res}")
                seen_mats.add(r["material"])
                if len(seen_mats) == 3:
                    break

        # 2) lying_cup_side 크롭 자세 확인
        for r in rows:
            if r.get("in_replay_lying_cup_side_78"):
                crop = cv2.imread(str(DISTILL_DIR / r["crop_path"]))
                res = clf.classify(crop)
                self.assertEqual(res.material, "plastic")
                self.assertEqual(res.posture, "cup_lying")
                break

        # 3) 빈 색종이 오탐(other_bg_fp) 샘플 확인
        for r in rows:
            if r.get("subtype") == "other_bg_fp":
                crop = cv2.imread(str(DISTILL_DIR / r["crop_path"]))
                res = clf.classify(crop)
                self.assertTrue(res.is_bg_fp, f"sheet_fp 미차단: {r['sample_id']} -> {res}")
                self.assertTrue(res.is_ood)
                break

        # 4) 외부 미학습 물체(other_11) 공구류(scissors): kNN이 게이트에서 빠졌으므로 is_ood는 새 정책식과 같아야 하고,
        #    kNN 낮음은 ood_reason에 정보로 남아야 한다(2026-12-08 정책 변경 전에는 kNN 때문에 OOD였다).
        for r in rows:
            if r.get("in_other_11") and r.get("object_group") == "scissors":
                crop = cv2.imread(str(DISTILL_DIR / r["crop_path"]))
                res = clf.classify(crop)
                expected = res.material == "other" or res.energy_target < clf.ood_energy_threshold
                self.assertEqual(res.is_ood, expected, f"정책식 불일치: {res}")
                if res.knn_sim < clf.thr95_knn:
                    self.assertIn("info:low_knn", res.ood_reason)
                break


if __name__ == "__main__":
    unittest.main()

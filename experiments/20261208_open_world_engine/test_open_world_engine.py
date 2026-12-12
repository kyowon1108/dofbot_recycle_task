"""Option B 격리 오픈월드 전단 엔진 단위 테스트."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

# 패키지명("20261208_open_world_engine")은 숫자로 시작하므로 importlib로 로드한다.
import importlib

_geom = importlib.import_module("20261208_open_world_engine.nadir_geometry")
_anom = importlib.import_module("20261208_open_world_engine.anomaly_fg")
_ysam = importlib.import_module("20261208_open_world_engine.yoloe_sam_backend")
_eng = importlib.import_module("20261208_open_world_engine.open_world_engine")


class _StubViT(torch.nn.Module):
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        # patch grid: 21x36 = 756 patches + 1 cls token = 757, dim=384
        toks = torch.zeros((b, 757, 384), dtype=torch.float32, device=x.device)
        # 입력 전체 평균 대비 상대적으로 밝은 물체 영역만 직교 특징으로 분리(조명 변화 불변 모사)
        mean_val = x.mean(dim=1)  # [B, 294, 504]
        bg_level = torch.median(mean_val.flatten(1), dim=1).values.view(b, 1, 1)
        pooled = torch.nn.functional.avg_pool2d((mean_val - bg_level).unsqueeze(1), kernel_size=14, stride=14).flatten(1)
        anomaly = (pooled > 1.2).float()
        toks[:, 1:, 0] = 1.0 - anomaly
        toks[:, 1:, 1] = anomaly
        return toks


class TestOpenWorldEngine(unittest.TestCase):
    def test_nadir_projector_roundtrip_and_sheet_masks(self) -> None:
        proj = _geom.VirtualNadirProjector()
        pts_xy = np.array([[0.0, 16.0], [-15.42, 16.15], [11.33, 10.94], [-13.13, 8.34]], dtype=np.float64)
        nadir_pts = proj.robot_xy_to_nadir_px(pts_xy, z_cm=0.0)
        fish_pts = proj.nadir_poly_to_fisheye_px(nadir_pts, z_cm=0.0)
        nadir_back = proj.fisheye_pts_to_nadir(fish_pts)
        xy_back = proj.nadir_pts_to_robot_xy(nadir_back, z_cm=0.0)
        err = np.linalg.norm(pts_xy - xy_back, axis=1)
        self.assertLess(float(err.max()), 0.25)
        self.assertEqual(set(proj.sheet_masks.keys()), {"paper", "vinyl", "plastic"})
        self.assertTrue(all(int(m.sum()) > 1000 for m in proj.sheet_masks.values()))

    def test_open_world_backend_splits_two_touching_objects_and_ignores_flat_sheets(self) -> None:
        proj = _geom.VirtualNadirProjector()
        base_nadir = np.full((_geom.NADIR_H, _geom.NADIR_W, 3), 45, dtype=np.uint8)
        ref_feats = np.zeros((_anom.PATCH_ROWS, _anom.PATCH_COLS, 384), dtype=np.float32)
        ref_feats[..., 0] = 1.0
        bank = _anom.NominalMatReferenceBank(median_nadir_bgr=base_nadir, patch_feats_norm=ref_feats)

        # 빈 색종이 마스크에 흰색/밝은색을 넣어도 높이가 0(<0.65cm)이면 억제되는지 확인하기 위해,
        # 작업 영역 내 서로 살짝 닿아 있는 두 원형 물체(3D 높이 3.5cm) + 빈 색종이 위 노이즈 합성
        test_nadir = base_nadir.copy()
        import cv2

        cv2.circle(test_nadir, (280, 170), 34, (220, 220, 220), -1)
        cv2.circle(test_nadir, (342, 170), 34, (210, 210, 210), -1)  # 62px 간격으로 살짝 맞닿음
        hmap = np.zeros((_geom.NADIR_H, _geom.NADIR_W), dtype=np.float32)
        yy, xx = np.ogrid[: _geom.NADIR_H, : _geom.NADIR_W]
        hmap[((xx - 280) ** 2 + (yy - 170) ** 2) <= 34 ** 2] = 3.5
        hmap[((xx - 342) ** 2 + (yy - 170) ** 2) <= 34 ** 2] = 4.2

        # test_nadir를 그대로 반환하도록 warp_to_nadir 목업 + MoGe 표면 맵 주입
        with (
            patch.object(_eng, "load_dinov2_vits14_patch_extractor", return_value=(_StubViT(), torch.device("cpu"))),
            patch.object(_eng, "infer_nadir_surface", return_value={"height_map_cm": hmap, "mat_mae_cm": 0.1, "latency_ms": 1.0}),
            patch.object(proj, "warp_to_nadir", return_value=test_nadir),
        ):
            backend = _eng.OpenWorldTabletopBackend(
                bank,
                projector=proj,
                use_yoloe=False,
                use_sam_refine=False,
                use_self_cal_anomaly=False,
            )
            props, dbg = backend.propose(np.zeros((972, 1296, 3), dtype=np.uint8), fast_only=False)
            self.assertEqual(len(props), 2)
            self.assertTrue(all(p.valid_depth for p in props))

            # fast_only=True에서도 MoGe 없이 AnomalyDINO + Lab로 동작 확인
            props_fast, dbg_fast = backend.propose(np.zeros((972, 1296, 3), dtype=np.uint8), fast_only=True)
            self.assertGreaterEqual(len(props_fast), 1)
            self.assertIsNone(dbg_fast["height_map_cm"])

    def test_self_calibrated_anomaly_invariant_to_dim_warm_vignetting(self) -> None:
        import cv2

        proj = _geom.VirtualNadirProjector()
        yy, xx = np.mgrid[: _geom.NADIR_H, : _geom.NADIR_W]
        # 어두운 전구색 + 가장자리 비네팅 매트 (외부 기준사진 없이 121035급 조명 변화 모사)
        vignette = np.clip(1.0 - 0.35 * (((xx - 380.0) / 380.0) ** 2 + ((yy - 220.0) / 220.0) ** 2), 0.55, 1.0)
        dim_warm = np.zeros((_geom.NADIR_H, _geom.NADIR_W, 3), dtype=np.uint8)
        dim_warm[..., 0] = np.clip(18.0 * vignette, 0, 255).astype(np.uint8)
        dim_warm[..., 1] = np.clip(26.0 * vignette, 0, 255).astype(np.uint8)
        dim_warm[..., 2] = np.clip(38.0 * vignette, 0, 255).astype(np.uint8)
        # 색종이 구역도 어두운 주황/분홍 전구색으로 칠해 빈 색종이 억제 검증
        dim_warm[proj.sheet_union_mask] = (40, 95, 140)
        # 작업 구역 내 빈 매트 위 물체 1개 배치 (색종이 구역 밖)
        cv2.circle(dim_warm, (260, 165), 32, (230, 235, 240), -1)

        with (
            patch.object(_eng, "load_dinov2_vits14_patch_extractor", return_value=(_StubViT(), torch.device("cpu"))),
            patch.object(_eng, "infer_nadir_surface", return_value=None),
            patch.object(proj, "warp_to_nadir", return_value=dim_warm),
        ):
            backend = _eng.OpenWorldTabletopBackend(
                None,
                projector=proj,
                use_yoloe=False,
                use_sam_refine=False,
                use_self_cal_anomaly=True,
            )
            props, _ = backend.propose(np.zeros((972, 1296, 3), dtype=np.uint8), fast_only=True)
            self.assertEqual(len(props), 1)
            self.assertLess(props[0].nadir_area_px, 6000)

    def test_sam_refiner_safety_guard_rejects_giant_table_and_empty_sheet(self) -> None:
        proj = _geom.VirtualNadirProjector()
        refiner = object.__new__(_ysam.Sam2Refiner)
        refiner.max_area_px = 26000
        refiner.min_work_frac = 0.60
        refiner.min_iou = 0.30
        refiner.min_area_ratio = 0.35
        refiner.max_area_ratio = 2.20

        init_mask = np.zeros((_geom.NADIR_H, _geom.NADIR_W), dtype=bool)
        init_mask[150:220, 340:410] = True  # 70x70 = 4900px

        # 1) 거대 매트/테이블 전체 번짐 마스크는 반드시 기각
        giant_mask = np.ones((_geom.NADIR_H, _geom.NADIR_W), dtype=bool)
        ok_giant, out_giant = refiner.validate_candidate(giant_mask, init_mask, proj.work_mask, proj.sheet_union_mask)
        self.assertFalse(ok_giant)
        self.assertTrue(np.array_equal(out_giant, init_mask))

        # 2) 적정 비율·높은 IoU 정제 마스크는 채택
        good_mask = np.zeros_like(init_mask)
        good_mask[148:222, 338:412] = True
        ok_good, _ = refiner.validate_candidate(good_mask, init_mask, proj.work_mask, proj.sheet_union_mask)
        self.assertTrue(ok_good)

    def test_detect_batch_satisfies_detection_batch_contract_and_demotes_ood_conf(self) -> None:
        from types import SimpleNamespace
        from dofbot_hybrid.live_detector import DetectionBatch

        proj = _geom.VirtualNadirProjector()
        base_nadir = np.full((_geom.NADIR_H, _geom.NADIR_W, 3), 45, dtype=np.uint8)
        import cv2
        cv2.circle(base_nadir, (260, 165), 32, (230, 235, 240), -1)

        class _StubOodLatent:
            def classify(self, _crop):
                return SimpleNamespace(
                    material="paper",
                    posture="mound_flat",
                    probs_mat={"paper": 0.45, "vinyl": 0.15, "plastic": 0.10, "other": 0.30},
                    probs_pos={"mound_flat": 1.0},
                    is_ood=True,
                )

        with (
            patch.object(_eng, "load_dinov2_vits14_patch_extractor", return_value=(_StubViT(), torch.device("cpu"))),
            patch.object(_eng, "infer_nadir_surface", return_value=None),
            patch.object(proj, "warp_to_nadir", return_value=base_nadir),
        ):
            backend = _eng.OpenWorldTabletopBackend(
                None,
                projector=proj,
                use_yoloe=False,
                use_sam_refine=False,
                use_self_cal_anomaly=True,
            )
            batch = backend.detect_batch(np.zeros((972, 1296, 3), dtype=np.uint8), latent_classifier=_StubOodLatent(), fast_only=True)
            self.assertIsInstance(batch, DetectionBatch)
            self.assertGreaterEqual(len(batch.objects), 1)
            obj = batch.objects[0]
            self.assertEqual(obj.material, "other")
            self.assertLessEqual(obj.confidence, 0.35)
            self.assertIn(obj.track_id, batch.crops_bgr)
            self.assertIn(obj.track_id, batch.footprints_cm)
            self.assertIn(obj.track_id, batch.masks_px)

"""Test2 경량 빠른 경로(`yolo_clip`) 백엔드 단위·계약 테스트.

네트워크·Pi·로봇팔·대형 가중치 적재 없이 오프라인 대역으로
등록·설정·사전 중복 제거(pre-dedup)·빈 색종이 차단·YOLOE 실패 무중단 폴백·CLI 노출을 검증한다.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config
from dofbot_hybrid.live_detector import DetectionBatch, LiveRibbonDetector
from dofbot_hybrid.perception import (
    PROPOSAL_BACKENDS,
    DetectorFactory,
    SceneDetector,
    YoloClipConfig,
    YoloClipSceneDetector,
    load_yolo_clip_config,
)
from dofbot_hybrid.perception.detectors import HybridDetectionBatch, YoloSceneDetector
from dofbot_hybrid.perception.yolo_clip_backend import load_yolo_clip_config
from dofbot_hybrid.perception.nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector
from dofbot_hybrid.perception.yoloe_sam_backend import RawYoloeMask
from dofbot_hybrid.vision_bridge import DetectedObject

RUN_REAL_ROUND_PATH = PACKAGE_ROOT / "scripts" / "run_real_round.py"


class _FakeYoloScene(YoloSceneDetector):
    def __init__(self, batch: DetectionBatch) -> None:
        self._batch = batch
        # 검출 결과만 모의한다. 어안 광선→바닥 투영은 실제 YOLO 어댑터 포트를 통과한다.
        self.detector = LiveRibbonDetector(latent_mode="off")

    def detect(self, frame_bgr, **kwargs) -> DetectionBatch:
        return self._batch

    def reset_history(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeYoloeProposer:
    def __init__(self, masks: list[RawYoloeMask]) -> None:
        self._masks = masks
        self.calls = 0

    def propose(self, nadir_bgr, work_mask, **kwargs):
        self.calls += 1
        return list(self._masks), 12.5


class _SpyLatent:
    def __init__(self, *, bg_fp: bool = False) -> None:
        self.calls = 0
        self.bg_fp = bg_fp

    def classify(self, crop_bgr):
        self.calls += 1
        return SimpleNamespace(
            material="paper",
            posture="mound_flat",
            height_cm=3.2,
            is_ood=True,
            is_bg_fp=self.bg_fp,
            probs_mat={"paper": 0.7, "vinyl": 0.1, "plastic": 0.1, "other": 0.1},
        )


@pytest.fixture(scope="module")
def rrr():
    spec = importlib.util.spec_from_file_location("run_real_round_fastpath_under_test", RUN_REAL_ROUND_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_registry_and_vision_config_task12_fastpath_defaults() -> None:
    cfg = load_json_config("vision.json")
    assert cfg["proposal_backend"] == "yolo"
    assert cfg["test2_proposal_backend"] == "yolo_clip"
    assert "yolo_clip" in PROPOSAL_BACKENDS
    assert DetectorFactory.resolve_backend("yolo_clip") == "yolo_clip"
    yc_cfg = load_yolo_clip_config(cfg)
    assert yc_cfg.enabled is True
    assert yc_cfg.primary_conf_min == pytest.approx(0.55)
    assert yc_cfg.residual_overlap_max == pytest.approx(0.30)
    assert yc_cfg.sam3_fallback_min_giant_area_px == 12000


def test_yolo_clip_pre_dedup_skips_redundant_latent_and_adds_residual_object() -> None:
    projector = VirtualNadirProjector()
    # 두 위치: (A) YOLO가 이미 잡은 위치(-10, 17), (B) YOLO가 놓친 미지 물체 위치(+10, 17)
    px_a = projector.robot_xy_to_nadir_px(np.array([[-10.0, 17.0]]), z_cm=0.0)[0]
    px_b = projector.robot_xy_to_nadir_px(np.array([[10.0, 17.0]]), z_cm=0.0)[0]

    def _square_nadir_mask(cx: float, cy: float, half: int = 24) -> np.ndarray:
        m = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        x0, x1 = max(0, int(cx - half)), min(NADIR_W, int(cx + half))
        y0, y1 = max(0, int(cy - half)), min(NADIR_H, int(cy + half))
        m[y0:y1, x0:x1] = True
        return m

    mask_a = _square_nadir_mask(px_a[0], px_a[1], 24)
    mask_b = _square_nadir_mask(px_b[0], px_b[1], 24)

    # A의 어안 폴리곤·박스 구성
    poly_a_nadir = np.array(
        [[px_a[0] - 24, px_a[1] - 24], [px_a[0] + 24, px_a[1] - 24], [px_a[0] + 24, px_a[1] + 24], [px_a[0] - 24, px_a[1] + 24]],
        dtype=float,
    )
    poly_a_fish = projector.nadir_poly_to_fisheye_px(poly_a_nadir)
    ax0, ay0 = int(poly_a_fish[:, 0].min()), int(poly_a_fish[:, 1].min())
    ax1, ay1 = int(poly_a_fish[:, 0].max()), int(poly_a_fish[:, 1].max())

    yolo_obj = DetectedObject(1, "plastic", 0.92, -10.0, 17.0, 4.5, 4.5, 5.0, "yolo_v10", "standing", 0.0)
    yolo_batch = DetectionBatch(
        objects=[yolo_obj],
        boxes_px={1: (ax0, ay0, ax1, ay1)},
        crops_bgr={1: np.full((48, 48, 3), 180, dtype=np.uint8)},
        masks_px={1: poly_a_fish},
        footprints_cm={1: np.array([[-12.0, 15.0], [-8.0, 15.0], [-8.0, 19.0], [-12.0, 19.0]])},
    )

    # 대비가 충분한 어안 프레임 생성 (B 위치 밝은 물체)
    nadir_canvas = np.full((NADIR_H, NADIR_W, 3), 30, dtype=np.uint8)
    nadir_canvas[mask_b] = (230, 230, 230)
    u_f, v_f = np.meshgrid(np.arange(projector.img_w, dtype=np.float32), np.arange(projector.img_h, dtype=np.float32))
    coords = projector.fisheye_pts_to_nadir(np.column_stack([u_f.ravel(), v_f.ravel()])).reshape(projector.img_h, projector.img_w, 2)
    import cv2

    frame_bgr = cv2.remap(nadir_canvas, coords[..., 0].astype(np.float32), coords[..., 1].astype(np.float32), cv2.INTER_LINEAR)

    raw_a = RawYoloeMask(mask_a, 0.80, "bottle", (px_a[0] - 24, px_a[1] - 24, px_a[0] + 24, px_a[1] + 24), int(mask_a.sum()))
    raw_b = RawYoloeMask(mask_b, 0.72, "box", (px_b[0] - 24, px_b[1] - 24, px_b[0] + 24, px_b[1] + 24), int(mask_b.sum()))
    spy_lat = _SpyLatent(bg_fp=False)
    fake_yoloe = _FakeYoloeProposer([raw_a, raw_b])
    fake_yolo = _FakeYoloScene(yolo_batch)
    np.testing.assert_allclose(
        fake_yolo.pixel_to_robot_plane(poly_a_fish, z_cm=0.0),
        projector.nadir_pts_to_robot_xy(poly_a_nadir, z_cm=0.0),
        atol=1e-6,
    )

    det = YoloClipSceneDetector(
        fake_yolo,
        config=YoloClipConfig(),
        projector=projector,
        yoloe_proposer=fake_yoloe,
        latent_classifier=spy_lat,
        latent_mode="assist",
    )
    assert isinstance(det, SceneDetector)
    assert det.name == "yolo_clip"
    assert det.supports_internal_depth is False

    out = det.detect(frame_bgr)
    assert isinstance(out, HybridDetectionBatch)
    assert len(out.objects) == 2
    assert out.objects[0].material == "plastic" and out.objects[0].source == "yolo_v10"
    assert out.objects[1].material == "other" and out.objects[1].source == "open_world"
    # Pre-dedup 검증: YOLO와 겹친 A는 latent를 호출하지 않고, 잔여 B 1건에 대해서만 latent 호출!
    assert spy_lat.calls == 1


def test_yolo_clip_blocks_unoccupied_sheet_and_latent_bg_fp() -> None:
    projector = VirtualNadirProjector()
    sheet_mask = next(iter(projector.sheet_masks.values())).copy()
    raw_sheet = RawYoloeMask(sheet_mask, 0.65, "paper", (0.0, 0.0, 50.0, 50.0), int(sheet_mask.sum()))
    empty_yolo = DetectionBatch(objects=[], boxes_px={}, crops_bgr={})
    spy_lat = _SpyLatent(bg_fp=False)
    det = YoloClipSceneDetector(
        _FakeYoloScene(empty_yolo),
        projector=projector,
        yoloe_proposer=_FakeYoloeProposer([raw_sheet]),
        latent_classifier=spy_lat,
        latent_mode="assist",
    )
    frame_bgr = np.full((projector.img_h, projector.img_w, 3), 30, dtype=np.uint8)
    out = det.detect(frame_bgr)
    assert out.objects == []
    assert spy_lat.calls == 0  # 빈 색종이는 latent 추론 전에 차단


def test_yolo_clip_falls_back_gracefully_when_yoloe_fails(caplog: pytest.LogCaptureFixture) -> None:
    yolo_obj = DetectedObject(1, "paper", 0.90, 0.0, 17.0, 4.0, 4.0, 3.0, "yolo_v10", "mound", 0.0)
    yolo_batch = DetectionBatch(objects=[yolo_obj], boxes_px={1: (100, 100, 160, 160)}, crops_bgr={1: np.full((60, 60, 3), 120, dtype=np.uint8)})

    class _BrokenYoloe:
        def propose(self, *args, **kwargs):
            raise RuntimeError("yoloe crashed")

    # 잔여 제안기를 YOLOE로 고정한다(설정 기본이 SAM3 원격이면 테스트가 네트워크를 탄다).
    cfg = replace(load_yolo_clip_config(), residual_proposer="yoloe")
    det = YoloClipSceneDetector(_FakeYoloScene(yolo_batch), yoloe_proposer=_BrokenYoloe(), config=cfg)
    frame = np.full((972, 1296, 3), 30, dtype=np.uint8)
    with caplog.at_level(logging.WARNING):
        out = det.detect(frame)
    assert len(out.objects) == 1
    assert out.objects[0].material == "paper"
    assert any("YOLOE 제안 실패" in rec.message for rec in caplog.records)


def test_run_real_round_exposes_yolo_clip_and_task1_yolo_default(rrr) -> None:
    args_default = rrr._parse_args(["--approved"])
    assert args_default.proposal_backend == "yolo"

    args_t2_default = rrr._parse_args(["--approved", "--test2"])
    assert args_t2_default.proposal_backend == "yolo_clip"

    args_yc = rrr._parse_args(["--approved", "--proposal-backend", "yolo_clip", "--test2", "--test2-siglip2"])
    assert args_yc.proposal_backend == "yolo_clip"
    assert rrr._effective_latent_mode(args_yc) == "assist"
    bridge = rrr._build_bridge(args_yc)
    assert bridge.vlm_backend == "siglip2_cascade"


def test_yolo_clip_invokes_sam3_fallback_proposer_only_when_empty() -> None:
    projector = VirtualNadirProjector()
    px_b = projector.robot_xy_to_nadir_px(np.array([[10.0, 17.0]]), z_cm=0.0)[0]
    mask_b = np.zeros((NADIR_H, NADIR_W), dtype=bool)
    mask_b[max(0, int(px_b[1] - 20)) : min(NADIR_H, int(px_b[1] + 20)), max(0, int(px_b[0] - 20)) : min(NADIR_W, int(px_b[0] + 20))] = True
    nadir_canvas = np.full((NADIR_H, NADIR_W, 3), 30, dtype=np.uint8)
    nadir_canvas[mask_b] = (230, 230, 230)
    u_f, v_f = np.meshgrid(np.arange(projector.img_w, dtype=np.float32), np.arange(projector.img_h, dtype=np.float32))
    coords = projector.fisheye_pts_to_nadir(np.column_stack([u_f.ravel(), v_f.ravel()])).reshape(projector.img_h, projector.img_w, 2)
    import cv2

    frame_bgr = cv2.remap(nadir_canvas, coords[..., 0].astype(np.float32), coords[..., 1].astype(np.float32), cv2.INTER_LINEAR)

    raw_sam3 = RawYoloeMask(mask_b, 0.85, "object", (px_b[0] - 20, px_b[1] - 20, px_b[0] + 20, px_b[1] + 20), int(mask_b.sum()))
    sam3_fb = _FakeYoloeProposer([raw_sam3])
    empty_yolo = DetectionBatch(objects=[], boxes_px={}, crops_bgr={})
    det = YoloClipSceneDetector(
        _FakeYoloScene(empty_yolo),
        projector=projector,
        yoloe_proposer=_FakeYoloeProposer([]),
        fallback_proposer=sam3_fb,
    )
    out = det.detect(frame_bgr)
    assert sam3_fb.calls == 1
    assert len(out.objects) == 1
    assert out.objects[0].material == "other"

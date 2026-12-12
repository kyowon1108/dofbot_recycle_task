"""Test2 CLIP 윤곽 마스킹 크롭, 종류 softmax_sum + none 차단, 4뷰 TTA, YOLOE 잔여 6종 연결, 6물체 약한 사전 확률 단위 테스트.

Pi·로봇팔·네트워크·대형 가중치 없이 오프라인으로 검증한다.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pytest
from PIL import Image

from dofbot_hybrid.live_detector import DetectionBatch
from dofbot_hybrid.material_classifier import VLMResult
from dofbot_hybrid.perception.detectors import YoloSceneDetector
from dofbot_hybrid.perception.yolo_clip_backend import (
    MaterialJudgeConfig,
    YoloClipConfig,
    YoloClipSceneDetector,
    _apply_clip_kind_and_posture,
    apply_scene6_weak_prior,
)
from dofbot_hybrid.siglip2_judge import (
    SigLIP2MaterialJudge,
    SigLIP2Score,
    _tta_rgb_views,
    build_masked_clip_crop,
    compute_kind_softmax_score,
    load_siglip2_judge_config,
    mask_crop_with_box_poly,
)
from dofbot_hybrid.vision_bridge import DetectedObject


def test_build_masked_clip_crop_masks_outside_and_pads() -> None:
    frame = np.full((120, 160, 3), 240, dtype=np.uint8)
    # 물체 내부만 파란색(200, 50, 20)
    frame[40:70, 50:90] = (200, 50, 20)
    poly = np.array([[50, 40], [89, 40], [89, 69], [50, 69]], dtype=np.float32)

    crop = build_masked_clip_crop(frame, poly, bg_val=114, pad_frac=0.15, dilate_px=0)
    assert crop is not None
    # bbox (40x30) + pad=round(0.15*40)=6 → 52x42
    assert crop.shape[:2] == (42, 52)
    # 바깥 패딩 픽셀은 단색 114
    assert tuple(crop[0, 0]) == (114, 114, 114)
    assert tuple(crop[-1, -1]) == (114, 114, 114)
    # 윤곽 내부 픽셀은 원본 유지
    assert tuple(crop[20, 25]) == (200, 50, 20)

    # 검정(0) 배경 옵션도 동일하게 작동
    crop_black = build_masked_clip_crop(frame, poly, bg_val=0, pad_frac=0.15, dilate_px=2)
    assert crop_black is not None and tuple(crop_black[0, 0]) == (0, 0, 0)

    # 유효하지 않은 폴리곤이면 None
    assert build_masked_clip_crop(frame, np.array([[10, 10], [20, 20]]), bg_val=114) is None


def test_mask_crop_with_box_poly_fallback() -> None:
    crop = np.full((30, 40, 3), 220, dtype=np.uint8)
    crop[10:20, 10:30] = (10, 180, 30)
    box = (100, 200, 140, 230)
    poly = np.array([[110, 210], [129, 210], [129, 219], [110, 219]], dtype=np.float32)
    out = mask_crop_with_box_poly(crop, box, poly, bg_val=114, pad_frac=0.15, dilate_px=0)
    # pad = round(0.15 * 40) = 6 → (30+12, 40+12)
    assert out.shape[:2] == (42, 52)
    assert tuple(out[0, 0]) == (114, 114, 114)
    assert tuple(out[6 + 15, 6 + 20]) == (10, 180, 30)


def test_tta_rgb_views_counts() -> None:
    im = Image.fromarray(np.zeros((16, 20, 3), dtype=np.uint8))
    assert len(_tta_rgb_views(im, 1)) == 1
    assert len(_tta_rgb_views(im, 4)) == 4
    assert len(_tta_rgb_views(im, 8)) == 8


def test_compute_kind_softmax_score_and_none_reject_branch() -> None:
    id_names = ("paper_sheet", "paper_carton", "plastic_bag", "foil_wrapper", "pet_bottle", "plastic_cup")
    ood_names = ("metal_tool", "empty_background")
    id_buckets = {
        "paper_sheet": "paper",
        "paper_carton": "paper",
        "plastic_bag": "vinyl",
        "foil_wrapper": "vinyl",
        "pet_bottle": "plastic",
        "plastic_cup": "plastic",
    }
    eye = np.eye(8, dtype=np.float32)
    id_text, ood_text = eye[:6], eye[6:]

    # 1) 종이팩(paper_carton) 우세 → paper 수용, none_prob ≈ 0, top_material_bucket == paper_carton
    emb_carton = eye[1]
    sc = compute_kind_softmax_score(emb_carton, id_names, id_text, ood_names, ood_text, id_buckets, softmax_scale=10.0)
    assert sc.pred_material == "paper"
    assert sc.top_id_bucket == "paper_carton"
    assert sc.top_material_bucket == "paper_carton"
    assert sc.material_scores["paper"] > 0.99
    assert sc.none_prob < 0.01

    # 2) 금속 공구(metal_tool) 우세 → none_prob > 0.99 → softmax_sum 모드에서 explicit other 차단
    emb_tool = eye[6]
    sc_ood = compute_kind_softmax_score(emb_tool, id_names, id_text, ood_names, ood_text, id_buckets, softmax_scale=10.0)
    assert sc_ood.none_prob > 0.99
    assert sc_ood.top_ood_bucket == "metal_tool"

    cfg = replace(
        load_siglip2_judge_config(model="openai_clip"),
        score_mode="softmax_sum",
        none_reject_threshold=0.65,
        accept_prob_min=0.55,
        min_material_margin=0.15,
    )
    judge_acc = SigLIP2MaterialJudge(config=cfg, score_fn=lambda _im: sc)
    res_acc, _ = judge_acc.classify_with_score(np.zeros((20, 20, 3), dtype=np.uint8))
    assert res_acc.label == "paper" and (res_acc.reason or "").startswith("siglip2_accept:")

    judge_rej = SigLIP2MaterialJudge(config=cfg, score_fn=lambda _im: sc_ood)
    res_rej, _ = judge_rej.classify_with_score(np.zeros((20, 20, 3), dtype=np.uint8))
    assert res_rej.label == "other" and res_rej.raw_response == "other"
    assert (res_rej.reason or "").startswith("siglip2_ood_reject:metal_tool")


def test_yolo_clip_passes_masked_crop_and_maps_residual_kind() -> None:
    seen_crops: List[np.ndarray] = []

    class _SpyJudge:
        config = SimpleNamespace(
            model_key="openai_clip",
            mask_crop_enabled=True,
            mask_bg_val=114,
            mask_pad_frac=0.15,
            mask_dilate_px=0,
        )

        def classify_with_score(self, crop_bgr):
            seen_crops.append(crop_bgr)
            sc = SigLIP2Score(
                pred_material="paper",
                lse_score=1.2,
                material_margin=0.80,
                top_id_bucket="paper_sheet",
                top_ood_bucket="empty_background",
                material_scores={"paper": 0.90, "vinyl": 0.05, "plastic": 0.05},
                none_prob=0.02,
                top_material_bucket="paper_sheet",
            )
            return VLMResult("paper", "paper", None, 10.0, "local_vlm", reason="siglip2_accept:paper"), sc

    class _FakeYolo(YoloSceneDetector):
        def __init__(self, batch: DetectionBatch) -> None:
            self._batch = batch
            self.detector = SimpleNamespace(state_judge=None, latent_assist_cfg={}, posture_history_cfg={"decision_frames": 1})

        def detect(self, frame_bgr, **kwargs) -> DetectionBatch:
            return self._batch

        def reset_history(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _EmptyYoloe:
        def propose(self, *a, **k):
            return [], 0.0

    frame = np.full((120, 160, 3), 250, dtype=np.uint8)
    frame[40:70, 50:90] = (30, 80, 210)
    poly = np.array([[50, 40], [89, 40], [89, 69], [50, 69]], dtype=np.float32)
    obj = DetectedObject(1, "vinyl", 0.70, 0.0, 18.0, 4.0, 4.5, 3.5, "yolo_v10", "flat_pouch", 0.0, "", "snack_bag")
    batch = DetectionBatch(
        objects=[obj],
        boxes_px={1: (50, 40, 90, 70)},
        crops_bgr={1: frame[40:70, 50:90].copy()},
        masks_px={1: poly},
        footprints_cm={1: [[0.0, 18.0], [4.0, 18.0], [4.0, 22.0], [0.0, 22.0]]},
    )
    cfg = YoloClipConfig(
        material_judge=MaterialJudgeConfig(
            enabled=True,
            bucket_to_kind={"paper_sheet": "paper_ball", "paper_carton": "carton"},
        )
    )
    det = YoloClipSceneDetector(
        _FakeYolo(batch),
        config=cfg,
        yoloe_proposer=_EmptyYoloe(),
        material_judge=_SpyJudge(),
        single_judge=True,
    )
    out = det.detect(frame)
    assert len(seen_crops) == 1
    # 마스킹 패딩 바깥은 114 회색이어야 함(원본 250이 아님)
    assert tuple(seen_crops[0][0, 0]) == (114, 114, 114)
    # CLIP이 paper_sheet(paper_ball)로 재분류 → kind=paper_ball, posture=mound
    assert out.objects[0].material == "paper"
    assert out.objects[0].kind == "paper_ball"
    assert out.objects[0].posture == "mound"


def test_apply_clip_kind_and_posture_for_residuals() -> None:
    res_paper = DetectedObject(1, "paper", 0.60, 0.0, 18.0, 5.0, 6.0, 4.0, "local_vlm", "mound", 0.0)
    carton_obj = _apply_clip_kind_and_posture(res_paper, "carton")
    assert carton_obj.kind == "carton" and carton_obj.posture == "lying"

    ball_obj = _apply_clip_kind_and_posture(replace(res_paper, posture="flat"), "paper_ball")
    assert ball_obj.kind == "paper_ball" and ball_obj.posture == "mound"

    res_vinyl = DetectedObject(2, "vinyl", 0.60, 0.0, 18.0, 5.0, 6.0, 3.0, "local_vlm", "flat", 0.0)
    bundle_obj = _apply_clip_kind_and_posture(res_vinyl, "vinyl_bundle")
    assert bundle_obj.kind == "vinyl_bundle" and bundle_obj.posture == "mound"
    snack_obj = _apply_clip_kind_and_posture(res_vinyl, "snack_bag")
    assert snack_obj.kind == "snack_bag" and snack_obj.posture == "flat_pouch"


def test_scene6_weak_prior_guardrails() -> None:
    # 1) 6개가 아니면 미적용
    five = [{"paper": 0.9, "vinyl": 0.05, "plastic": 0.05}] * 5
    res5, applied5 = apply_scene6_weak_prior(five)
    assert not applied5 and len(res5) == 5

    # 2) 6개이고 1개만 애매한 2-2-2 장면 → 약한 사전 확률로 교정
    amb_scene = [
        {"paper": 0.92, "vinyl": 0.05, "plastic": 0.03},
        {"paper": 0.44, "vinyl": 0.51, "plastic": 0.05},  # gap=0.07 <= 0.25 → paper로 교정
        {"paper": 0.05, "vinyl": 0.90, "plastic": 0.05},
        {"paper": 0.04, "vinyl": 0.91, "plastic": 0.05},
        {"paper": 0.03, "vinyl": 0.04, "plastic": 0.93},
        {"paper": 0.02, "vinyl": 0.03, "plastic": 0.95},
    ]
    res_fix, applied_fix = apply_scene6_weak_prior(amb_scene, max_override_prob_gap=0.25, max_overrides=2)
    assert applied_fix is True
    assert res_fix[1] == "paper"

    # 3) 확실한 3-2-1 구성(비-2-2-2) → gap > 0.25 안전장치로 미적용
    non_222 = [
        {"paper": 0.95, "vinyl": 0.03, "plastic": 0.02},
        {"paper": 0.92, "vinyl": 0.05, "plastic": 0.03},
        {"paper": 0.90, "vinyl": 0.06, "plastic": 0.04},
        {"paper": 0.05, "vinyl": 0.90, "plastic": 0.05},
        {"paper": 0.05, "vinyl": 0.90, "plastic": 0.05},
        {"paper": 0.03, "vinyl": 0.04, "plastic": 0.93},
    ]
    res_safe, applied_safe = apply_scene6_weak_prior(non_222, max_override_prob_gap=0.25, max_overrides=2)
    assert applied_safe is False
    assert res_safe.count("paper") == 3

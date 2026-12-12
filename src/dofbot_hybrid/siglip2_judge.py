"""Test2 전용 SigLIP2 NegLabel LSE 2단 재질 판정기.

실행 환경: Mac Python 3.12 (open_clip + torch MPS, 오프라인 캐시 전용). 지연 단위는 ms.
2단계(재질 판정) `MaterialJudge` 입구에 연결되어, `latent v3` OOD·저신뢰로 승격된 크롭에 대해:
  1) `lse_score >= tau_accept` 및 재질 마진 충족 시 즉시 재질 반환(Qwen3-VL-8B 호출 생략)
  2) `lse_score <= tau_reject` 및 공구·비대상 부정 앵커 승리 시 명시적 `other`(`raw_response="other"`) 반환
  3) 중간 애매 구간 또는 SigLIP2 로드·추론 실패 시 경고 후 기존 Qwen3 판정기로 무중단 위임

모든 문턱·온도·프롬프트는 `configs/vision.json`의 `siglip2_judge` 블록에서 읽는다(하드코딩 금지).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Final, Literal

import numpy as np
from PIL import Image

from .config import PACKAGE_ROOT, load_json_config
from .material_classifier import (
    CropImage,
    LocalVLMClassifier,
    MaterialJudge,
    MaterialLabel,
    VLMResult,
    _to_rgb,
)

LOGGER = logging.getLogger(__name__)
TARGET_MATERIALS: Final[tuple[Literal["paper", "vinyl", "plastic"], ...]] = ("paper", "vinyl", "plastic")
AMBIGUOUS_POLICIES: Final[tuple[Literal["fallback", "clip_argmax", "other"], ...]] = ("fallback", "clip_argmax", "other")
SCORE_MODES: Final[tuple[Literal["max_sim", "softmax_sum"], ...]] = ("max_sim", "softmax_sum")
VALID_TTA_VIEWS: Final[tuple[int, ...]] = (1, 4, 8)


@dataclass(frozen=True, slots=True)
class SigLIP2Score:
    """단일 크롭에 대한 SigLIP2/CLIP 점수 요약."""

    pred_material: Literal["paper", "vinyl", "plastic"]
    lse_score: float
    material_margin: float
    top_id_bucket: str
    top_ood_bucket: str
    material_scores: dict[str, float]
    none_prob: float = 0.0
    top_material_bucket: str = ""
    bucket_probs: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class SigLIP2JudgeConfig:
    """`configs/vision.json`의 `siglip2_judge` 블록을 검증한 불변 설정."""

    enabled: bool
    model_key: str
    model_name: str
    pretrained: str
    hf_cache_dir: Path
    offline_only: bool
    device: str
    input_size: int
    pad_val: int
    tau_lse: float
    tau_reject: float
    tau_accept: float
    min_material_margin: float
    fallback_backend: str | None
    prompt_templates: tuple[str, ...]
    id_buckets: dict[str, Literal["paper", "vinyl", "plastic"]]
    id_bucket_phrases: dict[str, tuple[str, ...]]
    ood_bucket_phrases: dict[str, tuple[str, ...]]
    explicit_other_buckets: frozenset[str]
    ambiguous_policy: Literal["fallback", "clip_argmax", "other"] = "fallback"
    score_mode: Literal["max_sim", "softmax_sum"] = "max_sim"
    softmax_scale: float = 100.0
    none_reject_threshold: float = 0.65
    accept_prob_min: float = 0.55
    tta_views: int = 1
    mask_crop_enabled: bool = False
    mask_bg_val: int = 114
    mask_pad_frac: float = 0.15
    mask_dilate_px: int = 4


def _resolve_model_preset(
    raw: Mapping[str, Any],
    model: str | None = None,
) -> tuple[str, Mapping[str, Any]]:
    """`siglip2_judge.model` 및 `models` 맵에서 선택된 모델 프리셋을 찾는다.

    `models` 맵이 없는 평면 dict 입력도 하위 호환으로 허용한다.
    """
    models_map = raw.get("models")
    if not isinstance(models_map, Mapping):
        name = str(raw["model_name"]).strip()
        pretrained = str(raw["pretrained"]).strip()
        key = str(model or raw.get("model") or f"{name}:{pretrained}").strip()
        return key, raw

    selected = str(model if model is not None else raw.get("model", "")).strip()
    if not selected:
        raise ValueError(f"siglip2_judge.model이 비어 있습니다 (가능: {sorted(models_map)})")
    if selected in models_map and isinstance(models_map[selected], Mapping):
        return selected, models_map[selected]

    for key, spec in models_map.items():
        if not isinstance(spec, Mapping):
            continue
        tag = f"{str(spec.get('model_name', '')).strip()}:{str(spec.get('pretrained', '')).strip()}"
        if selected == tag:
            return str(key), spec

    valid_tags = [
        f"{k} ({v.get('model_name')}:{v.get('pretrained')})"
        for k, v in models_map.items()
        if isinstance(v, Mapping)
    ]
    raise ValueError(f"알 수 없는 siglip2_judge.model: {selected!r} (가능: {valid_tags})")


def load_siglip2_judge_config(
    data: Mapping[str, Any] | None = None,
    *,
    model: str | None = None,
) -> SigLIP2JudgeConfig:
    """`configs/vision.json`에서 `siglip2_judge` 설정을 읽고 선택된 모델 프리셋을 검증한다."""
    raw_root = load_json_config("vision.json") if data is None else data
    raw = raw_root.get("siglip2_judge") if "siglip2_judge" in raw_root else raw_root
    if not isinstance(raw, Mapping):
        raise ValueError("configs/vision.json에 siglip2_judge 블록이 없습니다.")

    model_key, preset = _resolve_model_preset(raw, model=model)
    # 최상위 명시 오버라이드 키가 있으면 프리셋보다 우선한다(단위 테스트·오버라이드 호환).
    merged: dict[str, Any] = {**preset, **{k: v for k, v in raw.items() if k != "models"}}
    # 모델 프리셋이 명시한 추론 방식·전처리·템플릿·문턱은 공통 최상위 기본값보다 우선한다.
    preset_override_keys = (
        "score_mode",
        "softmax_scale",
        "none_reject_threshold",
        "accept_prob_min",
        "tta_views",
        "mask_crop_enabled",
        "mask_bg_val",
        "mask_pad_frac",
        "mask_dilate_px",
        "prompt_templates",
        "pad_val",
    )
    for key in preset_override_keys:
        if key in preset:
            merged[key] = preset[key]
    if model is not None:
        # 호출자가 명시적으로 다른 모델을 고르면 해당 모델 프리셋의 이름·문턱·온도를 사용한다.
        for key in ("model_name", "pretrained", "tau_lse", "tau_reject", "tau_accept", "min_material_margin"):
            if key in preset:
                merged[key] = preset[key]
    # 모델별 문구 패치: 공통 id_bucket_phrases / ood_bucket_phrases에서 프리셋이 지정한 버킷 문구만 그 모델용으로 바꾼다.
    phrase_patch = preset.get("id_bucket_phrases_patch")
    if isinstance(phrase_patch, Mapping) and phrase_patch:
        unknown_patch = sorted(set(phrase_patch) - set(dict(merged["id_bucket_phrases"])))
        if unknown_patch:
            raise ValueError(f"id_bucket_phrases_patch에 없는 버킷: {unknown_patch}")
        merged["id_bucket_phrases"] = {**dict(merged["id_bucket_phrases"]), **dict(phrase_patch)}
    ood_patch = preset.get("ood_bucket_phrases_patch")
    if isinstance(ood_patch, Mapping) and ood_patch:
        unknown_ood = sorted(set(ood_patch) - set(dict(merged["ood_bucket_phrases"])))
        if unknown_ood:
            raise ValueError(f"ood_bucket_phrases_patch에 없는 버킷: {unknown_ood}")
        merged["ood_bucket_phrases"] = {**dict(merged["ood_bucket_phrases"]), **dict(ood_patch)}

    tau_lse = float(merged["tau_lse"])
    tau_reject = float(merged["tau_reject"])
    tau_accept = float(merged["tau_accept"])
    min_margin = float(merged.get("min_material_margin", 0.0))
    if tau_lse <= 0.0:
        raise ValueError(f"siglip2_judge.tau_lse는 양수여야 합니다: {tau_lse}")
    if tau_reject > tau_accept:
        raise ValueError(f"siglip2_judge.tau_reject({tau_reject})가 tau_accept({tau_accept})보다 클 수 없습니다.")

    cache_path = Path(str(merged["hf_cache_dir"]))
    if not cache_path.is_absolute():
        cache_path = PACKAGE_ROOT / cache_path

    templates = tuple(str(t) for t in merged["prompt_templates"] if str(t).strip())
    if not templates:
        raise ValueError("siglip2_judge.prompt_templates가 비어 있습니다.")

    id_buckets: dict[str, Literal["paper", "vinyl", "plastic"]] = {}
    for bucket, mat in dict(merged["id_buckets"]).items():
        if mat not in TARGET_MATERIALS:
            raise ValueError(f"허용되지 않은 ID 버킷 재질: {bucket!r} -> {mat!r}")
        id_buckets[str(bucket)] = mat  # type: ignore[assignment]
    if not id_buckets:
        raise ValueError("siglip2_judge.id_buckets가 비어 있습니다.")

    id_phrases = {
        str(k): tuple(str(p) for p in v if str(p).strip())
        for k, v in dict(merged["id_bucket_phrases"]).items()
    }
    if set(id_phrases) != set(id_buckets) or any(not v for v in id_phrases.values()):
        raise ValueError("siglip2_judge.id_bucket_phrases는 id_buckets 키와 일치하고 비어 있지 않아야 합니다.")

    ood_phrases = {
        str(k): tuple(str(p) for p in v if str(p).strip())
        for k, v in dict(merged["ood_bucket_phrases"]).items()
    }
    if not ood_phrases or any(not v for v in ood_phrases.values()):
        raise ValueError("siglip2_judge.ood_bucket_phrases가 비어 있습니다.")

    explicit_other = frozenset(str(k) for k in merged["explicit_other_buckets"])
    unknown_explicit = sorted(explicit_other - set(ood_phrases))
    if unknown_explicit:
        raise ValueError(f"ood_bucket_phrases에 없는 explicit_other_buckets 항목: {unknown_explicit}")

    fb = merged.get("fallback_backend")
    fallback_backend = None if fb is None or not str(fb).strip() else str(fb).strip()
    amb_raw = str(merged.get("ambiguous_policy", "fallback")).strip().lower()
    if amb_raw not in AMBIGUOUS_POLICIES:
        raise ValueError(f"siglip2_judge.ambiguous_policy 오류: {amb_raw!r} (가능: {AMBIGUOUS_POLICIES})")
    score_mode_raw = str(merged.get("score_mode", "max_sim")).strip().lower()
    if score_mode_raw not in SCORE_MODES:
        raise ValueError(f"siglip2_judge.score_mode 오류: {score_mode_raw!r} (가능: {SCORE_MODES})")
    softmax_scale = float(merged.get("softmax_scale", 100.0))
    if softmax_scale <= 0.0:
        raise ValueError(f"siglip2_judge.softmax_scale은 양수여야 합니다: {softmax_scale}")
    none_rej = float(merged.get("none_reject_threshold", 0.65))
    if not (0.0 <= none_rej <= 1.0):
        raise ValueError(f"siglip2_judge.none_reject_threshold 범위 오류: {none_rej}")
    accept_prob_min = float(merged.get("accept_prob_min", 0.55))
    if not (0.0 <= accept_prob_min <= 1.0):
        raise ValueError(f"siglip2_judge.accept_prob_min 범위 오류: {accept_prob_min}")
    tta_views = int(merged.get("tta_views", 1))
    if tta_views not in VALID_TTA_VIEWS:
        raise ValueError(f"siglip2_judge.tta_views 오류: {tta_views} (가능: {VALID_TTA_VIEWS})")
    mask_bg_val = int(merged.get("mask_bg_val", merged.get("pad_val", 114)))
    if not (0 <= mask_bg_val <= 255):
        raise ValueError(f"siglip2_judge.mask_bg_val 범위 오류: {mask_bg_val}")
    mask_pad_frac = float(merged.get("mask_pad_frac", 0.15))
    if mask_pad_frac < 0.0:
        raise ValueError(f"siglip2_judge.mask_pad_frac는 0 이상이어야 합니다: {mask_pad_frac}")
    mask_dilate_px = int(merged.get("mask_dilate_px", 4))
    if mask_dilate_px < 0:
        raise ValueError(f"siglip2_judge.mask_dilate_px는 0 이상이어야 합니다: {mask_dilate_px}")

    return SigLIP2JudgeConfig(
        enabled=bool(merged.get("enabled", False)),
        model_key=model_key,
        model_name=str(merged["model_name"]).strip(),
        pretrained=str(merged["pretrained"]).strip(),
        hf_cache_dir=cache_path,
        offline_only=bool(merged.get("offline_only", True)),
        device=str(merged.get("device", "mps")).strip(),
        input_size=int(merged.get("input_size", 256)),
        pad_val=int(merged.get("pad_val", 114)),
        tau_lse=tau_lse,
        tau_reject=tau_reject,
        tau_accept=tau_accept,
        min_material_margin=min_margin,
        fallback_backend=fallback_backend,
        prompt_templates=templates,
        id_buckets=id_buckets,
        id_bucket_phrases=id_phrases,
        ood_bucket_phrases=ood_phrases,
        explicit_other_buckets=explicit_other,
        ambiguous_policy=amb_raw,  # type: ignore[arg-type]
        score_mode=score_mode_raw,  # type: ignore[arg-type]
        softmax_scale=softmax_scale,
        none_reject_threshold=none_rej,
        accept_prob_min=accept_prob_min,
        tta_views=tta_views,
        mask_crop_enabled=bool(merged.get("mask_crop_enabled", False)),
        mask_bg_val=mask_bg_val,
        mask_pad_frac=mask_pad_frac,
        mask_dilate_px=mask_dilate_px,
    )


def build_masked_clip_crop(
    frame_bgr: np.ndarray,
    mask_poly: Any,
    *,
    bg_val: int = 114,
    pad_frac: float = 0.15,
    dilate_px: int = 4,
) -> np.ndarray | None:
    """전체 영상에서 윤곽(폴리곤) 내부만 남기고 바깥을 단색으로 채운 여유 크롭(BGR)을 만든다.

    2026-12-12 평가(experiments/20261212_t2_run4/REPORT_clip_agy.md):
    주변 색종이·AprilTag·팔 배경이 섞이는 bbox 원본보다 윤곽 마스킹 + 15% 여유 + 4px 팽창 + 회색 114 배경이
    Test2 처음 보는 물체에서 더 강건하다(검정 0 배경 대비 흰 비닐·컵 가장자리 과대비 방지).
    """
    import cv2

    if frame_bgr is None or not getattr(frame_bgr, "size", 0) or mask_poly is None:
        return None
    pts = np.asarray(mask_poly, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3 or not np.isfinite(pts).all():
        return None
    h_img, w_img = frame_bgr.shape[:2]
    ipts = np.rint(pts).astype(np.int32)
    x, y, w, h = cv2.boundingRect(ipts)
    if w < 2 or h < 2:
        return None
    pad = int(round(float(pad_frac) * float(max(w, h))))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    region = frame_bgr[y1:y2, x1:x2]
    mask = np.zeros(region.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [ipts - np.array([x1, y1], dtype=np.int32)], 255)
    if int(dilate_px) > 0:
        r = int(dilate_px)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask = cv2.dilate(mask, kernel)
    out = np.full_like(region, int(bg_val))
    out[mask > 0] = region[mask > 0]
    return out


def mask_crop_with_box_poly(
    crop_bgr: np.ndarray,
    box_px: Any,
    mask_poly: Any,
    *,
    bg_val: int = 114,
    pad_frac: float = 0.15,
    dilate_px: int = 4,
) -> np.ndarray:
    """전체 프레임이 없을 때 기존 bbox 크롭에 윤곽 마스킹과 단색 여유 패딩을 적용한다(Task1 관문 폴백용)."""
    import cv2

    if crop_bgr is None or not getattr(crop_bgr, "size", 0) or box_px is None or mask_poly is None:
        return crop_bgr
    pts = np.asarray(mask_poly, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3 or not np.isfinite(pts).all():
        return crop_bgr
    x1, y1 = int(box_px[0]), int(box_px[1])
    h, w = crop_bgr.shape[:2]
    ipts = np.rint(pts - np.array([float(x1), float(y1)], dtype=np.float32)).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [ipts], 255)
    if int(dilate_px) > 0:
        r = int(dilate_px)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask = cv2.dilate(mask, kernel)
    masked = np.full_like(crop_bgr, int(bg_val))
    masked[mask > 0] = crop_bgr[mask > 0]
    pad = int(round(float(pad_frac) * float(max(w, h))))
    if pad <= 0:
        return masked
    canvas = np.full((h + 2 * pad, w + 2 * pad, 3), int(bg_val), dtype=masked.dtype)
    canvas[pad : pad + h, pad : pad + w] = masked
    return canvas


def _letterbox_rgb(image: Image.Image, size: int, pad_val: int) -> Image.Image:
    """종횡비를 보존해 정사각 letterbox RGB PIL 이미지를 만든다(`letterbox_256`과 동일 기하)."""
    import cv2

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    scale = float(size) / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), int(pad_val), dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return Image.fromarray(canvas)


def _tta_rgb_views(image_rgb: Image.Image, n_views: int) -> list[Image.Image]:
    """회전(4뷰: 90°×4) 또는 회전×좌우반전(8뷰) TTA 뷰 목록을 만든다."""
    if n_views <= 1:
        return [image_rgb]
    rots = [
        image_rgb,
        image_rgb.transpose(Image.Transpose.ROTATE_90),
        image_rgb.transpose(Image.Transpose.ROTATE_180),
        image_rgb.transpose(Image.Transpose.ROTATE_270),
    ]
    if n_views == 4:
        return rots
    out: list[Image.Image] = []
    for im in rots:
        out.append(im)
        out.append(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    return out


def compute_neglabel_lse(
    img_emb: np.ndarray,
    id_names: tuple[str, ...],
    id_text: np.ndarray,
    ood_names: tuple[str, ...],
    ood_text: np.ndarray,
    id_buckets: Mapping[str, Literal["paper", "vinyl", "plastic"]],
    tau_lse: float,
) -> SigLIP2Score:
    """L2 정규화 이미지 임베딩과 사전 계산 텍스트 임베딩으로 NegLabel LSE 점수를 산출한다."""
    vec = np.asarray(img_emb, dtype=np.float32).reshape(-1)
    sim_id = np.einsum("d,kd->k", vec, np.asarray(id_text, dtype=np.float32)).astype(np.float64)
    sim_ood = np.einsum("d,kd->k", vec, np.asarray(ood_text, dtype=np.float32)).astype(np.float64)

    mat_scores: dict[str, float] = {}
    for mat in TARGET_MATERIALS:
        idxs = [i for i, bname in enumerate(id_names) if id_buckets[bname] == mat]
        mat_scores[mat] = float(sim_id[idxs].max()) if idxs else -1e9

    ranked = sorted(TARGET_MATERIALS, key=lambda m: mat_scores[m], reverse=True)
    pred_mat = ranked[0]
    mat_margin = float(mat_scores[ranked[0]] - mat_scores[ranked[1]])
    top_id_bucket = id_names[int(sim_id.argmax())]
    pred_idxs = [i for i, bname in enumerate(id_names) if id_buckets[bname] == pred_mat]
    top_mat_bucket = id_names[max(pred_idxs, key=lambda i: float(sim_id[i]))] if pred_idxs else top_id_bucket
    top_ood_bucket = ood_names[int(sim_ood.argmax())]

    lse_id = float(np.logaddexp.reduce(sim_id / float(tau_lse)))
    lse_ood = float(np.logaddexp.reduce(sim_ood / float(tau_lse)))
    lse_score = lse_id - lse_ood

    return SigLIP2Score(
        pred_material=pred_mat,
        lse_score=lse_score,
        material_margin=mat_margin,
        top_id_bucket=top_id_bucket,
        top_ood_bucket=top_ood_bucket,
        material_scores=mat_scores,
        none_prob=0.0,
        top_material_bucket=top_mat_bucket,
    )


def compute_kind_softmax_score(
    img_emb: np.ndarray,
    id_names: tuple[str, ...],
    id_text: np.ndarray,
    ood_names: tuple[str, ...],
    ood_text: np.ndarray,
    id_buckets: Mapping[str, Literal["paper", "vinyl", "plastic"]],
    *,
    softmax_scale: float = 100.0,
    tau_lse: float = 0.05,
) -> SigLIP2Score:
    """종류(ID 버킷) + 비대상(OOD/none 버킷) 전체 softmax 확률에서 재질별 종류 확률 합과 none 확률을 산출한다."""
    vec = np.asarray(img_emb, dtype=np.float32).reshape(-1)
    sim_id = np.einsum("d,kd->k", vec, np.asarray(id_text, dtype=np.float32)).astype(np.float64)
    sim_ood = np.einsum("d,kd->k", vec, np.asarray(ood_text, dtype=np.float32)).astype(np.float64)

    all_logits = float(softmax_scale) * np.concatenate([sim_id, sim_ood], axis=0)
    all_logits = all_logits - float(all_logits.max())
    probs = np.exp(all_logits)
    probs = probs / max(float(probs.sum()), 1e-12)

    n_id = len(id_names)
    id_probs = probs[:n_id]
    ood_probs = probs[n_id:]
    none_prob = float(ood_probs.sum())
    id_sum = max(float(id_probs.sum()), 1e-12)
    norm_id = id_probs / id_sum

    bucket_probs = {id_names[i]: float(norm_id[i]) for i in range(n_id)}
    mat_scores: dict[str, float] = {
        mat: float(sum(norm_id[i] for i, bname in enumerate(id_names) if id_buckets[bname] == mat))
        for mat in TARGET_MATERIALS
    }
    ranked = sorted(TARGET_MATERIALS, key=lambda m: mat_scores[m], reverse=True)
    pred_mat = ranked[0]
    mat_margin = float(mat_scores[ranked[0]] - mat_scores[ranked[1]])
    top_id_bucket = id_names[int(id_probs.argmax())]
    pred_idxs = [i for i, bname in enumerate(id_names) if id_buckets[bname] == pred_mat]
    top_mat_bucket = id_names[max(pred_idxs, key=lambda i: float(id_probs[i]))] if pred_idxs else top_id_bucket
    top_ood_bucket = ood_names[int(ood_probs.argmax())]

    lse_id = float(np.logaddexp.reduce(sim_id / float(tau_lse)))
    lse_ood = float(np.logaddexp.reduce(sim_ood / float(tau_lse)))
    lse_score = lse_id - lse_ood

    return SigLIP2Score(
        pred_material=pred_mat,
        lse_score=lse_score,
        material_margin=mat_margin,
        top_id_bucket=top_id_bucket,
        top_ood_bucket=top_ood_bucket,
        material_scores=mat_scores,
        none_prob=none_prob,
        top_material_bucket=top_mat_bucket,
        bucket_probs=bucket_probs,
    )


class _OpenClipSigLIP2Backend:
    """로컬 캐시 전용 open_clip SigLIP2 이미지 인코더 및 사전 계산 텍스트 임베딩."""

    def __init__(self, config: SigLIP2JudgeConfig) -> None:
        self.config = config
        self._device: Any = None
        self._model: Any = None
        self._preprocess: Any = None
        self._id_names: tuple[str, ...] = ()
        self._id_text: np.ndarray | None = None
        self._ood_names: tuple[str, ...] = ()
        self._ood_text: np.ndarray | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        os.environ.setdefault("HF_HOME", str(self.config.hf_cache_dir))
        if self.config.offline_only:
            os.environ["HF_HUB_OFFLINE"] = "1"

        import open_clip
        import torch

        dev_str = self.config.device
        if dev_str == "mps" and not torch.backends.mps.is_available():
            LOGGER.warning("SigLIP2 MPS 미가용 → CPU로 대체합니다.")
            dev_str = "cpu"
        device = torch.device(dev_str)

        import warnings

        # 2026-12-10 실측: 'ViT-B-16' + 'openai'는 QuickGELU 불일치 경고와 함께 활성화 함수가 틀린 모델을 올린다
        # (우리 물체 33개 중 19개만 정답). 그 경고만 오류로 바꾸고 다른 경고는 원래 필터대로 둔다.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*QuickGELU mismatch.*")
            try:
                # HF_HOME이 다른 곳(예: ~/.cache/huggingface)으로 지정돼 있어도 설정의 캐시에서 읽게 cache_dir를 직접 준다
                # (2026-12-12: HF_HOME=~/.cache + 오프라인이면 openai_clip 로드 실패 → 판정 단계가 조용히 꺼졌음).
                model, _, preprocess_val = open_clip.create_model_and_transforms(
                    self.config.model_name,
                    pretrained=self.config.pretrained,
                    cache_dir=str(Path(self.config.hf_cache_dir) / "hub"),
                )
            except UserWarning as exc:
                raise ValueError(f"CLIP 구성 오류({self.config.model_name}:{self.config.pretrained}): {exc}") from exc
        tokenizer = open_clip.get_tokenizer(self.config.model_name)
        model = model.to(device).eval()

        id_names = tuple(self.config.id_bucket_phrases.keys())
        ood_names = tuple(self.config.ood_bucket_phrases.keys())
        id_text = self._encode_text_groups(model, tokenizer, self.config.id_bucket_phrases, id_names, device)
        ood_text = self._encode_text_groups(model, tokenizer, self.config.ood_bucket_phrases, ood_names, device)

        self._device = device
        self._model = model
        self._preprocess = preprocess_val
        self._id_names = id_names
        self._id_text = id_text
        self._ood_names = ood_names
        self._ood_text = ood_text

    def _encode_text_groups(
        self,
        model: Any,
        tokenizer: Any,
        groups: Mapping[str, tuple[str, ...]],
        names: tuple[str, ...],
        device: Any,
    ) -> np.ndarray:
        import torch

        embs = []
        with torch.inference_mode():
            for key in names:
                texts = [tpl.format(phrase) for phrase in groups[key] for tpl in self.config.prompt_templates]
                toks = tokenizer(texts).to(device)
                te = model.encode_text(toks)
                te = torch.nn.functional.normalize(te.float(), dim=-1)
                mean_e = te.mean(dim=0)
                mean_e = mean_e / torch.clamp(mean_e.norm(), min=1e-8)
                embs.append(mean_e.cpu().numpy())
        return np.stack(embs, axis=0)

    def embed_images(self, images_rgb: list[Image.Image], *, use_tta: bool = False) -> np.ndarray:
        """정규화한 이미지 임베딩 (N, D). 한 장면의 크롭을 한 번에 넣어 물체 수만큼 모델을 부르지 않는다.
        Task1 사진첩 관문이 재질 판정과 같은 모델·전처리를 쓰게 한다(기본 1뷰로 기존 사진첩 임베딩 호환 유지)."""
        import torch

        self.load()
        assert self._model is not None and self._preprocess is not None
        n_views = self.config.tta_views if use_tta else 1
        pad_val = self.config.mask_bg_val if self.config.mask_crop_enabled else self.config.pad_val
        tensors = [
            self._preprocess(_letterbox_rgb(v, self.config.input_size, pad_val))
            for im in images_rgb
            for v in _tta_rgb_views(im, n_views)
        ]
        batch = torch.stack(tensors).to(self._device)
        with torch.inference_mode():
            emb = torch.nn.functional.normalize(self._model.encode_image(batch).float(), dim=-1)
            if self._device.type == "mps":
                torch.mps.synchronize()
        arr = emb.cpu().numpy()
        if n_views > 1:
            arr = arr.reshape(len(images_rgb), n_views, -1).mean(axis=1)
            arr = arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8, None)
        return arr

    def score_image(self, image_rgb: Image.Image) -> SigLIP2Score:
        import torch

        self.load()
        assert self._model is not None and self._preprocess is not None
        assert self._id_text is not None and self._ood_text is not None

        n_views = self.config.tta_views
        pad_val = self.config.mask_bg_val if self.config.mask_crop_enabled else self.config.pad_val
        views = _tta_rgb_views(image_rgb, n_views)
        batch = torch.stack([
            self._preprocess(_letterbox_rgb(v, self.config.input_size, pad_val)) for v in views
        ]).to(self._device)
        with torch.inference_mode():
            emb = self._model.encode_image(batch)
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
            if self._device.type == "mps":
                torch.mps.synchronize()
            emb_arr = emb.cpu().numpy()
        if len(views) > 1:
            emb_np = emb_arr.mean(axis=0)
            emb_np = emb_np / max(float(np.linalg.norm(emb_np)), 1e-8)
        else:
            emb_np = emb_arr[0]

        if self.config.score_mode == "softmax_sum":
            return compute_kind_softmax_score(
                emb_np,
                self._id_names,
                self._id_text,
                self._ood_names,
                self._ood_text,
                self.config.id_buckets,
                softmax_scale=self.config.softmax_scale,
                tau_lse=self.config.tau_lse,
            )
        return compute_neglabel_lse(
            emb_np,
            self._id_names,
            self._id_text,
            self._ood_names,
            self._ood_text,
            self.config.id_buckets,
            self.config.tau_lse,
        )


class SigLIP2MaterialJudge(LocalVLMClassifier):
    """Test2 전용 SigLIP2 NegLabel LSE 2단 재질 판정기.

    - `MaterialJudge` Protocol (`judge_id`, `supports_wrist_views=False`, `supports_token_scores=False`, `classify_crop`) 구현.
    - 모델은 첫 `classify_crop()` 호출 시 지연 로드한다.
    - SigLIP2 로드·추론 실패 시 예외로 판을 멈추지 않고 경고 후 기존 Qwen3 폴백 판정기로 위임한다.
    """

    judge_id: str = "siglip2_cascade"
    supports_wrist_views: bool = False
    supports_token_scores: bool = False

    def __init__(
        self,
        config: SigLIP2JudgeConfig | None = None,
        *,
        fallback: MaterialJudge | None = None,
        fallback_factory: Callable[[], MaterialJudge] | None = None,
        score_fn: Callable[[Image.Image], SigLIP2Score] | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else load_siglip2_judge_config()
        self._fallback: MaterialJudge | None = fallback
        self._fallback_factory = fallback_factory
        self._backend: _OpenClipSigLIP2Backend | None = None if score_fn is not None else _OpenClipSigLIP2Backend(self.config)
        self._score_fn = score_fn
        self._loaded = score_fn is not None
        self._load_failed = False

    def load(self) -> None:
        """지연 로드 계약 유지: 실기 시작 시점에는 가중치를 미리 적재하지 않고 첫 판정 호출에서 로드한다."""
        return None

    def close(self) -> None:
        """지연 생성된 폴백 판정기(MLX 작업자 등)가 있으면 자원을 정리한다."""
        if self._fallback is not None:
            close_fn = getattr(self._fallback, "close", None)
            if callable(close_fn):
                close_fn()

    def set_deadline(self, deadline: float | None) -> None:
        if self._fallback is not None:
            setter = getattr(self._fallback, "set_deadline", None)
            if callable(setter):
                setter(deadline)

    def _get_fallback(self) -> MaterialJudge | None:
        if self._fallback is None and self._fallback_factory is not None:
            try:
                self._fallback = self._fallback_factory()
            except Exception as exc:
                LOGGER.warning("SigLIP2 폴백 판정기 생성 실패: %s", exc)
                return None
        return self._fallback

    def _delegate_to_fallback(
        self,
        crop_bgr: CropImage,
        hint: str,
        *,
        start: float,
        fallback_reason: str,
    ) -> VLMResult:
        fb = self._get_fallback()
        if fb is None:
            return VLMResult(
                "other",
                None,
                None,
                (perf_counter() - start) * 1000.0,
                "local_vlm",
                reason=f"{fallback_reason}:no_fallback",
            )
        try:
            return fb.classify_crop(crop_bgr, hint)
        except Exception as exc:
            LOGGER.warning("SigLIP2 폴백 판정기 호출 실패(%s): %s", fallback_reason, exc)
            return VLMResult(
                "other",
                None,
                None,
                (perf_counter() - start) * 1000.0,
                "local_vlm",
                reason=f"{fallback_reason}:fallback_error:{type(exc).__name__}",
            )

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        if self._load_failed or self._backend is None:
            return False
        try:
            self._backend.load()
            self._loaded = True
            return True
        except Exception as exc:
            self._load_failed = True
            LOGGER.warning(
                "SigLIP2 가중치 로드 실패(%s:%s) → 기존 판정기로 폴백합니다: %s",
                self.config.model_name,
                self.config.pretrained,
                exc,
            )
            return False

    def embed_crops(self, crops_bgr: list[CropImage]) -> np.ndarray | None:
        """크롭들의 정규화 이미지 임베딩 (N, D). 백엔드 로드 실패·주입 점수 함수(시험용)·빈 목록이면 None."""
        if not crops_bgr or self._score_fn is not None or not self._ensure_loaded() or self._backend is None:
            return None
        return self._backend.embed_images([_to_rgb(c) for c in crops_bgr])

    def embed_crop(self, crop_bgr: CropImage) -> np.ndarray | None:
        """크롭 1장의 정규화 이미지 임베딩(1차원)."""
        e = self.embed_crops([crop_bgr])
        return None if e is None else e[0]

    def score_crop(self, crop_bgr: CropImage) -> SigLIP2Score:
        """크롭의 SigLIP2 NegLabel LSE 점수를 직접 계산한다(오프라인 재현·진단용)."""
        rgb = _to_rgb(crop_bgr)
        if self._score_fn is not None:
            return self._score_fn(rgb)
        if not self._ensure_loaded() or self._backend is None:
            raise RuntimeError("SigLIP2 백엔드 로드에 실패했습니다.")
        return self._backend.score_image(rgb)

    def classify_with_score(self, crop_bgr: CropImage, hint: str = "") -> tuple[VLMResult, SigLIP2Score | None]:
        """확실 수용 / 공구·비대상 명시적 other 차단 / 애매 구간(순수 CLIP 또는 폴백) 판정과 LSE 점수를 함께 반환한다."""
        start = perf_counter()
        rgb = _to_rgb(crop_bgr)

        if self._score_fn is None and not self._ensure_loaded():
            return self._delegate_to_fallback(crop_bgr, hint, start=start, fallback_reason="siglip2_load_failed"), None

        try:
            score = self._score_fn(rgb) if self._score_fn is not None else self._backend.score_image(rgb)  # type: ignore[union-attr]
        except Exception as exc:
            LOGGER.warning("SigLIP2 추론 실패 → 폴백으로 위임합니다: %s", exc)
            return self._delegate_to_fallback(crop_bgr, hint, start=start, fallback_reason="siglip2_infer_failed"), None

        latency_ms = (perf_counter() - start) * 1000.0

        if self.config.score_mode == "softmax_sum":
            # softmax_sum 모드: none(OOD) 확률 합이 문턱 이상이면 먼저 explicit other 차단,
            # 아니면 재질 확률 합과 마진이 충분할 때 즉시 수용한다.
            if score.none_prob >= self.config.none_reject_threshold and score.top_ood_bucket in self.config.explicit_other_buckets:
                return (
                    VLMResult(
                        label="other",
                        raw_response="other",
                        confidence=None,
                        latency_ms=latency_ms,
                        source="local_vlm",
                        reason=(
                            f"siglip2_ood_reject:{score.top_ood_bucket}:model={self.config.model_key},"
                            f"none={score.none_prob:.4f},lse={score.lse_score:.4f}"
                        ),
                    ),
                    score,
                )
            top_prob = float(score.material_scores.get(score.pred_material, 0.0))
            if top_prob >= self.config.accept_prob_min and score.material_margin >= self.config.min_material_margin:
                return (
                    VLMResult(
                        label=score.pred_material,
                        raw_response=score.pred_material,
                        confidence=None,
                        latency_ms=latency_ms,
                        source="local_vlm",
                        reason=(
                            f"siglip2_accept:model={self.config.model_key},prob={top_prob:.4f},"
                            f"margin={score.material_margin:.4f},none={score.none_prob:.4f},kind={score.top_material_bucket or score.top_id_bucket}"
                        ),
                    ),
                    score,
                )
        else:
            # 1) 확실 수용: 재질 즉시 반환
            if score.lse_score >= self.config.tau_accept and score.material_margin >= self.config.min_material_margin:
                return (
                    VLMResult(
                        label=score.pred_material,
                        raw_response=score.pred_material,
                        confidence=None,
                        latency_ms=latency_ms,
                        source="local_vlm",
                        reason=f"siglip2_accept:model={self.config.model_key},lse={score.lse_score:.4f},margin={score.material_margin:.4f}",
                    ),
                    score,
                )

            # 2) 공구·비대상 부정 앵커 승리: 명시적 other 반환 (stage_select hold_demoted_other 호환)
            if score.lse_score <= self.config.tau_reject and score.top_ood_bucket in self.config.explicit_other_buckets:
                return (
                    VLMResult(
                        label="other",
                        raw_response="other",
                        confidence=None,
                        latency_ms=latency_ms,
                        source="local_vlm",
                        reason=f"siglip2_ood_reject:{score.top_ood_bucket}:model={self.config.model_key},lse={score.lse_score:.4f}",
                    ),
                    score,
                )

        # 3) 애매 구간: 순수 CLIP 종결(clip_argmax / other) 또는 폴백
        amb_policy = getattr(self.config, "ambiguous_policy", "fallback")
        if amb_policy == "clip_argmax" or (self.config.fallback_backend is None and self._fallback is None and self._fallback_factory is None and amb_policy != "other"):
            return (
                VLMResult(
                    label=score.pred_material,
                    raw_response=score.pred_material,
                    confidence=None,
                    latency_ms=latency_ms,
                    source="local_vlm",
                    reason=f"siglip2_clip_argmax:model={self.config.model_key},lse={score.lse_score:.4f},margin={score.material_margin:.4f}",
                ),
                score,
            )
        if amb_policy == "other":
            return (
                VLMResult(
                    label="other",
                    raw_response="other",
                    confidence=None,
                    latency_ms=latency_ms,
                    source="local_vlm",
                    reason=f"siglip2_ambiguous_other:model={self.config.model_key},lse={score.lse_score:.4f}",
                ),
                score,
            )
        return (
            self._delegate_to_fallback(
                crop_bgr,
                hint,
                start=start,
                fallback_reason=f"siglip2_ambiguous:model={self.config.model_key},lse={score.lse_score:.4f}",
            ),
            score,
        )

    def classify_crop(self, crop_bgr: CropImage, hint: str = "") -> VLMResult:
        """확실 수용 / 공구·비대상 명시적 other 차단 / 애매 구간 판정."""
        res, _ = self.classify_with_score(crop_bgr, hint)
        return res


def build_siglip2_material_judge(
    model_path: Path,
    *,
    model: str | None = None,
) -> SigLIP2MaterialJudge:
    """`register_material_judge("siglip2_cascade", ...)`용 모델 선택형 표준 팩토리."""
    from .object_card import build_base_classifier

    config = load_siglip2_judge_config(model=model)
    fb_name = config.fallback_backend

    def _make_fallback() -> MaterialJudge:
        if fb_name == "siglip2_cascade":
            raise ValueError("siglip2_judge.fallback_backend에 자기 자신(siglip2_cascade)을 지정할 수 없습니다.")
        return build_base_classifier(model_path, backend=fb_name)

    return SigLIP2MaterialJudge(
        config=config,
        fallback_factory=_make_fallback if fb_name is not None else None,
    )

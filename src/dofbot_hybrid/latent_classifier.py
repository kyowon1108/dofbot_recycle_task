"""Frozen DINOv2 (MoGe-2 ViT-S/14) 잠재표현 기반 재질·자세 분류기 및 Dual OOD 게이트.

`experiments/20261208_colab_a100/train_a100.py` 와 동일한 전처리(`256x256` letterbox, pad=114),
로컬 MoGe-2 `dinov2_vits14` 백본(`~/.cache/huggingface/hub/models--Ruicheng--moge-2-vits-normal`),
`MultiTaskStudentMLP` 헤드를 사용한다.

OOD 정책(2026-12-08 변경): `is_ood = pred_other OR energy_target < ood_energy_threshold`.
kNN 유사도는 게이트에서 뺐고 결과의 `knn_sim`·`ood_reason`에 정보로만 남긴다.
근거: 90° 회전만으로 아는 물체(요플레·야쿠르트) kNN이 0.71~0.73으로 떨어져 문턱 0.809 아래가 되고,
누운 우유팩(종이)도 kNN 0.69로 OOD가 됐다(`.omc/handoffs/solutions-merged-20261208.md` 1절 3항).
`ood_energy_threshold`는 `configs/vision.json`의 `latent.ood_energy_threshold`(없으면 `ood_stats.npz`의 `thr95_energy`).
`is_bg_fp` 정의는 바꾸지 않았다(항상 `ood_stats.npz`의 `thr95_energy` 기준).
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import MODELS_DIR, PACKAGE_ROOT, load_json_config

LOGGER = logging.getLogger(__name__)

# 실기·대시보드 검출기에 넘기는 분류기 동작 모드. off=연결 안 함, shadow=기록만, assist=검출기 보조 규칙 적용.
LATENT_MODES: Tuple[str, ...] = ("off", "shadow", "assist")

MATERIALS: Tuple[str, ...] = ("paper", "vinyl", "plastic", "other")
TARGET_MATERIALS: Tuple[str, ...] = ("paper", "vinyl", "plastic")
MAT_TO_IDX: Dict[str, int] = {m: i for i, m in enumerate(MATERIALS)}

POSTURES: Tuple[str, ...] = ("mound_flat", "standing_cyl", "lying_cyl", "cup_upright_inv", "cup_lying")
POS_TO_IDX: Dict[str, int] = {p: i for i, p in enumerate(POSTURES)}
# v3(2026-12-09 T4 한국형 쓰레기) 자세 6종: 기존 5종 + 납작 파우치(과자봉지·필름 포장지, 높이 약 1~2.5cm).
POSTURES_V3: Tuple[str, ...] = POSTURES + ("flat_pouch",)
# 높이 회귀 헤드 출력(log cm)을 되돌릴 때 쓰는 물리 범위(cm). 작업판 물체 중 가장 낮은 필름 0.3cm, 가장 높은 세운 병 약 20cm.
HEIGHT_CLIP_CM: Tuple[float, float] = (0.3, 20.0)

BACKBONE_NAME: str = "dinov2_vits14"
BACKBONE_SOURCE: str = "models--Ruicheng--moge-2-vits-normal"
BACKBONE_SPECS: Dict[str, Dict[str, Any]] = {
    "dinov2_vits14": {
        "variant": "vits14",
        "arch": "vit_small_patch14_dinov2",
        "feat_dim": 768,
        "source": "models--Ruicheng--moge-2-vits-normal",
    },
    "dinov2_vitb14": {
        "variant": "vitb14",
        "arch": "vit_base_patch14_dinov2",
        "feat_dim": 1536,
        "source": "models--Ruicheng--moge-2-vitb-normal",
    },
}
OOD_GATE_MODES: Tuple[str, ...] = ("energy", "mahalanobis", "hybrid", "softmax_maha")
DEFAULT_INPUT_SIZE: int = 256
DEFAULT_PAD_VAL: int = 114
DEFAULT_HIDDEN_DIM: int = 256
DEFAULT_MODEL_DIR: Path = MODELS_DIR / "latent_distill"
DEFAULT_BUNDLE_DIR: Path = PACKAGE_ROOT / "experiments" / "20261208_colab_a100"


@dataclass(frozen=True)
class LatentClassification:
    """잠재표현 기반 재질·자세 추론 및 Dual OOD 게이트 결과."""

    material: str
    posture: str
    probs_mat: Dict[str, float]
    probs_pos: Dict[str, float]
    energy_target: float
    knn_sim: float
    mahalanobis: float
    is_ood: bool
    is_bg_fp: bool
    ood_reason: str
    latency_ms: float
    # v3 보조 높이 회귀 헤드 예측(cm). 높이 헤드가 없는 v1/v2 모델이면 None.
    height_cm: Optional[float] = None


class LoRALinear(nn.Module):
    """Rank-r LoRA 어댑터 (train_a100.py와 동일 구조)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = float(alpha) / float(r)
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_a = nn.Parameter(torch.zeros(base.in_features, r, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(r, base.out_features, device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a @ self.lora_b) * self.scale


def apply_lora_last2(backbone: "VisionBackboneWrapper", r: int = 8, alpha: float = 16.0) -> None:
    """ViT 마지막 2개 블록의 attention linear 층에 rank-r LoRA 래퍼를 부착한다."""
    blocks = getattr(backbone.model, "blocks", None)
    if blocks is None:
        return
    for blk in blocks[-2:]:
        for sub_name, sub_mod in list(blk.named_modules()):
            if isinstance(sub_mod, nn.Linear) and any(k in sub_name for k in ("qkv", "q_proj", "v_proj", "proj", "out_proj")):
                parent_name = sub_name.rsplit(".", 1)[0] if "." in sub_name else ""
                child_name = sub_name.rsplit(".", 1)[-1]
                parent = blk.get_submodule(parent_name) if parent_name else blk
                setattr(parent, child_name, LoRALinear(sub_mod, r=r, alpha=alpha))


class VisionBackboneWrapper(nn.Module):
    """Unified vision feature extractor returning pooled latent vectors [B, D]."""

    def __init__(
        self,
        name: str,
        model: nn.Module,
        feat_dim: int,
        input_size: int = 224,
        mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
        std: Tuple[float, ...] = (0.229, 0.224, 0.225),
        kind: str = "dinov2",
        backbone_source: str = BACKBONE_SOURCE,
    ) -> None:
        super().__init__()
        self.name = name
        self.model = model
        self.feat_dim = feat_dim
        self.input_size = input_size
        self.kind = kind
        self.backbone_source = backbone_source
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def normalize(self, x_01: torch.Tensor) -> torch.Tensor:
        if x_01.shape[-2] != self.input_size or x_01.shape[-1] != self.input_size:
            x_01 = F.interpolate(x_01, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        return (x_01 - self.mean.to(x_01.device, x_01.dtype)) / self.std.to(x_01.device, x_01.dtype)

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        x = self.normalize(x_01)
        if self.kind == "dinov2":
            tokens = self.model.forward_features(x)
            return torch.cat([tokens[:, 0, :], tokens[:, 1:, :].mean(dim=1)], dim=1)
        raise ValueError(f"Unsupported backbone kind: {self.kind}")


class MultiTaskStudentMLP(nn.Module):
    """Lightweight Multi-Task MLP head on L2-normalized frozen vision latents.

    `n_postures`·`height_head`는 v3 확장이다. 기본값(5종, 높이 헤드 없음)은 v1/v2 체크포인트와 같은 구조라
    `load_state_dict(strict=True)`가 그대로 통과한다.
    """

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        dropout: float = 0.25,
        *,
        n_postures: int = len(POSTURES),
        height_head: bool = False,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.mat_head = nn.Linear(hidden_dim // 2, len(MATERIALS))
        self.pos_head = nn.Linear(hidden_dim // 2, int(n_postures))
        self.height_head: Optional[nn.Linear] = nn.Linear(hidden_dim // 2, 1) if height_head else None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_n = F.normalize(x, dim=-1)
        h = self.trunk(self.norm(x_n))
        return self.mat_head(h), self.pos_head(h), x_n

    def forward_with_height(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """`forward` + 높이 헤드 출력(log cm, [B]). 높이 헤드가 없으면 마지막 값은 None."""
        x_n = F.normalize(x, dim=-1)
        h = self.trunk(self.norm(x_n))
        h_log = self.height_head(h).squeeze(-1) if self.height_head is not None else None
        return self.mat_head(h), self.pos_head(h), x_n, h_log


def letterbox_256(crop_bgr: np.ndarray, size: int = DEFAULT_INPUT_SIZE, pad_val: int = DEFAULT_PAD_VAL) -> np.ndarray:
    """종횡비 보존 정사각 letterbox (pad=114, 256x256 BGR uint8)."""
    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("빈 크롭 이미지입니다.")
    h, w = crop_bgr.shape[:2]
    scale = float(size) / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop_bgr, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), pad_val, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def preprocess_crop_bgr(
    crop_bgr: np.ndarray,
    mask_in_crop: Optional[np.ndarray] = None,
    *,
    mask_dilate_px: int = 2,
    pad_val: int = DEFAULT_PAD_VAL,
    apply_gray_world: bool = False,
) -> np.ndarray:
    """전경 마스크 외곽 배경(`pad_val`) 마스킹 및 선택적 Gray-World WB 정규화."""
    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("빈 크롭 이미지입니다.")
    out = crop_bgr.copy()
    fg_mask = None
    if mask_in_crop is not None:
        fg = (np.asarray(mask_in_crop) > 0).astype(np.uint8)
        if fg.shape[:2] == out.shape[:2] and int(fg.sum()) >= 4:
            if int(mask_dilate_px) > 0:
                k = 2 * int(mask_dilate_px) + 1
                fg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            fg_mask = fg > 0
            bg_fill = np.full_like(out, int(pad_val))
            bg_fill[fg_mask] = out[fg_mask]
            out = bg_fill
    if apply_gray_world:
        arr = out.astype(np.float32)
        means = arr[fg_mask].mean(axis=0) if fg_mask is not None else arr.reshape(-1, 3).mean(axis=0)
        gray = float(means.mean())
        if gray >= 1.0 and np.all(means >= 1.0):
            gains = np.clip(gray / np.maximum(means, 1.0), 0.75, 1.35)
            corr = np.clip(arr * gains.reshape(1, 1, 3), 0.0, 255.0).astype(np.uint8)
            if fg_mask is not None:
                out[fg_mask] = corr[fg_mask]
            else:
                out = corr
    return out


def load_local_moge_dinov2(
    variant: str = "vits14",
    cache_root: Optional[Path] = None,
) -> VisionBackboneWrapper:
    """로컬 캐시 MoGe-2 DINOv2 (`vits14` 또는 `vitb14`) 백본을 오프라인 로드한다."""
    import timm

    bname = "dinov2_vits14" if variant == "vits14" else ("dinov2_vitb14" if variant == "vitb14" else str(variant))
    if bname not in BACKBONE_SPECS:
        raise ValueError(f"지원하지 않는 DINOv2 변종입니다: {variant!r}")
    spec = BACKBONE_SPECS[bname]
    source = str(spec["source"])
    candidates: List[Path] = []
    if cache_root is not None:
        candidates.append(Path(cache_root))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        candidates.append(Path(hf_home) / "hub" / source)
    candidates.append(MODELS_DIR / "hf_cache" / "hub" / source)
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub" / source)

    pts: List[Path] = []
    for cand in candidates:
        if cand.is_dir():
            pts = sorted(p for p in cand.rglob("model.pt") if not p.name.startswith("._"))
            if pts:
                break
    if not pts:
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(f"로컬 MoGe-2 DINOv2 가중치를 찾을 수 없습니다: [{tried}]")
    ckpt = torch.load(pts[0], map_location="cpu", weights_only=False)
    sd = {k.replace("encoder.backbone.", ""): v for k, v in ckpt["model"].items() if k.startswith("encoder.backbone.")}
    vit = timm.create_model(str(spec["arch"]), pretrained=False, img_size=224, init_values=1e-5, num_classes=0)
    v_sd = vit.state_dict()
    if sd["pos_embed"].shape != v_sd["pos_embed"].shape:
        pe = sd["pos_embed"]
        cls_pe, grid_pe = pe[:, :1, :], pe[:, 1:, :]
        gs_old = int(grid_pe.shape[1] ** 0.5)
        gs_new = int((v_sd["pos_embed"].shape[1] - 1) ** 0.5)
        grid_pe = grid_pe.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
        grid_pe = F.interpolate(grid_pe, size=(gs_new, gs_new), mode="bicubic", align_corners=False)
        grid_pe = grid_pe.permute(0, 2, 3, 1).reshape(1, gs_new * gs_new, -1)
        sd["pos_embed"] = torch.cat([cls_pe, grid_pe], dim=1)
    vit.load_state_dict(sd, strict=False)
    return VisionBackboneWrapper(
        bname,
        vit,
        int(spec["feat_dim"]),
        224,
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
        "dinov2",
        backbone_source=source,
    )


def load_local_moge_dinov2_vits14(cache_root: Optional[Path] = None) -> VisionBackboneWrapper:
    """로컬 캐시 MoGe-2 ViT-S/14 (`models--Ruicheng--moge-2-vits-normal`) 백본을 오프라인 로드한다."""
    return load_local_moge_dinov2("vits14", cache_root=cache_root)


def _compute_auroc_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict[str, float]:
    """Higher score = more In-Distribution. Computes AUROC and FPR at 95% ID TPR."""
    if len(id_scores) == 0 or len(ood_scores) == 0:
        return {"auroc": 0.0, "fpr95": 1.0, "acc95": 0.0, "thr95": 0.0}
    y_true = np.concatenate([np.ones(len(id_scores), dtype=np.int32), np.zeros(len(ood_scores), dtype=np.int32)])
    scores = np.concatenate([id_scores, ood_scores]).astype(np.float64)
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = float(len(id_scores))
    n_neg = float(len(ood_scores))
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    auroc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    thr95 = float(np.quantile(id_scores, 0.05))
    fpr95 = float((ood_scores >= thr95).mean())
    acc95 = float((np.sum(id_scores >= thr95) + np.sum(ood_scores < thr95)) / (len(id_scores) + len(ood_scores)))
    return {
        "auroc": round(auroc, 4),
        "fpr95": round(fpr95, 4),
        "acc95": round(acc95, 4),
        "thr95": round(thr95, 5),
    }


def _energy_from_logits(logits_mat: np.ndarray) -> np.ndarray:
    lt = logits_mat[:, :3].astype(np.float64)
    m_lt = lt.max(axis=1, keepdims=True)
    return (m_lt[:, 0] + np.log(np.exp(lt - m_lt).sum(axis=1))).astype(np.float32)


def _knn_similarity(Z_norm: np.ndarray, bank_norm: np.ndarray, k: int = 1, chunk: int = 512) -> np.ndarray:
    """코사인 최근접 이웃 유사도 (k=1 최대 유사도 또는 상위 k 평균)."""
    if len(bank_norm) == 0:
        return np.zeros(len(Z_norm), dtype=np.float32)
    k_eff = max(1, min(int(k), len(bank_norm)))
    out = np.empty(len(Z_norm), dtype=np.float32)
    bt = torch.from_numpy(np.ascontiguousarray(bank_norm, dtype=np.float32)).t()
    zf = torch.from_numpy(np.ascontiguousarray(Z_norm, dtype=np.float32))
    with torch.inference_mode():
        for start in range(0, len(zf), chunk):
            sims = (zf[start : start + chunk] @ bt).numpy()
            if k_eff == 1:
                out[start : start + chunk] = sims.max(axis=1)
            else:
                top = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
                out[start : start + chunk] = top.mean(axis=1)
    return out


def _fit_ood_stats(Z_id: np.ndarray, y_mat_id: np.ndarray) -> Dict[str, np.ndarray]:
    """ID target 클래스(0:paper, 1:vinyl, 2:plastic) 기준 정규화 뱅크, 프로토타입, 마할라노비스 정밀도 적합."""
    Z_64 = Z_id.astype(np.float64)
    Z_n = Z_64 / np.maximum(np.linalg.norm(Z_64, axis=1, keepdims=True), 1e-8)
    means = []
    diffs = []
    for c in range(3):
        zc = Z_n[y_mat_id == c]
        mu = zc.mean(axis=0) if len(zc) > 0 else Z_n.mean(axis=0)
        means.append(mu)
        if len(zc) > 0:
            diffs.append(zc - mu)
    means_arr = np.stack(means, axis=0)
    protos = means_arr / np.maximum(np.linalg.norm(means_arr, axis=1, keepdims=True), 1e-8)
    diff_cat = np.concatenate(diffs, axis=0) if diffs else Z_n
    cov = np.cov(diff_cat, rowvar=False) + 0.05 * np.eye(Z_n.shape[1], dtype=np.float64)
    inv_cov = np.linalg.pinv(cov)
    return {
        "id_latents_norm": Z_n.astype(np.float32),
        "prototypes": protos.astype(np.float32),
        "means": means_arr.astype(np.float32),
        "inv_cov": inv_cov.astype(np.float32),
    }


def _mahalanobis_scores(Z_n: np.ndarray, means: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    Z_64 = Z_n.astype(np.float64)
    means64 = means.astype(np.float64)
    inv64 = inv_cov.astype(np.float64)
    dists = []
    for c in range(3):
        d = Z_64 - means64[c]
        dists.append(np.einsum("ni,ij,nj->n", d, inv64, d))
    return -np.min(np.stack(dists, axis=1), axis=1).astype(np.float32)


def _evaluate_classification_decisions(
    probs_mat: np.ndarray,
    energy_target: np.ndarray,
    thr95_energy: float,
    ood_energy_threshold: Optional[float] = None,
    other_prob_thr: float = 0.50,
    bg_energy_margin: float = 1.5,
    *,
    mahalanobis: Optional[np.ndarray] = None,
    ood_maha_threshold: Optional[float] = None,
    softmax_target_threshold: Optional[float] = None,
    ood_gate_mode: str = "energy",
) -> Tuple[np.ndarray, np.ndarray]:
    """OOD(`is_ood`) 및 빈 색종이 오탐(`is_bg_fp`) 판정 벡터를 계산한다.

    - `ood_gate_mode="energy"`: `pred_other OR energy < ood_energy_threshold` (기본, kNN 제외).
    - `ood_gate_mode="mahalanobis"`: `pred_other OR mahalanobis < ood_maha_threshold` (LoRA/LogitNorm 이후 주력 게이트).
    - `ood_gate_mode="hybrid"`: `pred_other OR mahalanobis < thr_maha OR energy < thr_ood`.
    - `ood_gate_mode="softmax_maha"`: ID 수락은 AND(`!pred_other AND softmax_max_target >= thr AND maha >= thr`), OOD는 OR.
    """
    pred_idx = probs_mat.argmax(axis=1)
    pred_other = pred_idx == MAT_TO_IDX["other"]
    p_other = probs_mat[:, MAT_TO_IDX["other"]]
    thr_ood = float(thr95_energy if ood_energy_threshold is None else ood_energy_threshold)
    low_energy = energy_target < thr_ood

    if ood_gate_mode == "softmax_maha":
        low_sm = (
            (probs_mat[:, :3].max(axis=1) < float(softmax_target_threshold))
            if softmax_target_threshold is not None
            else np.zeros(len(probs_mat), dtype=bool)
        )
        low_maha = (
            (mahalanobis < float(ood_maha_threshold))
            if (mahalanobis is not None and ood_maha_threshold is not None)
            else np.zeros(len(probs_mat), dtype=bool)
        )
        is_ood = pred_other | low_sm | low_maha
        is_bg_fp = (pred_other & low_sm) | (p_other >= float(other_prob_thr))
        return is_ood, is_bg_fp

    if ood_gate_mode == "mahalanobis" and mahalanobis is not None and ood_maha_threshold is not None:
        is_ood = pred_other | (mahalanobis < float(ood_maha_threshold))
    elif ood_gate_mode == "hybrid" and mahalanobis is not None and ood_maha_threshold is not None:
        is_ood = pred_other | (mahalanobis < float(ood_maha_threshold)) | low_energy
    else:
        is_ood = pred_other | low_energy

    is_bg_fp = pred_other | (p_other >= float(other_prob_thr)) | (
        (energy_target < float(thr95_energy) - float(bg_energy_margin)) & (p_other >= 0.25)
    )
    return is_ood, is_bg_fp


class LatentMaterialPostureClassifier:
    """Frozen MoGe-2 DINOv2 + MultiTaskStudentMLP + 에너지 OOD 게이트 추론기."""

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        *,
        head_path: Optional[Path] = None,
        ood_stats_path: Optional[Path] = None,
        device: Optional[str] = None,
        backbone: Optional[VisionBackboneWrapper] = None,
        expected_backbone_source: Optional[str] = BACKBONE_SOURCE,
        ood_energy_threshold: Optional[float] = None,
        ood_maha_threshold: Optional[float] = None,
        ood_softmax_threshold: Optional[float] = None,
        ood_gate_mode: Optional[str] = None,
        preprocess_mode: Optional[str] = None,
    ) -> None:
        base_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        self.head_path = Path(head_path) if head_path is not None else (base_dir / "head.pt")
        self.ood_stats_path = Path(ood_stats_path) if ood_stats_path is not None else (base_dir / "ood_stats.npz")

        if not self.head_path.is_file():
            raise FileNotFoundError(f"head.pt 파일을 찾을 수 없습니다: {self.head_path}")
        if not self.ood_stats_path.is_file():
            raise FileNotFoundError(f"ood_stats.npz 파일을 찾을 수 없습니다: {self.ood_stats_path}")

        payload = torch.load(self.head_path, map_location="cpu", weights_only=False)
        ckpt_backbone = str(payload.get("backbone") or "")
        if ckpt_backbone not in BACKBONE_SPECS:
            raise ValueError(f"백본 불일치: supported {sorted(BACKBONE_SPECS)}, got {ckpt_backbone!r}")
        ckpt_source = payload.get("backbone_source") or BACKBONE_SPECS[ckpt_backbone]["source"]
        if expected_backbone_source is not None and ckpt_backbone == BACKBONE_NAME and ckpt_source != expected_backbone_source:
            raise ValueError(
                f"backbone_source 불일치: expected {expected_backbone_source!r}, got {ckpt_source!r}"
            )

        self.backbone_name: str = ckpt_backbone
        self.backbone_source: str = str(ckpt_source)
        self.tuning_mode: str = str(payload.get("mode", "frozen"))
        self.input_size: int = int(payload.get("input_size", DEFAULT_INPUT_SIZE))
        self.pad_val: int = int(payload.get("pad_val", DEFAULT_PAD_VAL))
        self.preprocess_mode: str = str(preprocess_mode if preprocess_mode is not None else payload.get("preprocess_mode", "raw"))
        in_dim = int(payload.get("in_dim", BACKBONE_SPECS[ckpt_backbone]["feat_dim"]))
        hidden_dim = int(payload.get("hidden_dim", DEFAULT_HIDDEN_DIM))
        ckpt_postures = tuple(str(p) for p in (payload.get("postures") or POSTURES))
        if ckpt_postures[: len(POSTURES)] != POSTURES:
            raise ValueError(f"자세 클래스 순서 불일치: 기존 5종 접두가 아님 {ckpt_postures!r}")
        self.postures: Tuple[str, ...] = ckpt_postures
        self.has_height_head: bool = bool(payload.get("height_head", False))

        if device is None:
            dev_str = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            dev_str = str(device)
        self.device = torch.device(dev_str)

        bb = backbone if backbone is not None else load_local_moge_dinov2(BACKBONE_SPECS[ckpt_backbone]["variant"])
        if getattr(bb, "backbone_source", self.backbone_source) != self.backbone_source:
            raise ValueError(
                f"로드된 백본 source 불일치: expected {self.backbone_source!r}, got {getattr(bb, 'backbone_source', None)!r}"
            )
        if int(bb.feat_dim) != in_dim:
            raise ValueError(f"특징 차원 불일치: backbone={bb.feat_dim}, head={in_dim}")

        ft_delta_file = payload.get("ft_delta_file")
        if backbone is None and self.tuning_mode == "lora_last2":
            apply_lora_last2(bb, r=int(payload.get("lora_r", 8)), alpha=float(payload.get("lora_alpha", 16.0)))
        if backbone is None and ft_delta_file:
            delta_path = self.head_path.with_name(str(ft_delta_file))
            if not delta_path.is_file():
                delta_path = base_dir / str(ft_delta_file)
            if not delta_path.is_file():
                raise FileNotFoundError(f"필수 미세조정 LoRA 가중치 파일을 찾을 수 없습니다: {delta_path}")
            delta_sd = torch.load(delta_path, map_location="cpu", weights_only=False)
            bb.load_state_dict(delta_sd, strict=False)

        self.backbone = bb.to(self.device).eval()
        self.head = MultiTaskStudentMLP(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            n_postures=len(self.postures),
            height_head=self.has_height_head,
        )
        self.head.load_state_dict(payload["head_state_dict"], strict=True)
        self.head = self.head.to(self.device).eval()

        stats = np.load(self.ood_stats_path, allow_pickle=False)
        self.id_latents_norm: np.ndarray = np.asarray(stats["id_latents_norm"], dtype=np.float32) if "id_latents_norm" in stats.files else np.zeros((0, in_dim), dtype=np.float32)
        self.prototypes: np.ndarray = np.asarray(stats["prototypes"], dtype=np.float32)
        self.means: np.ndarray = np.asarray(stats["means"], dtype=np.float32)
        self.inv_cov: np.ndarray = np.asarray(stats["inv_cov"], dtype=np.float32)
        self.thr95_energy: float = float(stats["thr95_energy"])
        self.thr95_knn: float = float(stats["thr95_knn"]) if "thr95_knn" in stats.files else 0.0
        self.thr95_maha: float = float(stats["thr95_maha"])
        self.knn_k: int = int(stats["knn_k"]) if "knn_k" in stats.files else 1
        self.ood_energy_threshold: float = (
            self.thr95_energy if ood_energy_threshold is None else float(ood_energy_threshold)
        )
        eff_gate = str(ood_gate_mode if ood_gate_mode is not None else payload.get("ood_gate_mode", "energy"))
        self.ood_gate_mode: str = eff_gate if eff_gate in OOD_GATE_MODES else "energy"
        self.ood_maha_threshold: float = (
            float(ood_maha_threshold)
            if ood_maha_threshold is not None
            else float(payload.get("ood_maha_threshold", self.thr95_maha))
        )
        default_sm_thr = (
            stats["thr95_softmax_target"].item()
            if "thr95_softmax_target" in stats.files
            else (stats["thr95_softmax_max_target"].item() if "thr95_softmax_max_target" in stats.files else payload.get("ood_softmax_threshold"))
        )
        self.ood_softmax_threshold: Optional[float] = (
            float(ood_softmax_threshold)
            if ood_softmax_threshold is not None
            else (None if default_sm_thr is None else float(default_sm_thr))
        )

    def warmup(self) -> float:
        """더미 크롭으로 1회 추론해 MPS 커널·가중치를 데운다(첫 호출 약 1초). 걸린 시간(ms)을 반환한다."""
        t0 = time.perf_counter()
        self.classify(np.full((96, 96, 3), self.pad_val, dtype=np.uint8))
        return round((time.perf_counter() - t0) * 1000.0, 1)

    def classify_batch(self, crops_bgr: Sequence[np.ndarray]) -> List[LatentClassification]:
        """여러 BGR 크롭을 1회 배치 순전파로 처리해 재질·자세·OOD 판정 목록을 반환한다."""
        n = len(crops_bgr)
        if n == 0:
            return []
        t0 = time.perf_counter()
        prep_mode = str(getattr(self, "preprocess_mode", "raw"))
        tensors = []
        for crop_bgr in crops_bgr:
            img_in = (
                preprocess_crop_bgr(crop_bgr, pad_val=self.pad_val, apply_gray_world=("wb" in prep_mode))
                if "wb" in prep_mode
                else crop_bgr
            )
            lb = letterbox_256(img_in, size=self.input_size, pad_val=self.pad_val)
            rgb = np.ascontiguousarray(lb[:, :, ::-1])
            tensors.append(torch.from_numpy(rgb).permute(2, 0, 1))
        xb = torch.stack(tensors, dim=0).to(self.device).float().mul_(1.0 / 255.0)

        with torch.inference_mode():
            feat = self.backbone(xb)
            if hasattr(self.head, "forward_with_height"):
                lm, lp, zn, h_log = self.head.forward_with_height(feat)
            else:  # 테스트 대역·구형 헤드(3-튜플 forward만 제공)
                lm, lp, zn = self.head(feat)
                h_log = None
            if self.device.type == "mps":
                torch.mps.synchronize()
            lm_np = lm.float().cpu().numpy()
            lp_np = lp.float().cpu().numpy()
            zn_np = zn.float().cpu().numpy()
            h_log_arr = None if h_log is None else h_log.float().cpu().numpy().reshape(-1)

        pm_arr = torch.softmax(torch.from_numpy(lm_np), dim=-1).numpy()
        pp_arr = torch.softmax(torch.from_numpy(lp_np), dim=-1).numpy()
        postures = tuple(getattr(self, "postures", POSTURES))
        energy_arr = _energy_from_logits(lm_np)
        knn_arr = _knn_similarity(zn_np, self.id_latents_norm, k=self.knn_k)
        maha_arr = _mahalanobis_scores(zn_np, self.means, self.inv_cov)

        gate_mode = str(getattr(self, "ood_gate_mode", "energy"))
        maha_thr = float(getattr(self, "ood_maha_threshold", self.thr95_maha))
        sm_thr = getattr(self, "ood_softmax_threshold", None)
        is_ood_arr, is_bg_arr = _evaluate_classification_decisions(
            pm_arr,
            energy_arr,
            self.thr95_energy,
            self.ood_energy_threshold,
            mahalanobis=maha_arr,
            ood_maha_threshold=maha_thr,
            softmax_target_threshold=sm_thr,
            ood_gate_mode=gate_mode,
        )
        per_ms = round(((time.perf_counter() - t0) * 1000.0) / float(n), 2)

        results: List[LatentClassification] = []
        for i in range(n):
            pm = pm_arr[i]
            pp = pp_arr[i]
            material = MATERIALS[int(pm.argmax())]
            posture = postures[int(pp.argmax())]
            height_cm: Optional[float] = None
            if h_log_arr is not None:
                hv = float(h_log_arr[i])
                if math.isfinite(hv):
                    height_cm = round(float(np.clip(math.exp(hv), HEIGHT_CLIP_CM[0], HEIGHT_CLIP_CM[1])), 2)

            energy_val = float(energy_arr[i])
            knn_val = float(knn_arr[i])
            maha_val = float(maha_arr[i])
            is_ood = bool(is_ood_arr[i])
            is_bg_fp = bool(is_bg_arr[i])

            reasons: List[str] = []
            if material == "other":
                reasons.append(f"pred_other({float(pm[MAT_TO_IDX['other']]):.2f})")
            if gate_mode in ("energy", "hybrid") and energy_val < self.ood_energy_threshold:
                reasons.append(f"low_energy({energy_val:.2f}<{self.ood_energy_threshold:.2f})")
            if gate_mode in ("mahalanobis", "hybrid", "softmax_maha") and maha_val < maha_thr:
                reasons.append(f"low_maha({maha_val:.1f}<{maha_thr:.1f})")
            sm_max = float(pm[:3].max())
            if gate_mode == "softmax_maha" and sm_thr is not None and sm_max < float(sm_thr):
                reasons.append(f"low_softmax({sm_max:.3f}<{float(sm_thr):.3f})")
            ood_reason = "; ".join(reasons) if reasons else "id_pass"
            if knn_val < self.thr95_knn:
                # kNN은 게이트가 아니라 정보로만 남긴다(회전·각도 차이만으로도 낮아짐).
                ood_reason += f" [info:low_knn({knn_val:.3f}<{self.thr95_knn:.3f})]"

            results.append(
                LatentClassification(
                    material=material,
                    posture=posture,
                    probs_mat={m: round(float(pm[j]), 5) for j, m in enumerate(MATERIALS)},
                    probs_pos={p: round(float(pp[j]), 5) for j, p in enumerate(postures)},
                    energy_target=round(energy_val, 5),
                    knn_sim=round(knn_val, 5),
                    mahalanobis=round(maha_val, 5),
                    is_ood=is_ood,
                    is_bg_fp=is_bg_fp,
                    ood_reason=ood_reason,
                    latency_ms=per_ms,
                    height_cm=height_cm,
                )
            )
        return results

    def classify(self, crop_bgr: np.ndarray) -> LatentClassification:
        """단일 BGR 크롭에 대해 재질·자세 및 OOD 판정 결과를 반환한다(kNN은 정보용)."""
        return self.classify_batch([crop_bgr])[0]

    def classify_crop(self, crop_bgr: np.ndarray) -> LatentClassification:
        """`classify` 별칭."""
        return self.classify(crop_bgr)


def resolve_latent_mode(cfg: Optional[Mapping[str, Any]] = None, mode: Optional[str] = None) -> str:
    """동작 모드를 정한다. 인자 `mode` > `vision.json`의 `latent.mode` > "shadow"."""
    vision = load_json_config("vision.json") if cfg is None else cfg
    lat = vision.get("latent") or {}
    return str(mode if mode is not None else lat.get("mode", "shadow"))


def build_latent_classifier(
    cfg: Optional[Mapping[str, Any]] = None,
    *,
    mode: Optional[str] = None,
) -> Optional[LatentMaterialPostureClassifier]:
    """대시보드·실기 공용 팩토리. `configs/vision.json`의 `latent` 블록(`cfg`=vision 설정 전체)으로 분류기를 만든다.

    - 모드가 `off`이거나 알 수 없는 값이면 None.
    - `model_dir`(상대경로면 워크스페이스 기준)에 모델이 없거나 로드가 실패하면 경고 후 None(기존 경로로 진행).
    - `ood_energy_threshold`가 있으면 is_ood 에너지 문턱으로 쓰고, 없으면 `ood_stats.npz`의 `thr95_energy`.
    """
    vision = load_json_config("vision.json") if cfg is None else cfg
    lat = vision.get("latent") or {}
    eff_mode = resolve_latent_mode(vision, mode)
    if eff_mode not in LATENT_MODES:
        LOGGER.warning("latent.mode 값이 잘못됨(%r, 허용 %s) → 분류기 연결 안 함", eff_mode, LATENT_MODES)
        return None
    if eff_mode == "off":
        return None
    model_dir = Path(lat.get("model_dir") or DEFAULT_MODEL_DIR)
    if not model_dir.is_absolute():
        model_dir = PACKAGE_ROOT / model_dir
    thr = lat.get("ood_energy_threshold")
    maha_thr = lat.get("ood_maha_threshold")
    sm_thr = lat.get("ood_softmax_threshold")
    gate_mode = lat.get("ood_gate_mode")
    try:
        return LatentMaterialPostureClassifier(
            model_dir,
            ood_energy_threshold=None if thr is None else float(thr),
            ood_maha_threshold=None if maha_thr is None else float(maha_thr),
            ood_softmax_threshold=None if sm_thr is None else float(sm_thr),
            ood_gate_mode=None if gate_mode is None else str(gate_mode),
        )
    except Exception as exc:
        LOGGER.warning("latent 분류기 로드 실패(%s): %s → 분류기 없이 진행", model_dir, exc)
        return None


def latent_detector_kwargs(detector_cls: Any, clf: Optional[Any], mode: str) -> Dict[str, Any]:
    """`LiveRibbonDetector` 생성 인자 중 잠재 분류기 부분을 만든다.

    검출기가 `latent_mode` 인자를 받으면 분류기와 모드를 함께 넘긴다. 받지 않는 예전 검출기에 분류기를 넘기면
    `is_bg_fp` 삭제와 `cup_lying` 자세 보정이 곧바로 적용되므로(assist와 같은 동작), 그때는 `assist`에서만 넘기고
    `shadow`는 경고 후 연결하지 않는다(shadow는 검출 결과를 바꾸면 안 된다).
    """
    if clf is None or mode == "off":
        return {}
    try:
        params = inspect.signature(detector_cls).parameters
    except (TypeError, ValueError):
        params = {}
    if "latent_mode" in params:
        return {"latent_classifier": clf, "latent_mode": mode}
    if mode == "assist":
        return {"latent_classifier": clf}
    LOGGER.warning("검출기가 latent_mode 인자를 지원하지 않아 %s 모드를 보장할 수 없음 → 분류기 연결 안 함", mode)
    return {}


# ---------------------------------------------------------------------------
# Local Frozen Model Export & Calibration
# ---------------------------------------------------------------------------

class _BundleDataset(Dataset):
    def __init__(self, bundle_dir: Path, rows: List[Dict[str, Any]]) -> None:
        self.bundle_dir = bundle_dir
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> torch.Tensor:
        bgr = cv2.imread(str(self.bundle_dir / self.rows[idx]["image_path"]))
        if bgr is None:
            raise FileNotFoundError(self.bundle_dir / self.rows[idx]["image_path"])
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        return torch.from_numpy(rgb).permute(2, 0, 1).float().mul_(1.0 / 255.0)


def _class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    valid = labels[labels >= 0]
    counts = np.maximum(np.bincount(valid, minlength=n_classes).astype(np.float32), 1.0)
    w = np.clip(counts.sum() / (n_classes * counts), 0.3, 4.0)
    return torch.tensor(w, dtype=torch.float32)


def _train_head(
    X_tr: np.ndarray,
    y_mat_tr: np.ndarray,
    y_pos_tr: np.ndarray,
    X_val: np.ndarray,
    *,
    epochs: int = 80,
    lr: float = 2e-3,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    seed: int = 42,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, MultiTaskStudentMLP]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    X_tr_n = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-6)
    X_val_n = X_val / np.maximum(np.linalg.norm(X_val, axis=1, keepdims=True), 1e-6)

    head = MultiTaskStudentMLP(X_tr_n.shape[1], hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    mw = _class_weights(y_mat_tr, len(MATERIALS)).to(device)
    pw = _class_weights(y_pos_tr, len(POSTURES)).to(device)

    xt = torch.from_numpy(X_tr_n).float().to(device)
    ym = torch.from_numpy(y_mat_tr).long().to(device)
    yp = torch.from_numpy(y_pos_tr).long().to(device)
    bs = min(512, len(xt))
    head.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt), device=device)
        for s in range(0, len(xt), bs):
            idx = perm[s : s + bs]
            xb = xt[idx] + 0.02 * torch.randn_like(xt[idx])
            lm, lp, _ = head(xb)
            loss_m = F.cross_entropy(lm, ym[idx], weight=mw, label_smoothing=0.05)
            vp = yp[idx] >= 0
            loss_p = F.cross_entropy(lp[vp], yp[idx][vp], weight=pw, label_smoothing=0.05) if vp.any() else torch.tensor(0.0, device=device)
            loss = loss_m + 0.8 * loss_p
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    head.eval()
    with torch.inference_mode():
        lm_v, lp_v, _ = head(torch.from_numpy(X_val_n).float().to(device))
    return lm_v.float().cpu().numpy(), lp_v.float().cpu().numpy(), head.cpu()


def _extract_features_work_dir(
    work_bundle_dir: Path,
    rows: List[Dict[str, Any]],
    backbone: VisionBackboneWrapper,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, float]:
    ds = _BundleDataset(work_bundle_dir, rows)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    backbone = backbone.to(device).eval()
    feats: List[np.ndarray] = []
    with torch.inference_mode():
        for xb in dl:
            xb = xb.to(device)
            f = backbone(xb)
            feats.append(f.float().cpu().numpy())

        x1 = ds[0].unsqueeze(0).to(device)
        for _ in range(5):
            _ = backbone(x1)
        if device.type == "mps":
            torch.mps.synchronize()
        lats: List[float] = []
        for _ in range(25):
            t0 = time.perf_counter()
            _ = backbone(x1)
            if device.type == "mps":
                torch.mps.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
    return np.concatenate(feats, axis=0).astype(np.float32), float(np.median(lats))


def _summarize_subset(rows: List[Dict[str, Any]], lm: np.ndarray, lp: np.ndarray, indices: Sequence[int]) -> Dict[str, Any]:
    pm = [MATERIALS[int(i)] for i in lm[indices].argmax(axis=1)]
    pp = [POSTURES[int(i)] for i in lp[indices].argmax(axis=1)]
    sub = [rows[i] for i in indices]

    def acc(mask: List[bool], task: str = "material") -> Optional[Dict[str, Any]]:
        sel = [k for k, m in enumerate(mask) if m]
        if not sel:
            return None
        if task == "material":
            ok = sum(pm[k] == sub[k]["material"] for k in sel)
        else:
            ok = sum(pp[k] == sub[k]["posture"] for k in sel if sub[k].get("posture") is not None)
        return {"correct": int(ok), "total": len(sel), "acc": round(ok / len(sel), 4)}

    return {
        "real_33_material": acc([bool(r["in_real_33"]) for r in sub]),
        "replay_approach_material": acc([r["source"] in ("real_manifest", "replay_approach") for r in sub]),
        "replay_approach_posture": acc(
            [r["source"] in ("real_manifest", "replay_approach") and r.get("posture") is not None for r in sub], "posture"
        ),
        "lying_cup_side_78_posture": acc([bool(r["in_replay_lying_cup_side_78"]) for r in sub], "posture"),
        "sheet_fp_rejection": acc([r["subtype"] == "other_bg_fp" for r in sub]),
        "other_11_material": acc([bool(r["in_other_11"]) for r in sub]),
        "nine_9_material": acc([bool(r["in_nine_9"]) for r in sub]),
    }


def export_local_frozen_model(
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    out_dir: Path = DEFAULT_MODEL_DIR,
    *,
    epochs: int = 80,
    knn_k: int = 1,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """로컬 MoGe-2 `dinov2_vits14` 동결 백본으로 Student MLP 학습 + Dual OOD 통계/임계값 산출 및 저장."""
    torch.set_num_threads(4)
    bundle_dir = Path(bundle_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    work_dir = bundle_dir
    if not (work_dir / "images").is_dir():
        tar_path = work_dir / "dofbot_a100_bundle.tar.gz"
        if not tar_path.is_file():
            raise FileNotFoundError(f"images/ 또는 {tar_path} 를 찾을 수 없습니다: {bundle_dir}")
        tmp_ctx = tempfile.TemporaryDirectory(prefix="dofbot_frozen_export_")
        work_dir = Path(tmp_ctx.name)
        with tarfile.open(tar_path, "r:gz") as tf:
            members = [m for m in tf.getmembers() if not Path(m.name).name.startswith("._")]
            tf.extractall(work_dir, members=members, filter="data")

    try:
        manifest_path = work_dir / "colab_manifest.json"
        if not manifest_path.is_file():
            manifest_path = bundle_dir / "colab_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows: List[Dict[str, Any]] = manifest["rows"]

        backbone = load_local_moge_dinov2_vits14()
        X, bb_lat_ms = _extract_features_work_dir(work_dir, rows, backbone, device, batch_size=batch_size)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    X_norm = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
    domain_idx = [
        i for i, r in enumerate(rows) if r["source"] in ("real_manifest", "replay_approach", "replay_sheet_fp", "real_raw_extra")
    ]
    aihub_idx = [i for i, r in enumerate(rows) if str(r["source"]).startswith("aihub")]
    other_11_idx = [i for i, r in enumerate(rows) if r["in_other_11"]]
    nine_9_idx = [i for i, r in enumerate(rows) if r["in_nine_9"]]

    y_mat = np.array([MAT_TO_IDX[r["material"]] for r in rows], dtype=np.int64)
    y_pos = np.array([POS_TO_IDX[r["posture"]] if r.get("posture") in POS_TO_IDX else -1 for r in rows], dtype=np.int64)
    episodes = [r["episode"] for r in rows]

    # 1. Strict Leave-One-Episode-Out (LOEO) on domain_idx (trained with aihub_idx on CPU for speed)
    head_device = torch.device("cpu")
    loeo_lm = np.zeros((len(rows), len(MATERIALS)), dtype=np.float32)
    loeo_lp = np.zeros((len(rows), len(POSTURES)), dtype=np.float32)
    loeo_knn = np.zeros(len(rows), dtype=np.float32)

    uniq_eps = sorted({episodes[i] for i in domain_idx})
    for fi, ep in enumerate(uniq_eps):
        tr = [i for i in domain_idx if episodes[i] != ep]
        val = [i for i in domain_idx if episodes[i] == ep]
        tr_aug = tr + aihub_idx
        lm, lp, _ = _train_head(
            X[tr_aug], y_mat[tr_aug], y_pos[tr_aug], X[val], epochs=epochs, seed=100 + fi, device=head_device
        )
        loeo_lm[val] = lm
        loeo_lp[val] = lp

        # Out-of-episode KNN similarity against tr_aug ID target bank (zero episode leakage)
        tr_id = [i for i in tr_aug if rows[i]["material"] in TARGET_MATERIALS]
        loeo_knn[val] = _knn_similarity(X_norm[val], X_norm[tr_id], k=knn_k)

    # 2. Full model trained on tr_full = domain_idx + aihub_idx for deployment
    tr_full = domain_idx + aihub_idx
    ood_eval_idx = other_11_idx + nine_9_idx
    lm_ood, lp_ood, full_head = _train_head(
        X[tr_full], y_mat[tr_full], y_pos[tr_full], X[ood_eval_idx], epochs=epochs, seed=42, device=head_device
    )
    loeo_lm[ood_eval_idx] = lm_ood
    loeo_lp[ood_eval_idx] = lp_ood

    tr_full_id = [i for i in tr_full if rows[i]["material"] in TARGET_MATERIALS]
    ood_stats = _fit_ood_stats(X[tr_full_id], y_mat[tr_full_id])
    id_bank_norm = ood_stats["id_latents_norm"]
    loeo_knn[ood_eval_idx] = _knn_similarity(X_norm[ood_eval_idx], id_bank_norm, k=knn_k)

    # 3. Calibrate 95% TPR thresholds on OOF ID samples vs other_11 & sheet_fp_267
    dom_id_idx = [i for i in domain_idx if rows[i]["material"] in TARGET_MATERIALS]
    sheet_fp_idx = [i for i in domain_idx if rows[i]["subtype"] == "other_bg_fp"]

    energy_all = _energy_from_logits(loeo_lm)
    maha_all = _mahalanobis_scores(X_norm, ood_stats["means"], ood_stats["inv_cov"])

    id_energy = energy_all[dom_id_idx]
    id_knn = loeo_knn[dom_id_idx]
    id_maha = maha_all[dom_id_idx]

    thr95_energy = float(np.quantile(id_energy, 0.05))
    thr95_knn = float(np.quantile(id_knn, 0.05))
    thr95_maha = float(np.quantile(id_maha, 0.05))

    # Dual gate & bg_fp verification metrics
    probs_all = torch.softmax(torch.from_numpy(loeo_lm), dim=-1).numpy()
    is_ood_all, is_bg_fp_all = _evaluate_classification_decisions(probs_all, energy_all, thr95_energy)

    dual_id_tpr = float((~is_ood_all[dom_id_idx]).mean()) if dom_id_idx else 0.0
    dual_other11_reject = float(is_ood_all[other_11_idx].mean()) if other_11_idx else 0.0
    dual_sheet_fp_reject = float(is_ood_all[sheet_fp_idx].mean()) if sheet_fp_idx else 0.0
    bg_fp_sheet_reject = float(is_bg_fp_all[sheet_fp_idx].mean()) if sheet_fp_idx else 0.0
    bg_fp_id_false_reject = float(is_bg_fp_all[dom_id_idx].mean()) if dom_id_idx else 0.0
    bg_fp_real33_false_reject = int(
        is_bg_fp_all[[i for i in domain_idx if rows[i]["in_real_33"] and rows[i]["material"] in TARGET_MATERIALS]].sum()
    )

    cv_metrics = _summarize_subset(rows, loeo_lm, loeo_lp, domain_idx)
    ood_metrics = _summarize_subset(rows, loeo_lm, loeo_lp, ood_eval_idx)

    # Save artifacts
    head_payload: Dict[str, Any] = {
        "backbone": BACKBONE_NAME,
        "backbone_source": BACKBONE_SOURCE,
        "mode": "frozen",
        "in_dim": 768,
        "hidden_dim": DEFAULT_HIDDEN_DIM,
        "materials": list(MATERIALS),
        "postures": list(POSTURES),
        "input_size": DEFAULT_INPUT_SIZE,
        "pad_val": DEFAULT_PAD_VAL,
        "head_state_dict": full_head.state_dict(),
    }
    torch.save(head_payload, out_dir / "head.pt")

    np.savez_compressed(
        out_dir / "ood_stats.npz",
        id_latents_norm=ood_stats["id_latents_norm"],
        prototypes=ood_stats["prototypes"],
        means=ood_stats["means"],
        inv_cov=ood_stats["inv_cov"],
        thr95_energy=np.float32(thr95_energy),
        thr95_knn=np.float32(thr95_knn),
        thr95_maha=np.float32(thr95_maha),
        knn_k=np.int32(knn_k),
    )

    export_metrics: Dict[str, Any] = {
        "backbone": BACKBONE_NAME,
        "backbone_source": BACKBONE_SOURCE,
        "mode": "frozen",
        "device": str(device),
        "backbone_latency_ms_median": round(bb_lat_ms, 2),
        "n_tr_full": len(tr_full),
        "n_id_bank": len(tr_full_id),
        "knn_k": knn_k,
        "thresholds": {
            "thr95_energy": round(thr95_energy, 5),
            "thr95_knn": round(thr95_knn, 5),
            "thr95_maha": round(thr95_maha, 5),
        },
        "cv_loeo": cv_metrics,
        "ood_zero_shot": ood_metrics,
        "ood_calibration": {
            "energy_target": {
                "id_vs_other11": _compute_auroc_fpr95(id_energy, energy_all[other_11_idx]),
                "id_vs_sheet_fp": _compute_auroc_fpr95(id_energy, energy_all[sheet_fp_idx]),
            },
            "knn_sim": {
                "id_vs_other11": _compute_auroc_fpr95(id_knn, loeo_knn[other_11_idx]),
                "id_vs_sheet_fp": _compute_auroc_fpr95(id_knn, loeo_knn[sheet_fp_idx]),
            },
            "mahalanobis": {
                "id_vs_other11": _compute_auroc_fpr95(id_maha, maha_all[other_11_idx]),
                "id_vs_sheet_fp": _compute_auroc_fpr95(id_maha, maha_all[sheet_fp_idx]),
            },
            "dual_gate": {
                "id_tpr": round(dual_id_tpr, 4),
                "other11_reject_rate": round(dual_other11_reject, 4),
                "other11_rejected": int(is_ood_all[other_11_idx].sum()),
                "other11_total": len(other_11_idx),
                "sheet_fp_reject_rate": round(dual_sheet_fp_reject, 4),
                "sheet_fp_rejected": int(is_ood_all[sheet_fp_idx].sum()),
                "sheet_fp_total": len(sheet_fp_idx),
            },
            "bg_fp_detector": {
                "sheet_fp_detected": int(is_bg_fp_all[sheet_fp_idx].sum()),
                "sheet_fp_total": len(sheet_fp_idx),
                "sheet_fp_rate": round(bg_fp_sheet_reject, 4),
                "id_false_positive_rate": round(bg_fp_id_false_reject, 4),
                "real_33_false_positive": bg_fp_real33_false_reject,
            },
        },
    }
    (out_dir / "export_metrics.json").write_text(
        json.dumps(export_metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return export_metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Export frozen MoGe-2 DINOv2 student head & OOD stats")
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--knn-k", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    metrics = export_local_frozen_model(
        args.bundle_dir,
        args.out_dir,
        epochs=args.epochs,
        knn_k=args.knn_k,
        batch_size=args.batch_size,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Standalone PyTorch CUDA BF16 / MPS / CPU training & OOD calibration for Colab A100.

Supports:
1. Backbones: `dinov2_vitb14`, `dinov2_vits14`, `siglip_base_224`, `convnext_small`
   - Automatically uses local cached MoGe-2/SmolVLM2 weights if offline/local, or `timm` pretrained on Colab.
2. Training modes:
   - `frozen`: Frozen backbone latent extraction + Multi-Task MLP (strict LOEO + 5-fold CV + AI-Hub train-only aug)
   - `last2_ft`: Last-2-Block / stage partial fine-tuning with differential LR + augmentations (5-fold CV + full OOD)
   - `lora_last2`: Rank-8 LoRA adapters on last 2 attention blocks (for ViT backbones)
3. OOD Rejection Quantitative Comparison (4 methods):
   - Softmax `max_prob` (over target classes `{paper, vinyl, plastic}`)
   - Energy Score (`logsumexp(logits_target)`)
   - Mahalanobis Distance (Ledoit-Wolf shrinkage covariance on ID latents)
   - Cosine Prototype Similarity (L2-normalized ID class centroids)
   Reports AUROC, FPR@95%TPR, and calibrated accuracy on `other_11` and `sheet_fp_267`.
4. Exports `best_head.pt`, `ood_stats.npz`, and `metrics_a100.json` to `--out-dir` for MacBook MPS deployment.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import statistics
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
MATERIALS = ["paper", "vinyl", "plastic", "other"]
MAT_TO_IDX = {m: i for i, m in enumerate(MATERIALS)}

POSTURES = ["mound_flat", "standing_cyl", "lying_cyl", "cup_upright_inv", "cup_lying"]
POS_TO_IDX = {p: i for i, p in enumerate(POSTURES)}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device_and_amp() -> Tuple[torch.device, Any]:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        if torch.cuda.is_bf16_supported():
            return dev, lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
        # T4 등 float16 전용 GPU에서는 DINOv2 활성값 65504 오버플로 방지를 위해 FP32(nullcontext)를 사용한다.
        return dev, nullcontext
    if torch.backends.mps.is_available():
        return torch.device("mps"), nullcontext
    return torch.device("cpu"), nullcontext


# ---------------------------------------------------------------------------
# Pure-NumPy ROC/AUROC & FPR@95 (no hard dependency on sklearn)
# ---------------------------------------------------------------------------

def compute_auroc_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict[str, float]:
    """Higher score = more In-Distribution. Computes AUROC and FPR at 95% ID TPR."""
    if len(id_scores) == 0 or len(ood_scores) == 0:
        return {"auroc": 0.0, "fpr95": 1.0, "thr95": 0.0}
    y_true = np.concatenate([np.ones(len(id_scores), dtype=np.int32), np.zeros(len(ood_scores), dtype=np.int32)])
    scores = np.concatenate([id_scores, ood_scores]).astype(np.float64)

    # Sort descending by score
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = float(len(id_scores))
    n_neg = float(len(ood_scores))

    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    auroc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))

    # Threshold keeping >= 95% of ID samples
    thr95 = float(np.quantile(id_scores, 0.05))
    fpr95 = float((ood_scores >= thr95).mean())
    acc95 = float((np.sum(id_scores >= thr95) + np.sum(ood_scores < thr95)) / (len(id_scores) + len(ood_scores)))
    return {
        "auroc": round(auroc, 4),
        "fpr95": round(fpr95, 4),
        "acc95": round(acc95, 4),
        "thr95": round(thr95, 5),
    }


# ---------------------------------------------------------------------------
# Backbones & LoRA
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Rank-r LoRA wrapper around an existing nn.Linear."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_a = nn.Parameter(torch.randn(base.in_features, r, device=dev, dtype=dt) * (1.0 / math.sqrt(r)))
        self.lora_b = nn.Parameter(torch.zeros(r, base.out_features, device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a @ self.lora_b) * self.scale


class VisionBackboneWrapper(nn.Module):
    """Unified vision feature extractor returning pooled latent vectors [B, D]."""

    def __init__(self, name: str, model: nn.Module, feat_dim: int, input_size: int, mean: Tuple[float, ...], std: Tuple[float, ...], kind: str) -> None:
        super().__init__()
        self.name = name
        self.model = model
        self.feat_dim = feat_dim
        self.input_size = input_size
        self.kind = kind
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
        if self.kind == "smolvlm2_siglip":
            hs = self.model(pixel_values=x).last_hidden_state
            return torch.cat([hs.mean(dim=1), hs.std(dim=1)], dim=1)
        if self.kind == "siglip_timm":
            tokens = self.model.forward_features(x)
            return torch.cat([tokens.mean(dim=1), tokens.std(dim=1)], dim=1)
        if self.kind == "convnext":
            feat = self.model.forward_features(x)
            return torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=1)
        raise ValueError(f"Unknown kind: {self.kind}")


def _try_load_local_dinov2(variant: str, *, allow_hf_download: bool = False) -> Optional[nn.Module]:
    import timm

    cache_name = "models--Ruicheng--moge-2-vits-normal" if variant == "vits14" else "models--Ruicheng--moge-2-vitb-normal"
    repo_id = "Ruicheng/moge-2-vits-normal" if variant == "vits14" else "Ruicheng/moge-2-vitb-normal"
    cache_dir = Path.home() / ".cache/huggingface/hub" / cache_name
    pts = sorted(p for p in cache_dir.rglob("model.pt") if not p.name.startswith("._")) if cache_dir.is_dir() else []
    ckpt_path: Optional[Path] = pts[0] if pts else None
    if ckpt_path is None and allow_hf_download:
        try:
            from huggingface_hub import hf_hub_download

            ckpt_path = Path(hf_hub_download(repo_id=repo_id, filename="model.pt"))
        except Exception as exc:
            print(f"[WARN] Could not download {repo_id}/model.pt: {exc}", flush=True)
            ckpt_path = None
    if ckpt_path is None:
        return None
    arch = "vit_small_patch14_dinov2" if variant == "vits14" else "vit_base_patch14_dinov2"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("encoder.backbone.", ""): v for k, v in ckpt["model"].items() if k.startswith("encoder.backbone.")}
    vit = timm.create_model(arch, pretrained=False, img_size=224, init_values=1e-5, num_classes=0)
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
    return vit


def _backbone_source_name(bname: str) -> str:
    if bname == "dinov2_vits14":
        return "models--Ruicheng--moge-2-vits-normal"
    if bname == "dinov2_vitb14":
        return "models--Ruicheng--moge-2-vitb-normal"
    if bname == "siglip_base_224":
        return "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
    return bname


def load_backbone(name: str, offline_ok: bool = True) -> VisionBackboneWrapper:
    import timm

    if name in ("dinov2_vits14", "dinov2_vitb14"):
        variant = "vits14" if name == "dinov2_vits14" else "vitb14"
        vit = _try_load_local_dinov2(variant, allow_hf_download=not offline_ok)
        if vit is None:
            arch = "vit_small_patch14_dinov2.lvd142m" if variant == "vits14" else "vit_base_patch14_dinov2.lvd142m"
            vit = timm.create_model(arch, pretrained=True, img_size=224, num_classes=0)
        dim = 768 if variant == "vits14" else 1536
        return VisionBackboneWrapper(name, vit, dim, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "dinov2")

    if name == "siglip_base_224":
        # Prefer HuggingFace local SmolVLM2 SigLIP if offline; on Colab uses timm vit_base_patch16_siglip_224
        smol_dir = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
        if offline_ok and smol_dir.is_dir():
            from transformers import SmolVLMForConditionalGeneration

            m = SmolVLMForConditionalGeneration.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_files_only=True)
            vm = m.model.vision_model
            del m
            return VisionBackboneWrapper(name, vm, 1536, 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), "smolvlm2_siglip")
        m = timm.create_model("vit_base_patch16_siglip_224", pretrained=True, num_classes=0)
        return VisionBackboneWrapper(name, m, 1536, 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), "siglip_timm")

    if name == "convnext_small":
        m = timm.create_model("convnext_small.fb_in22k_ft_in1k", pretrained=True, num_classes=0)
        # ConvNeXt-Small final channel dim is 768 -> mean+max = 1536
        return VisionBackboneWrapper(name, m, 1536, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "convnext")

    raise ValueError(f"Unsupported backbone: {name}")


def configure_tuning_mode(backbone: VisionBackboneWrapper, mode: str) -> None:
    for p in backbone.parameters():
        p.requires_grad = False
    if mode == "frozen":
        return

    # Locate blocks / stages
    blocks = None
    if hasattr(backbone.model, "blocks"):
        blocks = backbone.model.blocks
    elif hasattr(backbone.model, "encoder") and hasattr(backbone.model.encoder, "layers"):
        blocks = backbone.model.encoder.layers
    elif hasattr(backbone.model, "stages"):
        blocks = backbone.model.stages

    if mode == "last2_ft":
        if blocks is not None:
            for blk in blocks[-2:]:
                for p in blk.parameters():
                    p.requires_grad = True
        for norm_attr in ("norm", "post_layernorm", "norm_pre"):
            if hasattr(backbone.model, norm_attr):
                for p in getattr(backbone.model, norm_attr).parameters():
                    p.requires_grad = True
        return

    if mode == "lora_last2":
        if blocks is None:
            configure_tuning_mode(backbone, "last2_ft")
            return
        for blk in blocks[-2:]:
            for sub_name, sub_mod in blk.named_modules():
                if isinstance(sub_mod, nn.Linear) and any(k in sub_name for k in ("qkv", "q_proj", "v_proj", "proj", "out_proj")):
                    parent_name = sub_name.rsplit(".", 1)[0] if "." in sub_name else ""
                    child_name = sub_name.rsplit(".", 1)[-1]
                    parent = blk.get_submodule(parent_name) if parent_name else blk
                    setattr(parent, child_name, LoRALinear(sub_mod, r=8, alpha=16.0))
        return

    raise ValueError(f"Unknown tuning mode: {mode}")


# ---------------------------------------------------------------------------
# Multi-Task MLP Head & Dataset
# ---------------------------------------------------------------------------

class MultiTaskStudentMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.25) -> None:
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
        self.pos_head = nn.Linear(hidden_dim // 2, len(POSTURES))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_n = F.normalize(x, dim=-1)
        h = self.trunk(self.norm(x_n))
        return self.mat_head(h), self.pos_head(h), x_n


class CropImageDataset(Dataset):
    def __init__(
        self,
        bundle_dir: Path,
        rows: List[Dict[str, Any]],
        indices: List[int],
        augment: bool = False,
        images_u8: Optional[torch.Tensor] = None,
    ) -> None:
        self.bundle_dir = bundle_dir
        self.rows = rows
        self.indices = indices
        self.augment = augment
        self.images_u8 = images_u8

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, int, int, int]:
        idx = self.indices[item]
        r = self.rows[idx]
        ym = MAT_TO_IDX[r["material"]]
        yp = POS_TO_IDX[r["posture"]] if r.get("posture") in POS_TO_IDX else -1
        if self.images_u8 is not None:
            return self.images_u8[idx], ym, yp, idx
        bgr = cv2.imread(str(self.bundle_dir / r["image_path"]))
        if bgr is None:
            raise FileNotFoundError(self.bundle_dir / r["image_path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.augment:
            k_rot = random.randint(0, 3)
            if k_rot > 0:
                rgb = np.ascontiguousarray(np.rot90(rgb, k_rot))
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            if random.random() < 0.35:
                rgb = np.ascontiguousarray(rgb[::-1, :, :])
            gain = np.array([random.uniform(0.75, 1.30), random.uniform(0.80, 1.25), random.uniform(0.75, 1.30)], dtype=np.float32) if random.random() < 0.7 else np.ones(3, dtype=np.float32)
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-12.0, 12.0)
            rgb = np.clip(rgb.astype(np.float32) * (alpha * gain.reshape(1, 1, 3)) + beta, 0, 255).astype(np.uint8)
            if random.random() < 0.35:
                m = max(6, int(round(min(rgb.shape[:2]) * random.uniform(0.05, 0.12))))
                rgb[:m, :] = 114
                rgb[-m:, :] = 114
                rgb[:, :m] = 114
                rgb[:, -m:] = 114
        t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return t, ym, yp, idx


def preload_images_uint8(bundle_dir: Path, rows: List[Dict[str, Any]]) -> torch.Tensor:
    """Decode all crops once into a compact uint8 CPU tensor [N, 3, H, W] (~1 GiB for 5,341 crops)."""
    first = cv2.imread(str(bundle_dir / rows[0]["image_path"]))
    if first is None:
        raise FileNotFoundError(bundle_dir / rows[0]["image_path"])
    h, w = first.shape[:2]
    buf = torch.empty((len(rows), 3, h, w), dtype=torch.uint8)
    for i, r in enumerate(rows):
        bgr = first if i == 0 else cv2.imread(str(bundle_dir / r["image_path"]))
        if bgr is None:
            raise FileNotFoundError(bundle_dir / r["image_path"])
        if bgr.shape[0] != h or bgr.shape[1] != w:
            bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
        buf[i].copy_(torch.from_numpy(rgb))
    return buf


def augment_batch_gpu(xb: torch.Tensor) -> torch.Tensor:
    """D4 대칭 회전·반전 + 채널별 WB 게인 지터 + 테두리/베이스 차폐 증강 on [B, 3, H, W] in [0, 1]."""
    b, _, h, w = xb.shape
    dev = xb.device
    dt = xb.dtype
    # 1) D4: 0/90/180/270° 회전 + 좌우/상하 반전
    k_rot = torch.randint(0, 4, (b,), device=dev)
    xb_out = xb.clone()
    for k in (1, 2, 3):
        sel = k_rot == k
        if sel.any():
            xb_out[sel] = torch.rot90(xb[sel], k=k, dims=(2, 3))
    flip_h = torch.rand((b, 1, 1, 1), device=dev) < 0.5
    xb_out = torch.where(flip_h, torch.flip(xb_out, dims=[3]), xb_out)
    flip_v = torch.rand((b, 1, 1, 1), device=dev) < 0.35
    xb_out = torch.where(flip_v, torch.flip(xb_out, dims=[2]), xb_out)

    # 2) 채널별 WB 게인(청록 편향 방어) + 밝기/대비 지터
    use_wb = torch.rand((b, 1, 1, 1), device=dev) < 0.70
    wb_gain = torch.empty((b, 3, 1, 1), device=dev, dtype=dt).uniform_(0.75, 1.30)
    wb_gain = torch.where(use_wb, wb_gain, torch.ones_like(wb_gain))
    alpha = torch.empty((b, 1, 1, 1), device=dev, dtype=dt).uniform_(0.85, 1.15)
    beta = torch.empty((b, 1, 1, 1), device=dev, dtype=dt).uniform_(-12.0 / 255.0, 12.0 / 255.0)
    xb_out = torch.clamp(xb_out * (alpha * wb_gain) + beta, 0.0, 1.0)

    # 3) 외곽 배경 pad=114 마스킹 시뮬레이션 & 모서리 로봇 암/베이스 차폐
    pad_val = 114.0 / 255.0
    m = max(8, int(round(min(h, w) * 0.08)))
    border_mask = torch.rand((b,), device=dev) < 0.35
    if border_mask.any():
        xb_out[border_mask, :, :m, :] = pad_val
        xb_out[border_mask, :, -m:, :] = pad_val
        xb_out[border_mask, :, :, :m] = pad_val
        xb_out[border_mask, :, :, -m:] = pad_val
    occ_mask = torch.rand((b,), device=dev) < 0.20
    if occ_mask.any():
        pw = max(12, w // 6)
        xb_out[occ_mask, :, -pw:, :pw] = pad_val
    return xb_out


def make_group_folds(indices: List[int], groups: List[str], stratify_labels: List[str], n_folds: int = 5, seed: int = 42) -> List[Tuple[List[int], List[int]]]:
    rng = random.Random(seed)
    g2i: Dict[str, List[int]] = defaultdict(list)
    g2c: Dict[str, Counter[str]] = defaultdict(Counter)
    for i in indices:
        g = groups[i]
        g2i[g].append(i)
        g2c[g][stratify_labels[i]] += 1
    uniq = sorted(g2i.keys())
    rng.shuffle(uniq)
    uniq.sort(key=lambda g: len(g2i[g]), reverse=True)
    fg: List[List[str]] = [[] for _ in range(n_folds)]
    fc: List[Counter[str]] = [Counter() for _ in range(n_folds)]
    fs: List[int] = [0 for _ in range(n_folds)]
    for g in uniq:
        dom = max(g2c[g].keys(), key=lambda l: g2c[g][l])
        bf = min(range(n_folds), key=lambda f: (fc[f][dom], fs[f]))
        fg[bf].append(g)
        fc[bf].update(g2c[g])
        fs[bf] += len(g2i[g])
    out = []
    for f in range(n_folds):
        vs = set(fg[f])
        out.append(([i for i in indices if groups[i] not in vs], [i for i in indices if groups[i] in vs]))
    return out


def make_loeo_folds(indices: List[int], groups: List[str]) -> List[Tuple[List[int], List[int]]]:
    return [([i for i in indices if groups[i] != g], [i for i in indices if groups[i] == g]) for g in sorted({groups[i] for i in indices})]


def _class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    valid = labels[labels >= 0]
    counts = np.maximum(np.bincount(valid, minlength=n_classes).astype(np.float32), 1.0)
    w = np.clip(counts.sum() / (n_classes * counts), 0.3, 4.0)
    return torch.tensor(w, dtype=torch.float32)


# ---------------------------------------------------------------------------
# OOD Calibration (4 Methods)
# ---------------------------------------------------------------------------

def fit_ood_stats(Z_tr: np.ndarray, y_mat_tr: np.ndarray) -> Dict[str, np.ndarray]:
    """Fit prototypes & Mahalanobis precision strictly on ID target classes {0:paper, 1:vinyl, 2:plastic}."""
    Z_64 = Z_tr.astype(np.float64)
    Z_n = Z_64 / np.maximum(np.linalg.norm(Z_64, axis=1, keepdims=True), 1e-8)
    means = []
    diffs = []
    for c in range(3):
        zc = Z_n[y_mat_tr == c]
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
        "prototypes": protos.astype(np.float32),
        "means": means_arr.astype(np.float32),
        "inv_cov": inv_cov.astype(np.float32),
    }


def score_ood(logits_mat: np.ndarray, Z: np.ndarray, stats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Compute 4 OOD normality scores (higher = more ID target)."""
    Z_64 = Z.astype(np.float64)
    Z_n = Z_64 / np.maximum(np.linalg.norm(Z_64, axis=1, keepdims=True), 1e-8)
    probs = torch.softmax(torch.from_numpy(logits_mat), dim=-1).numpy()
    max_prob_all = probs.max(axis=1)
    max_prob_target = probs[:, :3].max(axis=1)

    # Energy over 3 target material logits
    lt = logits_mat[:, :3].astype(np.float64)
    m_lt = lt.max(axis=1, keepdims=True)
    energy_target = (m_lt[:, 0] + np.log(np.exp(lt - m_lt).sum(axis=1))).astype(np.float32)

    # Cosine prototype similarity
    protos64 = stats["prototypes"].astype(np.float64)
    cos_sim = (Z_n @ protos64.T).max(axis=1).astype(np.float32)

    # Mahalanobis distance (negated so higher = closer / more ID)
    inv_cov = stats["inv_cov"].astype(np.float64)
    means64 = stats["means"].astype(np.float64)
    dists = []
    for c in range(3):
        d = Z_n - means64[c]
        dists.append(np.einsum("ni,ij,nj->n", d, inv_cov, d))
    maha = -np.min(np.stack(dists, axis=1), axis=1).astype(np.float32)

    return {
        "softmax_max_target": max_prob_target.astype(np.float32),
        "softmax_max_all": max_prob_all.astype(np.float32),
        "energy_target": energy_target,
        "cosine_proto": cos_sim,
        "mahalanobis": maha,
    }


def evaluate_ood_methods(
    logits_mat: np.ndarray,
    Z: np.ndarray,
    stats: Dict[str, np.ndarray],
    id_mask: np.ndarray,
    other11_mask: np.ndarray,
    sheet_fp_mask: np.ndarray,
) -> Dict[str, Any]:
    scores = score_ood(logits_mat, Z, stats)
    out: Dict[str, Any] = {}
    for sname in ("softmax_max_target", "energy_target", "mahalanobis", "cosine_proto"):
        sc = scores[sname]
        id_sc = sc[id_mask]
        out[sname] = {
            "id_vs_other11": compute_auroc_fpr95(id_sc, sc[other11_mask]) if other11_mask.any() else None,
            "id_vs_sheet_fp": compute_auroc_fpr95(id_sc, sc[sheet_fp_mask]) if sheet_fp_mask.any() else None,
        }
    return out


# ---------------------------------------------------------------------------
# Training Loops
# ---------------------------------------------------------------------------

def extract_frozen_features(
    bundle_dir: Path,
    rows: List[Dict[str, Any]],
    backbone: VisionBackboneWrapper,
    device: torch.device,
    amp_ctx: Any,
    batch_size: int = 128,
    images_u8: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, float]:
    ds = CropImageDataset(bundle_dir, rows, list(range(len(rows))), augment=False, images_u8=images_u8)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    backbone = backbone.to(device).eval()
    feats = []
    with torch.inference_mode():
        for xb, _, _, _ in dl:
            xb = xb.to(device, non_blocking=True)
            if xb.dtype == torch.uint8:
                xb = xb.float().mul_(1.0 / 255.0)
            with amp_ctx():
                f = backbone(xb)
            feats.append(f.float().cpu().numpy())

        # Single-crop latency benchmark
        x1 = ds[0][0].unsqueeze(0).to(device)
        if x1.dtype == torch.uint8:
            x1 = x1.float().mul_(1.0 / 255.0)
        for _ in range(5):
            with amp_ctx():
                _ = backbone(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        lats = []
        for _ in range(25):
            t0 = time.perf_counter()
            with amp_ctx():
                _ = backbone(x1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)

    return np.concatenate(feats, axis=0).astype(np.float32), float(statistics.median(lats))


def _logit_norm_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight: Optional[torch.Tensor] = None,
    tau: float = 0.05,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """Wei et al. (ICML 2022) LogitNorm: 과신 로짓 노름 발산 차단 (FP32 정밀도 보장)."""
    logits_f = logits.float()
    if tau > 0.0:
        norms = torch.norm(logits_f, p=2, dim=-1, keepdim=True).clamp_min(1e-6)
        logits_eff = logits_f / (float(tau) * norms)
    else:
        logits_eff = logits_f
    return F.cross_entropy(logits_eff, targets, weight=weight, label_smoothing=label_smoothing)


def train_head_on_features(
    X_tr: np.ndarray,
    y_mat_tr: np.ndarray,
    y_pos_tr: np.ndarray,
    X_val: np.ndarray,
    *,
    epochs: int = 80,
    lr: float = 2e-3,
    hidden_dim: int = 256,
    seed: int = 42,
    device: Optional[torch.device] = None,
    logit_norm_tau: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, MultiTaskStudentMLP]:
    set_seed(seed)
    # PyTorch MPS F.cross_entropy(..., weight=..., label_smoothing=...) + boolean indexing bug workaround:
    # MLP head over pre-extracted vectors is <0.3s on CPU and 100% finite.
    dev = torch.device("cpu") if (device is None or device.type == "mps") else device
    X_tr_n = X_tr / np.maximum(np.linalg.norm(X_tr, axis=1, keepdims=True), 1e-6)
    X_val_n = X_val / np.maximum(np.linalg.norm(X_val, axis=1, keepdims=True), 1e-6)

    head = MultiTaskStudentMLP(X_tr_n.shape[1], hidden_dim=hidden_dim).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    mw = _class_weights(y_mat_tr, len(MATERIALS)).to(dev)
    pw = _class_weights(y_pos_tr, len(POSTURES)).to(dev)

    xt = torch.from_numpy(X_tr_n).float().to(dev)
    ym = torch.from_numpy(y_mat_tr).long().to(dev)
    yp = torch.from_numpy(y_pos_tr).long().to(dev)
    bs = min(512, len(xt))
    head.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt), device=dev)
        for s in range(0, len(xt), bs):
            idx = perm[s : s + bs]
            xb = xt[idx] + 0.02 * torch.randn_like(xt[idx])
            lm, lp, _ = head(xb)
            loss_m = _logit_norm_ce(lm, ym[idx], weight=mw, tau=logit_norm_tau, label_smoothing=0.05)
            vp = yp[idx] >= 0
            loss_p = F.cross_entropy(lp[vp], yp[idx][vp], weight=pw, label_smoothing=0.05) if vp.any() else torch.tensor(0.0, device=dev)
            loss = loss_m + 0.8 * loss_p
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    head.eval()
    with torch.inference_mode():
        lm_v, lp_v, _ = head(torch.from_numpy(X_val_n).float().to(dev))
    return lm_v.float().cpu().numpy(), lp_v.float().cpu().numpy(), head.cpu()


def train_end2end_fold(
    bundle_dir: Path,
    rows: List[Dict[str, Any]],
    tr_idx: List[int],
    val_idx: List[int],
    backbone_base: VisionBackboneWrapper,
    mode: str,
    device: torch.device,
    amp_ctx: Any,
    *,
    epochs: int = 8,
    lp_epochs: int = 10,
    logit_norm_tau: float = 0.05,
    batch_size: int = 128,
    seed: int = 42,
    images_u8: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, VisionBackboneWrapper, MultiTaskStudentMLP]:
    """2단계 LP-FT (Kumar et al., ICLR 2022) + LogitNorm (Wei et al., ICML 2022) 종단간 학습."""
    set_seed(seed)
    backbone = copy.deepcopy(backbone_base)
    configure_tuning_mode(backbone, mode)
    backbone = backbone.to(device)
    head = MultiTaskStudentMLP(backbone.feat_dim, hidden_dim=256).to(device)

    y_mat_all = np.array([MAT_TO_IDX[r["material"]] for r in rows], dtype=np.int64)
    y_pos_all = np.array([POS_TO_IDX[r["posture"]] if r.get("posture") in POS_TO_IDX else -1 for r in rows], dtype=np.int64)
    mw = _class_weights(y_mat_all[tr_idx], len(MATERIALS)).to(device)
    pw = _class_weights(y_pos_all[tr_idx], len(POSTURES)).to(device)

    use_gpu_aug = images_u8 is not None
    tr_ds = CropImageDataset(bundle_dir, rows, tr_idx, augment=not use_gpu_aug, images_u8=images_u8)
    val_ds = CropImageDataset(bundle_dir, rows, val_idx, augment=False, images_u8=images_u8)
    pin = device.type == "cuda"
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    # Stage 1: Linear Probing (동결 백본 특징 1~2회 캐시 후 MLP 헤드 고속 선학습 → 사전학습 특징 왜곡 방지)
    bb_trainable = [p for p in backbone.parameters() if p.requires_grad]
    for p in bb_trainable:
        p.requires_grad = False
    backbone.eval()
    lp_passes = 1 if len(tr_idx) <= 128 else 2
    cached_z, cached_ym, cached_yp = [], [], []
    with torch.inference_mode():
        for _ in range(lp_passes):
            for xb, ym, yp, _ in tr_dl:
                xb = xb.to(device, non_blocking=pin)
                if xb.dtype == torch.uint8:
                    xb = xb.float().mul_(1.0 / 255.0)
                if use_gpu_aug:
                    xb = augment_batch_gpu(xb)
                with amp_ctx():
                    z = backbone(xb)
                cached_z.append(z.float().cpu())
                cached_ym.append(ym.cpu())
                cached_yp.append(yp.cpu())
    z_lp = torch.cat(cached_z, dim=0).to(device)
    ym_lp = torch.cat(cached_ym, dim=0).to(device)
    yp_lp = torch.cat(cached_yp, dim=0).to(device)
    opt_lp = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-2)
    lp_steps = max(20, min(60, int(lp_epochs) * 4))
    bs_lp = min(512, len(z_lp))
    head.train()
    for _ in range(lp_steps):
        perm = torch.randperm(len(z_lp), device=device)
        for s in range(0, len(z_lp), bs_lp):
            idx = perm[s : s + bs_lp]
            lm, lp, _ = head(z_lp[idx] + 0.02 * torch.randn_like(z_lp[idx]))
            loss_m = _logit_norm_ce(lm, ym_lp[idx], weight=mw, tau=logit_norm_tau, label_smoothing=0.05)
            vp = yp_lp[idx] >= 0
            loss_p = F.cross_entropy(lp[vp], yp_lp[idx][vp], weight=pw, label_smoothing=0.05) if vp.any() else torch.tensor(0.0, device=device)
            loss = loss_m + 0.8 * loss_p
            opt_lp.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt_lp.step()
    del z_lp, ym_lp, yp_lp, cached_z, cached_ym, cached_yp

    # Stage 2: Joint Fine-Tuning (LoRA/last2 언프리즈)
    for p in bb_trainable:
        p.requires_grad = True
    opt = torch.optim.AdamW(
        [
            {"params": bb_trainable, "lr": 5e-5, "weight_decay": 1e-2},
            {"params": head.parameters(), "lr": 5e-4, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    for _ in range(epochs):
        backbone.train()
        head.train()
        for xb, ym, yp, _ in tr_dl:
            xb = xb.to(device, non_blocking=pin)
            if xb.dtype == torch.uint8:
                xb = xb.float().mul_(1.0 / 255.0)
            if use_gpu_aug:
                xb = augment_batch_gpu(xb)
            ym, yp = ym.to(device, non_blocking=pin), yp.to(device, non_blocking=pin)
            with amp_ctx():
                z = backbone(xb)
                lm, lp, _ = head(z)
                loss_m = _logit_norm_ce(lm, ym, weight=mw, tau=logit_norm_tau, label_smoothing=0.05)
                vp = yp >= 0
                loss_p = F.cross_entropy(lp[vp], yp[vp], weight=pw, label_smoothing=0.05) if vp.any() else torch.tensor(0.0, device=device)
                loss = loss_m + 0.8 * loss_p
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(bb_trainable) + list(head.parameters()), 2.0)
            opt.step()
        sched.step()

    backbone.eval()
    head.eval()
    val_lm, val_lp, val_z = [], [], []
    with torch.inference_mode():
        for xb, _, _, _ in val_dl:
            xb = xb.to(device, non_blocking=pin)
            if xb.dtype == torch.uint8:
                xb = xb.float().mul_(1.0 / 255.0)
            with amp_ctx():
                z = backbone(xb)
                lm, lp, zn = head(z)
            val_lm.append(lm.float().cpu().numpy())
            val_lp.append(lp.float().cpu().numpy())
            val_z.append(zn.float().cpu().numpy())

    return np.concatenate(val_lm, axis=0), np.concatenate(val_lp, axis=0), np.concatenate(val_z, axis=0), backbone, head


def eval_rot8_scores(
    backbone: VisionBackboneWrapper,
    head: MultiTaskStudentMLP,
    bundle_dir: Path,
    rows: List[Dict[str, Any]],
    indices: List[int],
    stats: Dict[str, np.ndarray],
    device: torch.device,
    amp_ctx: Any,
    images_u8: Optional[torch.Tensor] = None,
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    """rot8(4회전 x 2반전) OOD 스코어를 전수 산출한다."""
    if not indices:
        return {"energy_target": np.empty(0), "mahalanobis": np.empty(0), "cosine_proto": np.empty(0)}
    ds = CropImageDataset(bundle_dir, rows, indices, augment=False, images_u8=images_u8)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    backbone.eval()
    head.eval()
    all_lm, all_z = [], []
    with torch.inference_mode():
        for xb, _, _, _ in dl:
            xb = xb.to(device, non_blocking=(device.type == "cuda"))
            if xb.dtype == torch.uint8:
                xb = xb.float().mul_(1.0 / 255.0)
            for flip in (False, True):
                xf = torch.flip(xb, dims=[3]) if flip else xb
                for k in range(4):
                    xk = torch.rot90(xf, k=k, dims=(2, 3)) if k > 0 else xf
                    with amp_ctx():
                        z = backbone(xk)
                        lm, _, zn = head(z)
                    all_lm.append(lm.float().cpu().numpy())
                    all_z.append(zn.float().cpu().numpy())
    return score_ood(np.concatenate(all_lm, axis=0), np.concatenate(all_z, axis=0), stats)


def summarize_metrics(rows: List[Dict[str, Any]], logits_m: np.ndarray, logits_p: np.ndarray, indices: List[int]) -> Dict[str, Any]:
    pm = [MATERIALS[int(i)] for i in logits_m[indices].argmax(axis=1)]
    pp = [POSTURES[int(i)] for i in logits_p[indices].argmax(axis=1)]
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
        "real_33_material": acc([r["in_real_33"] for r in sub]),
        "replay_approach_material": acc([r["source"] in ("real_manifest", "replay_approach") for r in sub]),
        "replay_approach_posture": acc([r["source"] in ("real_manifest", "replay_approach") and r.get("posture") is not None for r in sub], "posture"),
        "lying_cup_side_78_posture": acc([r["in_replay_lying_cup_side_78"] for r in sub], "posture"),
        "sheet_fp_rejection": acc([r["subtype"] == "other_bg_fp" for r in sub]),
        "other_11_material": acc([r["in_other_11"] for r in sub]),
        "nine_9_material": acc([r["in_nine_9"] for r in sub]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", type=Path, default=HERE)
    ap.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    ap.add_argument("--backbones", nargs="+", default=None)
    ap.add_argument("--modes", nargs="+", default=["frozen", "last2_ft"])
    ap.add_argument("--ft-epochs", type=int, default=8)
    ap.add_argument("--lp-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--logit-norm-tau", type=float, default=0.05)
    ap.add_argument("--smoke", action="store_true", help="Fast 1-epoch offline/local smoke test")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        torch.set_num_threads(1)

    tmp_ctx = None
    work_bundle_dir = args.bundle_dir
    if not (work_bundle_dir / "images").is_dir():
        tar_path = work_bundle_dir / "dofbot_a100_bundle.tar.gz"
        if not tar_path.is_file():
            raise FileNotFoundError(f"Neither images/ nor {tar_path} found in {work_bundle_dir}")
        tmp_ctx = tempfile.TemporaryDirectory(prefix="dofbot_smoke_")
        work_bundle_dir = Path(tmp_ctx.name)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(work_bundle_dir)

    try:
        _run_pipeline(args, work_bundle_dir)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _run_score(entry: Dict[str, Any]) -> float:
    cv_sum = entry.get("cv") or entry.get("cv_5fold") or {}
    ood_sum = entry.get("ood_zero_shot") or {}
    ood_cal = entry.get("ood_calibration") or {}
    r33_acc = float((cv_sum.get("real_33_material") or {}).get("acc", 0.0))
    sfp_acc = float((cv_sum.get("sheet_fp_rejection") or {}).get("acc", 0.0))
    o11_acc = float((ood_sum.get("other_11_material") or {}).get("acc", 0.0))
    maha_info = (ood_cal.get("mahalanobis") or {}).get("id_vs_tools") or (ood_cal.get("mahalanobis") or {}).get("id_vs_other11") or {}
    maha_auroc = float(maha_info.get("auroc", 0.0))
    maha_fpr95 = float(maha_info.get("fpr95", 1.0))
    penalty = 0.0
    if r33_acc < 0.969:
        penalty += 1.0
    if sfp_acc < 0.992:
        penalty += 1.0
    if maha_fpr95 > 0.25:
        penalty += 0.5 * maha_fpr95
    return r33_acc + 0.5 * o11_acc + 0.4 * maha_auroc - 0.3 * maha_fpr95 - penalty


def _run_pipeline(args: argparse.Namespace, bundle_dir: Path) -> None:
    manifest = json.loads((bundle_dir / "colab_manifest.json").read_text(encoding="utf-8"))
    rows = manifest["rows"]
    device, amp_ctx = get_device_and_amp()
    print(f"Running on device={device}, total_rows={len(rows)}, smoke={args.smoke}", flush=True)

    domain_idx = [i for i, r in enumerate(rows) if r["source"] in ("real_manifest", "replay_approach", "replay_sheet_fp", "real_raw_extra")]
    aihub_idx = [i for i, r in enumerate(rows) if str(r["source"]).startswith("aihub")]
    other_11_idx = [i for i, r in enumerate(rows) if r["in_other_11"]]
    nine_9_idx = [i for i, r in enumerate(rows) if r["in_nine_9"]]

    episodes = [r["episode"] for r in rows]
    subtypes = [r["subtype"] for r in rows]
    ep_5folds = make_group_folds(domain_idx, episodes, subtypes, n_folds=5, seed=42)
    loeo_folds = make_loeo_folds(domain_idx, episodes)

    y_mat = np.array([MAT_TO_IDX[r["material"]] for r in rows], dtype=np.int64)
    y_pos = np.array([POS_TO_IDX[r["posture"]] if r.get("posture") in POS_TO_IDX else -1 for r in rows], dtype=np.int64)

    if args.smoke:
        backbones = args.backbones or ["dinov2_vits14"]
        head_epochs = 2
        lp_epochs = 1
        ft_epochs = 1
        eval_folds = ep_5folds[:2]
        use_loeo = False
        batch_size = 32
    else:
        backbones = args.backbones or ["dinov2_vits14", "dinov2_vitb14", "siglip_base_224", "convnext_small"]
        head_epochs = 80
        lp_epochs = max(1, int(args.lp_epochs))
        ft_epochs = max(1, int(args.ft_epochs))
        eval_folds = ep_5folds
        use_loeo = True
        if int(getattr(args, "batch_size", 0)) > 0:
            batch_size = int(args.batch_size)
        elif device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            batch_size = 128 if vram_gb >= 20.0 else 64
        elif device.type == "mps":
            batch_size = 128
        else:
            batch_size = 32

    images_u8: Optional[torch.Tensor] = None
    if not args.smoke and len(rows) <= 8000:
        t_pre = time.perf_counter()
        images_u8 = preload_images_uint8(bundle_dir, rows)
        print(f"Preloaded {len(rows)} crops to uint8 RAM tensor {tuple(images_u8.shape)} in {time.perf_counter() - t_pre:.2f}s", flush=True)

    metrics_path = args.out_dir / "metrics_a100.json"
    existing_runs: Dict[str, Any] = {}
    if metrics_path.is_file():
        try:
            prev = json.loads(metrics_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("runs"), dict):
                existing_runs = dict(prev["runs"])
        except Exception:
            existing_runs = {}

    all_metrics: Dict[str, Any] = {
        "device": str(device),
        "smoke": args.smoke,
        "dataset_summary": manifest["summary"],
        "runs": existing_runs,
    }
    best_score = max((_run_score(v) for v in existing_runs.values()), default=-1.0)

    def _build_head_payload(artifact: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "backbone": artifact["backbone"],
            "backbone_source": _backbone_source_name(artifact["backbone"]),
            "mode": artifact["mode"],
            "in_dim": artifact["in_dim"],
            "hidden_dim": 256,
            "materials": MATERIALS,
            "postures": POSTURES,
            "input_size": 256,
            "pad_val": 114,
            "logit_norm_tau": float(args.logit_norm_tau),
            "ood_gate_mode": "mahalanobis",
            "ood_maha_threshold": float(artifact["ood_stats"].get("thr95_maha", artifact["ood_stats"].get("thr95_mahalanobis", 0.0))),
            "head_state_dict": artifact["head_state_dict"],
        }

    def _save_state(run_key: str, artifact: Optional[Dict[str, Any]] = None) -> None:
        nonlocal best_score
        metrics_path.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        if artifact is None:
            return
        # Always save per-run directory so local Mac M4 Pro Pareto gate can compare every candidate
        rdir = args.out_dir / "runs" / run_key
        rdir.mkdir(parents=True, exist_ok=True)
        run_head = _build_head_payload(artifact)
        if artifact.get("ft_delta"):
            torch.save(artifact["ft_delta"], rdir / "ft_delta.pt")
            run_head["ft_delta_file"] = "ft_delta.pt"
        torch.save(run_head, rdir / "head.pt")
        np.savez_compressed(rdir / "ood_stats.npz", **artifact["ood_stats"])

        score = _run_score(all_metrics["runs"][run_key])
        if score > best_score:
            best_score = score
            head_payload = _build_head_payload(artifact)
            ft_path = args.out_dir / "best_ft_delta.pt"
            if artifact.get("ft_delta"):
                torch.save(artifact["ft_delta"], ft_path)
                head_payload["ft_delta_file"] = "best_ft_delta.pt"
            elif ft_path.is_file():
                ft_path.unlink()
            torch.save(head_payload, args.out_dir / "best_head.pt")
            np.savez_compressed(args.out_dir / "ood_stats.npz", **artifact["ood_stats"])
            print(f"[CHECKPOINT] Updated best_head.pt ({run_key}, score={score:.4f})", flush=True)

    for bname in backbones:
        t_bb = time.perf_counter()
        print(f"=== Loading backbone {bname} ===", flush=True)
        bb_wrapper = load_backbone(bname, offline_ok=(args.smoke or not torch.cuda.is_available()))

        if "frozen" in args.modes:
            X, bb_lat_ms = extract_frozen_features(
                bundle_dir, rows, bb_wrapper, device, amp_ctx,
                batch_size=max(batch_size, 128), images_u8=images_u8,
            )
            oof_lm = np.zeros((len(rows), len(MATERIALS)), dtype=np.float32)
            oof_lp = np.zeros((len(rows), len(POSTURES)), dtype=np.float32)
            val_covered = []
            for fi, (tr, val) in enumerate(eval_folds):
                tr_aug = tr + aihub_idx
                lm, lp, _ = train_head_on_features(X[tr_aug], y_mat[tr_aug], y_pos[tr_aug], X[val], epochs=head_epochs, seed=42 + fi, device=device, logit_norm_tau=float(args.logit_norm_tau))
                oof_lm[val] = lm
                oof_lp[val] = lp
                val_covered.extend(val)

            loeo_summary = None
            if use_loeo:
                loeo_lm = np.zeros((len(rows), len(MATERIALS)), dtype=np.float32)
                loeo_lp = np.zeros((len(rows), len(POSTURES)), dtype=np.float32)
                for fi, (tr, val) in enumerate(loeo_folds):
                    tr_aug = tr + aihub_idx
                    lm, lp, _ = train_head_on_features(X[tr_aug], y_mat[tr_aug], y_pos[tr_aug], X[val], epochs=head_epochs, seed=100 + fi, device=device, logit_norm_tau=float(args.logit_norm_tau))
                    loeo_lm[val] = lm
                    loeo_lp[val] = lp
                loeo_summary = summarize_metrics(rows, loeo_lm, loeo_lp, domain_idx)
                oof_lm, oof_lp = loeo_lm, loeo_lp
                val_covered = domain_idx

            tr_full = domain_idx + aihub_idx
            ood_eval_idx = other_11_idx + nine_9_idx
            lm_ood, lp_ood, full_head = train_head_on_features(X[tr_full], y_mat[tr_full], y_pos[tr_full], X[ood_eval_idx], epochs=head_epochs, seed=42, device=device, logit_norm_tau=float(args.logit_norm_tau))
            oof_lm[ood_eval_idx] = lm_ood
            oof_lp[ood_eval_idx] = lp_ood

            ood_stats = fit_ood_stats(X[tr_full], y_mat[tr_full])
            id_bank_idx = [i for i in tr_full if rows[i]["material"] in ("paper", "vinyl", "plastic")]
            X_id_tr = X[id_bank_idx].astype(np.float64)
            ood_stats["id_latents_norm"] = (X_id_tr / np.maximum(np.linalg.norm(X_id_tr, axis=1, keepdims=True), 1e-8)).astype(np.float32)
            eval_mask_idx = sorted(set(val_covered) | set(other_11_idx))
            id_mask = np.array([rows[i]["material"] in ("paper", "vinyl", "plastic") and i in val_covered for i in eval_mask_idx], dtype=bool)
            other11_mask = np.array([rows[i]["in_other_11"] for i in eval_mask_idx], dtype=bool)
            sheet_fp_mask = np.array([rows[i]["subtype"] == "other_bg_fp" and i in val_covered for i in eval_mask_idx], dtype=bool)
            ood_eval = evaluate_ood_methods(oof_lm[eval_mask_idx], X[eval_mask_idx], ood_stats, id_mask, other11_mask, sheet_fp_mask)

            cv_sum = loeo_summary or summarize_metrics(rows, oof_lm, oof_lp, val_covered)
            ood_sum = summarize_metrics(rows, oof_lm, oof_lp, ood_eval_idx)

            run_key = f"{bname}__frozen"
            all_metrics["runs"][run_key] = {
                "backbone": bname,
                "mode": "frozen",
                "backbone_latency_ms_median": round(bb_lat_ms, 2),
                "cv": cv_sum,
                "ood_zero_shot": ood_sum,
                "ood_calibration": ood_eval,
                "elapsed_s": round(time.perf_counter() - t_bb, 1),
            }
            print(f"[{run_key}] lat={bb_lat_ms:.2f}ms | real33={cv_sum['real_33_material']} | lcs78={cv_sum['lying_cup_side_78_posture']} | other11={ood_sum['other_11_material']} | maha={ood_eval['mahalanobis']['id_vs_other11']}", flush=True)

            thr_map = {
                f"thr95_{k}": np.float32((v.get("id_vs_other11") or {}).get("thr95", 0.0))
                for k, v in ood_eval.items()
                if isinstance(v, dict) and "id_vs_other11" in v
            }
            thr_map["thr95_maha"] = thr_map.get("thr95_mahalanobis", np.float32(0.0))
            thr_map["thr95_energy"] = thr_map.get("thr95_energy_target", np.float32(0.0))
            if "rot8_mahalanobis_tools" in ood_eval:
                thr_map["thr95_maha_rot8"] = np.float32(ood_eval["rot8_mahalanobis_tools"].get("thr95", thr_map["thr95_maha"]))
                thr_map["thr98_maha_rot8"] = np.float32(ood_eval["rot8_mahalanobis_tools"].get("thr98", thr_map["thr95_maha"]))
            thr_map["thr95_knn"] = np.float32(0.0)
            thr_map["knn_k"] = np.int32(1)
            _save_state(
                run_key,
                {
                    "backbone": bname,
                    "mode": "frozen",
                    "in_dim": bb_wrapper.feat_dim,
                    "head_state_dict": full_head.state_dict(),
                    "ood_stats": {**ood_stats, **thr_map},
                },
            )

        for ft_mode in [m for m in args.modes if m in ("last2_ft", "lora_last2")]:
            t_ft = time.perf_counter()
            oof_lm = np.zeros((len(rows), len(MATERIALS)), dtype=np.float32)
            oof_lp = np.zeros((len(rows), len(POSTURES)), dtype=np.float32)
            oof_z = np.zeros((len(rows), bb_wrapper.feat_dim), dtype=np.float32)
            val_covered = []

            for fi, (tr, val) in enumerate(eval_folds):
                t_fold = time.perf_counter()
                tr_aug = tr + aihub_idx
                if args.smoke:
                    tr_aug = tr_aug[:64]
                lm, lp, zv, ft_f_bb, ft_f_head = train_end2end_fold(
                    bundle_dir, rows, tr_aug, val, bb_wrapper, ft_mode, device, amp_ctx,
                    epochs=ft_epochs, lp_epochs=lp_epochs, logit_norm_tau=float(args.logit_norm_tau),
                    batch_size=batch_size, seed=42 + fi, images_u8=images_u8,
                )
                oof_lm[val] = lm
                oof_lp[val] = lp
                oof_z[val] = zv
                val_covered.extend(val)
                del ft_f_bb, ft_f_head
                print(f"  [{bname}__{ft_mode}] fold {fi + 1}/{len(eval_folds)} done in {time.perf_counter() - t_fold:.1f}s (bs={batch_size})", flush=True)

            t_full = time.perf_counter()
            tr_full = (domain_idx + aihub_idx)[:64] if args.smoke else (domain_idx + aihub_idx)
            ood_eval_idx = other_11_idx + nine_9_idx
            lm_ood, lp_ood, z_ood, ft_bb, ft_head = train_end2end_fold(
                bundle_dir, rows, tr_full, ood_eval_idx, bb_wrapper, ft_mode, device, amp_ctx,
                epochs=ft_epochs, lp_epochs=lp_epochs, logit_norm_tau=float(args.logit_norm_tau),
                batch_size=batch_size, seed=42, images_u8=images_u8,
            )
            print(f"  [{bname}__{ft_mode}] full train done in {time.perf_counter() - t_full:.1f}s", flush=True)
            oof_lm[ood_eval_idx] = lm_ood
            oof_lp[ood_eval_idx] = lp_ood
            oof_z[ood_eval_idx] = z_ood

            id_fit_idx = [i for i in val_covered if rows[i]["material"] in ("paper", "vinyl", "plastic")]
            ood_stats = fit_ood_stats(oof_z[id_fit_idx], y_mat[id_fit_idx])
            z_id_bank = oof_z[id_fit_idx].astype(np.float64)
            ood_stats["id_latents_norm"] = (z_id_bank / np.maximum(np.linalg.norm(z_id_bank, axis=1, keepdims=True), 1e-8)).astype(np.float32)
            eval_mask_idx = sorted(set(val_covered) | set(other_11_idx))
            id_mask = np.array([rows[i]["material"] in ("paper", "vinyl", "plastic") and i in val_covered for i in eval_mask_idx], dtype=bool)
            other11_mask = np.array([rows[i]["in_other_11"] for i in eval_mask_idx], dtype=bool)
            sheet_fp_mask = np.array([rows[i]["subtype"] == "other_bg_fp" and i in val_covered for i in eval_mask_idx], dtype=bool)
            ood_eval = evaluate_ood_methods(oof_lm[eval_mask_idx], oof_z[eval_mask_idx], ood_stats, id_mask, other11_mask, sheet_fp_mask)
            tools_idx = [i for i in other_11_idx if rows[i]["material"] == "other"]
            paper11_idx = [i for i in other_11_idx if rows[i]["material"] != "other"]
            id_sc = score_ood(oof_lm[eval_mask_idx], oof_z[eval_mask_idx], ood_stats)
            tools_mask = np.array([i in set(tools_idx) for i in eval_mask_idx], dtype=bool)
            if tools_mask.any() and id_mask.any():
                ood_eval["mahalanobis"]["id_vs_tools"] = compute_auroc_fpr95(id_sc["mahalanobis"][id_mask], id_sc["mahalanobis"][tools_mask])
                ood_eval["energy_target"]["id_vs_tools"] = compute_auroc_fpr95(id_sc["energy_target"][id_mask], id_sc["energy_target"][tools_mask])

            if not args.smoke:
                r8_id = eval_rot8_scores(ft_bb, ft_head, bundle_dir, rows, id_fit_idx, ood_stats, device, amp_ctx, images_u8=images_u8, batch_size=batch_size)
                r8_tools = eval_rot8_scores(ft_bb, ft_head, bundle_dir, rows, tools_idx, ood_stats, device, amp_ctx, images_u8=images_u8, batch_size=batch_size)
                r8_paper = eval_rot8_scores(ft_bb, ft_head, bundle_dir, rows, paper11_idx, ood_stats, device, amp_ctx, images_u8=images_u8, batch_size=batch_size)
                if len(r8_id["mahalanobis"]) > 0 and len(r8_tools["mahalanobis"]) > 0:
                    ood_eval["rot8_mahalanobis_tools"] = compute_auroc_fpr95(r8_id["mahalanobis"], r8_tools["mahalanobis"])
                    thr98_maha = float(np.quantile(r8_id["mahalanobis"], 0.02))
                    ood_eval["rot8_mahalanobis_tools"]["thr98"] = round(thr98_maha, 5)
                    ood_eval["rot8_mahalanobis_tools"]["tools_block_at_thr98"] = round(float((r8_tools["mahalanobis"] < thr98_maha).mean()), 4)
                    if len(r8_paper["mahalanobis"]) > 0:
                        ood_eval["rot8_mahalanobis_tools"]["other11_paper_accept_at_thr98"] = round(float((r8_paper["mahalanobis"] >= thr98_maha).mean()), 4)
                if len(r8_id["energy_target"]) > 0 and len(r8_tools["energy_target"]) > 0:
                    ood_eval["rot8_energy_tools"] = compute_auroc_fpr95(r8_id["energy_target"], r8_tools["energy_target"])

            cv_sum = summarize_metrics(rows, oof_lm, oof_lp, val_covered)
            ood_sum = summarize_metrics(rows, oof_lm, oof_lp, ood_eval_idx)
            run_key = f"{bname}__{ft_mode}"
            all_metrics["runs"][run_key] = {
                "backbone": bname,
                "mode": ft_mode,
                "cv_5fold": cv_sum,
                "ood_zero_shot": ood_sum,
                "ood_calibration": ood_eval,
                "elapsed_s": round(time.perf_counter() - t_ft, 1),
            }
            print(f"[{run_key}] elapsed={time.perf_counter() - t_ft:.1f}s | real33={cv_sum['real_33_material']} | lcs78={cv_sum['lying_cup_side_78_posture']} | other11={ood_sum['other_11_material']} | maha={ood_eval['mahalanobis']['id_vs_other11']}", flush=True)

            trainable_names = {n for n, p in ft_bb.named_parameters() if p.requires_grad}
            ft_delta = {k: v.detach().cpu() for k, v in ft_bb.state_dict().items() if k in trainable_names}
            thr_map = {
                f"thr95_{k}": np.float32((v.get("id_vs_other11") or {}).get("thr95", 0.0))
                for k, v in ood_eval.items()
                if isinstance(v, dict) and "id_vs_other11" in v
            }
            thr_map["thr95_maha"] = thr_map.get("thr95_mahalanobis", np.float32(0.0))
            thr_map["thr95_energy"] = thr_map.get("thr95_energy_target", np.float32(0.0))
            if "rot8_mahalanobis_tools" in ood_eval:
                thr_map["thr95_maha_rot8"] = np.float32(ood_eval["rot8_mahalanobis_tools"].get("thr95", thr_map["thr95_maha"]))
                thr_map["thr98_maha_rot8"] = np.float32(ood_eval["rot8_mahalanobis_tools"].get("thr98", thr_map["thr95_maha"]))
            thr_map["thr95_knn"] = np.float32(0.0)
            thr_map["knn_k"] = np.int32(1)
            _save_state(
                run_key,
                {
                    "backbone": bname,
                    "mode": ft_mode,
                    "in_dim": bb_wrapper.feat_dim,
                    "head_state_dict": ft_head.cpu().state_dict(),
                    "ft_delta": ft_delta,
                    "ood_stats": {**ood_stats, **thr_map},
                },
            )
            del ft_bb, ft_head
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del bb_wrapper
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Finished run. Total recorded models={len(all_metrics['runs'])}, out_dir={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

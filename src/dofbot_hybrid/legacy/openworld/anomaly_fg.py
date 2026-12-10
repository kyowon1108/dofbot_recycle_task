"""AnomalyDINO (DINOv2 ViT-S/14 패치 코사인 거리) + Lab/에지 잔차 기반 제로샷 투명비닐/미지물체 전경 추출기."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[_k] = "1"

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

from ...perception.nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector

# 294 = 21*14, 504 = 36*14 (760x440 Virtual Nadir의 가로세로비 ~1.727 정합, 756 패치 ~41ms on M4 Pro MPS)
DINO_H = 294
DINO_W = 504
PATCH_ROWS = DINO_H // 14  # 21
PATCH_COLS = DINO_W // 14  # 36
VITS_CACHE_SOURCE = "models--Ruicheng--moge-2-vits-normal"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class NominalMatReferenceBank:
    """빈 작업판(+3색종이+고정 테이프) 기준선 모델."""

    median_nadir_bgr: np.ndarray  # (440, 760, 3) uint8
    patch_feats_norm: np.ndarray  # (21, 36, 384) float32, L2-normalized

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            median_nadir_bgr=self.median_nadir_bgr,
            patch_feats_norm=self.patch_feats_norm.astype(np.float16),
        )

    @classmethod
    def load(cls, path: Path) -> "NominalMatReferenceBank":
        data = np.load(path, allow_pickle=False)
        return cls(
            median_nadir_bgr=np.asarray(data["median_nadir_bgr"], dtype=np.uint8),
            patch_feats_norm=np.asarray(data["patch_feats_norm"], dtype=np.float32),
        )


def load_dinov2_vits14_patch_extractor(
    cache_root: Optional[Path] = None,
    device: Optional[str] = None,
) -> Tuple[torch.nn.Module, torch.device]:
    """로컬 캐시 MoGe-2 ViT-S/14 (`dynamic_img_size=True`, `img_size=518`)를 오프라인 로드."""
    cache_dir = cache_root or (Path.home() / ".cache" / "huggingface" / "hub" / VITS_CACHE_SOURCE)
    pts = sorted(p for p in cache_dir.rglob("model.pt") if not p.name.startswith("._")) if cache_dir.is_dir() else []
    if not pts:
        raise FileNotFoundError(f"로컬 MoGe-2 ViT-S/14 캐시가 없습니다: {cache_dir}")
    ckpt = torch.load(pts[0], map_location="cpu", weights_only=False)
    sd = {k.replace("encoder.backbone.", ""): v for k, v in ckpt["model"].items() if k.startswith("encoder.backbone.")}
    vit = timm.create_model(
        "vit_small_patch14_dinov2",
        pretrained=False,
        img_size=518,
        dynamic_img_size=True,
        init_values=1e-5,
        num_classes=0,
    )
    vit.load_state_dict(sd, strict=False)
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    return vit.to(dev).eval(), dev


def extract_nadir_patch_tokens(
    nadir_bgr: np.ndarray,
    vit: torch.nn.Module,
    device: torch.device,
) -> Tuple[np.ndarray, float]:
    """Virtual Nadir BGR -> L2 정규화된 (21, 36, 384) DINOv2 패치 토큰 & 소요 ms."""
    t0 = time.perf_counter()
    resized = cv2.resize(nadir_bgr, (DINO_W, DINO_H), interpolation=cv2.INTER_AREA)
    rgb = np.ascontiguousarray(resized[:, :, ::-1]).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - mean) / std
    with torch.inference_mode():
        toks = vit.forward_features(x)
        if device.type == "mps":
            torch.mps.synchronize()
        patch_toks = toks[0, 1:, :]
        patch_toks = F.normalize(patch_toks, dim=-1)
        arr = patch_toks.float().cpu().numpy().reshape(PATCH_ROWS, PATCH_COLS, -1)
    return arr, round((time.perf_counter() - t0) * 1000.0, 2)


def build_nominal_bank_from_nadir_frames(
    nadir_frames: Iterable[np.ndarray],
    vit: torch.nn.Module,
    device: torch.device,
    projector: Optional[VirtualNadirProjector] = None,
) -> NominalMatReferenceBank:
    """여러 프레임에서 어두운 매트(p20) + 색종이(median) 합성으로 유령 물체 없는 빈 작업판 기준선을 만든다."""
    stack = np.stack([f for f in nadir_frames], axis=0)
    # 검정 매트 영역은 30~40% 프레임에 밝은 물체가 걸쳐도 20분위수로 유령 잔상을 제거한다.
    dark_bg = np.percentile(stack, 20.0, axis=0).astype(np.uint8)
    if projector is not None:
        med_bg = np.median(stack, axis=0).astype(np.uint8)
        sheet_area = cv2.dilate(projector.sheet_union_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        # 색종이·체커보드 영역 외부는 어두운 배경 20분위 사용, 색종이 내부는 중앙값 유지
        median_bgr = np.where(sheet_area[..., None], med_bg, dark_bg)
    else:
        median_bgr = dark_bg
    patch_feats, _ = extract_nadir_patch_tokens(median_bgr, vit, device)
    return NominalMatReferenceBank(median_nadir_bgr=median_bgr, patch_feats_norm=patch_feats)


def compute_anomaly_maps(
    nadir_bgr: np.ndarray,
    ref_bank: NominalMatReferenceBank,
    vit: torch.nn.Module,
    device: torch.device,
    projector: VirtualNadirProjector,
) -> Dict[str, Any]:
    """AnomalyDINO 패치 코사인 거리 + 조명 정규화 Lab/에지 잔차 맵을 산출한다."""
    feats, dino_ms = extract_nadir_patch_tokens(nadir_bgr, vit, device)  # (21, 36, D)
    ref = ref_bank.patch_feats_norm  # (21, 36, D)

    # 3x3 공간 이웃과 최대 코사인 유사도를 비교해 1~2px 진동에 강건한 거리 맵 생성
    max_cos = np.full((PATCH_ROWS, PATCH_COLS), -1.0, dtype=np.float32)
    ref_pad = np.pad(ref, ((1, 1), (1, 1), (0, 0)), mode="edge")
    for dr in range(3):
        for dc in range(3):
            nb = ref_pad[dr : dr + PATCH_ROWS, dc : dc + PATCH_COLS, :]
            cos = np.sum(feats * nb, axis=-1)
            max_cos = np.maximum(max_cos, cos)
    dist_grid = np.clip(1.0 - max_cos, 0.0, 1.0)
    dino_dist_map = cv2.resize(dist_grid, (NADIR_W, NADIR_H), interpolation=cv2.INTER_LINEAR)

    # 패치 인접 코사인 경계 강도 (맞닿은 서로 다른 물체 분리 보조)
    b_h = 1.0 - np.sum(feats[:, :-1, :] * feats[:, 1:, :], axis=-1)
    b_v = 1.0 - np.sum(feats[:-1, :, :] * feats[1:, :, :], axis=-1)
    b_grid = np.zeros((PATCH_ROWS, PATCH_COLS), dtype=np.float32)
    b_grid[:, :-1] = np.maximum(b_grid[:, :-1], b_h)
    b_grid[:-1, :] = np.maximum(b_grid[:-1, :], b_v)
    dino_boundary_map = cv2.resize(b_grid, (NADIR_W, NADIR_H), interpolation=cv2.INTER_LINEAR)

    # 조명 정규화 Lab ΔE + Scharr 에지 잔차 (투명 비닐 외곽선/주름 포착)
    t_lab = time.perf_counter()
    clean_mask = projector.work_mask & (~projector.sheet_union_mask) & (dino_dist_map < 0.14)
    if int(clean_mask.sum()) < 200:
        clean_mask = projector.work_mask
    cur_f = nadir_bgr.astype(np.float32)
    ref_f = ref_bank.median_nadir_bgr.astype(np.float32)
    cur_mean = cur_f[clean_mask].mean(axis=0)
    ref_mean = ref_f[clean_mask].mean(axis=0)
    gain = np.clip(ref_mean / np.maximum(cur_mean, 5.0), 0.75, 1.35)
    cur_norm_bgr = np.clip(cur_f * gain.reshape(1, 1, 3), 0.0, 255.0).astype(np.uint8)

    lab_cur = cv2.cvtColor(cur_norm_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_ref = cv2.cvtColor(ref_bank.median_nadir_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dlab = lab_cur - lab_ref
    # 밝기 변화 억제를 위해 L* 가중치를 0.55로 낮추고 색도(a, b)와 혼합
    lab_delta_map = np.sqrt((0.55 * dlab[..., 0]) ** 2 + dlab[..., 1] ** 2 + dlab[..., 2] ** 2)
    lab_delta_map = cv2.GaussianBlur(lab_delta_map, (5, 5), 0.0)

    g_cur = cv2.cvtColor(cur_norm_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_ref = cv2.cvtColor(ref_bank.median_nadir_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx_c = cv2.Sobel(g_cur, cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(g_cur, cv2.CV_32F, 0, 1, ksize=3)
    gx_r = cv2.Sobel(g_ref, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(g_ref, cv2.CV_32F, 0, 1, ksize=3)
    edge_res_map = np.maximum(0.0, np.hypot(gx_c, gy_c) - 1.1 * np.hypot(gx_r, gy_r))
    edge_res_map = cv2.GaussianBlur(edge_res_map, (7, 7), 0.0)
    lab_ms = round((time.perf_counter() - t_lab) * 1000.0, 2)

    return {
        "dino_dist_map": dino_dist_map,
        "dino_boundary_map": dino_boundary_map,
        "lab_delta_map": lab_delta_map,
        "edge_res_map": edge_res_map,
        "dino_ms": dino_ms,
        "lab_ms": lab_ms,
    }


def compute_self_calibrated_anomaly_maps(
    nadir_bgr: np.ndarray,
    vit: torch.nn.Module,
    device: torch.device,
    projector: VirtualNadirProjector,
    *,
    exclude_mask: Optional[np.ndarray] = None,
    topk: int = 3,
) -> Dict[str, Any]:
    """현재 프레임의 빈 작업판 영역만으로 조명·색온도를 자동 보정하는 제로-레퍼런스 이상치 맵."""
    feats, dino_ms = extract_nadir_patch_tokens(nadir_bgr, vit, device)  # (21, 36, D)

    t_lab = time.perf_counter()
    sheet_dil = cv2.dilate(projector.sheet_union_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    clean_mat = projector.work_mask & (~sheet_dil)
    if exclude_mask is not None:
        clean_mat = clean_mat & (~exclude_mask.astype(bool))
    if int(clean_mat.sum()) < 800:
        clean_mat = projector.work_mask & (~sheet_dil)

    # 1. 패치 그리드에서 현재 프레임 순수 매트 토큰 수집
    clean_grid = cv2.resize(clean_mat.astype(np.float32), (PATCH_COLS, PATCH_ROWS), interpolation=cv2.INTER_AREA)
    flat_feats = feats.reshape(-1, feats.shape[-1])  # (756, D)
    mat_idx = np.where(clean_grid.ravel() >= 0.80)[0]
    if len(mat_idx) < 16:
        mat_idx = np.where(clean_grid.ravel() >= 0.50)[0]
    if len(mat_idx) < 6:
        # 작업 영역 가장자리 어두운 매트 패치 폴백
        work_grid = cv2.resize(projector.work_mask.astype(np.float32), (PATCH_COLS, PATCH_ROWS), interpolation=cv2.INTER_AREA)
        mat_idx = np.where(work_grid.ravel() >= 0.50)[0]

    mat_tokens = flat_feats[mat_idx]  # (M, D)
    # 빈 매트가 clean_mat의 80%+ 를 차지하므로 초기 중심에서 가장 먼 15% 이상치 패치(미탐 비닐 등)를 제거해 자기일치(self-masking)를 막는다.
    t_flat = torch.from_numpy(np.ascontiguousarray(flat_feats, dtype=np.float32))
    t_mat = torch.from_numpy(np.ascontiguousarray(mat_tokens, dtype=np.float32))
    if t_mat.shape[0] >= 12:
        proto0 = F.normalize(t_mat.mean(dim=0, keepdim=True), dim=-1)
        cos0 = (t_mat @ proto0.T).squeeze(-1)
        thr_in = torch.quantile(cos0, 0.15)
        inliers = t_mat[cos0 >= thr_in]
        if inliers.shape[0] >= 4:
            t_mat = inliers
    sim = (t_flat @ t_mat.T).numpy()  # (756, M_clean)
    k = max(1, min(int(topk), sim.shape[1]))
    if k == 1:
        topk_mean = sim.max(axis=1)
    else:
        part = np.partition(sim, -k, axis=1)[:, -k:]
        topk_mean = part.mean(axis=1)
    self_dino_grid = np.clip(1.0 - topk_mean.reshape(PATCH_ROWS, PATCH_COLS), 0.0, 1.0).astype(np.float32)
    self_dino_dist_map = cv2.resize(self_dino_grid, (NADIR_W, NADIR_H), interpolation=cv2.INTER_LINEAR)

    # 패치 인접 코사인 경계 강도 (맞닿은 물체 분리 보조)
    b_h = 1.0 - np.sum(feats[:, :-1, :] * feats[:, 1:, :], axis=-1)
    b_v = 1.0 - np.sum(feats[:-1, :, :] * feats[1:, :, :], axis=-1)
    b_grid = np.zeros((PATCH_ROWS, PATCH_COLS), dtype=np.float32)
    b_grid[:, :-1] = np.maximum(b_grid[:, :-1], b_h)
    b_grid[:-1, :] = np.maximum(b_grid[:-1, :], b_v)
    dino_boundary_map = cv2.resize(b_grid, (NADIR_W, NADIR_H), interpolation=cv2.INTER_LINEAR)

    # 2. 현재 프레임 빈 매트의 Lab 중앙값 기준 픽셀 색도/밝기 차분 (외부 기준사진 불필요)
    lab_cur = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mat_lab = lab_cur[clean_mat]
    l_med = float(np.median(mat_lab[:, 0]))
    a_med = float(np.median(mat_lab[:, 1]))
    b_med = float(np.median(mat_lab[:, 2]))
    dl = 0.50 * (lab_cur[..., 0] - l_med)
    da = lab_cur[..., 1] - a_med
    db = lab_cur[..., 2] - b_med
    self_lab_delta_map = cv2.GaussianBlur(np.sqrt(dl * dl + da * da + db * db).astype(np.float32), (5, 5), 0.0)

    # 3. 현재 프레임 순수 에지 강도 (조명 저주파 비네팅 무관, 투명 비닐 주름·윤곽 포착)
    g_cur = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g_cur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_cur, cv2.CV_32F, 0, 1, ksize=3)
    local_edge_map = cv2.GaussianBlur(np.hypot(gx, gy).astype(np.float32), (5, 5), 0.0)
    lab_ms = round((time.perf_counter() - t_lab) * 1000.0, 2)

    return {
        "self_dino_dist_map": self_dino_dist_map,
        "dino_boundary_map": dino_boundary_map,
        "self_lab_delta_map": self_lab_delta_map,
        "local_edge_map": local_edge_map,
        "lab_l_map": lab_cur[..., 0],
        "mat_l_median": l_med,
        "patch_feats": feats,  # (21, 36, D) L2 정규화 DINOv2 패치 토큰(맞닿은 이종 물체 분할 판정용)
        "dino_ms": dino_ms,
        "lab_ms": lab_ms,
    }

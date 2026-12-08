#!/usr/bin/env python3
"""Benchmark monocular depth models (Apple DepthPro / MoGe-2) for DOFBOT object height estimation.

Evaluates:
1. Full rectified pinhole frame (1296x972, balance=0.3, FoV=111.0 deg)
2. Central workspace crop (580x540 on balance=0.0, FoV=61.3 deg)
3. Three z=0 mat-plane anchoring strategies:
   - Pure scale: Z_cal = scale * Z_pred
   - 1D affine (Huber/RANSAC): Z_cal = a * Z_pred + b (demonstrates tilt-confounded attenuation)
   - Scale + 2D spatial mat-plane subtraction: removes 1-2 deg tilt drift without shrinking vertical relief
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from dofbot_hybrid.config import PACKAGE_ROOT
from dofbot_hybrid.live_detector import LiveRibbonDetector

DEFAULT_IMAGE_PATH = PACKAGE_ROOT / "experiments" / "20261207_depth_bench" / "live_ribbon_4objs.jpg"
DEFAULT_OUT_DIR = PACKAGE_ROOT / "experiments" / "20261207_depth_bench"
# Central crop covering the entire r<=23cm workspace arc & objects on balance=0.0 (1296x972)
WORKSPACE_CROP_XYXY = (340, 180, 920, 720)


@dataclass
class RectifiedGeometry:
    image_bgr: np.ndarray
    image_rgb: np.ndarray
    k_orig: np.ndarray
    d_orig: np.ndarray
    k_rect: np.ndarray
    r_mat: np.ndarray
    c_rob: np.ndarray
    d_rob_z: np.ndarray
    x_rob_z0: np.ndarray
    y_rob_z0: np.ndarray
    z_gt_cm: np.ndarray
    fov_x_deg: float
    fov_y_deg: float
    balance: float


@dataclass
class ObjectHeightResult:
    track_id: int
    material: str
    posture: str
    confidence: float
    x_cm: float
    y_cm: float
    width_cm: float
    length_cm: float
    height_geom_cm: float
    mask_px_count: int
    eroded_px_count: int
    z_pred_p50_cm: float
    height_scale_p90_cm: float
    height_affine1d_p90_cm: float
    height_plane2d_p50_cm: float
    height_plane2d_p90_cm: float
    height_plane2d_p95_cm: float
    height_local_ring_p90_cm: float
    vinyl_collapsed: bool
    height_fused_cm: float


def rectify_fisheye_and_rays(
    frame_bgr: np.ndarray,
    k_orig: np.ndarray,
    d_orig: np.ndarray,
    r_mat: np.ndarray,
    c_rob: np.ndarray,
    balance: float = 0.3,
) -> RectifiedGeometry:
    h, w = frame_bgr.shape[:2]
    k_rect = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        k_orig, d_orig, (w, h), np.eye(3), balance=balance, new_size=(w, h)
    )
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        k_orig, d_orig, np.eye(3), k_rect, (w, h), cv2.CV_32FC1
    )
    rect_bgr = cv2.remap(frame_bgr, map1, map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rect_rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB)

    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    fx, fy = float(k_rect[0, 0]), float(k_rect[1, 1])
    cx, cy = float(k_rect[0, 2]), float(k_rect[1, 2])
    r_cam = np.stack([(u_grid - cx) / fx, (v_grid - cy) / fy, np.ones_like(u_grid)], axis=-1)
    d_rob = np.einsum("ij,hwj->hwi", r_mat.T, r_cam)
    d_rob_z = d_rob[..., 2]
    z_gt_cm = np.where(d_rob_z < -1e-4, -float(c_rob[2]) / d_rob_z, np.nan)
    x_rob_z0 = float(c_rob[0]) + z_gt_cm * d_rob[..., 0]
    y_rob_z0 = float(c_rob[1]) + z_gt_cm * d_rob[..., 1]

    fov_x_deg = math.degrees(2.0 * math.atan(w / (2.0 * fx)))
    fov_y_deg = math.degrees(2.0 * math.atan(h / (2.0 * fy)))

    return RectifiedGeometry(
        image_bgr=rect_bgr,
        image_rgb=rect_rgb,
        k_orig=k_orig,
        d_orig=d_orig,
        k_rect=k_rect,
        r_mat=r_mat,
        c_rob=c_rob,
        d_rob_z=d_rob_z,
        x_rob_z0=x_rob_z0,
        y_rob_z0=y_rob_z0,
        z_gt_cm=z_gt_cm,
        fov_x_deg=fov_x_deg,
        fov_y_deg=fov_y_deg,
        balance=balance,
    )


def map_fisheye_polygon_to_rect(
    poly_px: np.ndarray, k_orig: np.ndarray, d_orig: np.ndarray, k_rect: np.ndarray
) -> np.ndarray:
    pts = np.asarray(poly_px, dtype=np.float64).reshape(-1, 1, 2)
    und = cv2.fisheye.undistortPoints(pts, k_orig, d_orig, R=np.eye(3), P=k_rect)
    return und.reshape(-1, 2)


def build_mat_and_object_masks(
    geom: RectifiedGeometry,
    det: LiveRibbonDetector,
    rect_polys: Dict[int, np.ndarray],
    dilate_obj_px: int = 12,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]:
    h, w = geom.image_bgr.shape[:2]
    dist_arc = np.hypot(geom.x_rob_z0 - det.arc_center[0], geom.y_rob_z0 - det.arc_center[1])
    valid_remap = np.any(geom.image_bgr > 0, axis=2) & np.isfinite(geom.z_gt_cm)
    in_arc = valid_remap & (dist_arc <= det.arc_radius_cm) & (geom.y_rob_z0 >= 5.0)

    obj_union = np.zeros((h, w), dtype=np.uint8)
    obj_masks: Dict[int, np.ndarray] = {}
    for tid, poly in rect_polys.items():
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        obj_masks[tid] = m > 0
        obj_union = np.maximum(obj_union, m)

    k_size = 2 * dilate_obj_px + 1
    kernel_obj = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    obj_dilated = cv2.dilate(obj_union, kernel_obj) > 0

    sheet_mask = np.zeros((h, w), dtype=np.uint8)
    for info in det.sheets.values():
        bx, by = float(info["center_cm"][0]), float(info["center_cm"][1])
        bw, bh = float(info["size_cm"][0]), float(info["size_cm"][1])
        hw, hh = bw / 2.0, bh / 2.0
        yaw = math.radians(float(info.get("yaw_deg", 0.0)))
        ca, sa = math.cos(yaw), math.sin(yaw)
        local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        rob = (local @ rot.T) + np.array([bx, by], dtype=np.float64)
        fish_px = det.robot_to_pixel(rob)
        rect_px = map_fisheye_polygon_to_rect(fish_px, geom.k_orig, geom.d_orig, geom.k_rect)
        cv2.fillPoly(sheet_mask, [np.round(rect_px).astype(np.int32)], 1)
    kernel_sheet = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    sheet_dilated = cv2.dilate(sheet_mask, kernel_sheet) > 0

    m_mat_arc = in_arc & (~obj_dilated) & (~sheet_dilated)
    arm_zone = (np.abs(geom.x_rob_z0) <= 10.5) & (geom.y_rob_z0 <= 12.2)
    m_mat_clean = m_mat_arc & (~arm_zone)
    return m_mat_arc, m_mat_clean, obj_masks


def fit_robust_1d_affine(x: np.ndarray, y: np.ndarray, n_iters: int = 12, delta: float = 0.5) -> Tuple[float, float]:
    valid = np.isfinite(x) & np.isfinite(y) & (x > 1.0)
    xv, yv = x[valid], y[valid]
    step = max(1, len(xv) // 8000)
    xs, ys = xv[::step], yv[::step]

    a0 = float(np.median(ys / xs))
    b0 = float(np.median(ys - a0 * xs))
    best_a, best_b = a0, b0
    best_loss = float(np.median(np.abs(ys - (a0 * xs + b0))))

    rng = np.random.default_rng(42)
    n_pts = len(xs)
    for _ in range(200):
        i, j = rng.integers(0, n_pts, size=2)
        if abs(xs[j] - xs[i]) < 0.2:
            continue
        a_cand = float((ys[j] - ys[i]) / (xs[j] - xs[i]))
        if not (0.05 <= a_cand <= 100.0):
            continue
        b_cand = float(ys[i] - a_cand * xs[i])
        loss = float(np.median(np.abs(ys - (a_cand * xs + b_cand))))
        if loss < best_loss:
            best_loss = loss
            best_a, best_b = a_cand, b_cand

    a, b = best_a, best_b
    for _ in range(n_iters):
        res = ys - (a * xs + b)
        abs_res = np.abs(res)
        w = np.where(abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1e-6))
        sw = w.sum()
        xm, ym = float((w * xs).sum() / sw), float((w * ys).sum() / sw)
        dx = xs - xm
        denom = float((w * dx * dx).sum())
        if denom > 1e-8:
            a = float((w * dx * (ys - ym)).sum() / denom)
            b = ym - a * xm
    return a, b


def fit_robust_2d_plane(
    x_rob: np.ndarray, y_rob: np.ndarray, z_val: np.ndarray, n_iters: int = 8, delta: float = 0.4
) -> Tuple[float, float, float]:
    """Fit z ≈ c0 + c1*x_rob + c2*y_rob on mat pixels using IRLS Huber."""
    A = np.column_stack([np.ones_like(x_rob), x_rob, y_rob])
    coef, *_ = np.linalg.lstsq(A, z_val, rcond=None)
    for _ in range(n_iters):
        res = z_val - np.sum(A * coef[None, :], axis=1)
        abs_res = np.abs(res)
        w = np.where(abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1e-6))
        sw = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A * sw, z_val * sw[:, 0], rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2])


def calibrate_and_measure(
    name: str,
    z_pred_cm: np.ndarray,
    geom: RectifiedGeometry,
    batch,
    rect_polys: Dict[int, np.ndarray],
    m_mat_arc: np.ndarray,
    m_mat_clean: np.ndarray,
    obj_masks: Dict[int, np.ndarray],
    erode_px: int = 3,
) -> Dict[str, Any]:
    z_gt = geom.z_gt_cm
    valid_arc = m_mat_arc & np.isfinite(z_pred_cm) & (z_pred_cm > 1.0)
    valid_clean = m_mat_clean & np.isfinite(z_pred_cm) & (z_pred_cm > 1.0)

    # 1. Pure scale anchoring
    scale = float(np.median(z_gt[valid_clean] / z_pred_cm[valid_clean]))
    z_scale_cm = scale * z_pred_cm
    z_rob_scale = float(geom.c_rob[2]) + z_scale_cm * geom.d_rob_z
    h_map_scale = z_rob_scale - float(np.median(z_rob_scale[valid_clean]))

    # 2. 1D affine (Huber/RANSAC) on M_mat_arc (kept for diagnostic comparison)
    a, b = fit_robust_1d_affine(z_pred_cm[valid_arc], z_gt[valid_arc], delta=0.5)
    z_affine_cm = a * z_pred_cm + b
    z_rob_affine = float(geom.c_rob[2]) + z_affine_cm * geom.d_rob_z
    h_map_affine = z_rob_affine - float(np.median(z_rob_affine[valid_arc]))

    # 3. Scale + 2D spatial mat-plane subtraction (removes depth tilt without shrinking relief)
    c0, c1, c2 = fit_robust_2d_plane(
        geom.x_rob_z0[valid_clean], geom.y_rob_z0[valid_clean], z_rob_scale[valid_clean]
    )
    plane_z = c0 + c1 * geom.x_rob_z0 + c2 * geom.y_rob_z0
    h_map_plane2d = z_rob_scale - plane_z

    res_scale = np.abs(h_map_scale[valid_clean])
    res_aff = np.abs(h_map_affine[valid_clean])
    res_p2d = np.abs(h_map_plane2d[valid_clean])

    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    k_ring_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    k_ring_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))

    obj_results: List[ObjectHeightResult] = []
    for obj in batch.objects:
        tid = obj.track_id
        raw_mask = obj_masks[tid]
        eroded = cv2.erode(raw_mask.astype(np.uint8), k_erode) > 0
        if int(eroded.sum()) < 20:
            eroded = raw_mask
        eroded = eroded & np.isfinite(z_pred_cm)

        ring = (
            (cv2.dilate(raw_mask.astype(np.uint8), k_ring_out) > 0)
            & (cv2.dilate(raw_mask.astype(np.uint8), k_ring_in) == 0)
            & valid_clean
        )
        ring_med = float(np.median(z_rob_scale[ring])) if int(ring.sum()) >= 50 else 0.0

        h_scale_p90 = float(np.percentile(h_map_scale[eroded], 90))
        h_aff_p90 = float(np.percentile(h_map_affine[eroded], 90))
        h_p2d_p50 = float(np.percentile(h_map_plane2d[eroded], 50))
        h_p2d_p90 = float(np.percentile(h_map_plane2d[eroded], 90))
        h_p2d_p95 = float(np.percentile(h_map_plane2d[eroded], 95))
        h_loc_p90 = float(np.percentile(z_rob_scale[eroded], 90)) - ring_med

        collapsed = (obj.material == "vinyl") and (h_p2d_p90 < 0.8 or (h_p2d_p90 - h_p2d_p50) > 4.0)
        if collapsed:
            fused = float(obj.height_cm)
        elif obj.material == "vinyl":
            fused = max(float(obj.height_cm), h_p2d_p90)
        else:
            fused = h_p2d_p90

        obj_results.append(
            ObjectHeightResult(
                track_id=tid,
                material=obj.material,
                posture=obj.posture,
                confidence=obj.confidence,
                x_cm=obj.x_cm,
                y_cm=obj.y_cm,
                width_cm=obj.width_cm,
                length_cm=obj.length_cm,
                height_geom_cm=obj.height_cm,
                mask_px_count=int(raw_mask.sum()),
                eroded_px_count=int(eroded.sum()),
                z_pred_p50_cm=round(float(np.median(z_pred_cm[eroded])), 2),
                height_scale_p90_cm=round(h_scale_p90, 2),
                height_affine1d_p90_cm=round(h_aff_p90, 2),
                height_plane2d_p50_cm=round(h_p2d_p50, 2),
                height_plane2d_p90_cm=round(h_p2d_p90, 2),
                height_plane2d_p95_cm=round(h_p2d_p95, 2),
                height_local_ring_p90_cm=round(h_loc_p90, 2),
                vinyl_collapsed=collapsed,
                height_fused_cm=round(fused, 2),
            )
        )

    return {
        "model": name,
        "scale_only": round(scale, 5),
        "affine1d_a": round(a, 5),
        "affine1d_b_cm": round(b, 3),
        "plane2d_coef": [round(c0, 4), round(c1, 4), round(c2, 4)],
        "mat_clean_px": int(valid_clean.sum()),
        "mat_scale_mae_cm": round(float(np.mean(res_scale)), 3),
        "mat_affine1d_mae_cm": round(float(np.mean(res_aff)), 3),
        "mat_plane2d_mae_cm": round(float(np.mean(res_p2d)), 3),
        "mat_plane2d_rmse_cm": round(float(np.sqrt(np.mean(res_p2d**2))), 3),
        "mat_plane2d_p95_cm": round(float(np.percentile(res_p2d, 95)), 3),
        "objects": [asdict(o) for o in obj_results],
        "_h_map_plane2d": h_map_plane2d,
        "_h_map_affine1d": h_map_affine,
    }


def run_depthpro(
    geom: RectifiedGeometry,
    dtype_str: str = "float16",
    crop_xyxy: Optional[Tuple[int, int, int, int]] = None,
    runs: int = 3,
) -> Dict[str, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from transformers import DepthProForDepthEstimation, DepthProImageProcessor

    dtype = torch.float16 if dtype_str == "float16" else torch.float32
    t0 = time.perf_counter()
    processor = DepthProImageProcessor.from_pretrained("apple/DepthPro-hf")
    model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf", dtype=dtype).to("mps")
    model.eval()
    torch.mps.synchronize()
    cold_load_s = time.perf_counter() - t0

    h_full, w_full = geom.image_rgb.shape[:2]
    if crop_xyxy is not None:
        x0, y0, x1, y1 = crop_xyxy
        rgb_in = geom.image_rgb[y0:y1, x0:x1]
    else:
        x0, y0, x1, y1 = 0, 0, w_full, h_full
        rgb_in = geom.image_rgb

    inputs = processor(images=Image.fromarray(rgb_in), return_tensors="pt").to("mps")
    if dtype == torch.float16:
        inputs["pixel_values"] = inputs["pixel_values"].half()

    with torch.no_grad():
        out = model(**inputs)
    torch.mps.synchronize()

    lats_ms: List[float] = []
    for _ in range(runs):
        ta = time.perf_counter()
        with torch.no_grad():
            out = model(**inputs)
        torch.mps.synchronize()
        lats_ms.append((time.perf_counter() - ta) * 1000.0)

    pp = processor.post_process_depth_estimation(
        out, target_sizes=[(y1 - y0, x1 - x0)]
    )[0]
    depth_m = pp["predicted_depth"].detach().float().cpu().numpy()
    fov_pred = float(pp["field_of_view"].item()) if pp.get("field_of_view") is not None else float("nan")

    z_pred_cm = np.full((h_full, w_full), np.nan, dtype=np.float64)
    z_pred_cm[y0:y1, x0:x1] = depth_m * 100.0

    finite_vals = z_pred_cm[np.isfinite(z_pred_cm)]
    del model, out, pp
    torch.mps.empty_cache()

    return {
        "cold_load_s": round(cold_load_s, 3),
        "lats_ms": [round(x, 1) for x in lats_ms],
        "median_ms": round(float(np.median(lats_ms)), 1),
        "dtype": dtype_str,
        "input_hw": [y1 - y0, x1 - x0],
        "fov_pred_deg": round(fov_pred, 2),
        "has_nan_in_roi": bool(np.isnan(depth_m).any()),
        "has_inf_in_roi": bool(np.isinf(depth_m).any()),
        "roi_min_cm": round(float(finite_vals.min()), 2),
        "roi_max_cm": round(float(finite_vals.max()), 2),
        "z_pred_cm": z_pred_cm,
    }


def run_moge2(
    geom: RectifiedGeometry,
    model_id: str,
    crop_xyxy: Optional[Tuple[int, int, int, int]] = None,
    use_known_fov: bool = True,
    resolution_level: int = 9,
    runs: int = 3,
) -> Dict[str, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from moge.model.v2 import MoGeModel

    t0 = time.perf_counter()
    model = MoGeModel.from_pretrained(model_id).to("mps")
    model.eval()
    torch.mps.synchronize()
    cold_load_s = time.perf_counter() - t0

    h_full, w_full = geom.image_rgb.shape[:2]
    if crop_xyxy is not None:
        x0, y0, x1, y1 = crop_xyxy
        rgb_in = geom.image_rgb[y0:y1, x0:x1]
        fov_true = math.degrees(2.0 * math.atan((x1 - x0) / (2.0 * float(geom.k_rect[0, 0]))))
    else:
        x0, y0, x1, y1 = 0, 0, w_full, h_full
        rgb_in = geom.image_rgb
        fov_true = geom.fov_x_deg

    inp = torch.tensor(rgb_in / 255.0, dtype=torch.float32, device="mps").permute(2, 0, 1)
    fov_arg = fov_true if use_known_fov else None

    _ = model.infer(inp, resolution_level=resolution_level, fov_x=fov_arg, use_fp16=False)
    torch.mps.synchronize()

    lats_ms: List[float] = []
    out = None
    for _ in range(runs):
        ta = time.perf_counter()
        out = model.infer(inp, resolution_level=resolution_level, fov_x=fov_arg, use_fp16=False)
        torch.mps.synchronize()
        lats_ms.append((time.perf_counter() - ta) * 1000.0)

    depth_m = out["depth"].detach().float().cpu().numpy()
    intr_pred = out["intrinsics"].detach().float().cpu().numpy()
    fov_used = math.degrees(2.0 * math.atan(1.0 / (2.0 * float(intr_pred[0, 0]))))

    z_pred_cm = np.full((h_full, w_full), np.nan, dtype=np.float64)
    z_pred_cm[y0:y1, x0:x1] = np.where(np.isfinite(depth_m), depth_m * 100.0, np.nan)

    del model, out
    torch.mps.empty_cache()

    return {
        "cold_load_s": round(cold_load_s, 3),
        "lats_ms": [round(x, 1) for x in lats_ms],
        "median_ms": round(float(np.median(lats_ms)), 1),
        "dtype": "float32",
        "input_hw": [y1 - y0, x1 - x0],
        "resolution_level": resolution_level,
        "fov_used_deg": round(fov_used, 2),
        "z_pred_cm": z_pred_cm,
    }


def _draw_rgb_panel(ax, geom: RectifiedGeometry, det: LiveRibbonDetector, rect_polys, m_mat_clean, calib_res):
    from matplotlib.patches import Polygon

    h, w = geom.image_rgb.shape[:2]
    ax.imshow(geom.image_rgb)
    mat_overlay = np.zeros((h, w, 4), dtype=np.float32)
    mat_overlay[m_mat_clean] = [0.1, 0.9, 0.4, 0.14]
    ax.imshow(mat_overlay)

    thetas = np.linspace(0.0, math.pi, 80)
    arc_rob = np.array(
        [[det.arc_center[0] + det.arc_radius_cm * math.cos(t), det.arc_center[1] + det.arc_radius_cm * math.sin(t)] for t in thetas]
    )
    arc_rect = map_fisheye_polygon_to_rect(det.robot_to_pixel(arc_rob), geom.k_orig, geom.d_orig, geom.k_rect)
    ax.plot(arc_rect[:, 0], arc_rect[:, 1], color="#ffbe3c", linewidth=2.0)

    colors = {"paper": "#3b82f6", "vinyl": "#22c55e", "plastic": "#f97316"}
    for mat, info in det.sheets.items():
        bx, by = float(info["center_cm"][0]), float(info["center_cm"][1])
        bw, bh = float(info["size_cm"][0]), float(info["size_cm"][1])
        hw, hh = bw / 2.0, bh / 2.0
        yaw = math.radians(float(info.get("yaw_deg", 0.0)))
        ca, sa = math.cos(yaw), math.sin(yaw)
        local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        rob = (local @ rot.T) + np.array([bx, by], dtype=np.float64)
        s_rect = map_fisheye_polygon_to_rect(det.robot_to_pixel(rob), geom.k_orig, geom.d_orig, geom.k_rect)
        ax.add_patch(Polygon(s_rect, closed=True, fill=False, edgecolor=colors[mat], linewidth=1.6, linestyle="--"))

    # Non-overlapping callout offsets per track_id
    offsets = {1: (125, 10), 2: (-125, -15), 3: (90, 68), 4: (-5, -82)}
    for obj in calib_res["objects"]:
        tid = obj["track_id"]
        poly = rect_polys[tid]
        col = colors.get(obj["material"], "#ffffff")
        ax.add_patch(Polygon(poly, closed=True, fill=False, edgecolor=col, linewidth=2.2))
        cx_px, cy_px = float(poly[:, 0].mean()), float(poly[:, 1].mean())
        dx, dy = offsets.get(tid, (0, -50))
        tag = f"#{tid} {obj['material']}({obj['posture']})\nGeom={obj['height_geom_cm']:.1f} | Depth={obj['height_plane2d_p90_cm']:.1f}cm"
        ax.annotate(
            tag,
            xy=(cx_px, cy_px),
            xytext=(cx_px + dx, cy_px + dy),
            color="white",
            fontsize=8.2,
            fontweight="bold",
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=1.4),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.78, edgecolor=col),
        )
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")


def _draw_heatmap_panel(ax, fig, h_map: np.ndarray, rect_polys, calib_res, title: str, crop_xyxy=None):
    from matplotlib.patches import Polygon, Rectangle

    hm_vis = np.clip(np.nan_to_num(h_map, nan=-1.0), -1.0, 8.0)
    im_hm = ax.imshow(hm_vis, cmap="turbo", vmin=-1.0, vmax=8.0)
    h, w = h_map.shape
    if crop_xyxy is not None:
        x0, y0, x1, y1 = crop_xyxy
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white", linewidth=1.3, linestyle=":"))
        ax.set_xlim(x0 - 30, x1 + 30)
        ax.set_ylim(y1 + 30, y0 - 30)
    else:
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)

    for obj in calib_res["objects"]:
        tid = obj["track_id"]
        poly = rect_polys[tid]
        ax.add_patch(Polygon(poly, closed=True, fill=False, edgecolor="white", linewidth=1.6))
        ax.text(
            float(poly[:, 0].mean()),
            float(poly[:, 1].mean()),
            f"#{tid}: {obj['height_plane2d_p90_cm']:.1f}cm",
            color="white",
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.6),
        )
    cbar = fig.colorbar(im_hm, ax=ax, fraction=0.046, pad=0.025)
    cbar.set_label("z_rob (cm)", fontsize=8.5)
    ax.set_title(title, fontsize=10.2, fontweight="bold")
    ax.axis("off")


def save_depthpro_comparison_overlay(
    out_path: Path,
    geom_full: RectifiedGeometry,
    rect_polys_full: Dict[int, np.ndarray],
    m_mat_clean_full: np.ndarray,
    calib_full: Dict[str, Any],
    timing_full: Dict[str, Any],
    geom_crop: RectifiedGeometry,
    rect_polys_crop: Dict[int, np.ndarray],
    calib_crop: Dict[str, Any],
    timing_crop: Dict[str, Any],
    det: LiveRibbonDetector,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(18, 9.8), dpi=135)
    gs = fig.add_gridspec(2, 3, height_ratios=[3.1, 1.45], hspace=0.20, wspace=0.14)

    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_full = fig.add_subplot(gs[0, 1])
    ax_crop = fig.add_subplot(gs[0, 2])
    ax_tbl = fig.add_subplot(gs[1, :])

    _draw_rgb_panel(ax_rgb, geom_crop, det, rect_polys_crop, m_mat_clean_full, calib_crop)
    ax_rgb.set_title(
        f"Rectified RGB (bal=0.0, crop FoV=61.3 deg)\nYOLO Masks + Workspace Arc + Sheets",
        fontsize=10.2,
        fontweight="bold",
    )

    _draw_heatmap_panel(
        ax_full,
        fig,
        calib_full["_h_map_plane2d"],
        rect_polys_full,
        calib_full,
        f"DepthPro Full-Frame (1296x972, FoV=111 deg)\nMat MAE={calib_full['mat_plane2d_mae_cm']:.2f}cm | Warm={timing_full['median_ms']:.0f}ms",
    )

    _draw_heatmap_panel(
        ax_crop,
        fig,
        calib_crop["_h_map_plane2d"],
        rect_polys_crop,
        calib_crop,
        f"DepthPro Mat-Crop (580x540, FoV=61.3 deg)\nMat MAE={calib_crop['mat_plane2d_mae_cm']:.2f}cm | Warm={timing_crop['median_ms']:.0f}ms",
        crop_xyxy=WORKSPACE_CROP_XYXY,
    )

    ax_tbl.axis("off")
    col_labels = [
        "Object",
        "Posture",
        "Geom H (cm)",
        "Full Affine1D P90",
        "Full Plane2D P90",
        "Crop Z_pred (cm)",
        "Crop Scale P90",
        "Crop Plane2D P50",
        "Crop Plane2D P90",
        "Crop Ring P90",
    ]
    rows = []
    for o_f, o_c in zip(calib_full["objects"], calib_crop["objects"]):
        rows.append([
            f"#{o_c['track_id']} {o_c['material']}",
            o_c["posture"],
            f"{o_c['height_geom_cm']:.2f}",
            f"{o_f['height_affine1d_p90_cm']:.2f}",
            f"{o_f['height_plane2d_p90_cm']:.2f}",
            f"{o_c['z_pred_p50_cm']:.1f}",
            f"{o_c['height_scale_p90_cm']:.2f}",
            f"{o_c['height_plane2d_p50_cm']:.2f}",
            f"{o_c['height_plane2d_p90_cm']:.2f}",
            f"{o_c['height_local_ring_p90_cm']:.2f}",
        ])
    table = ax_tbl.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.7)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#f8fafc")

    fig.suptitle(
        f"Apple DepthPro (float16, MPS): Full-Frame 111 deg vs Mat-Crop 61.3 deg | "
        f"Full load={timing_full['cold_load_s']:.2f}s/warm={timing_full['median_ms']:.0f}ms | "
        f"Crop load={timing_crop['cold_load_s']:.2f}s/warm={timing_crop['median_ms']:.0f}ms",
        fontsize=10.5,
        y=0.02,
        color="#1e293b",
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def save_single_overlay(
    out_path: Path,
    geom: RectifiedGeometry,
    det: LiveRibbonDetector,
    rect_polys: Dict[int, np.ndarray],
    m_mat_clean: np.ndarray,
    calib_res: Dict[str, Any],
    timing_info: Dict[str, Any],
    crop_xyxy: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15.5, 9.0), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.4], hspace=0.18, wspace=0.12)
    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_hm = fig.add_subplot(gs[0, 1])
    ax_tbl = fig.add_subplot(gs[1, :])

    _draw_rgb_panel(ax_rgb, geom, det, rect_polys, m_mat_clean, calib_res)
    ax_rgb.set_title(
        f"Rectified RGB (bal={geom.balance}, fx={geom.k_rect[0,0]:.1f}px) + M_mat",
        fontsize=10.5,
        fontweight="bold",
    )
    _draw_heatmap_panel(
        ax_hm,
        fig,
        calib_res["_h_map_plane2d"],
        rect_polys,
        calib_res,
        f"{calib_res['model']} | Mat MAE={calib_res['mat_plane2d_mae_cm']:.2f}cm | Warm={timing_info['median_ms']:.0f}ms",
        crop_xyxy=crop_xyxy,
    )

    ax_tbl.axis("off")
    col_labels = [
        "Object",
        "Posture",
        "Geom H (cm)",
        "Z_pred P50",
        "Scale P90",
        "Aff1D P90",
        "Plane2D P50",
        "Plane2D P90",
        "Ring P90",
        "Fused H (cm)",
    ]
    rows = []
    for o in calib_res["objects"]:
        rows.append([
            f"#{o['track_id']} {o['material']}",
            o["posture"],
            f"{o['height_geom_cm']:.2f}",
            f"{o['z_pred_p50_cm']:.1f}",
            f"{o['height_scale_p90_cm']:.2f}",
            f"{o['height_affine1d_p90_cm']:.2f}",
            f"{o['height_plane2d_p50_cm']:.2f}",
            f"{o['height_plane2d_p90_cm']:.2f}",
            f"{o['height_local_ring_p90_cm']:.2f}",
            f"{o['height_fused_cm']:.2f}",
        ])
    table = ax_tbl.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.65)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#f8fafc")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--backend", choices=["depthpro", "moge2", "moge2_vitb"], default="depthpro")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--balance", type=float, default=0.3)
    parser.add_argument("--crop", action="store_true", help="Also/only run on central workspace crop (balance=0.0)")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--resolution-level", type=int, default=9)
    parser.add_argument("--no-known-fov", action="store_true")
    parser.add_argument("--save-overlay", action="store_true")
    args = parser.parse_args()

    frame_bgr = cv2.imread(str(args.image))
    if frame_bgr is None:
        raise FileNotFoundError(f"Failed to load image: {args.image}")

    det = LiveRibbonDetector()
    batch = det.detect_frame(frame_bgr)

    def prepare(bal: float):
        geom = rectify_fisheye_and_rays(frame_bgr, det.k_mat, det.d_vec, det.r_mat, det.c_rob, balance=bal)
        polys = {
            o.track_id: map_fisheye_polygon_to_rect(np.asarray(batch.masks_px[o.track_id], float), det.k_mat, det.d_vec, geom.k_rect)
            for o in batch.objects
        }
        m_arc, m_clean, obj_m = build_mat_and_object_masks(geom, det, polys)
        return geom, polys, m_arc, m_clean, obj_m

    if args.backend == "depthpro":
        # Run BOTH full-frame (balance=0.3) and mat-crop (balance=0.0) so comparison is exact
        geom_f, polys_f, m_arc_f, m_clean_f, obj_m_f = prepare(args.balance)
        raw_f = run_depthpro(geom_f, dtype_str=args.dtype, crop_xyxy=None, runs=args.runs)
        cal_f = calibrate_and_measure(f"DepthPro Full ({args.dtype})", raw_f["z_pred_cm"], geom_f, batch, polys_f, m_arc_f, m_clean_f, obj_m_f)

        geom_c, polys_c, m_arc_c, m_clean_c, obj_m_c = prepare(0.0)
        raw_c = run_depthpro(geom_c, dtype_str=args.dtype, crop_xyxy=WORKSPACE_CROP_XYXY, runs=args.runs)
        cal_c = calibrate_and_measure(f"DepthPro Crop ({args.dtype})", raw_c["z_pred_cm"], geom_c, batch, polys_c, m_arc_c, m_clean_c, obj_m_c)

        if args.save_overlay:
            save_depthpro_comparison_overlay(
                args.out_dir / "depthpro_height_overlay.png",
                geom_f, polys_f, m_clean_f, cal_f, raw_f,
                geom_c, polys_c, cal_c, raw_c,
                det,
            )

        payload = {
            "full": {
                "timing": {k: v for k, v in raw_f.items() if k != "z_pred_cm"},
                "calibration": {k: v for k, v in cal_f.items() if not k.startswith("_")},
            },
            "crop": {
                "crop_xyxy": list(WORKSPACE_CROP_XYXY),
                "timing": {k: v for k, v in raw_c.items() if k != "z_pred_cm"},
                "calibration": {k: v for k, v in cal_c.items() if not k.startswith("_")},
            },
        }
        (args.out_dir / f"depthpro_{args.dtype}_metrics.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    model_id = "Ruicheng/moge-2-vits-normal" if args.backend == "moge2" else "Ruicheng/moge-2-vitb-normal"
    bal = 0.0 if args.crop else args.balance
    crop_box = WORKSPACE_CROP_XYXY if args.crop else None
    geom, polys, m_arc, m_clean, obj_m = prepare(bal)
    raw = run_moge2(
        geom,
        model_id=model_id,
        crop_xyxy=crop_box,
        use_known_fov=not args.no_known_fov,
        resolution_level=args.resolution_level,
        runs=args.runs,
    )
    tag = f"{args.backend} ({'crop' if args.crop else 'full'}, res={args.resolution_level})"
    cal = calibrate_and_measure(tag, raw["z_pred_cm"], geom, batch, polys, m_arc, m_clean, obj_m)

    if args.save_overlay:
        suffix = "crop" if args.crop else "full"
        save_single_overlay(
            args.out_dir / f"{args.backend}_{suffix}_height_overlay.png",
            geom, det, polys, m_clean, cal, raw, crop_xyxy=crop_box,
        )

    payload = {
        "timing": {k: v for k, v in raw.items() if k != "z_pred_cm"},
        "calibration": {k: v for k, v in cal.items() if not k.startswith("_")},
    }
    suffix = "crop" if args.crop else "full"
    (args.out_dir / f"{args.backend}_{suffix}_res{args.resolution_level}_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""온라인 외부 보정의 평면 포즈 추정과 Shadow 기하 검증."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from ..config import load_sheets_5cm
from ..live_detector import _SHEET_DETECT_HSV_RANGES
from .nadir_geometry import VirtualNadirProjector, _sheet_corners_xy


def dlt_condition(points: np.ndarray, image: np.ndarray) -> float:
    """Hartley 정규화 DLT에서 해 공간의 특이값 하나를 제외한 조건수."""
    def normalize(xy: np.ndarray) -> np.ndarray:
        centered = xy - xy.mean(axis=0)
        mean_dist = float(np.linalg.norm(centered, axis=1).mean())
        return centered * (np.sqrt(2.0) / max(mean_dist, 1e-12))

    src, dst = normalize(points[:, :2]), normalize(image)
    x = np.column_stack([src, np.ones(len(src))])
    zeros = np.zeros_like(x)
    a = np.concatenate([np.column_stack([x, zeros, -dst[:, :1] * x]),
                        np.column_stack([zeros, x, -dst[:, 1:] * x])])
    singular = np.linalg.svd(a, compute_uv=False)
    return float(singular[0] / max(singular[-2], 1e-12))


@dataclass(frozen=True, slots=True)
class ExtrinsicFit:
    rvec: np.ndarray
    tvec: np.ndarray
    corner_errors: np.ndarray

    @property
    def mean(self) -> float:
        return float(self.corner_errors.mean())

    @property
    def max(self) -> float:
        return float(self.corner_errors.max())

    @property
    def center(self) -> np.ndarray:
        return (-cv2.Rodrigues(self.rvec)[0].T @ self.tvec).ravel()


class ExtrinsicGeometry:
    def __init__(self, projector: VirtualNadirProjector, cfg: Mapping) -> None:
        self.projector, self.cfg = projector, cfg

    def fit(self, obj: np.ndarray, pixels: np.ndarray) -> ExtrinsicFit | None:
        p, c = self.projector, self.cfg
        und = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), p.k_mat, p.d_vec).reshape(-1, 2)
        identity = np.eye(3)
        # RANSAC 가설은 AP3P(최소 4점)로 만든다. SQPNP 가설은 같은 평면 마커에서 잡음 없는 모의 코너로도
        # 새 비스듬 보정(기울기 33°)에서 내점 0/56, 옛 직하방에서 16/56만 찾았다(2026-12-11 Claude 점검,
        # experiments/20261210_claude_view_audit/README.md 4절). 내점 재적합은 그대로 SQPNP+LM.
        ok, rv, tv, inliers = cv2.solvePnPRansac(
            obj, und, identity, None, iterationsCount=c["ransac_iterations"],
            reprojectionError=c["ransac_normalized_px"], flags=cv2.SOLVEPNP_AP3P,
        )
        if not ok or inliers is None or len(inliers) < 4:
            return None
        idx = inliers.ravel()
        ok, rv, tv = cv2.solvePnP(obj[idx], und[idx], identity, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        rv, tv = cv2.solvePnPRefineLM(obj[idx], und[idx], identity, None, rv, tv)
        rotation = cv2.Rodrigues(rv)[0]
        if not np.isfinite(rv).all() or not np.isfinite(tv).all() or np.any((obj @ rotation.T + tv.ravel())[:, 2] <= 0):
            return None
        reprojected = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rv, tv, p.k_mat, p.d_vec)[0]
        errors = np.linalg.norm(reprojected.reshape(-1, 2) - pixels, axis=1)
        if not np.isfinite(errors).all():
            return None
        return ExtrinsicFit(rv, tv, errors)

    def spatial_rejection(self, obj: np.ndarray, pixels: np.ndarray) -> str | None:
        p, c = self.projector, self.cfg
        hull = cv2.convexHull(pixels.astype(np.float32))
        fraction = cv2.contourArea(hull) / (p.img_w * p.img_h)
        if np.ptp(obj[:, 0]) < c["min_x_span_cm"]:
            return "x_span"
        if fraction < c["min_hull_fraction"]:
            return "hull_area"
        und = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), p.k_mat, p.d_vec).reshape(-1, 2)
        if not np.isfinite(und).all() or dlt_condition(obj, und) > c["max_dlt_condition"]:
            return "dlt_condition"
        return None

    def shadow_rejection(self, shadow: VirtualNadirProjector, frame: np.ndarray | None = None) -> str | None:
        p, c = self.projector, self.cfg
        angle = np.linspace(0, np.pi, 181)
        arc = np.asarray(p.arc_center) + p.arc_radius_cm * np.column_stack([np.cos(angle), np.sin(angle)])
        sheets = [_sheet_corners_xy(x["center_cm"], x["size_cm"], x.get("yaw_deg", 0.0), margin_cm=0.0)
                  for x in load_sheets_5cm()["bins"].values()]
        xy = np.concatenate([arc, *sheets])
        pts = np.column_stack([xy, np.zeros(len(xy))])
        state = shadow.snapshot()
        # 잘라낸 화면 좌표는 FOV 검증에 사용하지 않는다.
        pixels = cv2.fisheye.projectPoints(pts.reshape(-1, 1, 3), state.r_vec, state.t_vec,
                                           shadow.k_mat, shadow.d_vec)[0].reshape(-1, 2)
        if not ((pixels >= 1) & (pixels <= [p.img_w - 2, p.img_h - 2])).all():
            return "shadow_fov"
        old = int(np.count_nonzero(p.work_mask))
        ratio = np.count_nonzero(shadow.work_mask) / old if old else 0.0
        if not c["work_mask_ratio_min"] <= ratio <= c["work_mask_ratio_max"]:
            return "shadow_work_mask"
        if frame is not None and self._sheet_color_degraded(shadow, frame):
            return "shadow_sheet_color"
        return None

    def _sheet_color_degraded(self, shadow: VirtualNadirProjector, frame: np.ndarray) -> bool:
        def coverage(projector: VirtualNadirProjector) -> dict[str, float]:
            hsv = cv2.cvtColor(projector.warp_to_nadir(frame), cv2.COLOR_BGR2HSV)
            return {material: float(np.mean(cv2.inRange(hsv, *bounds)[mask] > 0))
                    for material, bounds in _SHEET_DETECT_HSV_RANGES.items()
                    if (mask := projector.sheet_masks.get(material)) is not None and mask.any()}

        old, new = coverage(self.projector), coverage(shadow)
        return any(ratio >= self.cfg["sheet_probe_min_cover"] and
                   new.get(material, 0.0) < ratio * (1.0 - self.cfg["sheet_probe_max_loss"])
                   for material, ratio in old.items())

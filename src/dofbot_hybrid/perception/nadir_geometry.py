"""선(先) Virtual Nadir 직하방 핀홀 변환 및 작업판/색종이/어안 역투영 기하 모듈 (격리 실험용)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from dofbot_hybrid.config import PACKAGE_ROOT, load_ribbon_pose, load_sheets_5cm, load_task_spec

NADIR_W = 760
NADIR_H = 440
NADIR_FX = 540.0
NADIR_FY = 540.0
NADIR_CX = 380.0
NADIR_CY = 330.0
R_ROB_TO_VIRT = np.diag([1.0, -1.0, -1.0])
K_VIRT = np.array(
    [[NADIR_FX, 0.0, NADIR_CX], [0.0, NADIR_FY, NADIR_CY], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _sheet_corners_xy(center_cm: Sequence[float], size_cm: Sequence[float], yaw_deg: float, margin_cm: float = 0.4) -> np.ndarray:
    cx, cy = float(center_cm[0]), float(center_cm[1])
    hx = 0.5 * float(size_cm[0]) + float(margin_cm)
    hy = 0.5 * float(size_cm[1]) + float(margin_cm)
    local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64)
    rad = math.radians(float(yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([[cx, cy]], dtype=np.float64)


class VirtualNadirProjector:
    """1296×972 어안 카메라 프레임을 왜곡/기울기 없는 760×440 직하방 핀홀 평면으로 변환·역투영."""

    def __init__(self, img_w: int = 1296, img_h: int = 972) -> None:
        intr = json.loads(
            (PACKAGE_ROOT / "configs" / "calib" / "ribbon_1296x972_fisheye_kdu_20261116.json").read_text(encoding="utf-8")
        )
        pose = load_ribbon_pose()["robot"]
        spec = load_task_spec()
        sheets_cfg = load_sheets_5cm()

        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.k_mat = np.asarray(intr["K"], dtype=np.float64)
        self.d_vec = np.asarray(intr["dist"], dtype=np.float64).reshape(-1, 1)
        self.r_mat = np.asarray(pose["R_robot_to_cam"], dtype=np.float64)
        self.r_vec = np.asarray(pose["rvec"], dtype=np.float64).reshape(3, 1)
        self.t_vec = np.asarray(pose["tvec_cm"], dtype=np.float64).reshape(3, 1)
        self.c_rob = (-self.r_mat.T @ self.t_vec).ravel()

        self.arc_center = (float(spec["workspace_arc"]["center_cm"][0]), float(spec["workspace_arc"]["center_cm"][1]))
        self.arc_radius_cm = float(spec["workspace_arc"]["radius_cm"])

        self.r_rect = R_ROB_TO_VIRT @ self.r_mat.T
        self.map1, self.map2 = cv2.fisheye.initUndistortRectifyMap(
            self.k_mat, self.d_vec, self.r_rect, K_VIRT, (NADIR_W, NADIR_H), cv2.CV_32FC1
        )

        # z=0 직하방 매트 좌표 격자 사전 계산 (c_rob_z / (-d_rob_z) = c_rob_z 일정)
        u_grid, v_grid = np.meshgrid(np.arange(NADIR_W, dtype=np.float64), np.arange(NADIR_H, dtype=np.float64))
        self.x_z0_cm = self.c_rob[0] + self.c_rob[2] * ((u_grid - NADIR_CX) / NADIR_FX)
        self.y_z0_cm = self.c_rob[1] + self.c_rob[2] * (-(v_grid - NADIR_CY) / NADIR_FY)

        # 유효 시야(원본 프레임 내부) 및 작업원·로봇 암 차폐 마스크
        valid_fov = (
            (self.map1 >= 1.0) & (self.map1 <= self.img_w - 2.0) & (self.map2 >= 1.0) & (self.map2 <= self.img_h - 2.0)
        )
        in_arc = (
            (np.hypot(self.x_z0_cm - self.arc_center[0], self.y_z0_cm - self.arc_center[1]) <= (self.arc_radius_cm + 5.0))
            & (self.y_z0_cm >= 4.5)
        )
        # 실물 로봇 베이스 실제 점유 반경만 제외 (r <= 7.2cm 또는 중앙 받침 |x|<=5.5, y<=7.8)
        # (-0.47, 9.68), (-5.98, 9.77), (-7.3, 8.85) 근거리 유효 물체는 보존한다.
        arm_zone = (np.hypot(self.x_z0_cm, self.y_z0_cm) <= 7.2) | ((np.abs(self.x_z0_cm) <= 5.5) & (self.y_z0_cm <= 7.8))
        self.valid_fov_mask = valid_fov
        self.arm_zone_mask = arm_zone
        self.work_mask = valid_fov & in_arc & (~arm_zone)

        # 3색 5×5cm 색종이 고정 ROI (Virtual Nadir px 마스크)
        self.sheet_masks: Dict[str, np.ndarray] = {}
        self.sheet_union_mask = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        for mat_name, info in (sheets_cfg.get("bins") or {}).items():
            corners_xy = _sheet_corners_xy(info["center_cm"], info["size_cm"], info.get("yaw_deg", 0.0), margin_cm=0.4)
            corners_px = self.robot_xy_to_nadir_px(corners_xy, z_cm=0.0)
            m = np.zeros((NADIR_H, NADIR_W), dtype=np.uint8)
            cv2.fillPoly(m, [np.round(corners_px).astype(np.int32)], 1)
            b_m = m > 0
            self.sheet_masks[str(mat_name)] = b_m
            self.sheet_union_mask |= b_m

    def warp_to_nadir(self, frame_bgr: np.ndarray) -> np.ndarray:
        """어안 BGR 프레임을 Virtual Nadir 760×440 핀홀 영상으로 변환한다."""
        return cv2.remap(frame_bgr, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def nadir_pts_to_robot_xy(self, pts_nadir: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        """Virtual Nadir 픽셀 좌표 (N, 2) -> 로봇 수평면 z=z_cm 좌표 (N, 2) cm."""
        pts = np.asarray(pts_nadir, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        dz = float(self.c_rob[2]) - float(z_cm)
        rx = self.c_rob[0] + dz * ((pts[:, 0] - NADIR_CX) / NADIR_FX)
        ry = self.c_rob[1] + dz * (-(pts[:, 1] - NADIR_CY) / NADIR_FY)
        return np.column_stack([rx, ry])

    def robot_xy_to_nadir_px(self, pts_xy: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        """로봇 평면 좌표 (N, 2) cm -> Virtual Nadir 픽셀 좌표 (N, 2)."""
        pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        dz = max(1e-3, float(self.c_rob[2]) - float(z_cm))
        u = NADIR_CX + NADIR_FX * ((pts[:, 0] - self.c_rob[0]) / dz)
        v = NADIR_CY - NADIR_FY * ((pts[:, 1] - self.c_rob[1]) / dz)
        return np.column_stack([u, v])

    def fisheye_pts_to_nadir(self, pts_fisheye: np.ndarray) -> np.ndarray:
        """원본 어안 픽셀 좌표 (N, 2) -> Virtual Nadir 픽셀 좌표 (N, 2)."""
        pts = np.asarray(pts_fisheye, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        return cv2.fisheye.undistortPoints(pts, self.k_mat, self.d_vec, R=self.r_rect, P=K_VIRT).reshape(-1, 2)

    def nadir_poly_to_fisheye_px(self, poly_nadir: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        """Virtual Nadir 다각형 (N, 2) -> z=z_cm 광선으로 원본 1296×972 어안 픽셀 다각형 복원."""
        rob_xy = self.nadir_pts_to_robot_xy(poly_nadir, z_cm=z_cm)
        if len(rob_xy) == 0:
            return np.empty((0, 2), dtype=np.float64)
        pts3 = np.column_stack([rob_xy, np.full(len(rob_xy), float(z_cm), dtype=np.float64)]).reshape(-1, 1, 3)
        proj, _ = cv2.fisheye.projectPoints(pts3, self.r_vec, self.t_vec, self.k_mat, self.d_vec)
        out = proj.reshape(-1, 2)
        out[:, 0] = np.clip(out[:, 0], 0.0, float(self.img_w - 1))
        out[:, 1] = np.clip(out[:, 1], 0.0, float(self.img_h - 1))
        return out

    def calib_payload(self) -> Dict[str, object]:
        return {
            "k_mat": self.k_mat.tolist(),
            "d_vec": self.d_vec.tolist(),
            "r_mat": self.r_mat.tolist(),
            "c_rob": [float(v) for v in self.c_rob],
            "arc_center": [float(self.arc_center[0]), float(self.arc_center[1])],
            "arc_radius_cm": float(self.arc_radius_cm),
        }

"""선(先) Virtual Nadir 직하방 핀홀 변환 및 작업판/색종이/어안 역투영 기하 모듈 (격리 실험용)."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock, local
from types import MappingProxyType
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config, load_ribbon_pose, load_sheets_5cm, load_task_spec

# 가상 직하방 화면은 작업판(z=0)에 고정된 창이다: u=(x-x_left)·s, v=(y_top-y)·s.
# 값과 근거는 configs/vision.json `virtual_nadir`(2026-12-11 비스듬 카메라 점검). 가상 카메라 중심은 실제 카메라 중심
# 그대로이고(회전만 바꾸는 정류), 초점·주점은 보정마다 `_NadirState`에서 계산한다(fx=fy=s·카메라 높이).
_NADIR_CFG = load_json_config("vision.json")["virtual_nadir"]
NADIR_W = int(_NADIR_CFG["width_px"])
NADIR_H = int(_NADIR_CFG["height_px"])
NADIR_PX_PER_CM_Z0 = float(_NADIR_CFG["px_per_cm_z0"])
NADIR_X_LEFT_CM = float(_NADIR_CFG["x_left_cm"])
NADIR_Y_TOP_CM = float(_NADIR_CFG["y_top_cm"])
R_ROB_TO_VIRT = np.diag([1.0, -1.0, -1.0])


def virtual_intrinsics(c_rob: Sequence[float]) -> Tuple[float, float, float, float]:
    """카메라 중심(로봇 좌표 cm) -> 작업판 고정 창을 만드는 가상 핀홀 (fx, fy, cx, cy)."""
    cx_rob, cy_rob, cz_rob = (float(v) for v in c_rob)
    focal = NADIR_PX_PER_CM_Z0 * cz_rob
    return (
        focal,
        focal,
        NADIR_PX_PER_CM_Z0 * (cx_rob - NADIR_X_LEFT_CM),
        NADIR_PX_PER_CM_Z0 * (NADIR_Y_TOP_CM - cy_rob),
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


@dataclass(frozen=True, slots=True)
class _NadirState:
    map1: np.ndarray
    map2: np.ndarray
    x_z0_cm: np.ndarray
    y_z0_cm: np.ndarray
    valid_fov_mask: np.ndarray
    arm_zone_mask: np.ndarray
    work_mask: np.ndarray
    sheet_masks: Mapping[str, np.ndarray]
    sheet_union_mask: np.ndarray
    r_mat: np.ndarray
    r_vec: np.ndarray
    t_vec: np.ndarray
    c_rob: np.ndarray
    r_rect: np.ndarray
    k_virt: np.ndarray

    @property
    def fx(self) -> float:
        return float(self.k_virt[0, 0])

    @property
    def fy(self) -> float:
        return float(self.k_virt[1, 1])

    @property
    def cx(self) -> float:
        return float(self.k_virt[0, 2])

    @property
    def cy(self) -> float:
        return float(self.k_virt[1, 2])


class VirtualNadirProjector:
    """1296×972 어안 카메라 프레임을 왜곡/기울기 없는 직하방 핀홀 평면(작업판 고정 창)으로 변환·역투영."""

    def __init__(self, img_w: int = 1296, img_h: int = 972, *, pose_payload: Mapping | None = None) -> None:
        intr = json.loads(
            (PACKAGE_ROOT / "configs" / "calib" / "ribbon_1296x972_fisheye_kdu_20261116.json").read_text(encoding="utf-8")
        )
        spec = load_task_spec()

        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.k_mat = np.asarray(intr["K"], dtype=np.float64)
        self.d_vec = np.asarray(intr["dist"], dtype=np.float64).reshape(-1, 1)
        self.arc_center = (float(spec["workspace_arc"]["center_cm"][0]), float(spec["workspace_arc"]["center_cm"][1]))
        self.arc_radius_cm = float(spec["workspace_arc"]["radius_cm"])

        self._lock = RLock()
        self._reload_lock = RLock()
        self._reader = local()
        self.k_mat.setflags(write=False)
        self.d_vec.setflags(write=False)
        self._state = self._build_state(load_ribbon_pose() if pose_payload is None else pose_payload)

    def _build_state(self, payload: Mapping) -> _NadirState:
        pose = payload.get("robot", payload)
        r_mat = np.array(pose["R_robot_to_cam"], dtype=np.float64).reshape(3, 3)
        r_vec = np.array(pose["rvec"], dtype=np.float64).reshape(3, 1)
        t_vec = np.array(pose["tvec_cm"], dtype=np.float64).reshape(3, 1)
        if not (np.isfinite(t_vec).all() and np.isfinite(r_vec).all()
                and np.allclose(r_mat, cv2.Rodrigues(r_vec)[0], atol=1e-6)):
            raise ValueError("외부 보정의 회전·이동이 유효하지 않습니다.")
        c_rob = (-r_mat.T @ t_vec).ravel()
        if c_rob[2] <= 0:
            raise ValueError("카메라 중심이 작업판 아래에 있습니다.")
        sheets_cfg = load_sheets_5cm()
        r_rect = R_ROB_TO_VIRT @ r_mat.T
        fx, fy, cx, cy = virtual_intrinsics(c_rob)
        k_virt = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            self.k_mat, self.d_vec, r_rect, k_virt, (NADIR_W, NADIR_H), cv2.CV_32FC1
        )

        # z=0 직하방 매트 좌표 격자 사전 계산 (작업판 고정 창이라 보정과 무관하게 같은 격자)
        u_grid, v_grid = np.meshgrid(np.arange(NADIR_W, dtype=np.float64), np.arange(NADIR_H, dtype=np.float64))
        x_z0_cm = c_rob[0] + c_rob[2] * ((u_grid - cx) / fx)
        y_z0_cm = c_rob[1] + c_rob[2] * (-(v_grid - cy) / fy)

        # 유효 시야(원본 프레임 내부) 및 작업원·로봇 암 차폐 마스크
        valid_fov = (
            (map1 >= 1.0) & (map1 <= self.img_w - 2.0) & (map2 >= 1.0) & (map2 <= self.img_h - 2.0)
        )
        in_arc = (
            (np.hypot(x_z0_cm - self.arc_center[0], y_z0_cm - self.arc_center[1]) <= (self.arc_radius_cm + 5.0))
            & (y_z0_cm >= 4.5)
        )
        # 실물 로봇 베이스 실제 점유 반경만 제외 (r <= 7.2cm 또는 중앙 받침 |x|<=5.5, y<=7.8)
        # (-0.47, 9.68), (-5.98, 9.77), (-7.3, 8.85) 근거리 유효 물체는 보존한다.
        arm_zone = (np.hypot(x_z0_cm, y_z0_cm) <= 7.2) | ((np.abs(x_z0_cm) <= 5.5) & (y_z0_cm <= 7.8))
        valid_fov_mask, arm_zone_mask = valid_fov, arm_zone
        work_mask = valid_fov & in_arc & (~arm_zone)

        # 3색 5×5cm 색종이 고정 ROI (Virtual Nadir px 마스크)
        sheet_masks: dict[str, np.ndarray] = {}
        sheet_union_mask = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        for mat_name, info in (sheets_cfg.get("bins") or {}).items():
            corners_xy = _sheet_corners_xy(info["center_cm"], info["size_cm"], info.get("yaw_deg", 0.0), margin_cm=0.4)
            corners_px = self._xy_to_nadir(corners_xy, c_rob, k_virt, 0.0)
            m = np.zeros((NADIR_H, NADIR_W), dtype=np.uint8)
            cv2.fillPoly(m, [np.round(corners_px).astype(np.int32)], 1)
            b_m = m > 0
            sheet_masks[str(mat_name)] = b_m
            sheet_union_mask |= b_m
        for array in (map1, map2, x_z0_cm, y_z0_cm, valid_fov_mask, arm_zone_mask, work_mask, sheet_union_mask, r_mat, r_vec, t_vec, c_rob, r_rect, k_virt, *sheet_masks.values()):
            array.setflags(write=False)
        return _NadirState(map1, map2, x_z0_cm, y_z0_cm, valid_fov_mask, arm_zone_mask, work_mask, MappingProxyType(sheet_masks), sheet_union_mask, r_mat, r_vec, t_vec, c_rob, r_rect, k_virt)

    def reload_pose(self, pose_payload: Mapping | None = None) -> None:
        """새 맵을 먼저 완성하고 한 번에 교체한다. 실패하면 이전 상태를 유지한다."""
        with self._reload_lock:
            if pose_payload is None:
                load_json_config.cache_clear()
                pose_payload = load_ribbon_pose()
            self._swap_state(self._build_state(pose_payload))

    def _swap_state(self, state: _NadirState) -> None:
        with self._lock:
            self._state = state

    def snapshot(self) -> _NadirState:
        pinned = getattr(self._reader, "snapshot", None)
        if pinned is not None:
            return pinned
        with self._lock:
            return self._state

    @contextmanager
    def using_snapshot(self) -> Iterator[_NadirState]:
        """한 프레임의 여러 기하 연산이 같은 자세를 보도록 고정한다."""
        previous = getattr(self._reader, "snapshot", None)
        self._reader.snapshot = state = self.snapshot()
        try:
            yield state
        finally:
            self._reader.snapshot = previous

    @property
    def map1(self) -> np.ndarray:
        return self.snapshot().map1

    @property
    def map2(self) -> np.ndarray:
        return self.snapshot().map2

    @property
    def x_z0_cm(self) -> np.ndarray:
        return self.snapshot().x_z0_cm

    @property
    def y_z0_cm(self) -> np.ndarray:
        return self.snapshot().y_z0_cm

    @property
    def valid_fov_mask(self) -> np.ndarray:
        return self.snapshot().valid_fov_mask

    @property
    def arm_zone_mask(self) -> np.ndarray:
        return self.snapshot().arm_zone_mask

    @property
    def work_mask(self) -> np.ndarray:
        return self.snapshot().work_mask

    @property
    def sheet_masks(self) -> Mapping[str, np.ndarray]:
        return self.snapshot().sheet_masks

    @property
    def sheet_union_mask(self) -> np.ndarray:
        return self.snapshot().sheet_union_mask

    @property
    def r_mat(self) -> np.ndarray:
        return self.snapshot().r_mat

    @property
    def r_vec(self) -> np.ndarray:
        return self.snapshot().r_vec

    @property
    def t_vec(self) -> np.ndarray:
        return self.snapshot().t_vec

    @property
    def c_rob(self) -> np.ndarray:
        return self.snapshot().c_rob

    @property
    def r_rect(self) -> np.ndarray:
        return self.snapshot().r_rect

    @property
    def k_virt(self) -> np.ndarray:
        """현재 보정의 가상 직하방 핀홀 행렬(3×3)."""
        return self.snapshot().k_virt

    @property
    def cm_per_px_z0(self) -> float:
        """작업판(z=0)에서 가상 직하방 1화소의 실거리(cm). 작업판 고정 창이라 보정과 무관하다."""
        return 1.0 / NADIR_PX_PER_CM_Z0

    def warp_to_nadir(self, frame_bgr: np.ndarray) -> np.ndarray:
        """어안 BGR 프레임을 Virtual Nadir 760×440 핀홀 영상으로 변환한다."""
        state = self.snapshot()
        return cv2.remap(frame_bgr, state.map1, state.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def nadir_pts_to_robot_xy(self, pts_nadir: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        """Virtual Nadir 픽셀 좌표 (N, 2) -> 로봇 수평면 z=z_cm 좌표 (N, 2) cm."""
        pts = np.asarray(pts_nadir, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        state = self.snapshot()
        center = state.c_rob
        dz = float(center[2]) - float(z_cm)
        rx = center[0] + dz * ((pts[:, 0] - state.cx) / state.fx)
        ry = center[1] + dz * (-(pts[:, 1] - state.cy) / state.fy)
        return np.column_stack([rx, ry])

    def robot_xy_to_nadir_px(self, pts_xy: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        """로봇 평면 좌표 (N, 2) cm -> Virtual Nadir 픽셀 좌표 (N, 2)."""
        state = self.snapshot()
        return self._xy_to_nadir(pts_xy, state.c_rob, state.k_virt, z_cm)

    def robot_xyz_to_nadir_px(self, pts_xyz: np.ndarray) -> np.ndarray:
        """로봇 3D 점 (N, 3) cm -> 점마다 자기 높이로 원근 투영한 Virtual Nadir 픽셀 (N, 2)."""
        pts = np.asarray(pts_xyz, dtype=np.float64).reshape(-1, 3)
        state = self.snapshot()
        dz = np.maximum(1e-3, float(state.c_rob[2]) - pts[:, 2])
        u = state.cx + state.fx * (pts[:, 0] - float(state.c_rob[0])) / dz
        v = state.cy - state.fy * (pts[:, 1] - float(state.c_rob[1])) / dz
        return np.column_stack([u, v])

    @staticmethod
    def _xy_to_nadir(pts_xy: np.ndarray, center: np.ndarray, k_virt: np.ndarray, z_cm: float) -> np.ndarray:
        pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        dz = max(1e-3, float(center[2]) - float(z_cm))
        u = k_virt[0, 2] + k_virt[0, 0] * ((pts[:, 0] - center[0]) / dz)
        v = k_virt[1, 2] - k_virt[1, 1] * ((pts[:, 1] - center[1]) / dz)
        return np.column_stack([u, v])

    def fisheye_pts_to_nadir(self, pts_fisheye: np.ndarray) -> np.ndarray:
        """원본 어안 픽셀 좌표 (N, 2) -> Virtual Nadir 픽셀 좌표 (N, 2)."""
        pts = np.asarray(pts_fisheye, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        state = self.snapshot()
        return cv2.fisheye.undistortPoints(pts, self.k_mat, self.d_vec, R=state.r_rect, P=state.k_virt).reshape(-1, 2)

    def nadir_poly_to_fisheye_px(self, poly_nadir: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        """Virtual Nadir 다각형 (N, 2) -> z=z_cm 광선으로 원본 1296×972 어안 픽셀 다각형 복원."""
        with self.using_snapshot() as state:
            rob_xy = self.nadir_pts_to_robot_xy(poly_nadir, z_cm=z_cm)
        if len(rob_xy) == 0:
            return np.empty((0, 2), dtype=np.float64)
        pts3 = np.column_stack([rob_xy, np.full(len(rob_xy), float(z_cm), dtype=np.float64)]).reshape(-1, 1, 3)
        proj, _ = cv2.fisheye.projectPoints(pts3, state.r_vec, state.t_vec, self.k_mat, self.d_vec)
        out = proj.reshape(-1, 2)
        out[:, 0] = np.clip(out[:, 0], 0.0, float(self.img_w - 1))
        out[:, 1] = np.clip(out[:, 1], 0.0, float(self.img_h - 1))
        return out

    def calib_payload(self) -> Dict[str, object]:
        state = self.snapshot()
        return {
            "k_mat": self.k_mat.tolist(),
            "d_vec": self.d_vec.tolist(),
            "r_mat": state.r_mat.tolist(),
            "c_rob": [float(v) for v in state.c_rob],
            "arc_center": [float(self.arc_center[0]), float(self.arc_center[1])],
            "arc_radius_cm": float(self.arc_radius_cm),
            "k_virt": state.k_virt.tolist(),
            "nadir_size": [NADIR_W, NADIR_H],
        }

"""Park 상태에서만 카메라 외부 보정의 잔차와 장면 정지를 확인한다."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from ..config import load_arm_limits, load_json_config
from .nadir_geometry import VirtualNadirProjector

type Corners = dict[int, np.ndarray]
type Trigger = Literal["none", "abrupt_shock", "cusum_drift"]


@dataclass(frozen=True, slots=True)
class ExtrinsicHealthReport:
    timestamp_epoch: float
    ok: bool
    parked: bool
    scene_static: bool
    n_markers: int
    left_markers: int
    right_markers: int
    mean_err_px: float | None
    max_err_px: float | None
    bias_px: float | None
    dir_consistency: float | None
    cusum_val: float
    trigger_reason: Trigger = "none"
    skipped_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ParkObservation:
    frame_bgr: np.ndarray
    actual_deg: Sequence[float | None] | None
    busy: bool = False


class MarkerBoard:
    """마커 지도·검출기·재투영을 공유한다. 코너는 원본 어안 픽셀 기준이다."""

    def __init__(self, projector: VirtualNadirProjector, marker_map: Mapping | None = None, *,
                 config: Mapping | None = None) -> None:
        self.projector = projector
        cfg = load_json_config("camera_drift.json") if config is None else config
        marker_map = load_json_config(cfg["marker_map"]) if marker_map is None else marker_map
        self.points: dict[int, np.ndarray] = {
            int(key): np.array(value, dtype=float).reshape(4, 3) for key, value in marker_map.items() if key.isdigit()
        }
        # 실측 지도에서 원점 왼쪽·오른쪽에 놓인 두 보드 조각을 구분한다.
        self.left = frozenset(mid for mid, pts in self.points.items() if pts[:, 0].mean() < 0)
        self.right = self.points.keys() - self.left
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_" + marker_map["_판"]["dict"].upper()))
        params = cv2.aruco.DetectorParameters()
        params.minMarkerPerimeterRate = 0.005
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        # 비스듬한 시점에서 먼 보드 조각이 작고 어두워 1회 검출이 2~6개만 찾는다. 근거는 camera_drift.json `_basis_20261211`.
        clip = float(cfg.get("detect_clahe_clip", 0.0))
        tile = int(cfg.get("detect_clahe_tile", 8))
        self.clahe = cv2.createCLAHE(clip, (tile, tile)) if clip > 0 else None

    def detect(self, frame: np.ndarray) -> Corners:
        if frame.shape[:2] != (self.projector.img_h, self.projector.img_w):
            return {}
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.clahe is not None:
            gray = self.clahe.apply(gray)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return {}
        return {int(mid): c.reshape(4, 2).astype(float)
                for mid, c in zip(ids.ravel(), corners) if int(mid) in self.points}

    def sides(self, corners: Corners) -> tuple[int, int]:
        return len(self.left & corners.keys()), len(self.right & corners.keys())

    def project(self, points: np.ndarray, *, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        return cv2.fisheye.projectPoints(points.reshape(-1, 1, 3), rvec, tvec,
                                         self.projector.k_mat, self.projector.d_vec)[0].reshape(-1, 2)

    def residuals(self, corners: Corners, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        expected = self.project(np.concatenate([self.points[mid] for mid in corners]), rvec=rvec, tvec=tvec)
        return np.concatenate(list(corners.values())) - expected


class CameraDriftMonitor:
    """한 프레임 검출과 누적 상태만 관리한다. 파일 쓰기나 팔 명령은 하지 않는다."""

    def __init__(self, board: MarkerBoard, config: Mapping | None = None) -> None:
        self.board = board
        self.cfg = load_json_config("camera_drift.json") if config is None else config
        self.park = np.asarray(load_arm_limits()["park_pose_deg"], dtype=float)
        self.reset()

    def reset(self) -> None:
        self.cusum = 0.0
        self.shock_streak = 0

    def is_parked(self, actual_deg: Sequence[float | None] | None, busy: bool = False) -> bool:
        if busy or actual_deg is None:
            return False
        actual = np.asarray(actual_deg, dtype=float)
        return (actual.shape == self.park.shape and bool(np.isfinite(actual).all())
                and bool(np.max(np.abs(actual - self.park)) <= self.cfg["park_tolerance_deg"]))

    def scene_static(self, first: ParkObservation, second: ParkObservation, a: Corners, b: Corners) -> bool:
        common = a.keys() & b.keys()
        if not common & self.board.left or not common & self.board.right:
            return False
        if max(float(np.linalg.norm(a[i] - b[i], axis=1).max()) for i in common) > self.cfg["static_corner_px"]:
            return False

        # 좌·우 ROI를 분리해 보드 가림이 넓은 배경에 희석되지 않도록 한다.
        diff = cv2.absdiff(first.frame_bgr, second.frame_bgr).max(axis=2)
        margin = int(self.cfg["board_roi_margin_px"])
        for side in (self.board.left, self.board.right):
            visible = [corners[mid] for corners in (a, b) for mid in corners.keys() & side]
            x, y, w, h = cv2.boundingRect(np.concatenate(visible).astype(np.float32))
            roi = diff[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]
            if not roi.size or np.mean(roi > self.cfg["static_diff_level"]) >= self.cfg["static_diff_fraction"]:
                return False
        return True

    def inspect(self, observation: ParkObservation, *, corners: Corners | None = None,
                scene_static: bool | None = None) -> ExtrinsicHealthReport:
        parked = self.is_parked(observation.actual_deg, observation.busy)
        corners = (self.board.detect(observation.frame_bgr) if corners is None else corners) if parked else {}
        nl, nr = self.board.sides(corners)
        skipped = ("not_parked" if not parked else "moving_scene" if scene_static is False
                   else "insufficient_markers" if nl < 1 or nr < 1 else None)
        if skipped:
            self.shock_streak = 0
            return ExtrinsicHealthReport(time.time(), False, parked, scene_static is True, len(corners), nl, nr,
                                          None, None, None, None, self.cusum, skipped_reason=skipped)
        state = self.board.projector.snapshot()
        offsets = self.board.residuals(corners, state.r_vec, state.t_vec)
        marker_offsets = np.median(offsets.reshape(-1, 4, 2), axis=1)
        magnitude = np.linalg.norm(marker_offsets, axis=1)
        dirs = np.divide(marker_offsets, magnitude[:, None], out=np.zeros_like(marker_offsets),
                         where=magnitude[:, None] > 1e-9)
        bias = float(np.linalg.norm(np.median(marker_offsets, axis=0)))
        agreement = float(np.clip(np.linalg.norm(dirs.mean(axis=0)), 0, 1))
        errs = np.linalg.norm(offsets, axis=1)
        mean, worst = float(errs.mean()), float(errs.max())
        c = self.cfg
        shock = ((bias >= c["shock_bias_px"] and agreement >= c["shock_direction"]) or mean >= c["shock_mean_px"])
        self.shock_streak = self.shock_streak + 1 if shock else 0
        self.cusum = max(0.0, self.cusum + bias - c["cusum_baseline_px"] - c["cusum_slack_px"])
        reason: Trigger = ("abrupt_shock" if self.shock_streak >= 2 else
                           "cusum_drift" if self.cusum >= c["cusum_trigger_px"] else "none")
        return ExtrinsicHealthReport(time.time(), reason == "none" and not shock, True, scene_static is True,
                                      len(corners), nl, nr, mean, worst, bias, agreement, self.cusum, reason)


@dataclass(frozen=True, slots=True)
class CalibrationProposal:
    reason: str
    payload: dict | None = None
    shadow: VirtualNadirProjector | None = None
    marker_ids: tuple[int, ...] = ()
    error_px: float | None = None


class OnlineExtrinsicCalibrator:
    """Park 프레임 합의에서 Shadow 검증까지. 파일 교체는 체크포인트에서만 한다."""

    def __init__(self, monitor: CameraDriftMonitor) -> None:
        from .extrinsic_geometry import ExtrinsicGeometry

        self.monitor = monitor
        self.board = monitor.board
        self.cfg = monitor.cfg
        self.geometry = ExtrinsicGeometry(self.board.projector, self.cfg)

    def propose(self, observations: Sequence[ParkObservation], current: Mapping) -> CalibrationProposal:
        c = self.cfg
        if len(observations) < c["n_frames"] or any(
            not self.monitor.is_parked(obs.actual_deg, obs.busy) for obs in observations
        ):
            return CalibrationProposal("park_or_frame_count")
        corners = [self.board.detect(obs.frame_bgr) for obs in observations]
        if not all(self.monitor.scene_static(a, b, ca, cb)
                   for a, b, ca, cb in zip(observations, observations[1:], corners, corners[1:])):
            return CalibrationProposal("scene_motion_or_occlusion")

        stable: Corners = {}
        for mid in self.board.points:
            values = np.array([frame[mid] for frame in corners if mid in frame])
            if len(values) < max(4, len(observations) // 2):
                continue
            median = np.median(values, axis=0)
            jitter = np.sqrt(np.mean(np.sum((values - median) ** 2, axis=2), axis=0)).max()
            if jitter <= c["corner_jitter_px"]:
                stable[mid] = median

        while stable:
            if (min(self.board.sides(stable)) < c["min_marker_side"] or len(stable) < c["min_marker_total"]):
                return CalibrationProposal("marker_spread")
            obj = np.concatenate([self.board.points[mid] for mid in stable])
            pixels = np.concatenate(list(stable.values()))
            spatial = self.geometry.spatial_rejection(obj, pixels)
            if spatial:
                return CalibrationProposal(spatial)
            fit = self.geometry.fit(obj, pixels)
            if fit is None:
                return CalibrationProposal("pnp_failed")
            if fit.mean <= c["reproj_mean_px"] and fit.max <= c["reproj_max_px"]:
                break
            worst = tuple(stable)[int(fit.corner_errors.argmax()) // 4]
            del stable[worst]
        else:
            return CalibrationProposal("marker_spread")

        projector = self.board.projector
        previous = projector.snapshot()
        center = fit.center
        rot = cv2.Rodrigues(fit.rvec)[0]
        center_shift = float(np.linalg.norm(center - previous.c_rob))
        angle_shift = float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(rot @ previous.r_mat.T)[0])))
        tilt = float(np.rad2deg(np.arccos(np.clip(-rot[2, 2], -1.0, 1.0))))
        if (not c["min_height_cm"] <= center[2] <= c["max_height_cm"] or tilt > c["max_tilt_deg"]
                or center_shift > c["max_center_shift_cm"]):
            return CalibrationProposal("implausible_pose")
        old_mean = float(np.linalg.norm(self.board.residuals(stable, previous.r_vec, previous.t_vec), axis=1).mean())
        improvement = old_mean - fit.mean
        if (center_shift < c["deadband_center_cm"] and angle_shift < c["deadband_angle_deg"]
                and improvement < c["deadband_improvement_px"]):
            return CalibrationProposal("deadband")

        payload = {**current, "_설명": "Park ArUco 5계층 온라인 보정", "measured": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "markers": list(stable), "err_px": fit.mean, "max_err_px": fit.max,
                   "per_marker_px": dict(zip(map(str, stable), fit.corner_errors.reshape(-1, 4).mean(axis=1).tolist())),
                   "robot": {"R_robot_to_cam": rot.tolist(), "rvec": fit.rvec.ravel().tolist(),
                             "tvec_cm": fit.tvec.ravel().tolist(), "C_cm": center.tolist(),
                             "height_cm": float(center[2]), "tilt_deg": tilt}}
        # 기존 판→로봇 강체 변환은 보존하고 카메라만 바뀐 값을 다시 계산한다.
        if "rotation_board_to_cam" in current and "center_board_mm" in current:
            board_to_robot = previous.r_mat.T @ np.asarray(current["rotation_board_to_cam"], dtype=float)
            board_center = np.asarray(current["center_board_mm"], dtype=float) / 10.0
            payload["rotation_board_to_cam"] = (rot @ board_to_robot).tolist()
            payload["center_board_mm"] = ((board_center + board_to_robot.T @ (center - previous.c_rob)) * 10).tolist()
        shadow = VirtualNadirProjector(projector.img_w, projector.img_h, pose_payload=payload)
        reject = self.geometry.shadow_rejection(shadow, observations[-1].frame_bgr)
        return CalibrationProposal(reject) if reject else CalibrationProposal(
            "ready", payload, shadow, tuple(stable), fit.mean,
        )

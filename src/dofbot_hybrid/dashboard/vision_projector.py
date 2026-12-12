"""대시보드 3D 비전 투영·재라벨 정규화기(`vision_projector.py`).

실기 실행(`stage_select` / `kinematics`)과 대시보드 오버레이의 기하 불일치를 제거한다:
  - `jaw_axis_world_cm`: 단순 수평 `proj_z` 투영 대신 `fk_frames(real_deg[:5])` + `grip_hull_m(open_deg)`로
    좌·우 실제 집게 패드 3D 무게중심을 계산해 경사 하강(`tilt=44~58°`) 시 발생하는 ±15~17° 방위 오차·높이 왜곡을 없앤다.
  - `relabel_detected_object`: `stage_select._relabeled`와 동일하게 장축(`grasp_yaw_deg + 90°`)으로
    `estimate_height_and_posture`를 호출해 Task 2 CLIP 재라벨 시 세운 야쿠르트가 눕힘으로 뒤집히는 버그를 막는다.

단위: cm·도. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ..kinematics import base_angle as _base_angle, fk_frames, grip_hull_m, tcp_of
from ..live_detector import estimate_height_and_posture
from ..vision_bridge import DetectedObject


class DashboardVisionProjector:
    """실제 로봇 기구학·실행기와 1:1 정합되는 대시보드 비전 투영·재라벨 유틸리티."""

    DEFAULT_JAW_HALF_SPAN_CM: float = 2.2
    DEFAULT_OPEN_DEG: float = 40.0

    @classmethod
    def jaw_axis_world_cm(
        cls,
        grasp_sol: Optional[Any],
        fallback_xy_yaw_z: Tuple[float, float, float, float],
        *,
        open_deg: float = DEFAULT_OPEN_DEG,
        half_span_cm: float = DEFAULT_JAW_HALF_SPAN_CM,
    ) -> np.ndarray:
        """좌·우 집게 패드 3D 끝점 `(2, 3)` cm 배열을 반환한다."""
        if grasp_sol is not None and hasattr(grasp_sol, "real_deg"):
            real_deg = list(grasp_sol.real_deg)[:5]
            points = grip_hull_m(float(open_deg))
            pad_z_thresh = tcp_of(float(open_deg)) - 0.015
            pad_pts = points[points[:, 2] >= pad_z_thresh]
            left = pad_pts[pad_pts[:, 0] < 0.0]
            right = pad_pts[pad_pts[:, 0] > 0.0]
            if len(left) > 0 and len(right) > 0:
                mat, _ = fk_frames(real_deg)
                rot, trans = mat[:3, :3], mat[:3, 3]
                l_cm = (left.mean(axis=0) @ rot.T + trans) * 100.0
                r_cm = (right.mean(axis=0) @ rot.T + trans) * 100.0
                return np.vstack([l_cm, r_cm]).astype(float)

        gx, gy, eff_yaw_deg, proj_z = (float(v) for v in fallback_xy_yaw_z)
        yaw_rad = math.radians(eff_yaw_deg)
        ux, uy = math.cos(yaw_rad), math.sin(yaw_rad)
        return np.array(
            [
                [gx - half_span_cm * ux, gy - half_span_cm * uy, proj_z],
                [gx + half_span_cm * ux, gy + half_span_cm * uy, proj_z],
            ],
            dtype=float,
        )

    @staticmethod
    def project_jaw_axis_px(detector: Any, jaw_pts_cm: np.ndarray) -> List[List[float]]:
        """3D 로봇 좌표 `(2, 3)` cm를 카메라 픽셀 좌표 `[[x1, y1], [x2, y2]]`로 투영한다."""
        proj = detector.robot_to_pixel_3d(jaw_pts_cm)
        return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in proj]

    @staticmethod
    def relabel_detected_object(obj: DetectedObject, new_label: str) -> DetectedObject:
        """CLIP 재라벨 시 장축(`grasp_yaw_deg + 90°`) 기준으로 높이·자세를 다시 추정한다."""
        major_rad = math.radians(float(getattr(obj, "grasp_yaw_deg", 0.0)) + 90.0)
        new_pos, new_h = estimate_height_and_posture(
            new_label,
            obj.x_cm,
            obj.y_cm,
            obj.width_cm,
            obj.length_cm,
            (math.cos(major_rad), math.sin(major_rad)),
        )
        if str(getattr(obj, "posture", "")) == "flat_pouch" and new_label in ("paper", "vinyl"):
            new_pos, new_h = "flat_pouch", round(min(float(new_h), float(obj.height_cm)), 2)
        return DetectedObject(
            track_id=obj.track_id,
            material=new_label,
            confidence=obj.confidence,
            x_cm=obj.x_cm,
            y_cm=obj.y_cm,
            width_cm=obj.width_cm,
            length_cm=obj.length_cm,
            height_cm=new_h if obj.material == "other" else obj.height_cm,
            source="local_vlm",
            posture=new_pos if obj.material == "other" else obj.posture,
            grasp_yaw_deg=obj.grasp_yaw_deg,
            known_object=getattr(obj, "known_object", ""),
        )

    @staticmethod
    def jaw_yaw_deg(gx: float, gy: float, j5_real_deg: float) -> float:
        return round((_base_angle(float(gx), float(gy)) - float(j5_real_deg)) % 180.0, 1)

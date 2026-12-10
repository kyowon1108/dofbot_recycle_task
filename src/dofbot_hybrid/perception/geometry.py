"""시선(광선)–평면 재투영과 깊이 림 힌트 게이트(2026-12-10 오버홀 D1.5).

리본 카메라 광선은 카메라 중심 C(로봇 좌표 cm)를 지나므로, z_old 평면에 투영된 점 p_old를 z_new 평면으로 옮기면
`p_new = C + (Cz - z_new)/(Cz - z_old) · (p_old - C)`(어안 왜곡은 화소→광선 단계에서 이미 풀렸으므로 정확).
예: C=(-1.765, 9.436, 40.111)에서 카메라 직하점과 수평 20cm 떨어진 점은 바닥(z=0) 대신 높이 8.4cm 평면에 두면 약 4.19cm, 로봇 원점 기준 (0,20)은 2.24cm 차이가 난다.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..config import load_json_config

DEFAULT_CAM_CENTER_CM: Tuple[float, float, float] = (-1.765, 9.436, 40.111)


class RayPlaneReprojector:
    """같은 화소 광선 위의 점을 다른 높이 평면으로 옮긴다."""

    def __init__(self, cam_center_cm: Sequence[float] = DEFAULT_CAM_CENTER_CM) -> None:
        self.c = np.asarray(cam_center_cm[:3], dtype=float)

    def reproject(self, pts_xy_cm: Any, z_old_cm: float, z_new_cm: float) -> np.ndarray:
        pts = np.asarray(pts_xy_cm, dtype=float).reshape(-1, 2)
        cz = float(self.c[2])
        denom = cz - float(z_old_cm)
        if abs(denom) < 1e-6:
            return pts.copy()
        k = (cz - float(z_new_cm)) / denom
        return self.c[:2] + k * (pts - self.c[:2])

    def bias_cm(self, xy_cm: Sequence[float], z_cm: float) -> float:
        """바닥(z=0) 투영점과 높이 z 평면 투영점의 수평 거리(cm). 분석·보고용."""
        p = self.reproject([xy_cm], 0.0, z_cm)[0]
        return float(np.hypot(p[0] - float(xy_cm[0]), p[1] - float(xy_cm[1])))

    @staticmethod
    def enabled() -> bool:
        """`configs/vision.json projection_correction.reproject_on_posture_change`(기본 꺼짐, 시험 전 좌표 보존)."""
        cfg = load_json_config("vision.json").get("projection_correction") or {}
        return bool(cfg.get("reproject_on_posture_change", False))


class RimPatchGate:
    """깊이 림 힌트는 해당 물체 깊이가 유효(`valid_depth=True`)할 때만 쓴다(무효 깊이의 높이 피크 누수 차단)."""

    @staticmethod
    def hint(detail: Optional[Mapping[str, Any]]) -> Optional[Tuple[float, float]]:
        if not detail or not bool(detail.get("valid_depth", False)):
            return None
        xy = detail.get("rim_world_xy_cm")
        if xy is None or len(xy) < 2:
            return None
        return (float(xy[0]), float(xy[1]))

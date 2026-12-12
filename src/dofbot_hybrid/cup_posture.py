"""컵 세움·뒤집힘 충돌 판정. 3D는 로봇 좌표 cm, 영상은 원본 픽셀, Mac Python 3.12."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import cv2
import numpy as np

from .oblique_shape import ShapeFit


VERTICAL_HYPOTHESES = ("standing", "inverted")
_PROFILES = {"standing": "cup_upright", "inverted": "cup_inverted"}


@dataclass(frozen=True, slots=True)
class CupPostureDecision:
    posture: str
    reason: str


@dataclass(frozen=True, slots=True)
class CupPosturePolicy:
    min_iou: float
    min_iou_margin: float
    max_hidden_frac: float
    inner_radius_fraction: float
    face_sample_grid: int
    min_sample_span_px: float
    min_median_gray: float
    closed_max_contrast: float
    open_min_contrast: float
    open_max_contrast: float

    @classmethod
    def from_config(cls, config: Mapping | None) -> CupPosturePolicy | None:
        if not config or not config.get("enabled", False):
            return None
        return cls(**{key: config[key] for key in cls.__dataclass_fields__})

    def decide(
        self, fit: ShapeFit | None, crop_bgr: np.ndarray, mask: np.ndarray,
        origin_px: tuple[int, int], project: Callable[[np.ndarray], np.ndarray],
        *, arm_occluded: bool,
    ) -> CupPostureDecision:
        """겹친 두 YOLO 자세는 실루엣과 윗면 영상이 일치할 때만 확정한다."""
        if arm_occluded or fit is None:
            return CupPostureDecision("unknown", "가림 또는 3D 근거 부족")
        if fit.family == "cyl_up" and fit.profile in _PROFILES.values() and fit.ambiguous:
            # 2026-12-12 19:44~19:48 Test2 실기: 뒤집힌 컵(바닥 플랜지가 판 위)이 3D 모호 → YOLO 세움 → 입구 안쪽 림 집기로
            # 안쪽 손가락이 막힌 바닥에 걸려 정지. 같은 장면 4장의 윗면 명암 대비 0.008~0.017(막힌 바닥 문턱 0.05 이하,
            # 열린 입구 조정셋 0.112~0.175)로 영상 단서는 뚜렷했다. 3D가 모호해도 윗면 명암이 한쪽 범위에 확실히 들면 그 자세로 정한다.
            contrast = self.face_contrast(fit, crop_bgr, mask, origin_px, project)
            if contrast is not None and contrast <= self.closed_max_contrast:
                return CupPostureDecision("inverted", f"3D 모호·윗면 막힘(명암 대비={contrast:.3f})")
            if contrast is not None and self.open_min_contrast <= contrast <= self.open_max_contrast:
                return CupPostureDecision("standing", f"3D 모호·윗면 열림(명암 대비={contrast:.3f})")
            return CupPostureDecision("unknown", f"3D 원형 모호(명암 대비={contrast})")
        if fit.ambiguous or fit.family != "cyl_up" or fit.profile not in _PROFILES.values():
            return CupPostureDecision("unknown", "3D 원형 모호")

        posture = fit.posture
        opposite = "inverted" if posture == "standing" else "standing"
        alternatives = [fit.scores.get(_PROFILES[opposite]), fit.scores.get("cup_lying")]
        if any(value is None or not np.isfinite(value) for value in alternatives):
            return CupPostureDecision("unknown", "비교할 3D 원형 점수 없음")
        if not np.isfinite((fit.iou, fit.occluded_frac)).all():
            return CupPostureDecision("unknown", "3D 원형 점수 비정상")
        margin = fit.iou - max(alternatives)
        if fit.iou < self.min_iou or fit.occluded_frac > self.max_hidden_frac or margin < self.min_iou_margin:
            return CupPostureDecision("unknown", f"3D 신뢰 부족(IoU={fit.iou:.3f}, 차={margin:.3f})")

        contrast = self.face_contrast(fit, crop_bgr, mask, origin_px, project)
        if contrast is None:
            return CupPostureDecision("unknown", "윗면을 확인할 수 없음")
        agrees = (
            contrast <= self.closed_max_contrast if posture == "inverted"
            else self.open_min_contrast <= contrast <= self.open_max_contrast
        )
        why = f"IoU={fit.iou:.3f}, 차={margin:.3f}, 윗면 명암 대비={contrast:.3f}"
        if agrees:
            return CupPostureDecision(posture, why)
        return CupPostureDecision("unknown", f"3D와 윗면 영상의 합의 부족({why})")

    def face_contrast(
        self, fit: ShapeFit, crop_bgr: np.ndarray, mask: np.ndarray,
        origin_px: tuple[int, int], project: Callable[[np.ndarray], np.ndarray],
    ) -> float | None:
        """윗면 안쪽 원판의 명암 편차를 중앙 밝기로 나눈다. 잘리거나 어두우면 보류한다."""
        x, y, _, radius, z = fit.params
        ticks = np.linspace(-1.0, 1.0, self.face_sample_grid)
        u, v = np.meshgrid(ticks, ticks)
        inside = u * u + v * v <= self.inner_radius_fraction ** 2
        xyz = np.column_stack((x + radius * u[inside], y + radius * v[inside], np.full(inside.sum(), z)))
        pixels = np.asarray(project(xyz), dtype=np.float32) - np.asarray(origin_px, dtype=np.float32)
        if not np.isfinite(pixels).all() or np.ptp(pixels, axis=0).min() < self.min_sample_span_px:
            return None
        h, w = mask.shape
        if (pixels.min(axis=0) < 0).any() or (pixels.max(axis=0) >= (w - 1, h - 1)).any():
            return None
        map_x, map_y = pixels[:, :1], pixels[:, 1:]
        if not cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST).all():
            return None
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        sampled = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR)
        low, median, high = np.percentile(sampled, (10, 50, 90))
        return float((high - low) / median) if median >= self.min_median_gray else None

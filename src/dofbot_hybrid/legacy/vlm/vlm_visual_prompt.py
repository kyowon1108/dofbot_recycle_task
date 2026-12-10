"""대상 물체의 전역 위치, 로컬 마스크와 색종이 축척을 한 장에 구성한다."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ...material_classifier import CropImage, _to_rgb
from .qwen_material_classifier import make_two_panel_crop


@dataclass(frozen=True, slots=True)
class VisualInputs:
    crop_bgr: CropImage
    scene_bgr: np.ndarray | None = None
    bbox_px: tuple[int, int, int, int] | None = None
    mask_in_crop: np.ndarray | None = None
    dimensions_cm: tuple[float, float, float] | None = None


class VisualPromptBuilder:
    """같은 대상의 전역 위치와 로컬 질감만 함께 표시한다."""

    @staticmethod
    def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
        h, w = image.shape[:2]
        scale = min(width / w, height / h)
        return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    def build(self, visual: VisualInputs) -> tuple[Image.Image, str]:
        rgb = _to_rgb(visual.crop_bgr)
        crop = np.asarray(rgb)[..., ::-1].copy()
        local = make_two_panel_crop(crop, visual.mask_in_crop)
        paired = local is not crop
        local = self._fit(local, 384 if paired else 192, 192)
        context = ("Local panels: gray-masked foreground, then original crop with green target contour."
                   if paired else "Local crop shows the target.")
        if visual.scene_bgr is not None and visual.bbox_px is not None and visual.scene_bgr.size:
            scene = visual.scene_bgr.copy()
            x1, y1, x2, y2 = visual.bbox_px
            if paired:
                mask = np.ascontiguousarray(visual.mask_in_crop, dtype=np.uint8)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(scene, contours, -1, (0, 0, 255), 5, offset=(x1, y1))
            else:
                cv2.rectangle(scene, (x1, y1), (x2 - 1, y2 - 1), (0, 0, 255), 5)
            cv2.putText(scene, "1", (max(0, x1 - 18), max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (0, 0, 255), 3)
            wide = self._fit(scene, 320, 216)
            h = max(wide.shape[0], local.shape[0])
            canvas = np.full((h, wide.shape[1] + 4 + local.shape[1], 3), 114, dtype=np.uint8)
            for tile, x in ((wide, 0), (local, wide.shape[1] + 4)):
                y = (h - tile.shape[0]) // 2
                canvas[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
            local = canvas
            context = "Left: workspace, red mark 1 is the target; colored placement squares are 5 × 5 cm. " + context
        if visual.dimensions_cm is not None and all(math.isfinite(x) and x > 0 for x in visual.dimensions_cm):
            w, l, h = visual.dimensions_cm
            context += f" Approximate target dimensions (w × l × h): {w:.1f} × {l:.1f} × {h:.1f} cm."
        return _to_rgb(local), context

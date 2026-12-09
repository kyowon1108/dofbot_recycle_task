"""격리 Phase 2 YOLOE-26m Prompt-Free + SAM 2.1 Tiny 마스크 정제 모듈."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("YOLO_OFFLINE", "1")

import cv2
import numpy as np
import torch
from ultralytics import SAM, YOLOE
from ultralytics.utils.ops import scale_masks

from dofbot_hybrid.config import PACKAGE_ROOT
from .nadir_geometry import NADIR_H, NADIR_W

WEIGHTS_DIR = PACKAGE_ROOT / "experiments" / "20261208_open_world_engine" / "weights"


def _resolve_weight(filename: str) -> Path:
    """`models/open_world/<filename>`을 우선 찾고 없으면 실험 `weights/` 경로를 사용한다."""
    prod = PACKAGE_ROOT / "models" / "open_world" / filename
    if prod.is_file():
        return prod
    return WEIGHTS_DIR / filename


DEFAULT_YOLOE_WEIGHTS = _resolve_weight("yoloe-26m-seg-pf.pt")
DEFAULT_SAM_WEIGHTS = _resolve_weight("sam2.1_t.pt")


@dataclass
class RawYoloeMask:
    """Virtual Nadir 공간의 YOLOE Prompt-Free 원시 인스턴스 제안."""

    mask_nadir: np.ndarray  # (NADIR_H, NADIR_W) bool
    confidence: float
    cls_name: str
    box_xyxy: Tuple[float, float, float, float]
    area_px: int


def _pick_device(preferred: Optional[str] = None) -> str:
    if preferred:
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class YoloePromptFreeProposer:
    """YOLOE-26m Prompt-Free(4,585 클래스) 기반 조명 불변 오픈월드 물체 제안기."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        *,
        device: Optional[str] = None,
        imgsz: int = 640,
        conf: float = 0.08,
        iou: float = 0.55,
        min_area_px: int = 180,
        max_area_px: int = 26000,
        min_work_frac: float = 0.45,
        max_box_w: int = 340,
        max_box_h: int = 260,
    ) -> None:
        wpath = Path(weights_path or DEFAULT_YOLOE_WEIGHTS)
        if not wpath.is_file():
            raise FileNotFoundError(f"로컬 YOLOE 가중치 파일이 없습니다: {wpath}")
        self.weights_path = wpath
        self.device = _pick_device(device)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.min_area_px = int(min_area_px)
        self.max_area_px = int(max_area_px)
        self.min_work_frac = float(min_work_frac)
        self.max_box_w = int(max_box_w)
        self.max_box_h = int(max_box_h)
        self.model = YOLOE(str(wpath))

    def propose(
        self,
        nadir_bgr: np.ndarray,
        work_mask: np.ndarray,
        *,
        clip_mask: Optional[np.ndarray] = None,
        deadline_monotonic: Optional[float] = None,
    ) -> Tuple[List[RawYoloeMask], float]:
        t0 = time.perf_counter()
        if deadline_monotonic is not None and (float(deadline_monotonic) - time.monotonic()) <= 0.8:
            raise TimeoutError("YOLOE 마감 초과")
        try:
            results = self.model.predict(
                nadir_bgr,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )
            if self.device == "mps":
                torch.mps.synchronize()
        except Exception:
            if deadline_monotonic is not None and (float(deadline_monotonic) - time.monotonic()) <= 1.0:
                raise TimeoutError("YOLOE CPU 폴백 전 마감 초과")
            self.device = "cpu"
            results = self.model.predict(
                nadir_bgr,
                imgsz=self.imgsz,
                conf=self.conf,
                iou=self.iou,
                device="cpu",
                verbose=False,
            )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not results or results[0].masks is None or results[0].boxes is None or len(results[0].boxes) == 0:
            return [], dt_ms

        res = results[0]
        scaled = (scale_masks(res.masks.data.unsqueeze(0), (NADIR_H, NADIR_W))[0] > 0.5).cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)

        raw_masks: List[RawYoloeMask] = []
        for idx in range(len(boxes)):
            mask = scaled[idx]
            area = int(mask.sum())
            if area < self.min_area_px or area > self.max_area_px:
                continue
            x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
            if (x2 - x1) > self.max_box_w or (y2 - y1) > self.max_box_h:
                continue
            work_frac = float((mask & work_mask).sum()) / float(max(1, area))
            if work_frac < self.min_work_frac:
                continue
            effective_clip = work_mask if clip_mask is None else clip_mask
            clipped = mask & effective_clip
            c_area = int(clipped.sum())
            if c_area < self.min_area_px:
                continue
            cls_name = str(self.model.names.get(int(clss[idx]), f"cls_{clss[idx]}"))
            raw_masks.append(
                RawYoloeMask(
                    mask_nadir=clipped,
                    confidence=float(confs[idx]),
                    cls_name=cls_name,
                    box_xyxy=(x1, y1, x2, y2),
                    area_px=c_area,
                )
            )
        return raw_masks, dt_ms


class Sam2Refiner:
    """조건부 SAM 2.1 Tiny 마스크 정제기 (거대 매트 번짐 안전 가드 포함)."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        *,
        device: Optional[str] = None,
        max_area_px: int = 26000,
        min_work_frac: float = 0.60,
        min_iou: float = 0.30,
        min_area_ratio: float = 0.35,
        max_area_ratio: float = 2.20,
    ) -> None:
        wpath = Path(weights_path or DEFAULT_SAM_WEIGHTS)
        if not wpath.is_file():
            raise FileNotFoundError(f"로컬 SAM 2.1 가중치 파일이 없습니다: {wpath}")
        self.weights_path = wpath
        self.device = _pick_device(device)
        self.max_area_px = int(max_area_px)
        self.min_work_frac = float(min_work_frac)
        self.min_iou = float(min_iou)
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.model = SAM(str(wpath))

    @staticmethod
    def _build_prompts(init_mask: np.ndarray, work_mask: np.ndarray) -> Tuple[List[float], List[List[float]], List[int]]:
        ys, xs = np.where(init_mask)
        x1 = max(0.0, float(xs.min()) - 4.0)
        y1 = max(0.0, float(ys.min()) - 4.0)
        x2 = min(float(NADIR_W - 1), float(xs.max()) + 4.0)
        y2 = min(float(NADIR_H - 1), float(ys.max()) + 4.0)
        box = [x1, y1, x2, y2]

        # 전경 내부 거리변환 최대점 1개 + 외곽 12px 링의 배경 음수점 2~4개
        dist = cv2.distanceTransform(init_mask.astype(np.uint8), cv2.DIST_L2, 5)
        py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
        pts: List[List[float]] = [[float(px), float(py)]]
        lbls: List[int] = [1]

        ring_out = (cv2.dilate(init_mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & (
            cv2.dilate(init_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
        ) & work_mask
        cand_ys, cand_xs = np.where(ring_out)
        if len(cand_xs) >= 4:
            # 상·하·좌·우 사분위 근처 4개 음수점 샘플
            idxs = [0, len(cand_xs) // 3, (2 * len(cand_xs)) // 3, len(cand_xs) - 1]
            for j in idxs:
                pts.append([float(cand_xs[j]), float(cand_ys[j])])
                lbls.append(0)
        return box, pts, lbls

    def validate_candidate(
        self,
        sam_mask: np.ndarray,
        init_mask: np.ndarray,
        work_mask: np.ndarray,
        sheet_union_mask: Optional[np.ndarray] = None,
    ) -> Tuple[bool, np.ndarray]:
        """SAM 출력이 거대 테이블 번짐이나 빈 색종이 확장이 아닌지 검증한다."""
        init_area = int(init_mask.sum())
        if init_area <= 0:
            return False, init_mask
        sam_b = sam_mask.astype(bool)
        raw_area = int(sam_b.sum())
        if raw_area <= 0 or raw_area > self.max_area_px:
            return False, init_mask
        work_frac = float((sam_b & work_mask).sum()) / float(max(1, raw_area))
        if work_frac < self.min_work_frac:
            return False, init_mask
        sam_clip = sam_b & work_mask
        sam_area = int(sam_clip.sum())
        ratio = float(sam_area) / float(max(1, init_area))
        if ratio < self.min_area_ratio or ratio > self.max_area_ratio:
            return False, init_mask
        inter = int((sam_clip & init_mask).sum())
        union = int((sam_clip | init_mask).sum())
        iou = float(inter) / float(max(1, union))
        if iou < self.min_iou:
            return False, init_mask

        if sheet_union_mask is not None:
            init_sh = float((init_mask & sheet_union_mask).sum()) / float(max(1, init_area))
            sam_sh = float((sam_clip & sheet_union_mask).sum()) / float(max(1, sam_area))
            if sam_sh > 0.68 and init_sh < 0.45:
                return False, init_mask
        return True, sam_clip

    def refine_mask(
        self,
        nadir_bgr: np.ndarray,
        init_mask: np.ndarray,
        work_mask: np.ndarray,
        sheet_union_mask: Optional[np.ndarray] = None,
        *,
        deadline_monotonic: Optional[float] = None,
    ) -> Tuple[np.ndarray, bool, float]:
        t0 = time.perf_counter()
        if int(init_mask.sum()) < 80:
            return init_mask, False, 0.0
        if deadline_monotonic is not None and (float(deadline_monotonic) - time.monotonic()) <= 1.0:
            return init_mask, False, 0.0
        box, pts, lbls = self._build_prompts(init_mask, work_mask)
        try:
            res = self.model.predict(
                nadir_bgr,
                bboxes=[box],
                points=[pts],
                labels=[lbls],
                device=self.device,
                verbose=False,
            )
            if self.device == "mps":
                torch.mps.synchronize()
        except Exception:
            if deadline_monotonic is not None and (float(deadline_monotonic) - time.monotonic()) <= 1.0:
                return init_mask, False, round((time.perf_counter() - t0) * 1000.0, 2)
            self.device = "cpu"
            res = self.model.predict(
                nadir_bgr,
                bboxes=[box],
                points=[pts],
                labels=[lbls],
                device="cpu",
                verbose=False,
            )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not res or res[0].masks is None or len(res[0].masks.data) == 0:
            return init_mask, False, dt_ms

        raw_m = res[0].masks.data[0].cpu().numpy() > 0.5
        if raw_m.shape != (NADIR_H, NADIR_W):
            raw_m = cv2.resize(raw_m.astype(np.uint8), (NADIR_W, NADIR_H), interpolation=cv2.INTER_NEAREST) > 0
        ok, clean = self.validate_candidate(raw_m, init_mask, work_mask, sheet_union_mask)
        return (clean if ok else init_mask), ok, dt_ms

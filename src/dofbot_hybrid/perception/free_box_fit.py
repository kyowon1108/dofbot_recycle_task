"""치수를 고정하지 않는 3D 직육면체 맞춤(카메라 보정 투영 기반).

사선 카메라는 상자의 윗면과 옆면을 함께 보므로, 마스크를 바닥(z=0)에 투영한 발자국은 실제 윗면보다 넓다.
2026-12-12 Picnic 종이팩: 발자국 짧은 변 6.7cm(집게 최대 열림 5.82cm 초과로 계획 불가)였지만 사용자 실측 윗면 폭은 4.3cm.
여기서는 (폭, 길이, 높이)를 격자로 바꿔 가며 `live_detector._fit_box_3d_pose`(보정 행렬로 직육면체 8꼭짓점을 영상에
투영해 마스크와 IoU 최대화)로 맞추고, 거친 격자 → 상위 후보 주변 세밀 격자 순으로 찾는다.

한 장 사진에서는 폭과 높이가 서로 바뀌어도 비슷하게 맞는다(같은 Picnic에서 폭 4.0~5.5cm가 IoU 0.94~0.96).
그래서 최고 IoU와 `tie_iou` 이내인 해들 중 가장 넓은 폭을 집기용 폭(`grasp_width_cm`)으로 쓴다(집게를 덜 열어 치는 쪽보다
안전한 쪽).
"""

from __future__ import annotations

import itertools
import logging
import math
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

# 같은 자리·같은 크기 마스크의 맞춤 결과 재사용(정지한 물체를 스캔마다 다시 맞추지 않는다). 키: 마스크 중심 6px·면적 5% 단위.
_FIT_CACHE: "OrderedDict[Tuple[Any, ...], Optional[FreeBoxFit]]"


@dataclass(frozen=True)
class FreeBoxFit:
    width_cm: float  # 최고 IoU 해의 짧은 변(바닥면)
    length_cm: float
    height_cm: float
    cx_cm: float
    cy_cm: float
    yaw_deg: float  # 짧은 변(집게 닫는) 방향, 로봇 xy 기준
    iou: float
    grasp_width_cm: float  # 최고 IoU − tie_iou 이내 해 중 가장 넓은 폭
    n_tied: int


_FIT_CACHE = OrderedDict()
_FIT_CACHE_MAX = 64


def _cache_key(poly_px: np.ndarray, cfg: Mapping[str, Any]) -> Tuple[Any, ...]:
    pts = np.asarray(poly_px, dtype=np.float32).reshape(-1, 2)
    area = max(float(abs(cv2.contourArea(pts))), 1.0)
    return (int(round(float(pts[:, 0].mean()) / 6.0)), int(round(float(pts[:, 1].mean()) / 6.0)),
            int(round(math.log(area) / math.log(1.05))), tuple(cfg.get("height_range_cm", ())))


def _frange(lo: float, hi: float, step: float) -> List[float]:
    n = int(math.floor((hi - lo) / step + 1e-6))
    return [round(lo + i * step, 3) for i in range(n + 1)]


def fit_free_box(
    poly_px: np.ndarray,
    pixel_to_robot_fn: Callable[..., np.ndarray],
    robot_to_pixel_fn: Callable[[np.ndarray], np.ndarray],
    cfg: Mapping[str, Any],
) -> Optional[FreeBoxFit]:
    """마스크 다각형(px)에 치수 자유 직육면체를 맞춘다. 맞춤 실패·IoU 부족이면 None."""
    key = _cache_key(poly_px, cfg)
    if key in _FIT_CACHE:
        _FIT_CACHE.move_to_end(key)
        return _FIT_CACHE[key]
    fit = _fit_free_box_uncached(poly_px, pixel_to_robot_fn, robot_to_pixel_fn, cfg)
    _FIT_CACHE[key] = fit
    while len(_FIT_CACHE) > _FIT_CACHE_MAX:
        _FIT_CACHE.popitem(last=False)
    return fit


def _fit_free_box_uncached(
    poly_px: np.ndarray,
    pixel_to_robot_fn: Callable[..., np.ndarray],
    robot_to_pixel_fn: Callable[[np.ndarray], np.ndarray],
    cfg: Mapping[str, Any],
) -> Optional[FreeBoxFit]:
    from ..live_detector import _fit_box_3d_pose, _prepare_cuboid_obs_grid  # 지연 import(순환 방지)

    prep = _prepare_cuboid_obs_grid(np.asarray(poly_px, dtype=float))
    if prep is None:
        return None
    pts_obs, obs_bool, obs_area, x0, y0, sx, sy = prep
    w_lo, w_hi = (float(v) for v in cfg.get("width_range_cm", (2.0, 8.0)))
    l_lo, l_hi = (float(v) for v in cfg.get("length_range_cm", (4.0, 18.0)))
    h_lo, h_hi = (float(v) for v in cfg.get("height_range_cm", (1.5, 10.0)))
    cw, cl, ch = (float(v) for v in cfg.get("coarse_step_cm", (1.0, 2.0, 1.5)))
    top_k = int(cfg.get("refine_top_k", 3))
    tie = float(cfg.get("tie_iou", 0.01))
    init_cache: Dict[float, Tuple[float, float]] = {}
    evals: Dict[Tuple[float, float, float], Tuple[float, float, float, float]] = {}

    def _eval(w: float, l: float, h: float) -> None:
        key = (round(w, 3), round(l, 3), round(h, 3))
        if key in evals or w > l or not (w_lo <= w <= w_hi and l_lo <= l <= l_hi and h_lo <= h <= h_hi):
            return
        if h not in init_cache:
            rob = np.asarray(pixel_to_robot_fn(pts_obs, z_cm=0.5 * h), dtype=float)
            if len(rob) < 3 or not np.all(np.isfinite(rob)):
                init_cache[h] = (float("nan"), float("nan"))
            else:
                rect = cv2.minAreaRect(rob.astype(np.float32))
                init_cache[h] = (float(rect[0][0]), float(rect[0][1]))
        init = init_cache[h]
        if not all(math.isfinite(v) for v in init):
            return
        evals[key] = _fit_box_3d_pose(obs_bool, obs_area, x0, y0, sx, sy, w, l, h, init, robot_to_pixel_fn)

    for w, l, h in itertools.product(_frange(w_lo, w_hi, cw), _frange(l_lo, l_hi, cl), _frange(h_lo, h_hi, ch)):
        _eval(w, l, h)
    steps = (cw, cl, ch)
    for _ in range(int(cfg.get("refine_rounds", 2))):  # 세밀 격자(간격 절반씩)
        steps = tuple(0.5 * s for s in steps)
        best = sorted(evals.items(), key=lambda kv: -kv[1][0])[:top_k]
        for (w, l, h), _ in best:
            for dw, dl, dh in itertools.product((-1, 0, 1), repeat=3):
                _eval(round(w + dw * steps[0], 3), round(l + dl * steps[1], 3), round(h + dh * steps[2], 3))
    if not evals:
        return None
    (bw, bl, bh), (biou, bx, by, byaw) = max(evals.items(), key=lambda kv: kv[1][0])
    if biou < float(cfg.get("min_iou", 0.85)):
        return None
    tied = [k for k, v in evals.items() if v[0] >= biou - tie]
    yr = math.radians(byaw)
    return FreeBoxFit(
        width_cm=round(bw, 2), length_cm=round(bl, 2), height_cm=round(bh, 2), cx_cm=round(bx, 2), cy_cm=round(by, 2),
        yaw_deg=round(math.degrees(math.atan2(math.sin(yr), math.cos(yr))), 2), iou=round(float(biou), 4),
        grasp_width_cm=round(max(k[0] for k in tied), 2), n_tied=len(tied),
    )


def box_footprint_cm(fit: FreeBoxFit) -> List[List[float]]:
    """맞춘 직육면체 바닥면 네 꼭짓점(로봇 xy cm)."""
    yr = math.radians(fit.yaw_deg)
    c, s = math.cos(yr), math.sin(yr)
    hw, hl = 0.5 * fit.width_cm, 0.5 * fit.length_cm
    return [[round(fit.cx_cm + lx * c - ly * s, 2), round(fit.cy_cm + lx * s + ly * c, 2)]
            for lx, ly in ((-hw, -hl), (hw, -hl), (hw, hl), (-hw, hl))]


def refit_boxes(
    batch: Any,
    pixel_to_robot_fn: Callable[..., np.ndarray],
    robot_to_pixel_fn: Callable[[np.ndarray], np.ndarray],
    cfg: Mapping[str, Any],
    *,
    track_ids: Optional[Sequence[int]] = None,
) -> None:
    """상자형 물체의 발자국 치수를 치수 자유 직육면체 맞춤으로 바로잡는다(제자리 수정).

    대상: `track_ids`(관문 불통과로 상자로 다시 분류된 물체) + 종이 누움·세움 중 발자국 짧은 변이 `width_trigger_cm`
    (집게 최대 열림 − 여유) 이상인 물체(Task1 규격 물체는 제외, 그쪽은 규격 맞춤이 이미 있다).
    """
    if not cfg or not cfg.get("enabled", False):
        return
    trigger = float(cfg.get("width_trigger_cm", 5.3))
    want = set(int(t) for t in (track_ids or ()))
    for i, obj in enumerate(list(batch.objects)):
        tid = int(obj.track_id)
        boxlike = obj.material == "paper" and obj.posture in ("lying", "standing") and obj.kind in ("", "carton")
        if not boxlike or getattr(obj, "known_object", ""):
            continue
        if tid not in want and float(obj.width_cm) < trigger:
            continue
        poly = batch.masks_px.get(tid)
        if poly is None or len(poly) < 3:
            continue
        # 상자 실루엣은 볼록하다 → 마스크 윤곽의 홈(열린 팩 윗면 등)은 상자가 아니므로 볼록 껍질로 맞춘다.
        hull = cv2.convexHull(np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)).reshape(-1, 2)
        try:
            # 누움·세움을 둘 다 맞춰 자세도 잰다. IoU 차가 posture_keep_iou 이내면 검출기 자세를 따른다.
            fits: Dict[str, Optional[FreeBoxFit]] = {}
            for pos in ("lying", "standing"):
                cfg_obj = dict(cfg)
                if pos == "standing":
                    cfg_obj["height_range_cm"] = cfg.get("standing_height_range_cm", cfg.get("height_range_cm"))
                fits[pos] = fit_free_box(hull, pixel_to_robot_fn, robot_to_pixel_fn, cfg_obj)
        except Exception as exc:  # 맞춤 오류로 판을 멈추지 않는다(기존 치수 유지).
            LOGGER.warning("치수 자유 직육면체 맞춤 실패 #%s: %s", tid, exc)
            continue
        keep = float(cfg.get("posture_keep_iou", 0.02))
        mine, other_pos = obj.posture, ("standing" if obj.posture == "lying" else "lying")
        fit, posture = fits.get(mine), mine
        alt = fits.get(other_pos)
        alt_plausible = alt is not None and (other_pos == "lying" or alt.height_cm > alt.length_cm)  # 세움 = 높이가 바닥 긴 변보다 큼
        if alt_plausible and (fit is None or alt.iou > fit.iou + keep):
            fit, posture = alt, other_pos
        if fit is None:
            batch.latent_notes.append(f"#{tid} 치수 자유 직육면체: IoU 부족 → 기존 치수 {obj.width_cm:.1f}x{obj.length_cm:.1f}cm 유지")
            continue
        # 누움·세움 모두 맞춤 바닥면(폭×길이)이 발자국, 높이는 그대로다(세운 상자는 standing_height_range_cm로 찾는다).
        new_w, new_l, new_h = fit.grasp_width_cm, max(fit.length_cm, fit.grasp_width_cm), fit.height_cm
        batch.objects[i] = replace(obj, x_cm=fit.cx_cm, y_cm=fit.cy_cm, width_cm=new_w, length_cm=new_l,
                                   height_cm=new_h, grasp_yaw_deg=fit.yaw_deg, posture=posture)
        batch.footprints_cm[tid] = box_footprint_cm(replace(fit, width_cm=new_w, length_cm=new_l))
        batch.latent_notes.append(
            f"#{tid} 치수 자유 직육면체(보정 투영): {obj.posture} {obj.width_cm:.1f}x{obj.length_cm:.1f}x{obj.height_cm:.1f} → "
            f"{posture} {new_w:.1f}x{new_l:.1f}x{new_h:.1f}cm (최고 IoU {fit.iou:.3f}, 동률 {fit.n_tied}개 중 최대 폭, "
            f"yaw {fit.yaw_deg:.0f}°; 누움 IoU {fits['lying'].iou if fits.get('lying') else float('nan'):.3f}, "
            f"세움 IoU {fits['standing'].iou if fits.get('standing') else float('nan'):.3f})")

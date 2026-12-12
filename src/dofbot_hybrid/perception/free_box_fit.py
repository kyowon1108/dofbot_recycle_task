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


# ---- 종이팩 크기 후보 맞춤 + 크기 고정(Task2 처음 보는 종이팩) ----------------------------------------------------------
# 2026-12-12 Task2 녹화 6장(052546~052811, 같은 자리에 정지한 피크닉 팩, 영상 거의 동일): 치수 자유 맞춤은 YOLO 윤곽이
# 장면마다 조금 달라지는 것을 그대로 따라가 높이 2.75~8.75cm·중심 y 15.63~18.25cm로 흔들렸다. 보라 팩처럼 크기를 고정하고
# 위치·방향·자세만 맞추면 중심 y 17.73~18.07cm로 줄었다(오프라인). 그래서 (1) 종이팩다운 모양(긴 변 ≥ 중간 변×1.8)의
# 크기 후보만 맞추고 (2) 한 번 고른 크기는 그 자리 물체에 고정해 다음 사진부터 위치·방향·자세만 맞춘다.
_CARTON_LOCKS: List[Dict[str, Any]] = []
_CARTON_LOCKS_MAX = 32


def reset_carton_locks() -> None:
    """크기 고정 기억을 비운다(새 판 시작·테스트용)."""
    _CARTON_LOCKS.clear()


@dataclass(frozen=True)
class CartonFit:
    posture: str  # "standing" | "lying"
    width_cm: float  # 발자국 짧은 변(집게 닫는 방향)
    length_cm: float  # 발자국 긴 변
    height_cm: float
    cx_cm: float
    cy_cm: float
    yaw_deg: float
    iou: float
    size_cm: Tuple[float, float, float]  # 정렬한 팩 세 변(짧은→긴)
    locked: bool  # 고정된 크기를 썼는지


def _carton_catalog(cc: Mapping[str, Any], step: float) -> List[Tuple[float, float, float]]:
    s_lo, s_hi = (float(v) for v in cc.get("short_range_cm", (3.0, 6.5)))
    m_lo, m_hi = (float(v) for v in cc.get("mid_range_cm", (3.0, 6.5)))
    l_lo, l_hi = (float(v) for v in cc.get("long_range_cm", (9.0, 13.5)))
    ratio = float(cc.get("min_long_to_mid", 1.8))
    return [(a, b, c) for a in _frange(s_lo, s_hi, step) for b in _frange(m_lo, m_hi, step)
            for c in _frange(l_lo, l_hi, step) if a <= b and c >= ratio * b]


def _fit_carton_sizes(
    prep: Tuple[Any, ...],
    sizes: Sequence[Tuple[float, float, float]],
    pixel_to_robot_fn: Callable[..., np.ndarray],
    robot_to_pixel_fn: Callable[[np.ndarray], np.ndarray],
    all_out: Optional[List[Tuple[float, Tuple[float, float, float], Tuple[float, ...]]]] = None,
) -> Dict[str, Tuple[float, Tuple[float, float, float], Tuple[float, float, float, float, float, float]]]:
    """크기 후보마다 세움·누움(넓은 면)·누움(좁은 면) 3가설을 맞춰 자세(세움/누움)별 최고 해를 돌려준다.

    반환: {"standing"|"lying": (iou, size(짧→긴), (바닥 짧은 변, 바닥 긴 변, 높이, cx, cy, yaw))}.
    """
    from ..live_detector import _fit_box_3d_pose  # 지연 import(순환 방지)

    pts_obs, obs_bool, obs_area, x0, y0, sx, sy = prep
    init_cache: Dict[float, Optional[Tuple[float, float]]] = {}
    best: Dict[str, Tuple[float, Tuple[float, float, float], Tuple[float, float, float, float, float, float]]] = {}
    for size in sizes:
        a, b, c = sorted(float(v) for v in size)
        for label, wb, lb, hb in (("standing", a, b, c), ("lying", b, c, a), ("lying", a, c, b)):
            if hb not in init_cache:
                rob = np.asarray(pixel_to_robot_fn(pts_obs, z_cm=0.5 * hb), dtype=float)
                if len(rob) < 3 or not np.all(np.isfinite(rob)):
                    init_cache[hb] = None
                else:
                    rect = cv2.minAreaRect(rob.astype(np.float32))
                    init_cache[hb] = (float(rect[0][0]), float(rect[0][1]))
            init = init_cache[hb]
            if init is None:
                continue
            iou, bx, by, byaw = _fit_box_3d_pose(obs_bool, obs_area, x0, y0, sx, sy, wb, lb, hb, init, robot_to_pixel_fn)
            entry = (float(iou), (a, b, c), (wb, lb, hb, float(bx), float(by), float(byaw)))
            if all_out is not None:
                all_out.append(entry)
            if label not in best or iou > best[label][0]:
                best[label] = entry
    return best


def fit_carton(
    poly_px: np.ndarray,
    detector_posture: str,
    pixel_to_robot_fn: Callable[..., np.ndarray],
    robot_to_pixel_fn: Callable[[np.ndarray], np.ndarray],
    cfg: Mapping[str, Any],
) -> Optional[CartonFit]:
    """종이팩 윤곽에 크기 후보(또는 그 자리에 고정된 크기)로 직육면체를 맞춘다. 맞춤 부족이면 None.

    자세는 검출기(YOLO) 자세를 따르되, 다른 자세 IoU가 `posture_keep_iou`보다 크게 높을 때만 바꾼다(세움은 높이가
    바닥 긴 변보다 클 때만이라는 기존 규칙과 같다: 세움 가설은 정의상 그렇다).
    """
    cc = dict(cfg.get("carton_catalog") or {})
    from ..live_detector import _prepare_cuboid_obs_grid  # 지연 import(순환 방지)

    prep = _prepare_cuboid_obs_grid(np.asarray(poly_px, dtype=float))
    if prep is None:
        return None
    keep = float(cfg.get("posture_keep_iou", 0.02))
    min_iou = float(cc.get("min_iou", 0.8))
    lock_r = float(cc.get("lock_radius_cm", 3.0))
    relock = float(cc.get("relock_below_iou", 0.85))

    def _choose(res: Mapping[str, Any]) -> Optional[Tuple[str, Any]]:
        if not res:
            return None
        mine = "standing" if detector_posture == "standing" else "lying"
        other = "lying" if mine == "standing" else "standing"
        pick = mine if mine in res else other
        if other in res and (pick == other or res[other][0] > res[mine][0] + keep):
            pick = other
        return pick, res[pick]

    # 1) 그 자리에 고정된 크기가 있으면 그 크기로만 맞춘다.
    rough = np.asarray(pixel_to_robot_fn(prep[0], z_cm=0.0), dtype=float)
    rx, ry = (float(rough[:, 0].mean()), float(rough[:, 1].mean())) if len(rough) else (float("nan"), float("nan"))
    lock = None
    for ent in _CARTON_LOCKS:
        if math.hypot(ent["xy"][0] - rx, ent["xy"][1] - ry) <= lock_r:
            lock = ent
            break
    chosen = None
    used_lock = False
    if lock is not None:
        chosen = _choose(_fit_carton_sizes(prep, [lock["size"]], pixel_to_robot_fn, robot_to_pixel_fn))
        used_lock = chosen is not None and chosen[1][0] >= relock
    # 2) 고정이 없거나 고정 크기가 잘 안 맞으면(물체가 밀렸거나 윤곽이 크게 바뀜) 후보 전체를 거친→세밀 순으로 맞춘다.
    if not used_lock:
        step = float(cc.get("step_cm", 0.5))
        coarse_all: List[Tuple[float, Tuple[float, float, float], Tuple[float, ...]]] = []
        coarse = _fit_carton_sizes(prep, _carton_catalog(cc, 2.0 * step), pixel_to_robot_fn, robot_to_pixel_fn,
                                   all_out=coarse_all)
        # 폭·높이가 서로 바뀌어도 비슷하게 맞으므로 최고 해 하나가 아니라 상위 여러 크기 주변을 다듬는다
        # (2026-12-12 BR 팩 044444: 최고 해 주변만 다듬으면 6.0x11x3.0(IoU 0.945), 전체 후보 최고는 5.5x11x4.0(0.952)).
        top = sorted({e[1]: e for e in coarse_all}.values(), key=lambda e: -e[0])[:int(cc.get("refine_top_k", 6))]
        near: List[Tuple[float, float, float]] = []
        for _iou, (a, b, c), _ in top:
            near += [(a + da, b + db, c + dc) for da in (-step, 0.0, step) for db in (-step, 0.0, step)
                     for dc in (-step, 0.0, step)]
        allowed = set(_carton_catalog(cc, step))
        fine = _fit_carton_sizes(prep, sorted({tuple(round(v, 3) for v in s) for s in near} & allowed),
                                 pixel_to_robot_fn, robot_to_pixel_fn)
        merged = dict(coarse)
        for k, v in fine.items():
            if k not in merged or v[0] > merged[k][0]:
                merged[k] = v
        cat_choice = _choose(merged)
        # 고정 크기가 이 사진에서 조금 덜 맞을 뿐이면(후보 최고보다 0.03 이내) 고정을 유지한다.
        if chosen is not None and cat_choice is not None and cat_choice[1][0] <= chosen[1][0] + 0.03:
            used_lock = True
        else:
            chosen = cat_choice
    if chosen is None:
        return None
    posture, (iou, size, (wb, lb, hb, bx, by, byaw)) = chosen
    if iou < min_iou:
        return None
    if lock is None:
        # 고정 기억은 윤곽의 바닥(z=0) 투영 중심으로 찾는다(맞춤 중심이 아니라 같은 기준끼리 비교).
        _CARTON_LOCKS.append({"xy": (rx, ry), "size": size, "iou": iou})
        del _CARTON_LOCKS[:-_CARTON_LOCKS_MAX]
    else:
        lock["xy"] = (rx, ry)
        if not used_lock:
            lock["size"], lock["iou"] = size, iou
    yr = math.radians(byaw)
    return CartonFit(posture=posture, width_cm=round(wb, 2), length_cm=round(lb, 2), height_cm=round(hb, 2),
                     cx_cm=round(bx, 2), cy_cm=round(by, 2),
                     yaw_deg=round(math.degrees(math.atan2(math.sin(yr), math.cos(yr))), 2), iou=round(iou, 4),
                     size_cm=tuple(round(v, 2) for v in size), locked=used_lock)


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
    skip_catalog_ids: Optional[Sequence[int]] = None,
) -> None:
    """상자형 물체의 발자국 치수를 치수 자유 직육면체 맞춤으로 바로잡는다(제자리 수정).

    `skip_catalog_ids`: 음료 종이팩 크기 후보표를 건너뛰고 치수 자유 맞춤만 쓸 물체(과자봉지 크기 검사로 상자가 된 물체:
    후보표 최대 크기보다 커서 2026-12-12 21:40 23cm 과자상자가 13.5cm 팩으로 잘못 맞춰짐).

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
        if dict(cfg.get("carton_catalog") or {}).get("enabled", False) and tid not in set(int(t) for t in (skip_catalog_ids or ())):
            try:
                cf = fit_carton(hull, obj.posture, pixel_to_robot_fn, robot_to_pixel_fn, cfg)
            except Exception as exc:  # 맞춤 오류로 판을 멈추지 않는다(아래 치수 자유 맞춤으로 넘어간다).
                LOGGER.warning("종이팩 크기 후보 맞춤 실패 #%s: %s", tid, exc)
                cf = None
            if cf is not None:
                batch.objects[i] = replace(obj, x_cm=cf.cx_cm, y_cm=cf.cy_cm, width_cm=cf.width_cm, length_cm=cf.length_cm,
                                           height_cm=cf.height_cm, grasp_yaw_deg=cf.yaw_deg, posture=cf.posture)
                batch.footprints_cm[tid] = box_footprint_cm(FreeBoxFit(
                    width_cm=cf.width_cm, length_cm=cf.length_cm, height_cm=cf.height_cm, cx_cm=cf.cx_cm, cy_cm=cf.cy_cm,
                    yaw_deg=cf.yaw_deg, iou=cf.iou, grasp_width_cm=cf.width_cm, n_tied=1))
                batch.latent_notes.append(
                    f"#{tid} 종이팩 크기 {'고정' if cf.locked else '후보 맞춤'}: {obj.posture} "
                    f"{obj.width_cm:.1f}x{obj.length_cm:.1f}x{obj.height_cm:.1f} → {cf.posture} "
                    f"{cf.width_cm:.1f}x{cf.length_cm:.1f}x{cf.height_cm:.1f}cm (팩 {cf.size_cm}, IoU {cf.iou:.3f}, "
                    f"중심 ({cf.cx_cm:.1f},{cf.cy_cm:.1f}), yaw {cf.yaw_deg:.0f}°)")
                continue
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

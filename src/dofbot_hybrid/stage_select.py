"""단계 2: 대상 선택. live_map 물체 목록에서 이번에 집을 후보를 고르고 순서를 매긴다.

순서(`select_candidates`):
  2-1 `_resolve_materials`: 재질 확정. YOLO 고신뢰 색종이 재질은 그대로 쓰고, YOLO `other`·저신뢰만 VLM에 묻는다.
      VLM이 보류하면 YOLO 색종이 재질로 돌아가고(`other`는 제외), 다른 재질 답은 `vision.json`의 `vlm_override`를 따른다.
      실측(experiments/20261208_object_card/README.md): 실기 33크롭 YOLO 라벨 32/33, Qwen2.5-VL-3B 재판정 14/33 →
      VLM이 YOLO 라벨을 망치지 못하게 한다. 같은 판의 같은 자리 물체는 VLM 답을 `vlm_cache`로 재사용한다.
  2-2 `_rank_by_blocking`: 자기 색종이 위·인접 정렬 구역 물체 제외, 다른 색종이 점유·걸침 물체 표시(최우선 회수)
  2-3 정렬: 점유 회수 → 뒤쪽 물체 진입을 막지 않는 것(`_sheet_blocks_behind`) → 고립(`_crowded_ids`가 아닌 것)
      → 고신뢰 → 신뢰도 → 베이스 거리
`object_obstacle`은 물체를 계획 단계의 원기둥 장애물로 바꾼다(`stage_plan`이 사용).
단위: cm. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from hashlib import blake2b
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .config import load_json_config
from .vlm_ood_router import CascadeInputs, VisualInputs
from .depth_height import fuse_height_cm
from .latent_fusion import latent_dispute_reason
from .material_classifier import MaterialLabel, _parse_label
from .qwen_material_classifier import _decode_json_material, make_wrist_two_panel_crop
from .live_detector import (
    CUP_UPRIGHT_MIN_WIDTH_CM,
    CUP_UPRIGHT_STANDING_MAX_ASYM_CM,
    _analyze_footprint_taper,
    _choose_grasp_center,
    _lying_plastic_height_cm,
    estimate_height_and_posture,
)
from .orch_settings import (
    ADJACENT_PLACED_SKIP_RADIUS_CM,
    SHEET_BLOCK_NEIGHBOR_RADIUS_CM,
    SHEET_BLOCK_TALL_HEIGHT_CM,
    SPATIAL_MEMORY_GRID_CM,
    OrchestratorSettings,
    finger_gap_cm,
)
from .grasp_policies import ElongatedObstacleDecomposer
from .safety import Obstacle
from .vision_bridge import DetectedObject, VisionBridge, VLMResult

# `vision.json` `vlm_override` 값: VLM이 YOLO 색종이 재질과 다른 재질을 답했을 때 어느 쪽을 따를지(근거는 `_vlm_override_basis`)
VLM_OVERRIDE_POLICIES: Tuple[str, ...] = ("low_conf_only", "never")
VLM_OTHER_POLICIES: Tuple[str, ...] = ("allow", "skip")

# 판정 캐시와 집기 시도 기억은 별개다. 캐시는 검출 재질 플립과 트랙 번호 재발급에 영향받지 않는다.
VLMCacheKey = Tuple[int, int, bytes]


@dataclass(frozen=True, slots=True)
class RoundVLMInputs(CascadeInputs):
    hint: str = ""
    wrist_view: Callable[[], np.ndarray | None] | None = None
    latent_demoted: bool = False


def on_sheet(obj: DetectedObject, settings: OrchestratorSettings) -> Optional[str]:
    """물체 중심이 어떤 색종이 위(반변+여유 안)이면 그 재질 이름, 아니면 None."""
    for mat, (cx, cy) in settings.sheet_centers_cm.items():
        hx, hy = settings.sheet_half_cm[mat]
        m = settings.on_sheet_margin_cm
        if abs(obj.x_cm - cx) <= hx + m and abs(obj.y_cm - cy) <= hy + m:
            return mat
    return None


def object_obstacle(obj: DetectedObject, settings: OrchestratorSettings, *, x_cm: Optional[float] = None,
                    y_cm: Optional[float] = None) -> Obstacle:
    w, l = float(obj.width_cm), float(obj.length_cm)
    r = 0.5 * math.sqrt(max(w, 0.5) * max(l, 0.5)) + settings.obstacle_margin_cm
    return Obstacle(
        x_cm=float(obj.x_cm if x_cm is None else x_cm),
        y_cm=float(obj.y_cm if y_cm is None else y_cm),
        radius_cm=r,
        height_cm=float(obj.height_cm),
        name=f"{obj.material}#{obj.track_id}",
    )


def _tall_neighbor_radius(obj: DetectedObject, settings: OrchestratorSettings) -> Optional[float]:
    """세운 키 큰 이웃(넘어지기 쉬움)의 외접 원기둥 반경(cm). 대상 아님이면 None. 설정 orchestrator.json tall_neighbor_obstacle."""
    cfg = dict(getattr(settings, "tall_neighbor_obstacle", {}) or {})
    if not cfg.get("enabled", False) or float(obj.height_cm) < float(cfg.get("min_height_cm", 8.0)):
        return None
    w, l = max(float(obj.width_cm), 0.5), max(float(obj.length_cm), 0.5)
    return 0.5 * math.hypot(w, l) + settings.obstacle_margin_cm + float(cfg.get("extra_margin_cm", 0.0))


def _contact_press_cm(obj: DetectedObject, settings: OrchestratorSettings) -> float:
    """계획 실패 후 이 이웃에 허용한 눌림 깊이(cm). 기본 0(엄격). 굴러가는 누운 플라스틱은 상한 적용.

    설정 orchestrator.json neighbor_contact_ok. 실패 시 stage_plan.plan_pick_with_fallback이 `relaxed_cm`(이름→cm)을 채운다.
    """
    cfg = dict(getattr(settings, "neighbor_contact_ok", {}) or {})
    if not cfg.get("enabled", False):
        return 0.0
    press = float(dict(cfg.get("relaxed_cm", {}) or {}).get(f"{obj.material}#{obj.track_id}", 0.0))
    if str(obj.posture) == "lying" and str(obj.material) in tuple(cfg.get("strict_materials_lying", ())):
        press = min(press, float(cfg.get("rolling_max_press_cm", 0.0)))
    return max(0.0, press)


def object_obstacles(obj: DetectedObject, settings: OrchestratorSettings) -> Tuple[Obstacle, ...]:
    """이웃 장애물 목록. `multi_cylinder_obstacles.enabled`(기본 꺼짐)이면 장축비 1.5 이상 물체를 2~3개 원기둥으로 나눈다(D2.1).

    세운 키 큰 이웃(`tall_neighbor_obstacle`)은 모서리까지 덮는 외접 원기둥 1개로 본다(기하평균 반경은 모서리를 못 덮음).
    """
    tall_r = _tall_neighbor_radius(obj, settings)
    press = _contact_press_cm(obj, settings) if tall_r is None else 0.0  # 세운 키 큰 물체는 넘어지므로 완화하지 않는다
    if press > 0.0:
        base = object_obstacle(obj, settings)
        narrow = max(min(float(obj.width_cm), float(obj.length_cm)), 0.5)
        floor_r = 0.5 * narrow * float(dict(settings.neighbor_contact_ok).get("min_radius_frac_of_narrow", 0.5))
        return (Obstacle(x_cm=base.x_cm, y_cm=base.y_cm, radius_cm=max(floor_r, base.radius_cm - press),
                         height_cm=base.height_cm, name=base.name),)
    if tall_r is not None:
        base = object_obstacle(obj, settings)
        return (Obstacle(x_cm=base.x_cm, y_cm=base.y_cm, radius_cm=max(base.radius_cm, tall_r),
                         height_cm=base.height_cm, name=base.name),)
    parts = ElongatedObstacleDecomposer.parts(obj, settings.obstacle_margin_cm)
    if not parts:
        return (object_obstacle(obj, settings),)
    name = f"{obj.material}#{obj.track_id}"
    return tuple(
        Obstacle(x_cm=float(x), y_cm=float(y), radius_cm=float(r), height_cm=float(obj.height_cm), name=name)
        for x, y, r in parts
    )


def _footprint_overlaps_mat(
    footprint_cm: Optional[Sequence[Sequence[float]]],
    cx: float,
    cy: float,
    hx: float,
    hy: float,
) -> bool:
    """다각형이 `(cx, cy, hx, hy)` 색종이 구역(+0.5cm 여유)을 덮는지 반환한다.

    꼭짓점이 구역 안에 있거나(종전), 외곽선 선분이 구역 사각형을 가로지르거나, 구역 중심이 다각형 안에 있으면 덮는다(D4).
    큰 비닐처럼 꼭짓점은 모두 색종이 밖인데 변이 색종이를 가로지르는 경우를 잡는다.
    """
    # 발자국이 numpy 배열로 올 수 있다(2026-12-12 Task2 4물체 실기: 배열 진리값 ValueError로 판 중단).
    if footprint_cm is None or len(footprint_cm) == 0:
        return False
    pts = [(float(p[0]), float(p[1])) for p in footprint_cm if len(p) >= 2]
    ex, ey = hx + 0.5, hy + 0.5
    if any(abs(x - cx) <= ex and abs(y - cy) <= ey for x, y in pts):
        return True
    if len(pts) < 2:
        return False
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        if _segment_hits_rect(x0 - cx, y0 - cy, x1 - cx, y1 - cy, ex, ey):
            return True
    return len(pts) >= 3 and _point_in_polygon(cx, cy, pts)


def _segment_hits_rect(x0: float, y0: float, x1: float, y1: float, ex: float, ey: float) -> bool:
    """원점 중심 축정렬 사각형(반폭 ex, ey)과 선분의 교차(Liang–Barsky 절단)."""
    t0, t1 = 0.0, 1.0
    dx, dy = x1 - x0, y1 - y0
    for p, q in ((-dx, x0 + ex), (dx, ex - x0), (-dy, y0 + ey), (dy, ey - y0)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
            continue
        t = q / p
        if p < 0.0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def _point_in_polygon(x: float, y: float, pts: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _footprint_overlaps_sheet(
    footprint_cm: Optional[Sequence[Sequence[float]]],
    sheet_centers_cm: Mapping[str, Tuple[float, float]],
    sheet_half_cm: Mapping[str, Tuple[float, float]],
) -> Optional[str]:
    """다각형 외곽선(예: 큰 비닐 자락)이 타 색종이 위를 일부라도 덮고 있으면 해당 색종이 재질을 반환한다."""
    # 발자국이 numpy 배열로 올 수 있다(2026-12-12 Task2 4물체 실기: 배열 진리값 ValueError로 판 중단).
    if footprint_cm is None or len(footprint_cm) == 0:
        return None
    for mat, (sx, sy) in sheet_centers_cm.items():
        hx, hy = sheet_half_cm[mat]
        if _footprint_overlaps_mat(footprint_cm, sx, sy, hx, hy):
            return mat
    return None


def _vlm_grid(x_cm: float, y_cm: float) -> tuple[int, int]:
    return round(x_cm / SPATIAL_MEMORY_GRID_CM), round(y_cm / SPATIAL_MEMORY_GRID_CM)


def _vlm_cache_key(obj: DetectedObject) -> tuple[str, int, int]:
    """기존 집기 시도 키 호환용. 실제 판정 캐시는 이 키를 사용하지 않는다."""
    return str(obj.material), *_vlm_grid(obj.x_cm, obj.y_cm)


def _visual_vlm_cache_key(obj: DetectedObject, crop: np.ndarray) -> VLMCacheKey:
    # 축소·색 양자화로 작은 압축/픽셀 흔들림에 대한 민감도를 줄인다.
    thumb = cv2.resize(crop, (8, 8), interpolation=cv2.INTER_AREA) // 32
    return (*_vlm_grid(obj.x_cm, obj.y_cm), blake2b(thumb.tobytes(), digest_size=8).digest())


def invalidate_vlm_cache(cache: MutableMapping[VLMCacheKey, VLMResult],
                         obj_or_xy: DetectedObject | tuple[float, float]) -> None:
    """해당 격자의 모든 시각 변형을 지운다."""
    xy = (obj_or_xy.x_cm, obj_or_xy.y_cm) if isinstance(obj_or_xy, DetectedObject) else obj_or_xy
    grid = _vlm_grid(*xy)
    for key in tuple(cache):
        if key[:2] == grid:
            del cache[key]


def prune_vlm_cache(cache: MutableMapping[VLMCacheKey, VLMResult], objects: Sequence[DetectedObject],
                    crops: Mapping[int, np.ndarray]) -> None:
    """카메라에 더 이상 보이지 않거나 시각 증거가 달라진 위치의 판정을 제거한다."""
    grids = {key[:2] for key in cache}
    observed = {_visual_vlm_cache_key(obj, crop) for obj in objects
                if _vlm_grid(obj.x_cm, obj.y_cm) in grids
                and (crop := crops.get(obj.track_id)) is not None and crop.size}
    for key in cache.keys() - observed:
        del cache[key]


def _ask_vlm(
    obj: DetectedObject,
    bridge: VisionBridge,
    crop_fn: Callable[[DetectedObject], Any],
    vlm_cache: Optional[MutableMapping[VLMCacheKey, VLMResult]],
    notes: List[str],
    force: bool = False,
    *,
    bypass_cache: bool = False,
    context: RoundVLMInputs | None = None,
) -> Optional[VLMResult]:
    """VLM 판정 하나. 같은 판의 같은 자리 물체는 `vlm_cache`의 답(보류 포함)을 재사용한다.

    `force`: latent 이견 승격처럼 YOLO가 고신뢰여도 VLM을 반드시 부를 때 `classify_with_fallback(test2=True)`로
    고신뢰 우회를 끈다(브리지 문턱 값과 무관). 우회된 답(source `yolo_v10`)은 캐시에 남기지 않는다.
    예외는 notes에 남기고 None을 돌려준다. 예외는 기억하지 않아 다음 호출에서 다시 묻는다.
    """
    # force는 브리지 라우팅만 바꾼다. 새 시각 증거, 실패 무효화, 명시적 bypass만 캐시를 건너뛴다.
    try:
        crop = crop_fn(obj)
        if crop is None:
            return None
        key = None
        if vlm_cache is not None:
            raw_crop = context.visual.crop_bgr if context is not None else crop
            key = _visual_vlm_cache_key(obj, np.asarray(raw_crop))
            if bypass_cache:
                invalidate_vlm_cache(vlm_cache, obj)
            elif key in vlm_cache:
                res = vlm_cache[key]
                notes.append(f"VLM 판정 재사용: {obj.material}#{obj.track_id} → {res.label}")
                return res
            else:
                # 새 모습의 판정에 실패해도 과거 모습의 응답이 다시 살아나지 않게 한다.
                invalidate_vlm_cache(vlm_cache, obj)
        label: MaterialLabel = _parse_label(obj.material) or "other"
        hint = context.hint if context is not None else ""
        classifier = bridge.ensure_vlm_classifier() if context is not None and context.wrist_view is not None else None
        wrist_fn = (
            getattr(classifier, "classify_wrist_views", None)
            if getattr(classifier, "supports_wrist_views", False)
            else None
        )
        if callable(wrist_fn) and context is not None and context.wrist_view is not None:
            wrist = context.wrist_view()
            if wrist is not None:
                pair = make_wrist_two_panel_crop(np.asarray(context.visual.crop_bgr), wrist)
                res = wrist_fn(pair, hint=hint)
            else:
                res = bridge.classify_with_fallback(crop, label, obj.confidence, test2=force, hint=hint)
        else:
            res = bridge.classify_with_fallback(crop, label, obj.confidence, test2=force, hint=hint)
    except Exception as exc:
        notes.append(f"VLM 재판정 실패: {obj.material}#{obj.track_id}: {exc}")
        return None
    if vlm_cache is not None and key is not None and res.source != "yolo_v10":
        vlm_cache[key] = res
    return res


def _relabeled(
    obj: DetectedObject,
    label: str,
    confidence: float,
    source: str,
    footprint_fn: Optional[Callable[[DetectedObject], Any]],
    notes: List[str],
) -> DetectedObject:
    """재질이 바뀐 물체의 높이·자세를 새 재질로 다시 추정한다.

    plastic으로 바뀌어 `standing`이 나오면 검출기(`LiveRibbonDetector.detect_frame`)의 강등 분기와 같은 검사를 한다:
    단축 폭 ≥ `CUP_UPRIGHT_MIN_WIDTH_CM`이고 외곽선 테이퍼 비대칭 ≥ `CUP_LYING_DEMOTE_MIN_ASYM_CM`이면 누운 컵(lying),
    높이는 검출기와 같은 `_lying_plastic_height_cm`. 검출기는 z=0 투영 외곽선으로 재지만 `footprint_fn`은 재투영
    평면(0.5×높이, 원래 재질 기준 최대 약 3cm) 외곽선이라 비대칭이 최대 약 8% 작게 나온다(카메라 높이 40.1cm 기준
    40.1/(40.1-3)≈1.08, 추정). 정립 컵 0.06cm·누운 컵 1.09cm(이전 작업자 실측 전달값) 사이 여유에 비해 작아 같은 상수를 쓴다.
    빨간 바닥 마커 검사와 lying→standing 승격 분기는 따라 하지 않는다.
    """
    yaw_rad = math.radians(float(getattr(obj, "grasp_yaw_deg", 0.0)) + 90.0)
    posture, height_cm = estimate_height_and_posture(
        label, obj.x_cm, obj.y_cm, obj.width_cm, obj.length_cm, (math.cos(yaw_rad), math.sin(yaw_rad)),
    )
    # 검출기가 latent 근거로 납작 봉지(flat_pouch)로 본 종이·비닐은 재라벨 뒤에도 그 자세·낮은 높이를 유지한다
    # (VLM이 vinyl→paper로 바꿔도 paper mound 4.8cm 규칙으로 되돌아가지 않게, 2026-12-09 초코파이 봉지).
    if str(getattr(obj, "posture", "")) == "flat_pouch" and label in ("paper", "vinyl"):
        posture, height_cm = "flat_pouch", round(min(float(height_cm), float(obj.height_cm)), 2)
    # OpenWorld/MoGe-2로 측정된 유효 높이가 있는 OOD 물체(other -> paper/vinyl/plastic)는 고정 규칙값으로 덮어쓰지 않고 보수 융합한다.
    if obj.material == "other" and 0.8 <= float(obj.height_cm) <= 16.0:
        if label == "paper" and float(obj.height_cm) > float(height_cm):
            height_cm = round(min(14.0, float(obj.height_cm)), 2)
        elif getattr(obj, "source", "") == "open_world":
            height_cm = fuse_height_cm(height_cm, float(obj.height_cm), material=label, posture=posture)
    # 검출기가 3D 세운 상자로 잰 물체(Test2에서 납작 봉지 형상 불일치로 종류·이름을 비운 세운 종이팩 등)를 종이로 바꾸면
    # 서 있음과 잰 높이를 유지한다. 종이공 규칙(둔덕 ≤4.8cm)으로 바꾸면 13cm 상자를 낮은 둔덕으로 계획한다(2026-12-11 Picnic).
    if (
        label == "paper"
        and obj.material in ("other", "vinyl")
        and str(getattr(obj, "posture", "")) == "standing"
        and 0.8 <= float(obj.height_cm) <= 16.0
        and float(obj.height_cm) > float(height_cm)
    ):
        posture, height_cm = "standing", round(min(14.0, float(obj.height_cm)), 2)
    if (
        label == "plastic"
        and posture == "standing"
        and footprint_fn is not None
        and float(obj.width_cm) >= CUP_UPRIGHT_MIN_WIDTH_CM
    ):
        taper = _analyze_footprint_taper(footprint_fn(obj))
        if taper is not None and taper[4] >= CUP_UPRIGHT_STANDING_MAX_ASYM_CM:
            posture, height_cm = "lying", _lying_plastic_height_cm(obj.width_cm)
            notes.append(
                f"자세 보정: {label}#{obj.track_id} standing→lying(테이퍼 비대칭 {taper[4]:.2f}cm ≥ "
                f"{CUP_UPRIGHT_STANDING_MAX_ASYM_CM}cm, 높이 {height_cm}cm)"
            )
    new_x, new_y = float(obj.x_cm), float(obj.y_cm)
    if label in ("paper", "vinyl") and footprint_fn is not None:
        fp = footprint_fn(obj)
        if fp is not None and len(fp) >= 3:
            (new_x, new_y), _ = _choose_grasp_center(label, np.asarray(fp, dtype=float), (new_x, new_y))
    return replace(
        obj,
        material=label,
        confidence=confidence,
        source=source,
        posture=posture,
        height_cm=height_cm,
        x_cm=round(new_x, 2),
        y_cm=round(new_y, 2),
    )


def _resolve_materials(
    objects: Sequence[DetectedObject],
    settings: OrchestratorSettings,
    bridge: Optional[VisionBridge],
    crop_fn: Optional[Callable[[DetectedObject], Any]],
    footprint_fn: Optional[Callable[[DetectedObject], Any]],
    notes: List[str],
    vlm_cache: Optional[MutableMapping[VLMCacheKey, VLMResult]],
    vlm_override: str,
    vlm_other_policy: str = "allow",
    vlm_context_fn: Callable[[DetectedObject], CascadeInputs | None] | None = None,
) -> List[DetectedObject]:
    """2-1: 재질 확정. VLM이 YOLO 라벨을 망치지 못하게 한다(재질이 바뀌면 `_relabeled`로 높이·자세도 다시 추정).

    - YOLO 색종이 재질 + 신뢰도 ≥ 문턱: VLM을 묻지 않고 그대로 쓴다.
    - YOLO 색종이 재질 + 저신뢰: VLM이 없거나 보류(`other`·파싱 실패·예외)면 YOLO 라벨 그대로.
      VLM이 다른 재질을 답하면 `vlm_override`: `low_conf_only`는 YOLO 신뢰도 < 문턱일 때만 VLM을 따르고, `never`는 따르지 않는다.
    - YOLO `other`: `vlm_other_policy=="skip"`이면 VLM에 묻지 않고 안전하게 제외한다.
      `allow`면 VLM이 색종이 재질로 답할 때 그 재질로 넣고, VLM이 없거나 보류면 제외한다.
    """
    if vlm_other_policy not in VLM_OTHER_POLICIES:
        raise ValueError(f"알 수 없는 vlm_other_policy: {vlm_other_policy!r} (가능: {list(VLM_OTHER_POLICIES)})")
    sheets = settings.sheet_centers_cm
    can_ask = bridge is not None and crop_fn is not None
    cascade = None
    existing_clf = getattr(bridge, "vlm_classifier", None) if bridge is not None else None
    if bridge is not None and (
        getattr(bridge, "vlm_policy", None) == "open_world_logit"
        or callable(getattr(existing_clf, "classify_visual", None))
    ):
        cascade = bridge.ensure_vlm_classifier()
    cascade_fn = getattr(cascade, "classify_visual", None)
    resolved_objects: List[DetectedObject] = []
    for obj in objects:
        tag = f"{obj.material}#{obj.track_id}"
        yolo_known = obj.material in sheets
        if not getattr(settings, "select_material_rejudge", True):
            # 2026-12-12 Task2 실기: 검출기(yolo_clip)가 CLIP으로 이미 판정한 종이팩을 여기서 CLIP에 다시 물어 plastic으로 바꿨고,
            # 종이 색종이에 잘 놓인 팩을 플라스틱으로 다시 집으려 했다(같은 판에서 other 판 그림자도 vinyl로 바꿈). 중복 판정 금지.
            if yolo_known:
                resolved_objects.append(obj)
            else:
                notes.append(f"제외: {tag} 검출기 최종 판정 {obj.material}(재판정 안 함, 장애물 유지)")
            continue
        if not yolo_known and vlm_other_policy == "skip":
            notes.append(f"제외: {tag} 안전 OOD 정책(vlm_other_policy=skip, VLM 미상정)")
            continue
        if callable(cascade_fn):
            try:
                inputs = vlm_context_fn(obj) if vlm_context_fn is not None else None
                if inputs is None and crop_fn is not None:
                    crop = crop_fn(obj)
                    if crop is not None:
                        inputs = CascadeInputs(VisualInputs(crop), obj.material, obj.confidence)
                if inputs is None:
                    notes.append(f"제외: {tag} 로짓 판정용 크롭 없음")
                    continue
                res, _ = cascade_fn(inputs.visual, yolo_material=inputs.yolo_material,
                                    yolo_conf=inputs.yolo_conf, latent=inputs.latent,
                                    conf_threshold=settings.vlm_conf_threshold)
            except (RuntimeError, ValueError, OSError) as exc:
                notes.append(f"제외: {tag} 로짓 판정 실패: {exc}")
                continue
            notes.append(f"로짓 판정: {tag} → {res.label} ({res.reason})")
            if res.label not in sheets:
                continue  # 원본 scene는 유지되어 계획 단계의 충돌 장애물로 남는다.
            if obj.material == "plastic" and res.label != "plastic" and obj.source == "yolo_v10":
                notes.append(f"VLM {res.label} 하향 차단: {tag}")
                resolved_objects.append(obj)
                continue
            conf = obj.confidence if res.confidence is None else float(res.confidence)
            if res.label == obj.material:
                resolved_objects.append(replace(obj, confidence=conf, source=res.source))
            else:
                resolved_objects.append(_relabeled(obj, res.label, conf, res.source, footprint_fn, notes))
            continue
        if not yolo_known and max(float(obj.width_cm), float(obj.length_cm)) < 3.0 and float(obj.height_cm) < 2.6:
            notes.append(f"제외: {tag} 소형 잡음({obj.width_cm:.1f}x{obj.length_cm:.1f}cm, h={obj.height_cm:.1f}cm)")
            continue
        low_conf = obj.confidence < settings.vlm_conf_threshold
        force_vlm = False
        ctx = None
        esc_cfg = getattr(settings, "latent_vlm_escalation", None)
        if vlm_context_fn is not None and (can_ask or (yolo_known and not low_conf and esc_cfg)):
            try:
                ctx = vlm_context_fn(obj)
            except (RuntimeError, TypeError, ValueError, OSError) as exc:
                notes.append(f"latent 문맥 조회 실패: {tag}: {exc}")
        demoted = isinstance(ctx, RoundVLMInputs) and ctx.latent_demoted and obj.source == "yolo_v10"
        if yolo_known and not low_conf and not demoted:
            # YOLO 고신뢰여도 latent가 OOD이거나 재질이 다르면 VLM 재판정 대상으로 올린다(저신뢰와 같은 규칙으로 VLM을 따른다)
            dispute = latent_dispute_reason(obj.material, getattr(ctx, "latent", None), esc_cfg)
            if dispute is None:
                resolved_objects.append(obj)
                continue
            notes.append(f"latent 이견 → VLM 재검증 승격: {tag} YOLO {obj.confidence:.2f} ({dispute})")
            low_conf = True
            force_vlm = True
        if not can_ask:
            if yolo_known:
                resolved_objects.append(obj)
            else:
                notes.append(f"제외: {tag} YOLO {obj.material}, VLM 없음")
            continue
        res = _ask_vlm(obj, bridge, crop_fn, vlm_cache, notes, force=force_vlm or demoted,
                       context=ctx if isinstance(ctx, RoundVLMInputs) else None)  # type: ignore[arg-type]
        if res is None or res.label not in sheets:
            why = "실패" if res is None else f"보류({res.label})"
            if (res is not None and res.label == "other" and res.raw_response
                    and (demoted or (force_vlm and obj.source == "yolo_v10"))
                    and bool((esc_cfg or {}).get("hold_demoted_other", True))
                    and (_decode_json_material(res.raw_response) or _parse_label(res.raw_response)) == "other"):
                notes.append(f"제외: {tag} latent 이견 및 VLM 명시적 other (장애물 유지)")
                continue
            if yolo_known:
                notes.append(f"VLM {why} → YOLO 라벨 유지: {tag}")
                resolved_objects.append(obj)
            else:
                notes.append(f"제외: {tag} VLM {why}")
            continue
        conf = obj.confidence if res.confidence is None else float(res.confidence)
        if res.label == obj.material:
            resolved_objects.append(replace(obj, confidence=conf, source=res.source))
            continue
        if obj.material == "plastic" and obj.source == "yolo_v10":
            notes.append(f"VLM {res.label} 하향 차단: {tag}")
            resolved_objects.append(obj)
            continue
        if yolo_known and not (vlm_override == "low_conf_only" and low_conf):
            notes.append(f"VLM {res.label} 불일치 → YOLO 라벨 유지(vlm_override={vlm_override}): {tag}")
            resolved_objects.append(obj)
            continue
        notes.append(f"VLM 재라벨: {tag} → {res.label}")
        resolved_objects.append(_relabeled(obj, res.label, conf, res.source, footprint_fn, notes))
    return resolved_objects


def _rank_by_blocking(
    resolved_objects: Sequence[DetectedObject],
    occupied_own_sheets: Set[str],
    settings: OrchestratorSettings,
    footprint_fn: Optional[Callable[[DetectedObject], Any]],
    notes: List[str],
    *,
    placed_materials: Optional[Set[str]] = None,
    placed_adjacent_spots: Optional[Sequence[Tuple[str, float, float]]] = None,
    placed_drop_spots: Optional[Sequence[Tuple[str, float, float]]] = None,
) -> List[Tuple[bool, DetectedObject]]:
    """2-2: 이미 자기 색종이 위·배치 완료 이탈 히스테리시스·실제 인접 배치 구역이면 제외하고, 다른 색종이를 점유(중심 또는 외곽선)하면 True로 표시한다."""
    placed_set = set(placed_materials or ())
    adj_spots = list(placed_adjacent_spots or ())
    exit_margin = float(getattr(settings, "on_sheet_exit_margin_cm", 2.2))
    ranked: List[Tuple[bool, DetectedObject]] = []
    for obj in resolved_objects:
        sheet = on_sheet(obj, settings)
        if sheet == obj.material:
            notes.append(f"제외: {obj.material}#{obj.track_id} 이미 {sheet} 색종이 위")
            continue
        fp = footprint_fn(obj) if footprint_fn is not None else None
        if sheet is None and obj.material in placed_set and obj.material in settings.sheet_centers_cm:
            sx, sy = settings.sheet_centers_cm[obj.material]
            hx, hy = settings.sheet_half_cm[obj.material]
            if abs(obj.x_cm - sx) <= hx + exit_margin and abs(obj.y_cm - sy) <= hy + exit_margin \
                    and _near_placed_drop(obj, math.hypot(hx, hy), placed_drop_spots):
                notes.append(f"제외: {obj.material}#{obj.track_id} 이미 배치 완료(이탈 히스테리시스)")
                continue
            if _footprint_overlaps_mat(fp, sx, sy, hx, hy) and _covers_placed_drop(obj, fp, placed_drop_spots):
                notes.append(f"제외: {obj.material}#{obj.track_id} 이미 배치 완료(자기 색종이 외곽선 겹침)")
                continue
        if sheet is None and adj_spots and any(
            amat == obj.material and math.hypot(obj.x_cm - ax, obj.y_cm - ay) <= 3.5
            for amat, ax, ay in adj_spots
        ):
            notes.append(f"제외: {obj.material}#{obj.track_id} 이미 {obj.material} 색종이 인접 구역에 정렬됨")
            continue
        if sheet is None and fp is not None:
            fp_sheet = _footprint_overlaps_sheet(fp, settings.sheet_centers_cm, settings.sheet_half_cm)
            if fp_sheet is not None and fp_sheet != obj.material:
                sheet = fp_sheet
        blocking_other = sheet is not None
        if blocking_other:
            notes.append(f"우선 회수: {obj.material}#{obj.track_id}가 {sheet} 색종이 위를 점유")
        ranked.append((blocking_other, obj))
    return ranked


def _near_placed_drop(obj: DetectedObject, radius_cm: float,
                      placed_drop_spots: Optional[Sequence[Tuple[str, float, float]]]) -> bool:
    """중심 히스테리시스 대상인지: 같은 재질을 놓은 자리(놓기 좌표)에서 색종이 반대각(`radius_cm`) 안인가.

    2026-12-12 검토(재현): 종이 하나를 파랑에 놓은 뒤, 파랑 중심에서 (+4,−1)cm인 두 번째 종이(색종이 밖)가 재질 단위
    히스테리시스로 빠져 '남은 대상 없음'으로 판이 끝났다. 놓은 물체는 놓기 좌표 근처에 있으니, 놓기 좌표에서 색종이
    반대각보다 먼 물체는 다른 물체(또는 색종이 밖으로 밀려난 물체 → 다시 집는 게 맞음)로 본다. 기록이 없으면(None) 기존 동작.
    """
    if placed_drop_spots is None:
        return True
    return any(m == obj.material and math.hypot(obj.x_cm - x, obj.y_cm - y) <= radius_cm
               for m, x, y in placed_drop_spots)


def _covers_placed_drop(obj: DetectedObject, fp: Any,
                        placed_drop_spots: Optional[Sequence[Tuple[str, float, float]]]) -> bool:
    """외곽선 히스테리시스 대상인지: 이 물체 외곽선이 같은 재질을 실제로 놓은 자리(놓기 좌표)를 덮는가.

    2026-12-12 오프라인 판 모의(063444 장면): 비닐 뭉치를 초록에 놓은 뒤, 초록 모서리에 살짝 걸친 다른 비닐(과자 봉지,
    중심이 색종이에서 6cm 밖)이 '이미 배치 완료'로 빠져 끝까지 안 집혔다. 재질 단위 기억이라 같은 재질 두 번째 물체를
    놓친 것. 놓은 물체는 놓기 좌표 위에 있으므로 외곽선이 그 좌표를 덮을 때만 배치 완료로 본다.
    놓기 좌표 기록이 없으면(None) 기존 동작(재질 단위) 그대로.
    """
    if placed_drop_spots is None:
        return True
    if fp is None or len(fp) < 3:
        return False
    pts = [(float(p[0]), float(p[1])) for p in fp]
    return any(m == obj.material and _point_in_polygon(float(x), float(y), pts) for m, x, y in placed_drop_spots)


def _sheet_blocks_behind(
    item: Tuple[bool, DetectedObject],
    ranked_snapshot: Sequence[Tuple[bool, DetectedObject]],
    occupied_own_sheets: Set[str],
    settings: OrchestratorSettings,
) -> bool:
    """빈 자기 색종이에 높은 물체를 먼저 놓으면 뒤쪽 미배치 물체의 진입 경로가 막히는지 판별한다."""
    blk, cand = item
    if blk or cand.material in occupied_own_sheets or float(cand.height_cm) < SHEET_BLOCK_TALL_HEIGHT_CM:
        return False
    sx, sy = settings.sheet_centers_cm[cand.material]
    r_sheet = math.hypot(sx, sy)
    return any(
        other.track_id != cand.track_id
        and math.hypot(other.x_cm, other.y_cm) > r_sheet
        and math.hypot(other.x_cm - sx, other.y_cm - sy) <= SHEET_BLOCK_NEIGHBOR_RADIUS_CM
        for _, other in ranked_snapshot
    )


def _edge_gap_cm(a: DetectedObject, b: DetectedObject, fp_a: Any, fp_b: Any) -> float:
    """두 물체 가장자리 사이 거리(cm, 겹치면 0).

    외곽선이 둘 다 있으면 각 꼭짓점에서 상대 다각형 경계까지 최소 거리(`cv2.pointPolygonTest`, 서로 떨어진 두 다각형의
    최소 거리는 한쪽 꼭짓점에서 나온다). 없으면 등가 원(반지름 = √(폭×길이)/2, `object_obstacle`과 같은 식) 사이 거리.
    """
    if fp_a is not None and fp_b is not None and len(fp_a) >= 3 and len(fp_b) >= 3:
        pa = np.asarray(fp_a, dtype=np.float32)[:, :2]
        pb = np.asarray(fp_b, dtype=np.float32)[:, :2]
        gap = math.inf
        for pts, poly in ((pa, pb), (pb, pa)):
            contour = poly.reshape(-1, 1, 2)
            for x, y in pts:
                gap = min(gap, -float(cv2.pointPolygonTest(contour, (float(x), float(y)), True)))
        return max(0.0, gap)
    ra = 0.5 * math.sqrt(max(float(a.width_cm), 0.5) * max(float(a.length_cm), 0.5))
    rb = 0.5 * math.sqrt(max(float(b.width_cm), 0.5) * max(float(b.length_cm), 0.5))
    return max(0.0, math.hypot(float(a.x_cm) - float(b.x_cm), float(a.y_cm) - float(b.y_cm)) - ra - rb)


def _crowded_ids(
    ranked: Sequence[Tuple[bool, DetectedObject]],
    settings: OrchestratorSettings,
    footprint_fn: Optional[Callable[[DetectedObject], Any]],
    notes: List[str],
) -> Set[int]:
    """2-3 보조: 혼잡한 후보의 track_id. 가장 가까운 이웃 후보와의 가장자리 거리가 열린 손가락이 지나갈 여유보다 작으면 혼잡이다.

    이웃은 이번에 집을 다른 후보만 센다. 고립 물체를 먼저 집는 목적이 이웃을 먼저 치워 주는 것이라, 자기 색종이 위에 놓인
    물체·제외된 물체처럼 이 판에서 옮기지 않을 물체 옆이라는 이유로는 순서를 미루지 않는다.
    여유 = (열린 집게 손끝 바깥 폭 − min(물체 단축 폭, 열린 안쪽 간격)) / 2: 파지 중심에서 열린 손가락 바깥면까지 거리에서
    물체 반폭을 뺀 값(물체가 열린 간격보다 넓으면 손가락 두께만). 바깥 폭은 `orchestrator.json`
    `select_crowd_open_outer_width_cm`(근거 `select_crowd_basis`), 안쪽 간격은 `finger_gap_cm(settings.open_deg)`.
    """
    outer_cm = float(load_json_config("orchestrator.json")["select_crowd_open_outer_width_cm"])
    inner_cm = finger_gap_cm(settings.open_deg)
    cands = [obj for _, obj in ranked]
    fps = [footprint_fn(o) if footprint_fn is not None else None for o in cands]
    crowded: Set[int] = set()
    for i, cand in enumerate(cands):
        need_cm = 0.5 * (outer_cm - min(float(cand.width_cm), float(cand.length_cm), inner_cm))
        gaps = [
            (_edge_gap_cm(cand, other, fps[i], fps[j]), other)
            for j, other in enumerate(cands)
            if j != i
        ]
        if not gaps:
            continue
        gap_cm, nearest = min(gaps, key=lambda g: g[0])
        if gap_cm < need_cm:
            crowded.add(cand.track_id)
            notes.append(
                f"혼잡(뒤로): {cand.material}#{cand.track_id} 이웃 {nearest.material}#{nearest.track_id} "
                f"가장자리 거리 {gap_cm:.2f}cm < 열린 손가락 여유 {need_cm:.2f}cm"
            )
    return crowded


def _meridian_blocking_graph(
    ranked: Sequence[Tuple[bool, DetectedObject]],
    settings: OrchestratorSettings,
    notes: List[str],
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """5-DOF 자오선 평면(원점→목표/색종이) 위 앞쪽 큰 물체(A)가 뒤쪽 물체(B) 접근·놓기를 막는 유향 그래프 A→B."""
    mb_cfg = dict(getattr(settings, "meridian_blocking", {}) or {})
    if not mb_cfg or not bool(mb_cfg.get("enabled", True)):
        return {}, {}
    corridor_hw = float(mb_cfg.get("corridor_half_width_cm", 3.8))
    min_h = float(mb_cfg.get("min_blocker_height_cm", 5.0))
    rad_margin = float(mb_cfg.get("radial_margin_cm", 1.0))

    cands = [obj for _, obj in ranked]
    blocks: Dict[int, int] = {int(o.track_id): 0 for o in cands}
    blocked_by: Dict[int, int] = {int(o.track_id): 0 for o in cands}
    blocked_targets: Dict[int, List[str]] = {int(o.track_id): [] for o in cands}

    def _ray_blocked(ax: float, ay: float, obs_r_a: float, tx: float, ty: float) -> bool:
        r_t = math.hypot(tx, ty)
        if r_t < 1e-6:
            return False
        proj = (ax * tx + ay * ty) / r_t
        if not (0.0 < proj < r_t - rad_margin):
            return False
        perp = abs(ax * ty - ay * tx) / r_t
        return perp <= (obs_r_a + corridor_hw)

    for a in cands:
        if float(a.height_cm) < min_h:
            continue
        ax, ay = float(a.x_cm), float(a.y_cm)
        obs_r_a = object_obstacle(a, settings).radius_cm
        a_id = int(a.track_id)
        for b in cands:
            if a.track_id == b.track_id:
                continue
            b_id = int(b.track_id)
            hit = _ray_blocked(ax, ay, obs_r_a, float(b.x_cm), float(b.y_cm))
            if not hit and b.material in settings.sheet_centers_cm:
                sx, sy = settings.sheet_centers_cm[b.material]
                hit = _ray_blocked(ax, ay, obs_r_a, float(sx), float(sy))
            if hit:
                blocks[a_id] += 1
                blocked_by[b_id] += 1
                blocked_targets[a_id].append(f"{b.material}#{b.track_id}")

    for a in cands:
        cnt = blocks.get(int(a.track_id), 0)
        if cnt > 0:
            t_str = ", ".join(blocked_targets[int(a.track_id)])
            notes.append(f"자오선 차단 우선: {a.material}#{a.track_id}가 {cnt}개 대상({t_str}) 경로 차단")
    return blocks, blocked_by


def select_candidates(
    objects: Sequence[DetectedObject],
    settings: OrchestratorSettings,
    *,
    bridge: Optional[VisionBridge] = None,
    crop_fn: Optional[Callable[[DetectedObject], Any]] = None,
    footprint_fn: Optional[Callable[[DetectedObject], Any]] = None,
    log: Optional[List[str]] = None,
    vlm_cache: Optional[MutableMapping[VLMCacheKey, VLMResult]] = None,
    vlm_override: Optional[str] = None,
    vlm_other_policy: str = "allow",
    placed_materials: Optional[Set[str]] = None,
    placed_adjacent_spots: Optional[Sequence[Tuple[str, float, float]]] = None,
    placed_drop_spots: Optional[Sequence[Tuple[str, float, float]]] = None,
    vlm_context_fn: Callable[[DetectedObject], CascadeInputs | None] | None = None,
) -> List[DetectedObject]:
    """집을 후보를 고른다: 재질 확정(VLM 보조) 후 자기 색종이 위 물체 제외, 다른 색종이 점유·걸침 물체 최우선 회수.

    `vlm_cache`: 호출자가 판 시작 때 만든 dict. 주면 VLM 답을 (격자 위치, 시각 서명) 키로 기억한다.
    None이면 기억하지 않는다(입력 dict 말고는 상태가 없다). `vlm_override`: None이면 `vision.json`의 `vlm_override`.
    `vlm_other_policy`: `"allow"`(기존 동작) 또는 `"skip"`(YOLO `other`를 VLM에 상정하지 않고 제외).
    `placed_materials`: 이번 판에서 이미 성공 배치한 재질 집합(경계 지터 시 재집기 방지 히스테리시스용).
    """
    notes = log if log is not None else []
    override = str(load_json_config("vision.json")["vlm_override"]) if vlm_override is None else vlm_override
    if override not in VLM_OVERRIDE_POLICIES:
        raise ValueError(f"알 수 없는 vlm_override: {override!r} (가능: {list(VLM_OVERRIDE_POLICIES)})")
    if vlm_other_policy not in VLM_OTHER_POLICIES:
        raise ValueError(f"알 수 없는 vlm_other_policy: {vlm_other_policy!r} (가능: {list(VLM_OTHER_POLICIES)})")
    resolved_objects = _resolve_materials(
        objects, settings, bridge, crop_fn, footprint_fn, notes, vlm_cache, override,
        vlm_other_policy=vlm_other_policy, vlm_context_fn=vlm_context_fn,
    )

    occupied_own_sheets = {
        obj.material
        for obj in resolved_objects
        if obj.material in settings.sheet_centers_cm and on_sheet(obj, settings) == obj.material
    } | set(placed_materials or ())
    ranked = _rank_by_blocking(
        resolved_objects,
        occupied_own_sheets,
        settings,
        footprint_fn,
        notes,
        placed_materials=placed_materials,
        placed_adjacent_spots=placed_adjacent_spots,
        placed_drop_spots=placed_drop_spots,
    )

    ranked_snapshot = list(ranked)
    crowded = _crowded_ids(ranked_snapshot, settings, footprint_fn, notes)
    blocks_cnt, blocked_by_cnt = _meridian_blocking_graph(ranked_snapshot, settings, notes)
    tall_cfg = dict(getattr(settings, "tall_first", {}) or {})
    tall_min = float(tall_cfg.get("min_height_cm", 8.0)) if tall_cfg.get("enabled", False) else None

    def _tall(obj: DetectedObject) -> bool:
        return tall_min is not None and float(obj.height_cm) >= tall_min

    if tall_min is not None:
        for _, obj in ranked:
            if _tall(obj):
                notes.append(f"{obj.material}#{obj.track_id} 높이 {float(obj.height_cm):.1f}cm 세운 물체 → 먼저 집기(넘어뜨림 방지)")
    ranked.sort(
        key=lambda item: (
            not item[0],
            # 세운 키 큰 물체(세운 종이팩) 먼저: 다른 물체를 옮기다 넘어뜨리지 않게(2026-12-12 실기 요플레 접근 중 넘어짐).
            not _tall(item[1]),
            # 자기 색종이가 이미 차 있는 물체는 뒤로 미룬다(2026-12-11 실기: 종이팩이 파랑을 차지한 뒤 종이공이 바로 색종이
            # 밖 인접 놓기 → 시험 실패). 6개 세트는 재질마다 2개라 다른 재질을 먼저 옮기는 동안 채점자가 성공 물체를 치울
            # 시간이 생긴다(과제 PDF: 성공 물체를 색종이에서 제거). 놓기 점유 판정은 그때의 카메라 관측으로 다시 한다.
            item[1].material in occupied_own_sheets,
            _sheet_blocks_behind(item, ranked_snapshot, occupied_own_sheets, settings),
            blocked_by_cnt.get(int(item[1].track_id), 0) > 0,
            -blocks_cnt.get(int(item[1].track_id), 0),
            item[1].track_id in crowded,
            item[1].confidence < settings.vlm_conf_threshold,
            -item[1].confidence,
            math.hypot(item[1].x_cm, item[1].y_cm),
        )
    )
    return [obj for _, obj in ranked]

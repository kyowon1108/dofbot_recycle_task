"""latent 분류 결과(`LatentClassification`)를 검출·선택 단계 규칙과 묶는 순수 함수(torch 비의존).

2026-12-09 실기 실패(초코파이 과자봉지: YOLO v10 paper 0.94 → VLM 우회, paper mound 4.8cm 고정, hook_pull 4연속) 대응.
- `latent_dispute_reason`: YOLO 고신뢰 라벨과 latent가 다투면(OOD 또는 재질 불일치) VLM 재판정 대상으로 올릴 사유.
- `fuse_latent_flat_height`: 종이·비닐이 납작 봉지로 보이면 규칙 높이(paper mound 최대 4.8cm)를 낮춘다(라벨 불변).
설정 출처: `configs/vision.json` latent_vlm_escalation, `configs/sheets_5cm.json` latent_flat_fusion.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Tuple

FLAT_MATERIALS: Tuple[str, ...] = ("paper", "vinyl")


# latent 이견 승격 대상 YOLO 재질 기본값(configs/vision.json latent_vlm_escalation.yolo_materials가 없을 때)
DEFAULT_ESCALATION_YOLO_MATERIALS: Tuple[str, ...] = ("paper", "vinyl")


def latent_dispute_reason(
    yolo_material: str,
    latent: Any,
    cfg: Optional[Mapping[str, Any]],
) -> Optional[str]:
    """YOLO 재질과 latent 결과가 다투면 사유 문자열, 아니면 None.

    - `on_ood`: latent `is_ood`가 참이면 이견.
    - `on_material_disagree`: latent 재질(4재질 최댓값)이 YOLO와 다르고 그 확률 ≥ `min_latent_material_prob`면 이견.
    - `yolo_materials`(기본 paper·vinyl): 승격 대상 YOLO 재질. 고신뢰 plastic(세운 병·컵)은 VLM이 paper 등으로 바꾸면
      재라벨 규칙 높이가 낮아져 접근 충돌 위험이 생기므로 기본에서 뺀다.
    빈 설정·`enabled=false`·latent 없음이면 None. 라벨은 바꾸지 않는다(VLM 재판정 대상으로만 올린다).
    """
    if latent is None or not cfg or not bool(cfg.get("enabled", False)):
        return None
    yolo_m = str(yolo_material).lower().strip()
    allowed = tuple(str(m).lower().strip() for m in (cfg.get("yolo_materials") or DEFAULT_ESCALATION_YOLO_MATERIALS))
    if yolo_m not in allowed:
        return None
    if bool(cfg.get("on_ood", True)) and bool(getattr(latent, "is_ood", False)):
        lat_m = str(getattr(latent, "material", "?"))
        maha = float(getattr(latent, "mahalanobis", float("nan")))
        return f"latent OOD(재질 {lat_m}, maha={maha:.2f})"
    if bool(cfg.get("on_material_disagree", True)):
        lat_m = str(getattr(latent, "material", "")).lower().strip()
        probs = dict(getattr(latent, "probs_mat", {}) or {})
        p_lat = float(probs.get(lat_m, 0.0))
        if lat_m and lat_m != yolo_m and p_lat >= float(cfg.get("min_latent_material_prob", 0.5)):
            return f"latent 재질 {lat_m}(p={p_lat:.2f}) ≠ YOLO {yolo_m}"
    return None


def vinyl_rule_height_cm(width_cm: float) -> float:
    """`live_detector.estimate_height_and_posture`의 vinyl 규칙과 같은 식: clamp(min(w, 6.5)·0.34, 1.5, 2.6)."""
    w = max(0.5, float(width_cm))
    return round(min(2.6, max(1.5, min(w, 6.5) * 0.34)), 2)


def fuse_latent_flat_height(
    material: str,
    posture: str,
    rule_height_cm: float,
    width_cm: float,
    latent: Any,
    cfg: Optional[Mapping[str, Any]],
) -> Optional[Tuple[str, float, str]]:
    """종이·비닐 물체가 latent 근거로 납작 봉지면 `(자세, 높이cm, 메모)`, 아니면 None.

    규칙(`configs/sheets_5cm.json` latent_flat_fusion):
    - v3(flat_pouch 자세·높이 헤드): flat_pouch 확률 ≥ `flat_pouch_min_prob` → 자세 `flat_pouch`.
      높이 헤드 값이 있으면 clamp(값, flat_height_min_cm, flat_height_max_cm), 없으면 vinyl 규칙 높이.
      flat_pouch가 아니어도 높이 헤드 ≤ `flat_height_max_cm`이고 latent 재질이 종이·비닐이면 자세 `flat`.
    - v2(높이 헤드 없음): YOLO paper인데 latent vinyl 확률 ≥ `vinyl_min_prob`이면 자세 `flat`, vinyl 규칙 높이.
    - latent OOD면 자세·높이 헤드를 믿기 어려우므로, latent 재질이 vinyl이고 flat_pouch 확률 ≥ `ood_flat_pouch_min_prob`
      (과자봉지처럼 학습 분포 밖 납작 봉지)인 경우에만 융합한다. 그 밖의 OOD(예: 컵 일부를 paper로 본 경우)는 높이를 내리지 않는다.
    어느 경우든 규칙 높이보다 높이지 않는다(min). 재질 라벨은 바꾸지 않는다.
    """
    if latent is None or not cfg or not float(cfg.get("enabled", 0.0)):
        return None
    mat = str(material).lower().strip()
    if mat not in FLAT_MATERIALS:
        return None
    lat_mat = str(getattr(latent, "material", "")).lower().strip()
    probs_pos = dict(getattr(latent, "probs_pos", {}) or {})
    probs_mat = dict(getattr(latent, "probs_mat", {}) or {})
    lat_h = getattr(latent, "height_cm", None)
    lat_h = float(lat_h) if lat_h is not None and math.isfinite(float(lat_h)) else None
    h_lo = float(cfg.get("flat_height_min_cm", 1.0))
    h_hi = float(cfg.get("flat_height_max_cm", 2.6))
    p_flat = float(probs_pos.get("flat_pouch", 0.0))

    if bool(getattr(latent, "is_ood", False)):
        ood_min = float(cfg.get("ood_flat_pouch_min_prob", 0.7))
        if not (lat_mat == "vinyl" and p_flat >= ood_min):
            return None

    new_posture: Optional[str] = None
    why = ""
    if p_flat >= float(cfg.get("flat_pouch_min_prob", 0.5)):
        new_posture, why = "flat_pouch", f"latent flat_pouch p={p_flat:.2f}"
    elif lat_h is not None and lat_h <= h_hi and lat_mat in FLAT_MATERIALS:
        new_posture, why = "flat", f"latent 높이 {lat_h:.2f}cm ≤ {h_hi:.1f}cm({lat_mat})"
    elif lat_h is None and mat == "paper" and float(probs_mat.get("vinyl", 0.0)) >= float(cfg.get("vinyl_min_prob", 0.6)):
        new_posture, why = "flat", f"latent vinyl p={float(probs_mat.get('vinyl', 0.0)):.2f}(높이 헤드 없음)"
    if new_posture is None:
        return None
    target_h = min(h_hi, max(h_lo, lat_h)) if lat_h is not None else vinyl_rule_height_cm(width_cm)
    new_h = round(min(float(rule_height_cm), float(target_h)), 2)
    if new_posture == posture and abs(new_h - float(rule_height_cm)) < 0.005:
        return None
    return new_posture, new_h, f"납작 봉지 높이 융합: {mat} {posture} {float(rule_height_cm):.2f}cm → {new_posture} {new_h:.2f}cm ({why})"

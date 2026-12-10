"""리본 카메라 라이브 프레임 + YOLO v10 + 12-07 보정 기반 3D 좌표 검출기.

Pi 카메라(5558)에서 프레임을 받아 `configs/vision.json` `yolo_weights`(기본 v12, 없으면 v10) 로 물체 마스크·바운딩박스를 추론하고,
`configs/calib/ribbon_pose_current.json` 어안 외부 보정으로 로봇 평면 좌표(cm)와 크기를 계산해
`OracleOrchestrator` 가 바로 소비할 수 있는 `DetectedObject` 목록을 생성한다.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field, replace

LOG = logging.getLogger(__name__)
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np

from .config import PACKAGE_ROOT, default_yolo_weights, load_ribbon_pose, load_sheets_5cm, load_task_spec
from .depth_height import correct_box_sidewall_geometry, fuse_cylinder_posture_log_odds, fuse_height_cm
from .latent_fusion import fuse_latent_flat_height
from .vision_bridge import DetectedObject

def _default_yolo_device() -> str:
    """Apple Silicon MPS가 가능하면 'mps', 아니면 'cpu'를 반환한다."""
    try:
        import torch

        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"

_NO_PROXY = build_opener(ProxyHandler({}))

# 1차 평면 투영 및 자세/높이/색종이 오검출 필터 전역 상수
_PLANE_Z_CM = {
    "paper": 2.0,    # 뭉친 종이 공 1차 시차 투영 기준 높이(cm)
    "vinyl": 1.2,    # 납작한 비닐 1차 시차 투영 기준 높이(cm)
    "plastic": 2.25,  # 플라스틱(야쿠르트·요플레) 1차 시차 투영 기준 높이(cm)
    "other": 2.0,    # 미지 물체 기본 투영 높이(cm)
}
# 빈 색종이 필터(R1 마스크 색·R2 박스 색·색종이 보이는 비율)용 색종이 HSV 범위. 3단 규칙 문턱이 이 범위로 잡혔다.
# 파랑을 아래 상향 범위로 바꾸면 일부 녹화(230938_plastic 등)에서 색종이 자체 화소(S<150)가 빠져 가림 비율이 0.65로 커지고,
# 재생 514프레임 빈 색종이 오검출이 22/677(비점유)·49/677(전부 점유) 통과했다(이 범위로는 677/677 차단, 실물 오차단 0/490).
_SHEET_HSV_RANGES = {
    "paper": ((95, 70, 50), (130, 255, 255)),     # 파랑 색종이 HSV 범위(검정 매트도 일부 들어감 → 필터는 마스크·면적 기준이라 영향 작음)
    "vinyl": ((45, 60, 50), (90, 255, 255)),      # 연두/초록 색종이 HSV 범위
    "plastic": ((5, 70, 70), (28, 255, 255)),     # 주황 색종이 HSV 범위
}
# 색종이 위치 재측정(detect_sheets)용 범위. 파랑만 H·S 하한을 올렸다(2026-12-08):
# 검정 매트(H102~105, S107~119, V70~78)가 필터용 파랑 범위에 들어 색종이 주변 매트의 83%(중앙값)가 파랑으로 잡혀
# detect_sheets가 재생 514프레임에서 파랑 색종이를 0회 검출했다. 상향 후 500/514 검출(나머지는 물체가 덮은 프레임),
# 주변 매트 파랑 비율 최대 0.1%. V 하한 50 유지 근거: 12:10~12:33 녹화의 어두운 파랑 색종이(H120, S160~179, V69~88)를
# agy 제안 V>=100으로 자르면 최신 108프레임 중 30회를 놓친다.
_SHEET_DETECT_HSV_RANGES = {
    **_SHEET_HSV_RANGES,
    "paper": ((106, 150, 50), (130, 255, 255)),
}
# 색종이에 걸친 컵 마스크에서 노출된 색종이 화소만 빼는 '엄격한' 색종이 색. 반투명 컵에 비친 색종이(채도 중앙값 95, 명도 196,
# fable 1.4절 실측)는 남기고 노출된 색종이(채도 150 이상)만 뺀다. 초록·주황은 agy P0-1 제안값(실측 순색 S>=172)이다.
_SHEET_STRICT_HSV_RANGES = {
    "paper": _SHEET_DETECT_HSV_RANGES["paper"],
    "vinyl": ((45, 130, 80), (92, 255, 255)),
    "plastic": ((5, 110, 110), (28, 255, 255)),
}
CUP_MASK_CLEAN_DILATE_PX: int = 3  # 노출 색종이 화소 제거 전 팽창 커널(px): 색종이 가장자리 반화소 번짐까지 함께 뺀다
CUP_MASK_CLEAN_OPEN_PX: int = 7  # 제거 후 열림 커널(px): 색종이와 컵 사이 1~3px 다리를 끊어 가장 큰 성분만 컵으로 남긴다
SHEET_FP_AREA_RES_CM: float = 0.05  # R0 구역 밖 면적·색종이 겹침 면적 래스터 해상도(cm/px, 1px=0.0025cm²)
LATENT_MODES: Tuple[str, ...] = ("off", "shadow", "assist")  # 잠재 분류기 연결 단계(off: 호출 안 함, shadow: 기록만, assist: 제한 보정)
SHEET_TAPE_GLARE_HSV: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = (
    (0, 0, 170),
    (180, 68, 255),
)  # 색종이 위 투명 스카치테이프 백색 반사(고명도·저채도) HSV 범위

# 플라스틱 정립 컵·야쿠르트 자세/높이 추정 상수
YAKULT_MAX_WIDTH_CM: float = 5.0  # 세운 야쿠르트 병 최대 단축 폭(cm)
YAKULT_STANDING_HEIGHT_CM: float = 8.4  # 세운 야쿠르트 병 실측 높이(cm)
YAKULT_CUP_EXCLUDE_HEIGHT_CM: float = 7.5  # 적색 바닥 원이 없는 고신장 세운 용기(야쿠르트 등)를 컵에서 제외하는 최소 높이(cm)
CUP_UPRIGHT_MIN_WIDTH_CM: float = 6.2  # 정립 요플레 컵 상단 테두리 최소 투영 폭(cm, plane_z=5.27cm의 5.7cm를 init_z=2.25cm로 환산: 6.19cm)
CUP_UPRIGHT_MAX_WIDTH_CM: float = 7.8  # 정립 요플레 컵 상단 테두리 최대 투영 폭(cm)
CUP_UPRIGHT_MAX_ASPECT: float = 1.06  # 기하만으로 정립 요플레 컵으로 판별할 투영 세장비 상한 (6.84x7.36 누운 컵은 1.076)
CUP_SYMMETRIC_UPRIGHT_MAX_ASPECT: float = 1.18  # 다각형 테이퍼가 대칭인 정립 요플레 컵을 세장비 지터(1.06~1.18)에서도 정립으로 유지하는 상한
CUP_SYMMETRIC_UPRIGHT_MAX_ASYM_CM: float = 0.35  # 누운 사다리꼴 컵과 구분할 정립 사각 플랜지 최대 테이퍼 비대칭(cm)
CUP_UPRIGHT_HEIGHT_CM: float = 6.2  # 정립 요플레 컵 실측 근사 높이(cm)
CUP_UPRIGHT_PROJ_PLANE_RATIO: float = 0.85  # 정립 컵 상단 플랜지 시차 보정 투영 평면 비율(바닥 투영 시차 오차 제거)
CUP_UPRIGHT_MIN_WIDTH_AT_TOP_CM: float = 5.7  # 적색 바닥 마커 미검출 시 정립 컵으로 판정할 최소 폭(cm, 적색 마커가 있으면 이 값 이상이어도 inverted 확정)
# 세장비가 1:1에 가까운 누운 사다리꼴 컵이 마스크 1~2px 지터로 standing(6.2)↔lying(폭×0.92)을 오가는 깜빡임 차단용 비대칭 경계.
# 근거(이전 작업자 실측 전달값, 재측정 아님): 위에서 본 정립 컵은 사각 플랜지라 taper_asym≈0.06cm,
# 누운 사다리꼴 컵(입구 6.53cm vs 바닥 5.45cm)은 taper_asym≈1.09cm → 두 경계 모두 그 사이에 양쪽 여유를 두고 잡았다.
# 두 값이 다른 이유:
#  (1) 측정 평면 차이: 강등 값은 z=0 바닥 투영(pts_z0), 정립 상한은 정립 플랜지 평면(z=6.2×0.85≈5.27cm) 재투영 footprint에서 잰다.
#      카메라 높이 ≈40.1cm(configs/calib/ribbon_pose_current.json R·t로 계산한 c_rob z)라 z=0 투영이 약 40.1/(40.1-5.27)≈1.15배 크므로
#      0.40@z=0 ≈ 0.35@플랜지 평면 → 두 경로가 사실상 같은 물리 비대칭에서 끊겨 obj.posture와 cup_obs.posture가 어긋나지 않는다.
#  (2) 이력 여유: 1차 lying→standing 승격은 asym<0.25(CUP_SYMMETRIC_UPRIGHT_MAX_ASYM_CM), standing→lying 강등은 asym>=0.40으로
#      0.25~0.40 구간은 1차 기하 판정을 그대로 유지한다(강등은 높이·재투영 평면까지 바꾸므로 더 큰 증거를 요구).
CUP_UPRIGHT_STANDING_MAX_ASYM_CM: float = 0.35  # analyze_cup_observation: standing 컵을 upright로 확정할 재투영 footprint 테이퍼 비대칭 상한(cm)
CUP_LYING_DEMOTE_MIN_ASYM_CM: float = 0.40  # detect_frame: 1차 standing 컵을 plane_z 재투영 전에 lying으로 강등할 z=0 투영 테이퍼 비대칭 하한(cm)

# 요플레 바닥 빨간 원 마커 인식 상수 (주황 색종이 H=10~26 제외, 순수 적색 HSV 추출)
CUP_RED_MARKER_H_LOW_MAX: int = 9  # 순수 적색 저각 Hue 상한 (주황 10 이상과 분리)
CUP_RED_MARKER_H_HIGH_MIN: int = 165  # 순수 적색 고각 Hue 하한
CUP_RED_MARKER_S_MIN: int = 80  # 적색 마커 최소 채도
CUP_RED_MARKER_V_MIN: int = 70  # 적색 마커 최소 명도
CUP_RED_INVERTED_MIN_RATIO: float = 0.018  # 등방성 컵 크롭 내 적색 비율이 이 값 이상이면 뒤집힌 컵(inverted) 확정(실측 8.47%)
CUP_RED_ON_PLASTIC_SHEET_INVERTED_MIN_RATIO: float = 0.05  # 주황 플라스틱 색종이 위 컵은 배경 가장자리 색 번짐(~2.5%) 배제를 위해 5% 이상만 inverted 확정
CUP_RED_SWAP_MAX_CONTRADICT_ASYM_CM: float = 0.45  # 기하 테이퍼 비대칭이 이 값 이상인데 적색 마커가 넓은 끝(입구) 쪽이면 주황 배경 번짐으로 보고 mouth↔bottom 역전을 차단
CUP_RED_LYING_MIN_PIXELS: int = 30  # 누운 컵 크롭에서 바닥 빨간 원 중심 좌표를 추출할 최소 적색 화소 수(px)
CUP_INVERTED_TOP_Z_CM: float = 4.8  # 뒤집힌 컵 상단 빨간 원 평면을 로봇 좌표로 재투영할 높이(cm)

# 빈 색종이 + 테이프 광택 오검출 차단 상수
SHEET_FP_HALF_X_CM: float = 3.4  # 5x5cm 색종이 중심 X 오검출 판정 반폭(cm)
SHEET_FP_MIN_Y_OFFSET_CM: float = -3.4  # 색종이 중심 Y 하단 판정 오프셋(cm)
SHEET_FP_MAX_Y_OFFSET_CM: float = 4.2  # 색종이 중심 Y 상단(고정 투명 테이프 반사 영역 포함) 오검출 판정 오프셋(cm)
SHEET_COLOR_MIN_RATIO: float = 0.18  # 비점유 색종이 오검출로 판정할 최소 색종이 색상 화소 비율
SHEET_FP_STRONG_COLOR_MIN_RATIO: float = 0.45  # 다각형 일부가 걸쳐도 명백한 빈 색종이 오검출로 볼 강한 색상 비율
SHEET_FP_MAX_CONF: float = 0.85  # 비점유 색종이 위 고신뢰 실제 물체(투명 비닐 등) 오삭제 방지용 신뢰도 상한
SHEET_CONTAINED_POLY_MIN_RATIO: float = 0.60  # 검출 다각형 꼭짓점이 색종이+테이프 영역 안에 갇힌 최소 비율
SHEET_GLARE_COMBINED_MIN_RATIO: float = 0.28  # 비점유 색종이+테이프 광택 합산 오검출 최소 비율
SHEET_CROSS_MAT_COLOR_MIN_RATIO: float = 0.12  # 점유 상태라도 타 재질 오검출(예: 주황 색종이->종이) 시 요구할 최소 색종이 색상 비율
SHEET_CROSS_MAT_COMBINED_MIN_RATIO: float = 0.30  # 점유 상태 타 재질 오검출 차단용 색종이+테이프 광택 합산 비율
SHEET_CROSS_MAT_LOW_CONF_MAX: float = 0.90  # 색종이+테이프 반사에 의한 저신뢰 오검출 신뢰도 상한
SHEET_FP_GLARE_SAME_MAT_MAX_CONF: float = 0.70  # 비점유 광택 분기에서 동일 재질(예: 주황 색종이 위 흰 요플레)의 오삭제를 막는 신뢰도 상한
MIN_WORKSPACE_Y_CM: float = 5.0  # 로봇 작업판 최소 전방 Y 한계(cm)
WORKSPACE_ARC_MARGIN_CM: float = 2.5  # 반경 23cm 호 외곽 허용 여유(cm)
STILL_AT_SHEET_CONF_MIN_STATE: float = 0.78  # 색종이 위 저신뢰 검출에 Qwen background_sheet 검증을 돌릴 신뢰도 상한

# 변형 물체 파지 중심 보정: 묶은 비닐 매듭 꼬리·찌그러진 봉지처럼 오목하거나 한쪽으로 삐져나온 마스크에서
# minAreaRect 중심이 빈 곳·얇은 꼬리에 놓여 집게가 빈손으로 닫히는 실패를 막는다(최대 내접원 = 거리 변환 최댓값).
GRASP_CENTER_MIC_MATERIALS: Tuple[str, ...] = ("vinyl", "paper")  # plastic은 컵 전용 파지 규칙(grasp_strategy)이 따로 있어 제외
GRASP_CENTER_MIC_RES_CM: float = 0.05  # 래스터 해상도(cm/px): 5cm 물체=100px, 14.4cm 비닐=288px, 꼭짓점 반올림 오차 ±0.025cm
GRASP_CENTER_MIC_TIE_PX: float = 1.0  # 거리 변환 최댓값 동률 허용(px): 경계 래스터화 오차(양쪽 각 ±0.5px)로 생기는 평탄 영역 값 흔들림 흡수
GRASP_CENTER_MIC_MAX_SPAN_CM: float = 60.0  # 래스터화할 다각형 최대 변 길이(cm): 작업판 격자(56×32cm, _compute_footprint_overlaps)보다 큰 지평선 근처 투영은 건너뜀
# 사각형 중심 내접 거리(그 점→마스크 경계 거리) / 최대 내접원 반지름이 이 값 미만일 때만 최대 내접원 중심으로 바꾼다.
# 근거: 중심 대칭 볼록 도형(원·정사각형·직사각형·타원)은 minAreaRect 중심이 대칭 중심이고, 원 B(p,r)이 도형 안이면
#       대칭으로 B(-p,r)도 안, 볼록성으로 B(0,r)도 안이므로 비율이 이론상 정확히 1.0이다(tests/test_grasp_center.py 실측 1.00~1.04, 반지름 래스터 오차로 1 이상).
#       비대칭 볼록인 사다리꼴(폭 6→2cm, 길이 10cm)도 0.80으로 0.5와 0.3 떨어져 있다.
#       내접 거리는 1-립시츠 함수라 발동 시 이동 거리 >= (1-0.5)×r 이므로 작은 흔들림 수준의 이동은 생기지 않는다.
GRASP_CENTER_MIC_MIN_DEPTH_RATIO: float = 0.5
# 근거(experiments/20261208_detector_replay/README.md): 아령형 매듭 비닐은 rect_center가 단단한 중앙 매듭(rect_depth=0.98~1.48cm) 위에 있어도
# 양끝 공기주머니 반지름 대비 ratio<0.5가 나와 66/67프레임에서 주머니 쪽으로 이탈했다. depth<0.70cm(국소 폭<1.4cm 또는 마스크 밖)일 때만 옮긴다.
GRASP_CENTER_MIC_MAX_RECT_DEPTH_CM: float = 0.70


def _lying_plastic_height_cm(width_cm: float) -> float:
    """누운 플라스틱(컵·야쿠르트) 근사 높이(cm) = 단축 폭×0.92를 [3.2, 6.6]으로 제한(1차 판정·detect_frame 강등 공용)."""
    return round(min(6.6, max(3.2, float(width_cm) * 0.92)), 2)


def mask_crop_with_polygon(
    crop_bgr: np.ndarray,
    mask_in_crop: Optional[np.ndarray],
    *,
    dilate_px: int = 2,
    pad_val: int = 114,
) -> np.ndarray:
    """세그멘테이션 마스크 외곽 배경(로봇 베이스·색종이 혼입)을 중성 회색(`pad_val`)으로 가린다."""
    if crop_bgr is None or crop_bgr.size == 0 or mask_in_crop is None:
        return crop_bgr
    fg = (np.asarray(mask_in_crop) > 0).astype(np.uint8)
    if fg.shape[:2] != crop_bgr.shape[:2] or int(fg.sum()) < 4:
        return crop_bgr
    if int(dilate_px) > 0:
        k = 2 * int(dilate_px) + 1
        fg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    out = np.full_like(crop_bgr, int(pad_val))
    keep = fg > 0
    out[keep] = crop_bgr[keep]
    return out


def apply_gray_world_wb(
    crop_bgr: np.ndarray,
    mask_in_crop: Optional[np.ndarray] = None,
    *,
    gain_clip: Tuple[float, float] = (0.75, 1.35),
) -> np.ndarray:
    """Gray-World 색항등성 정규화로 청록(cyan) 등 조명 화이트밸런스 편향을 줄인다."""
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr
    arr = crop_bgr.astype(np.float32)
    fg = None
    if mask_in_crop is not None:
        m = np.asarray(mask_in_crop) > 0
        if m.shape[:2] == crop_bgr.shape[:2] and int(m.sum()) >= 16:
            fg = m
    means = arr[fg].mean(axis=0) if fg is not None else arr.reshape(-1, 3).mean(axis=0)
    gray = float(means.mean())
    if gray < 1.0 or np.any(means < 1.0):
        return crop_bgr
    gains = np.clip(gray / np.maximum(means, 1.0), float(gain_clip[0]), float(gain_clip[1]))
    corrected = np.clip(arr * gains.reshape(1, 1, 3), 0.0, 255.0).astype(np.uint8)
    if fg is not None:
        # pad_val 배경은 변색되지 않게 원래 값 유지
        out = crop_bgr.copy()
        out[fg] = corrected[fg]
        return out
    return corrected


def _mask_hue_fraction(frame_bgr: np.ndarray, poly_px: np.ndarray, lo: int, hi: int) -> float:
    """다각형 마스크 안에서 색상(H, OpenCV 0~179)이 [lo, hi]인 유채색 화소 비율. lo > hi면 0을 지나는 구간(빨강)."""
    h_img, w_img = frame_bgr.shape[:2]
    mask = np.zeros((h_img, w_img), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(poly_px, dtype=np.int32).reshape(-1, 2)], 1)
    n = int(mask.sum())
    if n <= 0:
        return 0.0
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    sel = (mask > 0) & (hsv[..., 1] > 60) & (hsv[..., 2] > 50)
    hue = hsv[..., 0][sel]
    hit = ((hue >= lo) & (hue <= hi)) if lo <= hi else ((hue >= lo) | (hue <= hi))
    return float(hit.sum()) / float(n)


def task1_known_object_override(
    frame_bgr: np.ndarray,
    poly_px: np.ndarray,
    material: str,
    width_cm: float,
    length_cm: float,
    known_cfg: Mapping[str, Any],
) -> Optional[Tuple[str, str, float, float]]:
    """Task1 신규 물체(`configs/task_spec.json` `task1_known_objects`)를 마스크 색으로 찾아 규격 자세·높이를 돌려준다.

    반환 `(이름, 자세, 높이cm, 색 비율)` 또는 None. 상자(`standing_max_aspect` 있음)는 1차 투영 길이/폭 비로
    서 있음(높이=가장 긴 변)과 누움을 가른다. 누우면 위에서 보이는 폭이 넓은 면이면 높이=가장 짧은 변, 좁은 면이면 가운데 변.
    봉지는 `flat_pouch`, 높이 `pouch_height_cm`.
    """
    for name, spec in known_cfg.items():
        if name.startswith("_") or not isinstance(spec, Mapping) or spec.get("material") != material:
            continue
        lo, hi = spec.get("hue_range") or spec.get("hue_range_wrap")
        frac = _mask_hue_fraction(frame_bgr, poly_px, int(lo), int(hi))
        if frac < float(spec["min_hue_frac"]):
            continue
        if "standing_max_aspect" in spec:
            dims = sorted(float(v) for v in spec["size_cm"])  # [가장 짧은 변, 가운데 변, 가장 긴 변]
            aspect = max(width_cm, length_cm) / max(min(width_cm, length_cm), 0.1)
            if aspect < float(spec["standing_max_aspect"]):
                return name, "standing", dims[2], frac
            # 누움: 위에서 넓은 면(가운데 변 폭)이 보이면 짧은 변이 높이, 좁은 면이 보이면 가운데 변이 높이
            wide = min(width_cm, length_cm) >= float(spec["lying_wide_face_min_width_cm"])
            return name, "lying", (dims[0] if wide else dims[1]), frac
        return name, "flat_pouch", float(spec["pouch_height_cm"]), frac
    return None


def _known_object_duplicates(
    objects: Sequence[DetectedObject],
    footprints_cm: Mapping[int, List[List[float]]],
    overlaps: Mapping[int, List[Dict[str, Any]]],
    known_tids: Mapping[int, Tuple[str, float]],
    known_cfg: Mapping[str, Any],
) -> Dict[int, str]:
    """Task1 신규 물체와 같은 재질로 크게 겹친 다른 검출을 중복으로 골라 `{번호: 메모}`로 돌려준다.

    겹침 비율 = 겹친 넓이 / 두 발자국 중 작은 넓이. 문턱은 `task1_known_objects.<이름>.duplicate_min_overlap_ratio`.
    둘 다 같은 이름으로 확인됐으면 `(발자국 넓이 × 신뢰도)`가 큰 전체 마스크를 남긴다(반쪽 조각이 전체 봉지를 지우지 않도록).
    """
    by_id = {o.track_id: o for o in objects}

    def _score(tid: int) -> Tuple[float, float, float, float]:
        obj = by_id.get(tid)
        pts = footprints_cm.get(tid) or []
        area = abs(float(cv2.contourArea(np.asarray(pts, dtype=np.float32)))) if len(pts) >= 3 else 0.0
        conf = float(obj.confidence) if obj is not None else 0.0
        return (area * conf, conf, area, float(known_tids[tid][1]))

    out: Dict[int, str] = {}
    for k_tid, (k_name, _k_frac) in sorted(known_tids.items(), key=lambda kv: _score(kv[0]), reverse=True):
        spec = known_cfg.get(k_name) or {}
        ratio_min = spec.get("duplicate_min_overlap_ratio")
        k_obj = by_id.get(k_tid)
        if ratio_min is None or k_obj is None or k_tid in out:
            continue
        k_area = abs(float(cv2.contourArea(np.asarray(footprints_cm[k_tid], dtype=np.float32))))
        for ov in overlaps.get(k_tid, []):
            o_tid = int(ov["other_id"])
            o_obj = by_id.get(o_tid)
            if o_obj is None or o_tid in out or o_obj.material != k_obj.material:
                continue
            if o_tid in known_tids and (known_tids[o_tid][0] != k_name or _score(o_tid) > _score(k_tid)):
                continue
            o_area = abs(float(cv2.contourArea(np.asarray(footprints_cm[o_tid], dtype=np.float32))))
            ratio = float(ov["overlap_cm2"]) / max(min(k_area, o_area), 1e-6)
            if ratio >= float(ratio_min):
                out[o_tid] = f"#{o_tid} {o_obj.material} 제거: Task1 {k_name}(#{k_tid})와 같은 물체로 판단(겹침 {ratio:.2f})"
    return out


def estimate_height_and_posture(
    material: str,
    cx_cm: float,
    cy_cm: float,
    width_cm: float,
    length_cm: float,
    major_axis_xy: Tuple[float, float],
    cam_pos_cm: Sequence[float] = (-1.765, 9.436, 40.111),
) -> Tuple[str, float]:
    """물체 재질·기하·카메라 시선 방향을 결합해 놓인 자세(`posture`)와 실측 근사 높이(cm)를 추정한다.

    - `plastic`: 카메라 직하점 기준 방사 벡터와 주축 정렬 및 폭/세장비로 `standing`(8.4cm) vs `lying`(폭×0.92) 판별.
    - `paper`: 뭉친 종이 공(`mound`), `clamp(width*0.75, 2.4, 4.8)`.
    - `vinyl`: 납작한 비닐(`flat`). `task_spec.json height_rules.vinyl.measured_height_cm`(사용자 실측 4.5cm)가 있으면 그 값,
      없으면 규칙 `clamp(min(width, 6.5)*0.34, 1.5, 2.6)`(상수도 같은 절에서 읽는다).
    """
    mat = str(material).lower().strip()
    w = max(0.5, float(width_cm))
    l = max(w, float(length_cm))

    if mat == "plastic":
        dx = float(cx_cm) - float(cam_pos_cm[0])
        dy = float(cy_cm) - float(cam_pos_cm[1])
        d = math.hypot(dx, dy)
        u_rad = (dx / d, dy / d) if d > 1e-6 else (1.0, 0.0)
        h_cam = max(float(cam_pos_cm[2]), 20.0)
        max_stand_len = w + d * (8.4 / max(h_cam - 8.4, 10.0)) + 1.4
        align = abs(float(major_axis_xy[0]) * u_rad[0] + float(major_axis_xy[1]) * u_rad[1])
        aspect = l / max(w, 0.1)
        if w <= YAKULT_MAX_WIDTH_CM and (aspect <= 1.25 or (align >= 0.85 and l <= max_stand_len)):
            return "standing", YAKULT_STANDING_HEIGHT_CM
        if CUP_UPRIGHT_MIN_WIDTH_CM <= w <= CUP_UPRIGHT_MAX_WIDTH_CM and aspect <= CUP_UPRIGHT_MAX_ASPECT:
            return "standing", CUP_UPRIGHT_HEIGHT_CM
        return "lying", _lying_plastic_height_cm(w)

    if mat == "paper":
        return "mound", round(min(4.8, max(2.4, w * 0.75)), 2)

    if mat == "vinyl":
        return "flat", vinyl_flat_height_cm(w)

    return "unknown", round(min(6.0, max(2.5, w * 0.70)), 2)


def vinyl_flat_height_cm(width_cm: float) -> float:
    """투명 비닐(규격 물체 아님)의 깊이 없는 경로 높이(cm). 실측값 우선, 없으면 종전 규칙(config 상수)."""
    cfg = (load_task_spec().get("height_rules") or {}).get("vinyl") or {}
    measured = cfg.get("measured_height_cm")
    if measured is not None:
        return round(float(measured), 2)
    cap = float(cfg.get("rule_width_cap_cm", 6.5))
    factor = float(cfg.get("rule_factor", 0.34))
    lo, hi = float(cfg.get("rule_min_cm", 1.5)), float(cfg.get("rule_max_cm", 2.6))
    return round(min(hi, max(lo, min(max(0.5, float(width_cm)), cap) * factor)), 2)


def _simplify_polygon_px(pts_px: np.ndarray) -> List[List[float]]:
    arr = np.asarray(pts_px, dtype=np.float32).reshape(-1, 2)
    if len(arr) < 3:
        return [[round(float(x), 1), round(float(y), 1)] for x, y in arr]
    perim = float(cv2.arcLength(arr.reshape(-1, 1, 2), True))
    approx = cv2.approxPolyDP(arr.reshape(-1, 1, 2), max(2.0, 0.008 * perim), True).reshape(-1, 2)
    if len(approx) < 3:
        approx = arr
    return [[round(float(x), 1), round(float(y), 1)] for x, y in approx]


def _fit_box_3d_pose(
    obs_bool: np.ndarray,
    obs_area: int,
    x0: float,
    y0: float,
    sx: float,
    sy: float,
    w_box: float,
    l_box: float,
    h_box: float,
    init_xy_cm: Tuple[float, float],
    project_fn: Callable[[np.ndarray], np.ndarray],
) -> Tuple[float, float, float, float]:
    """단일 치수 `(w_box, l_box, h_box)` 직육면체의 거친+미세 `(iou, cx, cy, yaw_deg)`를 맞춘다."""
    grid = int(obs_bool.shape[0])
    hw, hl = 0.5 * w_box, 0.5 * l_box
    local_offsets = np.array(
        [
            [-hw, -hl, 0.0],
            [hw, -hl, 0.0],
            [hw, hl, 0.0],
            [-hw, hl, 0.0],
            [-hw, -hl, h_box],
            [hw, -hl, h_box],
            [hw, hl, h_box],
            [-hw, hl, h_box],
        ],
        dtype=float,
    )

    def _eval_batch(cands: List[Tuple[float, float, float]]) -> Tuple[float, float, float, float]:
        n = len(cands)
        pts_3d = np.empty((n, 8, 3), dtype=float)
        for i, (cx, cy, yaw_deg) in enumerate(cands):
            yr = math.radians(yaw_deg)
            c, s = math.cos(yr), math.sin(yr)
            lx = local_offsets[:, 0]
            ly = local_offsets[:, 1]
            pts_3d[i, :, 0] = cx + lx * c - ly * s
            pts_3d[i, :, 1] = cy + lx * s + ly * c
            pts_3d[i, :, 2] = local_offsets[:, 2]
        proj = np.asarray(project_fn(pts_3d.reshape(-1, 3)), dtype=float).reshape(n, 8, 2)
        best = (-1.0, cands[0][0], cands[0][1], cands[0][2])
        pred_mask = np.empty((grid, grid), dtype=np.uint8)
        for i in range(n):
            p = proj[i]
            if not np.all(np.isfinite(p)):
                continue
            ps = np.stack([(p[:, 0] - x0) * sx, (p[:, 1] - y0) * sy], axis=1)
            hull = cv2.convexHull(np.rint(ps).astype(np.int32))
            pred_mask.fill(0)
            cv2.fillConvexPoly(pred_mask, hull, 1)
            pred_bool = pred_mask > 0
            inter = int(np.logical_and(obs_bool, pred_bool).sum())
            if inter <= 0:
                continue
            union = int(obs_area + int(pred_bool.sum()) - inter)
            iou = float(inter) / float(max(union, 1))
            if iou > best[0]:
                best = (iou, cands[i][0], cands[i][1], cands[i][2])
        return best

    ix, iy = float(init_xy_cm[0]), float(init_xy_cm[1])
    coarse = [
        (ix + dx, iy + dy, float(y))
        for y in range(0, 180, 15)
        for dx in (-0.9, 0.0, 0.9)
        for dy in (-0.9, 0.0, 0.9)
    ]
    best_iou, bx, by, byaw = _eval_batch(coarse)
    if best_iou < 0.25:
        return best_iou, bx, by, byaw
    fine = [
        (bx + dx, by + dy, float((byaw + dyaw) % 180.0))
        for dyaw in range(-12, 13, 3)
        for dx in (-0.4, -0.2, 0.0, 0.2, 0.4)
        for dy in (-0.4, -0.2, 0.0, 0.2, 0.4)
    ]
    return _eval_batch(fine)


def _prepare_cuboid_obs_grid(
    poly_px: np.ndarray,
    grid: int = 72,
) -> Optional[Tuple[np.ndarray, np.ndarray, int, float, float, float, float]]:
    pts_obs = np.asarray(poly_px, dtype=np.float32).reshape(-1, 2)
    if len(pts_obs) < 3:
        return None
    x0, y0 = float(pts_obs[:, 0].min()) - 18.0, float(pts_obs[:, 1].min()) - 18.0
    x1, y1 = float(pts_obs[:, 0].max()) + 18.0, float(pts_obs[:, 1].max()) + 18.0
    sx = float(grid - 1) / max(x1 - x0, 8.0)
    sy = float(grid - 1) / max(y1 - y0, 8.0)
    obs_scaled = np.stack([(pts_obs[:, 0] - x0) * sx, (pts_obs[:, 1] - y0) * sy], axis=1)
    obs_mask = np.zeros((grid, grid), dtype=np.uint8)
    cv2.fillPoly(obs_mask, [np.rint(obs_scaled).astype(np.int32)], 1)
    obs_bool = obs_mask > 0
    obs_area = int(obs_bool.sum())
    if obs_area < 8:
        return None
    return pts_obs, obs_bool, obs_area, x0, y0, sx, sy


def fit_standing_cuboid_3d(
    poly_px: np.ndarray,
    size_cm: Sequence[float],
    init_xy_cm: Tuple[float, float],
    project_fn: Callable[[np.ndarray], np.ndarray],
    *,
    min_iou: float = 0.65,
) -> Optional[Tuple[float, float, float, float, float, Tuple[float, float], Tuple[float, float], float]]:
    """보정된 3D→픽셀 투영으로 서 있는 직육면체(`W×L×H`)의 `(cx, cy, yaw)`를 2D 마스크에 맞춘다.

    반환 `(cx_cm, cy_cm, width_cm, length_cm, grasp_yaw_deg, u_min, u_maj, iou)` 또는 `None`.
    """
    if len(size_cm) < 3:
        return None
    dims = sorted(float(v) for v in size_cm[:3])
    w_box, l_box, h_box = dims[0], dims[1], dims[2]
    if w_box <= 0.2 or l_box <= 0.2 or h_box <= 0.5:
        return None
    prep = _prepare_cuboid_obs_grid(poly_px)
    if prep is None:
        return None
    _, obs_bool, obs_area, x0, y0, sx, sy = prep
    best_iou, bx, by, byaw = _fit_box_3d_pose(
        obs_bool, obs_area, x0, y0, sx, sy, w_box, l_box, h_box, init_xy_cm, project_fn
    )
    if best_iou < float(min_iou):
        return None
    yr = math.radians(byaw)
    u_min = (round(math.cos(yr), 6), round(math.sin(yr), 6))
    u_maj = (round(-math.sin(yr), 6), round(math.cos(yr), 6))
    yaw_out = round(math.degrees(math.atan2(u_min[1], u_min[0])), 2)
    return round(bx, 2), round(by, 2), round(w_box, 2), round(l_box, 2), yaw_out, u_min, u_maj, round(best_iou, 4)


def fit_cuboid_postures_3d(
    poly_px: np.ndarray,
    size_cm: Sequence[float],
    pixel_to_robot_fn: Callable[..., np.ndarray],
    robot_to_pixel_fn: Callable[[np.ndarray], np.ndarray],
    *,
    frame_bgr: Optional[np.ndarray] = None,
    hue_range: Optional[Tuple[int, int]] = None,
    cam_pos_cm: Sequence[float] = (-1.765, 9.436, 40.111),
    min_iou: float = 0.65,
) -> Optional[Tuple[str, float, float, float, float, float, float, Tuple[float, float], Tuple[float, float], float, Dict[str, float]]]:
    """3가지 물리 자세(`standing` / `lying_wide` / `lying_narrow`)의 3D 직육면체 투영 IoU를 겨뤄 자세·치수·yaw를 확정한다.

    반환 `(posture_std, height_cm, cx, cy, width_cm, length_cm, grasp_yaw, u_min, u_maj, iou, scores_dict)` 또는 `None`.
    극단 외곽에서 카메라 방사선과 나란히 놓여 `standing`과 `lying_*` IoU 차가 `0.05` 이내일 때는
    z=0 방사 원근 폭 배율(바깥 끝 / 안쪽 끝)과 `standing` 예측 윗면 색상 밀도로 타이브레이크한다.
    """
    if len(size_cm) < 3:
        return None
    dims = sorted(float(v) for v in size_cm[:3])
    w_s, l_s, h_s = dims[0], dims[1], dims[2]
    if w_s <= 0.2 or l_s <= 0.2 or h_s <= 0.5:
        return None
    prep = _prepare_cuboid_obs_grid(poly_px)
    if prep is None:
        return None
    pts_obs, obs_bool, obs_area, x0, y0, sx, sy = prep

    hypotheses: Tuple[Tuple[str, float, float, float], ...] = (
        ("standing", w_s, l_s, h_s),
        ("lying_wide", l_s, h_s, w_s),
        ("lying_narrow", w_s, h_s, l_s),
    )
    results: Dict[str, Tuple[float, float, float, float, float, float, float]] = {}
    for label, wb, lb, hb in hypotheses:
        rob_init = np.asarray(pixel_to_robot_fn(pts_obs, z_cm=0.5 * hb), dtype=float)
        if len(rob_init) < 3 or not np.all(np.isfinite(rob_init)):
            continue
        rect = cv2.minAreaRect(rob_init.astype(np.float32))
        init_xy = (float(rect[0][0]), float(rect[0][1]))
        iou, bx, by, byaw = _fit_box_3d_pose(
            obs_bool, obs_area, x0, y0, sx, sy, wb, lb, hb, init_xy, robot_to_pixel_fn
        )
        results[label] = (iou, wb, lb, hb, bx, by, byaw)

    if not results:
        return None

    scores_dict = {k: round(float(v[0]), 4) for k, v in results.items()}
    lying_keys = [k for k in ("lying_wide", "lying_narrow") if k in results]
    stand_entry = results.get("standing")
    best_lying_key = max(lying_keys, key=lambda k: results[k][0]) if lying_keys else None
    lying_entry = results[best_lying_key] if best_lying_key is not None else None

    chosen_key: Optional[str] = None
    if stand_entry is not None and lying_entry is not None and abs(stand_entry[0] - lying_entry[0]) <= 0.05 and max(stand_entry[0], lying_entry[0]) >= float(min_iou):
        # 극단 외곽 방사 정렬 타이브레이커: z=0 투영 원근 배율 + 예측 윗면 색상 밀도
        stand_bonus = 0.0
        pts_z0 = np.asarray(pixel_to_robot_fn(pts_obs, z_cm=0.0), dtype=float)
        if len(pts_z0) >= 4 and np.all(np.isfinite(pts_z0)):
            mx, my = float(pts_z0[:, 0].mean()), float(pts_z0[:, 1].mean())
            dx, dy = mx - float(cam_pos_cm[0]), my - float(cam_pos_cm[1])
            d_cam = math.hypot(dx, dy)
            if d_cam > 1e-6:
                ur = np.array([dx / d_cam, dy / d_cam], dtype=float)
                ut = np.array([-ur[1], ur[0]], dtype=float)
                s_proj = pts_z0 @ ur
                t_proj = pts_z0 @ ut
                s_lo, s_hi = np.quantile(s_proj, 0.25), np.quantile(s_proj, 0.75)
                near_t = t_proj[s_proj <= s_lo]
                far_t = t_proj[s_proj >= s_hi]
                if len(near_t) >= 2 and len(far_t) >= 2:
                    w_near = float(near_t.max() - near_t.min())
                    w_far = float(far_t.max() - far_t.min())
                    persp_ratio = w_far / max(w_near, 0.2)
                    if persp_ratio >= 1.24:
                        stand_bonus += 0.04
                    elif persp_ratio <= 1.16:
                        stand_bonus -= 0.04
        if frame_bgr is not None and hue_range is not None:
            _, sw_b, sl_b, sh_b, sbx, sby, sbyaw = stand_entry
            syr = math.radians(sbyaw)
            sc, ss = math.cos(syr), math.sin(syr)
            top_corners = np.array(
                [
                    [sbx + sx_ * sc - sy_ * ss, sby + sx_ * ss + sy_ * sc, sh_b]
                    for sx_, sy_ in (
                        (-0.5 * sw_b, -0.5 * sl_b),
                        (0.5 * sw_b, -0.5 * sl_b),
                        (0.5 * sw_b, 0.5 * sl_b),
                        (-0.5 * sw_b, 0.5 * sl_b),
                    )
                ],
                dtype=float,
            )
            top_px = np.asarray(robot_to_pixel_fn(top_corners), dtype=float)
            if np.all(np.isfinite(top_px)):
                top_hue_frac = _mask_hue_fraction(frame_bgr, top_px, int(hue_range[0]), int(hue_range[1]))
                if top_hue_frac >= 0.35:
                    stand_bonus += 0.03
        chosen_key = "standing" if (stand_entry[0] + stand_bonus) >= lying_entry[0] else best_lying_key
    else:
        chosen_key = max(results.keys(), key=lambda k: results[k][0])

    assert chosen_key is not None
    iou, wb, lb, hb, bx, by, byaw = results[chosen_key]
    if iou < float(min_iou):
        return None
    posture_std = "standing" if chosen_key == "standing" else "lying"
    yr = math.radians(byaw)
    u_min = (round(math.cos(yr), 6), round(math.sin(yr), 6))
    u_maj = (round(-math.sin(yr), 6), round(math.cos(yr), 6))
    yaw_out = round(math.degrees(math.atan2(u_min[1], u_min[0])), 2)
    return (
        posture_std,
        round(hb, 2),
        round(bx, 2),
        round(by, 2),
        round(wb, 2),
        round(lb, 2),
        yaw_out,
        u_min,
        u_maj,
        round(iou, 4),
        scores_dict,
    )


def _rect_geometry(pts_2d: np.ndarray) -> Tuple[float, float, float, float, Tuple[float, float], Tuple[float, float], float]:
    """2D 다각형 점군에서 minAreaRect 중심, 폭/길이, 주축/단축 단위벡터, 집게 yaw(deg)를 계산."""
    pts = np.asarray(pts_2d, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 4:
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        return cx, cy, 2.0, 2.0, (1.0, 0.0), (0.0, 1.0), 90.0
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)
    e0 = box[1] - box[0]
    e1 = box[2] - box[1]
    l0 = float(np.linalg.norm(e0))
    l1 = float(np.linalg.norm(e1))
    if l0 <= l1:
        minor_v, w_cm = e0, l0
        major_v, l_cm = e1, l1
    else:
        minor_v, w_cm = e1, l1
        major_v, l_cm = e0, l0
    w_cm = max(1.5, w_cm)
    l_cm = max(w_cm, l_cm)
    u_maj = (float(major_v[0] / max(l_cm, 1e-6)), float(major_v[1] / max(l_cm, 1e-6)))
    u_min = (float(minor_v[0] / max(w_cm, 1e-6)), float(minor_v[1] / max(w_cm, 1e-6)))
    yaw_deg = round(math.degrees(math.atan2(u_min[1], u_min[0])), 2)
    return float(rect[0][0]), float(rect[0][1]), w_cm, l_cm, u_maj, u_min, yaw_deg


def _max_inscribed_circle(
    poly_cm: Sequence[Sequence[float]],
    res_cm: float = GRASP_CENTER_MIC_RES_CM,
) -> Optional[Tuple[float, float, float]]:
    """다각형(로봇 평면 cm)을 `res_cm` 격자로 래스터화해 `cv2.distanceTransform` 최댓값으로 최대 내접원 `(cx, cy, r)`을 구한다.

    - 최댓값 동률 화소가 여러 개(직사각형 중심축처럼 평탄)면 동률 화소 외접 사각형 가운데에 가장 가까운 동률 화소를 골라
      래스터 순서 때문에 한쪽 끝으로 쏠리지 않게 하며, 고른 점은 항상 동률 화소(마스크 안)다.
      (화소 수 가중 무게중심은 꼭짓점 반올림으로 띠 한쪽이 1px 두꺼우면 그쪽으로 끌려 45° 2×10cm 띠에서 1.0cm 치우쳤고,
      외접 사각형 가운데는 3~12cm 직사각형 전 각도에서 0.07cm 이내였다.)
    - 반지름은 래스터 값 대신 원래 다각형에 대한 `cv2.pointPolygonTest` 정확 거리로 다시 잰다.
    """
    pts = np.asarray(poly_cm, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3 or not np.all(np.isfinite(pts)) or res_cm <= 0.0:
        return None
    lo = pts.min(axis=0)
    span = pts.max(axis=0) - lo
    if float(span.max()) > GRASP_CENTER_MIC_MAX_SPAN_CM:
        return None
    pad = 2  # 경계 화소가 배경(0)과 맞닿도록 둘레에 두는 여백(px)
    gw = int(math.ceil(float(span[0]) / res_cm)) + 2 * pad + 1
    gh = int(math.ceil(float(span[1]) / res_cm)) + 2 * pad + 1
    grid = (np.round((pts - lo) / res_cm) + pad).astype(np.int32)
    mask = np.zeros((gh, gw), dtype=np.uint8)
    cv2.fillPoly(mask, [grid.reshape(-1, 1, 2)], 255)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d_max = float(dist.max())
    if d_max <= 0.0:
        return None
    ys, xs = np.nonzero(dist >= d_max - GRASP_CENTER_MIC_TIE_PX)
    mid_x, mid_y = 0.5 * float(xs.min() + xs.max()), 0.5 * float(ys.min() + ys.max())
    k = int(np.argmin((xs - mid_x) ** 2 + (ys - mid_y) ** 2))
    cx = float(lo[0] + (float(xs[k]) - pad) * res_cm)
    cy = float(lo[1] + (float(ys[k]) - pad) * res_cm)
    r = float(cv2.pointPolygonTest(pts.astype(np.float32).reshape(-1, 1, 2), (cx, cy), True))
    if r <= 0.0:
        return None
    return cx, cy, r


def _choose_grasp_center(
    material: str,
    poly_cm: Sequence[Sequence[float]],
    rect_center_cm: Tuple[float, float],
) -> Tuple[Tuple[float, float], Optional[Dict[str, Any]]]:
    """파지 중심 선택. 기본은 minAreaRect 중심이고, 변형 물체(`GRASP_CENTER_MIC_MATERIALS`)에서 그 점이 마스크 밖이거나
    내접 거리가 최대 내접원 반지름×`GRASP_CENTER_MIC_MIN_DEPTH_RATIO` 미만일 때만 최대 내접원 중심으로 바꾼다.

    반환 `((x, y), info)`: 바꾸지 않으면 info=None, 바꾸면 발동 근거 수치(dict). 폭·길이·yaw는 호출 측 사각형 값을 그대로 쓴다.
    """
    rx, ry = float(rect_center_cm[0]), float(rect_center_cm[1])
    if str(material).lower().strip() not in GRASP_CENTER_MIC_MATERIALS:
        return (rx, ry), None
    pts = np.asarray(poly_cm, dtype=np.float32).reshape(-1, 2)
    mic = _max_inscribed_circle(pts)
    if mic is None:
        return (rx, ry), None
    mx, my, r = mic
    depth = float(cv2.pointPolygonTest(pts.reshape(-1, 1, 2), (rx, ry), True))  # 마스크 안 +, 밖 -
    ratio = depth / r
    if ratio >= GRASP_CENTER_MIC_MIN_DEPTH_RATIO or depth >= GRASP_CENTER_MIC_MAX_RECT_DEPTH_CM:
        return (rx, ry), None
    info: Dict[str, Any] = {
        "reason": "rect_center_outside_mask" if depth < 0.0 else "rect_center_thin",
        "rect_xy_cm": [round(rx, 2), round(ry, 2)],
        "mic_xy_cm": [round(mx, 2), round(my, 2)],
        "rect_depth_cm": round(depth, 3),
        "mic_radius_cm": round(r, 3),
        "depth_ratio": round(ratio, 3),
        "shift_cm": round(math.hypot(mx - rx, my - ry), 2),
    }
    return (mx, my), info


def _compute_footprint_overlaps(footprints_cm: Dict[int, List[List[float]]]) -> Dict[int, List[Dict[str, Any]]]:
    """물체 다각형 footprint 간 겹침 면적(cm²)과 외곽 최소 거리(cm)를 계산한다."""
    tids = sorted(tid for tid, poly in footprints_cm.items() if len(poly) >= 3)
    out: Dict[int, List[Dict[str, Any]]] = {tid: [] for tid in footprints_cm}
    if len(tids) < 2:
        return out

    # 0.25 cm 격자 (x in [-28, 28], y in [0, 32]) → 1셀 0.0625 cm²
    step = 0.25
    gw, gh = int(round(56.0 / step)), int(round(32.0 / step))
    masks: Dict[int, np.ndarray] = {}
    contours: Dict[int, np.ndarray] = {}
    for tid in tids:
        poly = np.asarray(footprints_cm[tid], dtype=np.float32)
        contours[tid] = poly.reshape(-1, 1, 2)
        grid_pts = np.column_stack(
            [
                np.clip(np.round((poly[:, 0] + 28.0) / step), 0, gw - 1),
                np.clip(np.round(poly[:, 1] / step), 0, gh - 1),
            ]
        ).astype(np.int32)
        m = np.zeros((gh, gw), dtype=np.uint8)
        cv2.fillPoly(m, [grid_pts], 1)
        masks[tid] = m

    for i in range(len(tids)):
        a = tids[i]
        pa = np.asarray(footprints_cm[a], dtype=np.float32)
        for j in range(i + 1, len(tids)):
            b = tids[j]
            pb = np.asarray(footprints_cm[b], dtype=np.float32)
            inter = int(np.logical_and(masks[a] > 0, masks[b] > 0).sum())
            overlap_cm2 = round(inter * (step * step), 2)
            if overlap_cm2 > 0.0:
                clearance = 0.0
            else:
                # 양방향 꼭짓점 + 변 중점 거리 최소값
                dists: List[float] = []
                for pts_src, cnt_dst in ((pa, contours[b]), (pb, contours[a])):
                    mids = 0.5 * (pts_src + np.roll(pts_src, -1, axis=0))
                    for pt in np.vstack([pts_src, mids]):
                        d_signed = cv2.pointPolygonTest(cnt_dst, (float(pt[0]), float(pt[1])), True)
                        dists.append(max(0.0, -float(d_signed)))
                clearance = round(min(dists), 2) if dists else 99.9
            if overlap_cm2 > 0.0 or clearance < 2.0:
                out[a].append({"other_id": b, "overlap_cm2": overlap_cm2, "clearance_cm": clearance})
                out[b].append({"other_id": a, "overlap_cm2": overlap_cm2, "clearance_cm": clearance})
    return out


@dataclass(frozen=True)
class CupObservation:
    """요플레 등 컵형 플라스틱 용기의 자세·입구·바닥 방향 추정."""

    is_cup_like: bool
    posture: str  # "upright" | "inverted" | "lying" | "unknown" | 비컵류
    axis_xy: Tuple[float, float] = (0.0, 0.0)  # 바닥 -> 입구 방향 단위벡터
    mouth_xy_cm: Optional[Tuple[float, float]] = None
    bottom_xy_cm: Optional[Tuple[float, float]] = None
    mouth_width_cm: float = 0.0
    bottom_width_cm: float = 0.0
    taper_asym_cm: float = 0.0
    mouth_facing_approach: bool = False
    approach_delta_deg: Optional[float] = None
    mouth_confidence: float = 0.0
    occluded: bool = False
    reason: str = ""
    # 누운 컵 발자국의 축 방향 실제 끝점(바닥 끝·입구 끝 중심, cm). `bottom_xy_cm`·`mouth_xy_cm`은 20%/80% 단면 중심으로
    # 실제 끝에서 길이의 약 0.2배 안쪽이다(2026-12-08 검산: 길이 7.4cm 사다리꼴에서 1.48cm). 끝을 못 구하면 None.
    bottom_end_xy_cm: Optional[Tuple[float, float]] = None
    mouth_end_xy_cm: Optional[Tuple[float, float]] = None
    # 색종이에 걸친 컵에서 노출 색종이 화소를 뺀 뒤에도 테이퍼 형상이 물리적으로 맞지 않으면 True.
    # True면 grasp_strategy가 정밀 전략(taper_body_enclose·lying_bottom_enclose·림)을 내지 않는다.
    shape_untrusted: bool = False


def _footprint_axis_ends(
    footprint_cm: Sequence[Sequence[float]],
    bottom_xy: Tuple[float, float],
    axis_xy: Tuple[float, float],
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """발자국 꼭짓점을 컵 축(바닥->입구)에 투영한 최소·최대 위치의 축 위 점 = (실제 바닥 끝, 실제 입구 끝)."""
    fp = np.asarray(footprint_cm, dtype=np.float64)
    ax = np.asarray(axis_xy, dtype=np.float64)
    norm = float(np.hypot(ax[0], ax[1]))
    if fp.ndim != 2 or fp.shape[0] < 3 or fp.shape[1] < 2 or norm < 1e-6:
        return None, None
    ax = ax / norm
    b = np.asarray(bottom_xy, dtype=np.float64)
    u = np.einsum("ij,j->i", fp[:, :2] - b, ax)
    lo, hi = b + float(u.min()) * ax, b + float(u.max()) * ax
    return (round(float(lo[0]), 2), round(float(lo[1]), 2)), (round(float(hi[0]), 2), round(float(hi[1]), 2))


def _analyze_footprint_taper(
    footprint_cm: Optional[Sequence[Sequence[float]]],
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float, float, Tuple[float, float]]]:
    """다각형 footprint에서 `(mouth_xy, bottom_xy, mouth_w, bottom_w, asym, axis_xy)`를 추정한다."""
    if footprint_cm is None or len(footprint_cm) < 3:
        return None
    fp32 = np.asarray(footprint_cm, dtype=np.float32)
    if fp32.ndim != 2 or fp32.shape[1] < 2:
        return None
    fp32 = fp32[:, :2]
    rect = cv2.minAreaRect(fp32)
    box = cv2.boxPoints(rect)
    e0, e1 = box[1] - box[0], box[2] - box[1]
    n0, n1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    if n0 < 1e-4 or n1 < 1e-4:
        return None
    fp = fp32.astype(np.float64)
    axes = [np.asarray(e0 / n0, dtype=np.float64), np.asarray(e1 / n1, dtype=np.float64)]
    mean = fp.mean(axis=0)
    pts = np.asarray(
        [
            fp[i] * (1.0 - t) + fp[(i + 1) % len(fp)] * t
            for i in range(len(fp))
            for t in np.linspace(0.0, 1.0, 24, endpoint=False)
        ],
        dtype=np.float64,
    )
    cands: List[Tuple[float, float, Tuple[float, float], Tuple[float, float], float, float]] = []
    for idx, ax_long in enumerate(axes):
        ax_cross = axes[1 - idx]
        u = np.einsum("ij,j->i", pts - mean, ax_long)
        v = np.einsum("ij,j->i", pts - mean, ax_cross)
        umin, umax = float(u.min()), float(u.max())
        span = umax - umin
        if span < 2.0:
            continue
        half = max(0.45, span * 0.10)

        def _sl(f: float) -> Optional[Tuple[float, float, float]]:
            uc = umin + f * span
            band = np.abs(u - uc) <= half
            if not np.any(band):
                return None
            return float(v[band].max() - v[band].min()), 0.5 * float(v[band].max() + v[band].min()), uc

        s_lo, s_hi = _sl(0.20), _sl(0.80)
        if s_lo is None or s_hi is None:
            continue
        asym = abs(s_lo[0] - s_hi[0])
        mouth_s, bot_s = (s_lo, s_hi) if s_lo[0] >= s_hi[0] else (s_hi, s_lo)
        mouth_xy = mean + mouth_s[2] * ax_long + mouth_s[1] * ax_cross
        bot_xy = mean + bot_s[2] * ax_long + bot_s[1] * ax_cross
        cands.append(
            (
                asym,
                span,
                (round(float(mouth_xy[0]), 2), round(float(mouth_xy[1]), 2)),
                (round(float(bot_xy[0]), 2), round(float(bot_xy[1]), 2)),
                round(float(mouth_s[0]), 2),
                round(float(bot_s[0]), 2),
            )
        )
    if not cands:
        return None
    max_asym = max(c[0] for c in cands)
    best = max(cands, key=lambda c: c[0]) if max_asym >= 0.25 else max(cands, key=lambda c: c[1])
    asym, _, mouth_xy, bot_xy, mouth_w, bot_w = best
    dx, dy = mouth_xy[0] - bot_xy[0], mouth_xy[1] - bot_xy[1]
    norm = max(math.hypot(dx, dy), 1e-6)
    return mouth_xy, bot_xy, mouth_w, bot_w, round(asym, 2), (round(dx / norm, 4), round(dy / norm, 4))


def _detect_red_bottom_marker(
    crop_bgr: Optional[np.ndarray],
    box_xyxy: Optional[Tuple[int, int, int, int]] = None,
    local_poly_px: Optional[np.ndarray] = None,
) -> Tuple[float, int, Optional[Tuple[float, float]]]:
    """컵 바닥에 표시된 빨간 원(순수 적색 HSV, 주황 색종이 제외)의 비율·개수·픽셀 중심을 반환한다."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0, 0, None
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red_mask = (
        ((h_ch <= CUP_RED_MARKER_H_LOW_MAX) | (h_ch >= CUP_RED_MARKER_H_HIGH_MIN))
        & (s_ch >= CUP_RED_MARKER_S_MIN)
        & (v_ch >= CUP_RED_MARKER_V_MIN)
    )
    denom = float(red_mask.size)
    if local_poly_px is not None and len(local_poly_px) >= 3:
        poly_mask = np.zeros(red_mask.shape, dtype=np.uint8)
        cv2.fillPoly(poly_mask, [np.asarray(local_poly_px, dtype=np.int32)], 1)
        poly_area = int(poly_mask.sum())
        if poly_area > 0:
            red_mask = red_mask & (poly_mask > 0)
            denom = float(poly_area)
    red_count = int(red_mask.sum())
    red_ratio = float(red_count) / max(1.0, denom)
    if red_count < CUP_RED_LYING_MIN_PIXELS:
        return round(red_ratio, 4), red_count, None
    ys, xs = np.where(red_mask)
    ox = float(box_xyxy[0]) if box_xyxy is not None else 0.0
    oy = float(box_xyxy[1]) if box_xyxy is not None else 0.0
    return round(red_ratio, 4), red_count, (round(float(xs.mean()) + ox, 2), round(float(ys.mean()) + oy, 2))


def analyze_cup_observation(
    obj: DetectedObject,
    footprint_cm: Optional[Sequence[Sequence[float]]] = None,
    *,
    crop_bgr: Optional[np.ndarray] = None,
    red_marker_xy_cm: Optional[Tuple[float, float]] = None,
    red_ratio: Optional[float] = None,
    latent_posture: Optional[str] = None,
    min_red_ratio: float = CUP_RED_INVERTED_MIN_RATIO,
    latent_upright_revert_max_asym_cm: Optional[float] = None,
) -> CupObservation:
    """요플레 등 컵형 플라스틱 물체의 자세(upright/inverted/lying/unknown)와 입구·바닥 좌표를 분석한다.

    `latent_upright_revert_max_asym_cm`: 잠재 분류기가 cup_upright_inv를 높은 확률로 준 경우(호출자가 문턱 확인)에만 값을 준다.
    적색 마커가 없고 테이퍼 비대칭이 이 값 미만이면 작은 비대칭(색종이 겹침 잘림 등)으로 lying을 판정하지 않고 upright로 본다.
    """
    mat = str(obj.material).lower().strip()
    post_raw = str(getattr(obj, "posture", "unknown")).lower().strip()
    if mat != "plastic":
        return CupObservation(is_cup_like=False, posture=post_raw, reason="비플라스틱")

    cx, cy = float(obj.x_cm), float(obj.y_cm)
    w = min(float(obj.width_cm), float(obj.length_cm))
    l = max(w, float(obj.width_cm), float(obj.length_cm))
    aspect = l / max(w, 0.1)
    is_cup = (w >= 4.7) or (w >= 4.5 and l <= 8.5 and aspect <= 1.65)
    if not is_cup:
        return CupObservation(is_cup_like=False, posture=post_raw, reason="세장/소형 플라스틱(컵형 아님)")

    if red_ratio is None:
        red_ratio_val, _, _ = _detect_red_bottom_marker(crop_bgr)
    else:
        red_ratio_val = float(red_ratio)

    if float(obj.height_cm) >= YAKULT_CUP_EXCLUDE_HEIGHT_CM and red_ratio_val < CUP_RED_INVERTED_MIN_RATIO:
        return CupObservation(is_cup_like=False, posture=post_raw, reason="세운 장형 플라스틱(야쿠르트 등 컵 제외)")

    taper = _analyze_footprint_taper(footprint_cm)
    asym = taper[4] if taper is not None else 0.0

    # 규칙 A: 등방성 컵 상단에 빨간 원 마커(min_red_ratio 이상)가 보이면 뒤집힌 컵(inverted) 확정.
    # 외곽 어안 시차로 aspect가 1.32~1.50까지 늘어나도 latent_posture=="cup_upright_inv"이거나 대칭 테이퍼(<0.55cm) + 적색>=max(0.04, min_red_ratio)면 확정한다.
    eff_min_red = float(min_red_ratio)
    inv_aspect_ok = (aspect <= 1.32) or (
        aspect <= 1.50
        and red_ratio_val >= max(0.04, eff_min_red)
        and (latent_posture == "cup_upright_inv" or (taper is not None and asym < 0.55))
    )
    if inv_aspect_ok and red_ratio_val >= eff_min_red:
        bot_xy = red_marker_xy_cm if red_marker_xy_cm is not None else (round(cx, 2), round(cy, 2))
        upper_w = round(min(4.85, max(4.35, w * 0.79)), 2)
        return CupObservation(
            is_cup_like=True,
            posture="inverted",
            axis_xy=(0.0, 0.0),
            mouth_xy_cm=None,
            bottom_xy_cm=bot_xy,
            mouth_width_cm=0.0,
            bottom_width_cm=upper_w,
            taper_asym_cm=asym,
            mouth_facing_approach=False,
            approach_delta_deg=None,
            mouth_confidence=0.98,
            reason=f"바닥 빨간 원 마커 검출(red={red_ratio_val * 100:.1f}%) → 뒤집힌 컵 확정",
        )

    if post_raw == "inverted" or (post_raw == "standing" and 4.5 <= w < 5.7):
        return CupObservation(
            is_cup_like=True,
            posture="inverted",
            axis_xy=(0.0, 0.0),
            mouth_xy_cm=None,
            bottom_xy_cm=(red_marker_xy_cm or (round(cx, 2), round(cy, 2))),
            mouth_width_cm=0.0,
            bottom_width_cm=round(min(4.85, w), 2),
            taper_asym_cm=asym,
            mouth_facing_approach=False,
            approach_delta_deg=None,
            mouth_confidence=0.82,
            reason="뒤집힌 컵(좁은 바닥 위로 노출)",
        )

    sym_min_w = (
        CUP_UPRIGHT_MIN_WIDTH_AT_TOP_CM
        if post_raw in ("standing", "upright")
        else CUP_UPRIGHT_MIN_WIDTH_CM
    )
    is_symmetric_square_cup = (
        taper is not None
        and red_marker_xy_cm is None
        and latent_posture != "cup_lying"
        and aspect <= CUP_SYMMETRIC_UPRIGHT_MAX_ASPECT
        and w >= sym_min_w
        and asym < CUP_SYMMETRIC_UPRIGHT_MAX_ASYM_CM
    )
    # 1차 standing이라도 사다리꼴 비대칭이 크면(asym>=0.35) 세장비 1:1 근처 누운 컵이므로 upright로 덮어쓰지 않고 아래 lying 분기로 보낸다.
    is_standing_flange_cup = (
        post_raw == "standing"
        and latent_posture != "cup_lying"
        and w >= CUP_UPRIGHT_MIN_WIDTH_AT_TOP_CM
        and (taper is None or asym < CUP_UPRIGHT_STANDING_MAX_ASYM_CM)
    )
    latent_upright_revert = (
        latent_upright_revert_max_asym_cm is not None
        and latent_posture == "cup_upright_inv"
        and red_marker_xy_cm is None
        and red_ratio_val < eff_min_red
        and asym < float(latent_upright_revert_max_asym_cm)
    )
    if (
        (post_raw == "upright" and latent_posture != "cup_lying")
        or is_standing_flange_cup
        or is_symmetric_square_cup
        or latent_upright_revert
        or (
            post_raw == "unknown"
            and latent_posture != "cup_lying"
            and aspect <= 1.15
            and w >= CUP_UPRIGHT_MIN_WIDTH_AT_TOP_CM
            and asym < 0.35
        )
    ):
        return CupObservation(
            is_cup_like=True,
            posture="upright",
            axis_xy=(0.0, 0.0),
            mouth_xy_cm=(round(cx, 2), round(cy, 2)),
            bottom_xy_cm=None,
            mouth_width_cm=round(l, 2),
            bottom_width_cm=round(w, 2),
            taper_asym_cm=asym,
            mouth_facing_approach=True,
            approach_delta_deg=0.0,
            mouth_confidence=0.85,
            reason=(
                f"정립 컵(상단 입구 노출; latent cup_upright_inv 고확률로 비대칭 {asym:.2f}cm lying 되돌림)"
                if latent_upright_revert and not (is_standing_flange_cup or is_symmetric_square_cup)
                else "정립 컵(상단 입구 노출)"
            ),
        )

    if post_raw == "lying" or (taper is not None and (aspect > 1.08 or asym >= 0.25)):
        if taper is None:
            return CupObservation(
                is_cup_like=True,
                posture="lying",
                mouth_facing_approach=False,
                mouth_confidence=0.0,
                occluded=True,
                reason="누운 컵 외곽선 없음(입구 방향 불명)",
            )
        mouth_xy, bot_xy, mouth_w, bot_w, asym, axis_xy = taper
        # 누운 컵 한쪽 끝에 빨간 원 바닥 마커가 보이면 바닥↔입구 방향을 보정한다.
        # 단, 기하 테이퍼(asym>=0.45cm)가 뚜렷한데 빨간 픽셀이 넓은 플랜지(mouth) 쪽에 찍혔다면
        # 주황 색종이 배경 번짐이므로 입구↔바닥을 뒤집지 않는다.
        red_used = False
        if red_marker_xy_cm is not None:
            d_m = math.hypot(red_marker_xy_cm[0] - mouth_xy[0], red_marker_xy_cm[1] - mouth_xy[1])
            d_b = math.hypot(red_marker_xy_cm[0] - bot_xy[0], red_marker_xy_cm[1] - bot_xy[1])
            contradicts_strong_taper = (d_m < d_b) and (asym >= CUP_RED_SWAP_MAX_CONTRADICT_ASYM_CM)
            if not contradicts_strong_taper:
                if d_m < d_b:
                    mouth_xy, bot_xy = bot_xy, mouth_xy
                    mouth_w, bot_w = bot_w, mouth_w
                dx, dy = mouth_xy[0] - bot_xy[0], mouth_xy[1] - bot_xy[1]
                norm = max(math.hypot(dx, dy), 1e-6)
                axis_xy = (round(dx / norm, 4), round(dy / norm, 4))
                conf = 0.90
                red_used = True
        if not red_used:
            if asym >= 0.55:
                conf = 0.85
            elif asym >= 0.35:
                conf = 0.65
            elif asym >= 0.22:
                conf = 0.45
            else:
                conf = 0.20
        if crop_bgr is not None and crop_bgr.size > 0 and not red_used:
            # 그림자 오인 방지를 위해 밝기 보조 점수는 ±0.05 이내로만 반영한다.
            gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
            if float(gray.std()) >= 22.0:
                conf = min(0.95, conf + 0.05)
        r_base = max(math.hypot(cx, cy), 1e-6)
        u_app = (cx / r_base, cy / r_base)
        cos_delta = -(u_app[0] * axis_xy[0] + u_app[1] * axis_xy[1])
        delta_deg = round(math.degrees(math.acos(max(-1.0, min(1.0, cos_delta)))), 1)
        facing = (conf >= 0.50) and (delta_deg <= 65.0)
        bottom_end, mouth_end = _footprint_axis_ends(footprint_cm, bot_xy, axis_xy)
        return CupObservation(
            is_cup_like=True,
            posture="lying",
            axis_xy=axis_xy,
            mouth_xy_cm=mouth_xy,
            bottom_xy_cm=bot_xy,
            mouth_width_cm=mouth_w,
            bottom_width_cm=bot_w,
            taper_asym_cm=asym,
            mouth_facing_approach=facing,
            approach_delta_deg=delta_deg,
            mouth_confidence=round(conf, 2),
            occluded=not facing,
            reason=f"누운 컵 asym={asym:.2f}cm Δ={delta_deg:.1f}° ({'입구 접근쪽' if facing else '입구 비접근'})",
            bottom_end_xy_cm=bottom_end,
            mouth_end_xy_cm=mouth_end,
        )

    return CupObservation(
        is_cup_like=True,
        posture="unknown",
        mouth_facing_approach=False,
        mouth_confidence=0.0,
        occluded=True,
        reason="컵 자세 불명",
    )


@dataclass(frozen=True)
class DetectionBatch:
    """1프레임 검출 결과 + 픽셀 세그멘테이션/footprint/겹침 메타 + 크롭."""

    objects: List[DetectedObject]
    boxes_px: Dict[int, Tuple[int, int, int, int]]
    crops_bgr: Dict[int, np.ndarray]
    masks_px: Dict[int, List[List[float]]] = field(default_factory=dict)
    footprints_cm: Dict[int, List[List[float]]] = field(default_factory=dict)
    grasp_axes_px: Dict[int, List[List[float]]] = field(default_factory=dict)
    overlaps: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    cup_observations: Dict[int, CupObservation] = field(default_factory=dict)
    # 최대 내접원으로 파지 중심을 옮긴 물체만 기록(track_id -> `_choose_grasp_center` 근거 수치). 실기 기록 발동 여부 확인용.
    grasp_center_shifts: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    latent_results: Dict[int, Any] = field(default_factory=dict)
    latent_notes: List[str] = field(default_factory=list)
    # 물체 마스크(z=0 투영)와 가장 많이 겹친 색종이 5×5cm 사각형의 겹침 면적(cm², 겹침 없으면 0.0).
    sheet_overlap_cm2: Dict[int, float] = field(default_factory=dict)
    # 빈 색종이 필터(R0/R1/R2)가 버린 원시 검출과 그 근거(실기 기록 확인용).
    sheet_filter_notes: List[str] = field(default_factory=list)
    # 깊이 기반 컵 림 최상위 피크 힌트 좌표(cm, open_world/MoGe-2 공용).
    rim_hints_cm: Dict[int, List[float]] = field(default_factory=dict)
    raw_material_evidence: Dict[int, Tuple[str, float]] = field(default_factory=dict)


def _poly_area_in_rect_cm2(
    poly_cm: np.ndarray,
    rect: Tuple[float, float, float, float],
    res_cm: float = SHEET_FP_AREA_RES_CM,
) -> Tuple[float, float]:
    """다각형(로봇 평면 cm)을 `res_cm` 격자로 래스터화해 `(전체 면적, 축 정렬 사각형 (x0, x1, y0, y1) 안 면적)` cm²를 센다.

    지평선 근처 투영처럼 다각형이 `GRASP_CENTER_MIC_MAX_SPAN_CM`보다 크면 래스터화하지 않고 `(inf, 0.0)`을 돌려
    호출 측이 '구역 밖 면적이 크다'로 판정하게 한다.
    """
    pts = np.asarray(poly_cm, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3 or not np.all(np.isfinite(pts)):
        return 0.0, 0.0
    lo = pts.min(axis=0)
    span = pts.max(axis=0) - lo
    if float(span.max()) > GRASP_CENTER_MIC_MAX_SPAN_CM:
        return math.inf, 0.0
    gw = int(math.ceil(float(span[0]) / res_cm)) + 2
    gh = int(math.ceil(float(span[1]) / res_cm)) + 2
    mask = np.zeros((gh, gw), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round((pts - lo) / res_cm).astype(np.int32).reshape(-1, 1, 2)], 1)
    xs = lo[0] + np.arange(gw) * res_cm
    ys = lo[1] + np.arange(gh) * res_cm
    in_x = (xs >= rect[0]) & (xs <= rect[1])
    in_y = (ys >= rect[2]) & (ys <= rect[3])
    cell = res_cm * res_cm
    return float(mask.sum()) * cell, float(mask[np.ix_(in_y, in_x)].sum()) * cell


class LiveRibbonDetector:
    """YOLO v10 + 12-07 어안 PnP 보정 기반 리본 카메라 검출기."""

    def __init__(
        self,
        *,
        model_path: Optional[Path] = None,
        conf_threshold: float = 0.25,
        state_judge: Optional[Callable[[np.ndarray, str], Optional[str]]] = None,
        latent_classifier: Optional[Any] = None,
        latent_mode: str = "shadow",
    ) -> None:
        """리본 카메라 어안 보정 파라미터, YOLO 가중치, 선택적 상태 판정기(Qwen)·잠재분류기를 초기화한다.

        `latent_mode`: `off`(분류기 호출 안 함) | `shadow`(분류 결과를 `latent_results`·`latent_notes`에 기록만. 단
        `configs/sheets_5cm.json` latent_flat_fusion.apply_in_shadow=1이면 종이·비닐 납작 봉지의 자세·높이만 낮춘다) |
        `assist`(누운 컵 자세 보정, 저신뢰·other 재질 보정, 색종이 구역 안 R2 가림 구간의 배경 판정 보조, 납작 봉지 높이 융합).
        어떤 모드에서도 색종이 구역 밖 물체를 `is_bg_fp`·`is_ood`로 버리지 않는다.
        """
        if latent_mode not in LATENT_MODES:
            raise ValueError(f"latent_mode는 {LATENT_MODES} 중 하나여야 한다: {latent_mode!r}")
        self.model_path = model_path or default_yolo_weights()
        self.conf_threshold = float(conf_threshold)
        self.state_judge = state_judge
        self.latent_classifier = latent_classifier
        self.latent_mode = latent_mode
        self._state_judge_failed = False
        self._model = None
        self._yolo_device = _default_yolo_device()

        intr_path = PACKAGE_ROOT / "configs" / "calib" / "ribbon_1296x972_fisheye_kdu_20261116.json"
        intr = json.loads(intr_path.read_text(encoding="utf-8"))
        self.k_mat = np.array(intr["K"], dtype=float)
        self.d_vec = np.array(intr["dist"], dtype=float).reshape(-1, 1)

        self.reload_pose(load_ribbon_pose())

        spec = load_task_spec()
        self.arc_center = (
            float(spec["workspace_arc"]["center_cm"][0]),
            float(spec["workspace_arc"]["center_cm"][1]),
        )
        self.arc_radius_cm = float(spec["workspace_arc"]["radius_cm"])
        self.task1_known_cfg: Dict[str, Any] = dict(spec.get("task1_known_objects") or {})
        sheets_cfg = load_sheets_5cm()
        self.sheets = {k: dict(v) for k, v in sheets_cfg["bins"].items()}
        self.sheet_min_side_cm = float(sheets_cfg.get("detector_min_side_cm", 3.5))
        self.sheet_max_side_cm = float(sheets_cfg.get("detector_max_side_cm", 8.0))
        # 빈 색종이 3단 규칙·컵 마스크 신뢰·자세 이력·분류기 보조 문턱(근거는 configs/sheets_5cm.json의 `_..._basis`)
        self.fp_outside_area_veto_cm2 = float(sheets_cfg["fp_outside_area_veto_cm2"])
        self.fp_mask_color_min_ratio = float(sheets_cfg["fp_mask_color_min_ratio"])
        self.fp_occlusion_keep_min = float(sheets_cfg["fp_occlusion_keep_min"])
        self.empty_visible_ratio = {k: float(v) for k, v in sheets_cfg["empty_visible_ratio"].items()}
        self.cup_mask_trust = {k: float(v) for k, v in sheets_cfg["cup_mask_trust"].items() if not k.startswith("_")}
        self.posture_history_cfg = {k: float(v) for k, v in sheets_cfg["posture_history"].items() if not k.startswith("_")}
        self.latent_assist_cfg = {k: float(v) for k, v in sheets_cfg["latent_assist"].items() if not k.startswith("_")}
        # 납작 봉지 높이 융합(shadow·assist 공통, 라벨 불변). 블록이 없으면 끔(configs/sheets_5cm.json latent_flat_fusion)
        self.latent_flat_cfg = {
            k: float(v) for k, v in (sheets_cfg.get("latent_flat_fusion") or {}).items() if not k.startswith("_")
        }
        # 같은 자리 물체 자세 이력: [{mat, x, y, posture, height, pending, pending_n, last_seen}]
        self._posture_hist: List[Dict[str, Any]] = []
        self._frame_idx = 0

    def _ensure_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
        return self._model

    @staticmethod
    def grab_frame(cam_base_url: str = "http://169.254.10.10:5558", timeout_s: float = 5.0) -> np.ndarray:
        url = f"{cam_base_url.rstrip('/')}/cam/ribbon/frame.jpg"
        with _NO_PROXY.open(url, timeout=timeout_s) as resp:
            raw = resp.read()
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"리본 카메라 JPEG 디코딩 실패: {url}")
        return im

    def pixel_to_robot_plane(self, pts_px: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        """어안 픽셀 좌표 (N, 2) -> 로봇 수평면 z=z_cm 좌표 (N, 2) cm (수평/역방향 광선은 NaN)."""
        pts_arr = np.asarray(pts_px, dtype=float)
        if pts_arr.size == 0:
            return np.empty((0, 2), dtype=float)
        und = cv2.fisheye.undistortPoints(
            pts_arr.reshape(-1, 1, 2), self.k_mat, self.d_vec
        ).reshape(-1, 2)
        out = []
        for u_n, v_n in und:
            d_rob = self.r_mat.T @ np.array([u_n, v_n, 1.0], dtype=float)
            if float(d_rob[2]) >= -1e-6:
                out.append([math.nan, math.nan])
                continue
            s = (float(z_cm) - float(self.c_rob[2])) / float(d_rob[2])
            if s <= 0.0:
                out.append([math.nan, math.nan])
                continue
            p = self.c_rob + s * d_rob
            out.append([float(p[0]), float(p[1])])
        return np.array(out, dtype=float)

    def reload_pose(self, payload: Dict[str, Any]) -> None:
        """유휴 경계에서 원본 어안 기하 캐시를 갱신한다."""
        rob = payload["robot"]
        self.r_mat = np.array(rob["R_robot_to_cam"], dtype=float)
        self.r_vec = np.array(rob["rvec"], dtype=float).reshape(3, 1)
        self.t_vec = np.array(rob["tvec_cm"], dtype=float).reshape(3, 1)
        self.c_rob = (-self.r_mat.T @ self.t_vec).ravel()


    def robot_to_pixel_3d(self, pts_3d_cm: np.ndarray) -> np.ndarray:
        proj, _ = cv2.fisheye.projectPoints(
            np.asarray(pts_3d_cm, dtype=float).reshape(-1, 1, 3), self.r_vec, self.t_vec, self.k_mat, self.d_vec
        )
        return proj.reshape(-1, 2)

    def robot_to_pixel(self, pts_rob_cm: np.ndarray) -> np.ndarray:
        pts_arr = np.asarray(pts_rob_cm, dtype=float)
        pts_3d = np.column_stack([pts_arr[:, :2], np.zeros(len(pts_arr), dtype=float)])
        return self.robot_to_pixel_3d(pts_3d)

    def detect_sheets(
        self,
        frame_bgr: np.ndarray,
        prev_sheets: Optional[Mapping[str, Any]] = None,
        max_drift_cm: float = 5.0,
    ) -> Dict[str, Dict[str, Any]]:
        """현재 프레임에서 5×5cm 색종이 3장 위치를 HSV + 어안 z=0 역투영으로 재측정한다."""
        ref_sheets = prev_sheets if prev_sheets is not None else self.sheets
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        roi_half_cm = max(8.0, float(max_drift_cm) + 3.0)
        kernel = np.ones((5, 5), dtype=np.uint8)
        out: Dict[str, Dict[str, Any]] = {}

        for mat, ref_info in ref_sheets.items():
            if isinstance(ref_info, Mapping):
                cx0, cy0 = float(ref_info["center_cm"][0]), float(ref_info["center_cm"][1])
                base_entry = dict(ref_info)
            else:
                cx0, cy0 = float(ref_info[0]), float(ref_info[1])
                base_entry = dict(self.sheets.get(mat, {"size_cm": [5.0, 5.0], "yaw_deg": 0.0}))
                base_entry["center_cm"] = [cx0, cy0]

            if mat not in _SHEET_DETECT_HSV_RANGES:
                out[mat] = {**base_entry, "detected": False}
                continue

            roi_rob = np.array(
                [
                    [cx0 - roi_half_cm, cy0 - roi_half_cm],
                    [cx0 + roi_half_cm, cy0 - roi_half_cm],
                    [cx0 + roi_half_cm, cy0 + roi_half_cm],
                    [cx0 - roi_half_cm, cy0 + roi_half_cm],
                ],
                dtype=float,
            )
            roi_px = self.robot_to_pixel(roi_rob).astype(np.int32)
            roi_mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
            cv2.fillPoly(roi_mask, [roi_px], 255)

            lo, hi = _SHEET_DETECT_HSV_RANGES[mat]
            color_mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            mask = cv2.bitwise_and(color_mask, roi_mask)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)

            chosen: Optional[Dict[str, Any]] = None
            for cnt in contours:
                if float(cv2.contourArea(cnt)) < 400.0:
                    break
                rect = cv2.minAreaRect(cnt)
                box_px = cv2.boxPoints(rect)
                box_rob = self.pixel_to_robot_plane(box_px, z_cm=0.0)
                if not np.all(np.isfinite(box_rob)):
                    continue
                center_rob = box_rob.mean(axis=0)
                e1 = box_rob[1] - box_rob[0]
                e2 = box_rob[2] - box_rob[1]
                w_cm = float(np.linalg.norm(e1))
                h_cm = float(np.linalg.norm(e2))
                if not (self.sheet_min_side_cm <= w_cm <= self.sheet_max_side_cm and self.sheet_min_side_cm <= h_cm <= self.sheet_max_side_cm):
                    continue
                drift_cm = math.hypot(float(center_rob[0]) - cx0, float(center_rob[1]) - cy0)
                if drift_cm > float(max_drift_cm):
                    continue
                yaw_deg = math.degrees(math.atan2(float(e1[1]), float(e1[0])))
                while yaw_deg > 45.0:
                    yaw_deg -= 90.0
                while yaw_deg < -45.0:
                    yaw_deg += 90.0
                chosen = {
                    **base_entry,
                    "center_cm": [round(float(center_rob[0]), 2), round(float(center_rob[1]), 2)],
                    "measured_size_cm": [round(w_cm, 2), round(h_cm, 2)],
                    "yaw_deg": round(yaw_deg, 1),
                    "drift_cm": round(drift_cm, 2),
                    "detected": True,
                }
                break

            out[mat] = chosen if chosen is not None else {**base_entry, "detected": False}
        return out

    def update_sheets(self, new_sheets: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
        """측정된 색종이 좌표로 `self.sheets`를 안전하게 갱신하고 현재 맵을 반환한다."""
        for mat, val in new_sheets.items():
            if mat not in self.sheets and mat not in _SHEET_HSV_RANGES:
                continue
            cur = dict(self.sheets.get(mat, {"size_cm": [5.0, 5.0], "yaw_deg": 0.0}))
            if isinstance(val, Mapping):
                center = val.get("center_cm")
                if not isinstance(center, (list, tuple)) or len(center) != 2:
                    continue
                nx, ny = float(center[0]), float(center[1])
                if not (math.isfinite(nx) and math.isfinite(ny)):
                    continue
                cur["center_cm"] = [round(nx, 2), round(ny, 2)]
                if "yaw_deg" in val and math.isfinite(float(val["yaw_deg"])):
                    cur["yaw_deg"] = round(float(val["yaw_deg"]), 1)
                if "size_cm" in val and isinstance(val["size_cm"], (list, tuple)) and len(val["size_cm"]) == 2:
                    cur["size_cm"] = [float(val["size_cm"][0]), float(val["size_cm"][1])]
            elif isinstance(val, (list, tuple)) and len(val) == 2:
                nx, ny = float(val[0]), float(val[1])
                if not (math.isfinite(nx) and math.isfinite(ny)):
                    continue
                cur["center_cm"] = [round(nx, 2), round(ny, 2)]
            else:
                continue
            self.sheets[mat] = cur
        return {k: dict(v) for k, v in self.sheets.items()}

    def _in_workspace(self, x_cm: float, y_cm: float) -> bool:
        """검출 좌표가 유한하며 로봇팔 작업 영역(앞쪽 y>=5cm, 23cm 호 여유 안)인지 확인한다."""
        if not (math.isfinite(x_cm) and math.isfinite(y_cm)):
            return False
        if y_cm < MIN_WORKSPACE_Y_CM:
            return False
        dist_arc = math.hypot(x_cm - self.arc_center[0], y_cm - self.arc_center[1])
        return dist_arc <= self.arc_radius_cm + WORKSPACE_ARC_MARGIN_CM

    def _matches_any_sheet_region(self, pts_z0: np.ndarray) -> Optional[str]:
        """바닥 투영 다각형 중심이 5×5cm 색종이+상단 테이프 영역 안에 있으면 해당 색종이 재질을 반환한다."""
        cx0 = float(pts_z0[:, 0].mean())
        cy0 = float(pts_z0[:, 1].mean())
        for sheet_mat, info in self.sheets.items():
            bx, by = float(info["center_cm"][0]), float(info["center_cm"][1])
            dy = cy0 - by
            if abs(cx0 - bx) <= SHEET_FP_HALF_X_CM and SHEET_FP_MIN_Y_OFFSET_CM <= dy <= SHEET_FP_MAX_Y_OFFSET_CM:
                return sheet_mat
        return None

    def _sheet_square_px(self, mat: str, info: Mapping[str, Any]) -> np.ndarray:
        """색종이 사각형(size_cm, yaw_deg, z=0)의 픽셀 꼭짓점 (4, 2) int32."""
        bx, by = float(info["center_cm"][0]), float(info["center_cm"][1])
        sw, sh = info.get("size_cm", [5.0, 5.0])
        yaw = math.radians(float(info.get("yaw_deg", 0.0)))
        ca, sa = math.cos(yaw), math.sin(yaw)
        local = np.array([[-sw / 2.0, -sh / 2.0], [sw / 2.0, -sh / 2.0], [sw / 2.0, sh / 2.0], [-sw / 2.0, sh / 2.0]], dtype=float)
        rob = local @ np.array([[ca, sa], [-sa, ca]], dtype=float) + np.array([bx, by], dtype=float)
        return self.robot_to_pixel(rob).astype(np.int32)

    def sheet_visible_ratios(self, hsv_full: np.ndarray) -> Dict[str, float]:
        """색종이별로 5×5cm 사각형 안 화소 중 그 색종이 HSV 범위에 드는 비율(검출과 무관, 프레임당 1회 계산)."""
        out: Dict[str, float] = {}
        for mat, info in self.sheets.items():
            if mat not in _SHEET_HSV_RANGES:
                continue
            sq = np.zeros(hsv_full.shape[:2], dtype=np.uint8)
            cv2.fillPoly(sq, [self._sheet_square_px(mat, info)], 1)
            n_sq = int(sq.sum())
            if n_sq == 0:
                continue
            lo, hi = _SHEET_HSV_RANGES[mat]
            col = cv2.inRange(hsv_full, np.array(lo), np.array(hi)) > 0
            out[mat] = round(float((col & (sq > 0)).sum()) / float(n_sq), 4)
        return out

    def _sheet_overlap(self, pts_z0: np.ndarray) -> Tuple[Optional[str], float]:
        """z=0 투영 마스크와 가장 많이 겹친 색종이(축 정렬 size_cm 사각형)와 그 겹침 면적(cm²)."""
        best: Tuple[Optional[str], float] = (None, 0.0)
        for mat, info in self.sheets.items():
            bx, by = float(info["center_cm"][0]), float(info["center_cm"][1])
            sw, sh = info.get("size_cm", [5.0, 5.0])
            _, a_in = _poly_area_in_rect_cm2(pts_z0, (bx - sw / 2.0, bx + sw / 2.0, by - sh / 2.0, by + sh / 2.0))
            if a_in > best[1]:
                best = (mat, round(a_in, 2))
        return best

    def _sheet_fp_verdict(
        self,
        hsv_crop: np.ndarray,
        pts_z0: np.ndarray,
        occupied_sheets: Optional[Set[str]],
        *,
        detected_mat: str = "other",
        score: float = 0.0,
        mask_in_crop: Optional[np.ndarray] = None,
        sheet_visible: Optional[Mapping[str, float]] = None,
    ) -> Tuple[str, str]:
        """빈 색종이 오검출 3단 규칙 판정 `(verdict, 근거)`. verdict: `keep` | `drop` | `occluded`.

        중심이 색종이+테이프 구역 안인 검출에만 적용한다(fable 1.2절).
        - R0 면적 거부권: z=0 투영 마스크 중 구역 밖 면적 >= `fp_outside_area_veto_cm2` → 실물(`keep`).
        - R1 순색: 마스크 내부(박스 아님) 색종이 색 비율 >= `fp_mask_color_min_ratio` → 색종이 자체(`drop`).
        - R2 그 밖: 기존 비점유/점유 분기(박스 색 비율·꼭짓점 갇힘·광택)가 참이고
          색종이 가림 비율 < `fp_occlusion_keep_min`이면 `drop`, 가림이 크면 `occluded`(호출 측이 기본은 남긴다).
        `mask_in_crop`이 없으면 크롭 전체를 마스크로, `sheet_visible`이 없으면 가림 0으로 본다.
        """
        if hsv_crop is None or hsv_crop.size == 0:
            return "keep", ""
        cx0 = float(pts_z0[:, 0].mean())
        cy0 = float(pts_z0[:, 1].mean())
        glare_lo, glare_hi = SHEET_TAPE_GLARE_HSV
        glare_ratio = float((cv2.inRange(hsv_crop, np.array(glare_lo), np.array(glare_hi)) > 0).mean())
        mask_sel = None
        if mask_in_crop is not None and mask_in_crop.shape[:2] == hsv_crop.shape[:2] and bool(np.any(mask_in_crop)):
            mask_sel = mask_in_crop > 0

        for mat, info in self.sheets.items():
            bx, by = float(info["center_cm"][0]), float(info["center_cm"][1])
            dy_c = cy0 - by
            if not (abs(cx0 - bx) <= SHEET_FP_HALF_X_CM and SHEET_FP_MIN_Y_OFFSET_CM <= dy_c <= SHEET_FP_MAX_Y_OFFSET_CM):
                continue

            # R0: 색종이+테이프 구역(꼭짓점 갇힘 판정과 같은 여유) 밖으로 나간 마스크 면적
            zone = (
                bx - SHEET_FP_HALF_X_CM - 0.5,
                bx + SHEET_FP_HALF_X_CM + 0.5,
                by + SHEET_FP_MIN_Y_OFFSET_CM - 0.4,
                by + SHEET_FP_MAX_Y_OFFSET_CM + 0.4,
            )
            area_all, area_in = _poly_area_in_rect_cm2(pts_z0, zone)
            area_out = area_all - area_in
            if area_out >= self.fp_outside_area_veto_cm2:
                return "keep", f"R0 {mat} 구역 밖 {area_out:.1f}cm²"

            lo, hi = _SHEET_HSV_RANGES[mat]
            col_crop = cv2.inRange(hsv_crop, np.array(lo), np.array(hi)) > 0
            # R1: 마스크 내부 색종이 색 비율(박스 모서리 배경이 섞이지 않게 마스크로 잰다)
            mask_color = float(col_crop[mask_sel].mean()) if mask_sel is not None else float(col_crop.mean())
            r1_protected = (
                occupied_sheets is not None
                and mat in occupied_sheets
                and detected_mat == mat
                and float(score) >= SHEET_FP_MAX_CONF
            )
            if mask_color >= self.fp_mask_color_min_ratio and not r1_protected:
                return "drop", f"R1 {mat} 마스크 색 {mask_color:.2f} (구역 밖 {area_out:.1f}cm²)"

            # R2: 기존 비점유/점유 분기(박스 기준 색 비율, 꼭짓점 갇힘, 테이프 광택)
            inside = (
                (np.abs(pts_z0[:, 0] - bx) <= SHEET_FP_HALF_X_CM + 0.5)
                & ((pts_z0[:, 1] - by) >= SHEET_FP_MIN_Y_OFFSET_CM - 0.4)
                & ((pts_z0[:, 1] - by) <= SHEET_FP_MAX_Y_OFFSET_CM + 0.4)
            )
            contained_ratio = float(inside.mean()) if len(pts_z0) else 0.0
            color_ratio = float(col_crop.mean())
            is_occupied = bool(occupied_sheets and mat in occupied_sheets)

            legacy = False
            if not is_occupied:
                if (
                    color_ratio >= SHEET_COLOR_MIN_RATIO
                    and (contained_ratio >= SHEET_CONTAINED_POLY_MIN_RATIO or color_ratio >= SHEET_FP_STRONG_COLOR_MIN_RATIO)
                    and ((detected_mat != mat) or float(score) < SHEET_FP_MAX_CONF)
                ):
                    legacy = True
                elif (
                    contained_ratio >= SHEET_CONTAINED_POLY_MIN_RATIO
                    and color_ratio >= SHEET_CROSS_MAT_COLOR_MIN_RATIO
                    and (color_ratio + glare_ratio) >= SHEET_GLARE_COMBINED_MIN_RATIO
                    and (
                        (detected_mat != mat and float(score) < SHEET_CROSS_MAT_LOW_CONF_MAX)
                        or float(score) < SHEET_FP_GLARE_SAME_MAT_MAX_CONF
                    )
                ):
                    legacy = True
            elif (
                detected_mat != mat
                and contained_ratio >= SHEET_CONTAINED_POLY_MIN_RATIO
                and color_ratio >= SHEET_CROSS_MAT_COLOR_MIN_RATIO
                and (color_ratio + glare_ratio) >= SHEET_CROSS_MAT_COMBINED_MIN_RATIO
                and float(score) < SHEET_CROSS_MAT_LOW_CONF_MAX
            ):
                legacy = True
            if not legacy:
                continue
            occl = 0.0
            if sheet_visible is not None and mat in sheet_visible and self.empty_visible_ratio.get(mat, 0.0) > 0.0:
                occl = 1.0 - min(1.0, float(sheet_visible[mat]) / self.empty_visible_ratio[mat])
            detail = f"{mat} 박스 색 {color_ratio:.2f} 갇힘 {contained_ratio:.2f} 가림 {occl:.2f}"
            if occl < self.fp_occlusion_keep_min:
                return "drop", f"R2 {detail}"
            return "occluded", f"R2 가림 {detail}"
        return "keep", ""

    def _is_empty_sheet_false_positive(
        self,
        hsv_crop: np.ndarray,
        pts_z0: np.ndarray,
        occupied_sheets: Optional[Set[str]],
        *,
        detected_mat: str = "other",
        score: float = 0.0,
        mask_in_crop: Optional[np.ndarray] = None,
        sheet_visible: Optional[Mapping[str, float]] = None,
    ) -> bool:
        """빈 5×5cm 색종이 및 상단 고정 스카치테이프 반사를 물체로 오검출한 경우 True(`_sheet_fp_verdict`가 `drop`)."""
        verdict, _ = self._sheet_fp_verdict(
            hsv_crop,
            pts_z0,
            occupied_sheets,
            detected_mat=detected_mat,
            score=score,
            mask_in_crop=mask_in_crop,
            sheet_visible=sheet_visible,
        )
        return verdict == "drop"

    def reset_posture_history(self) -> None:
        """같은 자리 물체 자세 이력을 지운다(판 시작·장면 교체 때)."""
        self._posture_hist = []

    def _stable_posture(
        self,
        mat: str,
        x_cm: float,
        y_cm: float,
        posture: str,
        height_cm: float,
        used: Set[int],
    ) -> Tuple[str, float, Optional[str]]:
        """같은 자리(재질 동일, `same_place_cm` 안) 물체의 자세가 바뀌려면 새 값이 `confirm_frames`회 연속이어야 한다.

        반환 `(posture, height_cm, note)`. 첫 관측은 그대로 등록한다. `used`는 이 프레임에서 이미 맞춘 이력 번호(중복 매칭 방지).
        """
        radius = self.posture_history_cfg["same_place_cm"]
        best_i, best_d = -1, math.inf
        for i, ent in enumerate(self._posture_hist):
            if i in used or ent["mat"] != mat:
                continue
            d = math.hypot(ent["x"] - x_cm, ent["y"] - y_cm)
            if d <= radius and d < best_d:
                best_i, best_d = i, d
        if best_i < 0:
            self._posture_hist.append(
                {"mat": mat, "x": x_cm, "y": y_cm, "posture": posture, "height": height_cm,
                 "pending": None, "pending_n": 0, "last_seen": self._frame_idx}
            )
            used.add(len(self._posture_hist) - 1)
            return posture, height_cm, None
        used.add(best_i)
        ent = self._posture_hist[best_i]
        ent["x"], ent["y"], ent["last_seen"] = x_cm, y_cm, self._frame_idx
        if posture == ent["posture"]:
            ent["height"], ent["pending"], ent["pending_n"] = height_cm, None, 0
            return posture, height_cm, None
        ent["pending_n"] = ent["pending_n"] + 1 if ent["pending"] == posture else 1
        ent["pending"] = posture
        if ent["pending_n"] >= int(self.posture_history_cfg["confirm_frames"]):
            note = f"자세 이력 확정 {mat}({x_cm:.1f},{y_cm:.1f}): {ent['posture']}→{posture} ({ent['pending_n']}프레임 연속)"
            ent["posture"], ent["height"], ent["pending"], ent["pending_n"] = posture, height_cm, None, 0
            return posture, height_cm, note
        note = f"자세 이력 유지 {mat}({x_cm:.1f},{y_cm:.1f}): 새 {posture} {ent['pending_n']}프레임 → {ent['posture']} 유지"
        return ent["posture"], ent["height"], note

    def _clean_cup_mask_px(
        self,
        hsv_crop: np.ndarray,
        mask_in_crop: np.ndarray,
        sheet_mat: str,
        offset_xy: Tuple[int, int],
    ) -> Optional[np.ndarray]:
        """색종이에 걸친 컵 마스크에서 노출된 '엄격한' 색종이 색 화소를 빼고 가장 큰 성분의 외곽선(전체 프레임 px)을 돌려준다."""
        if sheet_mat not in _SHEET_STRICT_HSV_RANGES:
            return None
        lo, hi = _SHEET_STRICT_HSV_RANGES[sheet_mat]
        strict = cv2.inRange(hsv_crop, np.array(lo), np.array(hi))
        strict = cv2.dilate(strict, np.ones((CUP_MASK_CLEAN_DILATE_PX, CUP_MASK_CLEAN_DILATE_PX), dtype=np.uint8))
        clean = cv2.bitwise_and((mask_in_crop > 0).astype(np.uint8) * 255, cv2.bitwise_not(strict))
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((CUP_MASK_CLEAN_OPEN_PX, CUP_MASK_CLEAN_OPEN_PX), dtype=np.uint8))
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float)
        if len(cnt) < 3:
            return None
        return cnt + np.array([float(offset_xy[0]), float(offset_xy[1])], dtype=float)

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        conf: Optional[float] = None,
        occupied_sheets: Optional[Set[str]] = None,
        use_state_judge: bool = True,
        depth_details: Optional[Mapping[int, Mapping[str, Any]]] = None,
        mask_latent_crop: Optional[bool] = None,
    ) -> DetectionBatch:
        """단일 BGR 프레임을 추론해 작업판 안 실제 물체만 `DetectedObject` 로 반환한다."""
        model = self._ensure_model()
        thr = self.conf_threshold if conf is None else float(conf)
        try:
            preds = model.predict(frame_bgr, conf=thr, device=self._yolo_device, verbose=False)
        except Exception as exc:
            if self._yolo_device == "cpu":
                raise
            LOG.warning("YOLO device=%s 추론 실패(%s) → cpu 폴백", self._yolo_device, exc)
            self._yolo_device = "cpu"
            preds = model.predict(frame_bgr, conf=thr, device="cpu", verbose=False)
        objects: List[DetectedObject] = []
        boxes_px: Dict[int, Tuple[int, int, int, int]] = {}
        crops_bgr: Dict[int, np.ndarray] = {}
        masks_px: Dict[int, List[List[float]]] = {}
        footprints_cm: Dict[int, List[List[float]]] = {}
        grasp_axes_px: Dict[int, List[List[float]]] = {}
        cup_observations: Dict[int, CupObservation] = {}
        grasp_center_shifts: Dict[int, Dict[str, Any]] = {}
        latent_results: Dict[int, Any] = {}
        raw_material_evidence: Dict[int, Tuple[str, float]] = {}
        latent_notes: List[str] = []
        sheet_overlap_cm2: Dict[int, float] = {}
        known_tids: Dict[int, Tuple[str, float]] = {}  # Task1 규격으로 확인한 신규 물체 번호 → (이름, 색 비율)
        sheet_filter_notes: List[str] = []
        self._frame_idx += 1
        max_age = int(self.posture_history_cfg["max_age_frames"])
        self._posture_hist = [e for e in self._posture_hist if self._frame_idx - int(e["last_seen"]) <= max_age]
        if not preds:
            return DetectionBatch(objects, boxes_px, crops_bgr, masks_px, footprints_cm, grasp_axes_px, {}, cup_observations)

        res = preds[0]
        if res.boxes is None or len(res.boxes) == 0:
            return DetectionBatch(objects, boxes_px, crops_bgr, masks_px, footprints_cm, grasp_axes_px, {}, cup_observations)

        names = res.names or {0: "paper", 1: "vinyl", 2: "plastic", 3: "other"}
        masks_xy = list(res.masks.xy) if getattr(res, "masks", None) is not None else []
        h_img, w_img = frame_bgr.shape[:2]
        hsv_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        sheet_visible = self.sheet_visible_ratios(hsv_full)  # 색종이별 가림 판정용(프레임당 1회)
        use_latent = self.latent_classifier is not None and self.latent_mode != "off"
        assist = use_latent and self.latent_mode == "assist"
        hist_used: Set[int] = set()

        def _classify(crop: np.ndarray, label: str) -> Optional[Any]:
            try:
                classify_fn = getattr(self.latent_classifier, "classify", None) or getattr(
                    self.latent_classifier, "classify_crop"
                )
                return classify_fn(crop)
            except Exception as exc:
                note = f"latent_classifier 오류({label}): {exc}"
                latent_notes.append(note)
                LOG.warning(note)
                return None

        pre_items: List[Dict[str, Any]] = []
        pre_mode = str(getattr(self.latent_classifier, "preprocess_mode", "raw")) if self.latent_classifier is not None else "raw"
        use_masked_crop = bool(mask_latent_crop) if mask_latent_crop is not None else (pre_mode != "raw")
        dilate_px = int(self.latent_assist_cfg.get("mask_crop_dilate_px", 2))
        for idx, box in enumerate(res.boxes):
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            raw_cls = str(names.get(cls_id, "other")).lower().strip()
            mat = raw_cls if raw_cls in ("paper", "vinyl", "plastic", "other") else "other"

            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue

            pts_src = (
                np.asarray(masks_xy[idx], dtype=float)
                if idx < len(masks_xy) and len(masks_xy[idx]) >= 3
                else np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)
            )
            pts_z0 = self.pixel_to_robot_plane(pts_src, z_cm=0.0)
            if not np.all(np.isfinite(pts_z0)):
                continue
            hsv_crop = hsv_full[y1:y2, x1:x2]
            mask_in_crop = np.zeros(hsv_crop.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask_in_crop, [(pts_src - np.array([float(x1), float(y1)])).astype(np.int32).reshape(-1, 1, 2)], 1)
            crop_img = frame_bgr[y1:y2, x1:x2].copy()
            latent_crop = crop_img
            if use_masked_crop:
                latent_crop = mask_crop_with_polygon(crop_img, mask_in_crop, dilate_px=dilate_px, pad_val=114)
                if pre_mode == "masked_wb":
                    latent_crop = apply_gray_world_wb(latent_crop, mask_in_crop)
            # 빈 색종이 필터는 R0/R1/R2만으로 판정한다. 분류기는 R2 가림 구간(색종이 구역 안)에서 assist일 때만 보조 증거로 쓴다.
            verdict, why = self._sheet_fp_verdict(
                hsv_crop,
                pts_z0,
                occupied_sheets,
                detected_mat=mat,
                score=score,
                mask_in_crop=mask_in_crop,
                sheet_visible=sheet_visible,
            )
            if verdict == "drop":
                sheet_filter_notes.append(f"raw{idx} {mat} {score:.2f} 버림: {why}")
                continue
            pre_items.append(
                {
                    "idx": idx,
                    "mat": mat,
                    "raw_cls": raw_cls,
                    "score": score,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "pts_src": pts_src,
                    "pts_z0": pts_z0,
                    "hsv_crop": hsv_crop,
                    "mask_in_crop": mask_in_crop,
                    "crop_img": crop_img,
                    "latent_crop": latent_crop,
                    "verdict": verdict,
                    "why": why,
                }
            )

        pre_latent: Dict[int, Any] = {}
        if use_latent and pre_items and callable(getattr(self.latent_classifier, "classify_batch", None)):
            batch_pairs = [
                (i, it["latent_crop"])
                for i, it in enumerate(pre_items)
                if (it["verdict"] == "occluded" and assist) or it["verdict"] != "drop"
            ]
            if batch_pairs:
                try:
                    batch_out = self.latent_classifier.classify_batch([c for _, c in batch_pairs])
                    if len(batch_out) == len(batch_pairs):
                        for (i, _), lr in zip(batch_pairs, batch_out):
                            pre_latent[i] = lr
                except Exception as exc:
                    note = f"latent_classifier 배치 오류(단건 폴백): {exc}"
                    latent_notes.append(note)
                    LOG.warning(note)

        tid = 1
        for item_idx, item in enumerate(pre_items):
            idx = item["idx"]
            mat = item["mat"]
            raw_cls = item["raw_cls"]
            score = item["score"]
            x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
            pts_src = item["pts_src"]
            pts_z0 = item["pts_z0"]
            hsv_crop = item["hsv_crop"]
            mask_in_crop = item["mask_in_crop"]
            crop_img = item["crop_img"]
            latent_crop = item["latent_crop"]
            verdict, why = item["verdict"], item["why"]

            latent_res = pre_latent.get(item_idx)
            if verdict == "occluded" and assist:
                if latent_res is None:
                    latent_res = _classify(latent_crop, f"raw{idx} {mat}")
                if latent_res is not None and bool(getattr(latent_res, "is_bg_fp", False)):
                    verdict, why = "drop", f"{why} + latent is_bg_fp"
            if verdict == "drop":
                sheet_filter_notes.append(f"raw{idx} {mat} {score:.2f} 버림: {why}")
                continue
            if use_latent and latent_res is None:
                latent_res = _classify(latent_crop, f"#{tid} {mat}")
            if latent_res is not None:
                lat_ms = float(getattr(latent_res, "latency_ms", 0.0))
                latent_notes.append(
                    f"latent #{tid}[{self.latent_mode}]: {mat}→{getattr(latent_res, 'material', '?')} "
                    f"pos={getattr(latent_res, 'posture', '?')} bg_fp={getattr(latent_res, 'is_bg_fp', False)} "
                    f"ood={getattr(latent_res, 'is_ood', False)} ({lat_ms:.1f}ms)"
                )
                # assist ②: YOLO 저신뢰이거나 other일 때만, other를 뺀 3재질 최댓값이 높으면 재질 채택
                if (
                    assist
                    and not bool(getattr(latent_res, "is_ood", False))
                    and (score < self.latent_assist_cfg["material_yolo_conf_max"] or mat == "other")
                ):
                    probs = dict(getattr(latent_res, "probs_mat", {}) or {})
                    cand = [(float(probs.get(m, 0.0)), m) for m in ("paper", "vinyl", "plastic")]
                    p_best, m_best = max(cand)
                    if p_best >= self.latent_assist_cfg["material_min_prob"] and m_best != mat:
                        latent_notes.append(f"latent 재질 보정 #{tid}: {mat}({score:.2f})→{m_best}(p={p_best:.2f})")
                        mat = m_best

            poly_px = _simplify_polygon_px(pts_src)
            poly_arr = np.asarray(poly_px, dtype=float)

            # 1차 평면 투영으로 자세(standing/lying/mound/flat) · 높이 추정
            init_z = _PLANE_Z_CM.get(mat, 2.0)
            rob_init = self.pixel_to_robot_plane(poly_arr, z_cm=init_z)
            if not np.all(np.isfinite(rob_init)):
                continue
            cx0, cy0, w0, l0, u_maj0, _, _ = _rect_geometry(rob_init)
            posture, height_cm = estimate_height_and_posture(
                mat, cx0, cy0, w0, l0, u_maj0, self.c_rob
            )

            # 선택적 Qwen 상태 판정기: 미점유 색종이 영역·저신뢰·작업범위 내 배경 오탐 차단(background_sheet)에만 사용
            on_sheet_hint = self._matches_any_sheet_region(pts_z0)
            if (
                use_state_judge
                and not self._state_judge_failed
                and self.state_judge is not None
                and on_sheet_hint is not None
                and (not occupied_sheets or on_sheet_hint not in occupied_sheets)
                and self._in_workspace(cx0, cy0)
                and score < STILL_AT_SHEET_CONF_MIN_STATE
            ):
                try:
                    judged_state = self.state_judge(crop_img, mat)
                except Exception as exc:
                    LOG.warning("Qwen 상태 판정기 비활성화(오류 재시도 중단): %s", exc)
                    self._state_judge_failed = True
                    judged_state = None
                if judged_state == "background_sheet":
                    continue

            # 요플레 바닥 빨간 원 마커 검출: 등방성 컵이면 inverted 확정, 누운 컵이면 중간 높이(h*0.5)로 바닥 좌표 확정
            red_ratio_val = 0.0
            red_xy_cm: Optional[Tuple[float, float]] = None
            latent_cup_inv = bool(
                assist
                and latent_res is not None
                and getattr(latent_res, "posture", None) == "cup_upright_inv"
                and float((getattr(latent_res, "probs_pos", {}) or {}).get("cup_upright_inv", 0.0)) >= 0.55
            )
            inv_red_thr = CUP_RED_INVERTED_MIN_RATIO
            if mat == "plastic":
                local_poly = poly_arr - np.array([float(x1), float(y1)], dtype=float)
                red_ratio_val, _, red_px_c = _detect_red_bottom_marker(crop_img, (x1, y1, x2, y2), local_poly)
                aspect0 = l0 / max(w0, 0.1)
                inv_red_thr = (
                    CUP_RED_ON_PLASTIC_SHEET_INVERTED_MIN_RATIO
                    if on_sheet_hint == "plastic"
                    else CUP_RED_INVERTED_MIN_RATIO
                )
                taper0_inv_ok = False
                if red_ratio_val >= inv_red_thr and 1.32 < aspect0 <= 1.50:
                    taper0_check = _analyze_footprint_taper(pts_z0)
                    taper0_inv_ok = (
                        red_ratio_val >= max(0.04, inv_red_thr)
                        and (
                            latent_cup_inv
                            or (taper0_check is not None and taper0_check[4] < 0.55)
                        )
                    )
                if red_ratio_val >= inv_red_thr and (aspect0 <= 1.32 or taper0_inv_ok):
                    posture, height_cm = "inverted", CUP_UPRIGHT_HEIGHT_CM
                elif (
                    posture == "lying"
                    and red_ratio_val < inv_red_thr
                    and red_px_c is None
                    and w0 >= CUP_UPRIGHT_MIN_WIDTH_CM
                    and aspect0 <= CUP_SYMMETRIC_UPRIGHT_MAX_ASPECT
                ):
                    taper0 = _analyze_footprint_taper(pts_z0)
                    if taper0 is not None and taper0[4] < CUP_SYMMETRIC_UPRIGHT_MAX_ASYM_CM:
                        posture, height_cm = "standing", CUP_UPRIGHT_HEIGHT_CM
                elif (
                    posture == "standing"
                    and red_ratio_val < inv_red_thr
                    and w0 >= CUP_UPRIGHT_MIN_WIDTH_CM
                ):
                    # 세장비 1:1 근처 누운 사다리꼴 컵이 지터로 standing이 된 경우: plane_z 재투영 전에 lying으로 강등해
                    # 높이(폭×0.92)·재투영 평면(0.5×h)까지 lying 1차 판정과 같은 값을 내게 한다(6.2↔6.4 높이 깜빡임 제거).
                    # w0>=5.4 조건이라 세운 야쿠르트(폭<=5.0, standing 8.4cm)는 이 분기에 들어오지 않는다.
                    taper0 = _analyze_footprint_taper(pts_z0)
                    if taper0 is not None and taper0[4] >= CUP_LYING_DEMOTE_MIN_ASYM_CM:
                        posture, height_cm = "lying", _lying_plastic_height_cm(w0)
                if red_px_c is not None:
                    red_proj_z = CUP_INVERTED_TOP_Z_CM if posture == "inverted" else round(height_cm * 0.5, 2)
                    rz = self.pixel_to_robot_plane(np.array([red_px_c], dtype=float), z_cm=red_proj_z)[0]
                    if np.all(np.isfinite(rz)):
                        red_xy_cm = (round(float(rz[0]), 2), round(float(rz[1]), 2))

            # assist ⓪: 세운 컵 되돌리기(2026-12-10 요플레 오판). latent cup_upright_inv 고확률 + 규칙 lying의 비대칭이 작고
            # 적색 마커가 없으면 lying을 standing(정립 컵 높이)으로 되돌린다. 문턱: sheets_5cm.json cup_mask_trust.latent_upright_revert_*.
            latent_upright_strong = bool(
                assist
                and latent_res is not None
                and getattr(latent_res, "posture", None) == "cup_upright_inv"
                and float((getattr(latent_res, "probs_pos", {}) or {}).get("cup_upright_inv", 0.0))
                >= self.cup_mask_trust.get("latent_upright_revert_min_prob", 2.0)
            )
            if (
                latent_upright_strong
                and mat == "plastic"
                and posture == "lying"
                and red_ratio_val < inv_red_thr
                and w0 >= CUP_UPRIGHT_MIN_WIDTH_CM
                and l0 / max(w0, 0.1) <= self.cup_mask_trust.get("latent_upright_revert_max_aspect", 1.35)
            ):
                taper_rv = _analyze_footprint_taper(pts_z0)
                asym_rv = taper_rv[4] if taper_rv is not None else 0.0
                if asym_rv < self.cup_mask_trust.get("latent_upright_revert_max_asym_cm", 0.0):
                    posture, height_cm = "standing", CUP_UPRIGHT_HEIGHT_CM
                    latent_notes.append(
                        f"latent 자세 되돌림 #{tid}: plastic lying→standing(cup_upright_inv 고확률, 비대칭 {asym_rv:.2f}cm)"
                    )

            # assist ①: 누운 컵 자세 보정(cup_lying 확률 문턱 이상일 때만)
            latent_cup_lying = bool(
                assist
                and latent_res is not None
                and getattr(latent_res, "posture", None) == "cup_lying"
                and float((getattr(latent_res, "probs_pos", {}) or {}).get("cup_lying", 0.0))
                >= self.latent_assist_cfg["cup_lying_min_prob"]
            )
            # 세운 야쿠르트처럼 폭이 컵보다 좁은 정립 플라스틱은 오보정 시 높이가 절반 이하로 잡혀 손가락이 몸통에 걸린다.
            narrow_standing = posture == "standing" and float(w0) < CUP_UPRIGHT_MIN_WIDTH_CM
            if latent_cup_lying and mat == "plastic" and posture != "inverted" and not narrow_standing:
                posture, height_cm = "lying", _lying_plastic_height_cm(w0)
                latent_notes.append(f"latent 자세 보정 #{tid}: plastic→lying(cup_lying, h={height_cm}cm)")

            # assist ①-b: 원거리(r>=11cm) 방사형 누운 야쿠르트 standing 오판 교정(재질 OOD와 자세 확률은 분리)
            lying_cyl_prob = (
                float((getattr(latent_res, "probs_pos", {}) or {}).get("lying_cyl", 0.0))
                if latent_res is not None
                else 0.0
            )
            r0_cam = math.hypot(cx0 - float(self.c_rob[0]), cy0 - float(self.c_rob[1]))
            near_guard_r = float(self.latent_assist_cfg.get("near_standing_guard_r_cm", 11.0))
            near_guard_asp = float(self.latent_assist_cfg.get("near_standing_guard_max_aspect", 1.25))
            near_upright_guard = r0_cam < near_guard_r and (l0 / max(w0, 0.1)) <= near_guard_asp
            if (
                assist
                and latent_res is not None
                and mat == "plastic"
                and posture == "standing"
                and not near_upright_guard
                and lying_cyl_prob >= float(self.latent_assist_cfg.get("lying_cyl_min_prob", 0.70))
            ):
                posture, height_cm = "lying", _lying_plastic_height_cm(w0)
                latent_notes.append(
                    f"latent 자세 보정 #{tid}: plastic→lying(lying_cyl p={lying_cyl_prob:.2f}, h={height_cm}cm)"
                )

            # assist ③(apply_in_shadow=1이면 shadow도): 종이·비닐이 latent 근거로 납작 봉지면 규칙 높이(paper mound 최대 4.8cm)를 낮춘다.
            # 재질 라벨은 바꾸지 않는다(라벨 변경은 VLM 재검증 몫, 2026-12-09 초코파이 봉지 paper 4.8cm 고정 대응).
            flat_on = assist or bool(self.latent_flat_cfg.get("apply_in_shadow", 0.0))
            flat_fused = (
                fuse_latent_flat_height(mat, posture, height_cm, w0, latent_res, self.latent_flat_cfg) if flat_on else None
            )
            pre_flat = (posture, height_cm)
            if flat_fused is not None:
                posture, height_cm, flat_note = flat_fused
                latent_notes.append(f"#{tid} {flat_note}")

            # depth_details 사전 융합(MoGe-2 + DINOv2 로그-오즈): plane_z 재투영 전에 자세·높이를 확정한다.
            ddet = dict((depth_details or {}).get(tid) or {})
            ddet_valid = bool(ddet.get("valid_depth", ddet.get("height_cm") is not None))
            if ddet and ddet_valid:
                d_h = ddet.get("height_cm")
                m_px = int(mask_in_crop.sum())
                if mat == "plastic" and posture != "inverted":
                    probs_pos = getattr(latent_res, "probs_pos", None) if (assist and latent_res is not None) else None
                    _, fused_pos = fuse_cylinder_posture_log_odds(
                        w0,
                        r0_cam,
                        l0 / max(w0, 0.1),
                        depth_height_cm=d_h,
                        depth_valid=True,
                        probs_pos=probs_pos,
                    )
                    if fused_pos == "lying" and posture == "standing" and not near_upright_guard:
                        posture = "lying"
                        height_cm = fuse_height_cm(
                            _lying_plastic_height_cm(w0), d_h, material=mat, posture="lying", mask_area_px=m_px
                        )
                    elif fused_pos == "standing" and posture == "lying":
                        posture = "standing"
                        height_cm = YAKULT_STANDING_HEIGHT_CM if w0 <= YAKULT_MAX_WIDTH_CM else CUP_UPRIGHT_HEIGHT_CM
                    elif d_h is not None:
                        height_cm = fuse_height_cm(height_cm, d_h, material=mat, posture=posture, mask_area_px=m_px)
                elif mat == "paper" and d_h is not None and flat_fused is not None:
                    # 납작 봉지 융합된 종이: 깊이가 납작 상한 이하면 융합 높이에서 더 내리기만 하고(하한 flat_height_min_cm),
                    # 깊이가 납작 상한보다 높으면 융합을 취소하고 기존 종이 깊이 분기(높은 쪽)로 되돌린다.
                    flat_hi = float(self.latent_flat_cfg.get("flat_height_max_cm", 2.6))
                    flat_lo = float(self.latent_flat_cfg.get("flat_height_min_cm", 1.0))
                    if float(d_h) <= flat_hi:
                        height_cm = round(min(float(height_cm), max(flat_lo, float(d_h))), 2)
                    else:
                        posture, height_cm = pre_flat
                        height_cm = round(min(16.0, max(float(d_h), 0.85 * float(height_cm), 0.8)), 2)
                        latent_notes.append(f"#{tid} 납작 봉지 융합 취소: 깊이 높이 {float(d_h):.2f}cm > {flat_hi:.1f}cm")
                elif mat == "paper" and d_h is not None:
                    height_cm = round(min(16.0, max(float(d_h), 0.85 * float(height_cm), 0.8)), 2)
                elif mat == "other" and d_h is not None:
                    height_cm = round(min(16.0, max(0.8, float(d_h))), 2)

            # 같은 자리 물체 자세 깜빡임 방지: 새 자세는 연속 확인 뒤에만 바꾼다(첫 관측은 그대로)
            # Task1 신규 물체(보라 종이팩·초코파이): 빠른 경로는 깊이가 없어 재질 규칙 높이가 틀리므로 규격으로 덮어쓴다.
            known_box_standing = False
            k_name = None
            cuboid_res = None
            known = (
                task1_known_object_override(frame_bgr, poly_arr, mat, w0, l0, self.task1_known_cfg)
                if self.task1_known_cfg and mat in ("paper", "vinyl")
                else None
            )
            if known is not None:
                k_name, posture, height_cm, k_frac = known
                spec_k = self.task1_known_cfg.get(k_name) or {}
                if "standing_max_aspect" in spec_k and "size_cm" in spec_k:
                    hue_rng = spec_k.get("hue_range")
                    cuboid_res = fit_cuboid_postures_3d(
                        poly_arr,
                        spec_k["size_cm"],
                        self.pixel_to_robot_plane,
                        self.robot_to_pixel_3d,
                        frame_bgr=frame_bgr,
                        hue_range=(int(hue_rng[0]), int(hue_rng[1])) if hue_rng else None,
                        cam_pos_cm=self.c_rob,
                    )
                    if cuboid_res is not None:
                        posture, height_cm = cuboid_res[0], cuboid_res[1]
                        latent_notes.append(
                            f"#{tid} Task1 3D직육면체({k_name}): {posture} {cuboid_res[4]:.1f}x{cuboid_res[5]:.1f}x{height_cm:.1f}cm yaw={cuboid_res[6]:.1f}° iou={cuboid_res[9]:.2f} {cuboid_res[10]}"
                        )
                latent_notes.append(f"#{tid} Task1 규격 {k_name}: {posture} {height_cm:.1f}cm (색 {k_frac:.2f}, 투영 {w0:.1f}x{l0:.1f}cm)")
                known_tids[tid] = (k_name, float(k_frac))
            posture, height_cm, hist_note = self._stable_posture(mat, cx0, cy0, posture, height_cm, hist_used)
            if hist_note is not None:
                latent_notes.append(f"#{tid} {hist_note}")
            known_box_standing = known is not None and posture == "standing"

            # 2차: 추정 높이 평면에 시차 일치 재투영 (뒤집힌 컵 상단 4.8cm, 정립 컵 플랜지 0.85*h, 그 외 0.5*h)
            if mat == "plastic" and posture == "inverted":
                plane_z = CUP_INVERTED_TOP_Z_CM
            else:
                is_upright_cup = mat == "plastic" and posture in ("standing", "upright") and w0 >= CUP_UPRIGHT_MIN_WIDTH_CM
                plane_ratio = CUP_UPRIGHT_PROJ_PLANE_RATIO if is_upright_cup else 0.5
                plane_z = round(height_cm * plane_ratio, 2)
            rob_pts = self.pixel_to_robot_plane(poly_arr, z_cm=plane_z)
            if not np.all(np.isfinite(rob_pts)):
                continue
            cx, cy, width_cm, length_cm, u_maj, u_min, grasp_yaw = _rect_geometry(rob_pts)
            cuboid_fit_applied = False
            if cuboid_res is not None and cuboid_res[0] == posture:
                _, _, cx, cy, width_cm, length_cm, grasp_yaw, u_min, u_maj, fit_iou, _ = cuboid_res
                hw_f, hl_f = 0.5 * width_cm, 0.5 * length_cm
                rob_pts = np.array(
                    [
                        [cx - hw_f * u_min[0] - hl_f * u_maj[0], cy - hw_f * u_min[1] - hl_f * u_maj[1]],
                        [cx + hw_f * u_min[0] - hl_f * u_maj[0], cy + hw_f * u_min[1] - hl_f * u_maj[1]],
                        [cx + hw_f * u_min[0] + hl_f * u_maj[0], cy + hw_f * u_min[1] + hl_f * u_maj[1]],
                        [cx - hw_f * u_min[0] + hl_f * u_maj[0], cy - hw_f * u_min[1] + hl_f * u_maj[1]],
                    ],
                    dtype=float,
                )
                center_shift = None
                cuboid_fit_applied = True
            elif known_box_standing and k_name and k_name in self.task1_known_cfg:
                spec_dims = self.task1_known_cfg[k_name].get("size_cm")
                fit_standing = (
                    fit_standing_cuboid_3d(poly_arr, spec_dims, (cx, cy), self.robot_to_pixel_3d)
                    if spec_dims
                    else None
                )
                if fit_standing is not None:
                    cx, cy, width_cm, length_cm, grasp_yaw, u_min, u_maj, fit_iou = fit_standing
                    hw_f, hl_f = 0.5 * width_cm, 0.5 * length_cm
                    rob_pts = np.array(
                        [
                            [cx - hw_f * u_min[0] - hl_f * u_maj[0], cy - hw_f * u_min[1] - hl_f * u_maj[1]],
                            [cx + hw_f * u_min[0] - hl_f * u_maj[0], cy + hw_f * u_min[1] - hl_f * u_maj[1]],
                            [cx + hw_f * u_min[0] + hl_f * u_maj[0], cy + hw_f * u_min[1] + hl_f * u_maj[1]],
                            [cx - hw_f * u_min[0] + hl_f * u_maj[0], cy - hw_f * u_min[1] + hl_f * u_maj[1]],
                        ],
                        dtype=float,
                    )
                    center_shift = None
                    cuboid_fit_applied = True
                else:
                    cx, cy, width_cm, length_cm = correct_box_sidewall_geometry(
                        cx, cy, width_cm, length_cm, u_min, u_maj, height_cm, self.c_rob
                    )
                    (cx, cy), center_shift = _choose_grasp_center(mat, rob_pts, (cx, cy))
            elif ddet_valid and (mat == "paper" or (mat == "other" and float(height_cm) >= 3.5)):
                cx, cy, width_cm, length_cm = correct_box_sidewall_geometry(
                    cx, cy, width_cm, length_cm, u_min, u_maj, height_cm, self.c_rob
                )
                (cx, cy), center_shift = _choose_grasp_center(mat, rob_pts, (cx, cy))
            else:
                # 비닐·종이 오목/꼬리 마스크: 사각형 중심이 마스크 밖·얇은 곳이면 최대 내접원 중심으로 옮긴다(폭·길이·yaw는 사각형 값 유지).
                # 작업 영역 검사와 집게 축(p_a/p_b)은 실제로 팔이 가는 옮긴 중심 기준이다.
                (cx, cy), center_shift = _choose_grasp_center(mat, rob_pts, (cx, cy))

            if not self._in_workspace(cx, cy):
                continue

            axis_z = round(max(plane_z, height_cm - 0.9), 2) if (cuboid_fit_applied and posture == "standing") else plane_z
            p_a = [cx - 0.5 * width_cm * u_min[0], cy - 0.5 * width_cm * u_min[1], axis_z]
            p_b = [cx + 0.5 * width_cm * u_min[0], cy + 0.5 * width_cm * u_min[1], axis_z]
            axis_px = self.robot_to_pixel_3d(np.array([p_a, p_b], dtype=float))

            obj_det = DetectedObject(
                track_id=tid,
                material=mat,
                confidence=round(score, 4),
                x_cm=round(cx, 2),
                y_cm=round(cy, 2),
                width_cm=round(width_cm, 2),
                length_cm=round(length_cm, 2),
                height_cm=height_cm,
                source="yolo_v10",
                posture=posture,
                grasp_yaw_deg=grasp_yaw,
                known_object=k_name or "",
            )
            fp_cm = [[round(float(x), 2), round(float(y), 2)] for x, y in rob_pts]
            objects.append(obj_det)
            boxes_px[tid] = (x1, y1, x2, y2)
            crops_bgr[tid] = crop_img
            masks_px[tid] = poly_px
            footprints_cm[tid] = fp_cm
            grasp_axes_px[tid] = [[round(float(x), 1), round(float(y), 1)] for x, y in axis_px]
            overlap_mat, overlap_cm2 = self._sheet_overlap(pts_z0)
            sheet_overlap_cm2[tid] = overlap_cm2
            latent_posture_hint = (
                "cup_lying"
                if latent_cup_lying
                else ("cup_upright_inv" if latent_cup_inv else None)
            )
            cup_kwargs: Dict[str, Any] = dict(
                crop_bgr=crop_img,
                red_marker_xy_cm=red_xy_cm,
                red_ratio=red_ratio_val,
                latent_posture=latent_posture_hint,
                min_red_ratio=inv_red_thr,
                latent_upright_revert_max_asym_cm=(
                    self.cup_mask_trust.get("latent_upright_revert_max_asym_cm") if latent_upright_strong else None
                ),
            )
            cup_obs = analyze_cup_observation(obj_det, fp_cm, **cup_kwargs)
            raw_cup_posture = cup_obs.posture
            # 색종이에 걸친 컵: 노출 색종이 조각이 마스크에 붙으면 테이퍼(입구·바닥)가 뒤집힌다(fable 1.4절).
            # 엄격한 색종이 색 화소를 뺀 마스크로 다시 분석하고, 그래도 형상이 물리적으로 맞지 않으면 불신 표시한다.
            # 단, 적색 바닥 마커가 max(0.04, inv_red_thr) 이상이고 이미 inverted로 확정된 컵은 색종이 테두리 정리로 뒤집지 않는다.
            if (
                mat == "plastic"
                and overlap_mat is not None
                and overlap_cm2 >= self.cup_mask_trust["sheet_overlap_min_cm2"]
                and cup_obs.is_cup_like
                and not (raw_cup_posture == "inverted" and red_ratio_val >= max(0.04, inv_red_thr))
            ):
                clean_px = self._clean_cup_mask_px(hsv_crop, mask_in_crop, overlap_mat, (x1, y1))
                clean_note = "정리 실패(원래 마스크 사용)"
                simp_clean_px = None
                obj_clean = None
                fp_clean = None
                axis_px_clean = None
                shift_clean = None
                if clean_px is not None:
                    simp_clean_px = _simplify_polygon_px(clean_px)
                    clean_rob = self.pixel_to_robot_plane(np.asarray(simp_clean_px, dtype=float), z_cm=plane_z)
                    if len(clean_rob) >= 3 and np.all(np.isfinite(clean_rob)):
                        fp_clean = [[round(float(x), 2), round(float(y), 2)] for x, y in clean_rob]
                        cx_c, cy_c, w_c, l_c, _, u_min_c, yaw_c = _rect_geometry(clean_rob)
                        (cx_c, cy_c), shift_clean = _choose_grasp_center(mat, clean_rob, (cx_c, cy_c))
                        p_a_c = [cx_c - 0.5 * w_c * u_min_c[0], cy_c - 0.5 * w_c * u_min_c[1], plane_z]
                        p_b_c = [cx_c + 0.5 * w_c * u_min_c[0], cy_c + 0.5 * w_c * u_min_c[1], plane_z]
                        axis_px_clean = self.robot_to_pixel_3d(np.array([p_a_c, p_b_c], dtype=float))
                        obj_clean = replace(
                            obj_det,
                            x_cm=round(cx_c, 2),
                            y_cm=round(cy_c, 2),
                            width_cm=round(w_c, 2),
                            length_cm=round(l_c, 2),
                            grasp_yaw_deg=yaw_c,
                        )
                        cup_obs = analyze_cup_observation(obj_clean, fp_clean, **cup_kwargs)
                        clean_note = f"엄격 색 제거 마스크 {len(fp_clean)}점"
                # 색종이 겹침으로 정리한 마스크는 색종이 쪽이 잘려 작은 테이퍼 비대칭이 생긴다(2026-12-10 요플레 0.56cm):
                # 정리 후 lying은 비대칭이 sheet_overlap_lying_min_asym_cm 이상일 때만 자세 근거로 인정한다.
                bad_shape = (cup_obs.posture != raw_cup_posture) or (
                    cup_obs.posture == "lying"
                    and (
                        float(cup_obs.bottom_width_cm) < self.cup_mask_trust["min_bottom_width_cm"]
                        or float(cup_obs.taper_asym_cm) > self.cup_mask_trust["max_taper_asym_cm"]
                        or float(cup_obs.taper_asym_cm)
                        < self.cup_mask_trust.get("sheet_overlap_lying_min_asym_cm", 0.0)
                    )
                )
                if bad_shape:
                    cup_obs = replace(
                        cup_obs,
                        shape_untrusted=True,
                        reason=(
                            f"{cup_obs.reason} | 형상 불신: {overlap_mat} 색종이 겹침 {overlap_cm2:.1f}cm², {clean_note}, "
                            f"바닥 폭 {cup_obs.bottom_width_cm:.2f}cm 비대칭 {cup_obs.taper_asym_cm:.2f}cm"
                        ),
                    )
                elif (
                    obj_clean is not None
                    and fp_clean is not None
                    and simp_clean_px is not None
                    and self.cup_mask_trust.get("clean_mask_moves_center", 0.0) >= 0.5
                ):
                    # (설정 clean_mask_moves_center=1일 때만) 정리한 형상으로 물체 중심·폭·yaw·마스크·발자국·파지축을 옮긴다.
                    # 기본 0: raw(검출)·clean(자세 분석)·occupancy(충돌 외피) 3분리 — 잘린 정리 마스크로 중심을 옮기지 않는다.
                    objects[-1] = obj_clean
                    footprints_cm[tid] = fp_clean
                    masks_px[tid] = simp_clean_px
                    if axis_px_clean is not None:
                        grasp_axes_px[tid] = [[round(float(x), 1), round(float(y), 1)] for x, y in axis_px_clean]
                    center_shift = shift_clean
                latent_notes.append(
                    f"#{tid} 색종이 겹침 컵 {overlap_mat} {overlap_cm2:.1f}cm²: {clean_note} → {cup_obs.posture} "
                    f"바닥 {cup_obs.bottom_xy_cm} 입구 {cup_obs.mouth_xy_cm} 불신={cup_obs.shape_untrusted}"
                )
            cup_observations[tid] = cup_obs
            if center_shift is not None:
                grasp_center_shifts[tid] = center_shift
                LOG.info("파지 중심 최대 내접원 보정 #%d %s: %s", tid, mat, center_shift)
            raw_material_evidence[tid] = (raw_cls, score)
            if latent_res is not None:
                latent_results[tid] = latent_res
            tid += 1

        overlaps = _compute_footprint_overlaps(footprints_cm)
        # 같은 초코파이 봉지가 두 조각(빨강 몸통·투명 창)으로 따로 검출되면, 색으로 확인한 쪽만 남긴다.
        drop = _known_object_duplicates(objects, footprints_cm, overlaps, known_tids, self.task1_known_cfg)
        if drop:
            for d_tid, d_note in drop.items():
                latent_notes.append(d_note)
                for store in (boxes_px, crops_bgr, masks_px, footprints_cm, grasp_axes_px, cup_observations,
                              grasp_center_shifts, latent_results, raw_material_evidence, sheet_overlap_cm2):
                    store.pop(d_tid, None)
            objects = [o for o in objects if o.track_id not in drop]
            overlaps = _compute_footprint_overlaps(footprints_cm)
        return DetectionBatch(
            objects,
            boxes_px,
            crops_bgr,
            masks_px,
            footprints_cm,
            grasp_axes_px,
            overlaps,
            cup_observations,
            grasp_center_shifts=grasp_center_shifts,
            latent_results=latent_results,
            raw_material_evidence=raw_material_evidence,
            latent_notes=latent_notes,
            sheet_overlap_cm2=sheet_overlap_cm2,
            sheet_filter_notes=sheet_filter_notes,
        )

    def save_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        batch: DetectionBatch,
        out_path: Path,
        *,
        specs: Optional[Mapping[int, Any]] = None,
    ) -> Path:
        """검출 결과·실제 파지 목표축(specs 전달 시)·5cm 색종이·23cm 호를 그린 디버그 이미지를 저장한다."""
        vis = frame_bgr.copy()
        thetas = np.linspace(0.0, math.pi, 60)
        arc_rob = np.array(
            [
                [self.arc_center[0] + self.arc_radius_cm * math.cos(t), self.arc_center[1] + self.arc_radius_cm * math.sin(t)]
                for t in thetas
            ],
            dtype=float,
        )
        cv2.polylines(vis, [self.robot_to_pixel(arc_rob).astype(int)], False, (255, 190, 60), 2)

        sheet_cols = {"paper": (255, 110, 30), "vinyl": (40, 210, 60), "plastic": (20, 145, 255)}
        for mat, info in self.sheets.items():
            bx, by = info["center_cm"]
            bw, bh = info["size_cm"]
            hw, hh = bw / 2.0, bh / 2.0
            yaw = math.radians(float(info.get("yaw_deg", 0.0)))
            ca, sa = math.cos(yaw), math.sin(yaw)
            local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=float)
            rot = np.array([[ca, -sa], [sa, ca]], dtype=float)
            rob = (local @ rot.T) + np.array([bx, by], dtype=float)
            cv2.polylines(vis, [self.robot_to_pixel(rob).astype(int)], True, sheet_cols.get(mat, (255, 255, 255)), 2)

        overlay = vis.copy()
        for obj in batch.objects:
            col = sheet_cols.get(obj.material, (200, 200, 200))
            poly = batch.masks_px.get(obj.track_id)
            if poly and len(poly) >= 3:
                cv2.fillPoly(overlay, [np.asarray(poly, dtype=np.int32)], col)
        cv2.addWeighted(overlay, 0.25, vis, 0.75, 0.0, vis)

        for obj in batch.objects:
            x1, y1, x2, y2 = batch.boxes_px[obj.track_id]
            col = sheet_cols.get(obj.material, (200, 200, 200))
            poly = batch.masks_px.get(obj.track_id)
            if poly and len(poly) >= 3:
                cv2.polylines(vis, [np.asarray(poly, dtype=np.int32)], True, col, 2, cv2.LINE_AA)
            else:
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            spec = specs.get(obj.track_id) if specs else None
            axis = batch.grasp_axes_px.get(obj.track_id)
            if spec is not None and getattr(spec, "target_xy_cm", None) is not None:
                gx, gy = float(spec.target_xy_cm[0]), float(spec.target_xy_cm[1])
                pz = float(getattr(spec, "pad_z_cm", 2.0))
                yaw_r = math.radians(float(getattr(spec, "grasp_yaw_deg", obj.grasp_yaw_deg)))
                ux, uy = math.cos(yaw_r), math.sin(yaw_r)
                jpts = np.array([[gx - 2.6 * ux, gy - 2.6 * uy, pz], [gx + 2.6 * ux, gy + 2.6 * uy, pz]], dtype=float)
                axis = [[float(p[0]), float(p[1])] for p in self.robot_to_pixel_3d(jpts)]
            if axis and len(axis) == 2:
                p0, p1 = tuple(int(round(v)) for v in axis[0]), tuple(int(round(v)) for v in axis[1])
                cv2.line(vis, p0, p1, (0, 230, 255), 2, cv2.LINE_AA)
            label = f"#{obj.track_id} {obj.material}({obj.posture}) h={obj.height_cm:.1f} ({obj.x_cm:.1f},{obj.y_cm:.1f})"
            cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2, cv2.LINE_AA)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), vis)
        return out_path

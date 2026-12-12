"""비스듬 시점 형상 맞춤의 입력·규격 정책. 로봇 좌표 cm, Mac Python 3.12."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from statistics import median

import numpy as np

from .config import load_task_spec
from .oblique_shape import ObliqueShapeFitter, ObliqueViewConfig, ShapeFit, ShapePrior, family_footprint


@dataclass(frozen=True, slots=True)
class FitContext:
    """형상 선택에 쓸 재질과 기존 판정. 새로운 색상 판정을 하지 않는다."""

    material: str
    posture: str
    height_cm: float
    yolo_posture: str = ""  # YOLO 종류·자세 클래스의 자세(없으면 ""). 누운 컵 재맞춤은 YOLO가 누움이라 할 때만 한다.
    yolo_kind: str = ""  # YOLO 종류·자세 클래스의 종류(cup·bottle 등, 없으면 ""). 병이면 요플레 규격 원형을 쓰지 않는다.


@dataclass(frozen=True, slots=True)
class ShapeVisibility:
    """가림과 영상 경계를 관측하지 못하는 z=0 영역으로 전달한다."""

    other_silhouettes: Sequence[np.ndarray] = ()
    outside: Callable[[np.ndarray], np.ndarray] | None = None


def frame_outside(
    projector: Callable[[np.ndarray], np.ndarray], frame_shape: tuple[int, ...], border: float,
) -> Callable[[np.ndarray], np.ndarray]:
    """원본 사진의 테두리 근처와 바깥을 모두 미관측으로 처리한다."""
    h, w = frame_shape[:2]

    def outside(floor: np.ndarray) -> np.ndarray:
        px = projector(floor)
        return (~np.isfinite(px).all(axis=1) | (px[:, 0] < border) | (px[:, 0] >= w - border)
                | (px[:, 1] < border) | (px[:, 1] >= h - border))

    return outside


def shape_priors(context: FitContext) -> tuple[ShapePrior, ...]:
    """작업 규격보다 원형이 마스크를 잘 설명할 때는 일반 원형을 그대로 쓴다."""
    spec = load_task_spec()
    match context.material:
        case "paper":
            a, b, c = sorted(map(float, spec["task1_known_objects"]["paper_pack"]["size_cm"]))
            _, _, h = map(float, spec["small_set_objects"]["paper"]["approx_size_cm"])
            return (
                ShapePrior("pack_upright", "box", ((3, b), (4, a), (5, c))),
                ShapePrior("pack_wide", "box", ((3, c), (4, b), (5, a))),
                ShapePrior("pack_narrow", "box", ((3, c), (4, a), (5, b))),
                ShapePrior("paper_ball", "mound", ((5, h),)),
            )
        case "plastic":
            if context.yolo_kind == "bottle":
                # 2026-12-12 19:13 Test2 실기: 세운 야쿠르트형 병(다른 스캔 4.3x4.3x8.1~8.35cm)이 옆 물체에 19.9% 가리자
                # Task1 요플레 규격 원형 'cup_inverted'(6.58x6.58x6.2cm)가 이겨 중심이 1.1cm 밀렸고, 첫 집기가 병을 밀어 빈손.
                # YOLO가 병이라 한 물체에는 컵 규격을 대지 않고 자유 원통 맞춤만 쓴다.
                return ()
            cup = spec["height_rules"]["oblique_cup"]
            r0, r1 = float(cup["base_diameter_cm"]) / 2.0, float(cup["rim_diameter_cm"]) / 2.0
            h, axis = float(cup["upright_height_cm"]), float(cup["lying_axis_length_cm"])
            return (
                ShapePrior("cup_upright", "cyl_up", ((2, r0), (3, r1), (4, h))),
                ShapePrior("cup_inverted", "cyl_up", ((2, r1), (3, r0), (4, h))),
                ShapePrior("cup_lying", "cyl_lying", ((3, axis), (4, r0), (5, r1))),
            )
        case "vinyl":
            return (ShapePrior("vinyl_height", "mound", ((5, context.height_cm),)),)
        case _:
            return ()


def fit_mask_geometry(
    fitter: ObliqueShapeFitter, silhouette: np.ndarray, inputs: tuple[FitContext, ShapeVisibility],
) -> ShapeFit | None:
    """원형 맞춤 공통 경로. 팔·시야 경계는 배경으로 간주하지 않는다."""
    context, visibility = inputs
    # 비닐은 보여야 할 최고점이 투명하거나 투영용 YOLO 마스크에 빠질 수 있다.
    if context.material == "vinyl":
        return fitter.fit(silhouette, material=context.material, families=("mound",),
                          ignore_z0=visibility.other_silhouettes, outside_fn=visibility.outside,
                          priors=shape_priors(context))
    fit = fitter.fit(silhouette, material=context.material, ignore_z0=visibility.other_silhouettes,
                     outside_fn=visibility.outside, priors=shape_priors(context))
    # 2026-12-11 실기: 입구가 팔·카메라 쪽을 보게 누운 요플레가 끝면만 보여 정사각 발자국(6.58×6.58)이 되었고,
    # 3D 맞춤은 뒤집힌 컵(cyl_up)을 골라 YOLO(lying)와 어긋나 모든 전략이 꺼졌다. YOLO가 누운 컵이라 하면
    # 누운 원통만으로 다시 맞추고, IoU 손실이 설정값 이하이면 그 결과를 쓴다(방향은 기존 테이퍼·빨간 원 규칙).
    loss = float(fitter.cfg.height_policy.get("yolo_lying_refit_max_iou_loss", 0.0))
    if (
        fit is not None and loss > 0.0 and context.material == "plastic" and context.posture == "lying"
        and fit.family == "cyl_up" and context.yolo_posture in ("", "lying")
    ):
        # 2026-12-12 Task1 6물체 실기: YOLO는 뒤집힌 요플레(빨간 바닥 보임)인데 앞의 누운 팩에 가려 윤곽이 길어지자
        # 간이 자세가 '누움'이 되어 누운 원통만으로 재맞춤 → YOLO 판정을 덮어써 4분간 계획 불가 반복. YOLO가 세움·뒤집힘이면 재맞춤 금지.
        lying_priors = tuple(p for p in shape_priors(context) if p.family == "cyl_lying")
        refit = fitter.fit(silhouette, material=context.material, families=("cyl_lying",),
                           ignore_z0=visibility.other_silhouettes, outside_fn=visibility.outside, priors=lying_priors)
        if refit is not None and refit.iou >= fit.iou - loss:
            return refit
    return fit


def detected_height_posture(fit: ShapeFit, context: FitContext, cfg: ObliqueViewConfig) -> tuple[str, float]:
    """3D 모형과 높이 신뢰를 함께 해석한다. 알려진 비닐 높이는 하한으로 보존한다."""
    if context.material == "vinyl":
        posture = "flat_pouch" if context.posture == "flat_pouch" else "flat"
        return posture, max(context.height_cm, fit.height_cm)
    if fit.family == "mound" and fit.height_cm <= cfg.height_policy["flat_max_cm"]:
        return "flat", fit.height_cm
    return fit.posture, fit.height_cm


def stabilize_upright_dimensions(
    current: ShapeFit, recent: Sequence[ShapeFit], cfg: ObliqueViewConfig,
) -> ShapeFit:
    """모호한 정립 원통의 높이·반지름 중앙값으로 발자국을 다시 만들고 관측 불확실성은 보존한다."""
    if current.family != "cyl_up" or not current.ambiguous or len(recent) < 2:
        return current
    # 같은 테이퍼 범위를 만족하는 모형만 모은다. 반지름별 중앙값도 이 비율 한계 안에 있다.
    radii_height = tuple(round(median(values), 4) for values in zip(*(fit.params[2:] for fit in recent), strict=True))
    if radii_height == current.params[2:]:
        return current
    params = (*current.params[:2], *radii_height)
    height, diameter = radii_height[2], 2.0 * radii_height[0]
    foot = family_footprint(current.family, params)
    return replace(
        current,
        params=params,
        height_cm=round(height, 2),
        width_cm=round(diameter, 2),
        length_cm=round(diameter, 2),
        footprint_cm=tuple((round(float(x), 2), round(float(y), 2)) for x, y in foot),
        tall=height >= cfg.tall_ratio * max(diameter, 1e-3),
    )

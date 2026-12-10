"""재활용 대상과 부정 앵커를 분리하는 선택적 VLM 분류 경로."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Protocol

import numpy as np
from PIL import Image

from ...material_classifier import CropImage, LocalVLMClassifier, MaterialLabel, VLMResult, _to_rgb
from .vlm_visual_prompt import VisualInputs, VisualPromptBuilder

ID_BUCKETS: dict[str, MaterialLabel] = {
    "paper_sheet": "paper", "paper_carton": "paper", "cardboard": "paper",
    "plastic_bag": "vinyl", "foil_wrapper": "vinyl", "pet_bottle": "plastic",
    "plastic_cup": "plastic", "rigid_container": "plastic",
}
DESCRIPTIONS = {
    "paper_sheet": "loose waste paper or paper tissue (not a colored placement square)",
    "paper_carton": "paper beverage or milk carton",
    "cardboard": "discarded cardboard or folding paper box",
    "plastic_bag": "thin flexible plastic bag or clear film",
    "foil_wrapper": "flexible snack or food wrapper including metallized film",
    "pet_bottle": "rigid plastic beverage bottle, with or without cap",
    "plastic_cup": "disposable molded plastic cup or yogurt cup, upright or sideways",
    "rigid_container": "other rigid molded plastic waste container or packaging",
    "metal_tool": "hand tool or hardware: scissors, screwdriver, pliers, cutter, bolt",
    "stationery": "pen, marker, eraser or similar reusable stationery",
    "tape_or_cable": "tape roll, cable, cable tie or cord",
    "wood_ceramic_glass": "wood, ceramic or glass object",
    "electronics": "battery, electronic component or device",
    "empty_background": "no target object, bare mat or flat colored placement square",
}
OOD_BUCKETS = tuple(key for key in DESCRIPTIONS if key not in ID_BUCKETS)
TOKENS = tuple("ABCDEFGHIJKLMN")


class TokenScoringBackend(Protocol):
    def score_first_token(self, image: Image.Image, prompt: str, candidates: Sequence[str]) -> dict[str, float]: ...


class LatentEvidence(Protocol):
    @property
    def material(self) -> str: ...
    @property
    def mahalanobis(self) -> float: ...
    @property
    def is_ood(self) -> bool: ...
    @property
    def is_bg_fp(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class CascadeInputs:
    visual: VisualInputs
    yolo_material: str
    yolo_conf: float
    latent: LatentEvidence | None = None


@dataclass(frozen=True, slots=True)
class LogitMarginScore:
    top_id_label: str
    top_ood_label: str
    lse_margin: float
    top_margin: float
    verified_yn_margin: float | None = None


@dataclass(frozen=True, slots=True)
class LogitOODCalibrator:
    """고정 임계값과 별도 순열 표본으로 추정한 위치별 로그 사전확률을 적용한다."""

    tau_reject: float = -0.75
    tau_accept: float = 0.75
    yn_accept: float = 0.5
    prior_bias: Mapping[str, float] | None = None

    def with_id_calibration(self, margins: Sequence[float], *, reject_alpha: float,
                            accept_alpha: float) -> LogitOODCalibrator:
        """별도 ID 표본에서 교환가능성을 가정한 단측 순서통계량으로 경계를 설정한다."""
        if not 0 < reject_alpha < accept_alpha < 1 or not all(map(math.isfinite, margins)):
            raise ValueError("ID 보정 마진과 두 유의수준을 확인하세요.")
        ordered = sorted(margins)
        low, high = (math.floor((len(ordered) + 1) * alpha) for alpha in (reject_alpha, accept_alpha))
        if not 1 <= low < high <= len(ordered):
            raise ValueError("두 임계값을 추정할 만큼 ID 보정 표본이 충분하지 않습니다.")
        return replace(self, tau_reject=ordered[low - 1], tau_accept=ordered[high - 1])

    @staticmethod
    def estimate_prior(samples: Sequence[Mapping[str, float]]) -> dict[str, float]:
        if not samples:
            raise ValueError("선택지 편향 추정 표본이 없습니다.")
        normalized = np.asarray([[sample[token] for token in TOKENS] for sample in samples], dtype=float)
        normalized -= np.logaddexp.reduce(normalized, axis=1, keepdims=True)
        empirical = np.exp(np.logaddexp.reduce(normalized, axis=0) - np.log(len(samples)))
        # 적은 순열 표본에서 0에 가까운 위치 빈도가 시각적 근거를 압도하지 않도록 균등 사전과 혼합한다.
        log_prior = np.log(0.5 * empirical + 0.5 / len(TOKENS))
        log_prior -= log_prior.mean()
        return dict(zip(TOKENS, map(float, log_prior)))

    def evaluate(self, scores: Mapping[str, float], buckets: Sequence[str] = tuple(DESCRIPTIONS)) -> LogitMarginScore:
        bias = self.prior_bias or {}
        adjusted = {bucket: float(scores[token]) - float(bias.get(token, 0.0))
                    for token, bucket in zip(TOKENS, buckets, strict=True)}
        id_win = max(ID_BUCKETS, key=adjusted.__getitem__)
        ood_win = max(OOD_BUCKETS, key=adjusted.__getitem__)
        return LogitMarginScore(
            id_win, ood_win,
            float(np.logaddexp.reduce([adjusted[k] for k in ID_BUCKETS]) -
                  np.logaddexp.reduce([adjusted[k] for k in OOD_BUCKETS])),
            adjusted[id_win] - adjusted[ood_win],
        )


class HybridOODCascadeRouter(LocalVLMClassifier):
    """DINOv2/YOLO 합의로 호출을 줄이며, OOD는 파지 대상에서만 제외한다."""

    judge_id: str = "open_world_logit"
    supports_wrist_views: bool = False
    supports_token_scores: bool = False

    def __init__(self, backend: TokenScoringBackend, *, calibrator: LogitOODCalibrator | None = None,
                 maha_hard_ood: float | None = None, override_margin: float = 3.0) -> None:
        self.backend = backend
        self.calibrator = calibrator or LogitOODCalibrator()
        self.builder = VisualPromptBuilder()
        self.maha_hard_ood = maha_hard_ood
        self.override_margin = override_margin

    def load(self) -> None:
        load = getattr(self.backend, "load", None)
        if callable(load):
            load()

    def close(self) -> None:
        close = getattr(self.backend, "close", None)
        if callable(close):
            close()

    def set_deadline(self, deadline: float | None) -> None:
        setter = getattr(self.backend, "set_deadline", None)
        if callable(setter):
            setter(deadline)

    @staticmethod
    def prompt(context: str, buckets: Sequence[str] = tuple(DESCRIPTIONS)) -> str:
        options = "\n".join(f"{token}. {DESCRIPTIONS[bucket]}" for token, bucket in zip(TOKENS, buckets, strict=True))
        return (f"{context}\nClassify only the indicated item by object type, not surrounding objects. "
                f"Choose the closest category; tools and empty placement squares are not waste.\n{options}\n"
                "Answer with exactly one option letter, without punctuation.")

    def score(self, visual: VisualInputs, buckets: Sequence[str] = tuple(DESCRIPTIONS)) -> dict[str, float]:
        image, context = self.builder.build(visual)
        return self.backend.score_first_token(image, self.prompt(context, buckets), TOKENS)

    def classify(self, crop_bgr: CropImage, *, scene_bgr: np.ndarray | None = None,
                 bbox_px: tuple[int, int, int, int] | None = None, mask_in_crop: np.ndarray | None = None,
                 dimensions_cm: tuple[float, float, float] | None = None, hint: str = "") -> VLMResult:
        visual = VisualInputs(crop_bgr, scene_bgr, bbox_px, mask_in_crop, dimensions_cm)
        return self.classify_visual(visual, hint=hint)[0]

    def classify_crop(self, image_bgr: CropImage, hint: str = "") -> VLMResult:
        return self.classify_visual(VisualInputs(image_bgr), hint=hint)[0]

    def classify_visual(self, visual: VisualInputs, *, hint: str = "", yolo_material: str = "other",
                        yolo_conf: float = 0.0, latent: LatentEvidence | None = None,
                        conf_threshold: float = 0.55) -> tuple[VLMResult, LogitMarginScore | None]:
        start = perf_counter()
        dims = visual.dimensions_cm
        if (latent is not None and latent.is_bg_fp) or (
            dims is not None and all(math.isfinite(x) and x > 0 for x in dims)
            and max(dims[:2]) < 2.2 and dims[2] < 0.7
        ):
            return VLMResult("other", None, None, (perf_counter() - start) * 1000,
                             "local_vlm", reason="cascade_background"), None
        if (latent is not None and not latent.is_ood and yolo_conf >= conf_threshold
                and yolo_material == latent.material and yolo_material in ("paper", "vinyl", "plastic")):
            return VLMResult(yolo_material, None, yolo_conf, (perf_counter() - start) * 1000,
                             "yolo_v10", reason="cascade_agreement"), None

        image, context = self.builder.build(visual)
        scores = self.backend.score_first_token(image, self.prompt(f"{context} {hint}"), TOKENS)
        score = self.calibrator.evaluate(scores)
        c = self.calibrator
        hard = (latent is not None and self.maha_hard_ood is not None
                and latent.mahalanobis < self.maha_hard_ood)
        label: MaterialLabel = "other"
        reason = "negative_anchor"
        weak_negative = (c.tau_reject <= score.lse_margin < c.tau_accept and
                         0 >= score.top_margin >= -abs(c.yn_accept))
        if score.lse_margin >= c.tau_reject and (score.top_margin > 0 or weak_negative):
            if hard and score.lse_margin < self.override_margin:
                reason = "mahalanobis_veto"
            elif score.lse_margin < c.tau_accept or hard:
                yn = self.backend.score_first_token(
                    _to_rgb(visual.crop_bgr),
                    f"Is this object {DESCRIPTIONS[score.top_id_label]}, rather than "
                    f"{DESCRIPTIONS[score.top_ood_label]}? Answer only Yes or No.",
                    ("Yes", "No"),
                )
                score = replace(score, verified_yn_margin=yn["Yes"] - yn["No"])
                reason = "contrastive_reject"
                if score.verified_yn_margin >= c.yn_accept:
                    label, reason = ID_BUCKETS[score.top_id_label], "contrastive_accept"
            else:
                label, reason = ID_BUCKETS[score.top_id_label], "logit_accept"
        winner = score.top_ood_label if label == "other" and score.top_margin <= 0 else score.top_id_label
        return VLMResult(label, None, None, (perf_counter() - start) * 1000, "local_vlm",
                         object_name=winner, reason=reason), score

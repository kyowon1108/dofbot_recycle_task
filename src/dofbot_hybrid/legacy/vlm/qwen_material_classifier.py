"""Qwen2.5-VL 단일 크롭 추론. Mac Python 3.12, MPS FP16, 지연 ms."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Final, Literal

import cv2
import numpy as np

from ...material_classifier import (
    MATERIAL_LABEL_PROMPT, CropImage, LocalVLMClassifier, MaterialLabel, VLMResult, _parse_label, _to_rgb,
)

if TYPE_CHECKING:
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

MATERIAL_PROMPT: Final = (
    "Classify the main object by its material. Distinguish a shape-holding plastic object "
    "(rigid walls, molded rim or container shape) from thin flexible plastic film "
    "(a bag or wrapper that folds and wrinkles). Transparency or shine alone does not "
    "mean film. Use paper for a paper sheet or crumpled paper. "
    "If the material is different or cannot be determined, use other. "
    "Reply with exactly one label: rigid plastic, thin plastic film, paper, or other."
)
SHAPE_PROMPT: Final = (
    "Pick the description that best matches the main object, ignoring its color and background. "
    "A: Opaque paper sheet or crumpled wad with sharp creases. "
    "B: Limp translucent bag or wrapper with a knot or loose folds, and no fixed walls. "
    "C: Rigid molded plastic cup or bottle, with a fixed rim/base and shape-holding walls. "
    "D: Something else or unclear. A printed sleeve does not change the object. "
    "Answer only A, B, C, or D."
)
SHAPE_LABELS: Final[dict[str, MaterialLabel]] = {"A": "paper", "B": "vinyl", "C": "plastic", "D": "other"}
OPEN_WORLD_JSON_PROMPT: Final = (
    "Inspect the centered target object (ignore background padding or mat). "
    "First identify `object_noun`, then classify `material` into EXACTLY ONE of: "
    "`rigid_plastic`, `thin_plastic_film`, `paper`, or `other`. "
    "Rules: "
    "(1) `paper`: white/brown paper sheet, crumpled paper, cardboard box, paper milk/juice carton, paper cup. "
    "(2) `thin_plastic_film`: flexible plastic bag (with or without knot), snack/ramen wrapper, thin foil-lined film, bubble wrap (flexible folds, NOT molded container). "
    "(3) `rigid_plastic`: shape-holding molded plastic container, yogurt cup, yakult bottle, PET bottle, rigid tray/lid (transparency/shine alone does NOT mean film). "
    "(4) `other`: NON-RECYCLABLE or non-matching objects — metal hardware, screwdriver, scissors, wrench, pliers, knife, marker pen, adhesive tape roll, rubber/wood/glass/ceramic/electronics, or an empty colored sheet with no 3D object on it. "
    'Reply ONLY with compact JSON: {"object_noun": "...", "material": "rigid_plastic|thin_plastic_film|paper|other"}'
)
TWO_VIEW_JSON_PROMPT: Final = (
    "LEFT = TOP-DOWN view, RIGHT = WRIST CLOSE-UP low-angle view. "
    "Both panels show the same target. " + OPEN_WORLD_JSON_PROMPT
)


def make_wrist_two_panel_crop(top_crop_bgr: np.ndarray, wrist_crop_bgr: np.ndarray) -> np.ndarray:
    """같은 크기의 두 칸에 종횡비와 대상의 중앙 정렬을 유지한다."""
    height, width = wrist_crop_bgr.shape[:2]
    panels = []
    for crop in (top_crop_bgr, wrist_crop_bgr):
        h, w = crop.shape[:2]
        scale = min(height / h, width / w)
        fitted = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))))
        dy, dx = height - fitted.shape[0], width - fitted.shape[1]
        panels.append(cv2.copyMakeBorder(fitted, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2,
                                         cv2.BORDER_CONSTANT, value=(114, 114, 114)))
    gap = np.full((height, 4, 3), 114, dtype=np.uint8)
    return np.concatenate((panels[0], gap, panels[1]), axis=1)


def make_two_panel_crop(
    crop_bgr: np.ndarray,
    mask_in_crop: np.ndarray | None = None,
    *,
    pad_val: int = 114,
) -> np.ndarray:
    """[전경 마스킹(114) 크롭 | 원본+녹색 윤곽선 크롭] 2-패널 이미지를 만들어 배경 오인을 줄인다."""
    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("빈 크롭 이미지입니다.")
    if mask_in_crop is None:
        return crop_bgr
    fg = (np.asarray(mask_in_crop) > 0).astype(np.uint8)
    if fg.shape[:2] != crop_bgr.shape[:2] or int(fg.sum()) < 4:
        return crop_bgr
    fg_d = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    masked = np.full_like(crop_bgr, int(pad_val))
    masked[fg_d > 0] = crop_bgr[fg_d > 0]
    ctx = crop_bgr.copy()
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(ctx, contours, -1, (0, 220, 0), 2)
    sep = np.full((crop_bgr.shape[0], 4, 3), int(pad_val), dtype=np.uint8)
    return np.concatenate([masked, sep, ctx], axis=1)


def _decode_json_material(raw: str) -> MaterialLabel | None:
    """ANTS/NegRefine JSON 응답에서 `material` 키를 추출해 정규 라벨로 변환한다."""
    text = raw.strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        m2 = re.search(r'"material"\s*:\s*"([^"]+)"', text, flags=re.IGNORECASE)
        if not m2:
            return None
        return _parse_label(m2.group(1))
    if not isinstance(obj, dict):
        return None
    val = str(obj.get("material", "")).strip().lower().replace("_", " ")
    return _parse_label(val)


@dataclass(frozen=True, slots=True)
class QwenProfile:
    """질문과 출력 계약. min_pixels는 모델 전처리 단계의 최소 면적이다."""

    prompt: str = MATERIAL_LABEL_PROMPT
    answer_format: Literal["material", "shape", "json"] = "material"
    min_pixels: int | None = None
    verify_film: bool = False


DEFAULT_QWEN_PROFILE: Final = QwenProfile(verify_film=True)


def _shape_label(raw: str) -> MaterialLabel | None:
    return SHAPE_LABELS.get(raw.strip().upper().removesuffix("."))


class TwoStageMaterialClassifier(LocalVLMClassifier):
    """재질 질문 1회 + (비닐이면) 형태 재확인 1회. 생성 백엔드(`load`, `_generate`)는 하위 클래스가 정한다.

    Qwen2.5-VL-3B(MPS, 같은 프로세스)와 Qwen3-VL(MLX, 별도 작업자 프로세스)이 같은 판정 규칙을 공유한다.
    """

    judge_id: str = "two_stage_vlm"
    supports_wrist_views: bool = True
    supports_token_scores: bool = False

    def __init__(self, *, profile: QwenProfile = DEFAULT_QWEN_PROFILE) -> None:
        super().__init__()
        self.profile = profile

    def load(self) -> None:
        raise NotImplementedError

    def _generate(self, image: Image.Image, prompt: str) -> str:
        raise NotImplementedError

    def generate_text(self, image: Image.Image, prompt: str) -> str:
        """단일 이미지·프롬프트에 대한 원시 텍스트를 생성한다(하위 클래스 `_generate` 위임)."""
        return self._generate(image, prompt)

    def classify_crop(self, image_bgr: CropImage, hint: str = "") -> VLMResult:
        """비닐 판정은 형태로 한 번 더 확인하며, 양자 구분에 실패하면 보류한다."""
        return self._classify(image_bgr, hint, self.profile)

    def classify_wrist_views(self, image_bgr: np.ndarray, hint: str = "") -> VLMResult:
        """이번 호출만 2시점 JSON으로 판정하며 공유 프로필은 바꾸지 않는다."""
        profile = replace(self.profile, prompt=TWO_VIEW_JSON_PROMPT, answer_format="json", verify_film=False)
        return self._classify(image_bgr, hint, profile)

    def _classify(self, image_bgr: CropImage, hint: str, profile: QwenProfile) -> VLMResult:
        self.load()
        start = perf_counter()
        image = _to_rgb(image_bgr)
        first = self._generate(image, self._with_context(profile.prompt, hint))
        if profile.answer_format == "shape":
            label = _shape_label(first)
        else:
            label = _decode_json_material(first) or self._decode_label(first)
        result = VLMResult(label or "other", first, None, (perf_counter() - start) * 1000, "local_vlm")
        if not profile.verify_film or label != "vinyl":
            return result

        verification = self._generate(image, self._with_context(SHAPE_PROMPT, hint))
        confirmed = _shape_label(verification)
        return replace(
            result,
            label=confirmed if confirmed in ("vinyl", "plastic") else "other",
            verification_response=verification,
            latency_ms=(perf_counter() - start) * 1000,
        )

    @staticmethod
    def _with_context(prompt: str, hint: str) -> str:
        return f"Context: {hint}\n{prompt}" if hint else prompt


class QwenMaterialClassifier(TwoStageMaterialClassifier):
    """프로젝트에 준비된 safetensors만 사용한다. 모델·장치 오류는 호출자에게 전파한다."""

    judge_id: str = "qwen25_3b"
    supports_wrist_views: bool = True
    supports_token_scores: bool = False

    def __init__(self, model_path: Path, *, profile: QwenProfile = DEFAULT_QWEN_PROFILE) -> None:
        super().__init__(profile=profile)
        self.model_path = model_path
        self._backend: tuple[Qwen2_5_VLProcessor, Qwen2_5_VLForConditionalGeneration] | None = None

    def load(self) -> None:
        """프로세스 공유 캐시에서 단일 Qwen 백엔드를 로드해 중복 적재(15GB)를 막는다."""
        if self._backend is not None:
            return
        from .qwen_state_judge import _load_qwen_backend

        self._backend = _load_qwen_backend(self.model_path)

    def _generate(self, image: Image.Image, prompt: str) -> str:
        """판정 근거가 되는 실제 생성 응답만 반환한다."""
        import torch

        if self._backend is None:
            raise RuntimeError("Qwen 가중치가 로드되지 않았습니다.")
        processor, model = self._backend
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt},
        ]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(images=[image], text=[text], return_tensors="pt").to("mps", model.dtype)
        max_tokens = 64 if prompt.endswith(TWO_VIEW_JSON_PROMPT) else 8
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=max_tokens)
            tokens = generated[0, inputs["input_ids"].shape[1]:]
            raw = processor.tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
            torch.mps.synchronize()
        return raw

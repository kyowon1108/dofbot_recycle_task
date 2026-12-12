"""Qwen2.5-VL-3B-Instruct 기반 단일 크롭 의미 상태 판정기 (Mac Python 3.12, MPS FP16).

YOLO 세그멘테이션 크롭이 실제 3D 파지 대상(야쿠르트병·요플레 컵 자세 3종·종이·비닐)인지
아니면 빈 5×5cm 색종이·투명 테이프 반사광(`background_sheet`) 오탐인지를 단일 선택지(`A`~`G`)로
결정론적(`do_sample=False`, `max_new_tokens=8`) 판별한다.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final, Literal, Optional, Tuple

from ...config import MODELS_DIR
from ...material_classifier import CropImage, MaterialLabel, _to_rgb

if TYPE_CHECKING:
    from PIL import Image
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

    from .qwen_material_classifier import QwenMaterialClassifier
    from ...vision_bridge import DetectedObject

type ChoiceLetter = Literal["A", "B", "C", "D", "E", "F", "G"]
type SemanticState = Literal[
    "yakult_bottle",
    "cup_upright",
    "cup_inverted",
    "cup_lying",
    "paper_wad",
    "vinyl_bag",
    "background_sheet",
    "unknown",
]

# 로컬 Qwen2.5-VL-3B-Instruct 가중치 기본 경로(오프라인 safetensors 전용, ~7.51GB)
DEFAULT_MODEL_DIR: Final[Path] = MODELS_DIR / "qwen2.5-vl-3b-instruct"
# 전처리 최소 픽셀 면적(px² = 224×224): 소형 크롭(~100px)의 컵 입구·테이프 광택 해상도 유지용
DEFAULT_MIN_PIXELS: Final[int] = 50176
# 단일 알파벳 선택지(A~G) 결정론적 생성 최대 토큰 수(개)
DEFAULT_MAX_NEW_TOKENS: Final[int] = 8
# 정립/뒤집힌 컵 기하 일관성 확인용 최소 폭(cm) 및 등방성 세장비 상한(무차원)
MIN_CUP_UPRIGHT_WIDTH_CM: Final[float] = 5.5
MIN_CUP_INVERTED_WIDTH_CM: Final[float] = 4.5
MAX_ISOTROPIC_CUP_ASPECT: Final[float] = 1.25

# 선택지 알파벳 -> 의미론적 물체 상태 매핑
STATE_CHOICES: Final[dict[ChoiceLetter, SemanticState]] = {
    "A": "yakult_bottle",
    "B": "cup_upright",
    "C": "cup_inverted",
    "D": "cup_lying",
    "E": "paper_wad",
    "F": "vinyl_bag",
    "G": "background_sheet",
}

# 의미론적 상태 -> 로봇 제어용 4종 재질 라벨 매핑
STATE_TO_MATERIAL: Final[dict[SemanticState, MaterialLabel]] = {
    "yakult_bottle": "plastic",
    "cup_upright": "plastic",
    "cup_inverted": "plastic",
    "cup_lying": "plastic",
    "paper_wad": "paper",
    "vinyl_bag": "vinyl",
    "background_sheet": "other",
    "unknown": "other",
}

# 의미론적 상태 -> DetectedObject.posture 규약 매핑
STATE_TO_POSTURE: Final[dict[SemanticState, str]] = {
    "yakult_bottle": "unknown",
    "cup_upright": "upright",
    "cup_inverted": "inverted",
    "cup_lying": "lying",
    "paper_wad": "mound",
    "vinyl_bag": "flat",
    "background_sheet": "background",
    "unknown": "unknown",
}

# 39개 실기 크롭 벤치마크 최고 정확도(71.8%, 729.3ms)를 기록한 단일 선택지 프롬프트
STATE_JUDGE_PROMPT: Final[str] = (
    "Classify the object in this overhead robot-table crop into ONE letter:\n"
    "A = yakult_bottle: white cylindrical tube/bottle with green or blue printed text/logo.\n"
    "B = cup_upright: square-rimmed white cup viewed from straight above looking INTO its deep dark/blue hollow round cavity.\n"
    "C = cup_inverted: upside-down white cup viewed from straight above showing its solid bright flat round bottom disc on a square base.\n"
    "D = cup_lying: white cup lying on its side horizontally or diagonally (smooth white side wall and angled square edge, NO green text).\n"
    "E = paper_wad: 3D crumpled white paper ball with rough folds.\n"
    "F = vinyl_bag: thin translucent wrinkled plastic bag or film.\n"
    "G = background_sheet: flat orange, yellow, green, or blue square sticker with clear tape reflection on black mat (no 3D item).\n"
    "Answer ONLY one capital letter (A, B, C, D, E, F, or G)."
)

_BACKEND_LOCK = threading.Lock()
_SHARED_BACKENDS: dict[Path, Tuple[Any, Any]] = {}
_SINGLETON_JUDGES: dict[Tuple[Path, Optional[int]], "QwenStateJudge"] = {}


@dataclass(frozen=True, slots=True)
class StateJudgeResult:
    """단일 크롭 의미 상태 판정 결과."""

    state: SemanticState
    letter: Optional[ChoiceLetter]
    is_background: bool
    material_hint: MaterialLabel
    posture_hint: str
    raw_response: str
    latency_ms: float
    source: Literal["local_vlm"] = "local_vlm"
    confidence: Optional[float] = None


def parse_choice_letter(raw: str) -> Optional[ChoiceLetter]:
    """원시 VLM 응답에서 단일 선택지 문자(`A`~`G`)만 엄격하게 추출한다."""
    cleaned = raw.strip().upper().rstrip(".")
    if len(cleaned) == 2 and cleaned[1] == ")":
        cleaned = cleaned[0]
    if cleaned in STATE_CHOICES:
        return cleaned  # type: ignore[return-value]
    return None


def build_state_prompt(hint: str = "") -> str:
    """선택적 컨텍스트 힌트(`near_sheet=...` 등)를 결합한 단일 선택지 프롬프트를 생성한다."""
    if hint.strip():
        return f"Context: {hint.strip()}\n{STATE_JUDGE_PROMPT}"
    return STATE_JUDGE_PROMPT


def _load_qwen_backend(model_path: Path) -> Tuple["Qwen2_5_VLProcessor", "Qwen2_5_VLForConditionalGeneration"]:
    """로컬 safetensors Qwen2.5-VL-3B 백엔드를 프로세스 내 캐시에서 반환하거나 MPS FP16으로 로드한다."""
    resolved = model_path.resolve()
    with _BACKEND_LOCK:
        cached = _SHARED_BACKENDS.get(resolved)
        if cached is not None:
            return cached
        if not resolved.is_dir():
            raise FileNotFoundError(f"Qwen 로컬 모델 디렉터리 없음: {resolved}")

        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

        if not torch.backends.mps.is_available():
            raise RuntimeError("Qwen 상태 판정기 실행에 MPS가 필요합니다.")

        processor = Qwen2_5_VLProcessor.from_pretrained(resolved, local_files_only=True)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            resolved,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float16,
            attn_implementation="eager",
        ).to("mps").eval()
        backend = (processor, model)
        _SHARED_BACKENDS[resolved] = backend
        return backend


class QwenStateJudge:
    """Qwen2.5-VL-3B-Instruct 기반 단일 크롭 의미 상태·배경 오탐 판정기."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_DIR,
        *,
        predict_fn: Optional[Callable[[Image.Image, str], str]] = None,
        backend: Optional[Tuple[Any, Any]] = None,
        classifier: Optional["QwenMaterialClassifier"] = None,
        min_pixels: Optional[int] = DEFAULT_MIN_PIXELS,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        """판정기를 초기화한다. 테스트용 `predict_fn` 또는 기존 `QwenMaterialClassifier` 공유를 지원한다."""
        self.model_path = Path(model_path)
        self._predict_fn = predict_fn
        self._backend: Optional[Tuple[Any, Any]] = backend
        self._classifier = classifier
        self.min_pixels = min_pixels
        self.max_new_tokens = int(max_new_tokens)
        self._infer_lock = threading.Lock()

    def load(self) -> None:
        """모델 가중치를 지연 로드하거나 연결된 `QwenMaterialClassifier`의 백엔드를 공유한다."""
        if self._predict_fn is not None or self._backend is not None:
            return
        if self._classifier is not None:
            if getattr(self._classifier, "_backend", None) is None:
                self._classifier.load()
            if self._classifier._backend is not None:
                self._backend = self._classifier._backend
                _SHARED_BACKENDS[self._classifier.model_path.resolve()] = self._backend
                return
        self._backend = _load_qwen_backend(self.model_path)

    def share_backend_with(self, classifier: "QwenMaterialClassifier") -> None:
        """이미 로드된 백엔드를 `QwenMaterialClassifier`에 연결해 중복 로드를 방지한다."""
        if self._backend is None and getattr(classifier, "_backend", None) is not None:
            self._backend = classifier._backend
            return
        self.load()
        if self._backend is not None and getattr(classifier, "_backend", None) is None:
            classifier._backend = self._backend

    def _generate(self, image: "Image.Image", prompt: str) -> str:
        """단일 RGB 이미지와 프롬프트로 결정론적 토큰 응답 문자열을 생성한다."""
        if self._predict_fn is not None:
            return self._predict_fn(image, prompt)

        self.load()
        if self._backend is None:
            raise RuntimeError("Qwen 상태 판정기 백엔드가 로드되지 않았습니다.")

        import torch

        processor, model = self._backend
        img_proc = getattr(processor, "image_processor", None)
        size_cfg = getattr(img_proc, "size", None)
        prev_shortest: Optional[int] = None
        changed_size = False
        with self._infer_lock:
            # transformers SizeDict는 dict/MutableMapping을 상속하지 않으므로 __setitem__ 인터페이스로 확인한다.
            if (
                self.min_pixels is not None
                and size_cfg is not None
                and hasattr(size_cfg, "__setitem__")
                and "shortest_edge" in size_cfg
            ):
                prev_shortest = size_cfg["shortest_edge"]
                if prev_shortest != self.min_pixels:
                    size_cfg["shortest_edge"] = self.min_pixels
                    changed_size = True

            try:
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                inputs = processor(images=[image], text=[text], return_tensors="pt").to("mps", model.dtype)
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=self.max_new_tokens,
                    )
                    tokens = generated[0, inputs["input_ids"].shape[1]:]
                    raw = processor.tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
                    torch.mps.synchronize()
                return raw
            finally:
                if changed_size and size_cfg is not None and prev_shortest is not None:
                    size_cfg["shortest_edge"] = prev_shortest

    def judge_crop(self, image_bgr: CropImage, hint: str = "") -> StateJudgeResult:
        """BGR 배열 또는 PIL 이미지 크롭의 의미 상태(`A`~`G`)와 배경 오탐 여부를 판정한다."""
        start = perf_counter()
        rgb = _to_rgb(image_bgr)
        prompt = build_state_prompt(hint)
        raw = self._generate(rgb, prompt)
        letter = parse_choice_letter(raw)
        state: SemanticState = STATE_CHOICES[letter] if letter is not None else "unknown"
        latency_ms = (perf_counter() - start) * 1000.0
        return StateJudgeResult(
            state=state,
            letter=letter,
            is_background=(state == "background_sheet"),
            material_hint=STATE_TO_MATERIAL[state],
            posture_hint=STATE_TO_POSTURE[state],
            raw_response=raw,
            latency_ms=latency_ms,
        )


def get_state_judge(
    model_path: Path = DEFAULT_MODEL_DIR,
    *,
    classifier: Optional["QwenMaterialClassifier"] = None,
    backend: Optional[Tuple[Any, Any]] = None,
    min_pixels: Optional[int] = DEFAULT_MIN_PIXELS,
) -> QwenStateJudge:
    """동일 모델 경로·해상도 설정에 대해 재사용 가능한 `QwenStateJudge` 싱글턴을 반환한다."""
    resolved = Path(model_path).resolve()
    key = (resolved, min_pixels)
    with _BACKEND_LOCK:
        judge = _SINGLETON_JUDGES.get(key)
        if judge is None:
            judge = QwenStateJudge(
                resolved,
                backend=backend,
                classifier=classifier,
                min_pixels=min_pixels,
            )
            _SINGLETON_JUDGES[key] = judge
        elif classifier is not None and judge._classifier is None:
            judge._classifier = classifier
        return judge


def reset_state_judge_cache() -> None:
    """테스트 격리를 위해 싱글턴 판정기 및 공유 백엔드 캐시를 비운다."""
    with _BACKEND_LOCK:
        _SINGLETON_JUDGES.clear()
        _SHARED_BACKENDS.clear()


def apply_state_to_object(obj: "DetectedObject", judgment: StateJudgeResult) -> Optional["DetectedObject"]:
    """판정 결과를 `DetectedObject`에 보수적으로 반영한다.

    - `background_sheet` 판정 시 `None`을 반환해 오탐 제거를 알린다.
    - `cup_upright`/`cup_inverted`는 기하(폭·세장비)가 등방성 컵 조건을 만족할 때만 자세를 보정해
      소형 3B 모델의 `B`(정립 컵) 편향이 세장한 야쿠르트나 누운 컵을 덮어쓰지 않도록 보호한다.
    """
    if judgment.is_background:
        return None
    if judgment.state == "unknown":
        return obj

    narrow = min(float(obj.width_cm), float(obj.length_cm))
    major = max(float(obj.width_cm), float(obj.length_cm))
    aspect = major / max(narrow, 0.1)

    if judgment.state == "paper_wad":
        return replace(obj, material="paper", posture="mound")
    if judgment.state == "vinyl_bag":
        return replace(obj, material="vinyl", posture="flat")
    if judgment.state == "yakult_bottle":
        return replace(obj, material="plastic")
    if judgment.state == "cup_upright":
        if narrow >= MIN_CUP_UPRIGHT_WIDTH_CM and aspect <= MAX_ISOTROPIC_CUP_ASPECT:
            return replace(obj, material="plastic", posture="upright")
        return obj
    if judgment.state == "cup_inverted":
        if narrow >= MIN_CUP_INVERTED_WIDTH_CM and aspect <= MAX_ISOTROPIC_CUP_ASPECT:
            return replace(obj, material="plastic", posture="inverted")
        return obj
    if judgment.state == "cup_lying":
        if str(obj.material).lower().strip() == "plastic":
            return replace(obj, posture="lying")
        return obj
    return obj

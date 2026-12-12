"""물체 카드 재질 판정: 크롭 → 물체 이름 객관식(글자 하나) → 고정 표로 재질 매핑.

실행 환경: Mac Python 3.12 (Qwen2.5-VL-3B, MPS FP16). 지연 단위는 ms.
3B VLM에 재질이나 자세를 직접 묻지 않고, 물체 이름만 고르게 한 뒤 `configs/object_card.json`의
표로 재질을 정한다(코팅 종이팩·은박 과자봉지의 재질 혼동 방지). 선택지·재질 표는 코드에 두지 않는다.
결합 정책: legacy=기존 판정기만, card=물체 카드만, consensus=둘 다 묻고 불일치면 other 보류.
생성 백엔드(`configs/vision.json`의 `vlm_backend`): qwen25_3b=같은 프로세스 MPS 3B, qwen3_mlx_8b=MLX 작업자 8B.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase
from time import perf_counter
from typing import Any, Final, Literal, get_args

from .config import load_json_config
from .material_classifier import CropImage, LocalVLMClassifier, MaterialJudge, MaterialLabel, VLMResult, _to_rgb
from .qwen_material_classifier import QwenMaterialClassifier, TwoStageMaterialClassifier

type VLMPolicy = Literal["legacy", "card", "consensus", "open_world_logit"]
VLM_POLICIES: Final[tuple[str, ...]] = get_args(VLMPolicy.__value__)
type VLMBackend = str
type MaterialJudgeFactory = Callable[[Path], MaterialJudge]
_MATERIALS: Final[tuple[str, ...]] = get_args(MaterialLabel.__value__)

# "B", "b.", "(B)", "B)" 처럼 글자 하나만 있는 응답
_BARE_LETTER: Final = re.compile(r"\(?([A-Za-z])\)?[.):]?")
# "B = paper carton..." 처럼 글자 뒤에 선택지 이름을 되풀이한 응답(최대 토큰에서 잘릴 수 있음)
_LETTER_WITH_NAME: Final = re.compile(r"\(?([A-Z])\)?\s*[=:.)\-]\s*(.+)", re.S)


@dataclass(frozen=True, slots=True)
class ObjectChoice:
    """객관식 선택지 하나. 글자는 config 순서대로 A부터 붙는다."""

    letter: str
    name: str
    description: str
    material: MaterialLabel


@dataclass(frozen=True, slots=True)
class ObjectCardConfig:
    """`configs/object_card.json`을 검증한 결과."""

    question: str
    answer_instruction: str
    choices: tuple[ObjectChoice, ...]
    cli_default_policy: VLMPolicy


def load_object_card_config(data: Mapping[str, Any] | None = None) -> ObjectCardConfig:
    """선택지와 재질 표를 읽고, 표에 없는 이름·잘못된 재질·쓰이지 않는 표 항목을 거부한다."""
    data = load_json_config("object_card.json") if data is None else data
    table: Mapping[str, str] = data["material_by_name"]
    raw_choices = list(data["choices"])
    if not 2 <= len(raw_choices) <= len(ascii_uppercase):
        raise ValueError(f"물체 카드 선택지는 2~26개여야 합니다: {len(raw_choices)}개")
    choices: list[ObjectChoice] = []
    for letter, item in zip(ascii_uppercase, raw_choices):
        name = str(item["name"]).strip()
        material = table.get(name)
        if material not in _MATERIALS:
            raise ValueError(f"재질 표에 없거나 허용되지 않은 재질: {name!r} -> {material!r}")
        choices.append(ObjectChoice(letter, name, str(item["description"]).strip(), material))  # type: ignore[arg-type]
    names = [choice.name for choice in choices]
    if len(set(name.lower() for name in names)) != len(names):
        raise ValueError(f"물체 카드 선택지 이름이 중복됩니다: {names}")
    unused = sorted(set(table) - set(names))
    if unused:
        raise ValueError(f"선택지에 없는 재질 표 항목: {unused}")
    policy = str(data["cli_default_policy"])
    if policy not in VLM_POLICIES:
        raise ValueError(f"알 수 없는 결합 정책: {policy!r} (가능: {list(VLM_POLICIES)})")
    return ObjectCardConfig(
        question=str(data["question"]).strip(),
        answer_instruction=str(data["answer_instruction"]).strip(),
        choices=tuple(choices),
        cli_default_policy=policy,  # type: ignore[arg-type]
    )


def build_object_card_prompt(config: ObjectCardConfig, hint: str = "") -> str:
    """질문, `글자 = 이름: 설명` 선택지 줄, 답변 지시를 이어 붙인다. 힌트는 기존 판정기와 같은 형식이다."""
    lines = [config.question]
    lines.extend(f"{choice.letter} = {choice.name}: {choice.description}" for choice in config.choices)
    lines.append(config.answer_instruction)
    prompt = "\n".join(lines)
    return f"Context: {hint}\n{prompt}" if hint else prompt


def parse_object_choice(raw: str, config: ObjectCardConfig) -> ObjectChoice | None:
    """글자 하나, 글자+같은 선택지 이름, 또는 선택지 이름 그대로만 받는다. 그 밖의 응답은 None(보류)."""
    text = raw.strip()
    by_letter = {choice.letter: choice for choice in config.choices}
    if match := _BARE_LETTER.fullmatch(text):
        return by_letter.get(match.group(1).upper())
    if match := _LETTER_WITH_NAME.fullmatch(text):
        choice = by_letter.get(match.group(1))
        if choice is not None and match.group(2).strip().lower().startswith(choice.name.lower()):
            return choice
        return None
    name = text.lower().removesuffix(".")
    return next((choice for choice in config.choices if choice.name.lower() == name), None)


class ObjectCardClassifier(LocalVLMClassifier):
    """물체 이름 객관식 판정기. 텍스트 생성 백엔드는 주입된 `qwen`과 공유한다.

    모델 로드 오류는 판정 전에 호출자에게 전파한다(실기 전 사전 로드로 확인).
    크롭별 생성 예외·파싱 실패·모르겠음은 숨기지 않고 `other` + `reason`으로 돌려준다.
    """

    judge_id: str = "object_card"
    supports_wrist_views: bool = False
    supports_token_scores: bool = False

    def __init__(self, qwen: MaterialJudge, *, config: ObjectCardConfig | None = None) -> None:
        super().__init__()
        self.qwen = qwen
        self.config = config or load_object_card_config()

    def load(self) -> None:
        load_fn = getattr(self.qwen, "load", None)
        if callable(load_fn):
            load_fn()

    def close(self) -> None:
        """별도 프로세스 백엔드(MLX 작업자)면 정리한다. 3B는 정리할 것이 없다."""
        getattr(self.qwen, "close", lambda: None)()

    def classify_crop(self, image_bgr: CropImage, hint: str = "") -> VLMResult:
        self.load()
        generate = getattr(self.qwen, "generate_text", None) or getattr(self.qwen, "_generate", None)
        if not callable(generate):
            raise TypeError("물체 카드 판정기 백엔드는 generate_text(image, prompt)를 제공해야 합니다.")
        start = perf_counter()
        try:
            raw = generate(_to_rgb(image_bgr), build_object_card_prompt(self.config, hint))
        except Exception as exc:
            return VLMResult("other", None, None, (perf_counter() - start) * 1000, "local_vlm",
                             reason=f"error:{type(exc).__name__}: {exc}")
        latency_ms = (perf_counter() - start) * 1000
        choice = parse_object_choice(raw, self.config)
        if choice is None:
            return VLMResult("other", raw, None, latency_ms, "local_vlm", reason="parse_failed")
        reason = f"choice_other:{choice.name}" if choice.material == "other" else None
        return VLMResult(choice.material, raw, None, latency_ms, "local_vlm",
                         object_name=choice.name, reason=reason)


class ConsensusClassifier(LocalVLMClassifier):
    """기존 판정기와 물체 카드를 모두 묻고, 둘이 같은 재질일 때만 채택한다. 불일치는 other 보류."""

    judge_id: str = "consensus"
    supports_wrist_views: bool = False
    supports_token_scores: bool = False

    def __init__(self, legacy: MaterialJudge, card: ObjectCardClassifier) -> None:
        super().__init__()
        self.legacy = legacy
        self.card = card

    def load(self) -> None:
        load_fn = getattr(self.legacy, "load", None)
        if callable(load_fn):
            load_fn()
        self.card.load()

    def close(self) -> None:
        getattr(self.legacy, "close", lambda: None)()

    def classify_crop(self, image_bgr: CropImage, hint: str = "") -> VLMResult:
        self.load()
        start = perf_counter()
        try:
            legacy = self.legacy.classify_crop(image_bgr, hint)
        except Exception as exc:
            legacy = VLMResult("other", None, None, (perf_counter() - start) * 1000, "local_vlm",
                               reason=f"error:{type(exc).__name__}: {exc}")
        card = self.card.classify_crop(image_bgr, hint)
        if legacy.label == card.label:
            label, reason = legacy.label, ("agree" if legacy.label != "other" else "both_other")
        else:
            label, reason = "other", f"disagree:legacy={legacy.label},card={card.label}"
        return VLMResult(label, card.raw_response, None, (perf_counter() - start) * 1000, "local_vlm",
                         object_name=card.object_name, reason=reason, parts=(legacy, card))


def _build_qwen25_3b(model_path: Path) -> QwenMaterialClassifier:
    return QwenMaterialClassifier(model_path)


def _build_qwen3_mlx_8b(_model_path: Path) -> TwoStageMaterialClassifier:
    from .qwen3_mlx_classifier import Qwen3MLXClassifier

    return Qwen3MLXClassifier.from_config()


MATERIAL_JUDGE_FACTORIES: dict[str, MaterialJudgeFactory] = {
    "qwen25_3b": _build_qwen25_3b,
    "qwen3_mlx_8b": _build_qwen3_mlx_8b,
}
VLM_BACKENDS: Final[tuple[str, ...]] = tuple(MATERIAL_JUDGE_FACTORIES)


def register_material_judge(name: str, factory: MaterialJudgeFactory) -> None:
    """재질 판정기 백엔드 팩토리를 등록한다(같은 이름이면 교체).

    `factory(model_path: Path) -> MaterialJudge` 형태로 호출된다.
    """
    key = name.strip()
    if not key:
        raise ValueError("재질 판정기 백엔드 이름은 비어 있을 수 없습니다.")
    if not callable(factory):
        raise TypeError(f"재질 판정기 팩토리는 호출 가능해야 합니다: {factory!r}")
    MATERIAL_JUDGE_FACTORIES[key] = factory


def _build_siglip2_cascade(model_path: Path, *, model: str | None = None) -> MaterialJudge:
    from .siglip2_judge import build_siglip2_material_judge

    return build_siglip2_material_judge(model_path, model=model)


register_material_judge("siglip2_cascade", _build_siglip2_cascade)


def build_base_classifier(
    model_path: Path,
    backend: str | None = None,
    *,
    clip_model: str | None = None,
) -> MaterialJudge:
    """생성 백엔드를 만든다. 미지정이면 `configs/vision.json`의 `vlm_backend`. 가중치·작업자는 아직 띄우지 않는다.

    `model_path`는 qwen25_3b의 safetensors 폴더다. qwen3_mlx_8b는 `qwen3_mlx` 설정의 폴더·파이썬을 쓴다.
    """
    if backend is None:
        backend = str(load_json_config("vision.json").get("vlm_backend", "siglip2_cascade"))
    if backend == "siglip2_cascade" and clip_model is not None:
        return _build_siglip2_cascade(model_path, model=clip_model)
    factory = MATERIAL_JUDGE_FACTORIES.get(backend)
    if factory is None:
        raise ValueError(f"알 수 없는 VLM 백엔드: {backend!r} (가능: {list(MATERIAL_JUDGE_FACTORIES)})")
    return factory(model_path)


def build_vlm_classifier(
    policy: str,
    model_path: Path,
    *,
    qwen: MaterialJudge | None = None,
    config: ObjectCardConfig | None = None,
    backend: str | None = None,
    clip_model: str | None = None,
) -> MaterialJudge:
    """정책별 판정기를 만든다. 모든 정책이 같은 생성 백엔드 인스턴스(모델 1개)를 쓴다. 아직 로드하지 않는다.

    `qwen`을 주지 않으면 `backend`(미지정 시 vision.json `vlm_backend`)로 백엔드를 고른다.
    """
    if policy not in VLM_POLICIES:
        raise ValueError(f"알 수 없는 결합 정책: {policy!r} (가능: {list(VLM_POLICIES)})")
    qwen = qwen if qwen is not None else build_base_classifier(model_path, backend, clip_model=clip_model)
    if policy == "legacy":
        return qwen
    if policy == "open_world_logit":
        from .vlm_ood_router import HybridOODCascadeRouter, LogitOODCalibrator

        if not (getattr(qwen, "supports_token_scores", False) and callable(getattr(qwen, "score_first_token", None))):
            raise ValueError("open_world_logit 정책은 토큰 점수(supports_token_scores/score_first_token)를 지원하는 백엔드가 필요합니다.")
        v_cfg = load_json_config("vision.json")
        cfg = (v_cfg.get("qwen3_mlx") or {}).get("logit_ood") or v_cfg.get("logit_ood") or {}
        return HybridOODCascadeRouter(qwen, calibrator=LogitOODCalibrator(**cfg["calibrator"]),  # type: ignore[arg-type]
                                      maha_hard_ood=cfg["maha_hard_ood"], override_margin=cfg["override_margin"])
    if not (callable(getattr(qwen, "generate_text", None)) or callable(getattr(qwen, "_generate", None))):
        raise ValueError(f"{policy} 정책은 텍스트 생성(generate_text)을 지원하는 백엔드가 필요합니다.")
    card = ObjectCardClassifier(qwen, config=config)
    return card if policy == "card" else ConsensusClassifier(qwen, card)

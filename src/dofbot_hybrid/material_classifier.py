"""재질 크롭 정규화와 VLM 응답 해석. Mac Python 3.12, 지연 ms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Final, Literal, Protocol, assert_never, runtime_checkable

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from PIL import Image

type CropImage = NDArray[np.uint8] | Image.Image
type MaterialLabel = Literal["paper", "vinyl", "plastic", "other"]
type MaterialSource = Literal["yolo_v10", "local_vlm", "remote_vlm"]

MATERIAL_LABEL_PROMPT: Final = (
    "Answer with one material. Categories are rigid plastic, thin plastic film, paper, "
    "and other. What material is shown in the photo?"
)


@dataclass(frozen=True, slots=True)
class VLMResult:
    """재질 판정. VLM 신뢰도는 보정되지 않은 토큰 점수이며 산출 불가 시 None이다.

    `object_name`은 물체 카드가 고른 선택지 이름, `reason`은 보류·결합 사유,
    `parts`는 결합 정책(consensus)에서 묻은 개별 판정이다. 기존 판정기는 기본값을 둔다.
    """

    label: MaterialLabel
    raw_response: str | None
    confidence: float | None
    latency_ms: float
    source: MaterialSource
    verification_response: str | None = None
    object_name: str | None = None
    reason: str | None = None
    parts: tuple[VLMResult, ...] = ()


@runtime_checkable
class MaterialJudge(Protocol):
    """비전 전용 재질 판정기 단일 인터페이스.

    로컬 오픈소스 VLM과 향후 상용 원격 VLM 판정기가 같은 계약으로 교체된다.
    선택 메소드:
    - `classify_wrist_views(pair_bgr, hint="") -> VLMResult`: `supports_wrist_views`가 True일 때 2시점 판정에 사용.
    - `close() -> None`: 외부 작업자·클라이언트 등 리소스 정리.
    """

    judge_id: str
    supports_wrist_views: bool
    supports_token_scores: bool

    def classify_crop(self, crop_bgr: CropImage, hint: str = "") -> VLMResult: ...


class InvalidCropError(ValueError):
    """비어 있거나 지원하지 않는 크롭이다."""


def _to_rgb(image: CropImage) -> Image.Image:
    """PIL 또는 uint8 BGR H×W×3 크롭을 RGB PIL 이미지로 정규화한다."""
    import numpy as np
    from PIL import Image

    match image:
        case Image.Image():
            if min(image.size) <= 0:
                raise InvalidCropError("PIL 크롭이 비어 있습니다.")
            return image.convert("RGB")
        case np.ndarray():
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
                raise InvalidCropError("크롭 배열은 비어 있지 않은 uint8 BGR H×W×3이어야 합니다.")
            return Image.fromarray(image[..., ::-1].copy())
        case _ as unreachable:
            assert_never(unreachable)


def _parse_label(raw: str) -> MaterialLabel | None:
    """라벨 하나만 허용한다. 고정 답변 서두를 제외한 문장과 복수 후보는 보류한다."""
    answer = raw.strip().lower().removeprefix("the material shown in the photo is ").removesuffix(".")
    match answer:
        case "paper" | "vinyl" | "plastic" | "other" as label:
            return label
        case "thin plastic film":
            return "vinyl"
        case "rigid plastic":
            return "plastic"
        case _:
            return None


class LocalVLMClassifier:
    """Test 2(다른 조 미지 물체) 대응용 로컬 오픈소스 VLM 2단 판정 인터페이스.

    교수님 가이드: 상용 외부 API가 아닌 로컬 오픈소스 VLM에서 재질·판단 정보만 뽑아
    안전/제어 사후처리(System 1)와 결합한다.
    """

    judge_id: str = "local_vlm"
    supports_wrist_views: bool = False
    supports_token_scores: bool = False

    def __init__(self, predict_fn: Callable[[Image.Image, str], str] | None = None) -> None:
        self._predict_fn = predict_fn

    def close(self) -> None:
        """리소스 정리 기본 구현(정리할 자원이 없으면 아무것도 하지 않는다)."""

    def _predict(self, image: Image.Image, hint: str) -> tuple[str, float | None]:
        """주입된 백엔드에서 원시 응답을 받는다. 자체 점수가 없으면 None이다."""
        if self._predict_fn is None:
            raise RuntimeError("로컬 VLM 백엔드(predict_fn)가 아직 연결되지 않았습니다.")
        return self._predict_fn(image, hint), None

    def _decode_label(self, raw: str) -> MaterialLabel | None:
        return _parse_label(raw)

    def classify_crop(self, image_bgr: CropImage, hint: str = "") -> VLMResult:
        """크롭을 분류한다. 형식을 위반한 응답은 원문을 보존하고 other로 보류한다."""
        start = perf_counter()
        raw, confidence = self._predict(_to_rgb(image_bgr), hint)
        label = self._decode_label(raw)
        return VLMResult(label or "other", raw, confidence if label else None,
                         (perf_counter() - start) * 1000, "local_vlm")

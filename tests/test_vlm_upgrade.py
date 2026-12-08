"""Qwen 2단 경로의 오프라인 계약과 선택적 로컬 MPS 스모크."""

import os
from collections.abc import Iterable
from pathlib import Path

import pytest
from PIL import Image

from dofbot_hybrid import vision_bridge
from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.qwen_material_classifier import QwenMaterialClassifier
from dofbot_hybrid.vision_bridge import LocalVLMClassifier, MaterialLabel, VisionBridge


class ScriptedQwen(QwenMaterialClassifier):
    """생성 응답만 고정해 실제 크롭 처리·두 판정의 결합을 검증한다."""

    def __init__(self, answers: Iterable[str]) -> None:
        super().__init__(Path("."))
        self._answers = iter(answers)

    def load(self) -> None:
        pass

    def _generate(self, image: Image.Image, prompt: str) -> str:
        return next(self._answers)


@pytest.mark.parametrize(
    ("verification", "expected"),
    [("C", "plastic"), (" b.\n", "vinyl"), ("A", "other"), ("D", "other"), ("B or C", "other")],
)
def test_film_requires_a_clear_shape_verdict(verification: str, expected: MaterialLabel) -> None:
    bridge = VisionBridge(vlm_classifier=ScriptedQwen(["Thin plastic film", verification]))

    result = bridge.classify_with_fallback(Image.new("RGB", (64, 64)), "vinyl", 0.99, test2=True)

    assert (result.label, result.raw_response, result.verification_response) == (
        expected, "Thin plastic film", verification,
    )


@pytest.mark.parametrize(("answer", "expected"), [("Paper", "paper"), ("rigid plastic", "plastic"), ("", "other")])
def test_non_film_does_not_trigger_shape_verification(answer: str, expected: MaterialLabel) -> None:
    classifier = ScriptedQwen([answer])

    result = classifier.classify_crop(Image.new("RGB", (64, 64)))

    assert (result.label, result.verification_response) == (expected, None)


def test_default_fallback_surfaces_missing_local_qwen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 모델이 없는 워크스페이스에서 고신뢰 YOLO도 Test 2 검증을 대체하지 못한다.
    # 3B 경로 계약이라 vision.json 기본 백엔드와 무관하게 3B로 고정한다(8B 누락은 test_qwen3_mlx_classifier.py).
    monkeypatch.setitem(load_json_config("vision.json"), "vlm_backend", "qwen25_3b")
    monkeypatch.setattr(vision_bridge, "MODELS_DIR", tmp_path)
    bridge = VisionBridge()

    with pytest.raises(FileNotFoundError, match="Qwen"):
        bridge.classify_with_fallback(Image.new("RGB", (64, 64)), "plastic", 0.99, test2=True)

    assert isinstance(bridge.vlm_classifier, QwenMaterialClassifier)
    assert bridge.vlm_classifier.model_path.parent == tmp_path


def test_malformed_vlm_output_does_not_reuse_yolo_label() -> None:
    bridge = VisionBridge(vlm_classifier=LocalVLMClassifier(lambda image, hint: "plastic or film"))

    result = bridge.classify_with_fallback(Image.new("RGB", (64, 64)), "plastic", 0.99, test2=True)

    assert result.label == "other"
    assert result.source == "local_vlm"
    assert result.raw_response == "plastic or film"
    assert result.confidence is None


@pytest.mark.skipif(os.environ.get("RUN_QWEN_CACHE_SMOKE") != "1", reason="명시적 MPS 캐시 검증")
def test_default_qwen_generates_on_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(load_json_config("vision.json"), "vlm_backend", "qwen25_3b")  # MPS 3B 스모크
    bridge = VisionBridge()

    result = bridge.classify_with_fallback(Image.new("RGB", (96, 96), "gray"), "plastic", 0.99, test2=True)

    assert isinstance(bridge.vlm_classifier, QwenMaterialClassifier)
    assert result.source == "local_vlm"
    assert result.raw_response and result.raw_response.strip()
    assert result.confidence is None
    assert result.latency_ms > 0

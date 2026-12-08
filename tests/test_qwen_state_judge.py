"""QwenStateJudge 의미 상태 판정기 오프라인 단위 테스트(네트워크 차단 + 주입식 predict_fn)."""

from __future__ import annotations

import os
import socket
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from dofbot_hybrid.material_classifier import InvalidCropError
from dofbot_hybrid.qwen_material_classifier import QwenMaterialClassifier
from dofbot_hybrid.qwen_state_judge import (
    STATE_CHOICES,
    QwenStateJudge,
    StateJudgeResult,
    apply_state_to_object,
    build_state_prompt,
    get_state_judge,
    parse_choice_letter,
    reset_state_judge_cache,
)
from dofbot_hybrid.vision_bridge import DetectedObject


@pytest.fixture(autouse=True)
def _block_network_and_reset_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """오프라인 격리: 소켓 외부 연결을 차단하고 싱글턴 캐시를 매 테스트마다 초기화한다."""
    reset_state_judge_cache()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def _deny_socket(*args, **kwargs):
        raise AssertionError("오프라인 단위 테스트 중 네트워크 연결이 시도되었습니다.")

    monkeypatch.setattr(socket, "create_connection", _deny_socket)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A", "A"),
        (" b.\n", "B"),
        ("c)", "C"),
        (" D ", "D"),
        ("e.", "E"),
        ("f", "F"),
        ("G\n", "G"),
        ("H", None),
        ("B or C", None),
        ("AB", None),
        ("", None),
        ("background_sheet", None),
    ],
)
def test_parse_choice_letter_strict(raw: str, expected: str | None) -> None:
    """단일 알파벳 A~G만 허용하고 복수·문장형 응답은 None으로 보류해야 한다."""
    assert parse_choice_letter(raw) == expected


@pytest.mark.parametrize(("letter", "expected_state"), list(STATE_CHOICES.items()))
def test_judge_crop_maps_all_seven_choices(letter: str, expected_state: str) -> None:
    """A~G 각 선택지가 7개 의미 상태와 material/posture 힌트로 정확히 매핑되어야 한다."""
    seen: list[tuple[tuple[int, int], str]] = []

    def fake_predict(img: Image.Image, prompt: str) -> str:
        seen.append((img.size, prompt))
        return f" {letter.lower()}. "

    judge = QwenStateJudge(predict_fn=fake_predict)
    bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    bgr[..., 2] = 255  # BGR 빨강 채널 -> RGB (255, 0, 0) 변환 검증

    result = judge.judge_crop(bgr, hint="near_sheet=plastic")

    assert result.state == expected_state
    assert result.letter == letter
    assert result.is_background is (expected_state == "background_sheet")
    assert result.raw_response == f" {letter.lower()}. "
    assert result.source == "local_vlm"
    assert result.confidence is None
    assert result.latency_ms >= 0.0
    assert seen[0][0] == (64, 48)
    assert "Context: near_sheet=plastic" in seen[0][1]
    assert build_state_prompt("near_sheet=plastic") == seen[0][1]


def test_judge_crop_malformed_response_becomes_unknown() -> None:
    """형식을 벗어난 VLM 응답은 unknown으로 보류하고 배경으로 오판하지 않아야 한다."""
    judge = QwenStateJudge(predict_fn=lambda img, prompt: "B or G")
    result = judge.judge_crop(Image.new("RGB", (32, 32)))

    assert result.state == "unknown"
    assert result.letter is None
    assert result.is_background is False
    assert result.material_hint == "other"
    assert result.raw_response == "B or G"


def test_judge_crop_rejects_invalid_crop_arrays() -> None:
    """빈 배열이나 잘못된 dtype 크롭은 InvalidCropError를 발생시켜야 한다."""
    judge = QwenStateJudge(predict_fn=lambda img, prompt: "A")
    with pytest.raises(InvalidCropError):
        judge.judge_crop(np.zeros((0, 10, 3), dtype=np.uint8))
    with pytest.raises(InvalidCropError):
        judge.judge_crop(np.zeros((10, 10, 3), dtype=np.float32))


def test_singleton_and_qwen_material_classifier_backend_sharing(tmp_path: Path) -> None:
    """QwenMaterialClassifier와 동일한 백엔드 튜플을 중복 로드 없이 공유해야 한다."""
    fake_backend = (SimpleNamespace(name="proc"), SimpleNamespace(name="model"))
    cls_stub = QwenMaterialClassifier(tmp_path)
    cls_stub._backend = fake_backend

    judge_a = get_state_judge(tmp_path, classifier=cls_stub)
    judge_b = get_state_judge(tmp_path)
    assert judge_a is judge_b

    judge_a.load()
    assert judge_a._backend is fake_backend

    other_cls = QwenMaterialClassifier(tmp_path)
    assert other_cls._backend is None
    judge_a.share_backend_with(other_cls)
    assert other_cls._backend is fake_backend


def test_missing_local_model_raises_file_not_found(tmp_path: Path) -> None:
    """가중치 디렉터리가 없으면 원격 다운로드 없이 FileNotFoundError를 발생시켜야 한다."""
    missing = tmp_path / "no_such_qwen"
    judge = QwenStateJudge(missing)
    with pytest.raises(FileNotFoundError, match="Qwen"):
        judge.load()


def test_apply_state_to_object_suppresses_background_and_guards_cup_geometry() -> None:
    """배경 오탐은 None으로 제거하고, 컵 정립 승격은 기하 조건(폭·세장비)으로 보호해야 한다."""
    fp_paper = DetectedObject(4, "paper", 0.53, -12.22, 8.41, 6.15, 6.90, 4.70, "yolo_v10", "mound", 0.0)
    bg_res = StateJudgeResult("background_sheet", "G", True, "other", "background", "G", 12.0)
    assert apply_state_to_object(fp_paper, bg_res) is None

    # 정립 요플레 컵: live_detector가 lying으로 본 것을 cup_upright로 안전하게 보정
    upright_cup = DetectedObject(3, "plastic", 0.86, -8.70, 16.47, 6.24, 6.94, 6.48, "yolo_v10", "lying", 0.0)
    up_res = StateJudgeResult("cup_upright", "B", False, "plastic", "upright", "B", 12.0)
    refined_cup = apply_state_to_object(upright_cup, up_res)
    assert refined_cup is not None
    assert refined_cup.posture == "upright"

    # 세장한 누운 야쿠르트가 VLM의 B 편향으로 cup_upright 오분류돼도 기하가 lying을 보호
    lying_yakult = DetectedObject(2, "plastic", 0.93, 4.52, 16.46, 4.10, 8.90, 3.86, "yolo_v10", "lying", 0.0)
    protected = apply_state_to_object(lying_yakult, up_res)
    assert protected is not None
    assert protected.posture == "lying"

    # 뒤집힌 컵 보정 및 unknown 보존 확인
    inv_cup = DetectedObject(5, "plastic", 0.94, -5.0, 18.0, 5.0, 5.2, 6.0, "yolo_v10", "standing", 0.0)
    inv_res = StateJudgeResult("cup_inverted", "C", False, "plastic", "inverted", "C", 12.0)
    refined_inv = apply_state_to_object(inv_cup, inv_res)
    assert refined_inv is not None
    assert refined_inv.posture == "inverted"

    unk_res = StateJudgeResult("unknown", None, False, "other", "unknown", "bad", 12.0)
    assert apply_state_to_object(lying_yakult, unk_res) == lying_yakult


@pytest.mark.skipif(os.environ.get("RUN_QWEN_CACHE_SMOKE") != "1", reason="명시적 MPS 캐시 스모크 검증")
def test_default_qwen_state_judge_runs_on_mps() -> None:
    """실제 로컬 Qwen2.5-VL-3B 가중치로 MPS FP16 단일 추론이 동작하는지 확인한다."""
    judge = get_state_judge()
    res = judge.judge_crop(Image.new("RGB", (96, 96), "gray"))
    assert res.source == "local_vlm"
    assert res.raw_response.strip()
    assert res.latency_ms > 0.0


def test_min_pixels_updates_and_restores_non_dict_size_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """transformers SizeDict처럼 dict를 상속하지 않는 size 객체도 min_pixels 적용 후 원복해야 한다."""
    import torch

    class NonDictSize:
        def __init__(self, shortest_edge: int) -> None:
            self._d = {"shortest_edge": shortest_edge}

        def __contains__(self, k: str) -> bool:
            return k in self._d

        def __getitem__(self, k: str) -> int:
            return self._d[k]

        def __setitem__(self, k: str, v: int) -> None:
            self._d[k] = v

    seen_shortest: list[int] = []
    size_obj = NonDictSize(3136)

    class FakeTensorDict(dict):
        def to(self, *args, **kwargs):
            return self

    class FakeProcessor:
        image_processor = SimpleNamespace(size=size_obj)
        tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=True: "B")

        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            return "prompt"

        def __call__(self, images, text, return_tensors="pt"):
            seen_shortest.append(self.image_processor.size["shortest_edge"])
            return FakeTensorDict({"input_ids": torch.zeros((1, 2), dtype=torch.long)})

    class FakeModel:
        dtype = torch.float16

        def generate(self, **kwargs):
            return torch.zeros((1, 3), dtype=torch.long)

    monkeypatch.setattr(torch.mps, "synchronize", lambda: None)
    judge = QwenStateJudge(backend=(FakeProcessor(), FakeModel()), min_pixels=50176)
    res = judge.judge_crop(Image.new("RGB", (64, 64)))

    assert res.state == "cup_upright"
    assert seen_shortest == [50176]
    assert size_obj["shortest_edge"] == 3136

"""물체 카드 판정기·결합 정책·run_real_round 플래그 오프라인 검증(가짜 Qwen 백엔드, 모델 로드 없음)."""

from __future__ import annotations

import importlib.util
import os
import socket
import urllib.request
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config
from dofbot_hybrid.object_card import (
    VLM_POLICIES,
    ConsensusClassifier,
    ObjectCardClassifier,
    build_object_card_prompt,
    build_vlm_classifier,
    load_object_card_config,
    parse_object_choice,
)
from dofbot_hybrid.orchestrator import load_orchestrator_settings, select_candidates
from dofbot_hybrid.qwen3_mlx_classifier import Qwen3MLXClassifier
from dofbot_hybrid.qwen_material_classifier import QwenMaterialClassifier
from dofbot_hybrid.siglip2_judge import SigLIP2MaterialJudge
from dofbot_hybrid.vision_bridge import DetectedObject, LocalVLMClassifier, VisionBridge, VLMResult

SCRIPT = PACKAGE_ROOT / "scripts" / "run_real_round.py"
CROP = Image.new("RGB", (64, 64), "gray")
# vision.json `vlm_backend` 값별 생성 백엔드 클래스(기본값이 바뀌어도 같은 테스트가 맞는 클래스를 기대한다)
BASE_CLASS = {
    "qwen25_3b": QwenMaterialClassifier,
    "qwen3_mlx_8b": Qwen3MLXClassifier,
    "siglip2_cascade": SigLIP2MaterialJudge,
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """외부 연결을 막는다(가짜 백엔드만 사용)."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def _deny(*args, **kwargs):
        raise AssertionError("오프라인 단위 테스트 중 네트워크 연결 시도")

    monkeypatch.setattr(socket, "create_connection", _deny)


def _pin_backend(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    """캐시된 vision.json의 `vlm_backend`만 테스트 동안 바꾼다(object_card·run_real_round가 같은 dict를 읽는다)."""
    cfg = load_json_config("vision.json")
    monkeypatch.setitem(cfg, "vlm_backend", backend)
    if backend != "siglip2_cascade" and isinstance(cfg.get("siglip2_judge"), dict):
        monkeypatch.setitem(cfg["siglip2_judge"], "enabled", False)


@pytest.fixture
def backend_3b(monkeypatch: pytest.MonkeyPatch) -> None:
    """3B 전용 계약(상태 판정기와 가중치 공유, `_backend` 지연 로드)은 기본 백엔드와 무관하게 3B로 고정해 검증한다."""
    _pin_backend(monkeypatch, "qwen25_3b")


class ScriptedQwen(QwenMaterialClassifier):
    """생성 응답만 순서대로 돌려주는 가짜 Qwen. 프롬프트를 기록해 어느 판정기가 물었는지 확인한다."""

    def __init__(self, answers: Iterable[str | Exception]) -> None:
        super().__init__(Path("."))
        self._answers = iter(answers)
        self.prompts: list[str] = []

    def load(self) -> None:
        pass

    def _generate(self, image: Image.Image, prompt: str) -> str:
        self.prompts.append(prompt)
        answer = next(self._answers)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(scope="module")
def card_config():
    return load_object_card_config()


def _letter(config, name: str) -> str:
    return next(choice.letter for choice in config.choices if choice.name == name)


# ---------------------------------------------------------------------------
# 이름 → 재질 매핑과 프롬프트
# ---------------------------------------------------------------------------


def test_config_letters_follow_order_and_table_maps_every_choice(card_config) -> None:
    table = load_json_config("object_card.json")["material_by_name"]
    letters = [choice.letter for choice in card_config.choices]
    assert letters == [chr(ord("A") + i) for i in range(len(letters))]
    assert {choice.name: choice.material for choice in card_config.choices} == table
    assert card_config.cli_default_policy in VLM_POLICIES


@pytest.mark.parametrize(
    ("name", "material"),
    [("crumpled paper", "paper"), ("paper carton", "paper"), ("plastic bag", "vinyl"),
     ("snack wrapper", "vinyl"), ("small plastic bottle", "plastic"), ("plastic yogurt cup", "plastic"),
     ("unsure", "other")],
)
def test_task_objects_map_to_fixed_materials(card_config, name: str, material: str) -> None:
    # 코팅 종이팩은 paper, 은박 과자봉지는 vinyl로 표에서 고정한다.
    assert next(c.material for c in card_config.choices if c.name == name) == material


@pytest.mark.parametrize(
    ("patch", "message"),
    [({"material_by_name": {"a": "paper"}}, "재질 표에 없"),
     ({"material_by_name": {"a": "metal", "b": "paper"}}, "재질 표에 없"),
     ({"material_by_name": {"a": "paper", "b": "vinyl", "c": "plastic"}}, "선택지에 없는"),
     ({"cli_default_policy": "both"}, "결합 정책")],
)
def test_invalid_config_is_rejected(patch: dict, message: str) -> None:
    data = {
        "question": "Q?", "answer_instruction": "One letter.",
        "choices": [{"name": "a", "description": "x"}, {"name": "b", "description": "y"}],
        "material_by_name": {"a": "paper", "b": "other"}, "cli_default_policy": "card",
    }
    with pytest.raises(ValueError, match=message):
        load_object_card_config({**data, **patch})


def test_prompt_lists_every_choice_and_keeps_hint_format(card_config) -> None:
    prompt = build_object_card_prompt(card_config)
    for choice in card_config.choices:
        assert f"{choice.letter} = {choice.name}: {choice.description}" in prompt
    assert prompt.startswith(card_config.question)
    assert prompt.endswith(card_config.answer_instruction)
    assert build_object_card_prompt(card_config, "near_sheet=check").startswith("Context: near_sheet=check\n")


@pytest.mark.parametrize(
    ("template", "name"),
    [("{carton}", "paper carton"), (" {carton_lower}.\n", "paper carton"), ("({wrapper})", "snack wrapper"),
     ("{wrapper})", "snack wrapper"), ("{carton} = paper carton: a milk or", "paper carton"),
     ("plastic bag", "plastic bag"), ("{carton} = plastic bag", None), ("{carton} or {wrapper}", None),
     ("It is {carton}.", None), ("", None), ("Z", None)],
)
def test_parse_accepts_only_one_unambiguous_choice(card_config, template: str, name: str | None) -> None:
    carton, wrapper = _letter(card_config, "paper carton"), _letter(card_config, "snack wrapper")
    raw = template.format(carton=carton, carton_lower=carton.lower(), wrapper=wrapper)

    choice = parse_object_choice(raw, card_config)

    assert (choice.name if choice else None) == name


# ---------------------------------------------------------------------------
# 물체 카드 판정기: 결과 기록, 모르겠음·파싱 실패·예외 → other + 사유
# ---------------------------------------------------------------------------


def test_card_result_keeps_raw_name_and_latency(card_config) -> None:
    letter = _letter(card_config, "paper carton")
    qwen = ScriptedQwen([letter])

    result = ObjectCardClassifier(qwen, config=card_config).classify_crop(CROP, "fixture")

    assert (result.label, result.object_name, result.raw_response) == ("paper", "paper carton", letter)
    assert result.reason is None and result.confidence is None and result.source == "local_vlm"
    assert result.latency_ms >= 0
    assert qwen.prompts == [build_object_card_prompt(card_config, "fixture")]


@pytest.mark.parametrize(
    ("answer", "reason_prefix", "object_name"),
    [("{unsure}", "choice_other:unsure", "unsure"), ("unsure", "choice_other:unsure", "unsure"),
     ("paper or plastic", "parse_failed", None), ("", "parse_failed", None),
     (RuntimeError("MPS 생성 실패"), "error:RuntimeError: MPS 생성 실패", None)],
)
def test_unknown_unparsed_or_failed_answers_abstain_with_reason(
    card_config, answer, reason_prefix: str, object_name: str | None,
) -> None:
    if answer == "{unsure}":
        answer = _letter(card_config, "unsure")
    result = ObjectCardClassifier(ScriptedQwen([answer]), config=card_config).classify_crop(CROP)

    assert result.label == "other"
    assert result.reason is not None and result.reason.startswith(reason_prefix)
    assert result.object_name == object_name
    assert result.raw_response == (None if isinstance(answer, Exception) else answer)


def test_invalid_crop_abstains_instead_of_raising(card_config) -> None:
    result = ObjectCardClassifier(ScriptedQwen([]), config=card_config).classify_crop(
        np.empty((0, 4, 3), dtype=np.uint8))

    assert result.label == "other"
    assert result.reason is not None and result.reason.startswith("error:InvalidCropError")


def test_model_load_failure_is_not_hidden(tmp_path: Path, card_config) -> None:
    # 가중치가 없으면 크롭마다 other를 내지 않고 바로 드러낸다(실기 전 사전 로드에서 확인).
    card = ObjectCardClassifier(QwenMaterialClassifier(tmp_path / "missing"), config=card_config)

    with pytest.raises(FileNotFoundError, match="Qwen"):
        card.classify_crop(CROP)


# ---------------------------------------------------------------------------
# 결합 정책 (a) legacy (b) card (c) consensus
# ---------------------------------------------------------------------------


def test_policies_share_one_qwen_instance(card_config) -> None:
    qwen = QwenMaterialClassifier(Path("unused"))

    legacy = build_vlm_classifier("legacy", Path("unused"), qwen=qwen)
    card = build_vlm_classifier("card", Path("unused"), qwen=qwen, config=card_config)
    consensus = build_vlm_classifier("consensus", Path("unused"), qwen=qwen, config=card_config)

    assert legacy is qwen
    assert isinstance(card, ObjectCardClassifier) and card.qwen is qwen
    assert isinstance(consensus, ConsensusClassifier)
    assert consensus.legacy is qwen and consensus.card.qwen is qwen
    with pytest.raises(ValueError, match="결합 정책"):
        build_vlm_classifier("both", Path("unused"))


@pytest.mark.parametrize(
    ("policy", "answers", "label", "reason"),
    [
        # (a) 기존: 재질 질문 한 번(비닐이 아니면 형태 재확인 없음)
        ("legacy", ["rigid plastic"], "plastic", None),
        # (b) 물체 카드: 이름만 고르고 표로 매핑
        ("card", ["{paper carton}"], "paper", None),
        # (c) 둘 다 같은 재질이면 채택
        ("consensus", ["paper", "{crumpled paper}"], "paper", "agree"),
        # (c) 기존이 비닐(형태 재확인 B)이고 카드가 플라스틱 병이면 보류
        ("consensus", ["thin plastic film", "B", "{small plastic bottle}"], "other",
         "disagree:legacy=vinyl,card=plastic"),
        # (c) 카드가 모르겠음이면 기존이 확신해도 보류
        ("consensus", ["paper", "{unsure}"], "other", "disagree:legacy=paper,card=other"),
        # (c) 둘 다 other
        ("consensus", ["other", "{unsure}"], "other", "both_other"),
        # (c) 기존 판정 예외도 숨기지 않고 사유로 남긴다
        ("consensus", [RuntimeError("boom"), "{plastic yogurt cup}"], "other",
         "disagree:legacy=other,card=plastic"),
    ],
)
def test_policy_combination(card_config, policy: str, answers: list, label: str, reason: str | None) -> None:
    resolved = [
        _letter(card_config, a[1:-1]) if isinstance(a, str) and a.startswith("{") else a for a in answers
    ]
    qwen = ScriptedQwen(resolved)
    bridge = VisionBridge(vlm_classifier=build_vlm_classifier(policy, Path("."), qwen=qwen, config=card_config),
                          vlm_policy=policy)

    result = bridge.classify_with_fallback(CROP, "plastic", 0.99, test2=True)

    assert (result.label, result.reason) == (label, reason)
    assert result.source == "local_vlm"
    assert len(qwen.prompts) == len(answers)
    if policy == "consensus":
        legacy, card = result.parts
        assert card.object_name == result.object_name and card.raw_response == result.raw_response
        assert result.latency_ms >= legacy.latency_ms + card.latency_ms - 1e-6
        if isinstance(answers[0], Exception):
            assert legacy.reason == "error:RuntimeError: boom"


def test_bridge_policy_defaults_to_vision_config_legacy() -> None:
    assert load_json_config("vision.json")["vlm_policy"] == "legacy"
    bridge = VisionBridge()

    assert bridge.vlm_policy == "legacy"
    assert type(bridge.ensure_vlm_classifier()) is BASE_CLASS[load_json_config("vision.json")["vlm_backend"]]
    assert not isinstance(bridge.vlm_classifier, (ObjectCardClassifier, ConsensusClassifier))
    with pytest.raises(ValueError, match="VLM 결합 정책"):
        VisionBridge(vlm_policy="both")  # type: ignore[arg-type]


@pytest.mark.usefixtures("backend_3b")
@pytest.mark.parametrize(("policy", "kind"), [("card", ObjectCardClassifier), ("consensus", ConsensusClassifier)])
def test_bridge_builds_policy_classifier_lazily_without_loading(policy: str, kind: type) -> None:
    bridge = VisionBridge(vlm_policy=policy)  # type: ignore[arg-type]

    classifier = bridge.ensure_vlm_classifier()

    assert isinstance(classifier, kind)
    assert bridge.ensure_vlm_classifier() is classifier
    inner = classifier.qwen if isinstance(classifier, ObjectCardClassifier) else classifier.legacy
    assert inner._backend is None  # 가중치는 아직 로드하지 않음


# ---------------------------------------------------------------------------
# run_real_round.py: --object-card 미지정 시 기존 경로, --test2 문턱 전달
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rrr():
    """스크립트를 모듈로 불러온다. 모듈 수준의 프록시 변수 제거·urllib opener 설치를 테스트 뒤 되돌린다."""
    saved_env = dict(os.environ)
    saved_opener = urllib.request._opener  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location("run_real_round_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    os.environ.clear()
    os.environ.update(saved_env)
    urllib.request.install_opener(saved_opener)


class FakeJudge:
    """`--enable-qwen-filter` 상태 판정기 대역. 백엔드 공유 호출만 기록한다."""

    def __init__(self) -> None:
        self.model_path = Path("shared-model")
        self.shared_with: list[object] = []

    def share_backend_with(self, classifier: object) -> None:
        self.shared_with.append(classifier)


def test_without_flag_bridge_and_settings_match_previous_path(rrr) -> None:
    args = rrr._parse_args(["--approved"])
    st = load_orchestrator_settings()

    bridge = rrr._build_bridge(args)

    assert args.object_card is None
    assert bridge.vlm_policy == "legacy" and bridge.vlm_classifier is None
    assert bridge.vlm_conf_threshold == load_json_config("vision.json")["vlm_yolo_conf_threshold"]
    assert rrr._orchestrator_settings(args, st) is st
    assert type(bridge.ensure_vlm_classifier()) is BASE_CLASS[load_json_config("vision.json")["vlm_backend"]]


@pytest.mark.usefixtures("backend_3b")
def test_without_flag_test2_with_judge_keeps_shared_plain_qwen(rrr) -> None:
    judge = FakeJudge()

    bridge = rrr._build_bridge(rrr._parse_args(["--approved", "--test2", "--enable-qwen-filter"]), judge)

    assert type(bridge.vlm_classifier) is QwenMaterialClassifier
    assert judge.shared_with == [bridge.vlm_classifier]


@pytest.mark.parametrize(("argv", "policy"), [(["--object-card"], None), (["--object-card", "card"], "card"),
                                               (["--object-card", "consensus"], "consensus"),
                                               (["--object-card", "legacy"], "legacy")])
def test_object_card_flag_selects_policy(rrr, monkeypatch: pytest.MonkeyPatch, argv: list[str], policy: str | None) -> None:
    expected = policy or load_object_card_config().cli_default_policy
    if expected != "legacy":
        _pin_backend(monkeypatch, "qwen3_mlx_8b")

    args = rrr._parse_args(["--approved", *argv])
    bridge = rrr._build_bridge(args)

    assert args.object_card == expected and bridge.vlm_policy == expected
    base = BASE_CLASS[load_json_config("vision.json")["vlm_backend"]]
    assert isinstance(bridge.ensure_vlm_classifier(), {"legacy": base,
                                                       "card": ObjectCardClassifier,
                                                       "consensus": ConsensusClassifier}[expected])


@pytest.mark.usefixtures("backend_3b")
def test_object_card_flag_wraps_qwen_shared_with_state_judge(rrr) -> None:
    judge = FakeJudge()

    bridge = rrr._build_bridge(rrr._parse_args(["--approved", "--test2", "--object-card", "consensus"]), judge)

    assert isinstance(bridge.vlm_classifier, ConsensusClassifier)
    assert judge.shared_with == [bridge.vlm_classifier.legacy]
    assert bridge.vlm_classifier.card.qwen is bridge.vlm_classifier.legacy


@pytest.mark.parametrize("argv", [["--approved", "--test2"], ["--approved", "--object-card", "card"]])
def test_mlx_backend_is_not_shared_with_3b_state_judge(rrr, monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    # vlm_backend=qwen3_mlx_8b이면 상태 판정기(3B)와 가중치를 공유하지 않고, 브리지가 MLX 작업자 판정기를 고른다.
    _pin_backend(monkeypatch, "qwen3_mlx_8b")
    judge = FakeJudge()

    bridge = rrr._build_bridge(rrr._parse_args(argv), judge)
    classifier = bridge.ensure_vlm_classifier()

    assert judge.shared_with == []
    inner = classifier if isinstance(classifier, Qwen3MLXClassifier) else classifier.qwen
    assert isinstance(inner, Qwen3MLXClassifier) and inner._worker is None  # 아직 작업자를 띄우지 않음
    classifier.close()


def test_unknown_object_card_policy_is_rejected(rrr) -> None:
    with pytest.raises(SystemExit):
        rrr._parse_args(["--approved", "--object-card", "both"])


def test_test2_raises_select_candidates_threshold_so_confident_yolo_is_rejudged(rrr) -> None:
    st = load_orchestrator_settings()
    asked: list[float] = []

    def predict(image: Image.Image, hint: str) -> str:
        asked.append(1.0)
        return "rigid plastic"

    confident = DetectedObject(track_id=1, material="paper", confidence=0.9, x_cm=8.0, y_cm=12.0,
                               width_cm=4.5, length_cm=4.5, height_cm=4.0, source="yolo_v10")
    crop = lambda obj: np.zeros((8, 8, 3), np.uint8)  # noqa: E731

    # 기본 --test2(assist)는 고신뢰 YOLO 라벨을 유지하고, --test2-policy force만 모두 다시 묻는다.
    for argv, expected_calls, expected_material in ((["--approved"], 0, "paper"),
                                                    (["--approved", "--test2"], 0, "paper"),
                                                    (["--approved", "--test2", "--test2-policy", "force"], 1, "plastic")):
        asked.clear()
        args = rrr._parse_args(argv)
        bridge = rrr._build_bridge(args)
        bridge.vlm_classifier = LocalVLMClassifier(predict)
        out = select_candidates([confident], rrr._orchestrator_settings(args, st), bridge=bridge, crop_fn=crop)
        assert len(asked) == expected_calls
        assert [o.material for o in out] == [expected_material]


def test_test2_threshold_keeps_candidate_order(rrr) -> None:
    # 순위 키의 문턱 비교는 신뢰도에 단조라 1.01로 올려도 후보 순서가 바뀌지 않는다.
    st = load_orchestrator_settings()
    objs = [DetectedObject(track_id=i, material=m, confidence=c, x_cm=x, y_cm=12.0, width_cm=4.0,
                           length_cm=4.0, height_cm=3.0, source="yolo_v10")
            for i, (m, c, x) in enumerate((("paper", 0.4, -6.0), ("vinyl", 0.95, 0.0), ("plastic", 0.7, 6.0)))]
    test2 = replace(st, vlm_conf_threshold=rrr.TEST2_FORCE_VLM_THRESHOLD)

    assert [o.track_id for o in select_candidates(objs, test2)] == [o.track_id for o in select_candidates(objs, st)]


@pytest.mark.usefixtures("backend_3b")
@pytest.mark.skipif(os.environ.get("RUN_QWEN_CACHE_SMOKE") != "1", reason="명시적 MPS 캐시 검증")
def test_object_card_generates_on_mps() -> None:
    bridge = VisionBridge(vlm_policy="card")

    result = bridge.classify_with_fallback(Image.new("RGB", (96, 96), "gray"), "plastic", 0.99, test2=True)

    assert isinstance(bridge.vlm_classifier, ObjectCardClassifier)
    assert isinstance(result, VLMResult) and result.source == "local_vlm"
    assert result.raw_response is not None and result.latency_ms > 0
    assert result.label in ("paper", "vinyl", "plastic", "other")
    assert result.object_name is not None or result.reason == "parse_failed"

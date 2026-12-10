"""MaterialJudge 단일 인터페이스·백엔드 레지스트리·원격 판정기 선택 규칙 오프라인 검증."""

from __future__ import annotations

import socket
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.material_classifier import (
    CropImage,
    LocalVLMClassifier,
    MaterialJudge,
    MaterialLabel,
    VLMResult,
)
from dofbot_hybrid.object_card import (
    MATERIAL_JUDGE_FACTORIES,
    VLM_BACKENDS,
    ConsensusClassifier,
    ObjectCardClassifier,
    build_base_classifier,
    build_vlm_classifier,
    load_object_card_config,
    register_material_judge,
)
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.qwen3_mlx_classifier import Qwen3MLXClassifier, load_qwen3_mlx_settings
from dofbot_hybrid.qwen_material_classifier import QwenMaterialClassifier, TwoStageMaterialClassifier
from dofbot_hybrid.stage_select import RoundVLMInputs, select_candidates
from dofbot_hybrid.vision_bridge import DetectedObject, SmolVLM2Classifier, VisionBridge
from dofbot_hybrid.vlm_ood_router import TOKENS, HybridOODCascadeRouter, VisualInputs


@pytest.fixture(autouse=True)
def _offline_and_clean_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """네트워크 접속을 차단하고 테스트마다 백엔드 레지스트리를 원복한다."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def _deny(*args, **kwargs):
        raise AssertionError("오프라인 단위 테스트 중 네트워크 연결 시도")

    monkeypatch.setattr(socket, "create_connection", _deny)
    snapshot = dict(MATERIAL_JUDGE_FACTORIES)
    yield
    MATERIAL_JUDGE_FACTORIES.clear()
    MATERIAL_JUDGE_FACTORIES.update(snapshot)


def _crop(_obj: DetectedObject, fill: int = 80) -> np.ndarray:
    return np.full((24, 24, 3), fill, dtype=np.uint8)


class FakeRemoteJudge:
    """LocalVLMClassifier를 상속하지 않는 순수 원격 판정기 대역."""

    judge_id: str = "fake_remote"
    supports_wrist_views: bool = False
    supports_token_scores: bool = False

    def __init__(self, responses: Iterable[tuple[MaterialLabel, str | None]]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[tuple[int, ...], str]] = []

    def classify_crop(self, crop_bgr: CropImage, hint: str = "") -> VLMResult:
        arr = np.asarray(crop_bgr)
        idx = min(len(self.calls), len(self._responses) - 1)
        self.calls.append((tuple(arr.shape), hint))
        label, raw = self._responses[idx]
        return VLMResult(label=label, raw_response=raw, confidence=None, latency_ms=12.0, source="remote_vlm")


class FakeRemoteWristJudge(FakeRemoteJudge):
    """손목 2시점 판정을 지원하는 원격 판정기 대역(TwoStageMaterialClassifier 미상속)."""

    judge_id: str = "fake_remote_wrist"
    supports_wrist_views: bool = True

    def __init__(self, responses: Iterable[tuple[MaterialLabel, str | None]]) -> None:
        super().__init__(responses)
        self.wrist_calls: list[tuple[tuple[int, ...], str]] = []

    def classify_wrist_views(self, pair_bgr: np.ndarray, hint: str = "") -> VLMResult:
        idx = min(len(self.wrist_calls), len(self._responses) - 1)
        self.wrist_calls.append((tuple(pair_bgr.shape), hint))
        label, raw = self._responses[idx]
        return VLMResult(label=label, raw_response=raw, confidence=None, latency_ms=15.0, source="remote_vlm")


class FakeTokenScoringRemoteJudge(FakeRemoteJudge):
    """첫 토큰 로그확률 채점을 지원하는 원격 판정기 대역."""

    judge_id: str = "fake_remote_logit"
    supports_token_scores: bool = True

    def score_first_token(self, image: Image.Image, prompt: str, candidates: Sequence[str]) -> dict[str, float]:
        return dict.fromkeys(candidates, -1.0)


class FakeTextGenRemoteJudge(FakeRemoteJudge):
    """공개 generate_text만 제공하는 원격 판정기 대역(private _generate 없음)."""

    judge_id: str = "fake_remote_text"

    def __init__(self, text_answer: str) -> None:
        super().__init__([("paper", text_answer)])
        self._text_answer = text_answer
        self.prompts: list[str] = []

    def generate_text(self, image: Image.Image, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._text_answer


# ---------------------------------------------------------------------------
# 1. 기존 판정기 Protocol 및 클래스 속성 계약
# ---------------------------------------------------------------------------


def test_existing_judges_satisfy_material_judge_protocol_and_class_attrs() -> None:
    qwen_3b = QwenMaterialClassifier(Path("unused"))
    qwen_8b = Qwen3MLXClassifier(load_qwen3_mlx_settings())
    card = ObjectCardClassifier(qwen_3b)
    consensus = ConsensusClassifier(qwen_3b, card)
    router = HybridOODCascadeRouter(qwen_8b)
    smol = SmolVLM2Classifier()
    local = LocalVLMClassifier()
    two_stage = TwoStageMaterialClassifier()

    expected = [
        (LocalVLMClassifier, local, "local_vlm", False, False),
        (SmolVLM2Classifier, smol, "smolvlm2", False, False),
        (TwoStageMaterialClassifier, two_stage, "two_stage_vlm", True, False),
        (QwenMaterialClassifier, qwen_3b, "qwen25_3b", True, False),
        (Qwen3MLXClassifier, qwen_8b, "qwen3_mlx_8b", True, True),
        (ObjectCardClassifier, card, "object_card", False, False),
        (ConsensusClassifier, consensus, "consensus", False, False),
        (HybridOODCascadeRouter, router, "open_world_logit", False, False),
    ]
    for cls, inst, judge_id, wrist, tokens in expected:
        assert (cls.judge_id, cls.supports_wrist_views, cls.supports_token_scores) == (judge_id, wrist, tokens)
        assert isinstance(inst, MaterialJudge)
        assert (inst.judge_id, inst.supports_wrist_views, inst.supports_token_scores) == (judge_id, wrist, tokens)

    remote = FakeRemoteJudge([("paper", "paper")])
    assert isinstance(remote, MaterialJudge)
    assert not isinstance(object(), MaterialJudge)


def test_vlm_result_accepts_remote_vlm_source() -> None:
    for source in ("yolo_v10", "local_vlm", "remote_vlm"):
        res = VLMResult("paper", "paper", 0.9, 5.0, source)  # type: ignore[arg-type]
        assert res.source == source


# ---------------------------------------------------------------------------
# 2. 레지스트리 등록 및 기존 백엔드·identity 보존
# ---------------------------------------------------------------------------


def test_register_material_judge_and_bridge_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(VLM_BACKENDS) == {"qwen25_3b", "qwen3_mlx_8b"}

    created: list[Path] = []

    def factory(model_path: Path) -> FakeRemoteJudge:
        created.append(model_path)
        return FakeRemoteJudge([("vinyl", "thin plastic film")])

    register_material_judge("fake_remote", factory)

    built = build_base_classifier(Path("unused"), "fake_remote")
    assert type(built) is FakeRemoteJudge
    assert built.judge_id == "fake_remote"

    bridge_explicit = VisionBridge(vlm_policy="legacy", vlm_backend="fake_remote")
    assert type(bridge_explicit.ensure_vlm_classifier()) is FakeRemoteJudge

    monkeypatch.setitem(load_json_config("vision.json"), "vlm_backend", "fake_remote")
    bridge_cfg = VisionBridge(vlm_policy="legacy")
    assert type(bridge_cfg.ensure_vlm_classifier()) is FakeRemoteJudge
    assert len(created) == 3

    with pytest.raises(ValueError, match="비어 있을 수 없습니다"):
        register_material_judge("   ", factory)
    with pytest.raises(TypeError, match="호출 가능"):
        register_material_judge("bad_factory", "not-callable")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. 원격 판정기(fake_remote, source="remote_vlm") + select_candidates 기존 규칙
# ---------------------------------------------------------------------------


def test_remote_judge_relabels_yolo_other_and_uses_vlm_cache() -> None:
    settings = load_orchestrator_settings()
    remote = FakeRemoteJudge([("vinyl", "thin plastic film")])
    register_material_judge("fake_remote", lambda _p: remote)
    bridge = VisionBridge(vlm_policy="legacy", vlm_backend="fake_remote")

    other_obj = DetectedObject(9, "other", 0.90, 4.0, 13.0, 5.0, 8.0, 3.5, "yolo_v10", "unknown", 0.0)
    cache = {}
    log: list[str] = []

    first = select_candidates([other_obj], settings, bridge=bridge, crop_fn=_crop, vlm_cache=cache, log=log)
    second = select_candidates([other_obj], settings, bridge=bridge, crop_fn=_crop, vlm_cache=cache, log=log)

    assert len(remote.calls) == 1
    assert [(o.track_id, o.material, o.source) for o in first] == [(9, "vinyl", "remote_vlm")]
    assert [(o.track_id, o.material, o.source) for o in second] == [(9, "vinyl", "remote_vlm")]
    assert any("VLM 재라벨: other#9 → vinyl" in m for m in log)
    assert any("VLM 판정 재사용: other#9 → vinyl" in m for m in log)


def test_remote_judge_blocks_yolo_plastic_downgrade() -> None:
    settings = load_orchestrator_settings()
    remote = FakeRemoteJudge([("paper", '{"object_noun":"cup","material":"paper"}')])
    register_material_judge("fake_remote", lambda _p: remote)
    bridge = VisionBridge(vlm_policy="legacy", vlm_backend="fake_remote")

    low_plastic = DetectedObject(3, "plastic", 0.35, 0.0, 17.0, 4.2, 5.0, 8.4, "yolo_v10", "standing", 0.0)
    log: list[str] = []

    out = select_candidates([low_plastic], settings, bridge=bridge, crop_fn=_crop, log=log)

    assert len(remote.calls) == 1
    assert out == [low_plastic]
    assert out[0].material == "plastic" and out[0].source == "yolo_v10"
    assert any("VLM paper 하향 차단: plastic#3" in m for m in log)


@pytest.mark.parametrize(
    ("raw_response", "expected_count", "expected_note"),
    [
        ('{"object_noun":"scissors","material":"other"}', 0, "latent 이견 및 VLM 명시적 other"),
        ("other", 0, "latent 이견 및 VLM 명시적 other"),
        ("", 1, "YOLO 라벨 유지"),
        ("paper or plastic", 1, "YOLO 라벨 유지"),
    ],
)
def test_remote_judge_explicit_other_hold_on_latent_demotion(
    raw_response: str, expected_count: int, expected_note: str,
) -> None:
    settings = load_orchestrator_settings()
    remote = FakeRemoteJudge([("other", raw_response)])
    register_material_judge("fake_remote", lambda _p: remote)
    bridge = VisionBridge(vlm_policy="legacy", vlm_backend="fake_remote")

    demoted_plastic = DetectedObject(5, "plastic", 0.54, 0.0, 18.0, 4.5, 5.0, 8.4, "yolo_v10", "standing", 0.0)
    latent = SimpleNamespace(is_ood=True, material="other", mahalanobis=-22.0, probs_mat={"other": 0.9})
    ctx = RoundVLMInputs(VisualInputs(_crop(demoted_plastic)), "plastic", 0.54, latent=latent, latent_demoted=True)
    log: list[str] = []

    out = select_candidates(
        [demoted_plastic],
        settings,
        bridge=bridge,
        crop_fn=_crop,
        vlm_context_fn=lambda _o: ctx,
        log=log,
    )

    assert len(remote.calls) == 1
    assert len(out) == expected_count
    assert any(expected_note in m for m in log), log


def test_remote_judge_respects_vlm_override_never() -> None:
    settings = load_orchestrator_settings()
    remote = FakeRemoteJudge([("plastic", "rigid plastic")])
    register_material_judge("fake_remote", lambda _p: remote)
    bridge = VisionBridge(vlm_policy="legacy", vlm_backend="fake_remote")

    low_paper = DetectedObject(4, "paper", 0.30, 4.0, 13.0, 4.5, 5.0, 3.4, "yolo_v10", "mound", 0.0)
    log: list[str] = []

    out = select_candidates([low_paper], settings, bridge=bridge, crop_fn=_crop, vlm_override="never", log=log)

    assert out == [low_paper]
    assert any("불일치 → YOLO 라벨 유지(vlm_override=never)" in m for m in log)


# ---------------------------------------------------------------------------
# 4. 능력 속성 기반 분기(손목 2시점 / 토큰 점수 / 텍스트 생성)
# ---------------------------------------------------------------------------


def test_capability_based_wrist_view_dispatch_for_remote_judge() -> None:
    settings = load_orchestrator_settings()
    low_paper = DetectedObject(7, "paper", 0.30, 0.0, 16.0, 4.5, 5.0, 3.4, "yolo_v10", "mound", 0.0)
    wrist_img = np.full((24, 24, 3), 180, dtype=np.uint8)
    ctx = RoundVLMInputs(
        VisualInputs(_crop(low_paper)),
        "paper",
        0.30,
        hint="4.5x5.0x3.4cm",
        wrist_view=lambda: wrist_img,
    )

    wrist_judge = FakeRemoteWristJudge([("vinyl", '{"object_noun":"bag","material":"thin_plastic_film"}')])
    out_wrist = select_candidates(
        [low_paper],
        settings,
        bridge=VisionBridge(vlm_classifier=wrist_judge),
        crop_fn=_crop,
        vlm_context_fn=lambda _o: ctx,
    )
    assert len(wrist_judge.wrist_calls) == 1
    assert wrist_judge.wrist_calls[0] == ((24, 52, 3), "4.5x5.0x3.4cm")
    assert len(wrist_judge.calls) == 0
    assert [(o.material, o.source) for o in out_wrist] == [("vinyl", "remote_vlm")]

    top_only_judge = FakeRemoteJudge([("vinyl", "thin plastic film")])
    out_top = select_candidates(
        [low_paper],
        settings,
        bridge=VisionBridge(vlm_classifier=top_only_judge),
        crop_fn=_crop,
        vlm_context_fn=lambda _o: ctx,
    )
    assert len(top_only_judge.calls) == 1
    assert [(o.material, o.source) for o in out_top] == [("vinyl", "remote_vlm")]


def test_capability_based_policy_gating_for_logit_and_object_card() -> None:
    remote_plain = FakeRemoteJudge([("paper", "paper")])
    with pytest.raises(ValueError, match="supports_token_scores"):
        build_vlm_classifier("open_world_logit", Path("unused"), qwen=remote_plain)
    with pytest.raises(ValueError, match="generate_text"):
        build_vlm_classifier("card", Path("unused"), qwen=remote_plain)

    remote_logit = FakeTokenScoringRemoteJudge([("paper", "paper")])
    router = build_vlm_classifier("open_world_logit", Path("unused"), qwen=remote_logit)
    assert isinstance(router, HybridOODCascadeRouter)
    assert router.backend is remote_logit
    assert len(TOKENS) == 14

    card_cfg = load_object_card_config()
    carton_letter = next(c.letter for c in card_cfg.choices if c.name == "paper carton")
    remote_text = FakeTextGenRemoteJudge(carton_letter)
    card = build_vlm_classifier("card", Path("unused"), qwen=remote_text, config=card_cfg)
    assert isinstance(card, ObjectCardClassifier)
    res = card.classify_crop(Image.new("RGB", (32, 32), "gray"), hint="test")
    assert (res.label, res.object_name) == ("paper", "paper carton")
    assert len(remote_text.prompts) == 1

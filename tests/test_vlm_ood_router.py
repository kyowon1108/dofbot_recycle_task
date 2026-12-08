"""로짓·시각 프롬프트·캐스케이드 및 MLX 첫 토큰 프로토콜 검증."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dofbot_hybrid.qwen3_mlx_worker import score_tokens
from dofbot_hybrid.vlm_ood_router import TOKENS, CascadeInputs, HybridOODCascadeRouter, LogitOODCalibrator, VisualInputs


class FakeBackend:
    def __init__(self, tokens, yn=None):
        self.tokens = tokens
        self.yn = yn
        self.requests = []

    def score_first_token(self, image, prompt, candidates):
        self.requests.append((image.size, candidates))
        return self.tokens if candidates == TOKENS else self.yn


def test_worker_scores_first_token_not_generated_text():
    tokenizer = SimpleNamespace(
        encode=lambda text, **kw: {"A": [0], "a word": [2, 0]}[text],
        decode=lambda ids: str(ids[0]),
    )
    closed = []

    def stream():
        try:
            yield SimpleNamespace(text="무시", logprobs=np.array([-1.2, -3.0, -0.5, -4.0]))
            pytest.fail("두 번째 생성 스텝 사용 금지")
        finally:
            closed.append(True)

    result = score_tokens(stream(), tokenizer, ["A", "a word", 1])
    assert result["logprobs"] == {"A": -1.2, "a word": -0.5, "1": -3.0}
    assert result["top_tokens"][0]["id"] == 2
    assert closed == [True]


def test_worker_rejects_colliding_first_tokens():
    tokenizer = SimpleNamespace(encode=lambda text, **kw: [0])
    with pytest.raises(ValueError):
        score_tokens((SimpleNamespace(logprobs=np.array([-1.0])) for _ in range(1)), tokenizer, ["A", "B"])


@pytest.mark.parametrize(("kind", "expected", "calls"), [
    ("id", "plastic", 1), ("ood", "other", 1), ("border_yes", "plastic", 2), ("border_no", "other", 2),
    ("hard_no", "other", 2), ("hard_yes", "plastic", 2), ("agree", "plastic", 0), ("bg", "other", 0),
])
def test_router_routes_with_logits_and_latent(kind, expected, calls):
    scores = dict.fromkeys(TOKENS, -15.0)
    scores["G"] = -0.1
    scores["I"] = -0.4 if kind.startswith("border") else -7.0
    if kind == "ood":
        scores["I"], scores["G"] = -0.1, -7.0
    yes = kind.endswith("yes")
    backend = FakeBackend(scores, {"Yes": -0.2 if yes else -3.0, "No": -2.0 if yes else -0.1})
    router = HybridOODCascadeRouter(backend, maha_hard_ood=-20.0)
    crop = np.zeros((24, 24, 3), dtype=np.uint8)
    visual = VisualInputs(crop, np.zeros((48, 64, 3), dtype=np.uint8), (12, 12, 36, 36),
                          np.pad(np.ones((12, 12), dtype=np.uint8), 6))
    latent = None if kind not in ("agree", "bg", "hard_no", "hard_yes") else SimpleNamespace(
        material="plastic", is_ood=kind.startswith("hard"), is_bg_fp=kind == "bg",
        mahalanobis=-30.0 if kind.startswith("hard") else -5.0,
    )
    result, score = router.classify_visual(visual, latent=latent, yolo_material="plastic", yolo_conf=0.8)
    assert result.label == expected
    assert len(backend.requests) == calls
    if calls == 2:
        assert backend.requests[1] == ((24, 24), ("Yes", "No"))
        assert score.verified_yn_margin is not None


def test_composite_marks_global_and_keeps_local_mask_context():
    b = FakeBackend(dict.fromkeys(TOKENS, -1.0))
    crop = np.zeros((15, 16, 3), np.uint8)
    mask = np.zeros((15, 16), np.uint8)
    mask[4:10, 4:10] = 1
    visual = VisualInputs(crop, np.zeros((30, 32, 3), np.uint8), (8, 8, 24, 23), mask, (2.0, 3.0, 4.0))
    image, _ = HybridOODCascadeRouter(b).builder.build(visual)
    colors = np.asarray(image).reshape(-1, 3)
    assert (colors[:, 0] > 200).any() and (colors[:, 1] > 170).any()
    assert (colors == (114, 114, 114)).all(axis=1).any()


def test_position_prior_subtraction_changes_winning_bucket():
    logprobs = dict.fromkeys(TOKENS, -30.0)
    logprobs.update(A=-0.5, B=-0.6, I=-1.0)
    directional_prior = LogitOODCalibrator.estimate_prior([logprobs] * 3)
    assert directional_prior["A"] > directional_prior["N"]
    plain = LogitOODCalibrator().evaluate(logprobs)
    adjusted = LogitOODCalibrator(prior_bias={"A": 1.5}).evaluate(logprobs)
    assert plain.top_id_label == "paper_sheet"
    assert adjusted.top_id_label == "paper_carton"
    assert adjusted.lse_margin < plain.lse_margin


def test_id_calibration_uses_finite_sample_lower_ranks():
    fitted = LogitOODCalibrator().with_id_calibration(list(range(19, -1, -1)), reject_alpha=0.1, accept_alpha=0.2)
    assert (fitted.tau_reject, fitted.tau_accept) == (1, 3)
    with pytest.raises(ValueError):
        LogitOODCalibrator().with_id_calibration([2.0, 3.0], reject_alpha=0.03, accept_alpha=0.1)


def test_select_candidates_does_not_rescue_vetoed_high_confidence_object():
    from dofbot_hybrid.orch_settings import load_orchestrator_settings
    from dofbot_hybrid.stage_select import select_candidates
    from dofbot_hybrid.vision_bridge import DetectedObject, VisionBridge

    obj = DetectedObject(1, "plastic", 0.98, 0.0, 15.0, 4.0, 5.0, 6.0, "yolo_v10")
    scene = [obj]
    crop = np.zeros((20, 20, 3), np.uint8)
    logits = dict.fromkeys(TOKENS, -15.0)
    logits["I"] = 0.0
    backend = FakeBackend(logits)
    bridge = VisionBridge(vlm_classifier=HybridOODCascadeRouter(backend), vlm_policy="open_world_logit")
    latent = SimpleNamespace(material="other", is_ood=True, is_bg_fp=False, mahalanobis=-22.0)
    context = CascadeInputs(VisualInputs(crop), obj.material, obj.confidence, latent)
    selected = select_candidates(scene, load_orchestrator_settings(), bridge=bridge, vlm_context_fn=lambda _: context)
    assert selected == []
    assert scene == [obj] and len(backend.requests) == 1

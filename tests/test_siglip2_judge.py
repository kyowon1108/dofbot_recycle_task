"""Test2 전용 SigLIP2 NegLabel LSE 2단 재질 판정기 단위·계약 테스트.

네트워크·Pi·로봇팔·대형 가중치 적재 없이 오프라인 대역으로 계약·분기·폴백·CLI 배선을 검증한다.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config
from dofbot_hybrid.material_classifier import LocalVLMClassifier, MaterialJudge, VLMResult
from dofbot_hybrid.object_card import (
    MATERIAL_JUDGE_FACTORIES,
    VLM_BACKENDS,
    build_base_classifier,
    build_vlm_classifier,
)
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.siglip2_judge import (
    SigLIP2MaterialJudge,
    SigLIP2Score,
    compute_neglabel_lse,
    load_siglip2_judge_config,
)
from dofbot_hybrid.stage_select import RoundVLMInputs, select_candidates
from dofbot_hybrid.vision_bridge import DetectedObject, VisionBridge
from dofbot_hybrid.vlm_visual_prompt import VisualInputs

CROP_BGR = np.full((64, 64, 3), 128, dtype=np.uint8)
RUN_REAL_ROUND_PATH = PACKAGE_ROOT / "scripts" / "run_real_round.py"


class _SpyFallbackJudge(LocalVLMClassifier):
    judge_id = "spy_qwen3"

    def __init__(self, label: str = "paper", raw: str | None = "paper") -> None:
        super().__init__()
        self.label = label
        self.raw = raw
        self.calls: list[str] = []
        self.closed = False

    def classify_crop(self, image_bgr, hint: str = "") -> VLMResult:
        self.calls.append(hint)
        return VLMResult(self.label, self.raw, None, 12.3, "local_vlm", reason="spy_fallback")  # type: ignore[arg-type]

    def close(self) -> None:
        self.closed = True


@pytest.fixture(scope="module")
def rrr():
    spec = importlib.util.spec_from_file_location("run_real_round_siglip2_under_test", RUN_REAL_ROUND_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vision_config_has_siglip2_pure_clip_defaults() -> None:
    vision_cfg = load_json_config("vision.json")
    assert vision_cfg["latent_vlm_escalation"]["plastic_enabled"] is False
    # 2026-12-10 사용자 지시로 기본 모델은 openai_clip. SigLIP2 프리셋 값은 이름으로 골라 그대로 검사한다.
    assert load_siglip2_judge_config(vision_cfg).model_key == "openai_clip"
    cfg = load_siglip2_judge_config(vision_cfg, model="siglip2")
    assert cfg.enabled is True
    assert cfg.model_key == "siglip2"
    assert cfg.model_name == "ViT-B-16-SigLIP2-256"
    assert cfg.pretrained == "webli"
    assert cfg.offline_only is True
    assert cfg.fallback_backend is None
    assert cfg.ambiguous_policy == "clip_argmax"
    assert cfg.tau_lse == pytest.approx(0.1)
    assert cfg.tau_reject == pytest.approx(0.468591)
    assert cfg.tau_accept == pytest.approx(0.572969)
    assert "metal_tool" in cfg.explicit_other_buckets


def test_model_selection_switches_to_openai_clip_by_key_or_tag() -> None:
    vision_cfg = load_json_config("vision.json")
    cfg_key = load_siglip2_judge_config(vision_cfg, model="openai_clip")
    assert cfg_key.model_key == "openai_clip"
    # QuickGELU 구성(2026-12-10 연결 버그 수정)과 그 모델로 다시 보정한 문턱
    assert cfg_key.model_name == "ViT-B-16-quickgelu"
    assert cfg_key.pretrained == "openai"
    assert cfg_key.score_mode == "softmax_sum"
    assert cfg_key.softmax_scale == pytest.approx(100.0)
    assert cfg_key.none_reject_threshold == pytest.approx(0.65)
    assert cfg_key.accept_prob_min == pytest.approx(0.55)
    assert cfg_key.tta_views == 4
    assert cfg_key.mask_crop_enabled is False  # 2026-12-12 사용자 결정: 사각형 크롭(윤곽 크롭 기능은 유지, 설정으로 끔)
    assert cfg_key.mask_bg_val == 114
    assert cfg_key.mask_pad_frac == pytest.approx(0.15)
    assert cfg_key.mask_dilate_px == 4
    assert cfg_key.tau_lse == pytest.approx(0.05)
    assert cfg_key.tau_reject == pytest.approx(0.6335)
    assert cfg_key.tau_accept == pytest.approx(0.9065)
    assert cfg_key.min_material_margin == pytest.approx(0.15)
    # 모델별 문구 패치는 OpenAI CLIP에만 적용되고 SigLIP2 문구는 그대로다.
    assert cfg_key.id_bucket_phrases["rigid_container"][-1] == "smooth glossy white rigid plastic surface"
    assert load_siglip2_judge_config(vision_cfg, model="siglip2").id_bucket_phrases["rigid_container"][-1] != (
        "smooth glossy white rigid plastic surface"
    )
    assert load_siglip2_judge_config(vision_cfg, model="siglip2").score_mode == "max_sim"
    assert load_siglip2_judge_config(vision_cfg, model="siglip2").mask_crop_enabled is False

    # `model_name:pretrained` 문자열로도 동일 프리셋 선택 가능
    cfg_tag = load_siglip2_judge_config(vision_cfg, model="ViT-B-16-quickgelu:openai")
    assert cfg_tag == cfg_key

    # vision.json의 siglip2_judge.model 키만 바꿔도 build_base_classifier가 같은 MaterialJudge로 OpenAI CLIP을 선택한다.
    swapped = dict(vision_cfg)
    swapped["siglip2_judge"] = {**vision_cfg["siglip2_judge"], "model": "openai_clip"}
    with patch("dofbot_hybrid.siglip2_judge.load_json_config", return_value=swapped):
        judge = build_base_classifier(Path("/nonexistent"), backend="siglip2_cascade")
    assert isinstance(judge, SigLIP2MaterialJudge)
    assert isinstance(judge, MaterialJudge)
    assert judge.judge_id == "siglip2_cascade"
    assert judge.config.model_key == "openai_clip"
    assert judge.config.model_name == "ViT-B-16-quickgelu"
    assert judge.config.pretrained == "openai"

    with pytest.raises(ValueError, match="siglip2_judge.model"):
        load_siglip2_judge_config(vision_cfg, model="nonexistent_model")


def test_config_validation_rejects_invalid_thresholds() -> None:
    base = dict(load_json_config("vision.json")["siglip2_judge"])
    with pytest.raises(ValueError, match="tau_lse"):
        load_siglip2_judge_config({**base, "tau_lse": 0.0})
    with pytest.raises(ValueError, match="tau_reject"):
        load_siglip2_judge_config({**base, "tau_reject": 0.9, "tau_accept": 0.5})


def test_registry_and_protocol_contract_keep_vlm_backends_unchanged() -> None:
    assert set(VLM_BACKENDS) == {"qwen25_3b", "qwen3_mlx_8b"}
    assert "siglip2_cascade" in MATERIAL_JUDGE_FACTORIES
    judge = build_base_classifier(Path("/nonexistent"), backend="siglip2_cascade")
    assert isinstance(judge, SigLIP2MaterialJudge)
    assert isinstance(judge, MaterialJudge)
    assert judge.judge_id == "siglip2_cascade"
    assert judge.supports_wrist_views is False
    assert judge.supports_token_scores is False
    wrapped = build_vlm_classifier("legacy", Path("/nonexistent"), backend="siglip2_cascade")
    assert isinstance(wrapped, SigLIP2MaterialJudge)


def test_compute_neglabel_lse_math_matches_expected() -> None:
    id_names = ("paper_sheet", "plastic_bag", "pet_bottle")
    ood_names = ("metal_tool", "empty_background")
    id_buckets = {"paper_sheet": "paper", "plastic_bag": "vinyl", "pet_bottle": "plastic"}
    id_text = np.eye(5, dtype=np.float32)[:3]
    ood_text = np.eye(5, dtype=np.float32)[3:]
    # paper_sheet과 강하게 일치하는 임베딩
    img_emb = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sc = compute_neglabel_lse(img_emb, id_names, id_text, ood_names, ood_text, id_buckets, tau_lse=0.1)  # type: ignore[arg-type]
    assert sc.pred_material == "paper"
    assert sc.top_id_bucket == "paper_sheet"
    assert sc.material_margin == pytest.approx(1.0)
    assert sc.lse_score > 9.0


def test_three_branch_decision_accept_reject_ambiguous() -> None:
    cfg = load_siglip2_judge_config(model="siglip2")
    fb = _SpyFallbackJudge(label="vinyl", raw="vinyl")

    # 1) 확실 수용 -> fallback 미호출
    j_acc = SigLIP2MaterialJudge(
        config=cfg,
        fallback=fb,
        score_fn=lambda _img: SigLIP2Score("plastic", cfg.tau_accept + 0.1, 0.05, "pet_bottle", "metal_tool", {"paper": 0.1, "vinyl": 0.1, "plastic": 0.3}),
    )
    r_acc = j_acc.classify_crop(CROP_BGR, hint="h1")
    assert r_acc.label == "plastic"
    assert r_acc.raw_response == "plastic"
    assert r_acc.source == "local_vlm"
    assert r_acc.reason is not None and r_acc.reason.startswith("siglip2_accept:")
    assert fb.calls == []

    # 2) 공구 부정 앵커 승리 -> 명시적 other(raw_response="other"), fallback 미호출
    j_rej = SigLIP2MaterialJudge(
        config=cfg,
        fallback=fb,
        score_fn=lambda _img: SigLIP2Score("paper", cfg.tau_reject - 0.2, 0.02, "paper_sheet", "metal_tool", {"paper": 0.1, "vinyl": 0.08, "plastic": 0.05}),
    )
    r_rej = j_rej.classify_crop(CROP_BGR, hint="h2")
    assert r_rej.label == "other"
    assert r_rej.raw_response == "other"
    assert r_rej.reason is not None and r_rej.reason.startswith("siglip2_ood_reject:metal_tool")
    assert fb.calls == []

    # 3) 애매 구간(fallback 정책) -> 기존 Qwen3 폴백 위임
    cfg_fb = replace(cfg, fallback_backend="qwen3_mlx_8b", ambiguous_policy="fallback")
    mid = 0.5 * (cfg_fb.tau_reject + cfg_fb.tau_accept)
    j_mid = SigLIP2MaterialJudge(
        config=cfg_fb,
        fallback=fb,
        score_fn=lambda _img: SigLIP2Score("paper", mid, 0.05, "paper_sheet", "metal_tool", {"paper": 0.2, "vinyl": 0.15, "plastic": 0.1}),
    )
    r_mid = j_mid.classify_crop(CROP_BGR, hint="h3")
    assert r_mid.label == "vinyl"
    assert r_mid.reason == "spy_fallback"
    assert fb.calls == ["h3"]

    # 3-b) 애매 구간(순수 CLIP clip_argmax 정책) -> VLM 폴백 없이 CLIP argmax 즉시 반환
    j_pure = SigLIP2MaterialJudge(
        config=replace(cfg, fallback_backend=None, ambiguous_policy="clip_argmax"),
        fallback=fb,
        score_fn=lambda _img: SigLIP2Score("paper", mid, 0.05, "paper_sheet", "metal_tool", {"paper": 0.2, "vinyl": 0.15, "plastic": 0.1}),
    )
    r_pure, sc_pure = j_pure.classify_with_score(CROP_BGR, hint="h_pure")
    assert r_pure.label == "paper"
    assert r_pure.reason is not None and r_pure.reason.startswith("siglip2_clip_argmax:")
    assert sc_pure is not None and sc_pure.pred_material == "paper"
    assert fb.calls == ["h3"]  # 폴백 미호출

    # 4) min_material_margin 미달(fallback 정책) -> 애매 처리로 폴백 위임
    cfg_margin = replace(cfg_fb, min_material_margin=0.05)
    j_m = SigLIP2MaterialJudge(
        config=cfg_margin,
        fallback=fb,
        score_fn=lambda _img: SigLIP2Score("paper", cfg.tau_accept + 0.2, 0.01, "paper_sheet", "metal_tool", {"paper": 0.2, "vinyl": 0.19, "plastic": 0.1}),
    )
    r_m = j_m.classify_crop(CROP_BGR, hint="h4")
    assert r_m.label == "vinyl"
    assert fb.calls == ["h3", "h4"]


def test_lazy_load_and_load_failure_falls_back_without_crashing(caplog: pytest.LogCaptureFixture) -> None:
    cfg = load_siglip2_judge_config()
    fb = _SpyFallbackJudge(label="paper", raw="paper")
    judge = SigLIP2MaterialJudge(config=cfg, fallback=fb)

    load_calls = 0

    def _boom() -> None:
        nonlocal load_calls
        load_calls += 1
        raise RuntimeError("offline cache missing")

    assert judge._backend is not None
    judge._backend.load = _boom  # type: ignore[method-assign]

    # load() 호출만으로는 지연 로드 원칙상 백엔드를 로드하지 않는다.
    judge.load()
    assert load_calls == 0

    # 첫 classify_crop()에서 로드 실패 -> 경고 로그 후 fallback으로 위임(예외 없음)
    with caplog.at_level(logging.WARNING):
        res1 = judge.classify_crop(CROP_BGR, hint="first")
        res2 = judge.classify_crop(CROP_BGR, hint="second")

    assert load_calls == 1
    assert res1.label == "paper"
    assert res2.label == "paper"
    assert fb.calls == ["first", "second"]
    assert any("SigLIP2 가중치 로드 실패" in rec.message for rec in caplog.records)

    judge.close()
    assert fb.closed is True


def test_stage_select_preserves_hold_demoted_other_and_plastic_veto() -> None:
    cfg = load_siglip2_judge_config(model="siglip2")
    settings = load_orchestrator_settings()

    # Case 1: latent OOD 강등된 공구(YOLO paper) -> SigLIP2가 명시적 other 반환 -> hold_demoted_other로 제외
    tool_as_paper = DetectedObject(1, "paper", 0.90, 0.0, 18.0, 5.0, 8.0, 2.5, "yolo_v10", "flat", 0.0)
    j_tool = SigLIP2MaterialJudge(
        config=cfg,
        score_fn=lambda _img: SigLIP2Score("paper", cfg.tau_reject - 0.5, 0.1, "paper_sheet", "metal_tool", {"paper": 0.1, "vinyl": 0.0, "plastic": 0.0}),
    )
    bridge_tool = VisionBridge(vlm_classifier=j_tool)
    notes_tool: list[str] = []
    out_tool = select_candidates(
        [tool_as_paper],
        settings,
        bridge=bridge_tool,
        crop_fn=lambda _o: CROP_BGR,
        log=notes_tool,
        vlm_context_fn=lambda _o: RoundVLMInputs(
            VisualInputs(CROP_BGR),
            "paper",
            0.90,
            latent=SimpleNamespace(material="paper", is_ood=True, is_bg_fp=False, probs_mat={"paper": 0.8, "vinyl": 0.1, "plastic": 0.05, "other": 0.05}),
            latent_demoted=True,
        ),
    )
    assert out_tool == []
    assert any("VLM 명시적 other" in n for n in notes_tool)

    # Case 2: YOLO plastic 강등 시 SigLIP2가 paper를 반환해도 plastic_veto로 하향 차단
    plastic_obj = DetectedObject(2, "plastic", 0.40, 2.0, 18.0, 5.0, 5.0, 6.0, "yolo_v10", "standing", 0.0)
    j_paper = SigLIP2MaterialJudge(
        config=cfg,
        score_fn=lambda _img: SigLIP2Score("paper", cfg.tau_accept + 0.5, 0.2, "paper_sheet", "metal_tool", {"paper": 0.4, "vinyl": 0.1, "plastic": 0.2}),
    )
    bridge_pl = VisionBridge(vlm_classifier=j_paper)
    notes_pl: list[str] = []
    out_pl = select_candidates(
        [plastic_obj],
        settings,
        bridge=bridge_pl,
        crop_fn=lambda _o: CROP_BGR,
        log=notes_pl,
    )
    assert len(out_pl) == 1
    assert out_pl[0].material == "plastic"
    assert any("하향 차단" in n for n in notes_pl)


def test_run_real_round_cli_test2_siglip2_is_strictly_test2_only(rrr) -> None:
    # Task1 기본 경로는 vlm_backend=None (무-VLM, CLIP도 로드하지 않음)
    args_t1 = rrr._parse_args(["--approved"])
    assert args_t1.proposal_backend == "yolo"
    assert args_t1.test2_siglip2 is False
    assert rrr._build_bridge(args_t1).vlm_backend is None

    # --test2 기본은 test2_proposal_backend=yolo_clip + siglip2_cascade (순수 CLIP)
    args_t2 = rrr._parse_args(["--approved", "--test2"])
    assert args_t2.proposal_backend == "yolo_clip"
    bridge_t2 = rrr._build_bridge(args_t2)
    assert bridge_t2.vlm_backend == "siglip2_cascade"
    assert isinstance(bridge_t2.ensure_vlm_classifier(), SigLIP2MaterialJudge)

    # --clip-model openai_clip 지정 시 OpenAI CLIP 프리셋으로 전환
    args_t2_oa = rrr._parse_args(["--approved", "--test2", "--clip-model", "openai_clip"])
    bridge_oa = rrr._build_bridge(args_t2_oa)
    clf_oa = bridge_oa.ensure_vlm_classifier()
    assert isinstance(clf_oa, SigLIP2MaterialJudge)
    assert clf_oa.config.model_key == "openai_clip"

    # --test2 없이 --test2-siglip2 / --clip-model 단독 사용은 거부
    with pytest.raises(SystemExit):
        rrr._parse_args(["--approved", "--test2-siglip2"])
    with pytest.raises(SystemExit):
        rrr._parse_args(["--approved", "--clip-model", "openai_clip"])

    # vision.json siglip2_judge.enabled=False이면 --test2-siglip2 미지정 시 vlm_backend=None
    cfg_disabled = dict(load_json_config("vision.json"))
    cfg_disabled["siglip2_judge"] = {**cfg_disabled["siglip2_judge"], "enabled": False}
    with patch.object(rrr, "load_json_config", return_value=cfg_disabled):
        assert rrr._build_bridge(args_t1).vlm_backend is None
        assert rrr._build_bridge(args_t2).vlm_backend is None
        args_t2_sig = rrr._parse_args(["--approved", "--test2", "--test2-siglip2"])
        assert rrr._build_bridge(args_t2_sig).vlm_backend == "siglip2_cascade"

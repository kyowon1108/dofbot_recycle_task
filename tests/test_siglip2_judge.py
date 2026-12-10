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


def test_vision_config_has_disabled_siglip2_block_with_dev_values() -> None:
    vision_cfg = load_json_config("vision.json")
    assert vision_cfg["latent_vlm_escalation"]["plastic_enabled"] is False
    cfg = load_siglip2_judge_config(vision_cfg)
    assert cfg.enabled is False
    assert cfg.model_key == "siglip2"
    assert cfg.model_name == "ViT-B-16-SigLIP2-256"
    assert cfg.pretrained == "webli"
    assert cfg.offline_only is True
    assert cfg.tau_lse == pytest.approx(0.1)
    assert cfg.tau_reject == pytest.approx(0.468591)
    assert cfg.tau_accept == pytest.approx(0.572969)
    assert "metal_tool" in cfg.explicit_other_buckets


def test_model_selection_switches_to_openai_clip_by_key_or_tag() -> None:
    vision_cfg = load_json_config("vision.json")
    cfg_key = load_siglip2_judge_config(vision_cfg, model="openai_clip")
    assert cfg_key.model_key == "openai_clip"
    assert cfg_key.model_name == "ViT-B-16"
    assert cfg_key.pretrained == "openai"
    assert cfg_key.tau_lse == pytest.approx(0.05)
    assert cfg_key.tau_reject == pytest.approx(0.522877)
    assert cfg_key.tau_accept == pytest.approx(0.735048)

    # `model_name:pretrained` 문자열로도 동일 프리셋 선택 가능
    cfg_tag = load_siglip2_judge_config(vision_cfg, model="ViT-B-16:openai")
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
    assert judge.config.model_name == "ViT-B-16"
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
    cfg = load_siglip2_judge_config()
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

    # 3) 애매 구간 -> 기존 Qwen3 폴백 위임
    mid = 0.5 * (cfg.tau_reject + cfg.tau_accept)
    j_mid = SigLIP2MaterialJudge(
        config=cfg,
        fallback=fb,
        score_fn=lambda _img: SigLIP2Score("paper", mid, 0.05, "paper_sheet", "metal_tool", {"paper": 0.2, "vinyl": 0.15, "plastic": 0.1}),
    )
    r_mid = j_mid.classify_crop(CROP_BGR, hint="h3")
    assert r_mid.label == "vinyl"
    assert r_mid.reason == "spy_fallback"
    assert fb.calls == ["h3"]

    # 4) min_material_margin 미달 -> 애매 처리로 폴백 위임
    cfg_margin = replace(cfg, min_material_margin=0.05)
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
    cfg = load_siglip2_judge_config()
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
    # Task1 기본 경로는 vlm_backend=None (1비트도 불변)
    args_t1 = rrr._parse_args(["--approved"])
    assert args_t1.test2_siglip2 is False
    assert rrr._build_bridge(args_t1).vlm_backend is None

    # --test2만 지정하고 --test2-siglip2 미지정이면 vision.json enabled=false라 기존 경로 유지
    args_t2 = rrr._parse_args(["--approved", "--test2"])
    assert args_t2.test2_siglip2 is False
    assert rrr._build_bridge(args_t2).vlm_backend is None

    # --test2 없이 --test2-siglip2 단독 사용은 거부
    with pytest.raises(SystemExit):
        rrr._parse_args(["--approved", "--test2-siglip2"])

    # --test2 --test2-siglip2 지정 시에만 siglip2_cascade 연결
    args_t2_sig = rrr._parse_args(["--approved", "--test2", "--test2-siglip2"])
    assert args_t2_sig.test2_siglip2 is True
    bridge = rrr._build_bridge(args_t2_sig)
    assert bridge.vlm_backend == "siglip2_cascade"
    assert isinstance(bridge.ensure_vlm_classifier(), SigLIP2MaterialJudge)

    # vision.json siglip2_judge.enabled=True라도 Task1(--test2 없음)에서는 절대 켜지지 않음
    cfg_enabled = dict(load_json_config("vision.json"))
    cfg_enabled["siglip2_judge"] = {**cfg_enabled["siglip2_judge"], "enabled": True}
    with patch.object(rrr, "load_json_config", return_value=cfg_enabled):
        assert rrr._build_bridge(args_t1).vlm_backend is None
        assert rrr._build_bridge(args_t2).vlm_backend == "siglip2_cascade"

"""Test2 `yolo_clip` 검출기의 CLIP 단독 재질 판정 단계 단위 테스트.

가짜 판정기를 주입해 네트워크·Pi·로봇팔·대형 가중치 없이 검증한다(마지막 두 테스트만 로컬 캐시 가중치를 쓰고, 없으면 건너뛴다).
- 수용·애매·other 판정별 재질·신뢰도·source, 원래 YOLO 값 보존, 컵 관측 정리
- YOLOE 잔여의 other 유지 버킷·소형 잡음 제외
- 판정기 예외·점수 없음·마감 초과·Task1 규격 물체·enabled=false → 검출기 결과 그대로
- stage_select._resolve_materials가 검출기 결과를 의도대로 흘리는지(수정 없이 읽은 규칙을 고정)
- 팩토리의 Task1 규격 덮어쓰기 끄기, OpenAI CLIP QuickGELU 구성
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pytest

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config
from dofbot_hybrid.live_detector import DetectionBatch
from dofbot_hybrid.material_classifier import VLMResult
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.perception.detectors import _BATCH_ITEM_FIELDS, YoloSceneDetector
from dofbot_hybrid.perception.yolo_clip_backend import (
    MaterialJudgeConfig,
    YoloClipConfig,
    YoloClipSceneDetector,
    load_yolo_clip_config,
)
from dofbot_hybrid.siglip2_judge import load_siglip2_judge_config
from dofbot_hybrid.stage_select import _resolve_materials
from dofbot_hybrid.vision_bridge import DetectedObject

KEEP = ("metal_tool", "stationery", "tape_or_cable", "wood_ceramic_glass", "electronics", "empty_background")


def _crop(tag: int) -> np.ndarray:
    return np.full((40, 40, 3), tag, dtype=np.uint8)


def _score(pred: str, lse: float, top_ood: str = "empty_background") -> SimpleNamespace:
    return SimpleNamespace(pred_material=pred, lse_score=lse, material_margin=0.05, top_id_bucket="x",
                           top_ood_bucket=top_ood, material_scores={})


def _res(label: str, reason: str) -> VLMResult:
    return VLMResult(label, None, None, 20.0, "local_vlm", reason=reason)


class _FakeJudge:
    """크롭 첫 픽셀 값으로 미리 정한 (VLMResult, score)를 돌려준다."""

    def __init__(self, table: Dict[int, object]) -> None:
        self.table = table
        self.calls: List[int] = []
        self.config = SimpleNamespace(model_key="openai_clip")

    def classify_with_score(self, crop_bgr):
        tag = int(np.asarray(crop_bgr)[0, 0, 0])
        self.calls.append(tag)
        out = self.table[tag]
        if isinstance(out, Exception):
            raise out
        return out


class _FakeYoloScene(YoloSceneDetector):
    def __init__(self, batch: DetectionBatch) -> None:
        self._batch = batch
        self.detector = SimpleNamespace(state_judge=None, latent_assist_cfg={}, posture_history_cfg={"decision_frames": 1})

    def detect(self, frame_bgr, **kwargs) -> DetectionBatch:
        return self._batch

    def reset_history(self) -> None:
        pass

    def close(self) -> None:
        pass


class _EmptyYoloe:
    def propose(self, *args, **kwargs):
        return [], 0.0


def _cfg(**kw) -> YoloClipConfig:
    base = dict(enabled=True, other_keep_buckets=KEEP)
    base.update(kw)
    return YoloClipConfig(material_judge=MaterialJudgeConfig(**base))


def _detector(judge, cfg=None, batch=None) -> YoloClipSceneDetector:
    batch = batch or DetectionBatch(objects=[], boxes_px={}, crops_bgr={})
    return YoloClipSceneDetector(_FakeYoloScene(batch), config=cfg or _cfg(), yoloe_proposer=_EmptyYoloe(),
                                 material_judge=judge)


def _fields(crops: Dict[int, np.ndarray]) -> Dict[str, Dict[int, object]]:
    f: Dict[str, Dict[int, object]] = {name: {} for name in _BATCH_ITEM_FIELDS}
    f["crops_bgr"].update(crops)
    return f


# 휴지(YOLO plastic 0.93) / 컵(YOLO plastic 0.90) / 종이공(YOLO paper 0.88)
TISSUE = DetectedObject(1, "plastic", 0.93, 0.0, 17.0, 5.0, 6.0, 4.4, "yolo_v10", "lying", 10.0)
CUP = DetectedObject(2, "plastic", 0.90, 8.0, 18.0, 5.5, 7.0, 5.5, "yolo_v10", "lying", 0.0)
BALL = DetectedObject(3, "paper", 0.88, -8.0, 18.0, 4.5, 5.0, 3.4, "yolo_v10", "mound", 0.0)


def test_accept_relabels_and_keeps_raw_yolo_evidence() -> None:
    judge = _FakeJudge({
        11: (_res("paper", "siglip2_accept:paper"), _score("paper", 2.5)),
        12: (_res("plastic", "siglip2_accept:plastic"), _score("plastic", 2.2)),
    })
    det = _detector(judge)
    f = _fields({1: _crop(11), 2: _crop(12)})
    f["cup_observations"][1] = "old_cup"
    f["rim_hints_cm"][1] = (1.0, 2.0)
    out, notes, judged = det._judge_materials([TISSUE, CUP], f, frozenset())
    assert judged == {1, 2}
    tissue, cup = out
    assert tissue.material == "paper" and tissue.source == "local_vlm"
    assert tissue.confidence == pytest.approx(0.93)  # max(원래 0.93, 하한 0.6)
    assert tissue.posture == "mound" and tissue.height_cm <= 4.8  # paper 규칙으로 다시 추정
    assert f["raw_material_evidence"][1] == ("plastic", pytest.approx(0.93))
    assert 1 not in f["cup_observations"] and 1 not in f["rim_hints_cm"]
    assert cup.material == "plastic" and cup.source == "local_vlm" and cup.confidence == pytest.approx(0.90)
    assert any("수용 #1 plastic→paper" in n for n in notes)


def test_accept_raises_low_yolo_conf_to_floor() -> None:
    judge = _FakeJudge({13: (_res("paper", "siglip2_accept:paper"), _score("paper", 2.0))})
    low = DetectedObject(4, "paper", 0.56, 0.0, 20.0, 4.0, 4.0, 3.0, "yolo_v10", "mound", 0.0)
    out, _, _ = _detector(judge)._judge_materials([low], _fields({4: _crop(13)}), frozenset())
    assert out[0].confidence == pytest.approx(0.6)


def test_argmax_and_primary_other_become_low_confidence_material() -> None:
    judge = _FakeJudge({
        21: (_res("vinyl", "siglip2_clip_argmax:vinyl"), _score("vinyl", 1.0)),
        22: (_res("other", "siglip2_ood_reject:metal_tool"), _score("plastic", -1.5, "metal_tool")),
    })
    out, _, judged = _detector(judge)._judge_materials([TISSUE, CUP], _fields({1: _crop(21), 2: _crop(22)}), frozenset())
    assert judged == {1, 2}
    assert out[0].material == "vinyl" and out[0].confidence == pytest.approx(0.45)
    # YOLO 1차 물체는 CLIP이 other라고 해도 지우지 않고 최고 점수 재질 + 낮은 신뢰도로 둔다.
    assert out[1].material == "plastic" and out[1].confidence == pytest.approx(0.45) and out[1].source == "local_vlm"


def test_residual_other_keep_bucket_and_guess() -> None:
    resid_tool = DetectedObject(5, "other", 0.40, 3.0, 22.0, 6.0, 9.0, 3.0, "open_world", "unknown", 0.0)
    resid_bag = DetectedObject(6, "other", 0.42, -3.0, 22.0, 6.0, 8.0, 3.0, "open_world", "unknown", 0.0)
    judge = _FakeJudge({
        31: (_res("other", "siglip2_ood_reject:metal_tool"), _score("plastic", -1.4, "metal_tool")),
        32: (_res("other", "siglip2_ood_reject:empty_background"), _score("vinyl", -0.1, "empty_background")),
    })
    keep_only_tools = _cfg(other_keep_buckets=("metal_tool",))
    f = _fields({5: _crop(31), 6: _crop(32)})
    f["raw_material_evidence"][5] = ("other", 0.40)
    f["raw_material_evidence"][6] = ("other", 0.42)
    out, _, _ = _detector(judge, keep_only_tools)._judge_materials([resid_tool, resid_bag], f, frozenset({5, 6}))
    assert out[0].material == "other" and out[0].source == "open_world"  # 공구 버킷 → other 유지
    assert out[1].material == "vinyl" and out[1].confidence == pytest.approx(0.45)  # 목록 밖 버킷 → 최고 점수 재질
    assert f["raw_material_evidence"][6] == ("other", pytest.approx(0.42))


def test_residual_small_noise_is_not_judged() -> None:
    tiny = DetectedObject(7, "other", 0.40, 0.0, 22.0, 2.0, 2.8, 1.5, "open_world", "unknown", 0.0)
    judge = _FakeJudge({})
    out, notes, judged = _detector(judge)._judge_materials([tiny], _fields({7: _crop(41)}), frozenset({7}))
    assert out == [tiny] and judged == set() and judge.calls == []
    assert any("소형 잡음" in n for n in notes)


def test_failures_keep_detector_result() -> None:
    judge = _FakeJudge({
        51: RuntimeError("mps down"),
        52: (_res("other", "siglip2_load_failed"), None),
    })
    out, _, judged = _detector(judge)._judge_materials([TISSUE, CUP], _fields({1: _crop(51), 2: _crop(52)}), frozenset())
    assert out == [TISSUE, CUP] and judged == set()


def test_known_object_and_deadline_skip() -> None:
    pack = DetectedObject(8, "paper", 0.9, 0.0, 20.0, 5.0, 3.5, 12.0, "yolo_v10", "standing", 0.0, "paper_pack")
    judge = _FakeJudge({61: (_res("vinyl", "siglip2_accept:vinyl"), _score("vinyl", 2.0))})
    det = _detector(judge)
    out, _, _ = det._judge_materials([pack], _fields({8: _crop(61)}), frozenset())
    assert out == [pack] and judge.calls == []
    det.set_deadline(time.monotonic() - 1.0)
    out, notes, _ = det._judge_materials([TISSUE], _fields({1: _crop(61)}), frozenset())
    assert out == [TISSUE] and judge.calls == [] and any("마감 초과" in n for n in notes)


def test_disabled_or_no_judge_keeps_previous_behaviour() -> None:
    judge = _FakeJudge({71: (_res("paper", "siglip2_accept:paper"), _score("paper", 2.5))})
    batch = DetectionBatch(objects=[TISSUE], boxes_px={1: (0, 0, 40, 40)}, crops_bgr={1: _crop(71)})
    frame = np.full((972, 1296, 3), 30, dtype=np.uint8)
    off = _detector(judge, _cfg(enabled=False), batch).detect(frame)
    assert off.objects[0].material == "plastic" and off.objects[0].source == "yolo_v10" and judge.calls == []
    none = _detector(None, _cfg(), batch).detect(frame)
    assert none.objects[0].material == "plastic"
    on = _detector(judge, _cfg(), batch).detect(frame)
    assert on.objects[0].material == "paper" and on.objects[0].source == "local_vlm"
    assert on.raw_material_evidence[1] == ("plastic", pytest.approx(0.93))
    assert any("CLIP(openai_clip) 재질 판정: 1/1" in n for n in on.latent_notes)


class _FakeBridge:
    """stage_select가 저신뢰 물체를 다시 물을 때 쓰는 브리지 대역(같은 CLIP 판정기 역할)."""

    vlm_policy = "yolo_override"
    vlm_classifier = None

    def __init__(self, answers: Dict[int, str]) -> None:
        self.answers = answers
        self.asked: List[int] = []

    def classify_with_fallback(self, crop, label, conf, test2=False, hint=""):
        tag = int(np.asarray(crop)[0, 0, 0])
        self.asked.append(tag)
        ans = self.answers[tag]
        return VLMResult(ans, f'{{"material": "{ans}"}}', None, 20.0, "local_vlm")

    def ensure_vlm_classifier(self):
        return None


def test_stage_select_flow_after_clip_judging() -> None:
    """stage_select.py(수정 금지)를 읽고 확인한 흐름을 고정한다.

    - CLIP 수용(신뢰도 ≥ 0.55, source local_vlm) → 다시 묻지 않고 그대로 쓴다.
    - CLIP이 yolo_v10 plastic을 paper로 바꾼 물체는 'plastic + yolo_v10 하향 차단'에 걸리지 않는다(이미 paper·local_vlm).
    - 저신뢰(0.45) 물체는 같은 판정기에 한 번 더 묻고, 보류(other)면 CLIP이 정한 재질을 유지한다.
    - 저신뢰 물체를 판정기가 다른 재질로 답하면 그 재질로 바뀐다(source가 yolo_v10이 아니라 하향 차단 없음).
    """
    settings = load_orchestrator_settings("conservative", 1)
    tissue = DetectedObject(1, "paper", 0.93, 0.0, 17.0, 5.0, 6.0, 3.75, "local_vlm", "mound", 10.0)
    hold = DetectedObject(2, "vinyl", 0.45, 8.0, 18.0, 6.0, 8.0, 2.0, "local_vlm", "flat", 0.0)
    flip = DetectedObject(3, "plastic", 0.45, -8.0, 18.0, 5.5, 7.0, 5.5, "local_vlm", "lying", 0.0)
    crops = {1: _crop(81), 2: _crop(82), 3: _crop(83)}
    bridge = _FakeBridge({82: "other", 83: "vinyl"})
    notes: List[str] = []
    out = _resolve_materials([tissue, hold, flip], settings, bridge, lambda o: crops[o.track_id], None, notes,
                             None, "low_conf_only")
    by_id = {o.track_id: o for o in out}
    assert by_id[1] is tissue
    assert by_id[2].material == "vinyl"
    assert by_id[3].material == "vinyl"
    assert sorted(bridge.asked) == [82, 83]
    assert not any("하향 차단" in n for n in notes)
    # 같은 물체가 YOLO 원래 값(plastic·yolo_v10)이었다면 하향 차단에 걸린다: 검출기에서 source를 바꾸는 이유.
    notes2: List[str] = []
    raw = DetectedObject(3, "plastic", 0.45, -8.0, 18.0, 5.5, 7.0, 5.5, "yolo_v10", "lying", 0.0)
    out2 = _resolve_materials([raw], settings, _FakeBridge({83: "vinyl"}), lambda o: crops[o.track_id], None, notes2,
                              None, "low_conf_only")
    assert out2[0].material == "plastic" and any("하향 차단" in n for n in notes2)


def test_detector_final_judgment_is_not_rejudged_in_select_stage() -> None:
    """2026-12-12 05:19 Task2 실기 회귀: 선택 단계가 검출기 판정(paper 팩)을 CLIP에 다시 물어 plastic으로 바꾸면 안 된다."""
    from dataclasses import replace

    settings = replace(load_orchestrator_settings("conservative", 3), select_material_rejudge=False)
    pack = DetectedObject(3, "paper", 0.57, -0.4, 23.0, 4.1, 6.6, 9.2, "yolo_v10", "standing", 150.0, "", "carton")
    sheet_shadow = DetectedObject(4, "other", 0.46, 1.0, 21.0, 5.0, 5.0, 3.2, "open_world", "lying", 0.0)
    bridge = _FakeBridge({83: "plastic", 84: "vinyl"})
    crops = {3: _crop(83), 4: _crop(84)}
    notes: List[str] = []
    out = _resolve_materials([pack, sheet_shadow], settings, bridge, lambda o: crops[o.track_id], None, notes,
                             None, "low_conf_only")
    assert [o.track_id for o in out] == [3] and out[0] is pack
    assert bridge.asked == []
    assert any("검출기 최종 판정 other" in n for n in notes)


def test_vision_config_material_judge_defaults() -> None:
    vision = load_json_config("vision.json")
    cfg = load_yolo_clip_config(vision).material_judge
    assert cfg.enabled is True
    assert cfg.task1_known_objects_enabled is False
    thr = float(vision["vlm_yolo_conf_threshold"])
    assert cfg.low_confidence < thr <= cfg.accept_confidence_min
    assert cfg.low_confidence >= 0.35  # run_real_round DROP_VERIFY_MIN_CONF 이상(놓기 검증에서 계속 보임)
    judge_cfg = load_siglip2_judge_config(vision)
    assert judge_cfg.model_key == "openai_clip"
    assert set(cfg.other_keep_buckets) <= set(judge_cfg.explicit_other_buckets)


def test_factory_disables_task1_known_object_override(monkeypatch: pytest.MonkeyPatch) -> None:
    import dofbot_hybrid.perception.detectors as det_mod

    built: Dict[str, object] = {}

    class _FakeLive:
        def __init__(self, **kwargs) -> None:
            self.task1_known_cfg = {"_basis": "x", "paper_pack": {"material": "paper"}, "chocopie": {"material": "vinyl"}}
            built["live"] = self

    vision = dict(load_json_config("vision.json"))
    yc = dict(vision["yolo_clip_fastpath"])
    yc["material_judge"] = {**yc["material_judge"], "task1_known_objects_keep": ["paper_pack"]}
    vision["yolo_clip_fastpath"] = yc
    vision["test2_single_judge"] = {"enabled": False}  # 종전 경로(Task1 이름 keep 목록) 고정
    monkeypatch.setattr(det_mod, "LiveRibbonDetector", _FakeLive)
    monkeypatch.setattr(det_mod, "latent_detector_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(det_mod, "load_json_config", lambda name: vision)
    seen: List[object] = []
    monkeypatch.setattr(det_mod, "_build_yolo_clip_material_judge", lambda cfg, clip_model=None: seen.append(clip_model) or "JUDGE")
    scene = det_mod.DetectorFactory.create("yolo_clip", clip_model="openai_clip")
    assert built["live"].task1_known_cfg == {"paper_pack": {"material": "paper"}}
    assert scene.material_judge == "JUDGE" and seen == ["openai_clip"]


def test_factory_judge_builder_returns_none_on_disabled_or_failed_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    import dofbot_hybrid.perception.detectors as det_mod
    import dofbot_hybrid.siglip2_judge as sj

    vision = load_json_config("vision.json")
    jcfg = load_yolo_clip_config(vision).material_judge
    disabled = dict(vision)
    disabled["siglip2_judge"] = {**vision["siglip2_judge"], "enabled": False}
    monkeypatch.setattr(sj, "load_json_config", lambda name: disabled)
    assert det_mod._build_yolo_clip_material_judge(jcfg) is None

    monkeypatch.setattr(sj, "load_json_config", lambda name: vision)

    class _NoScore:
        def __init__(self, config=None, **kw) -> None:
            self.config = config

        def classify_with_score(self, crop):
            return _res("other", "siglip2_load_failed"), None

    monkeypatch.setattr(sj, "SigLIP2MaterialJudge", _NoScore)
    assert det_mod._build_yolo_clip_material_judge(jcfg) is None


def test_accept_uses_pre_demotion_yolo_confidence_and_relabel_errors_keep_object(monkeypatch: pytest.MonkeyPatch) -> None:
    judge = _FakeJudge({
        91: (_res("paper", "siglip2_accept:paper"), _score("paper", 2.5)),
        92: (_res("vinyl", "siglip2_accept:vinyl"), _score("vinyl", 2.5)),
    })
    demoted = DetectedObject(1, "paper", 0.54, 0.0, 17.0, 4.5, 5.0, 3.4, "yolo_v10", "mound", 0.0)
    f = _fields({1: _crop(91), 2: _crop(92)})
    f["raw_material_evidence"][1] = ("paper", 0.93)
    det = _detector(judge)
    import dofbot_hybrid.stage_select as ss

    def _boom(*a, **k):
        raise RuntimeError("relabel broke")

    monkeypatch.setattr(ss, "_relabeled", _boom)
    out, notes, judged = det._judge_materials([demoted, CUP], f, frozenset())
    assert out[0].confidence == pytest.approx(0.93)  # 강등 전 YOLO 신뢰도 기준
    assert out[1] is CUP and 2 not in judged and any("후처리 실패" in n for n in notes)
    assert 2 not in f["raw_material_evidence"]


def test_material_judge_config_rejects_bad_types() -> None:
    from dofbot_hybrid.perception.yolo_clip_backend import load_material_judge_config

    with pytest.raises(ValueError):
        load_material_judge_config({"enabled": "false"})
    with pytest.raises(ValueError):
        load_material_judge_config({"enabled": True, "other_keep_buckets": "metal_tool"})


def _openai_cached() -> bool:
    cache = PACKAGE_ROOT / "models" / "hf_cache" / "hub" / "models--timm--vit_base_patch16_clip_224.openai"
    return cache.exists()


@pytest.mark.skipif(not _openai_cached(), reason="OpenAI CLIP 로컬 캐시 가중치 없음")
def test_openai_clip_preset_loads_without_quickgelu_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """vision.json openai_clip 프리셋이 QuickGELU 불일치 경고 없이 올라가야 한다(경고를 오류로 본다)."""
    import warnings

    import open_clip

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(PACKAGE_ROOT / "models" / "hf_cache"))
    cfg = load_siglip2_judge_config(model="openai_clip")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*QuickGELU mismatch.*")
        open_clip.create_model_and_transforms(
            cfg.model_name, pretrained=cfg.pretrained, cache_dir=str(cfg.hf_cache_dir / "hub")
        )


@pytest.mark.skipif(not _openai_cached(), reason="OpenAI CLIP 로컬 캐시 가중치 없음")
def test_judge_backend_rejects_quickgelu_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """잘못된 구성('ViT-B-16' + openai)이면 판정기 백엔드가 로드를 거부한다(점수 없음 → 검출기 결과 유지 경로)."""
    from dataclasses import replace as dc_replace

    from dofbot_hybrid.siglip2_judge import _OpenClipSigLIP2Backend

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(PACKAGE_ROOT / "models" / "hf_cache"))
    bad = dc_replace(load_siglip2_judge_config(model="openai_clip"), model_name="ViT-B-16", device="cpu")
    with pytest.raises(ValueError, match="QuickGELU"):
        _OpenClipSigLIP2Backend(bad).load()

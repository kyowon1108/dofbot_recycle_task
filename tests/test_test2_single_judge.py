"""Test2 단일 판정(재질=CLIP+교정 기억 하나, 자세=YOLO, 기하=치수만) 단위 시험. 네트워크·Pi·로봇팔·대형 가중치 없음."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List

import cv2
import numpy as np
import pytest

from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.live_detector import DetectionBatch
from dofbot_hybrid.perception.clip_correction import ClipCorrectionMemory
from dofbot_hybrid.vision_bridge import DetectedObject

from test_yolo_clip_material_judge import _FakeJudge, _crop, _detector, _fields, _res, _score


def _embed_by_pixel(imgs: List[np.ndarray]) -> np.ndarray:
    """첫 픽셀 B·G·R 값을 그대로 임베딩으로 쓴다(시험용)."""
    return np.stack([np.asarray(i, dtype=np.float32)[0, 0, :3] + 1e-3 for i in imgs])


def _write(path, bgr) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((8, 8, 3), bgr, dtype=np.uint8))


def test_memory_lookup_needs_similarity_and_margin(tmp_path) -> None:
    _write(tmp_path / "vinyl" / "a.png", (200, 10, 10))
    _write(tmp_path / "paper" / "b.png", (10, 200, 10))
    (tmp_path / "vinyl" / "._a.png").write_bytes(b"\x00junk")  # exFAT AppleDouble은 무시
    mem = ClipCorrectionMemory(tmp_path, ["paper", "vinyl"], min_cos=0.9, min_margin=0.03, embed_fn=_embed_by_pixel)
    assert mem.refresh() == 2
    hit = mem.lookup(np.array([200.0, 12.0, 10.0]))
    assert hit is not None and hit.label == "vinyl" and hit.cos > 0.99
    assert mem.lookup(np.array([100.0, 100.0, 10.0])) is None  # 두 라벨 사이(유사도 낮고 차이 없음)
    _write(tmp_path / "plastic" / "c.png", (10, 10, 200))  # 라벨 목록 밖 폴더는 읽지 않는다
    assert mem.refresh() == 2


def test_memory_picks_up_new_examples_without_restart(tmp_path) -> None:
    mem = ClipCorrectionMemory(tmp_path, ["vinyl"], min_cos=0.9, min_margin=0.0, embed_fn=_embed_by_pixel)
    assert mem.refresh() == 0 and mem.lookup(np.array([1.0, 0.0, 0.0])) is None
    _write(tmp_path / "vinyl" / "new.png", (200, 0, 0))
    assert mem.refresh() == 1 and mem.lookup(np.array([1.0, 0.0, 0.0])).label == "vinyl"


class _MemJudge(_FakeJudge):
    def embed_crop(self, crop_bgr):
        return np.asarray(crop_bgr, dtype=np.float32)[0, 0, :3]


BAG = DetectedObject(1, "vinyl", 0.97, -9.7, 18.0, 6.0, 14.0, 4.5, "yolo_v10", "flat_pouch", 0.0, "", "snack_bag")
BUNDLE = DetectedObject(2, "paper", 0.64, 9.8, 20.3, 1.7, 3.3, 4.5, "yolo_v10", "mound", 0.0, "", "paper_ball")


def test_single_judge_asks_clip_even_for_yolo_kind() -> None:
    """Picnic 회귀: YOLO 종류(snack_bag)가 있어도 단일 판정에서는 CLIP이 재질을 정한다."""
    judge = _MemJudge({21: (_res("paper", "siglip2_accept:paper"), _score("paper", 3.4))})
    det = _detector(judge)
    out, notes, judged = det._judge_materials([BAG], _fields({1: _crop(21)}), frozenset())
    assert out[0].kind == "snack_bag" and out[0].material == "vinyl" and judged == set()  # 종전: 생략
    det.single_judge = True
    out, notes, judged = det._judge_materials([BAG], _fields({1: _crop(21)}), frozenset())
    assert judged == {1} and out[0].material == "paper" and judge.calls == [21]


def test_correction_memory_overrides_clip(tmp_path) -> None:
    """묶은 흰 비닐 회귀: 교정 기억에 비닐로 등록된 크롭과 닮으면 CLIP을 묻지 않고 비닐."""
    cv2.imwrite(str((tmp_path / "vinyl").mkdir() or tmp_path / "vinyl" / "x.png"), np.full((8, 8, 3), 22, np.uint8))
    judge = _MemJudge({22: (_res("paper", "siglip2_accept:paper"), _score("paper", 3.0))})
    det = _detector(judge)
    det.single_judge = True
    det.correction_memory = ClipCorrectionMemory(tmp_path, ["paper", "vinyl"], min_cos=0.85, min_margin=0.03,
                                                 embed_fn=_embed_by_pixel)
    out, notes, judged = det._judge_materials([BUNDLE], _fields({2: _crop(22)}), frozenset())
    assert judged == {2} and out[0].material == "vinyl" and judge.calls == []
    assert any("교정 기억 #2: paper→vinyl" in n for n in notes)


def test_vision_config_single_judge_and_mapping() -> None:
    v = load_json_config("vision.json")
    assert v["test2_single_judge"]["enabled"] is True
    mem = v["clip_correction_memory"]
    assert mem["min_cos"] == pytest.approx(0.85) and mem["min_margin"] == pytest.approx(0.03)
    vinyl_rule = [r for r in v["test2_shape_to_task1_rules"]["rules"] if r["material"] == "vinyl"][0]
    assert vinyl_rule.get("kinds") == ["snack_bag"]  # 묶은 비닐(vinyl_bundle)을 초코파이로 부르지 않는다


def test_factory_single_judge_turns_off_extra_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    import dofbot_hybrid.perception.detectors as det_mod

    built: Dict[str, object] = {}

    class _FakeLive:
        def __init__(self, **kwargs) -> None:
            self.task1_known_cfg = {"paper_pack": {"material": "paper"}}
            self._pouch_box_guard = "guard"
            self._kindpose_geometry = "policy"
            built["live"], built["kwargs"] = self, kwargs

    seen_latent: List[object] = []
    monkeypatch.setattr(det_mod, "LiveRibbonDetector", _FakeLive)
    monkeypatch.setattr(det_mod, "latent_detector_kwargs", lambda cls, lat, mode: seen_latent.append((lat, mode)) or {})
    monkeypatch.setattr(det_mod, "_build_yolo_clip_material_judge", lambda cfg, clip_model=None: None)
    scene = det_mod.DetectorFactory.create("yolo_clip", latent_classifier="LAT", latent_mode="assist")
    live = built["live"]
    assert seen_latent == [(None, "off")]
    assert live.task1_known_cfg == {} and live._pouch_box_guard is None and live._kindpose_geometry is None
    assert scene.single_judge is True and scene.task1_gate is None and scene.latent_classifier is None


def test_kindless_vinyl_goes_to_bundle_rule_not_chocopie() -> None:
    from dofbot_hybrid.perception.yolo_clip_backend import apply_test2_task1_name_rules, assign_soft_vinyl_kind

    objs = [DetectedObject(4, "vinyl", 0.6, 9.8, 20.9, 4.0, 9.0, 4.5, "local_vlm", "flat", 0.0)]
    notes = assign_soft_vinyl_kind(objs)
    assert (objs[0].kind, objs[0].posture) == ("vinyl_bundle", "mound") and notes
    apply_test2_task1_name_rules(objs, dict(load_json_config("vision.json")["test2_shape_to_task1_rules"]))
    assert objs[0].known_object == ""

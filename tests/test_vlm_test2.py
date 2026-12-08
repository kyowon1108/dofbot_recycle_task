"""크롭 재질 분류 및 Test 2 라우팅 검증. 캐시 MPS 스모크는 명시적으로 켠다.

뒤쪽 `run_real_round.py` 시험은 스크립트를 모듈로 불러 `--test2` 의미(2026-12-08: YOLO other·저신뢰만 VLM, 고신뢰 유지,
예전 강제 재판정은 `--test2-policy force`)와 판 기록 도우미를 오프라인으로 확인한다. 팔·Pi·카메라에는 접속하지 않는다.
"""

import importlib.util
import logging
import os
import urllib.request
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config
from dofbot_hybrid.live_detector import CupObservation, DetectionBatch
from dofbot_hybrid.orchestrator import load_orchestrator_settings, select_candidates
from dofbot_hybrid.vision_bridge import (
    DetectedObject,
    InvalidCropError,
    LocalVLMClassifier,
    MaterialLabel,
    SmolVLM2Classifier,
    VisionBridge,
    _parse_label,
)


def test_bgr_crop_converts_to_rgb_and_preserves_raw_response() -> None:
    def predict(image: Image.Image, hint: str) -> str:
        assert image.getpixel((0, 0)) == (231, 42, 7)
        assert hint == "fixture"
        return "  Plastic.\n"

    result = LocalVLMClassifier(predict).classify_crop(
        np.array([[[7, 42, 231]]], dtype=np.uint8), "fixture",
    )

    assert result.label == "plastic"
    assert result.raw_response == "  Plastic.\n"
    assert result.confidence is None
    assert result.latency_ms >= 0


@pytest.mark.parametrize("raw", ["not paper", "paper or vinyl", "paperboard", "", "other material"])
def test_ambiguous_or_malformed_answer_abstains(raw: str) -> None:
    classifier = LocalVLMClassifier(lambda image, hint: raw)

    result = classifier.classify_crop(Image.new("L", (16, 16)))

    assert result.label == "other"
    assert result.raw_response == raw
    assert result.confidence is None


def test_empty_crop_never_reaches_backend() -> None:
    classifier = LocalVLMClassifier()

    with pytest.raises(InvalidCropError):
        classifier.classify_crop(np.empty((0, 10, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(" Paper. ", "paper"), ("thin plastic film", "vinyl"), ("rigid plastic", "plastic"),
     ("other", "other"), (" The material shown in the photo is paper", "paper"),
     ("The material shown in the photo is paper or vinyl", None)],
)
def test_model_vocabulary_has_unambiguous_team_mapping(raw: str, expected: MaterialLabel | None) -> None:
    assert _parse_label(raw) == expected


@pytest.mark.parametrize(
    ("label", "confidence", "test2"),
    [("paper", 0.54, False), ("paper", 0.99, True), ("other", 0.99, False), ("paper", float("nan"), False)],
)
def test_requested_fallback_uses_vlm(
    label: MaterialLabel, confidence: float, test2: bool,
) -> None:
    def predict(image: Image.Image, hint: str) -> str:
        assert image.mode == "RGB"
        assert hint == "fixture"
        return "vinyl"

    bridge = VisionBridge(vlm_classifier=LocalVLMClassifier(predict))

    result = bridge.classify_with_fallback(Image.new("L", (16, 16)), label, confidence,
                                           test2=test2, hint="fixture")

    assert result.label == "vinyl"
    assert result.source == "local_vlm"


def test_threshold_passes_yolo_without_loading_vlm() -> None:
    bridge = VisionBridge()

    result = bridge.classify_with_fallback(Image.new("RGB", (16, 16)), "paper", 0.55)

    assert result.label == "paper"
    assert result.source == "yolo_v10"
    assert result.confidence == 0.55
    assert result.raw_response is None
    assert result.latency_ms == 0
    assert bridge.vlm_classifier is None


def test_failed_vlm_does_not_reuse_yolo_as_if_verified() -> None:
    bridge = VisionBridge(vlm_classifier=LocalVLMClassifier())

    with pytest.raises(RuntimeError, match="predict_fn"):
        bridge.classify_with_fallback(Image.new("RGB", (16, 16)), "paper", 0.99, test2=True)


@pytest.mark.skipif(os.environ.get("RUN_SMOLVLM2_CACHE_SMOKE") != "1", reason="명시적 MPS 캐시 검증")
def test_cached_model_loads_and_generates_on_mps() -> None:
    bridge = VisionBridge(vlm_classifier=SmolVLM2Classifier())
    crop = np.full((64, 64, 3), 230, dtype=np.uint8)

    result = bridge.classify_with_fallback(crop, "plastic", 0.99, test2=True)

    assert isinstance(bridge.vlm_classifier, SmolVLM2Classifier)
    assert bridge.vlm_classifier.device == "mps"
    assert result.source == "local_vlm"
    assert result.raw_response
    assert result.label in ("paper", "vinyl", "plastic", "other")
    if _parse_label(result.raw_response) is None:
        assert result.label == "other" and result.confidence is None
    else:
        assert result.confidence is not None and 0 < result.confidence <= 1
    assert result.latency_ms > 0


# ---------------------------------------------------------------------------
# run_real_round.py: --test2 의미(YOLO other·저신뢰만 VLM, 고신뢰 유지)와 --test2-policy force(예전 강제 재판정)
# ---------------------------------------------------------------------------

SCRIPT = PACKAGE_ROOT / "scripts" / "run_real_round.py"
CROP_FN = lambda obj: np.zeros((8, 8, 3), np.uint8)  # noqa: E731
CONFIDENT_PAPER = DetectedObject(1, "paper", 0.90, 8.0, 12.0, 4.5, 4.5, 4.0, "yolo_v10", "mound", 0.0)
YOLO_OTHER = DetectedObject(2, "other", 0.90, -8.0, 14.0, 4.5, 6.0, 3.5, "yolo_v10", "unknown", 0.0)
LOW_PAPER = DetectedObject(3, "paper", 0.30, 0.0, 16.0, 4.5, 4.5, 3.4, "yolo_v10", "mound", 0.0)


@pytest.fixture(scope="module")
def rrr():
    """스크립트를 모듈로 불러온다. 모듈 수준의 프록시 변수 제거·urllib opener 설치를 시험 뒤 되돌린다."""
    saved_env = dict(os.environ)
    saved_opener = urllib.request._opener  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location("run_real_round_test2_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    os.environ.clear()
    os.environ.update(saved_env)
    urllib.request.install_opener(saved_opener)


def _run_select(rrr, argv, objects, answer="rigid plastic"):
    """인자대로 설정·브리지를 만들고 가짜 VLM으로 `select_candidates`를 돌린다. (후보, VLM 호출 수)."""
    calls = []

    def predict(image: Image.Image, hint: str) -> str:
        calls.append(hint)
        return answer

    args = rrr._parse_args(argv)
    bridge = rrr._build_bridge(args)
    bridge.vlm_classifier = LocalVLMClassifier(predict)
    out = select_candidates(objects, rrr._orchestrator_settings(args, load_orchestrator_settings()),
                            bridge=bridge, crop_fn=CROP_FN)
    return out, len(calls)


def test_test2_default_policy_keeps_threshold_and_settings(rrr) -> None:
    st = load_orchestrator_settings()
    args = rrr._parse_args(["--approved", "--test2"])

    assert args.test2_policy == "assist"
    assert rrr._orchestrator_settings(args, st) is st
    assert rrr._build_bridge(args).vlm_conf_threshold == load_json_config("vision.json")["vlm_yolo_conf_threshold"]
    assert rrr._parse_args(["--approved"]).test2_policy is None


def test_test2_asks_other_and_low_confidence_but_keeps_confident_yolo(rrr) -> None:
    out, calls = _run_select(rrr, ["--approved", "--test2"], [CONFIDENT_PAPER])
    assert (calls, [o.material for o in out]) == (0, ["paper"])

    out, calls = _run_select(rrr, ["--approved", "--test2"], [YOLO_OTHER, LOW_PAPER])
    assert calls == 2
    assert sorted((o.track_id, o.material, o.source) for o in out) == [(2, "plastic", "local_vlm"),
                                                                       (3, "plastic", "local_vlm")]


def test_test2_low_confidence_falls_back_to_yolo_when_vlm_abstains(rrr) -> None:
    out, calls = _run_select(rrr, ["--approved", "--test2"], [YOLO_OTHER, LOW_PAPER], answer="other")
    assert calls == 2
    assert out == [LOW_PAPER]  # YOLO other는 제외, YOLO paper는 그대로


def test_test2_force_policy_rejudges_confident_yolo(rrr) -> None:
    argv = ["--approved", "--test2", "--test2-policy", "force"]
    args = rrr._parse_args(argv)
    assert rrr._orchestrator_settings(args, load_orchestrator_settings()).vlm_conf_threshold == rrr.TEST2_FORCE_VLM_THRESHOLD
    assert rrr._build_bridge(args).vlm_conf_threshold == rrr.TEST2_FORCE_VLM_THRESHOLD

    out, calls = _run_select(rrr, argv, [CONFIDENT_PAPER])
    assert (calls, [o.material for o in out]) == (1, ["plastic"])
    # 강제 재판정에서도 VLM 보류면 YOLO 라벨로 돌아간다(예전에는 후보에서 제외)
    out, calls = _run_select(rrr, argv, [CONFIDENT_PAPER], answer="other")
    assert (calls, out) == (1, [CONFIDENT_PAPER])


@pytest.mark.parametrize("argv", [["--approved", "--test2-policy", "force"], ["--approved", "--test2", "--test2-policy", "all"]])
def test_test2_policy_rejects_misuse(rrr, argv) -> None:
    with pytest.raises(SystemExit):
        rrr._parse_args(argv)


def test_help_describes_new_test2_meaning(rrr) -> None:
    text = " ".join(rrr._build_parser().format_help().split())
    assert "--test2-policy {assist,force}" in text
    assert "YOLO 고신뢰 라벨은 유지" in text and "예전 강제 재판정" in text


# ---------------------------------------------------------------------------
# run_real_round.py: 판 기록 도우미(파지 중심 보정 기록, 재라벨 물체의 컵 관찰, 로그 설정)
# ---------------------------------------------------------------------------


def test_grasp_center_shift_records_name_material(rrr) -> None:
    vinyl = DetectedObject(4, "vinyl", 0.9, 3.0, 15.0, 5.0, 9.0, 2.0, "yolo_v10", "flat", 0.0)
    info = {"reason": "rect_center_thin", "rect_xy_cm": [3.0, 15.0], "mic_xy_cm": [3.4, 15.9], "shift_cm": 0.98}
    batch = DetectionBatch([vinyl], {}, {}, grasp_center_shifts={4: info})

    assert rrr._grasp_center_shift_records(batch) == [{"track_id": 4, "material": "vinyl", **info}]
    assert rrr._grasp_center_shift_records(DetectionBatch([vinyl], {}, {})) == []


def test_cup_observation_is_recomputed_for_vlm_relabeled_plastic(rrr) -> None:
    vinyl = DetectedObject(11, "vinyl", 0.3, -6.0, 14.0, 6.5, 6.72, 2.2, "yolo_v10", "flat", 0.0)
    trapezoid = [[-8.5, 10.64], [-3.5, 10.64], [-2.75, 17.36], [-9.25, 17.36]]
    stored = CupObservation(is_cup_like=False, posture="flat", reason="비플라스틱")
    batch = DetectionBatch([vinyl], {}, {11: np.full((40, 40, 3), 128, np.uint8)}, footprints_cm={11: trapezoid},
                           cup_observations={11: stored})

    assert rrr._cup_observation_for(batch, vinyl) is stored
    obs = rrr._cup_observation_for(batch, replace(vinyl, material="plastic", posture="lying", height_cm=5.98))
    assert obs is not None and obs.is_cup_like and obs.posture == "lying"


def test_configure_logging_shows_package_info(rrr) -> None:
    pkg = logging.getLogger("dofbot_hybrid")
    root = logging.getLogger()
    saved_level, saved_handlers = pkg.level, list(root.handlers)
    try:
        rrr._configure_logging()
        assert logging.getLogger("dofbot_hybrid.live_detector").isEnabledFor(logging.INFO)
        assert not logging.getLogger("urllib3").isEnabledFor(logging.INFO)
    finally:
        pkg.setLevel(saved_level)
        for handler in list(root.handlers):
            if handler not in saved_handlers:
                root.removeHandler(handler)

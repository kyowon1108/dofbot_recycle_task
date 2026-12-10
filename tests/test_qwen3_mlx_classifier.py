"""Qwen3-VL(MLX) 작업자 판정기 오프라인 검증(가짜 작업자 스크립트, 모델·mlx 없음) + 선택적 실제 스모크."""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dofbot_hybrid.config import MODELS_DIR, load_json_config
from dofbot_hybrid.object_card import (
    VLM_BACKENDS, ConsensusClassifier, ObjectCardClassifier, build_base_classifier, build_vlm_classifier,
    load_object_card_config,
)
from dofbot_hybrid.qwen3_mlx_classifier import (
    Qwen3MLXClassifier, Qwen3MLXSettings, VLMWorkerError, VLMWorkerTimeout, load_qwen3_mlx_settings,
)
from dofbot_hybrid.qwen_material_classifier import MATERIAL_PROMPT, SHAPE_PROMPT, QwenMaterialClassifier
from dofbot_hybrid.vision_bridge import VisionBridge

CROP = Image.new("RGB", (64, 48), "gray")

# 프로토콜만 흉내 내는 가짜 작업자. FAKE_MODE로 시작 실패·멈춤·사망·요청 오류를 재현하고, 받은 요청을 FAKE_LOG에 남긴다.
FAKE_WORKER = r'''
import base64, io, json, os, sys, time
mode = os.environ.get("FAKE_MODE", "ok")
answers = json.loads(os.environ.get("FAKE_ANSWERS", "[]"))
log = os.environ.get("FAKE_LOG")
if mode == "load_fail":
    print(json.dumps({"event": "load_failed", "error": "FileNotFoundError: no weights"}), flush=True)
    sys.exit(2)
if mode == "hang_load":
    time.sleep(60)
print("라이브러리 잡음은 표준 오류로", file=sys.stderr, flush=True)
print("not-json noise", flush=True)
print(json.dumps({"event": "ready", "load_ms": 12.5, "model": sys.argv[-1], "pid": os.getpid(), "mlx_vlm": "fake"}),
      flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if log:
        with open(log, "a", encoding="utf-8") as fh:
            entry = {"op": req["op"], "prompt": req.get("prompt"), "max_tokens": req.get("max_tokens")}
            if "image_png_b64" in req:
                from PIL import Image
                im = Image.open(io.BytesIO(base64.b64decode(req["image_png_b64"])))
                entry["image"] = [im.mode, im.size[0], im.size[1]]
            fh.write(json.dumps(entry) + "\n")
    if req["op"] == "shutdown":
        print(json.dumps({"id": req["id"], "ok": True}), flush=True)
        sys.exit(0)
    if req["op"] == "stats":
        print(json.dumps({"id": req["id"], "ok": True, "max_rss_bytes": 1, "mlx_peak_bytes": 2,
                          "mlx_active_bytes": 3}), flush=True)
        continue
    if mode == "hang_request":
        time.sleep(60)
    if mode == "die_request":
        sys.exit(3)
    if mode == "error_request":
        print(json.dumps({"id": req["id"], "ok": False, "error": "RuntimeError: metal oom"}), flush=True)
        continue
    print(json.dumps({"id": req["id"], "ok": True, "text": answers.pop(0), "latency_ms": 1.0}), flush=True)
'''


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*args, **kwargs):
        raise AssertionError("오프라인 단위 테스트 중 네트워크 연결 시도")

    monkeypatch.setattr(socket, "create_connection", _deny)


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """가짜 작업자로 판정기를 만든다. 반환 함수: (모드, 답변 목록, 재확인 여부, 시간 제한) -> (판정기, 요청 기록 경로)."""
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    log = tmp_path / "requests.jsonl"
    made: list[Qwen3MLXClassifier] = []

    def make(mode: str = "ok", answers: list[str] | None = None, *, verify_film: bool = False,
             load_timeout_s: float = 20.0, request_timeout_s: float = 20.0) -> tuple[Qwen3MLXClassifier, Path]:
        monkeypatch.setenv("FAKE_MODE", mode)
        monkeypatch.setenv("FAKE_ANSWERS", json.dumps(answers or []))
        monkeypatch.setenv("FAKE_LOG", str(log))
        settings = Qwen3MLXSettings(python=Path(sys.executable), model_dir=tmp_path, prompt_name="MATERIAL_PROMPT",
                                    verify_film=verify_film, max_new_tokens=12, load_timeout_s=load_timeout_s,
                                    request_timeout_s=request_timeout_s)
        clf = Qwen3MLXClassifier(settings, worker_script=script)
        made.append(clf)
        return clf, log

    yield make
    for clf in made:
        clf.close()


def _requests(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _wait_dead(pid: int, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:  # 좀비 회수(자식 프로세스)
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return True
        time.sleep(0.05)
    return False


# ---------------------------------------------------------------------------
# 판정 규칙(3B와 공유)과 프로토콜
# ---------------------------------------------------------------------------


def test_material_answer_uses_one_request_with_png_rgb_crop(fake) -> None:
    clf, log = fake(answers=["rigid plastic"])
    bgr = np.zeros((30, 40, 3), np.uint8)
    bgr[..., 2] = 255  # BGR 빨강

    result = clf.classify_crop(bgr, "near_sheet=check")

    assert (result.label, result.raw_response, result.verification_response) == ("plastic", "rigid plastic", None)
    assert result.source == "local_vlm" and result.confidence is None and result.latency_ms >= 0
    (req,) = _requests(log)
    assert req == {"op": "generate", "prompt": f"Context: near_sheet=check\n{MATERIAL_PROMPT}", "max_tokens": 12,
                   "image": ["RGB", 40, 30]}
    assert clf.load_ms == 12.5


@pytest.mark.parametrize(("verify", "answers", "label", "n_requests"),
                         [(False, ["thin plastic film"], "vinyl", 1),
                          (True, ["thin plastic film", "C"], "plastic", 2),
                          (True, ["thin plastic film", "B"], "vinyl", 2),
                          (True, ["thin plastic film", "A"], "other", 2),
                          (True, ["paper"], "paper", 1),
                          (False, ["paper or plastic"], "other", 1)])
def test_film_verification_follows_config(fake, verify: bool, answers: list[str], label: str, n_requests: int) -> None:
    clf, log = fake(answers=answers, verify_film=verify)

    result = clf.classify_crop(CROP)

    assert result.label == label
    reqs = _requests(log)
    assert len(reqs) == n_requests
    if n_requests == 2:
        assert reqs[1]["prompt"] == SHAPE_PROMPT and result.verification_response == answers[1]


def test_worker_is_loaded_once_and_reused(fake) -> None:
    clf, _ = fake(answers=["paper", "paper"])
    clf.load()
    pid = clf._worker.proc.pid

    clf.classify_crop(CROP)
    clf.classify_crop(CROP)

    assert clf._worker.proc.pid == pid
    assert clf.worker_stats()["max_rss_bytes"] == 1


# ---------------------------------------------------------------------------
# 장애는 숨기지 않는다: 시작 실패·시간 초과·사망·요청 오류 → 예외
# ---------------------------------------------------------------------------


def test_load_failure_raises_with_worker_reason(fake) -> None:
    clf, _ = fake("load_fail")

    with pytest.raises(VLMWorkerError, match="no weights"):
        clf.load()


def test_load_timeout_kills_worker(fake) -> None:
    clf, _ = fake("hang_load", load_timeout_s=0.5)

    with pytest.raises(VLMWorkerTimeout, match="모델 로드 시간 초과"):
        clf.load()


def test_request_timeout_raises_kills_and_next_call_restarts(fake) -> None:
    clf, _ = fake("hang_request", request_timeout_s=0.5)
    clf.load()
    pid = clf._worker.proc.pid

    with pytest.raises(VLMWorkerTimeout, match="generate 응답 시간 초과"):
        clf.classify_crop(CROP)

    assert _wait_dead(pid)
    clf.load()  # 다음 판정 전에 새 작업자를 띄운다.
    assert clf._worker.proc.pid != pid


def test_worker_death_raises(fake) -> None:
    clf, _ = fake("die_request")

    with pytest.raises(VLMWorkerError, match="종료됨\\(코드 3\\)"):
        clf.classify_crop(CROP)


def test_worker_reported_error_raises_and_worker_survives(fake) -> None:
    clf, _ = fake("error_request")

    with pytest.raises(VLMWorkerError, match="metal oom"):
        clf.classify_crop(CROP)

    assert clf._worker is not None and clf._worker.alive


def test_missing_python_or_model_is_reported_before_spawning(tmp_path: Path) -> None:
    base = dict(prompt_name="MATERIAL_PROMPT", verify_film=False, max_new_tokens=12, load_timeout_s=1.0,
                request_timeout_s=1.0)
    no_python = Qwen3MLXClassifier(Qwen3MLXSettings(python=tmp_path / "nope", model_dir=tmp_path, **base))
    no_model = Qwen3MLXClassifier(Qwen3MLXSettings(python=Path(sys.executable), model_dir=tmp_path / "x", **base))

    with pytest.raises(FileNotFoundError, match="파이썬"):
        no_python.load()
    with pytest.raises(FileNotFoundError, match="모델 폴더"):
        no_model.load()


def test_close_terminates_worker_and_is_idempotent(fake) -> None:
    clf, _ = fake(answers=["paper"])
    clf.load()
    proc = clf._worker.proc

    clf.close()
    clf.close()

    assert proc.poll() is not None
    assert clf._worker is None


def test_bridge_test2_uses_worker_and_surfaces_errors(fake) -> None:
    clf, _ = fake("error_request")
    bridge = VisionBridge(vlm_classifier=clf)

    with pytest.raises(VLMWorkerError):
        bridge.classify_with_fallback(CROP, "plastic", 0.99, test2=True)


# ---------------------------------------------------------------------------
# 설정과 백엔드 선택
# ---------------------------------------------------------------------------


def test_settings_from_vision_config_resolve_model_under_models_dir() -> None:
    settings = load_qwen3_mlx_settings()

    assert settings.model_dir.parent == MODELS_DIR
    assert settings.prompt_name in ("MATERIAL_PROMPT", "MATERIAL_LABEL_PROMPT", "OPEN_WORLD_JSON_PROMPT")
    assert settings.load_timeout_s > 0 and settings.request_timeout_s > 0


@pytest.mark.parametrize(("patch", "message"),
                         [({"prompt": "SOMETHING"}, "질문 이름"), ({"request_timeout_s": 0}, "양수"),
                          ({"max_new_tokens": -1}, "양수")])
def test_invalid_settings_are_rejected(patch: dict, message: str) -> None:
    data = {**load_json_config("vision.json")["qwen3_mlx"], **patch}

    with pytest.raises(ValueError, match=message):
        load_qwen3_mlx_settings(data)


def test_backend_selection_builds_without_starting_worker() -> None:
    from dofbot_hybrid.object_card import MATERIAL_JUDGE_FACTORIES

    assert set(VLM_BACKENDS) == {"qwen25_3b", "qwen3_mlx_8b"}
    assert load_json_config("vision.json")["vlm_backend"] in MATERIAL_JUDGE_FACTORIES

    mlx = build_base_classifier(Path("unused"), "qwen3_mlx_8b")
    three_b = build_base_classifier(Path("unused"), "qwen25_3b")

    assert isinstance(mlx, Qwen3MLXClassifier) and mlx._worker is None
    assert isinstance(three_b, QwenMaterialClassifier) and three_b._backend is None
    with pytest.raises(ValueError, match="VLM 백엔드"):
        build_base_classifier(Path("unused"), "gpt")


@pytest.mark.parametrize(("policy", "kind"), [("legacy", Qwen3MLXClassifier), ("card", ObjectCardClassifier),
                                              ("consensus", ConsensusClassifier)])
def test_policies_wrap_the_selected_backend(policy: str, kind: type) -> None:
    classifier = build_vlm_classifier(policy, Path("unused"), backend="qwen3_mlx_8b")

    assert isinstance(classifier, kind)
    inner = {"legacy": lambda c: c, "card": lambda c: c.qwen, "consensus": lambda c: c.legacy}[policy](classifier)
    assert isinstance(inner, Qwen3MLXClassifier) and inner._worker is None


def test_object_card_runs_on_mlx_worker(fake) -> None:
    config = load_object_card_config()
    letter = next(c.letter for c in config.choices if c.name == "plastic bag")
    clf, log = fake(answers=[letter])

    result = ObjectCardClassifier(clf, config=config).classify_crop(CROP)

    assert (result.label, result.object_name) == ("vinyl", "plastic bag")
    assert _requests(log)[0]["prompt"].startswith(config.question)


@pytest.mark.skipif(os.environ.get("RUN_QWEN3_MLX_SMOKE") != "1", reason="명시적 MLX 작업자 실제 모델 검증")
def test_qwen3_mlx_worker_generates_with_local_model() -> None:
    with Qwen3MLXClassifier.from_config() as clf:
        clf.load()
        pid = clf._worker.proc.pid
        result = clf.classify_crop(Image.new("RGB", (96, 96), "gray"))
        stats = clf.worker_stats()

    assert result.source == "local_vlm" and result.raw_response and result.latency_ms > 0
    assert result.label in ("paper", "vinyl", "plastic", "other")
    assert stats["max_rss_bytes"] > 0
    assert _wait_dead(pid)

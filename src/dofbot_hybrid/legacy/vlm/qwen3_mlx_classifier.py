"""Qwen3-VL(MLX) 재질 판정기: 별도 가상환경의 상주 작업자 프로세스에 크롭을 보내 생성 응답을 받는다.

실행 환경: Mac Python 3.12(프로젝트 `.venv`) ↔ 작업자 `configs/vision.json`의 `qwen3_mlx.python`(mlx-vlm 설치 환경).
- 작업자(`qwen3_mlx_worker.py`)는 모델을 한 번만 로드하고 표준 입출력 JSON 줄로 통신한다. 네트워크 포트 없음.
- 크롭은 PNG(무손실) base64로 넘긴다. 판정 규칙(재질 질문, 비닐이면 형태 재확인)은 3B와 같은
  `TwoStageMaterialClassifier`를 쓴다. 지연 단위 ms, 시간 제한 단위 s.
- 작업자 시작 실패·응답 시간 초과·사망·요청 오류는 `VLMWorkerError`(시간 초과는 `VLMWorkerTimeout`)로 올린다.
  조용히 `other`로 바꾸지 않는다. 시간 초과가 나면 작업자 상태를 알 수 없으므로 종료시킨다(다음 판정 때 다시 띄움).
"""

from __future__ import annotations

import base64
import io
import json
import os
import queue
import subprocess
import threading
import time
import weakref
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final

from ...config import MODELS_DIR, load_json_config
from ...material_classifier import MATERIAL_LABEL_PROMPT
from .qwen_material_classifier import (
    DEFAULT_QWEN_PROFILE, MATERIAL_PROMPT, OPEN_WORLD_JSON_PROMPT, TWO_VIEW_JSON_PROMPT,
    QwenProfile, TwoStageMaterialClassifier,
)

if TYPE_CHECKING:
    from PIL import Image

WORKER_SCRIPT: Final = Path(__file__).with_name("qwen3_mlx_worker.py")
# config의 prompt 값은 코드 상수 이름으로 고른다(문구 중복 방지).
PROMPTS: Final[dict[str, str]] = {
    "MATERIAL_PROMPT": MATERIAL_PROMPT,
    "MATERIAL_LABEL_PROMPT": MATERIAL_LABEL_PROMPT,
    "OPEN_WORLD_JSON_PROMPT": OPEN_WORLD_JSON_PROMPT,
}
_STDERR_TAIL_LINES: Final = 40


class VLMWorkerError(RuntimeError):
    """MLX 작업자 시작 실패, 비정상 종료, 요청 처리 실패."""


class VLMWorkerTimeout(VLMWorkerError, TimeoutError):
    """MLX 작업자가 제한 시간 안에 준비·응답하지 않았다."""


@dataclass(frozen=True, slots=True)
class Qwen3MLXSettings:
    """`configs/vision.json`의 `qwen3_mlx` 항목을 검증한 결과."""

    python: Path
    model_dir: Path
    prompt_name: str
    verify_film: bool
    max_new_tokens: int
    load_timeout_s: float
    request_timeout_s: float


def load_qwen3_mlx_settings(data: Mapping[str, Any] | None = None) -> Qwen3MLXSettings:
    """경로·문구 이름·시간 제한을 읽는다. 모델 폴더는 상대 경로면 `models/` 기준이다."""
    data = load_json_config("vision.json")["qwen3_mlx"] if data is None else data
    prompt_name = str(data["prompt"])
    if prompt_name not in PROMPTS:
        raise ValueError(f"알 수 없는 질문 이름: {prompt_name!r} (가능: {sorted(PROMPTS)})")
    model_dir = Path(str(data["model_directory"]))
    settings = Qwen3MLXSettings(
        python=Path(str(data["python"])).expanduser(),
        model_dir=model_dir if model_dir.is_absolute() else MODELS_DIR / model_dir,
        prompt_name=prompt_name,
        verify_film=bool(data["verify_film"]),
        max_new_tokens=int(data["max_new_tokens"]),
        load_timeout_s=float(data["load_timeout_s"]),
        request_timeout_s=float(data["request_timeout_s"]),
    )
    if settings.max_new_tokens <= 0 or settings.load_timeout_s <= 0 or settings.request_timeout_s <= 0:
        raise ValueError(f"qwen3_mlx 토큰 수·시간 제한은 양수여야 합니다: {settings}")
    return settings


def _stop_process(proc: subprocess.Popen[str]) -> None:
    """작업자에 종료를 요청하고, 응답이 없으면 terminate → kill 순으로 정리한다."""
    if proc.poll() is None:
        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps({"id": -1, "op": "shutdown"}) + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        try:
            if stream is not None:
                stream.close()
        except (OSError, ValueError):
            pass


class _Worker:
    """작업자 프로세스 하나와 읽기 스레드. 요청은 한 번에 하나씩(잠금) 처리한다."""

    def __init__(self, argv: list[str], load_timeout_s: float) -> None:
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
        try:
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         text=True, encoding="utf-8", bufsize=1, env=env)
        except OSError as exc:
            raise VLMWorkerError(f"MLX 작업자 실행 실패: {argv[0]}: {exc}") from exc
        self._finalizer = weakref.finalize(self, _stop_process, self.proc)
        self._lines: queue.Queue[str | None] = queue.Queue()
        self.stderr_tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._lock = threading.Lock()
        self._next_id = 0
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        threading.Thread(target=self._pump_stderr, daemon=True).start()
        try:
            ready = self._read_message(load_timeout_s, "모델 로드")
        except VLMWorkerError:
            self.close()
            raise
        if ready.get("event") != "ready":
            self.close()
            raise VLMWorkerError(f"MLX 작업자 시작 실패: {ready.get('error', ready)}{self._stderr_hint()}")
        self.ready = ready

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _pump_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_tail.append(line.rstrip())

    def _stderr_hint(self) -> str:
        tail = [line for line in self.stderr_tail if line.strip()][-5:]
        return (" | stderr: " + " / ".join(tail)) if tail else ""

    def _read_message(self, timeout_s: float, what: str) -> dict[str, Any]:
        """다음 JSON 응답 한 줄. 시간 초과면 작업자를 끝내고 `VLMWorkerTimeout`, 종료면 `VLMWorkerError`."""
        deadline = perf_counter() + timeout_s
        while True:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                self.proc.kill()  # 멈춘 작업자는 종료 요청을 읽지 못하므로 바로 끝낸다.
                self.close()
                raise VLMWorkerTimeout(f"MLX 작업자 {what} 시간 초과({timeout_s:.1f}s), 작업자 종료{self._stderr_hint()}")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                code = self.proc.wait()
                raise VLMWorkerError(f"MLX 작업자가 {what} 중 종료됨(코드 {code}){self._stderr_hint()}")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self.stderr_tail.append(f"[stdout 비프로토콜] {line.rstrip()}")
                continue
            if isinstance(message, dict):
                return message

    def request(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        with self._lock:
            if self.proc.poll() is not None:
                raise VLMWorkerError(f"MLX 작업자가 이미 종료됨(코드 {self.proc.returncode}){self._stderr_hint()}")
            self._next_id += 1
            req_id = self._next_id
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(json.dumps({**payload, "id": req_id}) + "\n")
                self.proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise VLMWorkerError(f"MLX 작업자에 요청 전송 실패: {exc}{self._stderr_hint()}") from exc
            while True:
                message = self._read_message(timeout_s, f"{payload.get('op')} 응답")
                if message.get("id") != req_id:
                    continue  # 시간 초과 뒤에는 작업자를 끝내므로 다른 id는 정상 흐름에서 오지 않는다.
                if not message.get("ok"):
                    raise VLMWorkerError(f"MLX 작업자 요청 실패: {message.get('error')}")
                return message

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    def close(self) -> None:
        self._finalizer()


class Qwen3MLXClassifier(TwoStageMaterialClassifier):
    """Qwen3-VL-8B(MLX) 작업자 기반 판정기. `load()`로 팔이 움직이기 전에 미리 띄울 수 있다."""

    judge_id: str = "qwen3_mlx_8b"
    supports_wrist_views: bool = True
    supports_token_scores: bool = True

    def __init__(self, settings: Qwen3MLXSettings, *, worker_script: Path = WORKER_SCRIPT) -> None:
        ans_fmt = "json" if settings.prompt_name == "OPEN_WORLD_JSON_PROMPT" else "material"
        profile: QwenProfile = replace(DEFAULT_QWEN_PROFILE, prompt=PROMPTS[settings.prompt_name],
                                       answer_format=ans_fmt, verify_film=settings.verify_film)
        super().__init__(profile=profile)
        self.settings = settings
        self.worker_script = worker_script
        self._worker: _Worker | None = None
        self._deadline_monotonic: float | None = None

    def set_deadline(self, deadline_monotonic: float | None) -> None:
        """판 전역 마감 시각(`time.monotonic()` 기준)을 설정해 로드·생성 타임아웃을 제한한다."""
        self._deadline_monotonic = None if deadline_monotonic is None else float(deadline_monotonic)

    def _effective_timeout(self, base_timeout_s: float, what: str) -> float:
        if self._deadline_monotonic is None:
            return float(base_timeout_s)
        rem = self._deadline_monotonic - time.monotonic()
        if rem <= 0.5:
            raise VLMWorkerTimeout(f"판 잔여 시간 부족({rem:.2f}s)으로 MLX 작업자 {what} 생략")
        return min(float(base_timeout_s), rem)

    @classmethod
    def from_config(cls, data: Mapping[str, Any] | None = None) -> Qwen3MLXClassifier:
        return cls(load_qwen3_mlx_settings(data))

    @property
    def load_ms(self) -> float | None:
        """작업자가 보고한 모델 로드 시간(ms). 아직 띄우지 않았으면 None."""
        return None if self._worker is None else float(self._worker.ready.get("load_ms", 0.0))

    def load(self) -> None:
        """작업자를 띄우고 모델 로드 완료(ready)까지 기다린다. 이미 살아 있으면 아무것도 하지 않는다."""
        if self._worker is not None and self._worker.alive:
            return
        if not self.settings.python.is_file():
            raise FileNotFoundError(f"Qwen3-VL MLX 작업자 파이썬 없음: {self.settings.python}")
        if not self.settings.model_dir.is_dir():
            raise FileNotFoundError(f"Qwen3-VL MLX 모델 폴더 없음: {self.settings.model_dir}")
        load_t = self._effective_timeout(self.settings.load_timeout_s, "모델 로드")
        argv = [str(self.settings.python), str(self.worker_script), "--model", str(self.settings.model_dir)]
        self._worker = _Worker(argv, load_t)

    def close(self) -> None:
        """작업자 프로세스를 정리한다. 여러 번 불러도 된다(프로세스 종료 시에도 자동 정리)."""
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def worker_stats(self) -> dict[str, Any]:
        """작업자 최대 RSS·MLX 최대/현재 메모리(바이트)."""
        self.load()
        assert self._worker is not None
        return self._worker.request({"op": "stats"}, self._effective_timeout(self.settings.request_timeout_s, "통계 조회"))

    def score_tokens(self, image: Image.Image, prompt: str, candidates: Sequence[str | int]) -> dict[str, Any]:
        """생성과 동일한 상주 작업자에서 첫 토큰 로그확률 및 진단 정보를 받는다."""
        self.load()
        assert self._worker is not None
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        return self._worker.request({
            "op": "score_tokens", "prompt": prompt, "candidates": list(candidates),
            "image_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }, self._effective_timeout(self.settings.request_timeout_s, "토큰 채점"))

    def score_first_token(self, image: Image.Image, prompt: str, candidates: Sequence[str]) -> dict[str, float]:
        return {key: float(value) for key, value in self.score_tokens(image, prompt, candidates)["logprobs"].items()}

    def _generate(self, image: Image.Image, prompt: str) -> str:
        self.load()
        assert self._worker is not None
        req_t = self._effective_timeout(self.settings.request_timeout_s, "추론")
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        json_request = self.settings.prompt_name == "OPEN_WORLD_JSON_PROMPT" or prompt.endswith(TWO_VIEW_JSON_PROMPT)
        max_tok = max(self.settings.max_new_tokens, 64) if json_request else self.settings.max_new_tokens
        reply = self._worker.request({
            "op": "generate", "prompt": prompt, "max_tokens": max_tok,
            "image_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }, req_t)
        return str(reply["text"])

    def __enter__(self) -> Qwen3MLXClassifier:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

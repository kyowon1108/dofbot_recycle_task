"""오케스트레이터 공통부: 10Hz 자동 녹화(물체 1개 = 에피소드 1개).

격리 원칙: 녹화기 호출(`start`/`set_phase`/`record_step`/`finish`)은 전부 try/except로 감싸며, `set_phase`·`record_step`은
녹화 스레드(`_PhaseTicker`)에서만 부른다. 녹화가 예외를 내거나 멈춰도 팔 명령 흐름은 기다리거나 멈추지 않는다.
  - `rec_start`: 에피소드 시작(실패하면 이 물체는 기록 없이 진행)
  - `_PhaseTicker`: fps 주기로 phase·실측·카메라 프레임 기록
  - `rec_finish`: 저장(이름 충돌 1회 재시도) 또는 버림
실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .arm_ports import ArmPort, FramePort
from .collector import EpisodeRecorder
from .orch_settings import OrchestratorSettings

if TYPE_CHECKING:  # 타입 표기 전용(실행 시 임포트 없음)
    from .stage_plan import PickPlan


@dataclass
class RecordStats:
    enabled: bool = False
    episode_id: str = ""
    episode_dir: Optional[str] = None
    frames: int = 0
    state_misses: int = 0
    frame_errors: int = 0
    errors: int = 0
    error_samples: List[str] = field(default_factory=list)
    overruns: int = 0
    disabled_reason: str = ""
    warnings: List[str] = field(default_factory=list)

    def add_error(self, where: str, exc: BaseException) -> None:
        self.errors += 1
        if len(self.error_samples) < 5:
            self.error_samples.append(f"{where}: {type(exc).__name__}: {exc}")


class _PhaseTicker(threading.Thread):
    """`set_phase()`·`record_step()`을 fps 주기로 부르는 녹화 전용 스레드. 예외는 모두 여기서 삼킨다."""

    def __init__(self, recorder: EpisodeRecorder, arm: ArmPort, frames: Optional[FramePort],
                 settings: OrchestratorSettings, stats: RecordStats, phase: str, action: Sequence[float]):
        super().__init__(name="oracle-recorder", daemon=True)
        self.recorder, self.arm, self.frames, self.stats = recorder, arm, frames, stats
        self.period = 1.0 / max(1, int(settings.record_fps))
        self.max_consec = int(settings.record_max_consecutive_errors)
        self._lock = threading.Lock()
        self._phase, self._action = phase, tuple(float(v) for v in action)
        self._applied: Optional[str] = None
        self._step_label: str = ""
        self._attempt_index: int = 0
        self._applied_attempt: Optional[Tuple[int, str]] = None
        self._consec = 0
        self._stop_evt = threading.Event()

    def set_target(
        self,
        phase: str,
        action: Sequence[float],
        *,
        step_label: str = "",
        attempt_index: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._phase = phase
            self._action = tuple(float(v) for v in action)
            self._step_label = step_label
            if attempt_index is not None:
                self._attempt_index = int(attempt_index)

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        try:
            next_t = time.monotonic()
            while not self._stop_evt.is_set():
                if not self.stats.disabled_reason:
                    self._tick()
                next_t += self.period
                delay = next_t - time.monotonic()
                if delay < 0.0:
                    self.stats.overruns += 1
                    next_t, delay = time.monotonic(), 0.0
                self._stop_evt.wait(delay)
        except BaseException as exc:  # 스레드가 죽어도 팔 제어에는 영향 없음
            self.stats.add_error("녹화 스레드", exc)
            self.stats.disabled_reason = f"녹화 스레드 종료: {exc}"

    def _tick(self) -> None:
        with self._lock:
            phase, action = self._phase, self._action
            attempt_idx, step_label = self._attempt_index, self._step_label
        try:
            if phase != self._applied:
                self.recorder.set_phase(phase)
                self._applied = phase
            if (attempt_idx, step_label) != self._applied_attempt:
                set_attempt = getattr(self.recorder, "set_attempt", None)
                if set_attempt is not None:
                    set_attempt(attempt_idx, step_label)
                self._applied_attempt = (attempt_idx, step_label)
            state = self.arm.read_state()
            if state is None:
                self.stats.state_misses += 1  # 실측 없는 프레임은 가짜로 채우지 않고 건너뜀
                return
            top = wrist = None
            if self.frames is not None:
                try:
                    top, wrist = self.frames.grab()
                except Exception:
                    self.stats.frame_errors += 1
            self.recorder.record_step(state, action, top_jpeg=top, wrist_jpeg=wrist)
            self.stats.frames += 1
            self._consec = 0
        except Exception as exc:
            self.stats.add_error("record", exc)
            self._consec += 1
            if self._consec >= self.max_consec:
                self.stats.disabled_reason = f"기록 예외 {self._consec}회 연속 → 이 에피소드 기록 중단(팔은 계속)"


def _extract_target_obs(target: Any) -> Dict[str, Any]:
    if is_dataclass(target) and not isinstance(target, type):
        return asdict(target)
    if isinstance(target, Mapping):
        return dict(target)
    keys = (
        "track_id", "material", "confidence",
        "x_cm", "y_cm", "width_cm", "length_cm", "height_cm",
        "source", "posture", "grasp_yaw_deg",
    )
    return {k: getattr(target, k) for k in keys if hasattr(target, k)}


def _extract_plan_meta(plan: Any) -> Dict[str, Any]:
    grasp = getattr(plan, "grasp", None)
    drop = getattr(plan, "drop", None)
    neighbors = getattr(plan, "neighbors", ())
    drop_xy = getattr(drop, "target_xy_cm", None) if drop is not None else None
    return {
        "strategy_primitive": str(getattr(plan, "strategy_primitive", "")),
        "profile": str(getattr(plan, "profile", "")),
        "grasp_pad_z_cm": float(getattr(plan, "grasp_pad_z_cm", 0.0)),
        "open_deg": float(getattr(plan, "open_deg", 0.0)),
        "close_deg": float(getattr(plan, "close_deg", 0.0)),
        "grasp_signed_tilt_deg": float(getattr(grasp, "signed_tilt_deg", 0.0)) if grasp is not None else 0.0,
        "grasp_shoulder_load": float(getattr(grasp, "shoulder_load", 0.0)) if grasp is not None else 0.0,
        "n_neighbors": len(neighbors) if neighbors is not None else 0,
        "drop_target_xy_cm": [float(v) for v in drop_xy] if drop_xy is not None else [],
    }


def rec_start(recorder: Optional[EpisodeRecorder], plan: "PickPlan", stats: RecordStats) -> bool:
    """에피소드 시작. 녹화기가 없거나 start가 실패하면 False(이 물체는 기록 없이 진행)."""
    if recorder is None:
        stats.disabled_reason = "녹화기 없음"
        return False
    try:
        stats.episode_id = recorder.start(plan.target.material, source_mode="oracle_real")
        stats.enabled = True
        set_meta = getattr(recorder, "set_episode_meta", None)
        if set_meta is not None:
            try:
                set_meta(
                    target_obs=_extract_target_obs(plan.target),
                    plan_meta=_extract_plan_meta(plan),
                )
            except Exception as exc:
                stats.add_error("set_episode_meta", exc)
        return True
    except Exception as exc:
        stats.add_error("start", exc)
        stats.disabled_reason = "start 실패"
        return False


def rec_finish(
    recorder: Optional[EpisodeRecorder],
    stats: RecordStats,
    ticker: Optional[_PhaseTicker],
    success: bool,
    note: str,
    async_write: bool = False,
) -> None:
    """에피소드 저장 또는 버림. 녹화 스레드가 아직 살아 있으면 녹화기를 건드리지 않는다."""
    if recorder is None or not stats.enabled:
        return
    if ticker is not None and ticker.is_alive():
        # 녹화 스레드가 멈춰 있음: 같은 녹화기를 동시에 건드리지 않고 이 에피소드를 버리지도 않는다(스레드가 쥐고 있음)
        stats.disabled_reason = stats.disabled_reason or "녹화 스레드 종료 대기 시간 초과 → 저장 생략"
        return
    if stats.frames == 0:
        stats.disabled_reason = stats.disabled_reason or "기록 프레임 0 → 저장 생략"
        try:
            recorder.discard()
        except Exception as exc:
            stats.add_error("discard", exc)
        return
    wrist_warn = ""
    if stats.frames >= 20:
        get_health = getattr(recorder, "camera_health", None)
        if callable(get_health):
            try:
                health = get_health()
                wrist_uniq = int(health.get("unique_frames", {}).get("wrist", 0))
                if wrist_uniq <= 2:
                    wrist_warn = f"손목 카메라 프레임 정체 의심(unique={wrist_uniq}/{stats.frames})"
                    stats.warnings.append(wrist_warn)
            except Exception as exc:
                stats.add_error("camera_health", exc)
    full_note = note if not stats.errors else f"{note} | 기록 예외 {stats.errors}회"
    if wrist_warn:
        full_note = f"{full_note} | {wrist_warn}" if full_note else wrist_warn
    finish_fn = getattr(recorder, "finish_async", None) if async_write else recorder.finish
    if finish_fn is None:
        finish_fn = recorder.finish
    for attempt in range(2):
        try:
            stats.episode_dir = str(finish_fn(success=success, note=full_note))
            return
        except FileExistsError as exc:
            stats.add_error("finish", exc)
            if attempt == 0:
                try:
                    recorder.rename_episode(f"{stats.episode_id}_r{int(time.time() * 1000) % 100000}")
                    continue
                except Exception as exc2:
                    stats.add_error("rename", exc2)
            break
        except Exception as exc:
            stats.add_error("finish", exc)
            break
    try:
        recorder.discard()
    except Exception as exc:
        stats.add_error("discard", exc)

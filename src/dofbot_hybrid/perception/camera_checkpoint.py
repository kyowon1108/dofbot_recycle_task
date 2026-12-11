"""Park 경계에서 프레임을 모아 외부 보정을 검사·교체하는 실행 어댑터."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..config import CONFIG_DIR, load_json_config
from .camera_drift import CameraDriftMonitor, ExtrinsicHealthReport, MarkerBoard, OnlineExtrinsicCalibrator, ParkObservation
from .nadir_geometry import VirtualNadirProjector
from .ribbon_pose_store import PoseStore

type ReadArm = Callable[[], tuple[Sequence[float | None] | None, bool]]
type ReadFrame = Callable[[float], np.ndarray]


@dataclass(frozen=True, slots=True)
class CheckpointResult:
    health: ExtrinsicHealthReport | None
    action: str
    reloaded: bool = False
    post_err_px: float | None = None


class CameraDriftCheckpoint:
    """읽기 콜백만 받아 작동한다. 모니터링만으로 팔의 경로를 바꾸지 않는다."""

    def __init__(self, projector: VirtualNadirProjector, *, mode: str | None = None,
                 config: Mapping | None = None, store: PoseStore | None = None) -> None:
        self.projector = projector
        self.cfg = load_json_config("camera_drift.json") if config is None else config
        self.mode = self.cfg["mode"] if mode is None else mode
        if self.mode not in ("off", "shadow", "auto"):
            raise ValueError(f"지원하지 않는 카메라 보정 모드: {self.mode}")
        self.store = store or PoseStore(CONFIG_DIR / self.cfg["pose_path"])
        self.monitor = CameraDriftMonitor(MarkerBoard(projector, config=self.cfg), self.cfg)
        self.calibrator = OnlineExtrinsicCalibrator(self.monitor)
        self._pose_bytes: bytes | None = None

    def sync_pose(self, *, own_writer: bool = False) -> bool:
        try:
            current = self.store.path.read_bytes() if own_writer else self.store.read_stable()
        except BlockingIOError:
            return False
        if current == self._pose_bytes:
            return False
        payload = json.loads(current)
        state = self.projector.snapshot()
        robot = payload["robot"]
        changed = (not np.allclose(state.r_vec.ravel(), robot["rvec"], atol=1e-9, rtol=0) or
                   not np.allclose(state.t_vec.ravel(), robot["tvec_cm"], atol=1e-9, rtol=0) or
                   not np.allclose(state.r_mat, robot["R_robot_to_cam"], atol=1e-9, rtol=0))
        if changed:
            self.projector.reload_pose(payload)
            self.monitor.reset()
        # 다른 프로세스에서 교체했을 수 있으므로 안전 모듈의 JSON 캐시도 같이 무효화한다.
        load_json_config.cache_clear()
        self._pose_bytes = current
        return changed

    def run(self, read_arm: ReadArm, grab: ReadFrame, *, deadline: float | None = None,
            first_frame: np.ndarray | None = None) -> CheckpointResult:
        if self.mode == "off":
            return CheckpointResult(None, "off")
        reloaded = False
        try:
            reloaded = self.sync_pose()
            if self._pose_bytes is None:
                return CheckpointResult(None, "pose_busy")
            q, busy = read_arm()
            if not self.monitor.is_parked(q, busy):
                self.monitor.shock_streak = 0
                return CheckpointResult(None, "not_parked", reloaded)
            if first_frame is None:
                self._wait(self.cfg["settle_s"], deadline)
            first = self._sample(read_arm, grab, deadline, first_frame)
            a = self.monitor.board.detect(first.frame_bgr)
            report = self.monitor.inspect(first, corners=a)
            if report.skipped_reason:
                return CheckpointResult(report, report.skipped_reason, reloaded)
            # 충격은 동일 Park 구간의 fresh 프레임에서만 연속 충격으로 인정한다.
            if self.monitor.shock_streak == 1:
                self._wait(self.cfg["confirm_gap_s"], deadline)
                second = self._sample(read_arm, grab, deadline)
                b = self.monitor.board.detect(second.frame_bgr)
                report = self.monitor.inspect(second, corners=b, scene_static=self.monitor.scene_static(first, second, a, b))
            if report.trigger_reason == "none":
                return CheckpointResult(report, report.skipped_reason or "observed", reloaded)
            if self.mode == "auto" and self.store.in_cooldown(self.cfg["cooldown_s"]):
                return CheckpointResult(report, "cooldown", reloaded)
            # 8장 연속 프레임은 감시 프레임과 분리하여 새로 수집한다.
            samples = []
            for _ in range(self.cfg["n_frames"]):
                self._wait(self.cfg["sample_gap_s"], deadline)
                samples.append(self._sample(read_arm, grab, deadline))
            previous = self._pose_bytes
            assert previous is not None
            proposal = self.calibrator.propose(samples, json.loads(previous))
            if proposal.payload is None or proposal.shadow is None:
                return CheckpointResult(report, proposal.reason, reloaded)
            if self.mode == "shadow":
                return CheckpointResult(report, "shadow_ready", reloaded, proposal.error_px)
            with self.store.writer():
                if self.store.in_cooldown(self.cfg["cooldown_s"]):
                    return CheckpointResult(report, "cooldown", reloaded)
                q, busy = read_arm()
                if not self.monitor.is_parked(q, busy):
                    return CheckpointResult(report, "park_lost", reloaded)
                if deadline is not None and time.monotonic() + self.cfg["confirm_gap_s"] >= deadline:
                    return CheckpointResult(report, "postcheck_time_budget", reloaded)
                committed = self.store.commit(previous, proposal.payload)
                if committed is None:
                    return CheckpointResult(report, "pose_changed_elsewhere", reloaded)
                # 디스크 교체 직후 fresh 프레임으로 확인한다. 실패 시 캐시/포즈 모두 복구한다.
                self.projector._swap_state(proposal.shadow.snapshot())
                verified = False
                error = None
                try:
                    self._wait(self.cfg["confirm_gap_s"], deadline)
                    post = self._sample(read_arm, grab, deadline)
                    seen = self.monitor.board.detect(post.frame_bgr)
                    matching = {mid: seen[mid] for mid in proposal.marker_ids if mid in seen}
                    if (len(matching) >= self.cfg["min_marker_total"]
                            and min(self.monitor.board.sides(matching)) >= self.cfg["min_marker_side"]):
                        state = self.projector.snapshot()
                        error = float(np.linalg.norm(self.monitor.board.residuals(matching, state.r_vec, state.t_vec),
                                                     axis=1).mean())
                        last = samples[-1]
                        verified = bool(np.isfinite(error) and error <= self.cfg["postcheck_mean_px"] and
                                        self.monitor.scene_static(last, post, self.monitor.board.detect(last.frame_bgr), seen))
                except (OSError, ValueError, cv2.error):
                    pass
                finally:
                    if not verified:
                        try:
                            restored = self.store.rollback(committed)
                        finally:
                            self._pose_bytes = None
                            self.sync_pose(own_writer=True)
                self.monitor.reset()
                if verified:
                    self._pose_bytes = committed
                    return CheckpointResult(report, "committed", True, error)
                return CheckpointResult(report, "rolled_back" if restored is not None else "pose_changed_elsewhere",
                                        True, error)
        except (OSError, ValueError, cv2.error) as exc:
            self.monitor.shock_streak = 0
            return CheckpointResult(None, f"check_error:{type(exc).__name__}", reloaded)

    def _sample(self, read_arm: ReadArm, grab: ReadFrame, deadline: float | None,
                first_frame: np.ndarray | None = None) -> ParkObservation:
        before, busy = read_arm()
        if not self.monitor.is_parked(before, busy):
            raise ValueError("프레임 수집 전 Park 이탈")
        remaining = 2.5 if deadline is None else min(2.5, deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("카메라 검사 시간 초과")
        frame = grab(remaining) if first_frame is None else first_frame
        after, busy = read_arm()
        if not self.monitor.is_parked(after, busy):
            raise ValueError("프레임 수집 후 Park 이탈")
        return ParkObservation(frame, after, busy)

    @staticmethod
    def _wait(seconds: float, deadline: float | None) -> None:
        if deadline is not None and time.monotonic() + seconds >= deadline:
            raise TimeoutError("카메라 검사 시간 부족")
        time.sleep(seconds)


class RibbonFrameReader:
    """같은 캡처 시퀀스를 여러 독립 보정 프레임으로 세지 않는다."""

    def __init__(self, cam_url: str) -> None:
        self.cam_url = cam_url
        self._last_key: tuple[str, str] | bytes | None = None

    def __call__(self, timeout_s: float) -> np.ndarray:
        from ..dashboard.camera_proxy import fetch_frame_jpeg

        raw, meta = fetch_frame_jpeg(self.cam_url, "ribbon", timeout_s=timeout_s)
        key = (meta["X-Config-Id"], meta["X-Seq"]) if meta["X-Seq"] else raw
        if key == self._last_key:
            raise ValueError("리본 서버가 이전 보정 프레임을 다시 보냈습니다.")
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("리본 보정 JPEG를 디코딩하지 못했습니다.")
        self._last_key = key
        return frame


class DetectorDriftSession:
    """검출기와 동일한 projector를 사용하고 다음 프레임 전에 부가 캐시를 갱신한다."""

    def __init__(self, detector, cam_url: str, *, mode: str | None = None) -> None:
        self.detector = detector
        self.frames = RibbonFrameReader(cam_url)
        self.checkpoint = CameraDriftCheckpoint(detector.drift_projector(), mode=mode)

    def run(
        self,
        read_arm: ReadArm,
        *,
        deadline: float | None = None,
        observe: bool = True,
        first_frame: np.ndarray | None = None,
    ) -> CheckpointResult:
        if self.checkpoint.mode == "off":
            return CheckpointResult(None, "off")
        try:
            result = (
                self.checkpoint.run(read_arm, self.frames, deadline=deadline, first_frame=first_frame)
                if observe
                else CheckpointResult(None, "deferred", self.checkpoint.sync_pose())
            )
            if result.reloaded:
                payload = load_json_config(self.checkpoint.cfg["pose_path"])
                self.detector.refresh_pose_dependents(payload)
            return result
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            return CheckpointResult(None, f"check_error:{type(exc).__name__}")

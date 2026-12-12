"""골든 확장용 가짜 서버·카메라·시계. Mac Python 3.12, 각도 도·시간 ms/s."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, assert_never

import cv2
import numpy as np
from pydantic import JsonValue

from dofbot_hybrid.arm_ports import HardwareArm
from dofbot_hybrid.hw_client import RobotHTTPError
from dofbot_hybrid.live_detector import DetectionBatch
from dofbot_hybrid.vision_bridge import DetectedObject

type Payload = dict[str, JsonValue]
type Trace = list[Payload]
type CloseReply = Literal["contact", "empty", "lag", "stall"]


class FakeClock:
    """명령·대기 시간이 경과할 때만 움직이는 판 시계."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    perf_counter = monotonic

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@dataclass(frozen=True, slots=True)
class Replies:
    """가짜 서버 응답 규칙. 하드웨어 임계값이나 보정이 아니다."""

    closes: tuple[CloseReply, ...] = ()
    reject_goal: tuple[float, ...] | None = None
    reject_count: int = 0
    wrist: Literal["blank", "missing"] = "missing"
    reject_stream: bool = False


class FakeClient:
    """서버 응답을 재생하고 실제 포트 요청 순서를 한 타임라인에 적는다."""

    def __init__(self, start: Sequence[float], clock: FakeClock, replies: Replies) -> None:
        self.q = list(start)
        self.open_deg = float(start[5])
        self.clock = clock
        self.replies = replies
        self.trace: Trace = []
        self.closes = 0
        self.rejects = 0
        self.reads = 0
        self.stage_policy = "risk"
        self.next_read_j6: float | None = None

    def log(self, kind: str, **fields: JsonValue) -> None:
        self.trace.append({"kind": kind, **fields})

    def get_robot_state(self) -> Payload:
        self.reads += 1
        if self.next_read_j6 is not None:
            self.q[5] = self.next_read_j6
            self.next_read_j6 = None
        self.log("state", angles_deg=list(self.q))
        return {"actual_deg": list(self.q), "speed_config": {"stage_policy": self.stage_policy}}

    def _accept(self, goal: Sequence[float], ms: int) -> Payload:
        actual = list(goal)
        # 기존 시험의 응답 패턴. 열린 40도에서 100도 이상의 닫기 명령에만 각본을 적용한다.
        if goal[5] >= 100.0 > self.q[5]:
            reply = self.replies.closes[self.closes] if self.closes < len(self.replies.closes) else "contact"
            self.closes += 1
            match reply:
                case "contact":
                    actual[5] -= 14.0
                case "empty":
                    actual[5] = goal[5]
                case "lag":
                    actual[5] -= 5.0
                    self.next_read_j6 = float(goal[5])
                case "stall":
                    actual[5] = self.open_deg + 1.0
                case unreachable:
                    assert_never(unreachable)
            self.log("close_reply", reply=reply, actual_deg=actual[5])
        self.q = actual
        self.clock.sleep(ms / 1000)
        return {"ok": True, "actual_deg": list(actual), "stopped_deg": actual[5]}

    def move_joints(self, angles: Sequence[float], ms: int, **options: JsonValue) -> Payload:
        self.log("joints", angles_deg=list(angles), duration_ms=ms, options=options)
        if tuple(angles) == self.replies.reject_goal and self.rejects < self.replies.reject_count:
            self.rejects += 1
            self.log("path_rejected", attempt=self.rejects)
            raise self._path_reject("joints")
        return self._accept(angles, ms)

    def move_gripper(self, angle: float, ms: int, **options: JsonValue) -> Payload:
        self.log("gripper", angle_deg=angle, duration_ms=ms, options=options)
        return self._accept([*self.q[:5], angle], ms)

    def move_stream(self, points: Sequence[Sequence[float]], ms_list: Sequence[int], **options: JsonValue) -> Payload:
        self.log("stream", waypoints_deg=[list(q) for q in points], duration_ms=list(ms_list), options=options)
        if self.replies.reject_stream:
            self.log("stream_rejected")
            raise self._path_reject("stream")
        self.q = list(points[-1])
        self.clock.sleep(sum(ms_list) / 1000)
        return {"ok": True, "actual_deg": list(self.q)}

    def get_frame_jpeg(self, name: str) -> bytes | None:
        self.log("jpeg", camera=name, reply=self.replies.wrist)
        if self.replies.wrist == "blank":
            ok, encoded = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
            if ok:
                return encoded.tobytes()
        return None

    @staticmethod
    def _path_reject(endpoint: str) -> RobotHTTPError:
        reason = "경로 10/200에서 바닥 여유 위반"
        return RobotHTTPError(400, f"http://golden-arm.invalid/{endpoint}", reason, {"ok": False, "reason": reason})

    def set_speed_config(self, *, stage_policy: str, note: str) -> Payload:
        self.stage_policy = stage_policy
        self.log("speed_config", stage_policy=stage_policy, note=note)
        return {"ok": True}


class SequentialArm(HardwareArm):
    """같은 가짜 서버에 연결하되 순차 실행기 분기를 선택한다."""

    supports_stream_and_gripper = False


class FakeDetector:
    """녹화·모델 없이 프레임별 고정 검출값을 제공한다."""

    decision_frames = 1
    state_judge_enabled = False

    def __init__(self, client: FakeClient, batches: Sequence[Sequence[DetectedObject]]) -> None:
        self.client = client
        self.batches = batches
        self.grabs = 0

    def grab_frame(self, cam_url: str) -> np.ndarray:
        self.client.log("grab_frame", camera=cam_url, frame=self.grabs)
        self.grabs += 1
        return np.full((4, 4, 3), self.grabs - 1, dtype=np.uint8)

    def detect(
        self, image: np.ndarray, *, occupied_sheets: set[str] | None = None, **options: JsonValue,
    ) -> DetectionBatch:
        index = int(image[0, 0, 0])
        objects = self.batches[index] if index < len(self.batches) else ()
        self.client.log("detect", frame=index, options=options, tracks=[o.track_id for o in objects],
                        occupied_sheets=None if occupied_sheets is None else sorted(occupied_sheets))
        return DetectionBatch(list(objects), {}, {})

    def reset_history(self) -> None:
        self.client.log("reset_history")

    def set_deadline(self, deadline: float | None) -> None:
        remaining = None if deadline is None else deadline - self.client.clock.monotonic()
        self.client.log("detector_deadline", remaining_s=remaining)

    def save_debug_overlay(self, image: np.ndarray, batch: DetectionBatch, out: Path) -> None:
        self.client.log("overlay", frame=int(image[0, 0, 0]), tracks=[o.track_id for o in batch.objects], filename=out.name)

    def close(self) -> None:
        self.client.log("detector_close")

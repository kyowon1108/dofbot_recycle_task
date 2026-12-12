"""손목 확인 자세로 이동·촬영한 뒤 원래 자세로 복귀하는 opt-in 컨트롤러."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import md5
from time import sleep

import cv2
import numpy as np

from ..arm_ports import ArmPort
from ..kinematics import base_angle
from ..vision_bridge import DetectedObject


class ActivePeekMotionError(RuntimeError):
    """이동 여부 또는 시작 자세로의 복귀를 확인할 수 없다."""


@dataclass(frozen=True, slots=True)
class ActivePeekPreset:
    """각도·촬영 간격 기본값 출처는 Step B 지시서의 180° 스윕 프리셋이다."""

    j1_min_deg: float = 5.0
    j1_max_deg: float = 175.0
    mid_radius_cm: tuple[float, float] = (14.0, 23.0)
    mid_pitch_deg: float = 130.0
    outer_pitch_deg: float = 135.0
    tail_deg: tuple[float, float, float, float] = (0.0, 0.0, 86.0, 40.0)
    frame_gap_s: float = 0.15

    def pose_for(self, x_cm: float, y_cm: float, *, high_obstacle: bool = False) -> tuple[float, ...]:
        j1 = min(self.j1_max_deg, max(self.j1_min_deg, base_angle(x_cm, y_cm)))
        radius = math.hypot(x_cm, y_cm)
        mid = self.mid_radius_cm[0] <= radius <= self.mid_radius_cm[1] and not high_obstacle
        return (j1, self.mid_pitch_deg if mid else self.outer_pitch_deg, *self.tail_deg)


class ActivePeekController:
    """이미 승인된 라운드의 팔 포트와 안전 콜백만 사용한다. 자체 접속은 하지 않는다."""

    def __init__(self, arm: ArmPort, read_wrist: Callable[[], bytes | None], *,
                 preset: ActivePeekPreset = ActivePeekPreset(), wait: Callable[[float], None] = sleep) -> None:
        self.arm = arm
        self.read_wrist = read_wrist
        self.preset = preset
        self.wait = wait

    def capture(self, target: DetectedObject, *,
                approve_segment: Callable[[Sequence[float], Sequence[float]], int | None],
                high_obstacle: bool = False) -> np.ndarray | None:
        """안전 콜백이 이동 시간(ms)을 돌려준 구간만 실행한다."""
        start = self.arm.read_state()
        if start is None:
            return None
        goal = self.preset.pose_for(target.x_cm, target.y_cm, high_obstacle=high_obstacle)
        if (duration := approve_segment(start, goal)) is None or approve_segment(goal, start) is None:
            return None
        if not self.arm.move(goal, duration).ok:
            raise ActivePeekMotionError("손목 확인 자세 이동 실패")
        try:
            self.wait(self.preset.frame_gap_s)
            first = self._read_image()
            if first is None:
                return None
            self.wait(self.preset.frame_gap_s)
            second = self._read_image()
            if second is None or first.shape != second.shape:
                return None
            if md5(first.tobytes(), usedforsecurity=False).digest() == md5(second.tobytes(), usedforsecurity=False).digest():
                return None
            return second
        finally:
            actual = self.arm.read_state()
            if (actual is None or (duration := approve_segment(actual, start)) is None
                    or not self.arm.move(start, duration).ok):
                raise ActivePeekMotionError("손목 확인 후 시작 자세 복귀 실패")

    def _read_image(self) -> np.ndarray | None:
        try:
            payload = self.read_wrist()
            return cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR) if payload else None
        except (OSError, ValueError, cv2.error):
            return None

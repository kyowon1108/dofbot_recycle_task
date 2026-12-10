"""LKW 전용 I2C 계층. 공용 dofbot/hw/arm/armlib_i2c.py @ dedca97의 변환을 계승한다.

Yahboom Arm_Lib V1.0.1의 전송 형식을 유지하되 쓰기 예외를 호출자에게 돌려준다.
Pi 3.8 호환. 모의 버스 주입 시 장치를 열지 않는다.
"""
from __future__ import annotations

import errno
import math
import os
import socket
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, NamedTuple, Optional, Protocol, Sequence

ADDR = 0x15
BUS = 1
DEVICE = f"/dev/i2c-{BUS}"
GROUP_TIME = 0x1E
GROUP_GOAL = 0x1D
SINGLE_BASE = 0x10
READ_BASE = 0x30
TORQUE = 0x1A
# Pi 공장 robot_controller.py:87–98의 축별 간격. 그룹 프레임에는 적용하지 않는다.
AXIS_GAP_S = 0.002
# 2026-11-18 LKW 서버 설정. 제조사 3ms보다 길게 시작해 실패한 축만 다시 읽는다.
READ_DELAYS_S = (0.004, 0.006, 0.008)


class Bus(Protocol):
    def write_i2c_block_data(self, address: int, register: int, data: list[int]) -> None: ...
    def write_byte_data(self, address: int, register: int, value: int) -> None: ...
    def read_word_data(self, address: int, register: int) -> int: ...


class BusWriteError(OSError):
    def __init__(self, register: int, cause: OSError) -> None:
        super().__init__(cause.errno, f"I2C 0x{ADDR:02X}/0x{register:02X} 쓰기 실패")
        self.register = register


class BusFrame(NamedTuple):
    register: int
    data: list[int]


class WriteTrace(NamedTuple):
    start_mono: float
    end_mono: float
    last_read_mono: Optional[float]
    frames: list[BusFrame]
    frame_ack_mono: list[float]


class AxisRead(NamedTuple):
    axis: int
    raw: Optional[int]
    errors: list[str]


def other_arm_users() -> list[int]:
    """같은 사용자에서 볼 수 있는 비협력 장치 점유를 시작 전에 검사한다."""
    pids = []
    for proc in Path("/proc").glob("[0-9]*"):
        pid = int(proc.name)
        if pid == os.getpid():
            continue
        try:
            holds_i2c = any(link.resolve() == Path(DEVICE) for link in (proc / "fd").iterdir())
            if not holds_i2c:
                continue
            argv = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        # Pi에서 확인한 OLED만 예외. 자체 주소가 다르지만 버스 사용량 영향은 미확인.
        if b"/home/pi/oled_yahboom/yahboom_oled.py" not in argv:
            pids.append(pid)
    return pids


def counts_to_deg(sid: int, pos: int) -> float:
    if sid == 5:
        return 270.0 * (pos - 380) / (3700 - 380)
    degrees = 180.0 * (pos - 900) / (3100 - 900)
    return 180.0 - degrees if sid in (2, 3, 4) else degrees


def _counts(sid: int, degrees: float) -> int:
    if sid in (2, 3, 4):
        degrees = 180.0 - degrees
    if sid == 5:
        return int((3700 - 380) * degrees / 270 + 380)
    return int((3100 - 900) * degrees / 180 + 900)


def _word(value: int) -> list[int]:
    if not 0 <= value <= 0xFFFF:
        raise ValueError("I2C 값이 16비트 범위 밖입니다.")
    return [value >> 8, value & 0xFF]


class ArmLibI2C:
    def __init__(self, limits: Sequence[tuple[float, float]], bus: Optional[Bus] = None) -> None:
        self.limits = tuple(limits)
        self.lock = threading.Lock()
        self._claim = None
        if bus is None:
            # 파일 생성 없이 다른 LKW 프로세스와 상호 배제. JMK 등 비협력
            # 프로세스의 동시 시작은 OS가 막지 않으므로 운영 전 점유 확인도 필요하다.
            claim = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            try:
                claim.bind("\0dofbot-arm-i2c-1")
                owners = other_arm_users()
                if owners:
                    raise OSError(errno.EBUSY, f"{DEVICE} 다른 점유 PID: {owners}")
                from smbus import SMBus

                bus = SMBus(BUS)
            except (OSError, ImportError):
                claim.close()
                raise
            self._claim = claim
        self.bus = bus
        self.last_read_mono: Optional[float] = None
        self.last_write: Optional[WriteTrace] = None
        self.read_trace: list[AxisRead] = []
        self.fault: Optional[BusWriteError] = None

    def read(self) -> list[Optional[float]]:
        angles, trace = [], []
        with self.lock:
            for sid in range(1, 7):
                reg = READ_BASE + sid
                pos, errors = None, []
                for delay in READ_DELAYS_S:
                    phase = "request"
                    try:
                        self.bus.write_byte_data(ADDR, reg, 0)
                        time.sleep(delay)
                        phase = "reply"
                        word = self.bus.read_word_data(ADDR, reg)
                    except OSError as exc:
                        errors.append(f"{phase}_errno_{exc.errno}")
                        continue
                    if word == 0:
                        errors.append("reply_zero")
                        continue
                    pos = (word >> 8 & 0xFF) | (word << 8 & 0xFF00)
                    break
                angles.append(None if pos is None else round(counts_to_deg(sid, pos), 1))
                trace.append(AxisRead(sid, pos, errors))
            self.last_read_mono = time.monotonic()
            self.read_trace = trace
        return angles

    def _write(self, frames: list[BusFrame], cancelled: Callable[[], bool], gap_s: float = 0.0) -> None:
        with self.lock:
            if self.fault is not None:
                raise self.fault
            started = time.monotonic()
            sent = []
            acknowledgements = []
            try:
                for frame in frames:
                    if cancelled():
                        break
                    if len(frame.data) == 1:
                        self.bus.write_byte_data(ADDR, frame.register, frame.data[0])
                    else:
                        self.bus.write_i2c_block_data(ADDR, frame.register, frame.data)
                    sent.append(frame)
                    acknowledgements.append(time.monotonic())
                    if gap_s and len(sent) < len(frames):
                        time.sleep(gap_s)
            except OSError as exc:
                # 첫 프레임의 오류도 MCU 수락 여부를 알 수 없다. 같은 요청에서
                # 다음 축을 보내거나 다음 요청에서 암묵적으로 재전송하지 않는다.
                self.fault = BusWriteError(frame.register, exc)
                raise self.fault from exc
            finally:
                self.last_write = WriteTrace(started, time.monotonic(), self.last_read_mono, sent, acknowledgements)

    def write(self, angles: Sequence[float], ms: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        """6축 명령은 시간과 목표 두 트랜잭션을 같은 잠금에서 연속 전송한다."""
        if len(angles) != 6:
            raise ValueError("관절 목표는 여섯 개여야 합니다.")
        self._validate(enumerate(angles, 1), ms)
        payload = [byte for sid, angle in enumerate(angles, 1) for byte in _word(_counts(sid, angle))]
        self._write([BusFrame(GROUP_TIME, _word(ms)), BusFrame(GROUP_GOAL, payload)], cancelled)

    def _validate(self, axes: Iterable[tuple[int, float]], ms: int, folded: bool = False) -> None:
        if type(ms) is not int or not 1 <= ms <= 30000:
            raise ValueError("I2C 이동 시간은 1~30000ms 정수여야 합니다.")
        for sid, angle in axes:
            if sid not in range(1, 7) or not math.isfinite(angle):
                raise ValueError("유효하지 않은 관절 번호 또는 각도입니다.")
            lo, hi = self.limits[sid - 1]
            if not folded and not lo <= angle <= hi:
                raise ValueError(f"J{sid} 목표가 명령 한계 밖입니다.")

    def write_axes(self, axes: Sequence[tuple[int, float]], ms: int, cancelled: Callable[[], bool],
                   *, folded: bool = False) -> None:
        """축별 명령. 한계 예외는 서버의 고정 접기 경로 전용이다."""
        self._validate(axes, ms, folded)
        frames = [BusFrame(SINGLE_BASE + sid, _word(_counts(sid, angle)) + _word(ms))
                  for sid, angle in axes]
        self._write(frames, cancelled, AXIS_GAP_S)

    def torque_off(self) -> None:
        self._write([BusFrame(TORQUE, [0])], lambda: False)

    def torque_on(self) -> None:
        """토크 켬(0x1A=1, 2026-12-10). members/LKW/LKW_hand_guide.py·LKW_hand_resume.py 가 12-07 실기에서 쓴 프레임과 같다.
        켜기 전에 지금 실측 자세를 목표로 먼저 쓰는 순서는 호출자(서버 Servos.torque)가 지킨다."""
        self._write([BusFrame(TORQUE, [1])], lambda: False)

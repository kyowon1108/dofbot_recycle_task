"""오케스트레이터 공통부: 팔·카메라 포트(프로토콜)와 어댑터(실기 `HardwareArm`·`HardwareFrames`, 오프라인 `SimulatedArm`).

팔 이동 응답은 `MoveAck`로 통일하고, 실패 분류는 `move_faults.classify_move`가 맡는다(`MoveAck.fault()`).
이 모듈은 스스로 Pi에 접속하지 않는다. 실기 어댑터는 이미 만든 `HardwareClient`를 감쌀 뿐이다.
단위: 관절각 서보도(deg), 이동 시간 ms. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .hw_client import HardwareClient, RobotHTTPError
from .move_faults import MoveFault, classify_move
from .orch_settings import Servo


@dataclass(frozen=True)
class MoveAck:
    ok: bool
    reason: str = ""
    raw: Optional[Dict[str, Any]] = None  # 서버 응답 본문(HTTP 오류여도 JSON 본문이면 보존)
    http_status: Optional[int] = None  # HTTP 오류 응답 코드(정상 200 응답은 None)
    error: Optional[BaseException] = field(default=None, compare=False)  # 통신 예외(서버 불통 등)

    @staticmethod
    def from_exception(exc: BaseException) -> "MoveAck":
        """예외를 이동 실패로 바꾸되 HTTP 상태·본문(`RobotHTTPError`)과 예외 자체를 분류용으로 남긴다."""
        if isinstance(exc, RobotHTTPError):
            return MoveAck(False, f"{type(exc).__name__}: {exc}", exc.body, http_status=exc.code, error=exc)
        return MoveAck(False, f"{type(exc).__name__}: {exc}", error=exc)

    def fault(self) -> MoveFault:
        return classify_move(self.ok, self.raw, http_status=self.http_status, exc=self.error, reason=self.reason)


class ArmPort(Protocol):
    def read_state(self) -> Optional[List[float]]:
        """현재 서보 6축 실측각(도). 읽기 불가면 None."""

    def move(self, servo_deg: Sequence[float], ms: int) -> MoveAck:
        """도착(또는 실패)까지 블로킹하는 관절 이동."""


class FramePort(Protocol):
    def grab(self) -> Tuple[Optional[bytes], Optional[bytes]]:
        """(top, wrist) 인코딩 이미지 바이트."""


def _valid_state(values: Any) -> Optional[List[float]]:
    if not isinstance(values, (list, tuple)) or len(values) < 6:
        return None
    if any(v is None for v in values[:6]):
        return None
    out = [float(v) for v in values[:6]]
    return out if all(math.isfinite(v) for v in out) else None


class HardwareArm:
    """`HardwareClient`(Pi 로봇 서버 5560) 어댑터. 응답 `ok is True`만 성공으로 본다."""

    supports_stream_and_gripper = True

    def __init__(self, client: HardwareClient):
        self.client = client

    def read_state(self) -> Optional[List[float]]:
        return _valid_state(self.client.get_robot_state().get("actual_deg"))

    @staticmethod
    def _ack(resp: Dict[str, Any]) -> MoveAck:
        ok = resp.get("ok") is True
        reason = "" if ok else str(resp.get("reason") or resp.get("status") or "ok가 True가 아님")
        return MoveAck(ok, reason, resp)

    def move(
        self,
        servo_deg: Sequence[float],
        ms: int,
        *,
        tol_deg: Optional[float] = None,
        max_corrections: Optional[int] = None,
        settle: Optional[bool] = None,
    ) -> MoveAck:
        kw: Dict[str, Any] = {}
        if tol_deg is not None:
            kw["tol_deg"] = tol_deg
        if max_corrections is not None:
            kw["max_corrections"] = max_corrections
        if settle is not None:
            kw["settle"] = settle
        try:
            resp = self.client.move_joints(servo_deg, ms, **kw)
        except Exception as exc:  # 통신 예외·dry_run 차단·HTTP 오류는 '이동 실패'(분류는 move_faults)
            return MoveAck.from_exception(exc)
        return self._ack(resp)

    def move_gripper(self, target_deg: float, ms: int) -> MoveAck:
        try:
            resp = self.client.move_gripper(target_deg, ms)
        except Exception as exc:
            return MoveAck.from_exception(exc)
        return self._ack(resp)

    def move_stream(
        self,
        waypoints: Sequence[Sequence[float]],
        ms_list: Sequence[int],
        **kwargs: Any,
    ) -> MoveAck:
        try:
            resp = self.client.move_stream(waypoints, ms_list, **kwargs)
        except Exception as exc:
            return MoveAck.from_exception(exc)
        return self._ack(resp)


class HardwareFrames:
    """통일 카메라 서버(5558)에서 top/wrist JPEG를 읽는다. 한쪽 실패는 None."""

    def __init__(self, client: HardwareClient, top: str, wrist: str):
        self.client, self.top, self.wrist = client, top, wrist

    def grab(self) -> Tuple[Optional[bytes], Optional[bytes]]:
        out: List[Optional[bytes]] = []
        for name in (self.top, self.wrist):
            try:
                out.append(self.client.get_frame_jpeg(name))
            except Exception:
                out.append(None)
        return out[0], out[1]


class SimulatedArm:
    """오프라인 dry-run 팔: 명령 시간 동안 선형 보간 상태를 돌려준다(네트워크 없음).

    `time_scale`로 실제 대기 시간을 줄이고, `fail_at`(0부터 명령 순번)에서 본문 없는 이동 실패(분류 불가 → 치명)를 흉내 낸다.
    `faults`는 {명령 순번: 고장} 또는 `(순번, 목표) -> 고장|None` 함수로 서버 모양 응답을 흉내 낸다. 고장 dict 키:
      - `exc`: 예외 객체(서버 불통 등). 팔은 움직이지 않는다.
      - `http`: HTTP 오류 코드(400 경로 거부 등). 팔은 움직이지 않는다(서버는 거부 시 아무것도 보내지 않음).
      - `status`·`reason`·`read_only`·`residual_max_deg`·`stopped_deg`: 응답 본문 값.
      - `offset`: 6축 도착 오차(실측 = 목표 + offset). http·exc가 없으면 팔이 그 실측까지 움직인다.
      - `ok`: True면 성공 응답(ok=True)에 위 본문 값(`stopped_deg`·`status` 등)을 붙인다(빈손 닫힘처럼 성공이지만
        실측이 의미 있는 응답 흉내). 팔은 실측(목표 + offset, J6은 `stopped_deg`가 있으면 그 값)까지 움직인다.
    """

    def __init__(
        self,
        start_deg: Sequence[float],
        *,
        time_scale: float = 1.0,
        fail_at: Optional[int] = None,
        faults: Optional[Any] = None,
    ):
        self._lock = threading.Lock()
        self._from = tuple(float(v) for v in start_deg)
        self._to = self._from
        self._t0 = time.monotonic()
        self._dur = 0.0
        self.time_scale = float(time_scale)
        self.fail_at = fail_at
        self.faults = faults if faults is not None else {}
        self.commands: List[Tuple[Servo, int]] = []

    def read_state(self) -> Optional[List[float]]:
        with self._lock:
            if self._dur <= 0.0:
                return list(self._to)
            f = min(1.0, max(0.0, (time.monotonic() - self._t0) / self._dur))
            return [a + (b - a) * f for a, b in zip(self._from, self._to)]

    def _fault_for(self, idx: int, goal: Servo) -> Optional[Mapping[str, Any]]:
        return self.faults(idx, goal) if callable(self.faults) else self.faults.get(idx)

    def _animate(self, goal: Servo, ms: int) -> None:
        cur = self.read_state()
        dur = max(0.0, ms / 1000.0 * self.time_scale)
        with self._lock:
            self._from, self._to, self._t0, self._dur = tuple(cur or goal), goal, time.monotonic(), dur
        time.sleep(dur)
        with self._lock:
            self._from, self._dur = goal, 0.0

    def move(self, servo_deg: Sequence[float], ms: int) -> MoveAck:
        idx = len(self.commands)
        goal = tuple(float(v) for v in servo_deg)
        self.commands.append((goal, int(ms)))
        if self.fail_at is not None and idx == self.fail_at:
            return MoveAck(False, "모의 이동 실패")
        fault = self._fault_for(idx, goal)
        if fault is None:
            self._animate(goal, ms)
            return MoveAck(True, "", {"ok": True, "actual_deg": list(goal)})
        if fault.get("exc") is not None:
            return MoveAck.from_exception(fault["exc"])
        if fault.get("ok"):
            actual_ok = [g + float(o) for g, o in zip(goal, fault.get("offset") or (0.0,) * 6)]
            if fault.get("stopped_deg") is not None:
                actual_ok[5] = float(fault["stopped_deg"])
            self._animate(tuple(actual_ok), ms)
            body_ok: Dict[str, Any] = {"ok": True, "actual_deg": list(actual_ok)}
            for key in ("status", "stopped_deg"):
                if key in fault:
                    body_ok[key] = fault[key]
            return MoveAck(True, "", body_ok)
        body: Dict[str, Any] = {"ok": False, "read_only": bool(fault.get("read_only", False))}
        for key in ("status", "reason", "residual_max_deg", "stopped_deg"):
            if key in fault:
                body[key] = fault[key]
        reason = str(fault.get("reason") or fault.get("status") or "모의 실패")
        if fault.get("http") is not None:
            body["actual_deg"] = self.read_state()
            return MoveAck(False, f"HTTP {fault['http']}: {reason}", body, http_status=int(fault["http"]))
        actual = tuple(g + float(o) for g, o in zip(goal, fault.get("offset") or (0.0,) * 6))
        self._animate(actual, ms)
        body["actual_deg"] = list(actual)
        body["residual_deg"] = [round(g - a, 3) for g, a in zip(goal, actual)]
        return MoveAck(False, reason, body)

"""Pi 통일 카메라 서버(5558) 및 로봇 서버(5560) HTTP 어댑터.

안전 규약(`AGENTS.md`):
  - 기본 `dry_run=True`로 생성되며, 실기 연결 전에는 어떤 네트워크 호출도 보내지 않는다.
  - 실기 실행은 반드시 사용자 승인 후 `dry_run=False`로 명시 호출한다.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Sequence
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))

# Pi 로봇 서버 확인 문구(프로토콜 상수). `pi/LKW_robot_server.py` Servos.torque·Servos.resume 과 같아야 한다.
TORQUE_ON_CONFIRM = "힘 넣기"
RESUME_CONFIRM = "재개"
# 힘을 넣은 뒤 서버가 남기는 정지 사유(`TORQUE_ON_REASON`). 대시보드는 이때만 '이동 재개'를 연다.
TORQUE_ON_STOP_REASON = "힘 넣음 · 이동 재개 확인 대기"
# 옛 Pi 서버(`/torque` 404)에서 힘 토글을 거부하는 사유(대시보드는 501로 돌려준다).
TORQUE_UNSUPPORTED_REASON = (
    "Pi 서버가 힘 토글(/torque)을 지원하지 않습니다(새 서버로 재시작 필요). "
    "옛 서버에서 /stop torque_off 로 힘을 빼면 재시작 전에는 다시 넣을 수 없어 대신 보내지 않습니다."
)


def urlopen(req: Any, timeout: Optional[float] = None):
    """로컬/직결 Pi 엔드포인트가 시스템 프록시 환경변수를 우회하도록 직접 연결한다."""
    return _NO_PROXY_OPENER.open(req, timeout=timeout)


class RobotHTTPError(RuntimeError):
    """로봇 서버 HTTP 오류 응답(400 경로 거부·403 읽기 전용·409 집게/사용 중·503 I2C 등).

    예전처럼 `RuntimeError`이고 문자열도 `HTTP {code} ({url}): {detail}` 그대로라 기존 호출자와 호환된다.
    실패 분류(`move_faults.classify_move`)를 위해 상태 코드와 JSON 본문(`status`·`reason`·`actual_deg` 등)을 보존한다.
    """

    def __init__(self, code: int, url: str, detail: str, body: Optional[Dict[str, Any]] = None):
        super().__init__(f"HTTP {code} ({url}): {detail}")
        self.code = int(code)
        self.url = url
        self.detail = detail
        self.body: Optional[Dict[str, Any]] = body

    @property
    def status(self) -> str:
        return str((self.body or {}).get("status") or "")

    @property
    def actual_deg(self) -> Optional[list]:
        return (self.body or {}).get("actual_deg")


class HardwareClient:
    """Pi 카메라(5558) · 로봇(5560) HTTP 클라이언트."""

    def __init__(
        self,
        cam_base_url: str = "http://169.254.10.10:5558",
        robot_base_url: str = "http://127.0.0.1:5560",
        *,
        dry_run: bool = True,
        timeout_s: float = 3.0,
    ):
        self.cam_base_url = cam_base_url.rstrip("/")
        self.robot_base_url = robot_base_url.rstrip("/")
        self.dry_run = bool(dry_run)
        self.timeout_s = float(timeout_s)

    def _get_json(self, url: str) -> Dict[str, Any]:
        if self.dry_run:
            raise RuntimeError(f"dry_run=True 상태에서는 네트워크 GET을 실행하지 않습니다: {url}")
        with urlopen(url, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_bytes(self, url: str) -> bytes:
        if self.dry_run:
            raise RuntimeError(f"dry_run=True 상태에서는 네트워크 GET을 실행하지 않습니다: {url}")
        with urlopen(url, timeout=self.timeout_s) as resp:
            return resp.read()

    def _post_json(self, url: str, payload: Dict[str, Any], timeout_s: Optional[float] = None) -> Dict[str, Any]:
        if self.dry_run:
            raise RuntimeError(f"dry_run=True 상태에서는 로봇 제어 POST를 실행하지 않습니다: {url}")
        body = json.dumps(payload).encode("utf-8")
        req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = ""
            body: Optional[Dict[str, Any]] = None
            try:
                raw = exc.read().decode("utf-8", "replace")
                data = json.loads(raw)
                detail = str(data.get("reason") or data.get("status") or data.get("error") or raw)
                body = data
            except Exception:
                detail = str(exc.reason)
            raise RobotHTTPError(exc.code, url, detail, body) from exc

    def get_cameras(self) -> Any:
        return self._get_json(f"{self.cam_base_url}/cameras")

    def get_frame_jpeg(self, camera_name: str) -> bytes:
        return self._get_bytes(f"{self.cam_base_url}/cam/{camera_name}/frame.jpg")

    def get_robot_state(self) -> Dict[str, Any]:
        return self._get_json(f"{self.robot_base_url}/state")

    def move_joints(
        self,
        servo_deg: Sequence[float],
        ms: int,
        *,
        objects: Optional[list] = None,
        tol_deg: Optional[float] = None,
        max_corrections: Optional[int] = None,
        settle: Optional[bool] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"target_deg": [float(v) for v in servo_deg], "ms": int(ms)}
        if objects is not None:
            payload["objects"] = objects
        if tol_deg is not None:
            payload["tol_deg"] = float(tol_deg)
        if max_corrections is not None:
            payload["max_corrections"] = int(max_corrections)
        if settle is not None:
            payload["settle"] = bool(settle)
        _add_hold_extra(payload)
        return self._post_json(
            f"{self.robot_base_url}/joints",
            payload,
            timeout_s=max(15.0, ms / 1000.0 * 1.5 + 10.0),
        )

    def move_gripper(self, target_deg: float, ms: int, **kwargs: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"target_deg": float(target_deg), "ms": int(ms), **kwargs}
        _add_hold_extra(payload)
        return self._post_json(
            f"{self.robot_base_url}/gripper",
            payload,
            timeout_s=max(15.0, ms / 1000.0 * 1.5 + 10.0),
        )

    def move_stream(self, points: Sequence[Sequence[float]], ms_list: Sequence[int], **kwargs: Any) -> Dict[str, Any]:
        payload = {"waypoints": [list(map(float, p)) for p in points], "ms": [int(m) for m in ms_list], **kwargs}
        _add_hold_extra(payload)
        return self._post_json(
            f"{self.robot_base_url}/stream",
            payload,
            timeout_s=max(25.0, sum(ms_list) / 1000.0 * 1.5 + 15.0),
        )

    def set_speed_config(
        self,
        *,
        stage_policy: Optional[str] = None,
        motion_read_quiet: Optional[bool] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if stage_policy is not None:
            payload["stage_policy"] = str(stage_policy)
        if motion_read_quiet is not None:
            payload["motion_read_quiet"] = bool(motion_read_quiet)
        if note:
            payload["note"] = str(note)
        return self._post_json(f"{self.robot_base_url}/speed_config", payload, timeout_s=5.0)

    def set_torque(self, on: bool) -> Dict[str, Any]:
        """힘 넣기/빼기(2026-12-10, 손으로 정답 자세 보여 주기). `POST /torque`만 부른다.

        옛 Pi 서버(`/torque` 없음, HTTP 404)면 빼기·넣기 모두 `TORQUE_UNSUPPORTED_REASON` 오류(`RobotHTTPError` 404)로 끝낸다.
        옛 서버에서 `/stop {"torque_off": true}`로 대신 빼면 서버 재시작 전에는 힘을 다시 넣을 수 없어 보내지 않는다
        (12-10 독립 검토 지적 1). 힘을 넣어도 서버는 정지 상태로 남는다. 이동 재개는 `resume_motion()`이 따로 한다.
        """
        on = bool(on)
        payload: Dict[str, Any] = {"on": on}
        if on:
            payload["confirm"] = TORQUE_ON_CONFIRM
        url = f"{self.robot_base_url}/torque"
        try:
            return self._post_json(url, payload)
        except RobotHTTPError as exc:
            if exc.code != 404:
                raise
            raise RobotHTTPError(404, url, TORQUE_UNSUPPORTED_REASON, exc.body) from exc

    def resume_motion(self) -> Dict[str, Any]:
        """감독 모드 정지 잠김만 푼다. 한계 밖 복귀 이동을 대신 요청하지 않는다."""
        return self._post_json(f"{self.robot_base_url}/resume", {"confirm": RESUME_CONFIRM})

    def recover_torque_pose(self) -> Dict[str, Any]:
        """사람이 승인한 한계 복귀만 보낸다. 응답 지연이나 옛 Pi 서버에서도 재시도·우회하지 않는다."""
        url = f"{self.robot_base_url}/recover_torque"
        try:
            # Pi의 복귀 시간 상한(12초)과 최종 판독·응답 여유를 넘겨 기다린다.
            return self._post_json(url, {"confirm": RESUME_CONFIRM}, timeout_s=max(self.timeout_s, 15.0))
        except RobotHTTPError as exc:
            if exc.code != 404:
                raise
            raise RobotHTTPError(404, url, "Pi 서버가 한계 복귀를 지원하지 않습니다(새 서버로 재시작 필요).", exc.body) from exc


def _add_hold_extra(payload: Dict[str, Any]) -> None:
    """2026-12-14 사용자 승인: 팔 이동·집게 요청마다 쥠 유지 여유(J6_HOLD_EXTRA_DEG)를 서버에 알린다.
    서버는 쥔 뒤 J6 명령을 멈춤각 + 이 값까지만 받는다(기본 3°). 맥 유지 명령도 같은 값을 쓰므로 둘이 어긋나면
    유지·복구 명령이 거부된다(04:20 실기: 종이팩이 눌려 멈춤각 +6°까지 닫히자 거부 → 쥔 팩을 놓침)."""
    from .orch_settings import J6_HOLD_EXTRA_DEG  # 지연 import(순환 방지)

    payload.setdefault("hold_extra_deg", float(J6_HOLD_EXTRA_DEG))

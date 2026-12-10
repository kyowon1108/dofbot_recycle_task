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
        return self._post_json(
            f"{self.robot_base_url}/joints",
            payload,
            timeout_s=max(15.0, ms / 1000.0 * 1.5 + 10.0),
        )

    def move_gripper(self, target_deg: float, ms: int, **kwargs: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"target_deg": float(target_deg), "ms": int(ms), **kwargs}
        return self._post_json(
            f"{self.robot_base_url}/gripper",
            payload,
            timeout_s=max(15.0, ms / 1000.0 * 1.5 + 10.0),
        )

    def move_stream(self, points: Sequence[Sequence[float]], ms_list: Sequence[int], **kwargs: Any) -> Dict[str, Any]:
        payload = {"waypoints": [list(map(float, p)) for p in points], "ms": [int(m) for m in ms_list], **kwargs}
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
        """힘 넣기/빼기(2026-12-10, 손으로 정답 자세 보여 주기). `POST /torque`를 먼저 부른다.

        옛 Pi 서버(`/torque` 없음, HTTP 404)면 빼기만 `POST /stop {"torque_off": true}`로 대신하고 응답에
        `fallback`을 남긴다. 옛 서버는 힘을 다시 넣는 경로가 없으므로 넣기는 명확한 오류(`RobotHTTPError` 404)로 끝낸다.
        힘을 넣어도 서버는 정지 상태로 남는다. 이동 재개는 `resume_motion()`이 따로 한다.
        """
        on = bool(on)
        payload: Dict[str, Any] = {"on": on}
        if on:
            payload["confirm"] = TORQUE_ON_CONFIRM
        url = f"{self.robot_base_url}/torque"
        try:
            # 힘 넣기는 서버가 유지 쓰기 뒤 1초 기다려 다시 읽는다(TORQUE_ON_CHECK_S). 호출자가 timeout_s 를 그보다 넉넉히 준다.
            return self._post_json(url, payload)
        except RobotHTTPError as exc:
            if exc.code != 404:
                raise
            if on:
                raise RobotHTTPError(
                    404,
                    url,
                    "Pi 서버가 힘 넣기(/torque)를 지원하지 않습니다. 새 서버 파일을 배포하고 서버를 재시작해야 합니다"
                    "(옛 서버는 재시작해야 힘이 다시 들어갑니다).",
                    exc.body,
                ) from exc
        result = self._post_json(f"{self.robot_base_url}/stop", {"torque_off": True})
        return {
            **result,
            "torque_released": True,
            "fallback": "stop_torque_off",
            "warning": "옛 Pi 서버라 /stop torque_off 로 힘을 뺐습니다. 다시 힘을 넣으려면 Pi 로봇 서버 재시작이 필요합니다.",
        }

    def resume_motion(self) -> Dict[str, Any]:
        """감독 모드 정지 잠김 풀기(`POST /resume {"confirm": "재개"}`). 힘이 빠져 있으면 서버가 거부한다."""
        return self._post_json(f"{self.robot_base_url}/resume", {"confirm": RESUME_CONFIRM})

"""팔 이동 응답·예외의 실패 분류: 판 전체 중단은 치명 실패만.

배경: 2026-12-07~08 실기(`datasets/real_raw/*/meta.json` note)에서 '도착 잔차 1.0° 초과', 서버 경로 검사 HTTP 400(바닥 여유
위반·관절 목표 한계 밖) 같은 사소한 실패가 판 전체를 멈췄다. Pi 로봇 서버는 잔차만으로 잠그지 않고 "그 자리 유지 후 계속"이
원칙이다(원본 `wt/integ2/members/LKW/pi/LKW_robot_server.py`, 읽기 전용 확인). 맥 실행기도 응답을 같은 원칙으로 나눈다.

분류(서버 응답 형태는 위 서버 소스 기준):
  OK              ok is True ('도착'·'접촉 정체'·'접촉 유지' 포함). 물체에 막혀 덜 닫힌 정상 파지도 서버는 ok=True로 준다
                  (서버 소스 1535~1544행 '접촉 유지'·'접촉 정체', 1571행 contact_inferred).
  SOFT_ARRIVAL    (가) '부정확 도착'(보정 뒤 잔차 ≤ 3°)·'잔차 초과'(3° < 잔차 ≤ HARD_RESIDUAL)·'/stream 경유 중단'·'접힘 부정확'.
                  서버가 그 자리를 유지했다 → 경고로 남기고 실측 자세를 시작점으로 다음 명령을 잇는다.
  PATH_REJECT     (나) HTTP 400 경로 검사 거부(바닥 여유·베이스·높이 등, 아무것도 보내지 않음)·속도 규칙·관절 무반응·
                  '모터 사용 중'·잠기지 않은 '중단'·'집게 부정확 도착'(= 집게 열림 실패. 서버 1546~1548행 /gripper 409:
                  열라는데 안 열렸거나 닫으라는데 시작보다 벌어짐, 1572~1573행 /joints '집게 열림 확인 실패'). 실측을 다시 읽고
                  그 단계만 복구한다(상한 있음). 집게 열림 실패가 복구 뒤에도 남으면 실행기가 치명으로 올린다(물체를 쥔 채일 수 있음).
  GRIPPER         (다) 예전 분류(2026-12-08 독립 검토 #1 전): '집게 부정확 도착'을 닫힘 접촉으로 보고 진행했다. 서버 소스상
                  이 상태는 열림 실패에서만 나오므로 지금은 분류 결과로 쓰지 않는다(상수는 호환용으로 남김).
  OBJECT_ABORT    '놓침'(운반 중 집게 놓침 감지)·서버 한계 거부(HTTP 400 '…명령 한계 밖'·'관절 목표가 한계 밖'·'경로점/경유점 관절
                  … 한계 밖'·'작업 범위·어깨 부하 한계 위반': 같은 목표는 들어 올려 다시 보내도 같은 거부)·'쥠 유지 명령이 멈춤각'
                  (쥔 J6보다 더 닫으라는 명령, 같은 J6로 다시 보내도 같은 거부). 헛복구 없이 그 물체만 포기한다.
  UNKNOWN         본문(JSON)은 있으나 아래 서버 상태 표에 없는 실패(읽기 전용 표시 없음). 실측 재판독 뒤 한 번만 복구를 시도하고,
                  그래도 안 되면 그 물체만 포기한다(판 전체를 멈추지 않음). /stream 거부는 실행기가 한 점씩 /joints로 넘긴다.
  FATAL           (라) 서버 불통(통신 예외)·dry_run·읽기 전용 잠김(403, 응답 read_only=True, 400 '읽기 전용/정지 상태')·
                  I2C 쓰기 실패(503)·잔차 > HARD_RESIDUAL(충돌·끼임 의심)·서버 '실패'·'정지'·세션 종료·'정지 또는 장면 변경'
                  (motion_blocked 1047~1054행: 상태 없이 read_only=False일 수 있음)·본문 없는 실패.
                  이것만 판을 멈춘다(외부 정지 요청은 실행기가 따로 FATAL로 다룬다).

서버 상태 문자열 전체(읽기 전용 소스 `grep status=`·`arrival(` 2026-12-08 확인): 도착·접촉 유지·접촉 정체(ok) /
부정확 도착·잔차 초과·경유 중단 / 집게 부정확 도착 / 놓침 / 관절 무반응·모터 사용 중(409) / 중단 / 실패 / I2C 쓰기 실패(503) /
/fold 전용 이미 접힘·접힘(ok)·접힘 부정확·정지 / /diagnostic/j2 전용 관측 완료·확인 불가. 상태 없는 ok=False는 /gripper 409
(사유 '정지 또는 장면 변경'·'이동 중 놓침'·'세션 또는 시도 종료'·자동 '집기 연속 2회 실패')와 HTTP 400/403 본문뿐이다.

실행 환경: Mac Python 3.12 (Pi 코드 아님).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

# --- 서버 상수(원본 LKW_robot_server.py, 읽기 전용 확인) ---------------------------------------
SERVER_SOFT_RESIDUAL_DEG: float = 3.0  # move() 1574~1579행: 보정 뒤 J1~J5 잔차 ≤3°는 '부정확 도착', 초과는 over_residual()
SERVER_HARD_RESIDUAL_DEG: float = 10.0  # 63행 HARD_RESIDUAL: 보정 뒤 잔차가 이보다 크면 충돌·끼임 의심(3~10°는 그 자리 유지 후 계속)
SERVER_LOCK_HTTP_CODES: Tuple[int, ...] = (403, 503)  # Handler.do_POST 1780~1803행: 403 읽기 전용 서버, 503 I2C 쓰기 실패
# 400(ValueError) 본문 중 서버가 잠긴 상태를 뜻하는 문구(move() 1234·1264·1280행)
SERVER_LOCK_REASON_MARKERS: Tuple[str, ...] = ("읽기 전용", "정지 상태", "승인된 명령을 이미 사용", "정지 또는 장면 변경")
# 400 본문 중 목표·경로가 서버 한계 밖이라는 문구. 아무것도 보내지 않으며 같은 목표는 들어 올려 다시 보내도 같은 거부다
# → 헛복구 없이 그 물체만 포기. 출처(읽기 전용 원본): 서버 move() 1261행 '…명령 한계 밖'(LKW_robot.LIMITS, J3·J4 ≥ 0),
# stream() 862행·path() 1654행 '경유점/경로점 관절 개수 또는 각도가 한계 밖', LKW_safety.py 179·338행 '관절 목표가 한계 밖',
# 209·429행 '작업 범위·어깨 부하 한계 위반'(어깨 부하 70·도달 29cm = conservative 프로필), 서버 1297행 '쥠 유지 명령이 멈춤각'
# (쥔 J6 + hold_extra 초과 명령: J6를 그대로 다시 보내면 같은 거부).
SERVER_GOAL_LIMIT_MARKERS: Tuple[str, ...] = (
    "명령 한계 밖",
    "관절 목표가 한계 밖",
    "관절 개수 또는 각도가 한계 밖",
    "작업 범위·어깨 부하 한계 위반",
    "쥠 유지 명령이 멈춤각",
)
# 상태 없는 ok=False 본문(/gripper 409, motion_blocked 1047~1054행·자동 정지 1566행)의 사유 문구
SERVER_SESSION_END_MARKERS: Tuple[str, ...] = ("세션 또는 시도 종료", "집기 연속 2회 실패")

# --- 맥 실행기 복구 정책 ------------------------------------------------------------------------
MAX_STEP_RECOVERIES: int = 2  # (나) 한 단계의 경로 거부 복구(살짝 들어 올린 뒤 재시도) 상한. 서버 회수 사다리 LADDER_MAX=2(43행)·놓기 보정 STRICT_PLACE_MAX_CORRECTIONS=2(61행)와 같은 횟수
MAX_UNKNOWN_RECOVERIES: int = 1  # 모르는 실패(UNKNOWN)는 한 번만 복구를 시도하고 물체를 포기한다(서버 표에 없는 응답 = 근거 부족, 설계값)
RECOVERY_LIFT_J2_DEG: float = 2.0  # (나) 복구 1회당 J2를 드는 각(deg). FK 계산(2026-12-08 독립 검토 #11 재현): J2 +2°는 손끝 약 +0.32~+0.38cm(반경 9.5~11cm)·+0.69cm(20cm). 실기 400 사례(손끝 0.0~0.1cm)를 바닥 0.2cm 위로 올리기에는 1회로 충분, 0.4cm 넘게 모자란 근거리는 2회째(+4°)에 해소(추정). 예전 주석의 '+1.7cm'는 J2~J4 복합 처짐 실측(-0.81cm)을 J2 단독으로 잘못 환산한 값

OK = "ok"
SOFT_ARRIVAL = "soft_arrival"
PATH_REJECT = "path_reject"
GRIPPER = "gripper"
OBJECT_ABORT = "object_abort"
UNKNOWN = "unknown"
FATAL = "fatal"

PROCEED_KINDS: Tuple[str, ...] = (OK, SOFT_ARRIVAL, GRIPPER)  # 이 단계는 처리됨 → 다음 단계로
RETRYABLE_KINDS: Tuple[str, ...] = (PATH_REJECT, UNKNOWN)  # 실측 재판독 → 살짝 들기 → 같은 단계 재시도(상한은 종류별)


@dataclass(frozen=True)
class MoveFault:
    """이동 1건의 분류 결과."""

    kind: str
    detail: str = ""
    http_status: Optional[int] = None
    server_status: str = ""
    actual_deg: Optional[Tuple[float, ...]] = None  # 응답이 알려 준 실측 6축(없으면 None)

    @property
    def fatal(self) -> bool:
        return self.kind == FATAL

    @property
    def proceed(self) -> bool:
        return self.kind in PROCEED_KINDS


def _actual6(body: Mapping[str, Any]) -> Optional[Tuple[float, ...]]:
    vals = body.get("actual_deg")
    if not isinstance(vals, (list, tuple)) or len(vals) < 6 or any(v is None for v in vals[:6]):
        return None
    try:
        return tuple(float(v) for v in vals[:6])
    except (TypeError, ValueError):
        return None


def _residual_max(body: Mapping[str, Any]) -> Optional[float]:
    """서버가 준 잔차 최대(J1~J5). `residual_max_deg`가 없으면 `residual_deg`에서 계산."""
    if body.get("residual_max_deg") is not None:
        try:
            return float(body["residual_max_deg"])
        except (TypeError, ValueError):
            return None
    res = body.get("residual_deg")
    if isinstance(res, (list, tuple)) and res:
        vals = [abs(float(v)) for v in res[:5] if v is not None]
        return max(vals) if vals else None
    return None


def classify_move(
    ok: bool,
    raw: Optional[Mapping[str, Any]] = None,
    *,
    http_status: Optional[int] = None,
    exc: Optional[BaseException] = None,
    reason: str = "",
) -> MoveFault:
    """이동 응답(본문·HTTP 상태) 또는 예외를 MoveFault로 분류한다. 규칙은 모듈 문서 참고."""
    body: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    status = str(body.get("status") or "")
    text = str(body.get("reason") or reason or status or "")
    actual = _actual6(body)

    def out(kind: str, detail: str) -> MoveFault:
        return MoveFault(kind, detail, http_status, status, actual)

    if ok is True and exc is None and http_status is None:
        return out(OK, status or "도착")
    if exc is not None and http_status is None:
        msg = f"{type(exc).__name__}: {exc}"
        if "dry_run" in str(exc):
            return out(FATAL, f"실기 서버 없음(dry_run): {msg}")
        if isinstance(exc, (OSError, TimeoutError)):
            return out(FATAL, f"서버 불통: {msg}")
        return out(FATAL, f"분류 불가 예외: {msg}")
    if http_status in SERVER_LOCK_HTTP_CODES:
        return out(FATAL, f"서버 잠김(HTTP {http_status}): {text}")
    if body.get("read_only") is True:
        return out(FATAL, f"서버 읽기 전용 잠김: {text}")

    if status in ("부정확 도착", "잔차 초과"):
        resid = _residual_max(body)
        if resid is not None and resid > SERVER_HARD_RESIDUAL_DEG:
            return out(FATAL, f"도착 잔차 {resid:.1f}° > {SERVER_HARD_RESIDUAL_DEG:.0f}°(충돌·끼임 의심): {text}")
        return out(SOFT_ARRIVAL, f"{status}: {text}")
    if status in ("경유 중단", "접힘 부정확"):
        return out(SOFT_ARRIVAL, f"{status}: {text}")
    if status == "집게 부정확 도착":  # 서버 소스상 열림 실패에서만 나온다(모듈 문서) → 진행 아님, 복구 대상
        return out(PATH_REJECT, f"집게 열림 실패({status}): {text}")
    if status == "놓침":
        return out(OBJECT_ABORT, f"{status}: {text}")
    if status in ("관절 무반응", "모터 사용 중"):
        return out(PATH_REJECT, f"{status}: {text}")
    if status == "실패":
        return out(FATAL, f"서버 실패 판정: {text}")
    if status == "정지":
        return out(FATAL, f"서버 정지: {text}")
    if status == "중단":
        if "놓침" in text:
            return out(OBJECT_ABORT, f"{status}: {text}")
        if any(m in text for m in SERVER_SESSION_END_MARKERS + SERVER_LOCK_REASON_MARKERS):
            return out(FATAL, f"{status}: {text}")
        return out(PATH_REJECT, f"{status}: {text}")

    if not status:  # 상태 없는 ok=False(HTTP 400/403 본문·/gripper 409 사유): 사유 문구로 먼저 가른다
        if any(m in text for m in SERVER_SESSION_END_MARKERS):
            return out(FATAL, f"세션 종료·자동 정지: {text}")
        if any(m in text for m in SERVER_LOCK_REASON_MARKERS):
            return out(FATAL, f"서버 정지·잠김: {text}")
        if "놓침" in text:
            return out(OBJECT_ABORT, f"놓침: {text}")
    if http_status is not None and 400 <= http_status < 500:
        if any(m in text for m in SERVER_LOCK_REASON_MARKERS):
            return out(FATAL, f"서버 정지·잠김(HTTP {http_status}): {text}")
        if any(m in text for m in SERVER_GOAL_LIMIT_MARKERS):
            return out(OBJECT_ABORT, f"서버 명령 한계 밖 목표(HTTP {http_status}, 재시도해도 같은 거부): {text}")
        return out(PATH_REJECT, f"HTTP {http_status}: {text}")
    if raw is None or not isinstance(raw, Mapping):
        return out(FATAL, f"분류 불가 실패(응답 본문 없음): {text or 'ok가 True가 아님'}")
    if http_status is not None and http_status >= 500:
        return out(FATAL, f"서버 오류(HTTP {http_status}): {text}")
    return out(UNKNOWN, f"모르는 실패 응답(상태 '{status or '-'}'): {text or 'ok가 True가 아님'}")


def recovery_lift_pose(
    actual: Sequence[float],
    attempt: int,
    limits: Sequence[Sequence[float]],
) -> Tuple[float, ...]:
    """(나) 복구용 '살짝 들어 올린' 자세: 실측에서 J2만 RECOVERY_LIFT_J2_DEG×attempt 올린다(J6 유지).
    여섯 축 모두 한계 안으로 자른다(실측 읽기 잡음으로 경계 밖 값이면 서버가 '명령 한계 밖'으로 복구 자체를 거부)."""
    q = [float(v) for v in actual[:6]]
    q[1] += RECOVERY_LIFT_J2_DEG * max(1, int(attempt))
    return tuple(min(float(hi), max(float(lo), v)) for v, (lo, hi) in zip(q, limits))

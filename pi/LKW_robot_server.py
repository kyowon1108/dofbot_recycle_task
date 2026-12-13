"""[상태 2026-11-18] 실제로 쓰는 것은 --supervised(감독 모드)와 --read-only, --dry-run 이다.
자동 모드(--auto-intent·--b4-evidence·세션 키·/attempt·/session) 와 --once 는 오늘 이후 쓰지 않았고 정리 대상(리뷰 6절).
요청 인자 ignore_objects·held_radius_cm 는 구버전 LKW_grasp 용, floor_cm 은 무시된다(바닥은 LKW_safety 고정 불변식).
물체 장애물(/scene)은 실시간 지도 동기화가 기본 꺼짐이라 비어 있다. 물체 간섭은 LKW_skills 가 계획에서 다룬다.

파이 Python 3.11 서보 서버. 원본 members/KDU/pi/arm_move6.py @ f2cbd50.
맥북에서는 --dry-run. 실기 모드는 사람 승인 뒤 파이에서 --hardware로만 시작한다.
"""

import argparse
import secrets
import json
import math
import os
import sys
import threading
import time
from contextlib import contextmanager
from itertools import combinations
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import LKW_robot as R
import LKW_safety as SF
from pi import LKW_armlib_i2c as I2C
from pi.LKW_armlib_i2c import ArmLibI2C, BusWriteError

# 쥠 유지 여유(2026-11-30, JMK 요청 JMK_LKW_요청_집게쥠_20261128.md A·B). 쥔 뒤 J6 명령은 멈춤각 + hold_extra 까지만.
#   기본 3°(예전 고정값), 닫는 /gripper 요청의 hold_extra_deg 로 0~HOLD_EXTRA_MAX 안에서 바꾼다.
#   상한 8°: 11-22 실기 집게 서보 토크 꺼짐(과부하 보호 추정) 때문에 크게 두지 않는다. 쥐는 힘 실측(JMK 안 C) 전 — 미확인.
HOLD_EXTRA_DEFAULT = 3.0
HOLD_EXTRA_MAX = 8.0
# 쥠 유지 명령 응답에서 허용하는 J6 되밀림(°). 11-30 성공 33건 유지 명령 뒤 읽기: 멈춤각보다 최대 0.7° 벌어짐(220559),
# 12-05 3판 0.5°. 맥 쪽 재판독 안정 기준 J6_STABLE_DEG 1.5° 와 같게 둔다.
HOLD_OPEN_TOL = 1.5
# /joints 단계 분할 상한(관절당 °, 직전 실측 기준 명령 프레임 변화). 근거는 Servos.staged_approach.
STAGE_MAX_DEG = 10.0
STAGE_LEAD = 0.75      # 앞 명령 변화의 이 비율에 도달하면 다음 명령(w-motor 요청 70~80%)
STAGE_POLL_S = 0.02    # 단계 진행 읽기 간격(읽기 자체에 약 30~50ms)
RETRY_PIECE_DEG = 5.0   # 엄격·retry=False 무반응 때 같은 구간을 이 크기 이하로 나눠 1회 재시도(12-05 5판 회수 후퇴 무반응, t41 요청)
NUDGE_DEG = 3.0         # 회수 2단계: 멈춘 축만 단일 서보 쓰기(0x10+sid)로 실측에서 목표 방향 최대 이 각(5판 수동 회수 J3 단일 +1.3°)
NUDGE_MS = 800          # 그 단일 쓰기 시간(3° 를 속도 규칙의 2.5배 넘게 느리게, '충분한 시간')
LADDER_MAX = 2          # 한 이동에서 회수 사다리를 돌리는 횟수 상한
STAGE_LIMIT = 40       # 단계 수 상한(180° 이동도 약 20단계)
STREAM_MAX_POINTS = 12  # /stream 경유점 수 상한(놓기 연쇄는 최대 4점: 올림·손목 회전·위·놓는 높이)
HOLD_MIN_START = 40.0   # 이보다 열린 집게는 쥔 것이 아니다(열림 30°, 빈 집게 유지 판정 제외)
# 2026-12-11 사용자 승인: 세운 종이팩 넓은 열림 옆잡기를 위해 J6 하한 10→5°(JYH 하드스톱 실측 약 2°에서 3° 안쪽).
# 원본 LKW_robot.py 는 읽기 전용이라 서버 프로세스에서만 덮어쓴다. LKW_safety 도 R.LIMITS 를 호출 시점에 읽으므로 같이 적용된다.
J6_MIN_OVERRIDE = 5
R.LIMITS = [(min(b[0], J6_MIN_OVERRIDE), b[1]) if i == 5 else tuple(b) for i, b in enumerate(R.LIMITS)]
# 2026-12-11 22시 사용자 승인: 가까운 물체(반경 9~15cm) 수직 파지를 위해 J3·J4 하한 0→-25°.
# 근거: 공식 Arm_Lib.Arm_serial_servo_write 는 각도 범위 검사가 없다(Pi ~/.local/lib/armlib_bus1 확인), 0° 하한은
# 2026-11-23 팀 결정. JYH 하드스톱 실측 J3≈-57°·J4≈-50°보다 25° 이상 안쪽, 12-07 토크 ON J3 -17° 실측 통과(J4 음수 미실측).
J34_MIN_OVERRIDE = -25
R.LIMITS = [(min(b[0], J34_MIN_OVERRIDE), b[1]) if i in (2, 3) else tuple(b) for i, b in enumerate(R.LIMITS)]
LIMITS = tuple(tuple(v) for v in R.LIMITS)   # 맥북 LKW_robot 과 같은 값(2026-11-22 J3·J4 음수 허용)
# 방향별 추종 모자람(도). 2026-11-18 LKW 실측: 대기 자세 (4,12,10)cm 근처에서 1° 계단 명령 후 0.4초 읽기.
#   각도를 올리는 명령은 J2 1.0~1.6, J3 1.7~1.8, J4 0.7~0.9 모자라게 멈추고, 내리는 명령은 0.1~0.4 남는다.
#   J1·J5 는 B2·B3 큰 이동의 도착 잔차(0.3~0.5). 근거: members/LKW/meas/J3_hysteresis_20261118.json,
#   J124_hysteresis_20261118.json, B2_second_move·B3_first_move_20261118.json. 자세·하중에 따라 달라질 수 있다(추정).
COMP_UP = (0.45, 1.3, 1.75, 0.8, 0.3, 0.0)
COMP_DOWN = (0.4, 0.3, 0.1, 0.4, 0.3, 0.0)
SETTLE_TOL = 0.5      # 이보다 크면 보정 (0.8 에서 B3 손끝 +3mm 남아 줄임)
STRICT_PLACE_TOL = 1.0
# 엄격 경로의 중간 구간(올림·회전·운반·후퇴)은 요청의 strict_tol_deg 로 이 값까지 받는다. 다음 구간은 맥이 실제 읽은
# 각에서 다시 검사하므로 중간 도착 1° 는 안전 근거가 아니다(12-05 엔진 점검: 11-30 성공 운반 6건이 1.02~1.05° 도착).
# 놓는 높이·열기는 요청이 없으므로 1.0° 그대로.
STRICT_TRAVEL_TOL_MAX = 2.0
# 1→2(12-05 엔진 점검): 11-30 정착 기록에서 1~10° 잔차로 보정한 29건 중 보정 1회 뒤 1° 안 15건, 2회 뒤 19건.
STRICT_PLACE_MAX_CORRECTIONS = 2
BOOST_STEP = 0.6      # 보정했는데도 0.3° 미만으로 움직이면 이만큼 더 민다
HARD_RESIDUAL = 10.0  # 보정 뒤 도착 잔차가 이보다 크면 충돌·끼임으로 보고 정지(3~10° 는 그 자리 유지 후 계속, 2026-11-22)
OVER_STREAK_MAX = 3   # 3° 초과 도착이 이만큼 연속이면 정지
# 큰 잔차 잠금 스위치(2026-11-30): 11-22 이교원 지시("잔차로는 잠그지 않는다", 13.5° 잠김이 충돌 아님)를 기본으로 지킨다.
#   Fable 검토 9 의 잠금(HARD_RESIDUAL·OVER_STREAK_MAX)은 사람이 켤 때만: 서버 실행 환경변수 LKW_RESIDUAL_LOCK=1
RESIDUAL_LOCK = __import__("os").environ.get("LKW_RESIDUAL_LOCK", "0") == "1"
# 손으로 정답 자세 보여 주기용 힘 빼기·넣기 /torque(2026-12-10, 대시보드 버튼). 근거는 LKW 가 12-07 실기에서 쓴
# members/LKW/LKW_hand_guide.py·LKW_hand_resume.py 와 members/LKW/review_20261207_grip/README.md 1·3절.
TORQUE_GAP_S = 0.05      # 마지막 I2C 읽기 → 토크·유지 쓰기 간격. 12-07: 읽기 직후(0.1ms) 보낸 토크 끄기가 무시됐고 50ms 띄워
                         # 두 번 보내자 적용(같은 날 집게 2차 시험에서 간격 효과는 기각 → 원인 미확인, 절차만 따른다)
TORQUE_REPEAT = 2        # 토크 레지스터를 같은 값으로 보내는 횟수(hand_guide·hand_resume 모두 두 번)
TORQUE_ON_HOLD_MS = 500  # 힘 넣기 직전 '지금 실측 자세' 목표의 이동 시간(LKW_hand_resume.py 500ms, hand_guide 1000ms)
                         # 이 목표를 TORQUE_GAP_S 간격으로 TORQUE_REPEAT 번 쓴 뒤 토크를 켠다(12-10 검토 지적 4)
TORQUE_ON_CHECK_S = 0.1  # 힘 넣은 뒤 다시 읽기까지 기다림(12-10 검토 지적 4 "약 0.1초"). 실측 필요
# 힘 넣은 뒤 확인·/resume 허용 관절 변화 상한(°). 초기값 3°(12-10 검토 지적 4), 이 서버의 도착 잔차 기준(/path 3°)과 같은 크기.
# 실측 필요: 11-22 기록(over_residual 주석)에 하중 받는 J2·J3 가 공중에서 3~4.5° 처진 사례가 있어 오탐할 수 있다(추정).
TORQUE_ON_DRIFT_MAX_DEG = 3.0
TORQUE_ON_CONFIRM = "힘 넣기"   # 맥 hw_client.TORQUE_ON_CONFIRM 과 같아야 한다(tests/test_pi_torque_server.py 가 대조)
TORQUE_OFF_REASON = "힘 빼기(손 교시)"
TORQUE_ON_REASON = "힘 넣음 · 이동 재개 확인 대기"   # 맥 hw_client.TORQUE_ON_STOP_REASON 과 같아야 한다
TORQUE_DRIFT_REASON = "힘 넣은 뒤 관절 움직임 감지 · 힘 상태 미확인"
# 제조사 I2C 공칭 동작 구간(각도 변환은 LKW_armlib_i2c.counts_to_deg). 명령 한계나 기계 하드스톱 실측값이 아니다.
# Yahboom DOFBOT-Pi /8429: J5 0~270°, 나머지 0~180°. 규격 밖의 접힘 실측값까지 토크 예외를 확대하지 않는다.
TORQUE_NOMINAL_RAW = ((900, 3100),) * 4 + ((380, 3700), (900, 3100))
TORQUE_SCAN_MAX_S = 0.2   # /state 와 같은 신선도 상한. 토크 제어에는 캐시를 쓰지 않는다.
TORQUE_RECOVER_STEP_DEG = 3.0   # 설계 상한. 판독이 끊겨도 이미 보낸 짧은 구간만 남긴다.
TORQUE_RECOVER_MS_PER_DEG = 4 * R.MS_PER_DEG   # 일반 경로 최소 시간의 4배. 실기 속도 미확인.
TORQUE_RECOVER_DRIFT_DEG = SETTLE_TOL   # 단계 도착·고정 관절 판독 허용치(기존 정착 기준).
TORQUE_RECOVER_MAX_S = 12.0   # 동기 HTTP 복귀의 상한. 맥 클라이언트는 15초 이상 기다린다.
TORQUE_RECOVER_FAIL_REASON = "한계 복귀 중단 · 힘 상태 확인 필요"


STAGE_POLICIES = ("all", "risk", "off")   # off: 분할 안 함 — 무반응 원인 대조 시험 전용(2026-12-06), 과제 실행에 쓰지 않는다


def _speed_config():
    """config/lkw_server_speed.json(2026-12-05 srvfast): 경로 검사·도착 판독·빈 집게 분할 상한. 근거는 파일의 *_basis_ko.
    파일을 못 읽으면 예전 동작(빠른 검사·빠른 도착 끔, 분할 10°)으로 시작하고 /state 의 speed_config.source 에 남긴다.
    값을 바꾸려면 파일을 고치고 pi_serve 를 다시 시작한다(서버는 RAM 묶음의 파일을 시작 때 한 번 읽는다)."""
    cfg = dict(fast_path_check=False, arrive_fast=False, arrive_poll_s=0.03, arrive_pair_s=0.05, arrive_stable_deg=0.2,
               arrive_j6_tol_deg=1.0, stage_light_max_deg=STAGE_MAX_DEG, stage_light_load_max=0.0,
               stage_light_j6_open_max=HOLD_MIN_START,
               # 경유점 연쇄 /stream(2026-12-06 w-stream). 파일을 못 읽으면 꺼짐(예전 동작: /stream 거부 → 실행기가 한 점씩)
               stream_chain=False, stream_pass_deg=1.0, stream_via_tol_deg=2.0,
               # 분할 정책(2026-12-06 w-stream, 사용자 승인): all = 10° 넘는 이동 전부 분할(12-05 동작), risk = 무반응이 났던
               # 조건만 분할. 파일을 못 읽으면 all.
               stage_policy="all", stage_risk_j6_open_max=HOLD_MIN_START, stage_risk_empty_min_deg=STAGE_MAX_DEG,
               stage_risk_held_min_deg=180.0,
               # 이동 중 읽기 끔(2026-12-06 무반응 원인 대조 시험 준비, 사용자 승인): 명령을 보낸 뒤 예상 도착 시각(ms + 여유)까지
               # 12Hz 읽기 스레드와 이동 판독이 I2C 읽기를 보내지 않는다. 기본 false = 지금 동작.
               motion_read_quiet=False, motion_read_quiet_margin_s=0.0)
    path = os.path.join(R.ROOT, "config/lkw_server_speed.json")
    try:
        if os.path.isfile(path):
            with open(path, "rb") as f:
                raw = f.read()
        else:
            raw = __loader__.get_data(path)   # 파이 RAM zip
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:   # 파일 없음·형식 오류: 예전 동작
        cfg["source"] = "기본값(예전 동작): config/lkw_server_speed.json 못 읽음 %s" % type(exc).__name__
        return cfg
    ranges = dict(arrive_poll_s=(0.005, 0.2), arrive_pair_s=(0.02, 0.5), arrive_stable_deg=(0.05, 0.5),
                  arrive_j6_tol_deg=(0.2, 3.0), stage_light_max_deg=(STAGE_MAX_DEG, 30.0),
                  stage_light_load_max=(0.0, 70.0), stage_light_j6_open_max=(10.0, 60.0),
                  stream_pass_deg=(0.3, 2.0), stream_via_tol_deg=(1.0, 2.0),
                  stage_risk_j6_open_max=(10.0, 60.0), stage_risk_empty_min_deg=(STAGE_MAX_DEG, 180.0),
                  stage_risk_held_min_deg=(STAGE_MAX_DEG, 180.0), motion_read_quiet_margin_s=(0.0, 0.5))
    for key in cfg:
        if key not in data:
            continue
        value = data[key]
        if key in ("fast_path_check", "arrive_fast", "stream_chain", "motion_read_quiet"):
            if type(value) is not bool:
                raise ValueError("%s 는 true/false 여야 합니다." % key)
        elif key == "stage_policy":
            if value not in STAGE_POLICIES:
                raise ValueError("stage_policy 는 %s 중 하나여야 합니다." % (STAGE_POLICIES,))
        elif type(value) not in (int, float) or not ranges[key][0] <= value <= ranges[key][1]:
            raise ValueError("%s=%r 가 범위 %s 밖입니다." % (key, value, ranges[key]))
        cfg[key] = value
    if cfg["stream_pass_deg"] > cfg["stream_via_tol_deg"]:
        raise ValueError("stream_pass_deg 가 stream_via_tol_deg 보다 큽니다.")
    cfg["source"] = "config/lkw_server_speed.json"
    return cfg


SPEED = _speed_config()
_FULL_CHECK = R.check_motion


def _fast_check_motion(start, goal, ms, objects, floor_cm=None, samples=201):
    return SF.check_fast(start, goal, ms, objects, floor_cm, samples)


def install_path_check(fast):
    """서버 프로세스의 R.check_motion 을 판정이 같은 SF.check_fast 로 바꾼다(맥 계획 코드는 이 함수를 부르지 않는다)."""
    R.check_motion = _fast_check_motion if fast else _FULL_CHECK
    return R.check_motion is _fast_check_motion


def comp(i, goal, frm):
    """frm 에서 goal 로 갈 때 명령에 더할 보상(도)."""
    if goal > frm + 0.3:
        return COMP_UP[i]
    if goal < frm - 0.3:
        return -COMP_DOWN[i]
    return 0.0
FOLDED = (90.2, 199.5, -16.0, -4.6, 86.2, -1.4)


def valid_angle(value, bounds):
    return type(value) in (float, int) and math.isfinite(value) and bounds[0] <= value <= bounds[1]


class MotionBusy(ValueError):
    """다른 이동을 기다리지 않고 호출자에게 거부를 돌려준다."""


class TorquePoseError(ValueError):
    """힘 넣기·복귀에 쓸 신선한 실측 자세가 없다."""


class Servos:
    def __init__(
        self,
        hardware=False,
        initial=FOLDED,
        contact=None,
        drop_first=False,
        read_only=False,
        once=None,
        objects=None,
        simulate_delay=False,
        settle_once=False,
        deadband_deg=0.,
    ):
        self.scene = [] if objects is None and not hardware else objects
        self.scene_version = 0
        self.scene_at = time.monotonic()
        self.stop_event = threading.Event()
        self.reason = None
        self.torque_released = False
        # 힘 상태 "on"|"off"|"unknown"(2026-12-10 검토 지적 3). 시작할 때는 원본처럼 힘이 들어가 있다고 본다(torque_released=False 와 같은 가정).
        # unknown: 토크·목표 쓰기 실패 또는 힘 넣은 뒤 확인 읽기에서 움직임/읽기 실패. 이때 /resume 은 거부한다.
        self.torque_state = "on"
        self.torque_on_pose = None   # /torque 힘 넣기 때 쓴 실측 자세. /resume 이 지금 자세와 대조한다
        self.torque_cancel = threading.Event()  # 정지 잠김을 유지하면서 복귀 경로만 취소한다.
        self.torque_recovering = False
        self.last_hold = None
        self.auto = False
        self.active_attempt = False
        self.attempts = 0
        self.grasp_failures = 0
        self.deadline = 0.0
        self.simulate_delay = simulate_delay
        self.settle_once=settle_once
        self.deadband_deg=deadband_deg
        self.settle_samples=[]
        self.recovery=[]
        self.simulated_segment = None
        self.stream_info = None   # /stream 진행 기록(arrival 응답의 stream)
        self.last_command = None
        self.held_deg = None
        self.hold_extra = HOLD_EXTRA_DEFAULT   # 쥔 뒤 멈춤각 위로 허용하는 여유(°). 닫는 /gripper 요청의 hold_extra_deg 로 바꾼다
        # 옮기는 중 놓침 감시(2026-11-19): /hold 로 쥔 뒤 기준 J6 를 받고, 읽기 스레드가 J6 가 기준+margin 넘게 더 닫히면
        # slip 을 기록한다. 진행 중 이동은 그 자리에서 멈추고 "놓침"으로 끝난다.
        self.watch = None
        self.slip = None
        self.supervised = False
        self.diagnostic_j2_enabled = False
        self.over_streak = 0
        self.session_key = None
        self.ever_started = False
        self.once = once
        self.read_only = read_only
        self.driver = None
        self.motion_authorized = not read_only
        self.snapshot = None
        self.quiet_until = 0.0      # motion_read_quiet: 이 시각(monotonic)까지 I2C 읽기를 보내지 않는다
        self.quiet_log = None       # 마지막 조용한 구간 기록(시작·끝·읽기 스레드가 건너뛴 횟수)
        self.speed_overrides = []   # /speed_config 로 바꾼 기록(시험 전용)
        self.control_reads = []
        self.fail_streak = 0
        self.bus_trace = []
        self.last_read_at = None
        if hardware:
            self.driver = ArmLibI2C(LIMITS)
        self.angles = list(initial)
        self.contact = contact
        self.drop_first = drop_first
        self.command_lock = threading.Lock()
        self.io_lock = threading.RLock()

    def state(self):
        with self.io_lock:
            if self.driver is None:
                angles, reads = self.read_angles()
                self.check_slip(angles[5])
                read_at = self.last_read_at
                self.fail_streak = self.fail_streak + 1 if any(v is None for v in angles) else 0
                if self.fail_streak >= 3 and not self.stop_event.is_set() and (self.auto or self.command_lock.locked()):
                    self.stop("관절 읽기 연속 실패")
            else:
                # 상태 조회는 캐시를 소비하기만 한다. 오래된 각도는 제어 입력으로 돌려주지 않는다.
                snap = self.snapshot
                read_at = None if snap is None else snap[2]
                reads = [] if snap is None else list(snap[1])
                angles = list(snap[0]) if snap and time.monotonic() - read_at <= 0.2 else [None] * 6
            return dict(
                actual_deg=angles, settle_samples=self.settle_samples.copy(), settle_once=self.settle_once,
                strict_place_path=True, strict_place_max_corrections=STRICT_PLACE_MAX_CORRECTIONS,
                stream_chain=bool(SPEED["stream_chain"]),   # /stream 경유점 연쇄 받음(2026-12-06 w-stream)
                speed_overrides=list(self.speed_overrides),
                last_command=self.last_command,
                read_attempts=reads,
                safety_objects=self.scene,
                auto_mode=self.auto,
                attempts_remaining=max(0, 20 - self.attempts) if self.auto else 0,
                active_attempt=self.active_attempt,
                stop_reason=self.reason,
                stop_result=self.last_hold,
                torque_released=self.torque_released,   # 힘 빠짐(/stop torque_off·/torque off). 2026-12-10 추가
                torque_state=self.torque_state,         # "on"|"off"|"unknown"(쓰기 실패·힘 넣은 뒤 움직임)
                i2c_fault=self.driver is not None and self.driver.fault is not None,   # I2C 쓰기 실패 잠금(재시작 전까지)
                torque_on_pose=self.torque_on_pose,
                torque_recovering=self.torque_recovering,
                recovery_needed=bool(self.torque_state == "on" and self.reason == TORQUE_ON_REASON
                                     and self.torque_on_pose is not None
                                     and not self.in_command_limits(self.torque_on_pose)),
                limits_deg=[list(b) for b in LIMITS],   # 일반 명령 한계(대시보드가 힘 빠진 동안 한계 안/밖 표시)
                read_mono=read_at,
                bus_trace=self.bus_trace.copy(),
                motor_protocol=1,
                supervised=self.supervised,
                diagnostic_j2=self.diagnostic_j2_enabled,
                dry_run=self.driver is None,
                read_only=self.read_only,
                # 이동 요청 처리 중(명령 잠금). 맥이 HTTP 시간 초과 뒤 '아직 움직이는 중'을 가린다(12-05 7판).
                busy=self.command_lock.locked(),
                once_target_deg=self.once[1] if self.once and not self.read_only else None,
                once_ms=self.once[2] if self.once and not self.read_only else None,
                hold_watch=self.watch,
                slip=self.slip,
                held_deg=self.held_deg,
                hold_extra_deg=self.hold_extra,
                # 서버 안전 검사가 실제로 쓰는 리본 카메라 위치(로봇 cm)와 출처(보정 json 또는 상수). 2026-11-30 지적 20
                safety_cam_cm=[SF.CAM_XY_CM[0], SF.CAM_XY_CM[1], SF.CAM_Z_CM],
                safety_cam_source=SF.CAM_SOURCE,
                clock_domain="pi_monotonic" if self.driver else "dry_run_host_monotonic",
                speed_config=SPEED,
                path_check="fast" if R.check_motion is _fast_check_motion else "full",
            )

    def fresh_angles(self, tries=6):
        """안전 검사와 도착에는 같은 스캔의 6축만 사용한다. motion_read_quiet 면 조용한 구간이 끝날 때까지 기다렸다 읽는다
        (정지 신호는 그대로 받는다)."""
        wait = self.quiet_until - time.monotonic()
        if wait > 0:
            self.stop_event.wait(wait)
        for k in range(tries):
            with self.io_lock:
                q, self.control_reads = self.read_angles()
            if all(v is not None for v in q):
                return q
            if k + 1 < tries:
                time.sleep(0.04)
        return q

    @contextmanager
    def motion_slot(self):
        """이미 실행 중인 이동 뒤에 오래된 HTTP 명령을 대기시키지 않는다."""
        if not self.command_lock.acquire(blocking=False):
            raise MotionBusy("다른 모터 명령이 진행 중입니다.")
        try:
            yield
        finally:
            self.command_lock.release()

    def reader_loop(self, hz=12.0):
        """실기 전용: I2C 관절 읽기를 이 스레드 하나가 hz 로 한다. 결과는 self.snapshot 에 두고 state() 가 쓴다."""
        period = 1.0 / hz
        streak = 0
        while True:
            t0 = time.monotonic()
            quiet = self.quiet_until - t0
            if quiet > 0:   # 이동 중 읽기 끔: 예상 도착 시각까지 읽지 않는다(놓침 감시도 그동안 쉰다 — 시험 전용 설정)
                if self.quiet_log is not None:
                    self.quiet_log["reader_skipped"] = self.quiet_log.get("reader_skipped", 0) + 1
                time.sleep(min(period, quiet))
                continue
            with self.io_lock:
                angles, reads = self.read_angles()
                self.snapshot = (angles, reads, self.last_read_at)
                self.check_slip(angles[5])
            if all(v is not None for v in angles):
                streak = 0
            else:
                streak += 1   # 약 0.7초(8회) 연속 실패하면 이동 중·자동 세션에서 정지
                if streak >= 8 and not self.stop_event.is_set() and (self.auto or self.command_lock.locked()):
                    self.stop("관절 읽기 연속 실패")
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def check_slip(self, j6):
        w = self.watch
        if w is None or j6 is None or self.slip is not None:
            return
        if j6 - w["base_deg"] > w["margin_deg"]:
            w["over"] = w.get("over", 0) + 1
            if w["over"] >= 2:   # 연속 두 번(약 0.17초)
                self.slip = dict(j6_deg=j6, base_deg=w["base_deg"], mono=time.monotonic())
        else:
            w["over"] = 0

    def set_hold(self, body):
        """POST /hold {base_deg, margin_deg, stopped_deg?}: 쥔 뒤 감시 시작. base_deg 가 null 이면 감시를 끈다.
        2026-11-30 리뷰 지적 9: 분류 흐름(LKW_skills.pick)은 집게를 /joints 로 닫아 서버 held_deg 가 안 잡혔다(쥠 상한이 맥 쪽만).
        그래서 /hold 가 오면 held_deg 도 세운다(이미 있으면 그대로). 기준은 base_deg, stopped_deg(맥이 판정한 멈춤각)를 주면
        둘 중 큰 값(맥 유지 명령 = 멈춤각 + hold_extra 가 base 읽기 흔들림으로 거부되지 않게). base_deg=null 이면 held_deg 도 푼다."""
        with self.io_lock:
            base = body.get("base_deg")
            stopped = body.get("stopped_deg")
            self.slip = None
            if base is None:
                self.watch = None
                self.held_deg = None
                self.hold_extra = HOLD_EXTRA_DEFAULT
            else:
                margin = float(body.get("margin_deg", 2.0))
                if not 0.8 <= margin <= 5.0 or not 10 <= float(base) <= 175:
                    raise ValueError("감시 기준·여유가 범위 밖입니다.")
                if stopped is not None and not 10 <= float(stopped) <= 175:
                    raise ValueError("멈춤각이 범위 밖입니다.")
                self.watch = dict(base_deg=float(base), margin_deg=margin, since=time.monotonic())
                if self.held_deg is None:
                    self.held_deg = float(base) if stopped is None else max(float(base), float(stopped))
            return dict(ok=True, hold_watch=self.watch, held_deg=self.held_deg, hold_extra_deg=self.hold_extra)

    def transmit(self, goal, ms, axes, *, folded=False, safety_hold=False):
        """프로세스 잠금 안에서 전송하고 실제 버스 호출 완료 시각을 보존한다."""
        with self.io_lock:
            cancelled = (lambda: False) if safety_hold else self.stop_event.is_set
            if self.driver and not cancelled():
                try:
                    if axes == list(range(6)) and not folded:
                        self.driver.write(goal, ms, cancelled)
                    else:
                        self.driver.write_axes([(i + 1, goal[i]) for i in axes], ms, cancelled, folded=folded)
                    if safety_hold:
                        self.quiet_until = 0.0   # 정지 유지 뒤에는 읽기 스레드·놓침 감시를 바로 다시 돌린다
                    elif SPEED["motion_read_quiet"]:
                        now = time.monotonic()
                        self.quiet_until = now + ms / 1000.0 + SPEED["motion_read_quiet_margin_s"]
                        self.quiet_log = dict(start_mono=now, until_mono=self.quiet_until, ms=ms, axes=[i + 1 for i in axes],
                                              reader_skipped=0)
                except BusWriteError:
                    self.stop_event.set()
                    self.auto = self.active_attempt = False
                    self.read_only = True
                    self.reason = "I2C 쓰기 실패: 서보 적용 여부 미확인"
                    self.last_hold = "유지 명령 불가 · 현장 즉시 확인"
                    raise
                finally:
                    trace = self.driver.last_write
                    if trace is not None:
                        self.bus_trace.append(trace._asdict())
                        self.bus_trace = self.bus_trace[-32:]
            elif not self.driver and not cancelled():
                for i in axes:
                    self.angles[i] = goal[i]

    def fold(self, body):
        """POST /fold {ms, confirm:"접힌 자세"}: 공장 접힌 대기 자세(FOLDED)로 간다. 감독 모드 전용(2026-11-19 이교원 요청).
        J2 199.5·J3 −16·J4 −4.6 은 명령 한계 밖이라 /joints 로는 못 간다. 그래서 정해진 이 한 자세만, 정해진 순서로 보낸다.
        1) J1 만 90.2 로(팔은 지금 높이 그대로). 2) J2·J3·J4·J5 를 함께 ms 동안. 집게(J6)는 건드리지 않는다.
        경로 FK(대기 자세 → 접힘, 11점): 몸체 최저 8.2cm(끝 자세의 팔꿈치), 판 근처로 내려가는 점 없음.
        한계 밖 구간이라 충돌 검사·도착 보정은 없다. 각 구간 도착을 읽고 실패하면 다음 구간을 보내지 않는다."""
        if body.get("confirm") != "접힌 자세":
            raise ValueError('confirm 에 "접힌 자세" 가 필요합니다.')
        ms = body.get("ms")
        if type(ms) is not int or not 3000 <= ms <= 15000:
            raise ValueError("접기 시간은 3000~15000 ms 의 정수여야 합니다.")
        with self.motion_slot():
            if self.read_only or self.stop_event.is_set() or self.auto or self.once is not None:
                raise ValueError("정지·자동 세션·1회 승인에서는 접지 않습니다.")
            if self.watch is not None or self.held_deg is not None:
                raise ValueError("물체를 쥔 상태에서는 접지 않습니다.")
            since = time.monotonic()
            start = self.fresh_angles() if self.driver else list(self.angles)
            if any(v is None for v in start):
                raise ValueError("현재 자세를 읽지 못해 접지 않습니다.")
            if start[1] > 160:
                return dict(ok=True, status="이미 접힘", actual_deg=start)
            # 경로를 계산한 시작은 분류 대기 자세 근처뿐이다(J2 140 이상, J3·J4 30 이하: 팔이 뒤로 젖혀져 손끝이 위).
            # 앞으로 숙인 자세에서 접으면 팔이 앞쪽 판 위를 쓸고 지나갈 수 있어 받지 않는다.
            if not all(valid_angle(v, b) for v, b in zip(start, LIMITS)) or start[1] < 140 or start[2] > 30 or start[3] > 30:
                raise ValueError("분류 대기 자세(J2≥140, J3·J4≤30)에서만 접습니다. 먼저 대기 자세로 가세요(지금 %s)."
                                 % [round(v, 1) for v in start[:5]])
            steps = []
            d1 = abs(start[0] - FOLDED[0])
            if d1 > 1.0:
                steps.append(({0: FOLDED[0]}, max(1500, int(d1 * 30))))
            steps.append(({1: FOLDED[1], 2: FOLDED[2], 3: FOLDED[3], 4: FOLDED[4]}, ms))
            self.last_command = dict(fold=True, start_deg=start, target_deg=list(FOLDED[:5]) + [start[5]], ms=ms)
            for axes, dur in steps:
                with self.io_lock:
                    if self.watch is not None or self.held_deg is not None or self.stop_event.is_set():
                        return dict(ok=False, status="정지", reason="정지 또는 쥠 감시 시작", actual_deg=start)
                    self.transmit(FOLDED, dur, list(axes), folded=True)
                why = self.halt_wait(dur / 1000.0 + 0.4, since)
                q = self.fresh_angles() if self.driver else list(self.angles)
                if why or self.stop_event.is_set():
                    return dict(ok=False, status="정지", reason=self.reason, actual_deg=q)
                if any(q[i] is None or abs(FOLDED[i] - q[i]) > 3.0 for i in axes):
                    return dict(ok=False, status="접힘 부정확", reason="접기 구간 도착 확인 실패", actual_deg=q)
                start = q
            res = [None if v is None else round(g - v, 2) for g, v in zip(FOLDED[:5], q[:5])]
            ok = all(r is not None and abs(r) <= 3.0 for r in res)
            return dict(ok=ok, status="접힘" if ok else "접힘 부정확", actual_deg=q, residual_deg=res)

    def halt_wait(self, sec, since):
        """stop_event.wait 대신: 정지면 "stop", 이 이동 시작 뒤 놓침이 기록되면 "slip", 시간이 다 되면 None."""
        end = time.monotonic() + sec
        while True:
            left = end - time.monotonic()
            if self.stop_event.wait(max(0.0, min(0.05, left))):
                return "stop"
            if self.slip is not None and self.slip["mono"] >= since:
                return "slip"
            if left <= 0:
                return None

    def halt_for_slip(self, goal):
        q = self.fresh_angles() if self.driver else self.state()["actual_deg"]
        with self.io_lock:
            self.checked_hold(q)
        return self.arrival(False, "놓침", goal, q, "옮기는 중 집게 놓침 감지")

    def checked_hold(self, q):
        """일반 이동 중 유지 명령은 현재 실측과 현재 장면 검사를 요구한다."""
        if self.stop_event.is_set():
            return False
        try:
            R.check_motion(q, q, 300, self.scene)
        except ValueError:
            return False
        self.transmit(q, 300, list(range(6)))
        return True

    def verified_pose(self, ms, since, arrive=None):
        """명령 시간이 지난 뒤 연속 두 번 읽어 정지한 실제 자세인지 확인한다.
        arrive=(goal, tol) 이고 설정 arrive_fast 면(2026-12-05 srvfast) 명령 시간이 끝나자마자 계속 읽는다. J1~J5 가 goal 의
        tol 안, J6 가 arrive_j6_tol_deg 안이고, arrive_pair_s 이상 앞선 판독부터 지금까지 모든 판독이 arrive_stable_deg 안이면
        곧바로 돌려준다. 명령 시간 + 0.3초까지 그렇게 되지 않으면(덜 도착·접촉·아직 움직임) 그 시각부터 예전 절차 그대로다.
        tol 밖이면 보정·무반응 판정이 예전과 같은 시점의 판독으로 이뤄진다. 어느 길로 끝났는지 self.last_arrive 에 남긴다."""
        t0 = time.monotonic()
        self.last_arrive = None
        if arrive is not None and SPEED["arrive_fast"] and self.driver:
            goal, tol = arrive
            why = self.halt_wait(ms / 1000.0, since)
            if why:
                return None, why
            end = t0 + ms / 1000.0 + 0.3
            hist = []
            for _ in range(int(math.ceil(0.3 / SPEED["arrive_poll_s"])) + 3):
                q = self.fresh_angles()
                now = time.monotonic()
                if any(v is None for v in q):
                    break   # 읽기 실패 판정은 예전 절차가 한다
                hist.append((now, q))
                old = [h for h in hist if h[0] <= now - SPEED["arrive_pair_s"]]
                if (old and all(abs(goal[i] - q[i]) <= tol + 1e-9 for i in range(5))
                        and abs(goal[5] - q[5]) <= SPEED["arrive_j6_tol_deg"] + 1e-9
                        and all(abs(a - b) <= SPEED["arrive_stable_deg"]
                                for _, p in hist[hist.index(old[-1]):] for a, b in zip(p, q))):
                    self.last_arrive = dict(path="fast", after_ms_s=round(now - t0 - ms / 1000.0, 3), reads=len(hist))
                    return q, None
                if now >= end:
                    break
                why = self.halt_wait(SPEED["arrive_poll_s"], since)
                if why:
                    return q, why
            why = self.halt_wait(max(0.0, end - time.monotonic()), since)
        else:
            why = self.halt_wait(ms / 1000.0 + 0.3, since)
        if why:
            return None, why
        q = self.fresh_angles()
        for _ in range(12):
            if any(v is None for v in q):
                return q, "read_failed"
            why = self.halt_wait(0.15, since)
            if why:
                return q, why
            again = self.fresh_angles()
            if all(b is not None and abs(a - b) < 0.3 for a, b in zip(q, again)):
                self.last_arrive = dict(path="settled", after_ms_s=round(time.monotonic() - t0 - ms / 1000.0, 3))
                return again, None
            q = again
        return q, "not_settled"

    @staticmethod
    def stalled_axes(start, goal, actual, axes):
        return [i for i in axes if abs(goal[i] - start[i]) > 3.0 and abs(actual[i] - start[i]) < 0.5]

    def send_retry(self, actual, command, stalled, duration, body, guard):
        """새 실측에서 재전송 경로를 검사한다. 축별 일부만 적용되는 경로도 검사한다."""
        with self.io_lock:
            # 접촉/운반 중에는 위치 정체를 신호 누락으로 가정하지 않는다.
            if self.held_deg is not None or self.watch is not None or body.get("ignore_objects") or body.get("held_radius_cm"):
                return "접촉 제외 또는 쥠 감시 중이라 재전송하지 않습니다."
            scene = self.scene
        axes = list(range(6)) if guard["group"] else stalled
        endpoint = actual.copy()
        for i in axes:
            endpoint[i] = command[i]
        try:
            R.check_motion(actual, endpoint, duration, scene, guard["floor"])
            if not guard["group"]:
                for count in range(1, len(axes)):
                    for subset in combinations(axes, count):
                        why = self.motion_blocked(guard["since"], guard["version"])
                        if why:
                            return why
                        partial = actual.copy()
                        for i in subset:
                            partial[i] = command[i]
                        R.check_motion(actual, partial, duration, scene, guard["floor"])
        except ValueError as exc:
            return str(exc)
        # FK 검사 중에는 상태 조회와 정지를 막지 않는다. 그사이 들어온
        # 장면/쥠 변경을 확인한 뒤, 자세가 다시 변했다면 재전송하지 않는다.
        with self.io_lock:
            why = self.motion_blocked(guard["since"], guard["version"])
            if why:
                return why
            if self.scene is not scene or self.held_deg is not None or self.watch is not None:
                return "재검사 뒤 장면 또는 쥠 상태 변경"
            measured, _ = self.read_angles()
            if any(v is None or abs(v - w) >= 0.3 for v, w in zip(measured, actual)):
                return "재검사 뒤 자세 또는 읽기 상태 변경"
            why = self.motion_blocked(guard["since"], guard["version"])
            if why:
                return why
            self.transmit(command, duration, axes)
            return None

    def guard_floor(self, body):
        """move() 본 이동과 같은 장면·바닥 기준(감독 모드 floor_cm, 집을 대상·쥔 물체 제외)."""
        with self.io_lock:
            scene, version = self.scene, self.scene_version
            ignore = set(body.get("ignore_objects") or []) if not self.auto else set()
            floor = 1.5
            if not self.auto and body.get("floor_cm") is not None:
                floor = max(0.5, float(body["floor_cm"]))
            if ignore:
                scene = [o for o in scene if o["name"] not in ignore]
            held = body.get("held_radius_cm") if not self.auto else None
        return scene, version, floor, held

    def staged_approach(self, start, goal, ms, body, since, strict, final_command):
        """관절당 STAGE_MAX_DEG 넘는 /joints 이동을 '직전 실측 + 최대 10°' 명령들로 이어 보낸다. 마지막 명령(목표+보상,
        final_command)은 move() 본 루프가 보내며, 그때 직전 실측과의 차이도 10° 이하가 되도록 여기서 끝낸다.
        근거: 2026-12-05 w-motor 실기 — 하중 자세 한 프레임 큰 이동(J2 +43°, 11-30 무반응 6건 20~76°)에서 서보 무반응,
        관절당 ≤8.2° 19단계는 19/19 도착. b48c346 실기 5왕복 10/10: 보상 뒤 프레임 변화 최대 11.09°(J2 9/50 프레임),
        단계마다 정착 대기로 4.4→8.5초 → 이 판에서 고침.
        - 각 명령 시간은 원래 속도(ms / 전체 변화)를 그대로 쓴다(총 시간 = 원래 시간 + 마지막 정착).
        - 다음 명령은 앞 명령 변화의 STAGE_LEAD(75%)에 도달하면 바로 보낸다(정착 대기 없음). 읽기는 그동안 계속한다.
        - 무반응: 명령 시간 + 0.3초 안에 3° 넘게 명령한 축이 0.5° 도 움직이지 않으면. 1회 재전송(엄격·retry=False 는 정지).
        → dict(actual, ms) 또는 dict(result=실패 응답)."""
        # 실제 서보에서만(무반응은 하드웨어 현상). 명령 한계 밖 시작(접힌 자세)은 중간점이 한계 밖이라 나누지 않는다.
        if not self.driver or not all(valid_angle(v, b) for v, b in zip(start, LIMITS)):
            return dict(actual=start, ms=ms)
        total = max(abs(g - s) for g, s in zip(final_command[:5], start[:5]))
        if total <= STAGE_MAX_DEG:
            return dict(actual=start, ms=ms)
        if not self.stage_needed(start, final_command, body):
            self.settle_samples.append(dict(stage_skipped=True, total_deg=round(total, 2), policy=SPEED["stage_policy"]))
            return dict(actual=start, ms=ms)   # 분할 정책 risk: 무반응 조건 밖 → 예전처럼 한 번에(무반응이면 본 루프 재전송·회수 사다리)
        rate = ms / total   # ms/° — 원래 명령 속도. 속도 규칙(R.MS_PER_DEG)보다 느리거나 같다
        scene, _, floor, held = self.guard_floor(body)
        whole = None
        if not held:
            whole = R.check_motion(start, goal, ms, scene, floor)   # 나누기 전 전체 직선 경로(기존 본 이동 검사와 같음)
        cap = self.stage_cap(start, goal, final_command, body, whole)
        if total <= cap:
            return dict(actual=start, ms=ms)
        actual = list(start)
        k = 0
        while True:
            remain = max(abs(f - a) for f, a in zip(final_command[:5], actual[:5]))
            if remain <= cap:
                every = max(abs(f - a) for f, a in zip(final_command, actual))   # J6 동시 닫기 포함 속도 규칙
                return dict(actual=actual, ms=max(int(math.ceil(remain * rate)), int(math.ceil(every * R.MS_PER_DEG)) + 1, 100))
            k += 1
            if k > STAGE_LIMIT:
                return dict(result=self.arrival(False, "중단", goal, actual, "단계 %d 회 안에 목표 10° 안으로 오지 못함" % STAGE_LIMIT))
            f = cap / remain
            wp = [a + (g - a) * min(1.0, f) for a, g in zip(actual, final_command)]
            wp[5] = actual[5] + (goal[5] - actual[5]) * min(1.0, f)
            wp = [max(lo, min(hi, v)) for v, (lo, hi) in zip(wp, LIMITS)]
            seg_ms = max(int(math.ceil(cap * rate)), int(math.ceil(max(abs(x - y) for x, y in zip(actual, wp)) * R.MS_PER_DEG)) + 1)
            scene, version, floor, held = self.guard_floor(body)
            if held:
                tips = [R.geometry([max(lo, min(hi, v)) for v, (lo, hi) in zip(q, LIMITS)])["points_cm"][-1]
                        for q in (actual, wp)]
                scene = [o for o in scene if all(math.hypot(o["x"] - t[0], o["y"] - t[1]) >= float(held) for t in tips)]
            try:
                R.check_motion(actual, wp, seg_ms, scene, floor, samples=max(21, int(math.ceil(cap / 0.5)) + 1))
            except ValueError as exc:
                if k == 1:
                    raise
                return dict(result=self.arrival(False, "중단", goal, actual, "단계 %d 경로 거부: %s" % (k, exc)))
            with self.io_lock:
                why = self.motion_blocked(since, version)
                if why:
                    return dict(result=self.arrival(False, "중단", goal, actual, why))
                if self.held_deg is not None and wp[5] > self.held_deg + self.hold_extra + 1e-6:
                    return dict(result=self.arrival(False, "중단", goal, actual, "쥠 유지 한계 변경"))
                self.last_command = dict(start_deg=start, target_deg=goal, ms=ms, sent_mono=time.monotonic(), correction=0,
                                         applied_deg=wp, applied_axes=list(range(1, 7)), stage=k)
            before = list(actual)
            self.transmit(wp, seg_ms, list(range(6)))
            sent = time.monotonic()
            actual, why = self.stage_progress(before, wp, seg_ms, since)
            if why == "slip":
                return dict(result=self.halt_for_slip(goal))
            if why or self.stop_event.is_set():
                return dict(result=self.arrival(False, "중단", goal, actual or [None] * 6,
                                                self.reason or "단계 %d 읽기 실패" % k))
            required = [i for i in range(5)]   # J6(집게)는 무반응 판정에서 제외(위 move 와 같음, 12-05 8판)
            stalled = self.stalled_axes(before, wp, actual, required)
            sample = dict(stage=k, command_deg=list(wp), target_deg=list(goal), actual_deg=list(actual),
                          before_deg=before, stalled_axes=[i + 1 for i in stalled], ms=seg_ms, sent_mono=sent,
                          lead_s=round(time.monotonic() - sent, 3), stage_cap_deg=cap)
            self.settle_samples.append(sample)
            actual, failed = self.stage_stall(k, before, wp, actual, stalled, seg_ms, rate, body, since, strict,
                                              floor, version, goal, sample)
            if failed is not None:
                return dict(result=failed)

    def stage_stall(self, k, before, wp, actual, stalled, seg_ms, rate, body, since, strict, floor, version, goal, sample):
        """단계 명령 하나의 무반응 처리(staged_approach·stream_via 공용, 2026-12-06 w-stream 이 staged_approach 에서 꺼냄).
        엄격·retry=False 가 아니면 1회 재전송, 그래도 멈춘 축이 있으면 회수 사다리(LADDER_MAX 회까지).
        → (actual, 실패 응답 또는 None). 실패 응답이 있으면 호출한 쪽은 그대로 돌려준다."""
        if stalled and not strict and body.get("retry") is not False:
            moving = [i for i in range(5) if abs(wp[i] - before[i]) > 3.0]
            denial = self.send_retry(actual, wp, stalled, seg_ms, body,
                                     dict(group=set(stalled) == set(moving), floor=floor, since=since, version=version))
            sample["resent_axes"] = [i + 1 for i in stalled]
            if denial:
                sample["rejected"] = denial
            else:
                actual, why = self.stage_progress(before, wp, seg_ms, since)
                if why == "slip":
                    return actual, self.halt_for_slip(goal)
                if why or self.stop_event.is_set():
                    return actual, self.arrival(False, "중단", goal, actual or [None] * 6, self.reason or "재전송 읽기 실패")
                stalled = self.stalled_axes(before, wp, actual, stalled)
                sample["after_deg"] = list(actual)
        if stalled and len(self.recovery) < LADDER_MAX:
            actual, why, sample["recovery"] = self.ladder(before, wp, actual, stalled, rate, body, since)
            if why == "slip":
                return actual, self.halt_for_slip(goal)
            if why:
                return actual, self.arrival(False, "중단", goal, actual or [None] * 6, self.reason or "회수 사다리 읽기 실패")
            stalled = self.stalled_axes(before, wp, actual, stalled)
            sample["after_deg"] = list(actual)
        if stalled:
            return actual, dict(self.arrival(False, "관절 무반응", goal, actual, "단계 %s 에서 명령 축 변화 없음" % k),
                                stalled_axes=[i + 1 for i in stalled])
        return actual, None

    def check_chain(self, start, points, body):
        """경유점 연쇄의 계획 경로 검사. points=[(q, ms), ...], 마지막이 최종 목표. 실측 시작 → 경유점 → … → 최종 목표의
        직선 구간 전부를 /joints 본 이동과 같은 서버 불변식(check_motion, 201표본, 장면·바닥·쥔 물체 제외 같음)으로 먼저 본다.
        하나라도 거부되면 ValueError(HTTP 400, 아무것도 보내지 않음)."""
        scene, _, floor, held = self.guard_floor(body)
        prev = list(start)
        for k, (q, ms) in enumerate(points, 1):
            sc = scene
            if held:
                tips = [R.geometry(x)["points_cm"][-1] for x in (prev, q)]
                sc = [o for o in scene if all(math.hypot(o["x"] - t[0], o["y"] - t[1]) >= float(held) for t in tips)]
            try:
                R.check_motion(prev, q, ms, sc, floor)
            except ValueError as exc:
                raise ValueError("경유 구간 %d/%d 거부: %s" % (k, len(points), exc)) from exc
            prev = list(q)

    @staticmethod
    def via_remain(W, C, q):
        """경유점까지 남은 거리(°, J1~J5 최대): 축마다 경유점 W 와 보상 명령 C 사이 구간까지의 거리. 보상은 하중 축의
        덜 따라옴을 메우려는 것이라, 서보는 대개 W 근처에 서지만 덜 처지면 C 쪽에 선다. 둘 다 '도착'이다."""
        return max(max(0.0, min(W[i], C[i]) - q[i], q[i] - max(W[i], C[i])) for i in range(5))

    def await_pass(self, W, C, pass_deg, ms, since):
        """경유점 마지막 단계를 보낸 뒤: J1~J5 가 경유점(via_remain) pass_deg 안에 들면 곧바로(정착 대기 없음), 명령 시간 +
        0.3초가 지나면 "timeout". → (q, why)."""
        end = time.monotonic() + ms / 1000.0 + 0.3
        q = None
        while True:
            why = self.halt_wait(STAGE_POLL_S, since)
            if why:
                return q, why
            q = self.fresh_angles()
            if any(v is None for v in q):
                return q, "read_failed"
            if self.via_remain(W, C, q) <= pass_deg + 1e-9:
                return q, None
            if time.monotonic() >= end:
                return q, "timeout"

    def stream_stop(self, goal, k, reason, info):
        """경유 중단(우아한 중단): 위험 신호가 아니라 '이 연쇄를 이어 보낼 근거가 없음'. 멈출 때까지 읽어 정지 자세를 돌려준다.
        실행기는 이 실측에서 남은 구간을 예전처럼 한 점씩(맥 경로 검사 포함) 잇는다."""
        q, why = self.verified_pose(0, since=time.monotonic())
        if q is None or any(v is None for v in q):
            q = self.fresh_angles() if self.driver else list(self.angles)
        info.update(stopped_at=k, reason=reason)
        return self.arrival(False, "경유 중단", goal, q, reason)

    def stream_via(self, start, via, body, since, strict, goal, use_comp=True):
        """경유점 연쇄(2026-12-06 w-stream, Fable 재구성 6 '검증된 경유점 연쇄'). via=[(경유점 q, 구간 ms), ...](최종 목표 제외).
        staged_approach(직선 하나를 10° 단계로)를 꺾인 경로로 넓힌 것이다. 각 경유점마다:
        - 명령 목표 = 경유점 + 방향 보상(COMP, 그 구간 계획 시작 기준). 직전 실측에서 관절당 STAGE_MAX_DEG 이하 단계로 나눈다.
          단계마다 직전 실측 → 명령 경로를 서버 불변식으로 다시 보고(검사한 경로로만 보냄), 앞 단계 75% 에서 다음을 보낸다.
        - 경유점 마지막 단계는 J1~J5 가 경유점의 stream_pass_deg 안에 들면 곧바로 다음 구간으로(정착·도착 보정 없음).
          명령 시간 + 0.3초 안에 못 들면 멈춘 자세를 읽어 stream_via_tol_deg 안이면 다음 구간, 밖이면 '경유 중단'.
        - 무반응(명령 3° 넘는 축이 0.5° 도 안 움직임)은 /joints 와 같은 재전송·회수 사다리(stage_stall), 놓침·정지는 그대로 중단.
        - 런타임 경로 거부: 첫 명령이면 ValueError(400, 아무것도 안 보냄), 그 뒤면 '경유 중단'.
        → dict(actual=마지막 경유점 통과 실측) 또는 dict(result=응답)."""
        actual = list(start)
        prev = list(start)
        info = self.stream_info
        first = True
        for k, (W, total_ms) in enumerate(via, 1):
            t_seg = time.monotonic()
            span5 = max(abs(W[i] - prev[i]) for i in range(5))
            span = span5 if span5 > 1e-6 else max(abs(W[5] - prev[5]), 1e-6)
            rate = total_ms / span   # ms/° — 계획 구간 속도(속도 규칙 이상, check_chain 이 확인)
            C = list(W)
            if use_comp:
                for i in range(5):
                    C[i] = max(LIMITS[i][0], min(LIMITS[i][1], W[i] + comp(i, W[i], prev[i])))
            stages = 0
            how = None
            while True:
                remain = self.via_remain(W, C, actual)
                if remain <= SPEED["stream_pass_deg"] + 1e-9 and abs(W[5] - actual[5]) <= 3.0:
                    how = how or "pass"
                    break
                stages += 1
                if stages > STAGE_LIMIT:
                    return dict(result=self.arrival(False, "중단", goal, actual, "경유 %d: 단계 %d 회 안에 못 옴" % (k, STAGE_LIMIT)))
                rem_c = max(abs(C[i] - actual[i]) for i in range(5))
                cap = STAGE_MAX_DEG if self.stage_needed(actual, C, body) else rem_c   # 분할 정책 risk 면 조건 밖 구간은 한 번에
                f = 1.0 if rem_c <= cap else cap / rem_c
                # J6: 쥔 채 유지 명령(멈춤각 +3°)처럼 작은 차이는 그대로 보낸다(단계마다 실측 쪽으로 끌어 쥠 힘을 풀지 않게)
                j6 = W[5] if abs(W[5] - actual[5]) <= 5.0 else actual[5] + (W[5] - actual[5]) * f
                wp = [a + (c - a) * f for a, c in zip(actual[:5], C[:5])] + [j6]
                wp = [max(lo, min(hi, v)) for v, (lo, hi) in zip(wp, LIMITS)]
                step5 = max(abs(x - y) for x, y in zip(actual[:5], wp[:5]))
                seg_ms = max(int(math.ceil(step5 * rate)), int(math.ceil(max(abs(x - y) for x, y in zip(actual, wp)) * R.MS_PER_DEG)) + 1, 100)
                scene, version, floor, held = self.guard_floor(body)
                if held:
                    tips = [R.geometry([max(lo, min(hi, v)) for v, (lo, hi) in zip(q, LIMITS)])["points_cm"][-1] for q in (actual, wp)]
                    scene = [o for o in scene if all(math.hypot(o["x"] - t[0], o["y"] - t[1]) >= float(held) for t in tips)]
                try:
                    R.check_motion(actual, wp, seg_ms, scene, floor, samples=max(21, int(math.ceil(step5 / 0.5)) + 1))
                except ValueError as exc:
                    if first:
                        raise ValueError("경유 %d 첫 명령 경로 거부: %s" % (k, exc)) from exc
                    return dict(result=self.stream_stop(goal, k, "경유 %d 단계 경로 거부: %s" % (k, exc), info))
                with self.io_lock:
                    why = self.motion_blocked(since, version)
                    if why:
                        return dict(result=self.arrival(False, "중단", goal, actual, why))
                    if self.held_deg is not None and wp[5] > self.held_deg + self.hold_extra + 1e-6:
                        return dict(result=self.arrival(False, "중단", goal, actual, "쥠 유지 한계 변경"))
                    self.last_command = dict(start_deg=list(start), target_deg=goal, ms=total_ms, sent_mono=time.monotonic(),
                                             correction=0, applied_deg=wp, applied_axes=list(range(1, 7)), via=k, stage=stages)
                before = list(actual)
                self.transmit(wp, seg_ms, list(range(6)))
                first = False
                sent = time.monotonic()
                if f < 1.0:
                    actual, why = self.stage_progress(before, wp, seg_ms, since)
                else:
                    actual, why = self.await_pass(W, C, SPEED["stream_pass_deg"], seg_ms, since)
                if why == "slip":
                    return dict(result=self.halt_for_slip(goal))
                if why == "timeout":
                    why = None
                    stalled = self.stalled_axes(before, wp, actual, range(5))
                    if not stalled:
                        # 명령 시간 + 0.3초 안에 통과 범위에 못 듦(하중 축 덜 따라옴 등): 멈춘 자세를 읽어 판정한다.
                        q, why = self.verified_pose(0, since, arrive=(W, SPEED["stream_via_tol_deg"]))
                        if why == "slip":
                            return dict(result=self.halt_for_slip(goal))
                        if why == "not_settled":
                            why = None
                        actual = q if q is not None else actual
                        how = "settled"
                else:
                    stalled = [] if why else self.stalled_axes(before, wp, actual, range(5))
                if why or self.stop_event.is_set():
                    return dict(result=self.arrival(False, "중단", goal, actual or [None] * 6,
                                                    self.reason or "경유 %d 읽기 실패" % k))
                sample = dict(via=k, stage=stages, command_deg=list(wp), target_deg=list(W), actual_deg=list(actual),
                              before_deg=before, stalled_axes=[i + 1 for i in stalled], ms=seg_ms, sent_mono=sent,
                              lead_s=round(time.monotonic() - sent, 3), stage_cap_deg=round(cap, 2))
                self.settle_samples.append(sample)
                actual, failed = self.stage_stall("경유 %d·%d" % (k, stages), before, wp, actual, stalled, seg_ms, rate,
                                                  body, since, strict, floor, version, goal, sample)
                if failed is not None:
                    return dict(result=failed)
                if how == "settled":
                    remain = self.via_remain(W, C, actual)
                    if remain > SPEED["stream_via_tol_deg"] + 1e-9:
                        return dict(result=self.stream_stop(goal, k, "경유 %d 미도착: 잔차 %.2f°" % (k, remain), info))
                    break
            info["passed"].append(dict(via=k, how=how, stages=stages, s=round(time.monotonic() - t_seg, 3),
                                       remain_deg=round(self.via_remain(W, C, actual), 3),
                                       off_deg=round(max(abs(W[i] - actual[i]) for i in range(5)), 3)))
            prev = list(W)
        return dict(actual=actual)

    def stream(self, body):
        """POST /stream {waypoints:[[6]...], ms:[...], (최종 점 선택: tol_deg·max_corrections·strict_start_deg·strict_tol_deg·
        lock_wrist·retry·compensate·held_radius_cm·ignore_objects·floor_cm)}: 검증된 경유점 연쇄를 한 요청으로(2026-12-06 w-stream).
        중간 경유점은 멈추지 않고 흘려보내고(stream_via), 마지막 점만 /joints 와 같은 정착·도착 보정·잔차 판정을 한다.
        설정 stream_chain=false 면 거부(실행기가 예전처럼 한 점씩)."""
        if not SPEED["stream_chain"]:
            raise ValueError("경유점 연쇄(/stream) 꺼짐: config/lkw_server_speed.json stream_chain")
        if self.auto or self.once is not None:
            raise ValueError("경유점 연쇄는 감독 모드에서만 됩니다.")
        wps, mss = body.get("waypoints"), body.get("ms")
        if (not isinstance(wps, list) or not isinstance(mss, list) or not 1 <= len(wps) <= STREAM_MAX_POINTS
                or len(wps) != len(mss)):
            raise ValueError("waypoints 와 ms 는 같은 길이(1~%d)의 목록이어야 합니다." % STREAM_MAX_POINTS)
        for q, ms in zip(wps, mss):
            if not isinstance(q, list) or len(q) != 6 or not all(valid_angle(v, b) for v, b in zip(q, LIMITS)):
                raise ValueError("경유점 관절 개수 또는 각도가 한계 밖입니다.")
            if type(ms) is not int or not 100 <= ms <= 30000:
                raise ValueError("구간 시간은 100~30000 ms 정수여야 합니다.")
        final = {k: v for k, v in body.items() if k not in ("waypoints", "ms")}
        final.update(target_deg=list(wps[-1]), ms=mss[-1])
        via = [([float(v) for v in q], ms) for q, ms in zip(wps[:-1], mss[:-1])]
        return self.move("/joints", final, via=via)

    SPEED_OVERRIDABLE = ("motion_read_quiet", "stage_policy")

    def speed_override(self, body):
        """POST /speed_config {motion_read_quiet?, stage_policy?}: 무반응 원인 대조 시험(2026-12-06, 사용자 승인) 전용 실행 중 전환.
        사람 입회 감독 모드에서, 이동 중이 아니고, 쥔 것이 없을 때만. 이 두 키 말고는 바꾸지 않는다. 바꾼 기록은 /state 의
        speed_overrides. 서버를 다시 시작하면 파일 값으로 돌아간다."""
        if not getattr(self, "supervised", False) or self.auto or self.once is not None or self.read_only:
            raise ValueError("설정 전환은 감독 모드에서만 됩니다.")
        keys = set(body) - {"note"}
        if not keys or not keys <= set(self.SPEED_OVERRIDABLE):
            raise ValueError("바꿀 수 있는 키는 %s 뿐입니다." % (self.SPEED_OVERRIDABLE,))
        if "motion_read_quiet" in body and type(body["motion_read_quiet"]) is not bool:
            raise ValueError("motion_read_quiet 는 true/false 여야 합니다.")
        if "stage_policy" in body and body["stage_policy"] not in STAGE_POLICIES:
            raise ValueError("stage_policy 는 %s 중 하나여야 합니다." % (STAGE_POLICIES,))
        with self.motion_slot():
            with self.io_lock:
                if self.held_deg is not None or self.watch is not None:
                    raise ValueError("쥔 상태에서는 설정을 바꾸지 않습니다.")
                before = {k: SPEED[k] for k in keys}
                for k in keys:
                    SPEED[k] = body[k]
                self.quiet_until = 0.0
                rec = dict(mono=time.monotonic(), before=before, after={k: SPEED[k] for k in keys}, note=body.get("note"))
                self.speed_overrides = (self.speed_overrides + [rec])[-50:]
        return dict(ok=True, speed_config={k: SPEED[k] for k in self.SPEED_OVERRIDABLE}, changed=rec)

    def stage_needed(self, start, final_command, body):
        """이 이동을 10° 단계로 나눌까. 설정 stage_policy: all(기본, 12-05 동작) = 늘 나눔.
        risk = 무반응이 났던 조건만 나눈다(근거 표: review_20261205/work_stream.md, 도구 LKW_stage_policy.py):
          - 빈·열린 집게(J6 시작·명령 ≤ stage_risk_j6_open_max, 쥠·놓침 감시·held_radius 없음)이고 J1~J5 최대 변화 > stage_risk_empty_min_deg
          - 쥔·닫힌 집게이고 최대 변화 > stage_risk_held_min_deg
        나머지는 한 번에 보낸다. 무반응이면 본 루프의 재전송(허용 시)·회수 사다리(≤5° 조각 → 단일 서보 쓰기)가 그대로 돈다."""
        if SPEED["stage_policy"] == "off":
            return False
        if SPEED["stage_policy"] != "risk":
            return True
        with self.io_lock:
            holding = self.held_deg is not None or self.watch is not None
        empty = (not holding and not body.get("held_radius_cm")
                 and max(start[5], final_command[5]) <= SPEED["stage_risk_j6_open_max"])
        big = max(abs(a - b) for a, b in zip(start[:5], final_command[:5]))
        return big > (SPEED["stage_risk_empty_min_deg"] if empty else SPEED["stage_risk_held_min_deg"])

    def stage_cap(self, start, goal, final_command, body, whole):
        """분할 상한(°). 기본 STAGE_MAX_DEG. 설정 stage_light_max_deg 가 더 크면, 빈 집게(J6 시작·목표·명령이
        stage_light_j6_open_max 이하, 쥠·놓침 감시·held_radius 없음)이고 전체 경로 어깨 부하 모형 최댓값이
        stage_light_load_max 이하인 이동만 그 값을 쓴다. 기본 설정은 10°(지금 동작) — 근거는 config 의 stage_light_basis_ko."""
        light = float(SPEED["stage_light_max_deg"])
        if light <= STAGE_MAX_DEG or not isinstance(whole, dict) or whole.get("max_shoulder_load") is None:
            return STAGE_MAX_DEG
        with self.io_lock:
            holding = self.held_deg is not None or self.watch is not None
        if holding or body.get("held_radius_cm") or body.get("ignore_objects"):
            return STAGE_MAX_DEG
        if max(start[5], goal[5], final_command[5]) > SPEED["stage_light_j6_open_max"]:
            return STAGE_MAX_DEG
        if whole["max_shoulder_load"] > SPEED["stage_light_load_max"]:
            return STAGE_MAX_DEG
        return light

    def nudge_axes(self, actual, command, stalled, body, since):
        """회수 2단계: 멈춘 축(J1~J5)만 단일 서보 쓰기로 실측에서 목표 방향 최대 NUDGE_DEG, NUDGE_MS 동안.
        근거: 12-05 5판 회수 — 그룹 명령에 J3·J4 무반응이던 자세에서 J3 단일 쓰기(0x13) +1.3° 뒤 분할 명령 19/19 도착.
        서버 불변식(바닥·베이스·관절 한계·속도)만 실측에서 검사한다. 집게(J6)는 건드리지 않는다. → (actual, why, info)."""
        axes = [i for i in stalled if i < 5]
        q = list(actual)
        for i in axes:
            d = command[i] - actual[i]
            q[i] = max(LIMITS[i][0], min(LIMITS[i][1], actual[i] + math.copysign(min(NUDGE_DEG, abs(d)), d)))
        info = dict(axes=[i + 1 for i in axes], command_deg=list(q), ms=NUDGE_MS)
        if not axes:
            info["rejected"] = "단일 쓰기 대상 축 없음"
            return actual, None, info
        scene, version, floor, held = self.guard_floor(body)
        if held:
            tips = [R.geometry([max(lo, min(hi, v)) for v, (lo, hi) in zip(x, LIMITS)])["points_cm"][-1] for x in (actual, q)]
            scene = [o for o in scene if all(math.hypot(o["x"] - t[0], o["y"] - t[1]) >= float(held) for t in tips)]
        try:
            R.check_motion(actual, q, NUDGE_MS, scene, floor, samples=11)
        except ValueError as exc:
            info["rejected"] = str(exc)
            return actual, None, info
        with self.io_lock:
            why = self.motion_blocked(since, version)
            if why:
                info["rejected"] = why
                return actual, None, info
        self.transmit(q, NUDGE_MS, axes)
        moved, why = self.verified_pose(NUDGE_MS, since)
        if why == "not_settled":
            why = None
        if why or moved is None or any(v is None for v in moved):
            return actual if moved is None else moved, why or "read_failed", info
        info["moved_axes"] = [i + 1 for i in axes if abs(moved[i] - actual[i]) >= 0.5]
        info["after_deg"] = list(moved)
        return moved, None, info

    def ladder(self, before, command, actual, stalled, rate, body, since):
        """무반응 자동 회수(12-05 t41: 무반응 = 판 종료가 아니게).
        1단계: 실측에서 같은 명령까지 ≤5° 조각 1회(split_retry). 2단계: 그래도 멈춘 축만 단일 쓰기 ≤3°(nudge_axes),
        움직였으면 실측에서 같은 명령까지 다시 ≤5° 조각. 3단계(다른 경로 재계획)는 장면을 아는 실행기(LKW_skills)가 한다.
        → (actual, why, record). record 는 응답 recovery 로 실행기 판 기록에 남는다."""
        t0 = time.monotonic()
        rec = dict(start_deg=list(actual), command_deg=list(command), stalled_axes=[i + 1 for i in stalled], stages=[])
        self.recovery.append(rec)
        actual, why, info = self.split_retry(actual, command, rate, body, since)
        rec["stages"].append(dict(info, stage=1))
        still = [] if why else self.stalled_axes(before, command, actual, stalled)
        if still:
            actual, why, info = self.nudge_axes(actual, command, still, body, since)
            rec["stages"].append(dict(info, stage=2))
            if not why and info.get("moved_axes"):
                actual, why, info = self.split_retry(actual, command, rate, body, since)
                rec["stages"].append(dict(info, stage="2_continue"))
        rec.update(end_deg=None if actual is None else list(actual), seconds=round(time.monotonic() - t0, 2),
                   remaining_deg=None if actual is None or None in actual else round(max(abs(c - a) for c, a in zip(command[:5], actual[:5])), 2))
        return actual, why, rec

    def split_retry(self, actual, command, rate, body, since):
        """엄격 경로·retry=False 무반응 1회 재시도: 실측 → 같은 명령까지 직선을 관절당 RETRY_PIECE_DEG 이하로 나눠 차례로 보낸다.
        축 일부만 보내는 재전송(send_retry)과 달리 모든 축을 같은 직선 위로 보내므로 검사한 경로에서 벗어나지 않는다.
        각 조각은 서버 불변식(check_motion)을 다시 본다. 조각 무반응·거부면 그 자리에서 멈춘다.
        → (actual, why, info)."""
        span = max(abs(c - a) for c, a in zip(command, actual))
        n = max(1, int(math.ceil(span / RETRY_PIECE_DEG)))
        piece_ms = max(int(math.ceil(span / n * rate)), int(math.ceil(span / n * R.MS_PER_DEG)) + 1, 100)
        info = dict(pieces=n, piece_ms=piece_ms, from_deg=list(actual))
        origin = list(actual)
        for j in range(1, n + 1):
            piece = [a + (c - a) * j / n for a, c in zip(origin, command)]
            scene, version, floor, held = self.guard_floor(body)
            if held:
                tips = [R.geometry([max(lo, min(hi, v)) for v, (lo, hi) in zip(q, LIMITS)])["points_cm"][-1]
                        for q in (actual, piece)]
                scene = [o for o in scene if all(math.hypot(o["x"] - t[0], o["y"] - t[1]) >= float(held) for t in tips)]
            try:
                R.check_motion(actual, piece, piece_ms, scene, floor, samples=11)
            except ValueError as exc:
                info["rejected"] = str(exc)
                return actual, None, info
            with self.io_lock:
                why = self.motion_blocked(since, version)
                if why:
                    info["rejected"] = why
                    return actual, None, info
                if self.held_deg is not None and piece[5] > self.held_deg + self.hold_extra + 1e-6:
                    info["rejected"] = "쥠 유지 한계"
                    return actual, None, info
            before = list(actual)
            self.transmit(piece, piece_ms, list(range(6)))
            actual, why = self.stage_progress(before, piece, piece_ms, since)
            if why or self.stop_event.is_set():
                return actual, why or "stop", info
            if self.stalled_axes(before, piece, actual, range(5)) and max(abs(piece[i] - before[i]) for i in range(5)) > 3.0:
                info["stalled_piece"] = j
                return actual, None, info
            info["done"] = j
        return actual, None, info

    def stage_progress(self, before, command, ms, since):
        """명령 뒤 계속 읽다가 가장 크게 움직일 축이 변화의 STAGE_LEAD 에 도달하면 곧바로 돌려준다(정착 대기 없음).
        명령 시간 + 0.3초가 지나면 그때 읽은 값을 돌려준다(무반응 판정은 호출한 쪽에서 움직임 시작 여부로)."""
        lead = max(range(5), key=lambda i: abs(command[i] - before[i]))
        need = abs(command[lead] - before[lead]) * STAGE_LEAD
        end = time.monotonic() + ms / 1000.0 + 0.3
        q = None
        while True:
            why = self.halt_wait(STAGE_POLL_S, since)
            if why:
                return q, why
            q = self.fresh_angles()
            if any(v is None for v in q):
                return q, "read_failed"
            if abs(q[lead] - before[lead]) >= need - 1e-9 or time.monotonic() >= end:
                return q, None

    def motion_blocked(self, since, version):
        if self.stop_event.is_set() or self.scene_version != version:
            return "정지 또는 장면 변경"
        if self.slip is not None and self.slip["mono"] >= since:
            return "이동 중 놓침"
        if self.auto and (time.monotonic() >= self.deadline or not self.active_attempt):
            return "세션 또는 시도 종료"
        return None

    def read_angles(self):
        if self.simulated_segment is not None:
            start, goal, sent, duration, contact = self.simulated_segment
            progress = min(1., max(0., (time.monotonic() - sent) / duration))
            self.angles = [a + (b - a) * progress for a, b in zip(start, goal)]
            if contact is not None:
                self.angles[5] = min(self.angles[5], contact)
            if progress >= 1:
                self.simulated_segment = None
        q = self.driver.read() if self.driver else self.angles.copy()
        self.last_read_at = self.driver.last_read_mono if self.driver else time.monotonic()
        detail = [row._asdict() for row in self.driver.read_trace] if self.driver else None
        reads = [dict(mono=self.last_read_at, actual_deg=q, axes=detail)]
        if self.driver is None and any(v is None for v in q):
            for delay in (0.012, 0.022, 0.035, 0.05, 0.08, 0.12):
                time.sleep(delay)
                self.last_read_at = time.monotonic()
                reads.append(dict(mono=self.last_read_at, actual_deg=self.angles.copy(), axes=None))
        return q, reads

    def stop(self, reason="사용자 정지", release=False):
        # 진행 중의 command_lock이나 전체 이동 시간이 끝나기를 기다리지 않는다.
        self.torque_cancel.set()
        self.stop_event.set()
        with self.io_lock:
            self.torque_cancel.set()
            self.stop_event.set()
            if self.simulated_segment is not None:
                self.read_angles()
                self.simulated_segment=None
            self.auto = False
            self.active_attempt = False
            self.read_only = True
            self.reason = reason
            if self.torque_released:
                return dict(ok=True,auto_mode=False,result=self.last_hold,reason=reason)
            if self.driver and self.driver.fault is not None:
                self.last_hold = "I2C 오류 잠금 · 유지 명령 불가"
                return dict(ok=False, auto_mode=False, reason=reason, result=self.last_hold)
            if not self.motion_authorized:
                self.last_hold = "읽기 전용 시작: I2C 쓰기 없음"
                return dict(ok=not release, auto_mode=False, reason=reason, result=self.last_hold)
            if release:
                if self.driver:
                    try:
                        self.driver.torque_off()
                    except BusWriteError:
                        self.last_hold = "토크 해제 여부 미확인"
                        self.torque_state = "unknown"
                        raise
                self.torque_released = True
                self.torque_state = "off"
                self.torque_on_pose = None
                self.last_hold = "토크 해제 요청"
            elif self.torque_recovering or (self.torque_on_pose is not None
                                            and not self.in_command_limits(self.torque_on_pose)):
                try:
                    q, raw = self.read_torque_pose()
                except TorquePoseError:
                    self.last_hold = "유지 명령 불가 · 현장 즉시 확인"
                else:
                    self.write_torque_pose(q, raw, 1)
                    self.last_hold = "현재 자세 유지 요청"
            else:
                q, _ = self.read_angles()
                # 정지는 실측 그대로 유지한다. 오래된 값이나 한계 안으로 자른 값은 보내지 않는다.
                if all(valid_angle(v, b) for v, b in zip(q, LIMITS)):
                    self.transmit(q, 1, list(range(6)), safety_hold=True)
                    self.last_hold = "현재 자세 유지 요청"
                else:
                    self.last_hold = "유지 명령 불가 · 현장 즉시 확인"
            return dict(
                ok=release or "요청" in self.last_hold, auto_mode=False, reason=reason, result=self.last_hold
            )

    def start_authorized_session(self):
        # 실기 진입은 B4 기록을 확인하는 운영자 실행 경로에서만 부른다. HTTP 시작 경로는 없다.
        with self.io_lock:
            if self.ever_started or self.once or self.stop_event.is_set():
                raise ValueError("새 세션 승인이 필요합니다.")
            self.ever_started = True
            self.motion_authorized = True
            self.auto = True
            self.read_only = False
            self.deadline = time.monotonic() + 1800
            self.session_key = secrets.token_urlsafe(24)
            return self.session_key

    def watchdog(self):
        while not self.stop_event.wait(0.05):
            if self.auto and time.monotonic() >= self.deadline:
                self.stop("세션 30분 종료")
            elif self.auto and time.monotonic() - self.scene_at > 10:
                self.stop("장면 관찰 갱신 중단")
            elif self.auto:
                self.state()

    def session_action(self, path, body):
        with self.io_lock:
            if path == "/scene" and not self.auto and not self.once and self.driver is not None and not self.read_only \
                    or path == "/scene" and not self.auto and self.driver is None:
                # 감독 모드: 실시간 지도(LKW_live_map --sync-robot)가 장애물 목록을 계속 갱신한다. 작업 영역 밖 물체는 뺀다.
                from LKW_safety import obstacle
                objs = body["objects"]
                if not isinstance(objs, list):
                    raise ValueError("장면 형식 오류")
                keep = []
                for o in objs:
                    obstacle(o["x"], o["y"], o["radius_cm"], o["height_cm"], o["name"])
                    if math.hypot(o["x"], o["y"]) <= R.REACH_MAX_CM + 3 and o["y"] >= 0:
                        keep.append(o)
                # 감독 모드에서는 scene_version 을 올리지 않는다(초당 수 회 갱신이 진행 중 이동을 "장면 변경"으로 끊지 않게).
                # 각 구간은 보내기 직전의 장면으로 검사된다.
                self.scene = keep
                self.scene_at = time.monotonic()
                return dict(ok=True, objects=len(keep))
            if not self.auto or body.get("session") != self.session_key:
                raise ValueError("활성 자동 세션 승인이 필요합니다.")
            if time.monotonic() >= self.deadline:
                return self.stop("세션 30분 종료")
            if path == "/scene":
                objs = body["objects"]
                if not isinstance(objs, list):
                    raise ValueError("장면 형식 오류")
                from LKW_safety import obstacle

                for o in objs:
                    obstacle(o["x"], o["y"], o["radius_cm"], o["height_cm"], o["name"])
                    if not R.in_task_arc(o["x"], o["y"], margin=2.0):
                        return self.stop("물체가 작업 호 밖(나무판 앞 중심 23cm)")
                self.scene = objs
                self.scene_version += 1
                self.scene_at = time.monotonic()
            elif path == "/attempt/start":
                if self.active_attempt:
                    raise ValueError("이미 진행 중인 시도입니다.")
                if self.attempts >= 20:
                    return self.stop("시도 20회 종료")
                self.active_attempt = True
                self.attempts += 1
            elif path == "/attempt/end":
                if not self.active_attempt:
                    raise ValueError("진행 중인 시도가 없습니다.")
                self.active_attempt = False
                if self.attempts >= 20:
                    return self.stop("시도 20회 종료")
            elif path == "/session/end":
                return self.stop("세션 종료")
            return dict(ok=True, auto_mode=self.auto, remaining=20 - self.attempts)

    def diagnostic_j2(self, body):
        """감독자가 따로 켠 실기 진단. J2 +3° 또는 현재 각도 유지 하나만 전송한다."""
        if not self.diagnostic_j2_enabled or not self.supervised or self.driver is None:
            raise ValueError("J2 단축 진단 감독 모드가 필요합니다.")
        delta, expected, ms = body.get("delta_deg"), body.get("start_deg"), body.get("ms")
        if type(delta) is not int or delta not in (0, 3):
            raise ValueError("J2 단축 진단은 0° 또는 +3°만 받습니다.")
        if not isinstance(expected, list) or len(expected) != 6 or not all(
                valid_angle(v, bound) for v, bound in zip(expected, LIMITS)):
            raise ValueError("승인 시작 자세 여섯 각도가 필요합니다.")
        with self.motion_slot():
            since = time.monotonic()
            if self.read_only or self.stop_event.is_set() or self.auto or self.once is not None:
                raise ValueError("정지 또는 자동·1회 승인 모드에서는 진단하지 않습니다.")
            before = self.fresh_angles()
            if any(v is None or abs(v - w) > SETTLE_TOL for v, w in zip(before, expected)):
                raise ValueError("진단 시작 실측이 승인 자세와 다릅니다.")
            goal = before.copy()
            goal[1] = round(goal[1] + delta, 2)
            with self.io_lock:
                if self.held_deg is not None or self.watch is not None:
                    raise ValueError("쥠 또는 놓침 감시 중에는 진단하지 않습니다.")
                if delta and R.geometry(goal)["points_cm"][-1][2] <= R.geometry(before)["points_cm"][-1][2]:
                    raise ValueError("J2 진단이 손끝 상승 방향이 아닙니다.")
                R.check_motion(before, goal, ms, self.scene)
                if self.stop_event.is_set():
                    raise ValueError("정지 상태입니다.")
                self.bus_trace = []
                self.settle_samples = []
                self.last_command = dict(start_deg=before, target_deg=goal, ms=ms,
                                         sent_mono=time.monotonic(), correction=0,
                                         applied_deg=goal, applied_axes=[2])
                self.transmit(goal, ms, [1])
            actual, why = self.verified_pose(ms, since)
            closed = actual is not None and not why and not self.stop_event.is_set()
            moved = round(actual[1] - before[1], 3) if closed else None
            ok = closed and (delta == 0 or moved >= 0.5)
            return dict(ok=ok, status="관측 완료" if closed else "확인 불가", reason=why,
                        before_deg=before, target_deg=goal, actual_deg=actual, moved_j2_deg=moved,
                        read_attempts=self.control_reads.copy(), bus_trace=self.bus_trace.copy())

    def move(self, path, body, via=None):
        """/joints·/gripper. via=[(경유점, 구간 ms), ...] 이면 /stream: 경유점을 멈추지 않고 지난 뒤 target_deg 에서 정착·검증."""
        if self.read_only or self.stop_event.is_set():
            raise ValueError("읽기 전용 또는 정지 상태입니다.")
        if self.auto and (not self.active_attempt or body.get("session") != self.session_key):
            raise ValueError("승인된 시도 안에서만 움직입니다.")
        if body.get("require_dry_run") and self.driver:
            raise ValueError("실기 서버는 모의 명령을 거부합니다.")
        gripper = path == "/gripper"
        planned_start = body.get("strict_start_deg")
        strict = planned_start is not None
        if strict and (not isinstance(planned_start, list) or len(planned_start) != 6 or
                       not all(type(v) in (int, float) and math.isfinite(v) for v in planned_start)):
            raise ValueError("놓기 계획 시작각 형식이 올바르지 않습니다.")
        hold_extra = body.get("hold_extra_deg")
        if hold_extra is not None:
            if not isinstance(hold_extra, (int, float)) or not 0 <= hold_extra <= HOLD_EXTRA_MAX:
                raise ValueError("hold_extra_deg 는 0~%.0f° 여야 합니다." % HOLD_EXTRA_MAX)
        target = body.get("target_deg")
        ms = body.get("ms")
        targets = [target] if gripper else target
        bounds = LIMITS[-1:] if gripper else LIMITS
        if type(ms) is not int or not 1 <= ms <= 30000:
            raise ValueError("이동 시간은 1~30000 ms의 정수여야 합니다.")
        if (
            not isinstance(targets, list)
            or len(targets) != len(bounds)
            or not all(valid_angle(v, b) for v, b in zip(targets, bounds))
        ):
            raise ValueError("관절 목표의 개수 또는 각도가 명령 한계 밖입니다.")
        with self.motion_slot():
            since = time.monotonic()
            if self.read_only or self.stop_event.is_set():
                raise ValueError("승인된 명령을 이미 사용했습니다.")
            if self.auto and (not self.active_attempt or body.get("session") != self.session_key):
                raise ValueError("승인된 시도 안에서만 움직입니다.")
            one_shot = self.once is not None
            if one_shot:
                expected, goal, duration = self.once
                if gripper or targets != goal or ms != duration:
                    raise ValueError("승인된 목표 또는 시간과 다릅니다.")
            start = self.fresh_angles() if self.driver else self.state()["actual_deg"]
            if any(v is None for v in start):
                raise ValueError("시작 자세를 읽지 못해 이동을 거부합니다.")
            if one_shot and any(abs(v - w) > 1 for v, w in zip(start, expected)):
                raise ValueError("승인 시점과 시작 자세가 다릅니다.")
            if self.driver and not gripper and start[1] > 160 and start[2] < 0 and ms < 3000:
                raise ValueError("접힌 대기 자세의 첫 이동은 3000 ms 이상이어야 합니다.")
            if self.stop_event.is_set():
                raise ValueError("정지 상태입니다.")
            if strict and any(abs(a - b) > SETTLE_TOL for a, b in zip(start, planned_start)):
                raise ValueError("놓기 계획 시작각과 방금 읽은 각이 다릅니다.")
            goal = [*start[:5], target] if gripper else list(targets)
            if via and (gripper or one_shot or not all(valid_angle(v, b) for v, b in zip(start, LIMITS))):
                raise ValueError("경유점 연쇄는 명령 한계 안 자세에서 /joints 로만 됩니다.")
            # 보상 방향·손목 고정의 기준: 최종 구간의 계획 시작(경유점 연쇄면 마지막 경유점, 아니면 실측 시작)
            comp_from = list(via[-1][0]) if via else start
            lock_wrist = strict and not gripper and body.get("lock_wrist") is True
            if lock_wrist:
                if via and abs(goal[4] - comp_from[4]) > 1e-6:
                    raise ValueError("손목 고정(lock_wrist) 경유점 연쇄는 마지막 두 점의 J5 가 같아야 합니다.")
                goal[4] = comp_from[4]
            # 2026-12-14 사용자 승인: 맥의 닫기는 팔 보상 때문에 대부분 /joints(close_comp)로 온다. 예전엔 /gripper 만 여유를
            # 바꿔 /joints 닫기 뒤 쥠 상한이 기본 3°에 묶였고, 종이팩이 눌려 J6 가 멈춤각 +6° 까지 닫히자 유지·복구 명령이
            # 거부되어 쥔 팩을 놓쳤다(04:20 실기). /joints 도 hold_extra_deg 를 받는다(범위 0~HOLD_EXTRA_MAX 검사는 위와 같다).
            if hold_extra is not None:
                self.hold_extra = float(hold_extra)   # 닫기·쥠 유지 요청이 정한 여유(쥔 동안 유지, 끝까지 열면 기본값)
            if self.held_deg is not None and goal[5] > self.held_deg + self.hold_extra + 1e-6:
                raise ValueError("쥠 유지 명령이 멈춤각 +%.1f°를 넘습니다." % self.hold_extra)
            if via:
                if self.held_deg is not None and any(q[5] > self.held_deg + self.hold_extra + 1e-6 for q, _ in via):
                    raise ValueError("경유점 집게 명령이 쥠 멈춤각 +%.1f°를 넘습니다." % self.hold_extra)
                self.check_chain(start, list(via) + [(goal, ms)], body)   # 거부면 400, 아무것도 안 보냄
            if one_shot:
                self.read_only = True
            with self.io_lock:
                self.settle_samples=[]
                self.bus_trace=[]
                self.recovery=[]
                self.stream_info = dict(points=len(via) + 1, passed=[]) if via else None
            original_start=start.copy()
            previous=goal.copy()
            actual=start
            origin_sent=None
            settle = not (gripper or (one_shot and not self.settle_once) or (not strict and body.get("settle") is False))
            use_comp = settle and body.get("compensate", True) is not False
            # 중간 지점(통로·후퇴점·대기 자세)은 거칠게: 허용 잔차 tol_deg(0.5~2.0), 보정 max_corrections(0~4)회.
            # 집는 자세처럼 정밀해야 하는 곳은 기본값(0.5°, 4회). 2026-11-19 리뷰2 1.3절: 보정이 시도당 5~23회, 회당 0.7~1.2초.
            if strict:
                tol=float(body.get("strict_tol_deg",STRICT_PLACE_TOL))
                if not STRICT_PLACE_TOL<=tol<=STRICT_TRAVEL_TOL_MAX:
                    raise ValueError("strict_tol_deg 는 %.1f~%.1f° 여야 합니다."%(STRICT_PLACE_TOL,STRICT_TRAVEL_TOL_MAX))
            else:
                tol=min(2.0,max(SETTLE_TOL,float(body.get("tol_deg",SETTLE_TOL))))
            limit=min(STRICT_PLACE_MAX_CORRECTIONS if strict else 4,max(0,int(body.get("max_corrections",4)))) if settle else 0
            if via:
                streamed = self.stream_via(start, via, body, since, strict, goal, use_comp)
                if streamed.get("result") is not None:
                    return streamed["result"]
                actual = streamed["actual"]
                if lock_wrist:   # 한 점씩 보낼 때와 같게: 손목은 최종 구간 시작의 실측 J5 에 고정(낮은 곳에서 J5 보정 안 함)
                    goal[4] = previous[4] = actual[4]
            if not gripper and not one_shot:
                final_command = list(goal)
                if use_comp:   # 본 루프 첫 명령과 같은 보상(보상 뒤 프레임 변화도 10° 안에 들게)
                    for i in range(5):
                        if not (lock_wrist and i == 4):
                            final_command[i] = max(LIMITS[i][0], min(LIMITS[i][1], goal[i] + comp(i, goal[i], comp_from[i])))
                if via:   # 마지막 경유점 통과 실측에서 최종 명령까지(통과 범위만큼 길어질 수 있음) 속도 규칙을 지키게
                    ms = max(ms, int(math.ceil(max(abs(f - a) for f, a in zip(final_command, actual)) * R.MS_PER_DEG)) + 1)
                staged = self.staged_approach(actual, goal, ms, body, since, strict, final_command)
                if staged.get("result") is not None:
                    return staged["result"]
                actual, ms = staged["actual"], staged["ms"]
            boost=[0.0]*6
            before_corr=None
            retry_used = False
            for correction in range(limit+1):
                duration=400 if correction else ms
                if correction:
                    axes=[i for i in range(5) if (not lock_wrist or i != 4) and abs(goal[i]-actual[i])>tol+1e-9]
                    if not axes: break
                    command=previous.copy()
                    for i in axes:
                        err=goal[i]-actual[i]
                        if before_corr is not None and (goal[i]-before_corr[i])*err<0:
                            boost[i]=0.0   # 지나쳐서 방향이 바뀌었다. 쌓인 밀기를 버린다
                        elif before_corr is not None and abs(actual[i]-before_corr[i])<0.3:
                            boost[i]+=BOOST_STEP   # 지난 보정에 반응하지 않았다(불감대·유격)
                        c=goal[i]+(comp(i,goal[i],actual[i]) if use_comp else err)+math.copysign(boost[i],err)
                        if abs(c-previous[i])<0.3:
                            # 같은 명령을 다시 보내면 서보가 반응하지 않는다. 오차 방향으로 더 민다.
                            boost[i]+=BOOST_STEP
                            c=previous[i]+math.copysign(max(BOOST_STEP,abs(err)),err)
                        # 하중 받는 J2·J3 는 4° 넘게 더 밀어야 도착하는 경우가 있었다(2026-11-18 통로 이동 J2 4.4° 모자람).
                        # 그 두 축만 6° 까지 민다. 지나치면 다음 보정이 방향을 바꿔 되돌린다(boost 초기화).
                        lim=6. if i in (1,2) else 4.
                        c=max(goal[i]-lim,min(goal[i]+lim,c))
                        # 축별 직접 쓰기는 ArmLibI2C.write 의 한계 검사를 거치지 않으므로 여기서 자른다.
                        command[i]=max(LIMITS[i][0],min(LIMITS[i][1],c))
                    before_corr=actual.copy()
                else:
                    axes=[5] if gripper else list(range(6))
                    command=goal.copy()
                    if use_comp:
                        for i in range(5):
                            if lock_wrist and i == 4:
                                continue
                            command[i]=max(LIMITS[i][0],min(LIMITS[i][1],goal[i]+comp(i,goal[i],comp_from[i])))
                # 전송하지 않는 축은 검사에서도 실측 그대로 사용한다.
                endpoint=actual.copy()
                for i in axes: endpoint[i]=command[i]
                if correction:
                    # 보정 시간도 R.MS_PER_DEG 속도 규칙을 지킨다. 덜 도착한 큰 축이 있으면 길어진다.
                    duration=max(300,int(math.ceil(max(abs(e-a) for e,a in zip(endpoint,actual))*R.MS_PER_DEG/50.0))*50+50)
                with self.io_lock:
                    scene,version=self.scene,self.scene_version
                    # 감독 모드에서 집을 대상은 간섭 검사에서 뺀다(일부러 닿는다). 자동 세션에서는 허용하지 않는다.
                    ignore=set(body.get("ignore_objects") or []) if not self.auto else set()
                    # 납작한 물체(비닐 등)를 집으려면 닫을 때 손끝이 판 가까이 내려가고, 그 자세에서 들어 올려야 한다.
                    # 감독 모드(사람 입회)에서만 0.5cm 까지 허용. 자동 세션은 항상 1.5cm.
                    floor=1.5
                    if not self.auto and body.get("floor_cm") is not None:
                        floor=max(0.5,float(body["floor_cm"]))
                    if ignore:
                        scene=[o for o in scene if o["name"] not in ignore]
                    held=body.get("held_radius_cm") if not self.auto else None
                    if held:
                        # 들고 있는 물체: 실시간 지도가 새 번호로 다시 잡아도 손끝 근처(held cm)의 물체는 검사에서 뺀다.
                        tips=[R.geometry([max(lo,min(hi,v)) for v,(lo,hi) in zip(q,LIMITS)])["points_cm"][-1]
                              for q in (actual,endpoint)]
                        scene=[o for o in scene
                               if all(math.hypot(o["x"]-t[0],o["y"]-t[1])>=float(held) for t in tips)]
                try:
                    if strict and not correction and endpoint != goal:
                        R.check_motion(actual,goal,duration,scene,floor)
                    R.check_motion(actual,endpoint,duration,scene,floor)
                    if correction and self.driver:
                        # 개별 축 쓰기가 중단되더라도 전송된 접두 구간이 안전해야 한다.
                        partial=actual.copy()
                        for i in axes[:-1]:
                            partial[i]=command[i]
                            R.check_motion(actual,partial,duration,scene,floor)
                except ValueError as exc:
                    if not correction: raise
                    # 본 이동은 이미 검사를 통과했다. 작은 보정이 거부되면 멈추지 않고 보정만 그만둔다(부정확 도착).
                    self.settle_samples.append(dict(correction=correction, rejected=str(exc)))
                    break
                with self.io_lock:
                    why = self.motion_blocked(since, version)
                    if why:
                        return self.arrival(False, "중단", goal, actual, why)
                    if self.held_deg is not None and endpoint[5] > self.held_deg + self.hold_extra + 1e-6:
                        return self.arrival(False, "중단", goal, actual, "쥠 유지 한계 변경")
                    sent=time.monotonic()
                    if origin_sent is None: origin_sent=sent
                    self.last_command=dict(start_deg=original_start, target_deg=goal, ms=ms,
                        sent_mono=origin_sent, correction=correction, applied_deg=command,
                        applied_axes=[i+1 for i in axes])
                    before = list(actual)
                    if self.driver:
                        self.transmit(command, duration, axes)
                    elif self.drop_first and not correction and not gripper:
                        self.drop_first=False
                    else:
                        sim_goal=endpoint.copy()
                        for i in axes:
                            if i<5:
                                diff=endpoint[i]-actual[i]
                                db=self.deadband_deg
                                if isinstance(db,dict):   # 방향별 모자람 모형 {"up":[5], "down":[5]}
                                    db=db["up" if diff>0 else "down"][i]
                                sim_goal[i]=endpoint[i]-math.copysign(min(abs(diff),db),diff)
                        contact=self.contact if gripper and target>start[5] else None
                        if self.simulate_delay:
                            self.simulated_segment=(actual.copy(),sim_goal,sent,duration/1000,contact)
                        else:
                            self.angles=sim_goal
                            if contact is not None: self.angles[5]=min(self.angles[5],contact)
                if self.driver:
                    actual, why = self.verified_pose(duration, since, arrive=(goal, tol))
                else:
                    why = self.halt_wait(duration / 1000 + .3, since) if self.simulate_delay else None
                    actual = self.state()["actual_deg"]
                if why == "slip":
                    return self.halt_for_slip(goal)
                if why or self.stop_event.is_set():
                    reason = {"read_failed": "도착 확인 읽기 실패", "not_settled": "확인 시간 안에 자세가 안정되지 않음"}
                    return self.arrival(False, "중단", goal, actual or [None] * 6, self.reason or reason.get(why, "이동 중단"))
                # 무반응(stalled)은 J1~J5 만 본다(12-05 8판: 쥔 비닐에 막힌 J6 유지 명령 114.6→117.7 을 '명령 축 변화 없음'
                # 409 로 거절). 닫는 J6 가 안 움직이는 것은 접촉이다. 집게는 아래 contact/hold_contact/부정확 도착 판정으로만 본다.
                required = [i for i in axes if i != 5]
                stalled = self.stalled_axes(before, command, actual, required)
                errors = [round(x-v, 3) for x, v in zip(goal, actual)]
                self.settle_samples.append(dict(correction=correction, command_deg=command.copy(),
                    target_deg=goal.copy(), actual_deg=actual.copy(), residual_deg=errors,
                    before_deg=before, stalled_axes=[i+1 for i in stalled],
                    axes=[i+1 for i in axes], ms=duration, sent_mono=sent,
                    read_mono=self.control_reads[-1]["mono"] if self.driver else self.last_read_at,
                    read_attempts=self.control_reads if self.driver else None,
                    bus_trace=self.bus_trace.copy(), arrive=getattr(self, "last_arrive", None)))
                simultaneous_close = not gripper and command[5] > before[5] + 3.0
                if (stalled and self.driver and not strict and not one_shot and not retry_used and not simultaneous_close
                        and body.get("retry") is not False):
                    retry_used = True
                    # 그립 명령이 진행 중이면 6축 재전송 대신 정체 축만 쓴다.
                    group = (axes == list(range(6)) and abs(command[5] - actual[5]) < 0.5
                             and all(abs(command[i] - actual[i]) < 0.5 or i in stalled for i in axes)
                             and all(abs(actual[i] - before[i]) < 0.5 for i in axes))
                    mark = dict(correction=correction, resent_axes=[i+1 for i in stalled],
                                before_deg=actual.copy(), group=group)
                    denial = self.send_retry(actual, command, stalled, duration, body,
                                            dict(group=group, floor=floor, since=since, version=version))
                    self.settle_samples.append(mark)
                    if denial:
                        mark["rejected"] = denial
                        if self.stop_event.is_set():
                            return self.arrival(False, "중단", goal, actual, self.reason or denial)
                    else:
                        actual, why = self.verified_pose(duration, since, arrive=(goal, tol))
                        mark.update(after_deg=actual, bus_trace=self.bus_trace.copy(), read_attempts=self.control_reads)
                        if why == "slip":
                            return self.halt_for_slip(goal)
                        if why or self.stop_event.is_set():
                            return self.arrival(False, "중단", goal, actual or [None]*6, self.reason or "재전송 도착 확인 실패")
                        stalled = self.stalled_axes(before, command, actual, stalled)
                        errors = [round(x-v, 3) for x, v in zip(goal, actual)]
                if (stalled and self.driver and not gripper and not one_shot and not simultaneous_close
                        and len(self.recovery) < LADDER_MAX):
                    rate = duration / max(1e-6, max(abs(command[i] - before[i]) for i in range(5)))
                    actual, why, mark = self.ladder(before, command, actual, stalled, rate, body, since)
                    self.settle_samples.append(dict(correction=correction, recovery=mark))
                    if why == "slip":
                        return self.halt_for_slip(goal)
                    if why or self.stop_event.is_set():
                        return self.arrival(False, "중단", goal, actual or [None]*6, self.reason or "회수 사다리 읽기 실패")
                    actual, why = self.verified_pose(0, since)
                    if why == "slip":
                        return self.halt_for_slip(goal)
                    if why == "not_settled":
                        why = None
                    if why or self.stop_event.is_set():
                        return self.arrival(False, "중단", goal, actual or [None]*6, self.reason or "회수 뒤 도착 확인 실패")
                    stalled = self.stalled_axes(before, command, actual, stalled)
                    far = [i for i in range(5) if abs(command[i] - actual[i]) > 3.0]
                    if not stalled and far:
                        # 회수로 움직였지만 남은 차이가 커서 400ms 보정으로 밀면 속도 규칙을 넘는다 → 실행기 3단계(재계획)로 넘긴다
                        return dict(self.arrival(False, "관절 무반응", goal, actual, "회수 뒤 남은 차이 %.1f°" % max(
                            abs(command[i] - actual[i]) for i in far)), stalled_axes=[i + 1 for i in far])
                    errors = [round(x-v, 3) for x, v in zip(goal, actual)]
                if stalled:
                    return dict(self.arrival(False, "관절 무반응", goal, actual, "도착 읽기에서 명령 축 변화 없음"),
                                stalled_axes=[i+1 for i in stalled])
                previous=command
                if gripper or max(abs(v) for v in errors[:5])<=tol:break
            if gripper:
                result = dict(self.state(), actual_deg=actual, target_deg=target,
                              tries=len(self.settle_samples))
                closing = target > start[5] + 3
                contact = closing and target - actual[5] > 3 and actual[5] - start[5] > 5
                # 쥠 유지(2026-12-05 3판 409): 멈춘 각 +hold_extra 로 조금 더 닫는 명령은 물체가 막아 덜 닫히는 것이 정상이다.
                # 닫는 방향으로 HOLD_EXTRA_MAX 이내만 요청했고, 실제가 시작보다 HOLD_OPEN_TOL 넘게 벌어지지 않았으면
                # '접촉 유지'로 인정한다. 크게 벌어지면 기존대로 부정확 도착(409), 더 닫혀 빠지면 놓침 감시가 잡는다.
                hold_contact = (not strict and not contact and start[5] > HOLD_MIN_START
                                and start[5] <= target <= start[5] + HOLD_EXTRA_MAX + 1e-6
                                and start[5] - HOLD_OPEN_TOL <= actual[5] < target)
                if hold_contact:
                    return dict(result, ok=True, status="접촉 유지", stopped_deg=actual[5],
                                contact_inferred=False, contact_hold=True)
                if (closing and not contact and abs(target - actual[5]) > (1.0 if strict else 3.0)
                        and actual[5] >= start[5] - HOLD_OPEN_TOL):   # 닫으라 했는데 벌어진 것은 정체가 아니다(아래 409 그대로)
                    # 닫는 J6 가 목표 전에 섰다(2026-12-06 사용자 승인, w-engine 에서 넘김): 409 거절 대신 ok + 정체 표시.
                    # 12-05 3·8판: 이미 물체를 쥔 J6 114.6→114.2° 를 정체로 보고 거절 → 실행기가 /state 로 다시 판별해야 했다.
                    # 닫는 쪽 J6 가 안 가는 것은 물체에 막힌 접촉이거나 앞 단계에서 이미 쥔 것이다. 쥠 여부 판정은 실행기
                    # (closure_contact·hold·놓침 감시·들어 올린 뒤 확인)가 stopped_deg 로 한다. J1~J5 무반응은 위에서 그대로 409.
                    return dict(result, ok=True, status="접촉 정체", stopped_deg=actual[5], contact_inferred=False,
                                stalled_j6=True, j6_moved_deg=round(actual[5] - start[5], 3))
                if not contact and abs(target - actual[5]) > (1.0 if strict else 3.0):
                    return dict(result, ok=False, status="집게 부정확 도착", stopped_deg=actual[5],
                                reason="집게가 목표에 도착하지 않았습니다.")
                if contact:
                    with self.io_lock:
                        why = self.motion_blocked(since, version)
                        if why:
                            return dict(result, ok=False, reason=why)
                        press = min(float(hold_extra or 0.0), target - actual[5])
                        hold = [*actual[:5], actual[5] + press]
                        # 접촉을 더 미는 대신 속도·경로에 맞는 유지 목표만 보낸다.
                        hold_ms = max(100, math.ceil(press * R.MS_PER_DEG))
                        R.check_motion(actual, hold, hold_ms, self.scene, floor)
                        self.transmit(hold, hold_ms, [5])
                        self.held_deg = actual[5]
                    self.grasp_failures = 0
                elif closing:
                    self.grasp_failures += 1
                    if self.auto and self.grasp_failures >= 2:
                        self.stop("집기 연속 2회 실패")
                        return dict(result, ok=False, reason=self.reason)
                elif target <= 33 or target < start[5] - 3:
                    self.held_deg = None
                    self.hold_extra = HOLD_EXTRA_DEFAULT
                    self.watch = None
                return dict(result, ok=True, stopped_deg=actual[5], contact_inferred=contact)
            if goal[5] < start[5] and abs(goal[5] - actual[5]) > 3.0:
                return self.arrival(False, "집게 부정확 도착", goal, actual, "집게 열림 확인 실패")
            maximum=max(abs(x-v) for x,v in zip(goal[:5],actual[:5]))
            if maximum>3+1e-9:
                return self.over_residual(goal, actual, maximum)
            self.over_streak = 0
            if maximum>max(1.0,tol)+1e-9:
                return self.arrival(False,"부정확 도착",goal,actual,"도착 잔차 %.1f° 초과"%max(1.0,tol))
            return self.arrival(True,"도착",goal,actual,None)

    def over_residual(self, goal, actual, maximum):
        """도착 잔차 3° 초과(보정을 다 한 뒤). 2026-11-22 바꿈: 전에는 무조건 정지(읽기 전용 잠김)였다.
        실측(meas 18건): 대부분 하중 받는 J2·J3 가 공중에서 3~4.5° 모자란 것(예: 통로 이동 J2 96.4→92.0, 보정 4회)이고
        충돌이 아니었다. 그래서 (1) 멈춘 실제 자세를 다시 써서 서보가 목표 쪽으로 계속 힘쓰지 않게 하고
        (2) 실제 자세가 안전(한계 안·바닥 여유)하고 잔차가 HARD_RESIDUAL 이하면 잠그지 않고 "잔차 초과"로 돌려준다.
        잠그는 경우: 잔차 > HARD_RESIDUAL(충돌·끼임 의심), 실제 자세가 안전 검사 실패, 연속 OVER_STREAK_MAX 회."""
        with self.io_lock:
            held = self.checked_hold(actual)
        self.over_streak += 1
        unsafe = None if held else "실측 자세 유지 경로를 보내지 못함"
        # 2026-11-22 이교원 지시: 잔차로는 잠그지 않는다. 실기에서 13.5° 잠김도 충돌이 아니라 대기 자세에서 J3 가 하중으로 덜 간 것
        # (옆 웹캠 사진: 아무것도 안 걸림). 멈춘 자세가 안전 검사(한계·바닥)에 걸릴 때만 잠근다. 큰 잔차는 경고로 돌려준다.
        # 2026-11-30 리뷰 지적 9: 위 docstring 대로 HARD_RESIDUAL·OVER_STREAK_MAX 잠금을 되살린다(정의만 있고 안 쓰였다).
        #   맥 실행기(LKW_sort.auto_resume)가 사유를 보고 풀 수 있게 사유에 "잔차" 를 넣고, 같은 사유 연속 판정이 되도록
        #   사유 문자열에는 숫자(잔차값)를 넣지 않는다(잔차값은 residual_max_deg 로 따로 돌려준다).
        if unsafe:
            why = "멈춘 자세가 안전 검사 실패: %s" % unsafe
        elif RESIDUAL_LOCK and maximum > HARD_RESIDUAL + 1e-9:
            why = "도착 잔차 %.0f° 초과(충돌·끼임 의심)" % HARD_RESIDUAL
        elif RESIDUAL_LOCK and self.over_streak >= OVER_STREAK_MAX:
            why = "도착 잔차 3° 초과 연속 %d회" % OVER_STREAK_MAX
        else:
            why = None
        if why:
            # 이미 유지 검사에 실패했다면 STOP의 별도 유지 경로로 우회하지 않는다.
            if held:
                self.stop(why)
            return dict(self.arrival(False, "실패", goal, actual, why), residual_max_deg=round(maximum, 2))
        return dict(self.arrival(False, "잔차 초과", goal, actual,
                                 "도착 잔차 %.1f° (그 자리 유지, 잠그지 않음, 연속 %d회)" % (maximum, self.over_streak)),
                    residual_max_deg=round(maximum, 2))

    @staticmethod
    def in_command_limits(q):
        return len(q) == len(LIMITS) and all(valid_angle(v, b) for v, b in zip(q, LIMITS))

    def read_torque_pose(self):
        """io_lock 안에서 한 번 새로 읽는다. 각도는 반올림 전 raw tick과 함께 쓴다."""
        start = time.monotonic()
        q, _ = self.read_angles()
        unread = ["J%d" % (i + 1) for i, v in enumerate(q) if not valid_angle(v, (-math.inf, math.inf))]
        if unread or len(q) != len(LIMITS):
            raise TorquePoseError("관절을 다 읽지 못해 힘 넣기·복귀를 중단합니다: %s" % ", ".join(unread))
        if self.last_read_at is None or not start <= self.last_read_at <= start + TORQUE_SCAN_MAX_S:
            raise TorquePoseError("관절 판독이 오래되어 힘 넣기·복귀를 중단합니다.")
        raw = ([row.raw for row in self.driver.read_trace] if self.driver else
               [I2C._counts(i, v) for i, v in enumerate(q, 1)])
        if len(raw) != len(LIMITS):
            raise TorquePoseError("여섯 관절의 raw 판독이 없어 힘 넣기·복귀를 중단합니다.")
        bad = ["J%d %.1f°" % (i, v) for i, (v, bounds) in enumerate(zip(q, TORQUE_NOMINAL_RAW), 1)
               if not valid_angle(raw[i - 1], bounds)
               or not valid_angle(v, sorted(I2C.counts_to_deg(i, tick) for tick in bounds))]
        if bad:
            raise TorquePoseError("서보 공칭 범위 밖이라 힘 넣기·복귀를 중단합니다: %s" % ", ".join(bad))
        return q, raw

    def write_torque_pose(self, q, raw, ms, axes=None):
        """검증한 raw 목표만 보낸다. 유지 시에는 읽은 6축 tick 그대로, 복귀 시에는 지정 축만 쓴다."""
        if self.driver is None:
            for i in range(6) if axes is None else axes:
                self.angles[i] = q[i]
            return
        if len(raw) != len(LIMITS) or not all(valid_angle(v, bounds) for v, bounds in zip(raw, TORQUE_NOMINAL_RAW)):
            raise TorquePoseError("서보 공칭 범위 밖의 raw 목표를 보내지 않습니다.")
        if axes is None:
            frames = [I2C.BusFrame(I2C.GROUP_TIME, I2C._word(ms)),
                      I2C.BusFrame(I2C.GROUP_GOAL, [b for tick in raw for b in I2C._word(tick)])]
            cancelled, gap = (lambda: False), 0.0
        else:
            frames = [I2C.BusFrame(I2C.SINGLE_BASE + i + 1, I2C._word(raw[i]) + I2C._word(ms)) for i in axes]
            cancelled, gap = self.torque_cancel.is_set, I2C.AXIS_GAP_S
        try:
            self.driver._write(frames, cancelled, gap)
            self.quiet_until = 0.0
        except BusWriteError:
            self.torque_state = "unknown"
            self.reason = "I2C 쓰기 실패: 자세 유지·복귀 적용 여부 미확인"
            self.last_hold = "유지 명령 불가 · 현장 즉시 확인"
            raise
        finally:
            trace = self.driver.last_write
            if trace is not None:
                self.bus_trace.append(trace._asdict())
                self.bus_trace = self.bus_trace[-32:]

    def resume_precheck(self):
        if not self.supervised or not self.motion_authorized or self.auto or self.once is not None:
            raise ValueError("감독 모드에서만 재개합니다.")
        if self.driver and self.driver.fault is not None:
            raise ValueError("I2C 쓰기 실패 잠금: 현장 확인이 필요합니다.")
        if self.torque_released:
            raise ValueError('힘이 빠진 상태입니다. 먼저 /torque {on:true, confirm:"힘 넣기"} 로 힘을 넣으세요.')
        if self.torque_state != "on":
            raise ValueError("힘 상태 미확인(%s). 팔을 받친 채 힘 빼기 → 힘 넣기를 다시 하세요." % self.reason)

    def finish_resume(self, q, *, recovered_axes=()):
        old = self.reason
        self.torque_on_pose = None
        self.stop_event.clear()
        self.read_only = False
        self.reason = None
        self.last_hold = None
        self.over_streak = 0
        self.slip = None
        self.resumes = getattr(self, "resumes", 0) + 1
        return dict(ok=True, resumed_from=old, actual_deg=q, resumes=self.resumes,
                    recovered_axes=[i + 1 for i in recovered_axes], recovery_needed=False)

    def resume(self, body):
        """POST /resume {confirm:"재개"}: 감독 모드에서 사람이 확인한 뒤 정지 잠김을 푼다(2026-11-22).
        자동 세션·1회 승인(--once)·힘이 빠진 동안에는 풀지 않는다. 힘이 빠졌으면 /torque {on:true} 로 먼저 힘을 넣는다
        (2026-12-10. 전에는 토크 해제 뒤 서버 재시작만 가능했다). 힘 상태가 unknown 이거나, /torque 로 힘을 넣을 때의 자세와
        지금 자세가 TORQUE_ON_DRIFT_MAX_DEG 넘게 다르면(처짐·튐) 거부한다(12-10 검토 지적 4)."""
        if body.get("confirm") != "재개":
            raise ValueError('confirm 에 "재개" 가 필요합니다.')
        with self.io_lock:
            self.resume_precheck()
            if self.command_lock.locked():
                raise ValueError("이동이 끝나지 않았습니다.")
            q = self.fresh_angles() if self.driver else list(self.angles)
            if any(v is None for v in q):
                raise ValueError("관절을 읽지 못해 재개하지 않습니다.")
            if self.torque_on_pose is not None:
                moved = ["J%d %+.1f°" % (i + 1, a - b) for i, (a, b) in enumerate(zip(q, self.torque_on_pose))
                         if abs(a - b) > TORQUE_ON_DRIFT_MAX_DEG]
                if moved:
                    raise ValueError("힘을 넣을 때 자세에서 %g° 넘게 움직였습니다: %s. 팔을 받친 채 힘 빼기 → 힘 넣기를 다시 하세요."
                                     % (TORQUE_ON_DRIFT_MAX_DEG, ", ".join(moved)))
            if not self.in_command_limits(q) or (self.torque_on_pose is not None
                                                 and not self.in_command_limits(self.torque_on_pose)):
                raise ValueError("일반 재개는 관절 한계 안에서만 가능합니다. 힘 넣기 뒤 한계 복귀를 사용하세요.")
            return self.finish_resume(q)

    def recover_torque(self, body):
        """사람이 별도로 승인한 한계 복귀. 일반 /resume 은 이동을 보내지 않는다."""
        if body.get("confirm") != "재개":
            raise ValueError('confirm 에 "재개" 가 필요합니다.')
        with self.motion_slot():
            with self.io_lock:
                self.resume_precheck()
                held = self.torque_on_pose
                if (held is None or self.in_command_limits(held) or self.reason != TORQUE_ON_REASON
                        or not self.stop_event.is_set() or not self.read_only):
                    raise ValueError("한계 밖 자세에서 힘을 넣고 정지한 경우에만 한계 복귀를 합니다.")
                if self.held_deg is not None or self.watch is not None:
                    raise ValueError("쥔 물체 감시 중에는 한계 복귀를 하지 않습니다.")
                q, raw = self.read_torque_pose()
                if any(abs(a - b) > TORQUE_RECOVER_DRIFT_DEG for a, b in zip(q, held)):
                    raise TorquePoseError("힘을 넣은 자세에서 관절이 움직여 복귀를 거부합니다.")
                axes = [i for i, (v, bounds) in enumerate(zip(held, LIMITS)) if not valid_angle(v, bounds)]
                if any(not valid_angle(q[i], bounds) and i not in axes for i, bounds in enumerate(LIMITS)):
                    raise TorquePoseError("힘을 넣은 뒤 다른 관절이 한계를 벗어나 복귀를 거부합니다.")
                self.torque_recovering = True
                scene = self.scene
            try:
                return self.run_torque_recovery(q, raw, axes, scene)
            finally:
                with self.io_lock:
                    self.torque_recovering = False

    def run_torque_recovery(self, q, raw, axes, scene):
        fixed = list(q)
        commanded_axes = set()
        deadline = time.monotonic() + TORQUE_RECOVER_MAX_S
        try:
            while True:
                with self.io_lock:
                    if time.monotonic() >= deadline:
                        raise TorquePoseError("한계 복귀 시간이 끝나 중단합니다.")
                    if self.torque_cancel.is_set() or self.scene is not scene or self.watch is not None or self.held_deg is not None:
                        raise TorquePoseError("정지 요청 또는 장면·쥠 상태 변경으로 한계 복귀를 중단합니다.")
                    goal = list(q)
                    moving = [i for i in axes if not valid_angle(q[i], LIMITS[i])]
                    for i in moving:
                        lo, hi = LIMITS[i]
                        goal[i] = lo + STRICT_PLACE_TOL if q[i] < lo else hi - STRICT_PLACE_TOL
                    delta = max(abs(a - b) for a, b in zip(q, goal))
                    duration = max(1, math.ceil(delta * TORQUE_RECOVER_MS_PER_DEG))
                    # 기존 전체 경로 검사(카메라·바닥·베이스·장애물 포함)를 우회하지 않는다.
                    # 전송할 짧은 단계는 방금 검사한 q→goal 직선의 앞부분이다.
                    R.check_motion(q, goal, duration, scene)
                    if self.torque_cancel.is_set():
                        raise TorquePoseError("정지 요청으로 한계 복귀를 중단합니다.")
                    if not moving:
                        final, final_raw = self.read_torque_pose()
                        if final_raw != raw or not self.in_command_limits(final):
                            raise TorquePoseError("모든 관절이 한계 안에 들어오지 않아 재개하지 않습니다.")
                        if self.torque_cancel.is_set() or time.monotonic() >= deadline:
                            raise TorquePoseError("정지 요청 또는 한계 복귀 시간 상한으로 재개하지 않습니다.")
                        return self.finish_resume(final, recovered_axes=sorted(commanded_axes))
                    fraction = min(1.0, TORQUE_RECOVER_STEP_DEG / delta)
                    step_raw, step = list(raw), list(q)
                    for i in moving:
                        target_raw = I2C._counts(i + 1, goal[i])
                        step_raw[i] = round(raw[i] + (target_raw - raw[i]) * fraction)
                        step[i] = I2C.counts_to_deg(i + 1, step_raw[i])
                    ms = math.ceil(TORQUE_RECOVER_MS_PER_DEG * max(abs(step[i] - q[i]) for i in moving))
                    if ms <= 0 or any(step_raw[i] == raw[i] for i in moving):
                        raise TorquePoseError("관절 복귀 목표가 현재 판독과 같아 중단합니다.")
                    # raw 반올림이 반영된 실제 단계 구간도 확인한다. 기존 한계 밖 목표 금지는 그대로이며,
                    # 중간 구간은 실측 자세 검사와 기존 장애물 분리 검사를 사용한다(11점은 기존 짧은 구간 표본 하한).
                    for k in range(11):
                        sample = [a + (b - a) * k / 10 for a, b in zip(q, step)]
                        SF.check_pose(sample)
                        if scene:
                            hull, _, _ = SF.gripper_geometry(R.servo_to_real(sample))
                            for obstacle in scene:
                                if SF.cylinder_gap(hull, obstacle) <= 1e-5:
                                    raise TorquePoseError("복귀 단계에서 %s와 집게의 분리가 확인되지 않습니다." % obstacle["name"])
                    # 기하 계산 중 팔이 움직였는지 판독 한 번으로 확인한다. 달라지면 다시 계획하지 않는다.
                    _, before_write_raw = self.read_torque_pose()
                    if before_write_raw != raw:
                        raise TorquePoseError("경로 검사 중 관절이 움직여 전송하지 않습니다.")
                    wait_gap = TORQUE_GAP_S - (time.monotonic() - self.last_read_at)
                    if self.driver is not None and wait_gap > 0 and self.torque_cancel.wait(wait_gap):
                        raise TorquePoseError("정지 요청으로 한계 복귀를 중단합니다.")
                    if time.monotonic() - self.last_read_at > TORQUE_SCAN_MAX_S:
                        raise TorquePoseError("복귀 경로 검사 뒤 관절 판독이 오래되어 전송하지 않습니다.")
                    if self.torque_cancel.is_set() or time.monotonic() + ms / 1000.0 + TORQUE_ON_CHECK_S >= deadline:
                        raise TorquePoseError("정지 요청 또는 한계 복귀 시간 상한으로 전송하지 않습니다.")
                    self.last_command = dict(torque_recovery=True, start_deg=q, target_deg=step, ms=ms,
                                             axes=[i + 1 for i in moving])
                    commanded_axes.update(moving)
                    self.write_torque_pose(step, step_raw, ms, moving)
                if self.driver is not None:
                    self.torque_cancel.wait(ms / 1000.0 + TORQUE_ON_CHECK_S)
                with self.io_lock:
                    if self.torque_cancel.is_set():
                        raise TorquePoseError("정지 요청으로 한계 복귀를 중단합니다.")
                    previous = q
                    q, raw = self.read_torque_pose()
                    if any(abs(q[i] - fixed[i]) > TORQUE_RECOVER_DRIFT_DEG for i in range(6) if i not in axes):
                        raise TorquePoseError("고정 관절이 움직여 한계 복귀를 중단합니다.")
                    for i in moving:
                        direction = 1 if step[i] > previous[i] else -1
                        if ((q[i] - previous[i]) * direction <= 0
                                or abs(q[i] - step[i]) > TORQUE_RECOVER_DRIFT_DEG
                                or (fraction == 1.0 and not valid_angle(q[i], LIMITS[i]))):
                            raise TorquePoseError("J%d 복귀 방향·도착 판독이 목표와 달라 중단합니다." % (i + 1))
                    for i in axes:
                        if i not in moving and not valid_angle(q[i], LIMITS[i]):
                            raise TorquePoseError("J%d가 복귀 뒤 다시 한계 밖으로 움직였습니다." % (i + 1))
        except (ValueError, BusWriteError) as exc:
            if not commanded_axes:
                raise
            with self.io_lock:
                if not self.torque_cancel.is_set():
                    self.torque_state = "unknown"
                    self.reason = TORQUE_RECOVER_FAIL_REASON
                    self.last_hold = "유지 명령 불가 · 현장 즉시 확인"
                    if not isinstance(exc, BusWriteError):
                        try:
                            q, raw = self.read_torque_pose()
                        except TorquePoseError:
                            pass
                        else:
                            self.write_torque_pose(q, raw, 1)
                            self.last_hold = "현재 자세 유지 요청"
                if isinstance(exc, BusWriteError):
                    raise
                return dict(ok=False, reason=str(exc), stop_reason=self.reason, torque_state=self.torque_state,
                            result=self.last_hold)

    def torque(self, body):
        """POST /torque(2026-12-10, 사람이 손으로 정답 파지 자세를 보여 주는 용도. 같은 날 독립 검토 지적 3·4·7·8·9 반영).
        {on:false}: /stop {torque_off:true} 와 같은 정지 상태 변화 + 토크 해제. 이동 요청 처리 중이면 거부한다(이 경로는
          교시용이고, 움직이는 팔에서 힘이 빠져 떨어지지 않게. 비상 토크 해제는 지금처럼 /stop 이 맡는다).
          토크 끄기(0x1A=0)는 io_lock 안에서 매번 TORQUE_GAP_S 띄워 TORQUE_REPEAT 번 보낸다(첫 번째도 마지막 읽기에서 띄운다).
          쥔 물체 감시(held_deg·hold_watch)가 있으면 풀고 응답 hold_released 에 남긴다(힘이 빠지면 집게도 풀려 물체가 떨어진다).
        {on:true, confirm:"힘 넣기"}: 힘이 빠진 상태에서만.
          (1) 6축의 신선한 판독 두 개가 공칭 범위 안에서 안정적인지 본다. 일반 명령 한계는 완화하지 않는다.
          (2) 그 실측 raw 자세를 목표로 TORQUE_GAP_S 간격으로 TORQUE_REPEAT 번 쓴다(그룹 0x1E 시간·0x1D 목표).
          (3) 그다음 토크 켬(0x1A=1)을 같은 간격으로 TORQUE_REPEAT 번.
          (4) TORQUE_ON_CHECK_S 뒤 다시 읽어 어느 관절이든 TORQUE_ON_DRIFT_MAX_DEG 넘게 움직였거나 못 읽으면
              그 자리 유지 명령을 보내고(읽혔고 공칭 범위 안일 때) 정지 상태를 유지한 채 torque_state="unknown" 과 경고를 돌려준다(ok=false, 409).
          순서 근거: 힘이 빠진 동안 MCU·서보에 남은 목표는 힘을 뺀 순간의 옛 자세다(추정). 먼저 켜면 그 옛 목표로 튈 수 있어
          (미확인) 목표를 지금 자세로 덮은 뒤 켠다. LKW_hand_guide.py·LKW_hand_resume.py 가 12-07 실기 2회에 쓴 순서와 같다.
          목표 쓰기만으로 토크가 다시 켜지는지는 미확인이다. 켜지더라도 목표가 지금 자세라 결과는 같다.
          켠 뒤에도 정지(읽기 전용) 상태다. 한계 밖이면 명시적 /recover_torque, 한계 안이면 /resume 으로 재개한다.
        감독 모드·시작 승인·자동 세션·1회 승인 조건은 /resume 과 같다. I2C 쓰기 실패 잠금이면 거부한다.
        토크·목표 쓰기가 실패하면 torque_state="unknown"(적용 여부 미확인)으로 두고 BusWriteError(503)를 그대로 올린다."""
        on = body.get("on")
        if type(on) is not bool:
            raise ValueError("on 은 참/거짓이어야 합니다.")
        if on and body.get("confirm") != TORQUE_ON_CONFIRM:
            raise ValueError('confirm 에 "%s" 가 필요합니다.' % TORQUE_ON_CONFIRM)
        if self.command_lock.locked():
            raise MotionBusy("이동 요청 처리 중에는 힘을 빼거나 넣지 않습니다(비상 정지는 /stop).")
        with self.motion_slot():   # 처리하는 동안 새 이동을 받지 않는다
            with self.io_lock:
                if not self.supervised or not self.motion_authorized or self.auto or self.once is not None:
                    raise ValueError("감독 모드에서만 힘을 빼거나 넣습니다.")
                if self.driver and self.driver.fault is not None:
                    raise ValueError("I2C 쓰기 실패 잠금: 현장 확인이 필요합니다.")
                if not on:
                    if self.torque_released:
                        return dict(ok=True, status="이미 힘 빠짐", torque_released=True, torque_state=self.torque_state,
                                    reason=self.reason, result=self.last_hold, hold_released=None)
                    # stop(release=True) 와 같은 정지 상태 변화. 토크 쓰기만 write_torque 로 간격을 두고 보낸다.
                    self.stop_event.set()
                    if self.simulated_segment is not None:
                        self.read_angles()
                        self.simulated_segment = None
                    self.auto = self.active_attempt = False
                    self.read_only = True
                    self.reason = TORQUE_OFF_REASON
                    if self.driver is not None:
                        self.write_torque(False, TORQUE_REPEAT)
                    hold_released = None
                    if self.watch is not None or self.held_deg is not None:
                        hold_released = dict(held_deg=self.held_deg, hold_watch=self.watch)
                        self.watch = None
                        self.held_deg = None
                        self.hold_extra = HOLD_EXTRA_DEFAULT
                    self.slip = None
                    self.torque_released = True
                    self.torque_state = "off"
                    self.torque_on_pose = None
                    self.last_hold = "토크 해제 요청"
                    return dict(ok=True, status="힘 빠짐", auto_mode=False, torque_released=self.torque_released,
                                torque_state=self.torque_state, reason=self.reason, result=self.last_hold,
                                hold_released=hold_released)
                if not self.torque_released:
                    raise ValueError("힘이 빠진 상태가 아닙니다.")
                self.torque_cancel.clear()
                first, _ = self.read_torque_pose()
                if self.driver is not None and self.torque_cancel.wait(TORQUE_GAP_S):
                    raise TorquePoseError("정지 요청으로 힘을 넣지 않습니다.")
                q, raw = self.read_torque_pose()
                if any(abs(a - b) > TORQUE_RECOVER_DRIFT_DEG for a, b in zip(q, first)):
                    raise TorquePoseError("관절이 움직이고 있어 힘을 넣지 않습니다.")
                recovery_needed = not self.in_command_limits(q)
                on_started = False
                try:
                    for _ in range(TORQUE_REPEAT):   # (2) 지금 raw 자세를 목표로 먼저
                        if self.driver is not None and self.torque_cancel.wait(TORQUE_GAP_S):
                            raise TorquePoseError("정지 요청으로 힘을 넣지 않습니다.")
                        if time.monotonic() - self.last_read_at > TORQUE_SCAN_MAX_S:
                            raise TorquePoseError("관절 판독이 오래되어 힘을 넣지 않습니다.")
                        self.write_torque_pose(q, raw, TORQUE_ON_HOLD_MS)
                    if self.driver is not None:
                        for _ in range(TORQUE_REPEAT):   # (3) 토크 켬
                            if self.torque_cancel.wait(TORQUE_GAP_S):
                                if not on_started:
                                    raise TorquePoseError("정지 요청으로 힘을 넣지 않습니다.")
                                break
                            if not on_started and time.monotonic() - self.last_read_at > TORQUE_SCAN_MAX_S:
                                raise TorquePoseError("관절 판독이 오래되어 힘을 넣지 않습니다.")
                            self.write_torque(True, 1, wait_gap=False)
                            on_started = True
                except BusWriteError:
                    self.torque_state = "unknown"
                    self.reason = "I2C 쓰기 실패: 힘 넣기 여부 미확인"
                    self.last_hold = "힘 넣기 여부 미확인"
                    raise
                self.torque_released = False
                self.torque_state = "on"
                self.torque_on_pose = list(q)
                self.reason = TORQUE_ON_REASON
                self.last_hold = "힘 넣음 · 실측 자세 유지 요청"
            if self.driver is not None:   # (4) 확인 읽기. io_lock 은 풀고 기다린다(명령 잠금은 쥔 채)
                self.torque_cancel.wait(TORQUE_ON_CHECK_S)
            with self.io_lock:
                drift, warning = None, None
                after = after_raw = None
                if self.torque_cancel.is_set():
                    return dict(ok=False, status="힘 넣기 확인 중 정지 요청", torque_released=self.torque_released,
                                torque_state=self.torque_state, resume_needed=False, reason="정지 요청이 들어와 재개하지 않습니다.")
                try:
                    after, after_raw = self.read_torque_pose()
                except TorquePoseError as exc:
                    warning = "힘 넣은 뒤 확인 읽기 실패: %s" % exc
                else:
                    diffs = [a - b for a, b in zip(after, q)]
                    drift = round(max(abs(d) for d in diffs), 2)
                    drift_limit = TORQUE_RECOVER_DRIFT_DEG if recovery_needed else TORQUE_ON_DRIFT_MAX_DEG
                    moved = ["J%d %+.1f°" % (i + 1, d) for i, d in enumerate(diffs) if abs(d) > drift_limit]
                    if moved:
                        warning = "힘 넣은 뒤 %g초 사이 %g° 넘게 움직임: %s" % (TORQUE_ON_CHECK_S, drift_limit, ", ".join(moved))
                    elif not recovery_needed and not self.in_command_limits(after):
                        warning = "힘을 넣은 뒤 관절이 명령 한계를 벗어났습니다."
                if warning is None:
                    return dict(ok=True, status="힘 넣음", torque_released=self.torque_released,
                                torque_state=self.torque_state, resume_needed=True, recovery_needed=recovery_needed,
                                hold_deg=q, after_deg=after, drift_max_deg=drift, drift_limit_deg=drift_limit,
                                check_after_s=TORQUE_ON_CHECK_S, reason=self.reason, result=self.last_hold)
                self.torque_state = "unknown"
                self.reason = TORQUE_DRIFT_REASON
                if after_raw is not None:
                    try:
                        self.write_torque_pose(after, after_raw, 1)
                    except BusWriteError:
                        self.last_hold = "유지 명령 불가 · 현장 즉시 확인"
                        raise
                    self.last_hold = "움직인 자리 유지 요청"
                else:
                    self.last_hold = "유지 명령 불가 · 현장 즉시 확인"
                return dict(ok=False, status="힘 넣음 · 움직임 감지", torque_released=self.torque_released,
                            torque_state=self.torque_state, resume_needed=False, hold_deg=q, after_deg=after,
                            drift_max_deg=drift, drift_limit_deg=(TORQUE_RECOVER_DRIFT_DEG if recovery_needed else TORQUE_ON_DRIFT_MAX_DEG),
                            check_after_s=TORQUE_ON_CHECK_S,
                            warning=warning, reason="%s. 팔을 받친 채 힘 빼기 → 힘 넣기를 다시 하세요." % warning,
                            stop_reason=self.reason, result=self.last_hold)

    def write_torque(self, on, times, *, wait_gap=True):
        """토크 레지스터(0x1A)를 times 번, 매번 TORQUE_GAP_S 띄워 보낸다. io_lock 안에서 불러 그사이 읽기가 끼지 않게 한다.
        실패하면 적용 여부를 모르므로 torque_state 를 unknown 으로 둔다(드라이버 fault 잠금도 걸린다)."""
        for _ in range(times):
            if wait_gap:
                time.sleep(TORQUE_GAP_S)
            try:
                if on:
                    self.driver.torque_on()
                else:
                    self.driver.torque_off()
            except BusWriteError:
                self.torque_state = "unknown"
                self.reason = "I2C 쓰기 실패: 토크 적용 여부 미확인"
                self.last_hold = "힘 넣기 여부 미확인" if on else "토크 해제 여부 미확인"
                raise
            finally:
                trace = self.driver.last_write
                if trace is not None:
                    self.bus_trace.append(trace._asdict())
                    self.bus_trace = self.bus_trace[-32:]

    def path(self, body):
        """여러 경유점 이동. 실기에서는 실측 확인을 통과한 경우에만 다음 점을 전송한다."""
        if self.read_only or self.stop_event.is_set():
            raise ValueError("읽기 전용 또는 정지 상태입니다.")
        if self.auto or self.once is not None:
            raise ValueError("경로 이동은 감독 모드에서만 됩니다.")
        if self.held_deg is not None:
            raise ValueError("쥔 물체가 있으면 경로 이동을 하지 않습니다(/joints 를 쓰세요).")
        wps, mss = body.get("waypoints"), body.get("ms")
        if not isinstance(wps, list) or not isinstance(mss, list) or not 1 <= len(wps) <= 80 or len(wps) != len(mss):
            raise ValueError("waypoints 와 ms 는 같은 길이(1~80)의 목록이어야 합니다.")
        for q, ms in zip(wps, mss):
            if not isinstance(q, list) or len(q) != 6 or not all(valid_angle(v, b) for v, b in zip(q, LIMITS)):
                raise ValueError("경로점 관절 개수 또는 각도가 한계 밖입니다.")
            if type(ms) is not int or not 60 <= ms <= 30000:
                raise ValueError("구간 시간은 60~30000 ms 정수여야 합니다.")
        floor = max(0.5, float(body["floor_cm"])) if body.get("floor_cm") is not None else 1.5
        ignore = set(body.get("ignore_objects") or [])
        with self.motion_slot():
            since = time.monotonic()
            if self.read_only or self.stop_event.is_set() or self.held_deg is not None or self.watch is not None:
                raise ValueError("정지 또는 쥠 감시 중에는 경로 이동을 하지 않습니다.")
            start = self.fresh_angles() if self.driver else self.state()["actual_deg"]
            if any(v is None for v in start):
                raise ValueError("시작 자세를 읽지 못해 이동을 거부합니다.")
            if self.driver and start[1] > 160 and start[2] < 0 and mss[0] < 3000:
                raise ValueError("접힌 대기 자세의 첫 이동은 3000 ms 이상이어야 합니다.")
            with self.io_lock:
                scene = self.scene if not ignore or self.scene is None else [o for o in self.scene if o["name"] not in ignore]
                version = self.scene_version
            prev = start
            for k, (q, ms) in enumerate(zip(wps, mss), 1):
                step = max(abs(a - b) for a, b in zip(prev, q))
                try:
                    R.check_motion(prev, q, ms, scene, floor, samples=min(201, max(11, int(step / 0.8) + 1)))
                except ValueError as exc:
                    raise ValueError("경로 구간 %d/%d 거부: %s" % (k, len(wps), exc)) from exc
                prev = q
            with self.io_lock:
                self.settle_samples = []
                self.bus_trace = []
                self.stream_info = None
                self.last_command = dict(start_deg=start, target_deg=wps[-1], ms=sum(mss), sent_mono=since,
                                         correction=0, applied_deg=wps[-1], applied_axes=[1, 2, 3, 4, 5, 6],
                                         path_points=len(wps))
            actual = start
            for k, (q, ms) in enumerate(zip(wps, mss), 1):
                with self.io_lock:
                    why = self.motion_blocked(since, version)
                    if why or self.held_deg is not None or self.watch is not None:
                        return self.arrival(False, "중단", wps[-1], actual, why or "쥠 감시 시작")
                    scene = self.scene if not ignore or self.scene is None else [o for o in self.scene if o["name"] not in ignore]
                    try:
                        step = max(abs(a - b) for a, b in zip(actual, q))
                        R.check_motion(actual, q, ms, scene, floor, samples=min(201, max(11, int(step / 0.8) + 1)))
                    except ValueError as exc:
                        return self.arrival(False, "중단", wps[-1], actual, f"경로 {k} 재검사 실패: {exc}")
                    self.transmit(q, ms, list(range(6)))
                actual, why = self.verified_pose(ms, since) if self.driver else (list(self.angles), None)
                if why == "slip":
                    return self.halt_for_slip(wps[-1])
                if why or self.stop_event.is_set() or any(abs(a - b) > 3.0 for a, b in zip(actual, q)):
                    return self.arrival(False, "중단", wps[-1], actual or [None] * 6, f"경로 {k} 도착 확인 실패")
            return dict(self.arrival(True, "도착", wps[-1], actual, None),
                        path_points=len(wps), path_ms=sum(mss))

    def arrival(self, ok, status, goal, actual, reason):
        with self.io_lock:
            out = dict(ok=ok,status=status,reason=reason,target_deg=goal,actual_deg=actual,
                        read_only=self.read_only,dry_run=self.driver is None,
                        residual_deg=[None if v is None else round(g-v,3) for g,v in zip(goal,actual)],
                        correction_count=self.last_command.get("correction",0) if self.last_command else 0,
                        tries=len(self.settle_samples),settle_samples=self.settle_samples.copy(),
                        bus_trace=self.bus_trace.copy(),recovery=list(getattr(self,"recovery",[])))
            if SPEED["motion_read_quiet"] and getattr(self, "quiet_log", None) is not None:
                out["quiet_reads"] = dict(self.quiet_log)   # 이동 중 읽기 끔 시험: 마지막 조용한 구간
            if getattr(self, "stream_info", None) is not None:   # /stream: 경유점 통과 기록(몇 번째까지·어떻게)
                out["stream"] = dict(self.stream_info, passed=list(self.stream_info["passed"]))
            return out



class Handler(BaseHTTPRequestHandler):
    def reply(self, code, value):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/state":
            return self.reply(404, {"reason": "없는 경로입니다."})
        self.reply(200, self.server.servos.state())

    def do_POST(self):
        if self.path not in (
            "/stop",
            "/scene",
            "/attempt/start",
            "/attempt/end",
            "/session/end",
            "/gripper",
            "/joints",
            "/diagnostic/j2",
            "/hold",
            "/fold",
            "/resume",
            "/recover_torque",
            "/path",
            "/stream",
            "/speed_config",
            "/torque",
        ):
            return self.reply(404, {"reason": "없는 경로입니다."})
        try:
            if self.headers.get("Origin") or self.headers.get_content_type() != "application/json":
                raise ValueError("로봇 클라이언트의 JSON만 받습니다.")
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= (16384 if self.path in ("/path", "/stream") else 4096):
                raise ValueError("요청 크기를 확인하세요.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("JSON 객체가 필요합니다.")
            if self.path == "/stop":
                release = body.get("torque_off", False)
                if type(release) is not bool:
                    raise ValueError("torque_off는 참/거짓이어야 합니다.")
                result = self.server.servos.stop(release=release)
            elif self.path == "/hold":
                result = self.server.servos.set_hold(body)
            elif self.path == "/speed_config":
                result = self.server.servos.speed_override(body)
            elif self.path == "/diagnostic/j2":
                result = self.server.servos.diagnostic_j2(body)
            elif self.path == "/fold":
                result = self.server.servos.fold(body)
            elif self.path == "/resume":
                result = self.server.servos.resume(body)
            elif self.path == "/recover_torque":
                result = self.server.servos.recover_torque(body)
            elif self.path == "/torque":
                result = self.server.servos.torque(body)
            elif self.path == "/path":
                if self.server.servos.read_only:
                    return self.reply(403, dict(ok=False, reason="읽기 전용 서버입니다."))
                result = self.server.servos.path(body)
            elif self.path in ("/joints", "/gripper"):
                if self.server.servos.read_only:
                    return self.reply(403, dict(ok=False, reason="읽기 전용 서버입니다."))
                result = self.server.servos.move(self.path, body)
            elif self.path == "/stream":
                if self.server.servos.read_only:
                    return self.reply(403, dict(ok=False, reason="읽기 전용 서버입니다."))
                result = self.server.servos.stream(body)
            else:
                result = self.server.servos.session_action(self.path, body)
            # /torque ok=false: 힘 넣은 뒤 움직임·확인 읽기 실패(torque_state unknown). 2026-12-10
            code = 409 if self.path in ("/gripper", "/torque", "/recover_torque") and result.get("ok") is False else 200
            self.reply(code, result)
        except MotionBusy as exc:
            self.reply(409, dict(ok=False, status="모터 사용 중", reason=str(exc)))
        except (ValueError, KeyError, TypeError) as exc:
            self.reply(400, dict(ok=False, reason=str(exc)))
        except BusWriteError as exc:
            fault = dict(ok=False, status="I2C 쓰기 실패", reason=str(exc), register=exc.register, errno=exc.errno,
                         applied="미확인", bus_trace=self.server.servos.bus_trace.copy())
            print(json.dumps(dict(event="motor.i2c_write_failed", path=self.path, **fault), ensure_ascii=False), flush=True)
            self.reply(503, fault)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hardware", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    ap.add_argument("--read-only", action="store_true", help="서보 이동 경로를 차단하고 실제 상태만 제공")
    ap.add_argument("--once", type=float, nargs=13, metavar="N", help="1회 전송. 시작 6각·목표 6각·시간(ms)")
    ap.add_argument("--auto-intent", help="현장 운영자의 세션별 명시적 시작 문구")
    ap.add_argument("--b4-evidence", type=json.loads, help="B4 실제 성공 측정 기록")
    ap.add_argument("--settle-once",action="store_true",help="승인된 1회 본 이동에 최대 3회 도착 보정 포함")
    ap.add_argument("--supervised", action="store_true",
                    help="사람 입회 감독 모드(2026-11-18 이교원 위임): 여러 번 이동 허용. 안전 검사·도착 보정·정지는 그대로")
    ap.add_argument("--diagnostic-j2", action="store_true", help="J2 단축 실기 진단, 정지 상태로 시작")
    ap.add_argument("--scene-json", type=json.loads, help="승인한 작업대 원기둥 목록(cm)")
    ap.add_argument("--contact", type=float, help="모의 전용: 집게를 닫으면 이 각도에서 물체에 막힌다(쥠 흉내)")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5560)
    args = ap.parse_args()
    if args.diagnostic_j2 and (not args.hardware or not args.supervised or args.once or args.auto_intent):
        ap.error("J2 진단은 실기 감독 모드에서만 지원합니다.")
    once = None
    if args.once:
        if args.read_only or not args.once[-1].is_integer() or not 1 <= args.once[-1] <= 30000:
            ap.error("1회 승인 옵션과 시간을 확인하세요.")
        once = (args.once[:6], args.once[6:12], int(args.once[-1]))
    install_path_check(SPEED["fast_path_check"])
    print(json.dumps(dict(event="speed_config", path_check="fast" if SPEED["fast_path_check"] else "full", **SPEED),
                     ensure_ascii=False), flush=True)
    with ThreadingHTTPServer((args.bind, args.port), Handler) as server:
        server.servos = Servos(
            hardware=args.hardware,
            read_only=args.read_only or (args.hardware and once is None and not args.supervised),
            once=once,
            objects=args.scene_json,
            simulate_delay=args.dry_run, settle_once=args.settle_once,
            contact=args.contact if args.dry_run else None,
        )
        server.servos.supervised = bool(args.supervised or args.dry_run)   # /resume 허용 여부
        if args.diagnostic_j2:
            server.servos.diagnostic_j2_enabled = True
            server.servos.stop_event.set()
            server.servos.read_only = True
            server.servos.reason = "J2 진단 교체 전 자세 확인 대기"
        if args.auto_intent:
            proof = args.b4_evidence or {}
            if (
                args.auto_intent != "자동 모드 시작"
                or args.once
                or args.read_only
                or not args.scene_json
                or proof.get("stage") != "B4"
                or proof.get("dry_run") is not False
                or proof.get("success") is not True
                or not all(
                    proof.get(k)
                    for k in ("grasp_feedback", "lift_feedback", "release_feedback", "observation_after")
                )
            ):
                ap.error("B4 실기 성공 증거와 새 세션 시작 승인이 필요합니다.")
            key = server.servos.start_authorized_session()
            print(json.dumps({"session": key}), flush=True)
        threading.Thread(target=server.servos.watchdog, daemon=True).start()
        if args.hardware:
            threading.Thread(target=server.servos.reader_loop, daemon=True).start()
        server.serve_forever()

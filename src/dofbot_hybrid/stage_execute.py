"""단계 4: 실행. 계획(`PickPlan`) 1개를 팔 명령으로 보내고, 단계별 검사와 이동 실패 복구를 맡는다.

구성:
  - `_StepRunner`: 명령 1개 전송 → 실패 분류(`move_faults`) → (나) 경로 거부 복구 → 다음 시작점 갱신. 모든 명령이 여기를 거친다.
  - `PickExecutor`: `OracleOrchestrator`의 물체 1개 실행부(믹스인). `execute`가 녹화 시작 → 경로 선택 → 중단 처리 → 성공 판정 → 녹화 마무리.
      순차 경로 `_execute_sequential`(SimulatedArm·사전 재배치)
      고속 경로 `_execute_fast_hw`(실기 /stream·/gripper) = phase별 하위 함수
          `_fast_approach`(손목 재확인) → `_fast_grasp`(j6 무반응 → `_fast_is_empty_close` 빈손 판정 → `_try_regrasp`)
          → `_fast_lift`(시험 리프트) → `_fast_carry`(운반 확인) → `_fast_drop` → `_fast_retreat`
  - 빈손 닫힘(두 경로 공통): 제자리 재파지(`_try_regrasp`, config regrasp) 1회 → 그래도 빈손이거나 재파지 계획이 없으면
    들어 올린 뒤 열고 대기 자세(failure_mode=empty_close). 재파지 이동은 모두 grasp phase 안이다.
  - 이동 실패 처리 원칙(`move_faults`): (가) 연성 도착·(다) 집게 접촉은 경고 후 실측에서 계속, (나) 경로 거부는 들어 올린 뒤
    재시도, 모르는 실패는 1회만 재시도, 복구 불가·놓침은 그 물체만 포기(`_abandon_or_stop`: 들어 올린 뒤 열고 대기 자세),
    (라) 치명만 판 중단. /stream 연쇄가 거부되면 한 점씩 /joints로 잇고, 그 대체 경로의 실패만 분류한다.
로그 이름은 분리 전과 같은 `dofbot_hybrid.orchestrator`를 쓴다(로그 설정·시험 호환).
실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import inspect
import logging
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Callable, List, Optional, Sequence, Tuple

from .arm_ports import ArmPort, FramePort, MoveAck, _valid_state
from .collector import EpisodeRecorder
from .grasp_policies import EmptyGraspDetectionPolicy
from .config import get_arm_profile
from .move_faults import (
    FATAL,
    MAX_STEP_RECOVERIES,
    MAX_UNKNOWN_RECOVERIES,
    OBJECT_ABORT,
    OK,
    PATH_REJECT,
    RETRYABLE_KINDS,
    SOFT_ARRIVAL,
    UNKNOWN,
    MoveFault,
    recovery_lift_pose,
)
from .orch_settings import (
    COARSE_MOVE_TOL_DEG,
    COMP_CLOSE_ARM_DELTA_MIN_DEG,
    COMPRESSIBLE_MATERIALS,
    EMPTY_CLOSE_MIN_CMD_DEG,
    EMPTY_CLOSE_TOL_DEG,
    FINE_MOVE_TOL_DEG,
    GRASP_HIGH_LOAD_THRESH,
    HIGH_LOAD_MOVE_TOL_DEG,
    J6_HOLD_EXTRA_DEG,
    J6_SETTLE_REREAD_WAIT_S,
    J6_STALL_DELTA_DEG,
    OrchestratorSettings,
    Servo,
)
from .pipeline.catalog import ARRIVAL, CARRY, DEADLINE, RECOVERY, REGRASP, WRIST, Policy
from .pipeline.decision_log import NullSink, RoundDecisionLog
from .pipeline.stages import PIPELINE
from .recording import RecordStats, _PhaseTicker, rec_finish, rec_start
from .safety import Obstacle, check_pose, check_segment
from .stage_plan import MoveStep, PickPlan, PlanError, move_ms, plan_regrasp
from .stage_select import object_obstacle

LOG = logging.getLogger("dofbot_hybrid.orchestrator")  # 분리 전 모듈 이름 유지

# 검사 실패로 그 자리에서 실행을 끝낼 때의 결과: (motion_ok, reason). None이면 다음 phase로 계속.
_Stop = Optional[Tuple[bool, str]]

# 빈손 판정을 하는 단단한 몸통 파지 프리미티브(림 핀치·바닥 끝 감싸기·재배치는 제외)
_EMPTY_CHECK_PRIMITIVES: Tuple[str, ...] = ("center_enclose", "taper_body_enclose", "inverted_body_enclose")

# 복귀 직전 마지막 명령 phase가 이 중 하나면 대상 물체가 아직 원래 자리(바닥·손가락 사이)에 있을 수 있다고 본다
# (운반·놓기·후퇴 중 포기면 물체 위치를 모르므로 장애물에 넣지 않는다).
_TARGET_MAY_REMAIN_PHASES: Tuple[str, ...] = ("approach", "grasp", "lift")


def _empty_check_applies(plan: PickPlan) -> bool:
    """빈손 판정 대상: 단단한 몸통 파지이고 압축성 재질이 아니며 닫기 목표가 EMPTY_CLOSE_MIN_CMD_DEG 이상.

    강체 종이팩(`paper_pack`)은 재질이 'paper'여도 압축성 예외에서 빼고 측면 파지도 포함한다(D3,
    `grasp_policies.EmptyGraspDetectionPolicy`): 허공에서 닫히면 운반하지 않고 즉시 재파지/실패로 전환한다.
    """
    return EmptyGraspDetectionPolicy.applies(
        plan, compressible_materials=COMPRESSIBLE_MATERIALS, min_cmd_deg=EMPTY_CLOSE_MIN_CMD_DEG
    )


def _is_j6_stall(plan: PickPlan, actual_j6: float) -> bool:
    """닫기 명령 뒤 J6이 열림각+J6_STALL_DELTA_DEG 안이면 집게 닫힘 무반응(닫기 폭이 열림+10° 넘는 계획만)."""
    return plan.close_deg > plan.open_deg + 10.0 and actual_j6 <= plan.open_deg + J6_STALL_DELTA_DEG


def _grasp_tol(plan: PickPlan) -> float:
    """집기 하강·닫기 도착 허용 잔차: 집기 자세 어깨 부하가 높으면 넓게(서버 정착 잔차), 아니면 정밀."""
    return HIGH_LOAD_MOVE_TOL_DEG if float(plan.grasp.shoulder_load) >= GRASP_HIGH_LOAD_THRESH else FINE_MOVE_TOL_DEG


def _arm_takes_move_kw(arm: Any) -> bool:
    """팔 `move`가 tol_deg·max_corrections 키워드를 받는지 서명으로 미리 판단한다(호출 뒤 TypeError로 다시 보내지 않기 위해)."""
    try:
        inspect.signature(arm.move).bind((0.0,) * 6, 0, tol_deg=0.0, max_corrections=0)
    except (TypeError, ValueError):
        return False
    return True


@dataclass
class PickResult:
    material: str
    track_id: int
    motion_ok: bool
    success: bool  # 모든 명령 완료(+선택 success_fn). 실제 파지 성공은 별도 확인 필요(미확인)
    reason: str
    moves_done: int
    moves_total: int
    commands: List[Tuple[str, Servo, int]] = field(default_factory=list)  # (label, servo, ms)
    record: RecordStats = field(default_factory=RecordStats)
    plan: Optional[PickPlan] = None
    failure_mode: str = ""  # j6_stall | empty_close | cup_pushed | flange_hit | wrist_abort | repositioned | step_abort
    fatal: bool = False  # (라) 치명 실패 → 판 중단
    abandoned: bool = False  # 단계 복구 실패·놓침으로 이 물체만 포기(안전 복귀 뒤 다음 물체, 나중에 1회 재시도)
    warnings: List[str] = field(default_factory=list)  # (가) 연성 도착·(다) 집게 접촉·(나) 복구 경고
    profile: str = ""  # 실행한 계획의 관절 프로필(프로필 폴백이면 폴백 프로필)
    regrasps: int = 0  # 빈손 닫힘 뒤 실행한 제자리 재파지 수


RELEASE_WIGGLE_DEG = 35.0  # 놓기 뒤 컵 걸림 시 손목(J5) 흔들기 폭(°). 실측 전 추정값


class PickAbort(RuntimeError):
    """물체 1개 실행 중단 신호. fatal=True면 판 중단(라), 아니면 그 물체만 포기."""

    def __init__(self, reason: str, *, fatal: bool):
        super().__init__(reason)
        self.reason = reason
        self.fatal = bool(fatal)


class _StepRunner:
    """물체 1개 실행 중 명령 전송·실패 분류·단계 복구를 맡는다(`OracleOrchestrator.execute` 전용).

    모든 명령은 `_send`를 거친다(분류 규칙은 `move_faults`):
      - OK: 다음 시작점 = 목표. (가) 연성 도착·(다) 집게 접촉: 경고를 남기고 다음 시작점 = 서버가 알려 준 실측.
        연성 도착의 실측은 `check_pose(observed=True)`로 다시 보고, 걸리면 (나)로 다룬다.
      - (나) 경로 거부: 실측을 다시 읽고 J2만 살짝 들어 올린 뒤 같은 단계를 재시도(MAX_STEP_RECOVERIES회).
        모르는 실패(UNKNOWN)는 같은 복구를 MAX_UNKNOWN_RECOVERIES회만 한다.
        여는 단계(놓기)는 들어 올린 자리에서 연다. 그래도 안 되면 PickAbort(물체 포기).
      - (라) 치명·놓침: PickAbort.
    `prev`는 다음 명령의 시작 자세이며 속도 규칙(ms) 계산에 쓴다. 각 명령의 경로 안전은 서버가 실측 시작점에서 다시 검사한다.
    """

    def __init__(
        self,
        orch: "PickExecutor",
        plan: PickPlan,
        res: PickResult,
        ticker: Optional[_PhaseTicker],
        start: Sequence[float],
        round_deadline: Optional[float] = None,
    ):
        self.orch, self.arm, self.settings = orch, orch.arm, orch.settings
        self._decisions = orch.decision_log.active()
        self.plan, self.res, self.ticker = plan, res, ticker
        self.prev: Servo = tuple(float(v) for v in start)
        self.park: Servo = tuple(plan.steps[-1].servo_deg)
        self.retreating = False
        self.last_phase = ""  # 마지막으로 보낸 명령의 phase(safe_retreat가 대상 물체 잔류 가능성·위 대기 후보 사용을 정한다)
        self.regrasps = 0  # 이 물체에서 실행한 재파지 수
        self.t0 = float(orch.clock())  # 이 물체 실행 시작 시각(재파지 시간 예산)
        self.round_deadline: Optional[float] = (
            round_deadline if round_deadline is not None else getattr(orch, "_round_deadline", None)
        )
        self.profile = plan.profile or self.settings.profile  # 계획 프로필(폴백이면 폴백 프로필)로 실측 검사·복구 한계를 본다
        self._limits = get_arm_profile(self.profile)["limits"]
        self._move_kw_ok = _arm_takes_move_kw(self.arm)

    # --- 단계 동작 ----------------------------------------------------------
    def joints(self, step: MoveStep, goal: Sequence[float], *, tol: Optional[float] = None,
               max_corrections: int = 3) -> MoveAck:
        """관절 이동 1개. tol을 주면 서버 도착 허용 잔차·보정 횟수를 함께 보낸다(지원 안 하는 팔은 무시)."""
        if tol is None:
            return self._send(step, tuple(goal), lambda g, ms: self.arm.move(g, ms))
        return self._send(step, tuple(goal), lambda g, ms: self._move_kw(g, ms, tol, max_corrections))

    def gripper(self, step: MoveStep, goal: Sequence[float], *, tol: float) -> float:
        """집게 닫기/열기. 팔(J1~J5) 보상 이동이 있으면 6축 /joints(close_comp: 닫히며 TCP +2.12cm 뻗음을 J2~J4가 상쇄),
        없으면 /gripper(치명 아닌 실패면 /joints로 한 번 더). 집게 API가 없는 팔은 /joints. 실측 J6을 돌려준다."""
        has_gripper = bool(getattr(self.arm, "supports_stream_and_gripper", False))

        def send(g: Servo, ms: int) -> MoveAck:
            arm_delta = max(abs(float(a) - float(b)) for a, b in zip(self.prev[:5], g[:5]))
            if not has_gripper or arm_delta > COMP_CLOSE_ARM_DELTA_MIN_DEG:
                return self._move_kw(g, ms, tol, 3)
            ack = self.arm.move_gripper(g[5], ms)  # type: ignore[attr-defined]
            if not ack.ok:
                f = ack.fault()
                # 서버 /gripper가 start[:5] 미세 이탈(-0.3° 등)로 한계 밖을 냈더라도 계획 목표 g가 허용 한계 안이면 /joints로 1회 폴백한다.
                goal_in_limits = all(lo <= float(a) <= hi for a, (lo, hi) in zip(g, self._limits))
                if f.kind == OBJECT_ABORT and "한계 밖" in f.detail and goal_in_limits:
                    ack = self._move_kw(g, ms, tol, 2)
                # 치명·물체 포기·집게 열림 실패('집게 부정확 도착')는 즉시 /joints 재전송 대신 _recover로 보낸다
                elif f.kind not in (FATAL, OBJECT_ABORT) and f.server_status != "집게 부정확 도착":
                    ack = self._move_kw(g, ms, tol, 2)
            return ack

        self._send(step, tuple(goal), send, track_actual=True)
        return float(self.prev[5])

    def chain(self, items: Sequence[Tuple[MoveStep, Sequence[float], float]]) -> None:
        """같은 phase 연쇄를 `/stream` 한 요청으로. 스트림 거부(경로 거부·경유 중단·모르는 실패)는 분류로 판을 끝내지 않고
        한 점씩 /joints(단계 복구 포함)로 넘기며, 그 대체 경로의 실패만 `_send`가 분류한다.
        치명(서버 불통·잠김·충돌 의심)·놓침·명령 한계 밖은 대체 경로도 같은 결과이므로 그대로 중단한다."""
        self._guard_stop()
        wps: List[Servo] = []
        ms_list: List[int] = []
        cur = self.prev
        for _, g, _ in items:
            ms_list.append(move_ms(cur, g, self.settings))
            wps.append(tuple(g))
            cur = tuple(g)
        last_step, last_g, last_tol = items[-1]
        self.last_phase = items[0][0].phase
        if self._decisions is not None:
            self._decisions.phase(self.last_phase)
        if self.ticker is not None:
            self.ticker.set_target(items[0][0].phase, last_g)
        try:
            ack = self.arm.move_stream(wps, ms_list, tol_deg=float(last_tol), max_corrections=2, retry=False)  # type: ignore[attr-defined]
        except Exception as exc:
            ack = MoveAck.from_exception(exc)
        fault = ack.fault()
        if fault.kind == OK:
            for (stp, g, _), dur in zip(items, ms_list):
                self.res.commands.append((stp.label, tuple(g), dur))
            self.res.moves_done += len(items)
            self.prev = tuple(last_g)
            return
        if not fault.proceed and fault.kind not in RETRYABLE_KINDS:
            raise PickAbort(f"'{last_step.label}'({last_step.phase}) 연쇄 이동 실패: {fault.detail}", fatal=fault.fatal)
        start_idx = 0
        if fault.kind == SOFT_ARRIVAL:  # 경유 중단: 멈춘 실측에서 잇고 이미 지나온 경유점은 건너뛴다
            self._warn(last_step, fault)
            self.prev = fault.actual_deg or self._reread()
            while start_idx < len(items) - 1:
                _, wp_g, wp_tol = items[start_idx]
                if max(abs(float(a) - float(b)) for a, b in zip(self.prev, wp_g)) <= max(float(wp_tol), COARSE_MOVE_TOL_DEG):
                    start_idx += 1
                else:
                    break
        else:  # 경로 거부·모르는 스트림 거부 → 한 점씩 /joints
            self._warn(last_step, fault, note="/stream 거부 → /joints 한 점씩")
            if fault.kind == UNKNOWN:  # 팔이 움직였을 수 있으니 실측에서 시작
                self.prev = self._reread()
        for stp, g, tol in items[start_idx:]:
            self.joints(stp, g, tol=tol)

    def _clamp_limits(self, q: Sequence[float]) -> Servo:
        return tuple(min(float(hi), max(float(lo), float(v))) for v, (lo, hi) in zip(q, self._limits))

    def safe_retreat(self, j6_now: float, *, lift_first: bool = True) -> None:
        """빈손·무반응·포기 중단 복귀: 바닥에서 바로 열지 않고 먼저 들어 안전 높이를 확보한 뒤 집게를 열고 대기 자세로 간다.

        모든 구간을 `check_segment`(이웃 = `plan.neighbors`)로 본다.
          1) 상승: 집기 근처(approach·grasp)면 계획이 검사한 위 대기 자세(`plan.pregrasp`, 집게는 지금 J6)를 먼저,
             그다음 J2 상승 후보 3개. 구간 통과 후보가 없으면 끝점(`check_pose`)만 통과한 가장 작은 상승(경고).
          2) 열기 → 대기: `_retreat_route`(제자리 열기 → 대기 / 높이 올린 경유점). 통과 경로가 없으면 기존 동작
             (제자리 열기 → 대기 직행)으로 폴백하고 경고를 남긴다.
        대상 물체는 아직 원래 자리에 있을 수 있는 phase(`_TARGET_MAY_REMAIN_PHASES`)에서만 장애물로 넣는다(`_retreat_obstacles`)."""
        self.retreating = True
        origin_phase = self.last_phase
        target_obs = (
            object_obstacle(self.plan.target, self.settings) if origin_phase in _TARGET_MAY_REMAIN_PHASES else None
        )
        p = self.prev
        if lift_first and float(p[1]) < 120.0:
            j2_cands = (
                self._clamp_limits((p[0], min(145.0, p[1] + 25.0), max(10.0, p[2] + 5.0), max(10.0, p[3] - 12.0), p[4], j6_now)),
                self._clamp_limits((p[0], min(145.0, p[1] + 15.0), p[2], p[3], p[4], j6_now)),
                self._clamp_limits((p[0], min(145.0, p[1] + 8.0), p[2], p[3], p[4], j6_now)),
            )
            cands = j2_cands
            if origin_phase in ("approach", "grasp"):
                cands = (self._clamp_limits(tuple(self.plan.pregrasp.servo_deg[:5]) + (j6_now,)),) + j2_cands
            lift_goal = next(
                (c for c in cands
                 if check_segment(p, c, self._retreat_obstacles(p, target_obs), profile=self.profile).ok),
                None,
            )
            if lift_goal is None:
                lift_goal = next((c for c in reversed(j2_cands) if check_pose(c, profile=self.profile).ok), None)
                self._retreat_warn(
                    "복귀 상승 구간 검사 통과 후보 없음 → "
                    + ("끝점만 통과한 최소 상승(기존 동작)" if lift_goal is not None else "상승 생략")
                )
            if lift_goal is not None:
                self.joints(MoveStep("retreat", "안전 상승", lift_goal), lift_goal, tol=COARSE_MOVE_TOL_DEG)
        open_deg = float(self.plan.open_deg)
        route = self._retreat_route(self.prev, j6_now, open_deg, target_obs)
        if route is None:
            self._retreat_warn("열기→대기 구간 검사 통과 경로 없음 → 제자리 열기 후 대기 자세 직행(기존 동작)")
            route = (("집게 열기", ()), ("대기 자세", self.park))
        for label, goal in route:
            if label == "집게 열기":  # 실측 자리에서 집게만 연다(/gripper)
                open_goal = self._clamp_limits(tuple(self.prev[:5]) + (open_deg,))
                self.gripper(MoveStep("retreat", label, open_goal), open_goal, tol=COARSE_MOVE_TOL_DEG)
            else:
                self.joints(MoveStep("retreat", label, goal), goal, tol=COARSE_MOVE_TOL_DEG)

    def _retreat_obstacles(self, start: Sequence[float], target_obs: Optional[Obstacle]) -> Tuple[Obstacle, ...]:
        """복귀 구간 장애물: 이웃 + (대상이 남아 있을 수 있고 시작 자세가 대상 원기둥 밖이면) 대상.
        시작 자세가 대상을 감싼 채면 대상은 뺀다(계획기 '위 대기→집기'·'재파지 상승'과 같은 이유: 그 안에서 빠져나오는 구간)."""
        nbrs = tuple(self.plan.neighbors)
        if target_obs is None or not check_pose(start, (target_obs,), profile=self.profile, observed=True).ok:
            return nbrs
        return nbrs + (target_obs,)

    def _retreat_route(self, start: Servo, j6_now: float, open_deg: float,
                       target_obs: Optional[Obstacle]) -> Optional[Tuple[Tuple[str, Servo], ...]]:
        """열기→대기 경로 후보를 순서대로 `check_segment`로 보고 처음 통과한 것을 돌려준다(없으면 None).

        경유점은 지금 J1·J5에서 팔만 대기 자세 쪽으로 세운 자세(관절 한계 안으로 자름):
          - 접힘: J2·J3·J4 = 대기 자세 값, - J2만: J2 = 대기 자세 값.
        후보: (가) 제자리 열기 → 대기, (나) 제자리 열기 → 경유점 → 대기, (다) 닫힌 채 경유점 → 거기서 열기 → 대기."""
        park = self.park
        highs = (
            (start[0], park[1], park[2], park[3], start[4]),
            (start[0], park[1], start[2], start[3], start[4]),
        )
        open_here = self._clamp_limits(tuple(start[:5]) + (open_deg,))
        routes = [(("집게 열기", open_here), ("대기 자세", park))]
        routes += [(("집게 열기", open_here), ("안전 경유", self._clamp_limits(h + (open_deg,))), ("대기 자세", park))
                   for h in highs]
        routes += [(("안전 경유", self._clamp_limits(h + (j6_now,))), ("집게 열기", self._clamp_limits(h + (open_deg,))),
                    ("대기 자세", park)) for h in highs]
        for route in routes:
            a = start
            for _, b in route:
                if not check_segment(a, b, self._retreat_obstacles(a, target_obs), profile=self.profile).ok:
                    break
                a = b
            else:
                return tuple(route)
        return None

    def _retreat_warn(self, msg: str) -> None:
        text = f"경고[복귀 폴백]: {msg}(profile={self.profile})"
        self.res.warnings.append(text)
        self.orch._note(text)

    # --- 내부: 전송·분류·복구 ------------------------------------------------
    def _move_kw(self, g: Servo, ms: int, tol: float, max_corrections: int) -> MoveAck:
        """도착 허용 잔차를 받는 팔이면 함께 보내고, 아니면 목표·시간만 보낸다. 지원 여부는 서명으로 미리 정해 두므로
        팔에 명령이 나간 뒤의 예외(TypeError 포함)로 같은 이동을 다시 보내지 않는다(예외는 `_call`이 실패로 분류)."""
        if self._move_kw_ok:
            return self.arm.move(g, ms, tol_deg=float(tol), max_corrections=int(max_corrections))  # type: ignore[call-arg]
        return self.arm.move(g, ms)

    def _guard_stop(self) -> None:
        if self.orch.stop_event.is_set():
            raise PickAbort("외부 정지 요청", fatal=True)

    def _call(self, step: MoveStep, goal: Servo, send: Callable[[Servo, int], MoveAck]) -> MoveAck:
        self._guard_stop()
        ms = move_ms(self.prev, goal, self.settings)
        self.last_phase = step.phase
        if self._decisions is not None:
            self._decisions.phase(step.phase)
        if self.ticker is not None:
            self.ticker.set_target(step.phase, goal)
        self.res.commands.append((step.label, goal, ms))
        try:
            return send(goal, ms)
        except Exception as exc:
            return MoveAck.from_exception(exc)

    def _classify(self, ack: MoveAck) -> MoveFault:
        fault = ack.fault()
        if fault.kind == SOFT_ARRIVAL and fault.actual_deg is not None:
            rep = check_pose(fault.actual_deg, profile=self.profile, observed=True)
            if not rep.ok:
                return replace(fault, kind=PATH_REJECT, detail=f"{fault.detail} / 실측 자세 안전 검사 실패: {rep.reason}")
        return fault

    def _send(self, step: MoveStep, goal: Servo, send: Callable[[Servo, int], MoveAck], *,
              track_actual: bool = False) -> MoveAck:
        ack = self._call(step, goal, send)
        fault = self._classify(ack)
        if fault.kind in RETRYABLE_KINDS:
            if self._decisions is not None:
                self._decisions.failure(RECOVERY, fault.detail, f"{step.label} 복구 후 재시도")
            ack, fault, goal = self._recover(step, goal, send, fault)
        if not fault.proceed:
            raise PickAbort(f"'{step.label}'({step.phase}) 이동 실패: {fault.detail}", fatal=fault.fatal)
        if fault.kind != OK:
            self._warn(step, fault)
        self._commit(goal, ack, fault, track_actual=track_actual)
        if self._decisions is not None and (track_actual or step.phase in ("grasp", "drop")):
            raw = ack.raw or {}
            if isinstance(stopped := raw.get("stopped_deg"), (float, int)):
                self._decisions.j6(step.label, float(stopped), "stopped_deg")
            elif (actual := fault.actual_deg) is not None:
                self._decisions.j6(step.label, float(actual[5]), "actual_deg")
        self.res.moves_done += 1
        if step.settle and self.settings.settle_s > 0:
            self.orch.sleep(self.settings.settle_s)
        return ack

    def _recover(self, step: MoveStep, goal: Servo, send: Callable[[Servo, int], MoveAck],
                 fault: MoveFault) -> Tuple[MoveAck, MoveFault, Servo]:
        """(나) 실측 재판독 → J2 살짝 들기 → 같은 단계 재시도. 여는 단계는 들어 올린 자리에서 연다.
        상한: 경로 거부 MAX_STEP_RECOVERIES회, 모르는 실패(UNKNOWN) MAX_UNKNOWN_RECOVERIES회. 넘으면 물체 포기(OBJECT_ABORT)."""
        ack = MoveAck(False, fault.detail)
        limit = MAX_UNKNOWN_RECOVERIES if fault.kind == UNKNOWN else MAX_STEP_RECOVERIES
        what = "모르는 실패" if fault.kind == UNKNOWN else "경로 거부"
        orig_prev = self.prev
        arm_delta = max(abs(float(a) - float(b)) for a, b in zip(orig_prev[:5], goal[:5]))
        pure_open = (arm_delta <= COMP_CLOSE_ARM_DELTA_MIN_DEG) and (
            float(goal[5]) < float(orig_prev[5]) - J6_STALL_DELTA_DEG
        )
        for attempt in range(1, limit + 1):
            self._warn(step, fault, note=f"{what} 복구 {attempt}/{limit}")
            actual = self._reread()
            self.prev = actual
            lift = recovery_lift_pose(actual, attempt, self._limits)
            if max(abs(a - b) for a, b in zip(lift, actual)) > 1e-6:
                lift_step = MoveStep(step.phase, f"{step.label} 복구 상승", lift)
                ack = self._call(lift_step, lift, lambda g, ms: self._move_kw(g, ms, COARSE_MOVE_TOL_DEG, 2))
                fault = self._classify(ack)
                if fault.kind in RETRYABLE_KINDS:
                    continue
                if not fault.proceed:
                    return ack, fault, goal
                self._commit(lift, ack, fault, track_actual=False)
            retry_goal = (tuple(self.prev[:5]) + (float(goal[5]),)) if pure_open else goal
            ack = self._call(MoveStep(step.phase, f"{step.label} 재시도", retry_goal), retry_goal, send)
            fault = self._classify(ack)
            if fault.kind not in RETRYABLE_KINDS:
                return ack, fault, retry_goal
        if fault.server_status == "집게 부정확 도착" or pure_open:
            return ack, replace(fault, kind=FATAL, detail=f"집게 열림 복구 {limit}회 실패(물체 쥔 채일 수 있음): {fault.detail}"), goal
        return ack, replace(fault, kind=OBJECT_ABORT, detail=f"{what} 복구 {limit}회 실패: {fault.detail}"), goal

    def _commit(self, goal: Servo, ack: MoveAck, fault: MoveFault, *, track_actual: bool) -> None:
        """다음 시작점 갱신: 정상 도착이면 목표, 연성·집게 실패나 집게 단계(track_actual)면 응답 실측(+stopped_deg)."""
        raw = ack.raw or {}
        q = list(goal)
        if track_actual or fault.kind != OK:
            act = _valid_state(raw.get("actual_deg"))
            if act is None and fault.kind != OK:
                try:
                    act = _valid_state(self.arm.read_state())
                except Exception:
                    act = None  # 실측을 못 읽으면 목표를 시작점으로 둔다(다음 명령도 서버가 실측에서 다시 검사)
            if act is not None:
                q = list(act)
        if track_actual and raw.get("stopped_deg") is not None:
            q[5] = float(raw["stopped_deg"])
        self.prev = tuple(float(v) for v in q)

    def _reread(self) -> Servo:
        try:
            q = _valid_state(self.arm.read_state())
        except Exception:
            q = None
        if q is None:
            raise PickAbort("복구 전 실측 재판독 실패(서버 불통 의심)", fatal=True)
        return tuple(q)

    def _warn(self, step: MoveStep, fault: MoveFault, note: str = "") -> None:
        msg = f"경고[{fault.kind}{'·' + note if note else ''}] '{step.label}'({step.phase}): {fault.detail}"
        self.res.warnings.append(msg)
        self.orch._note(msg)


def _guarded_check(call: Callable[[], Tuple[bool, str]], warn_fmt: str, err_tag: str) -> Tuple[bool, str]:
    """고속 경로 검사 콜백 호출: 예외는 경고 로그만 남기고 통과(계속 진행, 사유 '<err_tag>:<예외>')로 본다."""
    try:
        ok, why = call()
    except Exception as exc:
        LOG.warning(warn_fmt, exc)
        ok, why = True, f"{err_tag}:{exc}"
    return ok, why


class PickExecutor:
    """`OracleOrchestrator`의 물체 1개 실행부(믹스인). 속성은 `OracleOrchestrator.__init__`이 채운다."""

    arm: ArmPort
    recorder: Optional[EpisodeRecorder]
    frames: Optional[FramePort]
    settings: OrchestratorSettings
    success_fn: Optional[Callable[[PickPlan], bool]]
    pre_insert_check_fn: Optional[Callable[[PickPlan, Tuple[Optional[bytes], Optional[bytes]]], Tuple[bool, str]]]
    test_lift_check_fn: Optional[Callable[[PickPlan, float, Tuple[Optional[bytes], Optional[bytes]]], Tuple[bool, str]]]
    carry_check_fn: Optional[Callable[[PickPlan, Tuple[float, ...], float], Tuple[bool, str]]]
    # 놓기 뒤 컵 걸림 확인(누운 컵 림 파지 전용): (계획, 현재 자세) → (놓였음, 사유). None이면 확인 안 함.
    release_check_fn: Optional[Callable[[PickPlan, Tuple[float, ...]], Tuple[bool, str]]] = None
    sleep: Callable[[float], None]
    clock: Callable[[], float]
    stop_event: threading.Event
    log: List[str]
    decision_log: RoundDecisionLog | NullSink = NullSink()

    def _note(self, msg: str) -> None:
        self.log.append(msg)
        LOG.info(msg)

    def _record_check(self, policy: Policy, ok: bool, reason: str, fallback: str) -> None:
        if (decisions := self.decision_log.active()) is not None:
            decisions.policy(policy, "통과" if ok else "거부", reason)
            if not ok:
                decisions.failure(policy, reason, fallback)

    # --- 녹화기 격리 호출(본문은 recording) -----------------------------------
    def _rec_start(self, plan: PickPlan, stats: RecordStats) -> bool:
        return rec_start(self.recorder, plan, stats)

    def _rec_finish(self, stats: RecordStats, ticker: Optional[_PhaseTicker], success: bool, note: str) -> None:
        rec_finish(self.recorder, stats, ticker, success, note)

    # --- 실행 -------------------------------------------------------------
    def execute(
        self,
        plan: PickPlan,
        start_state: Sequence[float],
        round_deadline: Optional[float] = None,
    ) -> PickResult:
        """물체 1개 실행. 녹화 시작 → 경로 선택 → 중단 처리 → 성공 판정 → 녹화 마무리(예상 밖 예외에도 반드시 마무리)."""
        res = PickResult(plan.target.material, plan.target.track_id, False, False, "", 0, len(plan.steps), plan=plan,
                         profile=plan.profile or self.settings.profile)
        stats = res.record
        ticker: Optional[_PhaseTicker] = None
        if self._rec_start(plan, stats):
            try:
                ticker = _PhaseTicker(self.recorder, self.arm, self.frames, self.settings, stats,  # type: ignore[arg-type]
                                      plan.steps[0].phase, start_state)
                ticker.start()
            except Exception as exc:
                stats.add_error("ticker", exc)
                stats.disabled_reason = "녹화 스레드 시작 실패"
                ticker = None
        use_fast_hw = (
            bool(getattr(self.arm, "supports_stream_and_gripper", False))
            and plan.strategy_primitive != "reposition"
        )
        try:
            run = _StepRunner(self, plan, res, ticker, start_state, round_deadline=round_deadline)
            try:
                if not use_fast_hw:
                    res.motion_ok, res.reason = self._execute_sequential(plan, run)
                else:
                    res.motion_ok, res.reason = self._execute_fast_hw(plan, run)
            except PickAbort as abort:
                self._abandon_or_stop(run, abort)
        except Exception as exc:  # 예상 밖 예외: 팔 상태를 모르므로 더 움직이지 않고 판 중단(라), 에피소드는 마무리
            LOG.exception("물체 실행 중 예상 밖 예외")
            res.motion_ok = False
            res.fatal = True
            res.reason = f"실행 중 예상 밖 예외: {type(exc).__name__}: {exc}"
        finally:
            if ticker is not None:
                ticker.stop()
                ticker.join(timeout=self.settings.record_join_timeout_s)
        done_plan = res.plan if res.plan is not None else plan  # 재파지면 실제로 쥔 계획
        if plan.strategy_primitive == "reposition":
            res.success = False
            if res.motion_ok and not res.failure_mode:
                res.failure_mode = "repositioned"
        elif res.failure_mode:
            res.success = False
        else:
            res.success = res.motion_ok
            if res.motion_ok and self.success_fn is not None:
                try:
                    res.success = PIPELINE.verification.run(self.success_fn, done_plan)
                except Exception as exc:
                    res.success = False
                    res.reason = f"성공 판정 예외: {exc}"
                if (decisions := self.decision_log.active()) is not None:
                    decisions.verified(res.success, res.reason, overwrite=False)
                    if not res.success:
                        decisions.failure(ARRIVAL, decisions.verification_reason(res.reason), "기존 판 재시도 정책")
        note = f"{res.reason} | 경고 {len(res.warnings)}건" if res.warnings else res.reason
        if res.profile != self.settings.profile:
            note += f" | 프로필 {res.profile}({plan.plan_note})"
        if res.regrasps:
            note += f" | 재파지 {res.regrasps}회({done_plan.regrasp_variant})"
        self._rec_finish(stats, ticker, res.success, note)
        return res

    def _abandon_or_stop(self, run: _StepRunner, abort: PickAbort) -> None:
        """PickAbort 처리: 치명이면 판 중단 표시만, 아니면 그 물체만 포기하고 안전 복귀(복귀 중 실패면 다시 복귀하지 않음)."""
        res = run.res
        res.motion_ok = False
        res.reason = abort.reason
        if abort.fatal:
            res.fatal = True
            return
        res.abandoned = True
        res.failure_mode = res.failure_mode or "step_abort"
        if run.retreating:
            return
        try:
            run.safe_retreat(float(run.prev[5]), lift_first=True)
            res.reason += " → 이 물체 포기, 안전 복귀"
        except PickAbort as again:
            res.reason += f" → 안전 복귀 실패: {again.reason}"
            res.fatal = again.fatal

    def _grab_check_frames(self) -> Tuple[Optional[bytes], Optional[bytes]]:
        if self.frames is None:
            return None, None
        try:
            return self.frames.grab()
        except Exception:
            return None, None

    # --- 빈손 판정·재파지(두 경로 공통) ----------------------------------------
    def _empty_close_j6(self, plan: PickPlan, run: _StepRunner, actual_j6: float) -> Tuple[float, bool]:
        """빈손 판정(`_empty_check_applies` 계획만): 모호 구간(close-10° <= j6 < close-EMPTY_CLOSE_TOL_DEG)에서만
        추종 지연을 한 번 재판독하고(판독 예외는 경고 후 첫 값으로 판정), 목표 근처(EMPTY_CLOSE_TOL_DEG)까지 닫혔으면 빈손.
        close-10° 미만은 물체에 확실히 막힌 정상 파지이므로 0.4s 대기를 건너뛴다. (실측 J6, 빈손 여부)를 돌려준다."""
        if not _empty_check_applies(plan):
            return actual_j6, False
        if plan.close_deg - 10.0 <= actual_j6 < plan.close_deg - EMPTY_CLOSE_TOL_DEG:
            self.sleep(J6_SETTLE_REREAD_WAIT_S)
            try:
                st_again = _valid_state(self.arm.read_state())
            except Exception as exc:
                st_again = None
                msg = f"경고[빈손 재판독 예외·첫 판독 j6={actual_j6:.1f}°로 판정]: {type(exc).__name__}: {exc}"
                run.res.warnings.append(msg)
                self._note(msg)
            if st_again is not None and float(st_again[5]) - actual_j6 > 1.5:
                actual_j6 = float(st_again[5])
                run.prev = tuple(run.prev[:5]) + (actual_j6,)
        return actual_j6, actual_j6 >= plan.close_deg - EMPTY_CLOSE_TOL_DEG

    def _try_regrasp(
        self,
        plan: PickPlan,
        run: _StepRunner,
        actual_j6: float,
        *,
        round_deadline: Optional[float] = None,
    ) -> Optional[PickPlan]:
        """빈손 닫힘 직후 제자리 재파지 계획(configs/orchestrator.json regrasp).

        남은 횟수 안에서 변형을 순서대로 `plan_regrasp`(계획 안전 검사 전부)로 계획해 처음 통과한 것을 고른다. 추정 소요
        (1.35 × (재파지 grasp 단계 + 남은 들기~대기))를 로그에 남기고, 물체당 시간 예산 또는 전체 판 남은 시간을
        넘을 추정이면 생략한다. 횟수 소진·통과 변형 없음·예산 초과면 None(호출 경로가 기존 빈손 처리).
        고른 계획은 `run.plan`·`res.plan`에 반영한다. 실행은 호출 경로가 한다(재파지 이동은 모두 grasp phase)."""
        st = self.settings
        res = run.res
        decisions = self.decision_log.active()
        n = run.regrasps + 1
        if n > st.regrasp_max_attempts or not st.regrasp_variants:
            if decisions is not None:
                decisions.failure(REGRASP, "재파지 횟수 소진 또는 변형 없음", "기존 빈손 처리")
            return None
        current: Servo = tuple(float(v) for v in run.prev[:5]) + (float(actual_j6),)
        fails: List[str] = []
        new_plan: Optional[PickPlan] = None
        for variant in st.regrasp_variants:
            try:
                new_plan = plan_regrasp(plan, current, st, variant)
                break
            except PlanError as exc:
                fails.append(str(exc))
        if new_plan is None:
            self._note(f"재파지 {n}/{st.regrasp_max_attempts} 생략(통과하는 변형 없음 → 기존 빈손 처리): " + " / ".join(fails))
            if decisions is not None:
                decisions.failure(REGRASP, " / ".join(fails), "통과 변형 없음 → 기존 빈손 처리")
            return None
        regrasp_ms = rest_ms = 0
        q = current
        for step in new_plan.steps:
            ms = move_ms(q, step.servo_deg, st)
            if step.phase == "grasp":
                regrasp_ms += ms
            else:
                rest_ms += ms
            q = tuple(step.servo_deg)
        est_s = regrasp_ms / 1000.0 + J6_SETTLE_REREAD_WAIT_S
        rest_s = rest_ms / 1000.0
        total_est_s = 1.35 * (est_s + rest_s)
        now = float(self.clock())
        elapsed = now - run.t0
        budget = st.regrasp_object_time_budget_s
        deadline = round_deadline if round_deadline is not None else run.round_deadline
        global_rem = (deadline - now) if deadline is not None else None
        msg = (
            f"재파지 {n}/{st.regrasp_max_attempts}[{new_plan.regrasp_variant}] "
            f"J5 {plan.grasp.real_deg[4]:.1f}→{new_plan.grasp.real_deg[4]:.1f}°, "
            f"패드 z {plan.grasp_pad_z_cm:.2f}→{new_plan.grasp_pad_z_cm:.2f}cm, "
            f"목표 ({new_plan.grasp_tip_cm[0]:.1f},{new_plan.grasp_tip_cm[1]:.1f}); "
            f"추정 소요 {total_est_s:.1f}s(1.35×({est_s:.1f}+{rest_s:.1f})), 이 물체 경과 {elapsed:.1f}s"
            + (f" / 예산 {budget:.0f}s" if budget is not None else "")
            + (f" / 판 잔여 {global_rem:.1f}s" if global_rem is not None else "")
            + (f" (앞선 변형 실패: {' / '.join(fails)})" if fails else "")
        )
        if budget is not None and elapsed + total_est_s > budget:
            self._note(f"{msg} → 예산 초과 추정, 재파지 생략")
            if decisions is not None:
                decisions.failure(REGRASP, msg, "물체 예산 초과 추정 → 재파지 생략")
            return None
        if global_rem is not None and total_est_s > global_rem:
            self._note(f"{msg} → 판 남은 시간 부족({global_rem:.1f}s), 재파지 생략")
            if decisions is not None:
                decisions.failure(REGRASP, msg, "판 남은 시간 부족 → 재파지 생략")
            return None
        self._note(msg)
        run.regrasps = res.regrasps = n
        run.plan = res.plan = new_plan
        res.moves_total += sum(1 for s in new_plan.steps if s.phase == "grasp")
        if decisions is not None:
            decisions.policy(REGRASP, "채택", msg, estimated_s=total_est_s, variant=new_plan.regrasp_variant)
            decisions.failure(REGRASP, "빈손 닫힘", new_plan.regrasp_variant)
            decisions.plan(new_plan)
        return new_plan

    # --- 순차 경로 ----------------------------------------------------------
    def _execute_sequential(self, plan: PickPlan, run: _StepRunner) -> Tuple[bool, str]:
        """순차 관절 실행 경로(SimulatedArm 및 사전 재배치). 손목 재확인·시험 리프트·운반 확인·j6 무반응·빈손 재파지도 처리.
        검사 콜백 예외는 경고 후 계속(`_guarded_check`). 빈손 판정은 응답에 `stopped_deg`(서버 집게 정지각)가 있을 때만 한다
        (SimulatedArm 기본 응답은 실측 = 목표라 판정 근거가 없다). 이동 실패 분류·복구·중단은 `_StepRunner`가 맡는다(PickAbort)."""
        if run.round_deadline is not None and float(self.clock()) >= float(run.round_deadline):
            if (decisions := self.decision_log.active()) is not None:
                decisions.failure(DEADLINE, "판 제한 시간 초과로 실행 생략")
            return False, "판 제한 시간 초과로 실행 생략"
        res = run.res
        park = run.park
        actual_j6 = float(plan.close_deg)

        def open_then_park() -> None:
            open_goal = tuple(run.prev[:5]) + (float(plan.open_deg),)
            run.joints(MoveStep("retreat", "집게 열기", open_goal), open_goal)
            run.joints(MoveStep("retreat", "대기 자세", park), park)

        steps: List[MoveStep] = list(plan.steps)
        i = 0
        while i < len(steps):
            step = steps[i]
            i += 1
            if (
                step.label == "집기 하강"
                and plan.requires_wrist_check
                and self.pre_insert_check_fn is not None
            ):
                wrist_fn = self.pre_insert_check_fn
                ok_w, why_w = _guarded_check(
                    lambda: wrist_fn(plan, self._grab_check_frames()),
                    "손목 재확인 콜백 예외(계속 진행): %s",
                    "wrist_err",
                )
                self._record_check(WRIST, ok_w, why_w, "대기 자세 직행")
                if not ok_w:
                    res.failure_mode = str(why_w or "wrist_abort")
                    run.joints(MoveStep("retreat", "대기 자세", park), park)
                    return True, f"손목 재확인 중단: {res.failure_mode}"

            ack = run.joints(step, step.servo_deg)

            # 닫기 단계(재파지 상승·열기·하강 제외)만 J6 무반응·빈손을 본다
            if step.phase == "grasp" and plan.strategy_primitive != "reposition" and not step.label.startswith("재파지"):
                raw_d = ack.raw or {}
                act = raw_d.get("stopped_deg")
                if act is None and isinstance(raw_d.get("actual_deg"), list) and len(raw_d["actual_deg"]) >= 6:
                    act = raw_d["actual_deg"][5]
                actual_j6 = float(act) if act is not None else float(run.prev[5])
                if _is_j6_stall(plan, actual_j6):
                    res.failure_mode = "j6_stall"
                    run.safe_retreat(actual_j6, lift_first=True)
                    return True, "집게 닫힘 무반응(j6_stall)"
                last_close = i >= len(steps) or steps[i].phase != "grasp"
                if last_close and raw_d.get("stopped_deg") is not None:
                    actual_j6, empty = self._empty_close_j6(plan, run, actual_j6)
                    if empty:
                        new_plan = self._try_regrasp(plan, run, actual_j6)
                        if new_plan is None:
                            res.failure_mode = "empty_close"
                            run.safe_retreat(actual_j6, lift_first=True)
                            return True, f"J6 빈손 끝까지 닫힘(j6={actual_j6:.1f}°)"
                        # 재파지 계획의 grasp 단계(재파지 상승 → 열기 → 하강 → 닫기)부터 이어서 실행한다
                        plan = new_plan
                        steps = list(new_plan.steps)
                        i = next(k for k, s in enumerate(steps) if s.phase == "grasp")
                        continue

            if (
                step.phase == "lift"
                and plan.strategy_primitive != "reposition"
                and plan.requires_test_lift
                and self.test_lift_check_fn is not None
            ):
                lift_fn, lift_plan, lift_j6 = self.test_lift_check_fn, plan, actual_j6
                ok_l, why_l = _guarded_check(
                    lambda: lift_fn(lift_plan, lift_j6, self._grab_check_frames()),
                    "시험 리프트 콜백 예외(계속 진행): %s",
                    "lift_err",
                )
                if not ok_l:
                    res.failure_mode = str(why_l or "empty_close")
                    open_then_park()
                    return True, f"시험 리프트 실패({res.failure_mode}) → 운반 중단"

            if (
                step.phase == "carry"
                and plan.strategy_primitive != "reposition"
                and self.carry_check_fn is not None
                and self.test_lift_check_fn is None
            ):
                carry_fn, carry_plan, carry_q, carry_j6 = self.carry_check_fn, plan, tuple(step.servo_deg), actual_j6
                ok_c, why_c = _guarded_check(
                    lambda: carry_fn(carry_plan, carry_q, carry_j6),
                    "운반 비차폐 확인 콜백 예외(계속 진행): %s",
                    "carry_err",
                )
                self._record_check(CARRY, ok_c, why_c, "집게 열기 후 대기 자세")
                if not ok_c:
                    res.failure_mode = str(why_c or "empty_close")
                    open_then_park()
                    return True, f"운반 중 비차폐 확인 실패({res.failure_mode}) → 놓기 생략 복귀"
        return True, "OK"

    # --- 고속 경로(실기) -----------------------------------------------------
    def _execute_fast_hw(self, plan: PickPlan, run: _StepRunner) -> Tuple[bool, str]:
        """실기 고속 경로: 손목 재확인·시험 리프트 분리(필요 시) + `/stream` 연쇄 + `/gripper` 닫기·열기.
        흐름: 위 대기 → 하강 → (중간)닫기 [→ 빈손이면 제자리 재파지] → 들기 → 운반 → 놓는 높이 → 열기 → 후퇴.
        이동 실패는 `_StepRunner`가 맡는다. phase 하위 함수가 (True, 사유)를 돌려주면 검사 실패 복귀가 끝난 것이므로 그대로 결과로 쓴다.
        재파지했으면 들기 이후 단계는 재파지 계획(같은 대상, 같은 놓기 규칙으로 다시 계획한 경로) 것을 쓴다."""
        approach_steps = [s for s in plan.steps if s.phase == "approach"]
        grasp_steps = [s for s in plan.steps if s.phase == "grasp"]
        retreat_steps = [s for s in plan.steps if s.phase == "retreat"]
        grasp_tol = _grasp_tol(plan)

        stop = self._fast_approach(plan, run, approach_steps, retreat_steps, grasp_tol)
        if stop is not None:
            return stop
        plan, actual_j6, stop = self._fast_grasp(plan, run, grasp_steps, grasp_tol)
        if stop is not None:
            return stop

        steps = plan.steps
        grasp_tol = _grasp_tol(plan)
        g_step = [s for s in steps if s.phase == "grasp"][-1]
        lift_step = next(s for s in steps if s.phase == "lift")
        carry_step = next(s for s in steps if s.phase == "carry")
        drop_steps = [s for s in steps if s.phase == "drop"]
        retreat_steps = [s for s in steps if s.phase == "retreat"]
        hold_j6 = (
            round(min(float(g_step.servo_deg[5]), actual_j6 + J6_HOLD_EXTRA_DEG), 2)
            if actual_j6 < float(g_step.servo_deg[5]) - J6_STALL_DELTA_DEG
            else float(g_step.servo_deg[5])
        )
        drop_descend = drop_steps[0]
        drop_open = drop_steps[-1]

        stop = self._fast_lift(plan, run, lift_step, hold_j6, actual_j6)
        if stop is not None:
            return stop
        stop = self._fast_carry(plan, run, carry_step, hold_j6, actual_j6)
        if stop is not None:
            return stop
        self._fast_drop(run, drop_descend, drop_open, hold_j6, grasp_tol)
        self._fast_retreat(run, retreat_steps)
        return True, "OK"

    def _fast_approach(self, plan: PickPlan, run: _StepRunner, approach_steps: Sequence[MoveStep],
                       retreat_steps: Sequence[MoveStep], grasp_tol: float) -> _Stop:
        """접근: 0..k-1 위 대기 / 림 진입 대기(거칠게), 필요 시 마지막 하강 전 손목 재확인(D), 집기 하강(정밀)."""
        if run.round_deadline is not None and float(self.clock()) >= float(run.round_deadline):
            if (decisions := self.decision_log.active()) is not None:
                decisions.failure(DEADLINE, "판 제한 시간 초과로 접근 생략")
            return False, "판 제한 시간 초과로 접근 생략"
        res = run.res
        for ap_step in approach_steps[:-1]:
            run.joints(ap_step, ap_step.servo_deg, tol=COARSE_MOVE_TOL_DEG)
        if plan.requires_wrist_check and self.pre_insert_check_fn is not None:
            self.sleep(0.15)
            wrist_fn = self.pre_insert_check_fn
            ok_w, why_w = _guarded_check(
                lambda: wrist_fn(plan, self._grab_check_frames()),
                "손목 재확인 콜백 예외(계속 진행): %s",
                "wrist_err",
            )
            self._record_check(WRIST, ok_w, why_w, "대기 자세 직행")
            if not ok_w:
                res.failure_mode = str(why_w or "wrist_abort")
                run.joints(retreat_steps[-1], run.park, tol=COARSE_MOVE_TOL_DEG)
                return True, f"손목 재확인 중단: {res.failure_mode}"
        run.joints(approach_steps[-1], approach_steps[-1].servo_deg, tol=grasp_tol)
        return None

    def _fast_grasp(self, plan: PickPlan, run: _StepRunner, grasp_steps: Sequence[MoveStep],
                    grasp_tol: float) -> Tuple[PickPlan, float, _Stop]:
        """집기: 중간 닫기(필요 시) + 최종 집게 닫기(/gripper 또는 6축 보상 /joints → stopped_deg) → j6 무반응 → 빈손 판정
        (`_empty_close_j6`). 빈손이면 제자리 재파지(`_try_regrasp`: 닫힌 채 위 대기 팔 자세로 상승 → /gripper 열기 →
        (림 진입 대기) → 하강 → 닫기, 모두 grasp phase)를 하고 다시 판정한다. 재파지가 없거나 소진되면 들어 올린 뒤 열고 대기 자세.
        (실제로 쥔 계획, 실측 J6, 중단 결과)를 돌려준다."""
        res = run.res
        while True:
            for mid_step in grasp_steps[:-1]:
                run.gripper(mid_step, mid_step.servo_deg, tol=grasp_tol)
            actual_j6 = run.gripper(grasp_steps[-1], grasp_steps[-1].servo_deg, tol=grasp_tol)
            if _is_j6_stall(plan, actual_j6):
                run._guard_stop()
                retry_goal = tuple(run.prev[:5]) + (float(plan.close_deg),)
                retry_ms = move_ms(run.prev, retry_goal, self.settings)
                run.res.commands.append((f"{grasp_steps[-1].label} 재시도", retry_goal, retry_ms))
                warn_msg = f"경고[j6_stall 재시도]: j6={actual_j6:.1f}° → /gripper({plan.close_deg:.1f}°)"
                run.res.warnings.append(warn_msg)
                self._note(warn_msg)
                try:
                    ack_r = self.arm.move_gripper(float(plan.close_deg), retry_ms)  # type: ignore[attr-defined]
                except Exception as exc:
                    ack_r = MoveAck.from_exception(exc)
                fault_r = ack_r.fault()
                if fault_r.fatal:
                    raise PickAbort(f"'집게 닫기 재시도'(grasp) 이동 실패: {fault_r.detail}", fatal=True)
                raw_r = ack_r.raw or {}
                retry_j6 = actual_j6
                if raw_r.get("stopped_deg") is not None:
                    retry_j6 = float(raw_r["stopped_deg"])
                else:
                    act_r = _valid_state(raw_r.get("actual_deg"))
                    if act_r is not None:
                        retry_j6 = float(act_r[5])
                try:
                    st_reread = _valid_state(self.arm.read_state())
                except Exception:
                    st_reread = None
                if st_reread is not None and (float(st_reread[5]) > retry_j6 or raw_r.get("stopped_deg") is None):
                    retry_j6 = float(st_reread[5])
                actual_j6 = retry_j6
                run.prev = tuple(run.prev[:5]) + (actual_j6,)
                if _is_j6_stall(plan, actual_j6):
                    res.failure_mode = "j6_stall"
                    run.safe_retreat(actual_j6, lift_first=True)
                    return plan, actual_j6, (True, "집게 닫힘 무반응(j6_stall)")
            actual_j6, empty = self._empty_close_j6(plan, run, actual_j6)
            if not empty:
                return plan, actual_j6, None
            new_plan = self._try_regrasp(plan, run, actual_j6)
            if new_plan is None:
                res.failure_mode = "empty_close"
                run.safe_retreat(actual_j6, lift_first=True)
                return plan, actual_j6, (True, f"J6 빈손 끝까지 닫힘(j6={actual_j6:.1f}°)")
            plan = new_plan
            grasp_tol = _grasp_tol(plan)
            for st in (s for s in plan.steps if s.phase == "grasp" and s.label.startswith("재파지")):
                if st.label == "재파지 열기":
                    run.gripper(st, st.servo_deg, tol=COARSE_MOVE_TOL_DEG)
                elif st.label == "재파지 하강":
                    run.joints(st, st.servo_deg, tol=grasp_tol)
                else:  # 재파지 상승·림 진입 대기
                    run.joints(st, st.servo_deg, tol=COARSE_MOVE_TOL_DEG)
            grasp_steps = [s for s in plan.steps if s.phase == "grasp" and not s.label.startswith("재파지")]

    def _fast_lift(self, plan: PickPlan, run: _StepRunner, lift_step: MoveStep, hold_j6: float,
                   actual_j6: float) -> _Stop:
        """들기 → (필요 시) 시험 리프트 검사. 실패면 그 자리에서 열고 대기 자세(운반 중단)."""
        # lift와 carry를 별도 단일 단계로 실행해 녹화 phase('lift' vs 'carry') 및 action_deg 경계를 정확히 보존한다.
        run.joints(lift_step, tuple(lift_step.servo_deg[:5]) + (hold_j6,), tol=COARSE_MOVE_TOL_DEG)
        if plan.requires_test_lift and self.test_lift_check_fn is not None:
            self.sleep(0.15)
            lift_fn = self.test_lift_check_fn
            ok_l, why_l = _guarded_check(
                lambda: lift_fn(plan, actual_j6, self._grab_check_frames()),
                "시험 리프트 콜백 예외(계속 진행): %s",
                "lift_err",
            )
            if not ok_l:
                run.res.failure_mode = str(why_l or "empty_close")
                run.safe_retreat(actual_j6, lift_first=False)
                return True, f"시험 리프트 실패({run.res.failure_mode}) → 운반 중단"
        return None

    def _fast_carry(self, plan: PickPlan, run: _StepRunner, carry_step: MoveStep, hold_j6: float,
                    actual_j6: float) -> _Stop:
        """색종이 위 운반 → (시험 리프트를 안 했으면) 운반 중 비차폐 확인. 실패면 놓기 생략 복귀."""
        run.joints(carry_step, tuple(carry_step.servo_deg[:5]) + (hold_j6,), tol=COARSE_MOVE_TOL_DEG)
        if self.carry_check_fn is not None and not (plan.requires_test_lift and self.test_lift_check_fn is not None):
            carry_fn = self.carry_check_fn
            ok_c, why_c = _guarded_check(
                lambda: carry_fn(plan, carry_step.servo_deg, actual_j6),
                "운반 비차폐 확인 콜백 예외(계속 진행): %s",
                "carry_err",
            )
            self._record_check(CARRY, ok_c, why_c, "기존 안전 복귀")
            if not ok_c:
                run.res.failure_mode = str(why_c or "empty_close")
                run.safe_retreat(actual_j6, lift_first=False)
                return True, f"운반 중 비차폐 확인 실패({run.res.failure_mode}) → 놓기 생략 복귀"
        return None

    def _fast_drop(self, run: _StepRunner, drop_descend: MoveStep, drop_open: MoveStep, hold_j6: float,
                   grasp_tol: float) -> None:
        """놓기: 놓는 높이 하강(쥠 J6 유지, 정밀) → 집게 열기."""
        run.joints(drop_descend, tuple(drop_descend.servo_deg[:5]) + (hold_j6,), tol=grasp_tol)
        run.gripper(drop_open, drop_open.servo_deg, tol=COARSE_MOVE_TOL_DEG)  # 집게 열기

    def _fast_retreat(self, run: _StepRunner, retreat_steps: Sequence[MoveStep]) -> None:
        """후퇴 → 대기(/stream 동일 phase 연쇄, 거부되면 한 점씩).

        누운 컵 림 파지('컵 빼기' 단계가 있음)는 빼기·수직 후퇴 뒤 대기 자세 전에 컵이 집게에 걸렸는지 본다.
        걸렸으면 손목을 좌우로 한 번 흔들고 다시 본다. 그래도 걸렸으면 대기 자세로 가지 않고 판을 멈춘다
        (2026-12-11 실기: 걸린 컵을 단 채 대기 자세로 가 카메라를 가렸다)."""
        steps = list(retreat_steps)
        unhook = bool(steps) and steps[0].label.startswith("컵 빼기")
        check = self.release_check_fn
        if not (unhook and check is not None and len(steps) >= 3):
            run.chain([(s, s.servo_deg, COARSE_MOVE_TOL_DEG) for s in steps])
            return
        run.chain([(s, s.servo_deg, COARSE_MOVE_TOL_DEG) for s in steps[:-1]])
        up = tuple(float(v) for v in steps[-2].servo_deg)
        ok, why = _guarded_check(lambda: check(run.plan, up), "컵 걸림 확인 콜백 예외(계속 진행): %s", "release_err")
        if not ok:
            run.res.warnings.append(f"놓기 뒤 컵 걸림 의심({why}) → 손목 흔들기")
            amp = float(RELEASE_WIGGLE_DEG)
            lo, hi = run._limits[4]
            j5 = float(up[4])
            a = up[:4] + (min(hi, j5 + amp),) + up[5:]
            b = up[:4] + (max(lo, j5 - amp),) + up[5:]
            wig = MoveStep("retreat", "컵 빼기(손목 흔들기)", a)
            run.chain([(wig, a, COARSE_MOVE_TOL_DEG), (wig, b, COARSE_MOVE_TOL_DEG), (wig, up, COARSE_MOVE_TOL_DEG)])
            ok, why = _guarded_check(lambda: check(run.plan, up), "컵 걸림 확인 콜백 예외(계속 진행): %s", "release_err")
            if not ok:
                run.res.failure_mode = "cup_hung"
                raise PickAbort(f"놓기 뒤 컵이 집게에 걸림({why}) → 카메라 가림 방지로 대기 자세 복귀 중단", fatal=True)
        run.chain([(steps[-1], steps[-1].servo_deg, COARSE_MOVE_TOL_DEG)])

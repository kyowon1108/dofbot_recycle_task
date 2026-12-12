"""단계 6: 판 진행. 시간 제한 안에서 인식 → 대상 선택 → 계획 → 실행을 물체마다 반복하고, 재시도·종료를 정한다.

`OracleOrchestrator.run_round` 한 바퀴:
  6-1 `_round_limit_reason`: 외부 정지·시간 제한·성공 수 목표·실패 포함 총 시도 상한·엔드게임 남은 시간 확인
  6-2 인식(`vision()`) → `_round_candidates`: 단계 2 후보에서 계획 불가·놓침 위치를 빼고, 포기했던 물체는 맨 나중에
  6-3 `_read_start_state`: 계획 시작점(현재 실측 자세)
  6-4 `_plan_first_feasible`: 후보 순서대로 단계 3 계획(재배치 필요면 1회 사전 재배치 계획)
  6-5 `execute`(단계 4, `stage_execute.PickExecutor`) → `_record_outcome`: 치명이면 판 중단, 포기·놓침·재배치 기억 갱신
물체 기억은 프레임마다 바뀌는 track_id 대신 재질+격자 좌표(`_spot_key`)로 한다.
실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import inspect
import math
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .arm_ports import ArmPort, FramePort
from .collector import EpisodeRecorder
from .config import load_json_config
from .grasp_policies import OverhaulConfig, PaperPackPolicy
from .rearrangement import TempBufferPlanner, is_buffer_plan
from .live_detector import CupObservation
from .orch_settings import (
    MAX_OBJECT_ATTEMPTS,
    SPATIAL_MEMORY_GRID_CM,
    OrchestratorSettings,
    load_orchestrator_settings,
)
from .pipeline.catalog import DEADLINE, OUTER_PAPER, PROFILE, RECOVERY, REPOSITION, STRATEGY
from .pipeline.stages import PIPELINE, SelectionMemory
from .stage_execute import PickExecutor, PickResult
from .stage_plan import PickPlan, PlanError, RepositionRequired, plan_pick_with_fallback, plan_reposition
from .pack_axis_grasp import test2_far_config
from .sheet_blocking import ChainMemory, learn_drop_blocker, plan_order as sheet_chain_order
from .stage_select import _tall_neighbor_radius, select_candidates
from .vision_bridge import DetectedObject, VisionBridge

__all__ = ["OracleOrchestrator", "PickResult", "RoundResult"]

_SpotKey = Tuple[str, int, int]

# 판 남은 시간이 이 값(s) 미만이면 새 집기를 시작하지 않는다. 값·근거: configs/orchestrator.json endgame_min_remaining_*
_ENDGAME_RAW = load_json_config("orchestrator.json").get("endgame_min_remaining_s")
_ENDGAME_MIN_REMAINING_S: Optional[float] = None if _ENDGAME_RAW is None else float(_ENDGAME_RAW)


@dataclass
class RoundResult:
    picks: List[PickResult]
    stop_reason: str
    elapsed_s: float
    log: List[str]

    @property
    def n_success(self) -> int:
        return sum(1 for p in self.picks if p.success)


def active_plan_summary(plan: PickPlan) -> Dict[str, Any]:
    """실행 직전 확정 계획 요약(대시보드 표시·실기 기록용, cm·도)."""
    g = plan.grasp
    return {
        "track_id": int(plan.target.track_id),
        "material": str(plan.target.material),
        "known_object": str(getattr(plan.target, "known_object", "") or ""),
        "posture": str(plan.target.posture),
        "strategy": str(plan.strategy_primitive),
        "target_xy_cm": [round(float(plan.target.x_cm), 2), round(float(plan.target.y_cm), 2)],
        "grasp_xy_cm": [round(float(plan.grasp_tip_cm[0]), 2), round(float(plan.grasp_tip_cm[1]), 2)],
        "grasp_tip_z_cm": round(float(plan.grasp_tip_cm[2]), 2),
        "grasp_pad_z_cm": round(float(plan.grasp_pad_z_cm), 2),
        "j5_real_deg": round(float(g.real_deg[4]), 1),
        "open_deg": round(float(plan.open_deg), 2),
        "close_deg": round(float(plan.close_deg), 2),
        "profile": str(plan.profile or ""),
        "drop_method": str(plan.drop.method),
        "drop_xy_cm": [round(float(plan.drop.target_xy_cm[0]), 2), round(float(plan.drop.target_xy_cm[1]), 2)],
        "carry_height_cm": round(float(plan.drop.carry_height_cm), 1),
    }


def _pull_transition_reason(text: str) -> bool:
    """직접 파지 계획 실패 사유가 끌어오기(비파지) 전환 대상인지(`grasp_tamp_overhaul.pull_transition_reasons`)."""
    markers = OverhaulConfig.section_value(
        "pull_transition_reasons", ("집기 IK 해 없음", "위 대기 IK 해 없음", "폭")
    )
    return any(str(m) and str(m) in text for m in markers)


def _spot_key(obj: DetectedObject) -> _SpotKey:
    """프레임마다 바뀌는 track_id 대신 물체 재질+격자 좌표로 식별 키를 만든다."""
    return (
        str(obj.material),
        round(float(obj.x_cm) / SPATIAL_MEMORY_GRID_CM),
        round(float(obj.y_cm) / SPATIAL_MEMORY_GRID_CM),
    )


def _loop_until_deadline() -> bool:
    """`grasp_tamp_overhaul.round_loop.until_deadline`: 시간 초과·물체 없음 전에는 판을 끝내지 않는다(기본 켬)."""
    return bool(OverhaulConfig.section("round_loop").get("until_deadline", True))


@dataclass
class _RoundMemory:
    """판 안의 물체 기억(위치 키 및 완료 재질 기준)."""

    unplannable: Set[_SpotKey] = field(default_factory=set)  # 계획 불가(장면이 바뀌면 비움)
    missed_spots: Set[_SpotKey] = field(default_factory=set)  # 다시 시도하지 않음(놓침·포기 상한 도달)
    repositioned_materials: Set[str] = field(default_factory=set)  # 사전 재배치를 이미 한 재질(컵 1회 제한용)
    placed_materials: Set[str] = field(default_factory=set)  # 이번 판에서 이미 성공 배치한 재질(경계 지터 재집기 방지)
    placed_adjacent_spots: List[Tuple[str, float, float]] = field(default_factory=list)  # 인접 놓기로 배치 완료한 (재질, x, y) 좌표
    placed_drop_spots: List[Tuple[str, float, float]] = field(default_factory=list)  # 성공 배치한 모든 (재질, 놓기 x, y)
    pull_attempts: Dict[_SpotKey, int] = field(default_factory=dict)  # 원거리/대형 끌어오기·근거리 전도 위치별 시도 횟수
    abandoned_spots: Dict[_SpotKey, int] = field(default_factory=dict)  # 위치 키 → 포기 횟수
    failed_pack_plans: Dict[_SpotKey, Tuple[PickPlan, int]] = field(default_factory=dict)
    profile_fallback_disabled: bool = False  # 서버가 한계 밖으로 폴백 계획을 거부한 뒤 같은 판에서 폴백 끔
    # 같은 물체 재배치 기록: [[(x, y) 관측·끌기 목표 좌표들], 횟수, 재질 그룹]. 격자 키는 끌릴 때마다 바뀌므로(2026-12-09
    # hook_pull 4연속) 같은 재질 그룹이고 반경(`reposition_same_object.same_object_radius_cm`) 안이면 같은 물체로 본다.
    # paper·vinyl은 한 그룹(VLM이 끌 때마다 paper/vinyl을 번갈아 답해도 상한이 나뉘지 않게). 성공 배치하면 지운다.
    repos_history: List[List[Any]] = field(default_factory=list)
    # 같은 자리 계획 실패 누적. 상한(`grasp_tamp_overhaul.unplannable_retry`)에 닿으면 missed로 옮긴다
    # (90490172 판: 세운 야쿠르트 (9.6,19.2)가 '놓기 IK 해 없음'으로 5회 반복 계획).
    # 다른 물체를 성공 배치하면 장면이 바뀐 것이므로 계획 실패로 제외한 자리만 풀어 준다(`plan_missed_spots`). 실행 빈손 등
    # 다른 사유로 제외한 자리는 그대로 둔다. 성공 배치 횟수만큼만 풀리므로 무한 재계획은 없다(물체 수 이하).
    plan_failures: Dict[_SpotKey, int] = field(default_factory=dict)
    plan_missed_spots: Set[_SpotKey] = field(default_factory=set)
    # TEMP_BUFFER 임시 대피 기록(위치 키 → 대피 횟수)과 이번 판 대피 총 횟수
    buffer_evicted: Dict[_SpotKey, int] = field(default_factory=dict)
    # 다른 물체 계획을 '이웃 X 충돌'로 막은 물체의 위치 키(다음 스캔에서 먼저 시도). 성공 배치되면 장면에서 사라진다.
    blocker_spots: Set[_SpotKey] = field(default_factory=set)
    # 직전 제외 초기화 시각(고정 시계 무한 반복 방지)과 이번 판 제외 기억 초기화 횟수(판 간 누수 방지를 위해 _RoundMemory에 보관)
    last_reset_clock: Optional[float] = None
    exclusion_resets: int = 0
    # 목적지 색종이 막힘 사슬 기억(학습한 놓기 막힘 간선·고리별 대피/완화 판정). 성공 배치 때 비운다.
    chain: ChainMemory = field(default_factory=ChainMemory)
    transient_errors: int = 0  # 연속 일시 오류(비전·자세 읽기) 횟수


_NEIGHBOR_NAME_RE = re.compile(r"이웃 '([a-z_]+)#(\d+)'")


def _failed_pack_match(
    mem: _RoundMemory, obj: DetectedObject, scene: Sequence[DetectedObject], settings: OrchestratorSettings,
) -> Optional[_SpotKey]:
    """재검출이 모호하면 이전 파지 실패를 현재 팩에 넘기지 않는다."""
    if not mem.failed_pack_plans or not (cfg := test2_far_config(obj, settings)):
        return None
    radius = float(cfg["retry_match_radius_cm"])
    matches = []
    for key, (plan, _) in mem.failed_pack_plans.items():
        old = plan.target
        if math.hypot(obj.x_cm - old.x_cm, obj.y_cm - old.y_cm) > radius:
            continue
        nearby = sum(
            PaperPackPolicy.is_standing_pack(candidate)
            and math.hypot(candidate.x_cm - old.x_cm, candidate.y_cm - old.y_cm) <= radius
            for candidate in scene
        )
        if nearby == 1:
            matches.append(key)
    return matches[0] if len(matches) == 1 else None


def _blocker_first_enabled() -> bool:
    """`grasp_tamp_overhaul.blocker_first.enabled`(기본 켜짐)."""
    return OverhaulConfig.enabled("blocker_first", True)


def _named_blockers(message: str, pool: Sequence[DetectedObject]) -> List[DetectedObject]:
    """계획 실패 문구의 '이웃 'mat#id'' 를 `pool` 물체로 되돌린다(이름 순서 유지, 중복 제거)."""
    out: List[DetectedObject] = []
    for mat, tid in _NEIGHBOR_NAME_RE.findall(str(message)):
        for o in pool:
            if str(o.material) == mat and int(o.track_id) == int(tid) and all(o is not x for x in out):
                out.append(o)
    return out


def _blocker_first_order(cands: Sequence[DetectedObject], blocker_spots: Set[_SpotKey]) -> List[DetectedObject]:
    """이전 스캔에서 다른 물체를 막았던 위치의 후보를 앞으로(나머지 상대 순서는 유지)."""
    if not blocker_spots:
        return list(cands)
    first = [c for c in cands if _spot_key(c) in blocker_spots]
    return first + [c for c in cands if _spot_key(c) not in blocker_spots]


_REPOS_UNCAPPED = 10 ** 6
# 재배치 기록 매칭용 재질 그룹: 연질(종이·비닐)은 VLM 재라벨로 서로 바뀔 수 있어 한 그룹으로 묶는다
_REPOS_SOFT_GROUP: Tuple[str, ...] = ("paper", "vinyl")


def _repos_group(material: str) -> str:
    mat = str(material).lower().strip()
    return "soft" if mat in _REPOS_SOFT_GROUP else mat


def _repos_cfg(settings: Any) -> Tuple[int, float]:
    """(같은 물체 재배치 상한, 같은 물체 판정 반경 cm). 설정 블록이 없거나 `enabled=false`면 상한 없음(기존 동작)."""
    cfg = dict(getattr(settings, "reposition_same_object", {}) or {})
    radius = float(cfg.get("same_object_radius_cm", 3.5))
    if not cfg or not bool(cfg.get("enabled", True)):
        return _REPOS_UNCAPPED, radius
    return int(cfg.get("max_per_object", 2)), radius


def _repos_entry(mem: _RoundMemory, material: str, x_cm: float, y_cm: float, radius_cm: float) -> Optional[List[Any]]:
    """같은 재질 그룹 재배치 기록 중 (x, y)와 반경 안인 좌표를 가진 기록(가장 가까운 것)을 돌려준다."""
    mat = _repos_group(material)
    best: Optional[List[Any]] = None
    best_d = float(radius_cm)
    for entry in mem.repos_history:
        if entry[2] != mat:
            continue
        for px, py in entry[0]:
            d = math.hypot(float(x_cm) - px, float(y_cm) - py)
            if d <= best_d:
                best, best_d = entry, d
    return best


def _repos_count(mem: _RoundMemory, obj: DetectedObject, radius_cm: float) -> int:
    entry = _repos_entry(mem, obj.material, obj.x_cm, obj.y_cm, radius_cm)
    return int(entry[1]) if entry is not None else 0


def _forget_reposition(mem: _RoundMemory, obj: DetectedObject, radius_cm: float) -> None:
    """성공 배치한 물체의 재배치 기록을 지운다(같은 둘레로 끌려온 다른 물체가 남은 기록에 잘못 매칭되지 않게)."""
    entry = _repos_entry(mem, obj.material, obj.x_cm, obj.y_cm, radius_cm)
    if entry is not None:
        mem.repos_history.remove(entry)


def _note_reposition(mem: _RoundMemory, plan: PickPlan, radius_cm: float) -> int:
    """재배치 1회를 같은 물체 기록에 더하고 누적 횟수를 돌려준다. 끌기 목표 좌표도 같은 물체 좌표로 남긴다."""
    tx, ty = float(plan.target.x_cm), float(plan.target.y_cm)
    mat = _repos_group(plan.target.material)
    entry = _repos_entry(mem, mat, tx, ty, radius_cm)
    if entry is None:
        entry = [[], 0, mat]
        mem.repos_history.append(entry)
    entry[0].append((tx, ty))
    drop_xy = getattr(getattr(plan, "drop", None), "target_xy_cm", None)
    if drop_xy is not None and len(drop_xy) >= 2:
        entry[0].append((float(drop_xy[0]), float(drop_xy[1])))
    entry[1] = int(entry[1]) + 1
    return int(entry[1])


class OracleOrchestrator(PickExecutor):
    """실기 1판 Oracle 실행기."""

    def __init__(
        self,
        arm: ArmPort,
        vision: Callable[[], Sequence[DetectedObject]],
        *,
        recorder: Optional[EpisodeRecorder] = None,
        frames: Optional[FramePort] = None,
        settings: Optional[OrchestratorSettings] = None,
        bridge: Optional[VisionBridge] = None,
        crop_fn: Optional[Callable[[DetectedObject], Any]] = None,
        success_fn: Optional[Callable[[PickPlan], bool]] = None,
        allow_rim_pinch: bool = False,
        allow_reposition: bool = False,
        vlm_other_policy: str = "allow",
        strategy_overrides: Optional[Mapping[int, Mapping[str, Any]]] = None,
        footprint_fn: Optional[Callable[[DetectedObject], Optional[Sequence[Sequence[float]]]]] = None,
        rim_hint_fn: Optional[Callable[[DetectedObject], Optional[Sequence[float]]]] = None,
        cup_obs_fn: Optional[Callable[[DetectedObject], Optional[CupObservation]]] = None,
        pre_insert_check_fn: Optional[Callable[[PickPlan, Tuple[Optional[bytes], Optional[bytes]]], Tuple[bool, str]]] = None,
        test_lift_check_fn: Optional[Callable[[PickPlan, float, Tuple[Optional[bytes], Optional[bytes]]], Tuple[bool, str]]] = None,
        carry_check_fn: Optional[Callable[[PickPlan, Tuple[float, ...], float], Tuple[bool, str]]] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.arm, self.vision, self.recorder, self.frames = arm, vision, recorder, frames
        self.settings = settings or load_orchestrator_settings()
        self.bridge, self.crop_fn, self.success_fn = bridge, crop_fn, success_fn
        self.allow_rim_pinch = bool(allow_rim_pinch)
        self.allow_reposition = bool(allow_reposition)
        self.vlm_other_policy = str(vlm_other_policy)
        self.strategy_overrides: Dict[int, Dict[str, Any]] = {
            int(k): dict(v) for k, v in (strategy_overrides or {}).items()
        }
        self.footprint_fn = footprint_fn
        self.rim_hint_fn = rim_hint_fn
        self.cup_obs_fn = cup_obs_fn
        self.pre_insert_check_fn = pre_insert_check_fn
        self.test_lift_check_fn = test_lift_check_fn
        self.carry_check_fn = carry_check_fn
        # 실행 직전 확정 계획 요약을 받는 콜백(D5, 대시보드 '확정 계획' 표시용). 실패해도 실행은 계속한다.
        self.active_plan_hook: Optional[Callable[[Dict[str, Any]], None]] = None
        self.clock, self.sleep = clock, sleep
        self.stop_event = threading.Event()  # 외부 비상 정지 요청(다음 명령 전에 확인)
        self.log: List[str] = []
        # 같은 판 안에서 같은 자리 물체의 VLM 답 재사용(`select_candidates`). 판 시작 때 호출자가 {}를 넣는다. None이면 기억 안 함.
        self.vlm_cache: Optional[Dict[Any, Any]] = None
        self._round_deadline: Optional[float] = None
        # 엔드게임 보호: 판 남은 시간이 이 값 미만이면 새 집기를 시작하지 않는다(None = 끔, 시험에서 바꿀 수 있게 인스턴스 속성)
        self.endgame_min_remaining_s: Optional[float] = _ENDGAME_MIN_REMAINING_S

    def _execute_with_deadline(self, plan: PickPlan, start: Sequence[float], round_deadline: float) -> PickResult:
        """`execute`에 `round_deadline`을 전달한다(2-인자 래퍼로 덮어쓴 시험 대역도 `_round_deadline`으로 전달)."""
        try:
            inspect.signature(self.execute).bind(plan, start, round_deadline=round_deadline)
            accepts_kw = True
        except (TypeError, ValueError):
            accepts_kw = False
        if accepts_kw:
            return self.execute(plan, start, round_deadline=round_deadline)
        prev = self._round_deadline
        self._round_deadline = round_deadline
        try:
            return self.execute(plan, start)
        finally:
            self._round_deadline = prev

    def run_round(self, max_picks: Optional[int] = None) -> RoundResult:
        """1판: 시간 제한·대상 소진·치명 실패(라)·외부 정지 중 하나가 될 때까지 물체를 하나씩 옮긴다.

        한 물체의 단계 복구 실패·놓침(`PickResult.abandoned`)은 판을 끝내지 않는다. 그 물체만 포기(안전 복귀)하고 다음
        물체로 넘어가며, 포기한 물체는 나머지를 처리한 뒤 시간이 남으면 한 번 더 시도한다(MAX_OBJECT_ATTEMPTS).
        `max_picks`는 성공(`PickResult.success`) 수 목표다. 빈손·검증 실패(motion_ok=True, success=False)나 재배치는
        성공으로 세지 않으므로 남은 물체를 계속 처리하고, 실패 포함 전체 시도는 max_picks×MAX_OBJECT_ATTEMPTS를 넘지 않는다.
        판 남은 시간이 `endgame_min_remaining_s` 미만이면 새 집기를 시작하지 않는다(바퀴 시작과 실행 직전 두 번 확인).
        """
        limit = self.settings.max_picks if max_picks is None else int(max_picks)
        t0 = self.clock()
        round_deadline = t0 + self.settings.time_limit_s
        wall_deadline = time.monotonic() + max(0.0, float(self.settings.time_limit_s))
        vlm_clf = getattr(self.bridge, "vlm_classifier", None) if self.bridge is not None else None
        for target_hook in (self.vision, self.bridge, vlm_clf):
            setter = getattr(target_hook, "set_deadline", None)
            if callable(setter):
                setter(wall_deadline)
        picks: List[PickResult] = []
        mem = _RoundMemory()
        self._last_ranked = []
        stop_reason = ""
        decisions = self.decision_log.active()

        try:
            while True:
                stop_reason = self._round_limit_reason(t0, picks, limit)
                if stop_reason:
                    if decisions is not None:
                        decisions.policy(DEADLINE, "중단", stop_reason, checkpoint="바퀴 시작")
                    break
                try:
                    scene = PIPELINE.perception.run(self.vision)
                except Exception as exc:
                    if self._transient_retry(mem, f"비전 오류: {exc}"):
                        continue
                    stop_reason = f"비전 오류: {exc}"
                    break
                if decisions is not None:
                    decisions.scan(scene)
                    note_start = len(self.log)
                cands_all, cands = self._round_candidates(scene, mem)
                if decisions is not None:
                    decisions.selection(cands, self.log[note_start:])
                if not cands:
                    if _loop_until_deadline() and getattr(self, "_last_ranked", None) \
                            and self._reset_exclusions(mem, "남은 물체가 모두 제외됨"):
                        continue
                    stop_reason = "남은 대상 없음"
                    break
                start = self._read_start_state()
                if start is None:
                    if self._transient_retry(mem, "현재 자세 읽기 실패"):
                        continue
                    stop_reason = "현재 자세 읽기 실패(계획 시작점 없음)"
                    break
                mem.transient_errors = 0
                plan = PIPELINE.grasp.run(
                    lambda: self._plan_first_feasible(cands, scene, start, mem, remaining_s=(round_deadline - self.clock()))
                )
                if plan is None:
                    if len(cands) < len(cands_all):
                        continue  # 새 대상이 모두 계획 불가 → 다음 바퀴에서 포기했던 물체를 다시 시도
                    if _loop_until_deadline() and self._reset_exclusions(mem, "보이는 물체가 모두 계획 불가"):
                        continue
                    stop_reason = "계획 가능한 대상 없음"
                    break
                if decisions is not None:
                    decisions.plan(plan)
                stop_reason = self._round_limit_reason(t0, picks, limit)  # 비전·계획에 쓴 시간 뒤 실행 직전 다시 확인
                if stop_reason:
                    if decisions is not None:
                        decisions.policy(DEADLINE, "실행 생략", stop_reason, checkpoint="실행 직전")
                        decisions.failure(DEADLINE, stop_reason)
                    break
                self._note(f"실행[{plan.strategy_primitive}]: {plan.target.material}#{plan.target.track_id} → {plan.drop.method} "
                           f"운반 {plan.drop.carry_height_cm}cm, 열림 {plan.open_deg}° 닫힘 {plan.close_deg}° J5={plan.grasp.servo_deg[4]:.0f}° "
                           f"프로필={plan.profile or self.settings.profile}" + (f" ({plan.plan_note})" if plan.plan_note else ""))
                self._publish_active_plan(plan)
                res = PIPELINE.execution.run(self._execute_with_deadline, plan, start, round_deadline)
                if is_buffer_plan(plan):
                    # TEMP_BUFFER 대피 이동은 성공 개수에 넣지 않는다(D4). 위치 키를 기록해 같은 물체를 다시 대피하지 않는다.
                    if res.motion_ok:
                        # 대피 상한은 실제로 옮긴 경우만 센다. 색종이가 풀렸으니 계획 불가·막음 기억과 고리 판정을 새로 본다.
                        mem.buffer_evicted[_spot_key(plan.target)] = mem.buffer_evicted.get(_spot_key(plan.target), 0) + 1
                        mem.unplannable.clear()
                        mem.plan_failures.clear()
                        mem.missed_spots.difference_update(mem.plan_missed_spots)
                        mem.plan_missed_spots.clear()
                        mem.blocker_spots.clear()
                        mem.chain.clear()  # 대피로 장면이 바뀌었으니 놓기 막힘 간선·고리 판정도 새로 본다
                    res = replace(res, success=False, failure_mode="temp_buffer",
                                  reason=f"TEMP_BUFFER 대피({'이동 완료' if res.motion_ok else '이동 실패'}, 성공 미합산)")
                    picks.append(res)
                    self._note(f"결과: {res.reason}")
                    if decisions is not None:
                        decisions.executed(res)
                    if res.fatal:
                        stop_reason = res.reason
                        break
                    continue
                picks.append(res)
                stop_reason = self._record_outcome(plan, res, mem)
                if decisions is not None:
                    decisions.executed(res)
                    if res.fatal or res.abandoned or res.warnings:
                        decisions.policy(RECOVERY, res.failure_mode or "경고", res.reason)
                    if res.fatal or res.abandoned or res.failure_mode in ("j6_stall", "empty_close"):
                        decisions.failure(RECOVERY, res.reason, None if res.fatal else "기존 판 재시도 정책")
                    decisions.end_attempt()
                if stop_reason:
                    break
                park_check = getattr(self.vision, "check_park_camera", None)
                if callable(park_check) and not self.stop_event.is_set():
                    stop_reason = park_check() or ""
                    if stop_reason:
                        break
        finally:
            for target_hook in (self.vision, self.bridge, vlm_clf):
                setter = getattr(target_hook, "set_deadline", None)
                if callable(setter):
                    setter(None)
        result = RoundResult(picks, stop_reason, round(self.clock() - t0, 3), list(self.log))
        if decisions is not None:
            decisions.end_attempt()
            decisions.round_meta.update(stop_reason=result.stop_reason, elapsed_s=result.elapsed_s,
                                        n_success=result.n_success)
        return result

    # --- run_round 하위 단계 ------------------------------------------------
    def _transient_retry(self, mem: _RoundMemory, why: str) -> bool:
        """비전·자세 읽기 일시 오류는 판을 끝내지 않고 다시 시도한다(연속 `round_loop.transient_retry`회까지, 기본 3)."""
        limit = int(OverhaulConfig.section("round_loop").get("transient_retry", 3))
        mem.transient_errors += 1
        if mem.transient_errors > limit:
            return False
        self._note(f"[경고] {why} → 다시 시도 {mem.transient_errors}/{limit}")
        self.sleep(0.5)
        return True

    def _reset_exclusions(self, mem: _RoundMemory, why: str) -> bool:
        """판 안 제외 기억(계획 불가·놓침·포기·계획 실패 누적)을 비워 남은 물체를 처음부터 다시 시도한다.

        2026-12-12 사용자 지시: 판은 정해진 시간 안에서 무한히 돈다. 끝나는 경우는 시간 초과와 판 위에 집을 물체가 안 보일
        때뿐이다. 재계획 제한은 한 물체에 오래 붙잡히지 말라는 뜻이지 남은 물체를 포기하라는 뜻이 아니다(6차 실기: 152s/360s에
        종이공·야쿠르트·팩을 남기고 '남은 대상 없음' 종료).
        직전 초기화 뒤 시계가 전혀 흐르지 않았으면(시험용 고정 시계) 무한 반복을 막으려고 False를 돌려 판을 끝낸다.
        """
        now = self.clock()
        if mem.last_reset_clock == now:
            return False
        mem.last_reset_clock = now
        mem.unplannable.clear()
        mem.missed_spots.clear()
        mem.abandoned_spots.clear()
        mem.plan_failures.clear()
        mem.plan_missed_spots.clear()
        mem.blocker_spots.clear()
        mem.buffer_evicted.clear()  # 교착이 남았으면 대피를 다시 쓸 수 있게(판은 시간 안에서 계속 돈다)
        mem.exclusion_resets += 1
        self._note(f"제외 기억 초기화 {mem.exclusion_resets}회째({why}) → 남은 물체 다시 시도")
        return True

    def _round_limit_reason(self, t0: float, picks: Sequence[PickResult], limit: int) -> str:
        """6-1: 판 종료 조건(외부 정지 → 시간 제한 → 성공 수 → 실패 포함 총 시도 → 엔드게임 남은 시간). 계속이면 빈 문자열."""
        elapsed = self.clock() - t0
        if self.stop_event.is_set():
            return "외부 정지 요청"
        if elapsed >= self.settings.time_limit_s:
            return f"시간 제한 {self.settings.time_limit_s:.0f}s 도달"
        n_success = sum(1 for p in picks if p.success)
        if n_success >= limit:
            return f"목표 {limit}개 성공 완료"
        pick_attempts = [p for p in picks if p.plan is None or p.plan.strategy_primitive != "reposition"]
        repos_attempts = len(picks) - len(pick_attempts)
        if not _loop_until_deadline() and (
                len(pick_attempts) >= limit * MAX_OBJECT_ATTEMPTS or repos_attempts >= max(limit * 2, 4)):
            return f"실패 포함 총 시도 {len(picks)}회 도달(성공 {n_success}개)"
        remaining = self.settings.time_limit_s - elapsed
        if self.endgame_min_remaining_s is not None and remaining < self.endgame_min_remaining_s:
            return f"남은 시간 {remaining:.1f}s < 새 집기 최소 {self.endgame_min_remaining_s:.0f}s(엔드게임 보호)"
        return ""

    def _round_candidates(self, scene: Sequence[DetectedObject],
                          mem: _RoundMemory) -> Tuple[List[DetectedObject], List[DetectedObject]]:
        """6-2: (계획 불가·놓침 위치를 뺀 전체 후보, 이번 바퀴 후보). 포기했던 물체는 다른 대상이 없을 때만 이번 후보에 든다."""
        ranked = self._last_ranked = PIPELINE.material.run(
            lambda: select_candidates(
                scene,
                self.settings,
                bridge=self.bridge,
                crop_fn=self.crop_fn,
                footprint_fn=self.footprint_fn,
                log=self.log,
                vlm_cache=getattr(self, "vlm_cache", None),
                vlm_other_policy=getattr(self, "vlm_other_policy", "allow"),
                placed_materials=mem.placed_materials,
                placed_adjacent_spots=tuple(mem.placed_adjacent_spots),
                placed_drop_spots=tuple(mem.placed_drop_spots),
                vlm_context_fn=getattr(self.vision, "vlm_context_for", None),
            )
        )
        return PIPELINE.selection.run(
            ranked, SelectionMemory(mem.unplannable, mem.missed_spots, mem.abandoned_spots.keys()), _spot_key
        )

    def _read_start_state(self) -> Optional[List[float]]:
        """6-3: 계획 시작점(현재 실측 자세). 읽기 예외는 기록하고 None."""
        try:
            start = self.arm.read_state()
        except Exception as exc:
            start = None
            self._note(f"현재 자세 읽기 예외: {exc}")
        return start

    def _plan_first_feasible(self, cands: Sequence[DetectedObject], scene: Sequence[DetectedObject],
                             start: Sequence[float], mem: _RoundMemory,
                             *, remaining_s: Optional[float] = None) -> Optional[PickPlan]:
        """6-4: 후보 순서대로 계획해 처음 되는 것을 돌려준다. 직접 파지 불가 컵·원거리 대형 물체는 끌어오기/재배치 계획."""
        pull_cfg = dict(getattr(self.settings, "pull_into_workspace", {}) or {})
        near_cfg = dict(getattr(self.settings, "near_field_paddle_nudge", {}) or {})
        direct_max_r = float(pull_cfg.get("direct_max_radius_cm", 25.5))
        pull_max_attempts = int(pull_cfg.get("max_attempts_per_spot", 2))
        pull_min_rem_s = float(pull_cfg.get("min_remaining_s", 36.0))
        repos_max, repos_radius = _repos_cfg(self.settings)
        plan: Optional[PickPlan] = None
        decisions = self.decision_log.active()
        # 막은 물체 먼저(2026-12-11 다물체 MuJoCo 재생: 붙은 무리에서 집는 순서가 성공 수를 바꿈, crowd/CROWD_REPORT.md).
        # 이웃 충돌 거부는 물리상 근거가 있어 완화하지 않고, 대신 막고 있는 물체를 먼저 시도한다.
        blocker_first = _blocker_first_enabled()
        order = _blocker_first_order(cands, mem.blocker_spots) if blocker_first else list(cands)
        evict_ids: List[int] = []
        relax_ids: Set[int] = set()  # 이번 사슬이 '덜 덮인 쪽 먼저(완화)'로 정한 고리 구성원
        evict_failed: Set[int] = set()  # 이번 패스에서 대피 계획이 이미 실패한 물체(같은 대피 계산 반복 방지)
        side_plans: List[PickPlan] = []  # 색종이 옆 놓기 계획(막은 물체를 먼저 옮겨 보고 안 되면 마지막에 쓴다)
        chain = self._sheet_chain(order, scene, mem)
        if chain is not None:
            order = list(chain.order)
            evict_ids = [int(o.track_id) for o in chain.evict]
            relax_ids = set(chain.relax_ids)
            self._note(chain.note)
        idx = 0
        while idx < len(order):
            c = order[idx]
            idx += 1
            rank = idx
            spot = _spot_key(c)
            repos_done = _repos_count(mem, c, repos_radius)
            repos_left = repos_done < repos_max
            r_c = math.hypot(float(c.x_cm), float(c.y_cm))
            is_pull_candidate = (r_c > direct_max_r) or (str(c.material).lower().strip() != "plastic")
            is_near_standing = (
                str(c.material).lower().strip() == "plastic"
                and bool(near_cfg.get("enabled", True))
                and float(near_cfg.get("min_object_radius_cm", 8.2)) <= r_c <= float(near_cfg.get("max_object_radius_cm", 12.5))
                and float(c.height_cm) >= float(near_cfg.get("min_object_height_cm", 5.0))
            )
            can_pull = (
                self.allow_reposition
                and repos_left
                and mem.pull_attempts.get(spot, 0) < (1 if is_near_standing else pull_max_attempts)
                and (self.endgame_min_remaining_s is None or remaining_s is None or remaining_s >= pull_min_rem_s)
            )
            can_cup_repos = self.allow_reposition and repos_left and (c.material not in mem.repositioned_materials)
            allow_repo_for_c = can_pull if (is_pull_candidate or is_near_standing) else can_cup_repos
            if decisions is not None:
                decisions.begin_attempt(c, rank)
                decisions.policy(
                    REPOSITION, "허용" if allow_repo_for_c else "불허", radius_cm=r_c, remaining_s=remaining_s,
                    same_object_attempts=repos_done, pull_candidate=is_pull_candidate, near_candidate=is_near_standing,
                )
            fp = self._safe_hint(self.footprint_fn, c)
            rh = self._safe_hint(self.rim_hint_fn, c)
            co = self._safe_hint(self.cup_obs_fn, c)
            ov = self.strategy_overrides.get(c.track_id)
            if int(c.track_id) in evict_ids:
                buffer_plan = self._plan_chain_eviction(c, scene, start, mem, fp, rh, co, ov)
                if buffer_plan is not None:
                    plan = buffer_plan
                    break
                evict_failed.add(int(c.track_id))
            try:
                retry_key = _failed_pack_match(mem, c, scene, self.settings) if ov is None else None
                failed_pack_plan = None
                if retry_key is not None:
                    failed_pack_plan, attempts = mem.failed_pack_plans[retry_key]
                    if attempts >= MAX_OBJECT_ATTEMPTS:
                        mem.missed_spots.add(spot)
                        continue
                plan_settings = (
                    replace(self.settings, profile_fallbacks=())
                    if mem.profile_fallback_disabled
                    else self.settings
                )
                n_any = int(getattr(self.settings, "profile_fallback_any_reason_after_resets", 0) or 0)
                if n_any > 0 and mem.exclusion_resets >= n_any and not mem.profile_fallback_disabled:
                    # 2026-12-12 Task1 6물체 실기: 보이는 물체가 모두 계획 불가인 채 같은 장면을 8번 다시 계획(약 20s씩, 3분 15초).
                    # 누운 팩은 확장 프로필로 풀리는 자리였는데 실패 문구가 'IK 해 없음'이 아니라 폴백이 막혔고, 검출 흔들림으로
                    # 문구가 바뀐 순간에야 풀렸다. 교착(초기화 뒤)에는 사유와 상관없이 폴백 프로필까지 시도한다. 폴백 계획도
                    # 충돌·바닥 검사와 서버 등가 검사를 똑같이 거치므로 안전 근거는 그대로다.
                    plan_settings = replace(plan_settings, profile_fallback_any_reason=True)
                plan = plan_pick_with_fallback(  # 기본 프로필 IK 실패면 config의 폴백 프로필로 1회 더(stage_plan)
                    c, scene, start, plan_settings,
                    allow_rim_pinch=self.allow_rim_pinch,
                    allow_reposition=allow_repo_for_c,
                    footprint_cm=fp,
                    rim_hint_xy_cm=rh,
                    cup_obs=co,
                    strategy_override=ov,
                    **({"failed_pack_plan": failed_pack_plan} if failed_pack_plan is not None else {}),
                )
                if self._defer_side_drop(plan, c, scene, order, idx, mem, side_plans):
                    plan = None
                    continue
                break
            except RepositionRequired as rep_exc:
                if decisions is not None:
                    policy = OUTER_PAPER if "외곽 고경사 종이 파지 불안정" in str(rep_exc) else REPOSITION
                    decisions.failure(policy, str(rep_exc), "비파지 재계획" if allow_repo_for_c else "다음 대상")
                if not allow_repo_for_c:
                    mem.unplannable.add(spot)
                    if self.allow_reposition and not repos_left:
                        # 같은 물체를 이미 상한만큼 끌었다 → 재배치 없이 계획 불가로만 두고 다음 물체로 넘어간다
                        # (판 내내 제외하지 않음: 다른 물체를 옮긴 뒤 장면이 바뀌면 직접 파지를 다시 본다)
                        self._note(f"재배치 상한 도달(같은 물체 {repos_done}/{repos_max}회) → 재배치 없이 다음 물체: "
                                   f"{c.material}#{c.track_id} ({c.x_cm:.1f},{c.y_cm:.1f})")
                    else:
                        self._note(f"재배치 생략(시도 상한/잔여시간/비활성): {c.material}#{c.track_id}")
                    continue
                try:
                    plan = plan_reposition(c, scene, start, self.settings, cup_obs=rep_exc.cup_obs, footprint_cm=fp)
                    self._note(f"사전 재배치/끌어오기 계획: {c.material}#{c.track_id} → ({plan.grasp_tip_cm[0]:.1f},{plan.grasp_tip_cm[1]:.1f})")
                    break
                except PlanError as rep_err:
                    mem.unplannable.add(spot)
                    self._note(f"재배치 계획 불가: {c.material}#{c.track_id}: {rep_err}")
                    if decisions is not None:
                        decisions.failure(REPOSITION, str(rep_err), "다음 대상")
            except PlanError as exc:
                if (is_pull_candidate or is_near_standing) and can_pull and _pull_transition_reason(str(exc)):
                    if decisions is not None:
                        decisions.failure(STRATEGY, str(exc), "원거리/근거리 비파지 전이")
                    try:
                        plan = plan_reposition(c, scene, start, self.settings, cup_obs=co, footprint_cm=fp)
                        self._note(f"원거리/근거리 비파지 전이 계획: {c.material}#{c.track_id} → ({plan.grasp_tip_cm[0]:.1f},{plan.grasp_tip_cm[1]:.1f})")
                        break
                    except PlanError as pull_err:
                        mem.unplannable.add(spot)
                        self._note(f"계획·비파지 불가: {c.material}#{c.track_id} ({c.x_cm:.1f},{c.y_cm:.1f}): {pull_err}")
                        if decisions is not None:
                            decisions.failure(REPOSITION, str(pull_err), "다음 대상")
                        continue
                buffer_plan = None
                if int(c.track_id) not in evict_failed and int(c.track_id) not in relax_ids:
                    # 완화로 정한 고리 구성원은 이번 패스에서 대피하지 않는다(학습 간선 → 다음 스캔에서 대피로 올림)
                    buffer_plan = self._try_temp_buffer(c, scene, start, mem, exc, fp, rh, co, ov)
                if buffer_plan is not None:
                    plan = buffer_plan
                    break
                mem.unplannable.add(spot)
                self._count_plan_failure(mem, spot, c)
                self._note(f"계획 불가: {c.material}#{c.track_id} ({c.x_cm:.1f},{c.y_cm:.1f}): {exc}")
                if decisions is not None:
                    decisions.failure(STRATEGY, str(exc), "다음 대상")
                if "놓기" in str(exc):
                    for b in _named_blockers(str(exc), scene):
                        learn_drop_blocker(mem.chain, c, b, SPATIAL_MEMORY_GRID_CM)
                if blocker_first:
                    for b in _named_blockers(str(exc), scene):
                        mem.blocker_spots.add(_spot_key(b))
                        rest = order[idx:]
                        if any(b is r for r in rest) and order[idx] is not b:
                            order.remove(b)
                            order.insert(idx, b)
                            self._note(f"막은 물체 먼저: {b.material}#{b.track_id} ← {c.material}#{c.track_id} 계획을 막음")
            except Exception as exc:  # noqa: BROAD_EXCEPT_OK 한 물체 계획의 예상 밖 오류로 판을 끝내지 않는다.
                mem.unplannable.add(spot)
                self._note(f"[경고] 계획 중 예상 밖 오류, 다음 물체로: {c.material}#{c.track_id}: {type(exc).__name__}: {exc}")
                if decisions is not None:
                    decisions.failure(STRATEGY, str(exc), "다음 대상")
        if plan is None and side_plans:
            plan = self._resolve_side_plans(side_plans, scene, start, mem, evict_failed)
        if plan is None and decisions is not None:
            decisions.end_attempt()
        return plan

    @staticmethod
    def _safe_hint(fn: Optional[Callable[[DetectedObject], Any]], c: DetectedObject) -> Any:
        """윤곽·림·컵 관측 조회. 실패하면 None(계획은 그 정보 없이 계속)."""
        if fn is None:
            return None
        try:
            return fn(c)
        except Exception:  # noqa: BROAD_EXCEPT_OK 보조 관측 실패가 판을 끝내지 않게 한다.
            return None

    def _resolve_side_plans(self, side_plans: List[PickPlan], scene: Sequence[DetectedObject], start: Sequence[float],
                            mem: _RoundMemory, evict_failed: Set[int]) -> PickPlan:
        """보류한 옆 놓기 계획만 남았을 때: 서로의 목적지를 막는 쌍이면 대피를 먼저 시도하고, 안 되면 첫 옆 놓기."""
        targets = {int(p.target.track_id): p for p in side_plans}
        for p in side_plans:
            others = [b for b in _named_blockers(str(p.plan_note), scene) if int(b.track_id) in targets]
            if not others or int(p.target.track_id) in evict_failed:
                continue
            c = p.target
            ev = self._plan_chain_eviction(c, scene, start, mem, self._safe_hint(self.footprint_fn, c),
                                           self._safe_hint(self.rim_hint_fn, c), self._safe_hint(self.cup_obs_fn, c),
                                           self.strategy_overrides.get(c.track_id))
            if ev is not None:
                self._note(f"서로 옆 놓기만 남음 → {c.material}#{c.track_id} 대피 먼저")
                return ev
            evict_failed.add(int(c.track_id))
        plan = side_plans[0]
        self._note(f"막은 물체를 먼저 옮길 수 없음 → 색종이 옆 놓기: {plan.target.material}#{plan.target.track_id}")
        return plan

    def _defer_side_drop(self, plan: PickPlan, c: DetectedObject, scene: Sequence[DetectedObject],
                         order: List[DetectedObject], idx: int, mem: _RoundMemory, side_plans: List[PickPlan]) -> bool:
        """색종이 옆 놓기(시험상 실패) 계획이면 막은 이웃을 먼저 시도하도록 순서를 바꾸고 True(이 계획은 보류).

        2026-12-12 사용자 설계: 목적지 색종이를 막은 물체를 먼저 집는다. 막은 이웃이 이번 후보에 없으면(이미 제외 등) 보류하지
        않는다(False → 옆 놓기 그대로 실행).
        """
        if str(getattr(getattr(plan, "drop", None), "method", "")) != "adjacent_collision_fallback":
            return False
        blockers = _named_blockers(str(plan.plan_note), scene)
        for b in blockers:
            learn_drop_blocker(mem.chain, c, b, SPATIAL_MEMORY_GRID_CM)
        rest = order[idx:]
        movable = [b for b in blockers if any(b is r for r in rest)]
        pending = [b for b in blockers if any(int(b.track_id) == int(p.target.track_id) for p in side_plans)]
        if not movable and not pending:
            return False
        side_plans.append(plan)
        if not movable:
            self._note(f"색종이 옆 놓기 보류: {c.material}#{c.track_id} 목적지를 막은 물체도 옆 놓기 보류 중(서로 막음)")
            return True
        for b in reversed(movable):
            order.remove(b)
            order.insert(idx, b)
        self._note(f"색종이 옆 놓기 보류: {c.material}#{c.track_id} 목적지를 막은 "
                   + ", ".join(f"{b.material}#{b.track_id}" for b in movable) + " 먼저")
        return True

    def _sheet_chain(self, order: Sequence[DetectedObject], scene: Sequence[DetectedObject], mem: _RoundMemory):
        """목적지 색종이 막힘 사슬 순서(`sheet_blocking`). 설정 꺼짐·막힘 없음이면 None."""
        cfg = dict(getattr(self.settings, "sheet_block_chain", {}) or {})
        contact = dict(getattr(self.settings, "neighbor_contact_ok", {}) or {})
        rolling_mats = tuple(contact.get("strict_materials_lying", ("plastic",)))

        def is_rolling(o: DetectedObject) -> bool:
            return str(o.posture) == "lying" and str(o.material) in rolling_mats

        def is_tall(o: DetectedObject) -> bool:
            return _tall_neighbor_radius(o, self.settings) is not None

        try:
            return sheet_chain_order(order, scene, self.settings, self.footprint_fn, mem.chain, cfg,
                                     is_rolling=is_rolling, is_tall=is_tall, grid_cm=SPATIAL_MEMORY_GRID_CM)
        except Exception as exc:  # noqa: BROAD_EXCEPT_OK 순서 계산 실패는 기존 순서로 계속한다(판 중단 금지).
            self._note(f"[경고] 목적지 막힘 사슬 계산 실패, 기존 순서 유지: {exc}")
            return None

    def _plan_chain_eviction(self, c: DetectedObject, scene: Sequence[DetectedObject], start: Sequence[float],
                             mem: _RoundMemory, fp: Any, rh: Any, co: Any, ov: Any) -> Optional[PickPlan]:
        """서로 막기 고리에서 대피 대상으로 정한 물체를 빈 곳(TEMP_BUFFER)으로 옮기는 계획. 안 되면 None."""
        planner = TempBufferPlanner(self.settings)
        if not planner.enabled:
            self._note("서로 막기 대피 생략: temp_buffer 꺼짐")
            return None
        if sum(mem.buffer_evicted.values()) >= planner.max_evictions():
            self._note(f"서로 막기 대피 생략: 판당 대피 상한 {planner.max_evictions()}회 도달")
            return None
        plan = planner.plan_eviction(
            c, scene, start, plan_pick_with_fallback, footprint_of=self.footprint_fn,
            allow_rim_pinch=self.allow_rim_pinch, allow_reposition=False,
            footprint_cm=fp, rim_hint_xy_cm=rh, cup_obs=co, strategy_override=ov,
        )
        if plan is None:
            self._note(f"서로 막기 대피 계획 불가: {c.material}#{c.track_id} → 다음 고리 물체")
        else:
            self._note(f"서로 막기 대피: {c.material}#{c.track_id} → {plan.plan_note}")
        return plan

    def _try_temp_buffer(self, c: DetectedObject, scene: Sequence[DetectedObject], start: Sequence[float],
                         mem: _RoundMemory, exc: PlanError, fp: Any, rh: Any, co: Any, ov: Any) -> Optional[PickPlan]:
        """D4(기본 꺼짐): 다른 색종이를 점유한 물체가 '놓기' 단계에서 막히면 작업 호 안 빈자리로 임시 대피를 계획한다."""
        planner = TempBufferPlanner(self.settings)
        if not planner.enabled or "놓기" not in str(exc):
            return None
        if sum(mem.buffer_evicted.values()) >= planner.max_evictions():
            return None
        spot = _spot_key(c)
        if mem.buffer_evicted.get(spot, 0) > 0:
            return None
        blocked_sheet = planner.occupied_foreign_sheet(c, fp)
        if blocked_sheet is None and spot in mem.blocker_spots:
            # 다른 물체 집기를 막는데(이웃 충돌) 자기 놓기도 막힌 물체: 서로 막는 교착이므로 비켜 준다
            # (2026-12-12 6차 실기: 세운 팩 놓기는 누운 컵에, 컵 집기는 팩에 막힘).
            blocked_sheet = "이웃 집기 막음"
        if blocked_sheet is None:
            return None
        plan = planner.plan_eviction(
            c, scene, start, plan_pick_with_fallback, footprint_of=self.footprint_fn,
            allow_rim_pinch=self.allow_rim_pinch, allow_reposition=False,
            footprint_cm=fp, rim_hint_xy_cm=rh, cup_obs=co, strategy_override=ov,
        )
        if plan is not None:
            self._note(f"색종이 교착 해소: {c.material}#{c.track_id}가 {blocked_sheet} 색종이 점유 → {plan.plan_note}")
        return plan

    def _publish_active_plan(self, plan: PickPlan) -> None:
        if self.active_plan_hook is None:
            return
        try:
            self.active_plan_hook(active_plan_summary(plan))
        except Exception as exc:  # noqa: BROAD_EXCEPT_OK 표시용 콜백 실패가 실행을 막지 않게 한다.
            self._note(f"[경고] 확정 계획 게시 실패: {exc}")

    def _count_plan_failure(self, mem: _RoundMemory, spot: _SpotKey, c: DetectedObject) -> None:
        """같은 자리 직접 계획 실패를 누적하고 상한에 닿으면 이 판에서 다시 계획하지 않는다."""
        limit = OverhaulConfig.section("unplannable_retry").get("max_plan_failures_per_spot")
        mem.plan_failures[spot] = mem.plan_failures.get(spot, 0) + 1
        if limit is not None and mem.plan_failures[spot] >= int(limit) and spot not in mem.missed_spots:
            mem.missed_spots.add(spot)
            mem.plan_missed_spots.add(spot)
            self._note(f"같은 자리 계획 실패 {mem.plan_failures[spot]}회 누적 → 이 판에서 재계획 안 함: "
                       f"{c.material}#{c.track_id} ({c.x_cm:.1f},{c.y_cm:.1f})")

    def _record_outcome(self, plan: PickPlan, res: PickResult, mem: _RoundMemory) -> str:
        """6-5: 실행 결과를 기록하고 기억을 갱신한다. 치명이면 판 중단 사유, 아니면 빈 문자열."""
        spot = _spot_key(plan.target)
        if plan.strategy_primitive == "reposition":
            repos_max, repos_radius = _repos_cfg(self.settings)
            n_same = _note_reposition(mem, plan, repos_radius)
            if n_same >= repos_max:
                self._note(f"같은 물체 재배치 {n_same}/{repos_max}회 도달: {plan.target.material}#{plan.target.track_id} "
                           f"({plan.target.x_cm:.1f},{plan.target.y_cm:.1f}) → 이후 재배치 없이 직접 파지만 시도")
            pull_cfg = getattr(self.settings, "pull_into_workspace", {}) or {}
            direct_max_r = float(pull_cfg.get("direct_max_radius_cm", 25.5))
            if plan.drop.method == "near_paddle_nudge":
                mem.pull_attempts[spot] = mem.pull_attempts.get(spot, 0) + 1
                if mem.pull_attempts[spot] >= 1:
                    mem.missed_spots.add(spot)
            elif res.motion_ok and str(plan.target.material).lower().strip() == "plastic" and math.hypot(float(plan.target.x_cm), float(plan.target.y_cm)) <= direct_max_r:
                mem.repositioned_materials.add(plan.target.material)
            else:
                mem.pull_attempts[spot] = mem.pull_attempts.get(spot, 0) + 1
                if mem.pull_attempts[spot] >= int(pull_cfg.get("max_attempts_per_spot", 2)):
                    mem.missed_spots.add(spot)
        elif res.success:
            retry_key = _failed_pack_match(mem, plan.target, (plan.target,), self.settings)
            if retry_key is not None:
                mem.failed_pack_plans.pop(retry_key)
            # 놓은 뒤 치워져서 성공한 경우(도착 검증 last_verify_cleared)는 색종이가 비어 있으므로 배치 완료 기억에 넣지 않는다.
            cleared = bool(getattr(getattr(self.success_fn, "__self__", None), "last_verify_cleared", False))
            if not cleared:
                mem.placed_materials.add(plan.target.material)
                mem.placed_drop_spots.append((plan.target.material, float(plan.drop.target_xy_cm[0]),
                                              float(plan.drop.target_xy_cm[1])))
            if not cleared and plan.target.material in self.settings.sheet_centers_cm:
                sx, sy = self.settings.sheet_centers_cm[plan.target.material]
                dx, dy = float(plan.drop.target_xy_cm[0]), float(plan.drop.target_xy_cm[1])
                if "adjacent" in str(plan.drop.method) or math.hypot(dx - sx, dy - sy) > 2.6:
                    mem.placed_adjacent_spots.append((plan.target.material, dx, dy))
            _forget_reposition(mem, plan.target, _repos_cfg(self.settings)[1])
            mem.chain.clear()  # 장면이 바뀌었으니 놓기 막힘 간선·고리 판정을 새로 본다
            mem.blocker_spots.clear()
            if mem.plan_missed_spots or mem.plan_failures:
                # 2026-12-12 6차 실기: 종이공 (-9.3,7.4)가 파란 색종이 옆 누운 컵 때문에 놓기 계획 2회 실패 → 제외된 뒤 컵이 치워져도
                # 다시 계획하지 않아 '남은 대상 없음'으로 끝남(종이공·야쿠르트 남음). 성공 배치로 장면이 바뀌면 계획 실패 기억을 비운다.
                released = sorted(mem.plan_missed_spots)
                mem.missed_spots.difference_update(mem.plan_missed_spots)
                mem.plan_missed_spots.clear()
                mem.plan_failures.clear()
                if released:
                    self._note(f"성공 배치로 장면 변경 → 계획 실패로 제외했던 자리 {len(released)}곳 다시 계획")
        self._note(f"결과: {res.material}#{res.track_id} motion_ok={res.motion_ok} success={res.success} "
                   f"fail={res.failure_mode or '-'} 포기={res.abandoned} 치명={res.fatal} 경고={len(res.warnings)} "
                   f"프로필={res.profile or '-'} 재파지={res.regrasps} "
                   f"기록 프레임={res.record.frames} 기록 예외={res.record.errors} {res.reason}")
        if res.fatal:
            return "외부 정지 요청" if self.stop_event.is_set() else f"치명 실패로 판 중단: {res.reason}"
        if res.abandoned:
            mem.unplannable.clear()  # 팔이 장면을 건드렸을 수 있으니 막혔던 대상도 다시 본다
            if (plan.profile or self.settings.profile) != self.settings.profile and "서버 명령 한계 밖" in res.reason:
                mem.profile_fallback_disabled = True
                mem.missed_spots.add(spot)
                self._note(f"프로필 폴백 비활성화(서버 한계 거부: {plan.profile} → 남은 판 conservative만 사용)")
                if (decisions := self.decision_log.active()) is not None:
                    decisions.failure(PROFILE, res.reason, self.settings.profile)
            else:
                mem.abandoned_spots[spot] = mem.abandoned_spots.get(spot, 0) + 1
                if mem.abandoned_spots[spot] >= MAX_OBJECT_ATTEMPTS:
                    mem.missed_spots.add(spot)
        elif res.motion_ok:
            mem.unplannable.clear()  # 장면이 바뀌었으니 막혔던 대상도 다시 시도
            if plan.strategy_primitive != "reposition" and not res.success:
                if (plan.spec is not None and plan.spec.reason.startswith("세운 팩 축 관통")
                        and test2_far_config(plan.target, self.settings)):
                    retry_key = _failed_pack_match(mem, plan.target, (plan.target,), self.settings)
                    if retry_key is None:
                        mem.failed_pack_plans[spot] = (plan, 1)
                    else:
                        _, attempts = mem.failed_pack_plans.pop(retry_key)
                        mem.failed_pack_plans[spot] = (plan, attempts + 1)
                mem.abandoned_spots[spot] = mem.abandoned_spots.get(spot, 0) + 1
                if mem.abandoned_spots[spot] >= MAX_OBJECT_ATTEMPTS:
                    mem.missed_spots.add(spot)
        return ""

"""계획기 공용 타입·예외 및 닫기 경로/속도 유틸리티(`plan_types.py`).

의존성 최하단(settings/kinematics/placement/safety만 참조)에 두어 `ik_pair_solver`,
`non_prehensile`, `stage_plan` 간의 순환 참조를 원천 차단한다.
단위: cm·서보도·ms. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

from .grasp_strategy import GraspTargetSpec
from .kinematics import IKSolution
from .live_detector import CupObservation
from .orch_settings import (
    CLOSE_SEG_MIN_PAD_LOW_CM,
    OrchestratorSettings,
    Servo,
)
from .placement import DropPlan
from .safety import Obstacle, check_segment
from .vision_bridge import DetectedObject

__all__ = [
    "PlanError",
    "RepositionRequired",
    "MoveStep",
    "PickPlan",
    "_check",
    "_droop_j34_for_load",
    "_drooped_pose",
    "_plan_close_path",
    "move_ms",
]


class PlanError(RuntimeError):
    """대상 하나를 계획할 수 없음(다음 후보로 넘어감)."""


class DropInfeasible(PlanError):
    """놓기 자리가 집기 후보와 무관하게 막힘: 같은 장면에서 집기 후보를 더 바꿔 풀어도 소용없다."""


class RepositionRequired(PlanError):
    """직접 파지 불가: 사전 1회 재배치(B)가 필요함을 알리는 계획 예외."""

    def __init__(self, spec: GraspTargetSpec, cup_obs: Optional[CupObservation] = None):
        super().__init__(spec.reason)
        self.spec = spec
        self.cup_obs = cup_obs


@dataclass(frozen=True)
class MoveStep:
    phase: str  # STANDARD_PHASES 중 하나
    label: str
    servo_deg: Servo
    settle: bool = False  # 집게 닫기/열기 뒤 물체 안정 대기


@dataclass(frozen=True)
class PickPlan:
    target: DetectedObject
    neighbors: Tuple[Obstacle, ...]
    grasp_tip_cm: Tuple[float, float, float]
    open_deg: float
    close_deg: float
    grasp: IKSolution
    pregrasp: IKSolution
    drop: DropPlan
    steps: Tuple[MoveStep, ...]
    strategy_primitive: str = "center_enclose"
    requires_wrist_check: bool = False
    requires_test_lift: bool = False
    profile: str = ""  # 이 계획을 세운 관절 프로필(실행기의 실측 안전 검사·복구 한계도 이것을 쓴다)
    spec: Optional[GraspTargetSpec] = None  # 계획에 쓴 파지 사양(재파지 변형의 출발점). 재배치 계획은 None
    grasp_pad_z_cm: float = 0.0  # 고른 집기 쌍의 패드 중심 목표 z(상향 단계 반영)
    plan_note: str = ""  # 프로필 폴백·전략 폴백 등 계획 경위(로그용)
    regrasp_variant: str = ""  # 재파지 계획이면 쓴 변형 이름


def _check(
    label: str,
    a: Sequence[float],
    b: Sequence[float],
    neighbors: Sequence[Obstacle],
    profile: str,
    *,
    pad_floor_cm: Optional[float] = None,
    steps: int = 31,
) -> None:
    rep = _check_segment_memo(a, b, neighbors, steps, profile, pad_floor_cm)
    if not rep.ok:
        raise PlanError(f"{label}: {rep.reason}")


# 구간 안전 검사 결과 기억: 계획 탐색은 같은 열린 자세를 닫힘 상대만 바꿔 가며 반복 검사한다.
# 2026-12-12 녹화 장면 재현(누운 요플레 + 이웃 비닐): check_segment 18,062회 중 고유 입력 1,684개(중복 91%).
# 입력(관절값 원값·이웃 원기둥·표본 수·프로필·바닥 하한·검사 함수)이 같으면 결과도 같으므로 판단은 바뀌지 않는다.
_SEG_MEMO: "OrderedDict[tuple, Any]" = OrderedDict()
_SEG_MEMO_MAX = 40000


def _check_segment_memo(a, b, neighbors, steps, profile, pad_floor_cm):
    try:
        key = (
            id(check_segment),
            tuple(float(v) for v in a),
            tuple(float(v) for v in b),
            tuple(neighbors),
            int(steps),
            str(profile),
            None if pad_floor_cm is None else float(pad_floor_cm),
        )
        hash(key)
    except TypeError:
        return check_segment(a, b, neighbors=neighbors, steps=steps, profile=profile, pad_floor_cm=pad_floor_cm)
    rep = _SEG_MEMO.get(key)
    if rep is not None:
        _SEG_MEMO.move_to_end(key)
        return rep
    rep = check_segment(a, b, neighbors=neighbors, steps=steps, profile=profile, pad_floor_cm=pad_floor_cm)
    _SEG_MEMO[key] = rep
    if len(_SEG_MEMO) > _SEG_MEMO_MAX:
        _SEG_MEMO.popitem(last=False)
    return rep


def clear_segment_memo() -> None:
    """구간 검사 기억을 비운다(테스트·프로필 설정 재적재용)."""
    _SEG_MEMO.clear()


def _droop_j34_for_load(settings: OrchestratorSettings, shoulder_load: float) -> Tuple[float, float]:
    """실측 고부하 구간(load>=gravity_droop_j234_min_load)에서 config의 J2~J4 복합 처짐 벡터의 J3/J4 성분을 j2_gravity_droop_deg 비율에 맞춰 반환한다."""
    if float(shoulder_load) < float(settings.gravity_droop_j234_min_load):
        return (0.0, 0.0)
    j2_ref = float(settings.gravity_droop_j234_deg[0])
    scale = float(settings.j2_gravity_droop_deg) / j2_ref if abs(j2_ref) > 1e-6 else 1.0
    return (
        float(settings.gravity_droop_j234_deg[1]) * scale,
        float(settings.gravity_droop_j234_deg[2]) * scale,
    )


def _drooped_pose(q: Servo, dj2_deg: float, dj34_deg: Tuple[float, float] = (0.0, 0.0)) -> Servo:
    return (
        float(q[0]),
        float(q[1]) + float(dj2_deg),
        float(q[2]) + float(dj34_deg[0]),
        float(q[3]) + float(dj34_deg[1]),
        float(q[4]),
        float(q[5]),
    )


def _plan_close_path(
    open_q: Servo,
    closed_q: Servo,
    neighbors: Sequence[Obstacle],
    profile: str,
    solve_mid: Optional[Callable[[], Optional[IKSolution]]],
    droop_deg: float,
    *,
    droop_j34_deg: Tuple[float, float] = (0.0, 0.0),
    check_fn: Callable[..., None] = _check,
) -> Optional[Servo]:
    """열린 집기 자세 → (중간 닫기) → 닫힘 자세 닫기 경로를 검사하고 중간 닫기 자세(없으면 None)를 돌려준다.

    비닐 단축 정렬 분기와 일반 분기가 같은 규칙을 쓴다(통과 못 하면 PlanError → 호출부가 다음 후보로 넘어감).
      1) 두 자세 단독 안전 검사
      2) 닫기 보상 구간 바닥 여유(CLOSE_SEG_MIN_PAD_LOW_CM)
      3) 실기 처짐 구간: 열린 자세(및 중간 닫기 경유 시 중간 닫기 자세)가 실측 처짐만큼 처진 실측에서
         다음 닫기 목표까지(서버가 실측 시작점으로 검사하는 경로)
    2)·3)이 바닥 여유로 막히면 `solve_mid`(J6 변화가 CLOSE_COMP_MIDPOINT_MIN_DELTA_DEG 초과일 때만 주어짐)의 중간 닫기
    자세를 경유해 다시 검사한다.
    """
    check_fn("집기 자세(열림)", open_q, open_q, neighbors, profile, steps=1)
    check_fn("집기 자세(닫힘)", closed_q, closed_q, neighbors, profile, steps=1)
    drooped_open = _drooped_pose(open_q, droop_deg, droop_j34_deg)
    try:
        check_fn("집게 닫기(보상)", open_q, closed_q, neighbors, profile, pad_floor_cm=CLOSE_SEG_MIN_PAD_LOW_CM)
        check_fn("처짐 시작→집게 닫기", drooped_open, closed_q, neighbors, profile)
        return None
    except PlanError as exc:
        if solve_mid is None or "바닥 여유 위반" not in str(exc):
            raise
        mid_cand = solve_mid()
        if mid_cand is None:
            raise
    mid_q = tuple(mid_cand.servo_deg)
    drooped_mid = _drooped_pose(mid_q, droop_deg, droop_j34_deg)
    check_fn("집게 중간 닫기(1/2)", open_q, mid_q, neighbors, profile, pad_floor_cm=CLOSE_SEG_MIN_PAD_LOW_CM)
    check_fn("집게 마무리 닫기(2/2)", mid_q, closed_q, neighbors, profile, pad_floor_cm=CLOSE_SEG_MIN_PAD_LOW_CM)
    check_fn("처짐 시작→집게 중간 닫기", drooped_open, mid_q, neighbors, profile)
    check_fn("처짐 중간→집게 마무리 닫기", drooped_mid, closed_q, neighbors, profile)
    return mid_q


def move_ms(prev: Sequence[float], goal: Sequence[float], settings: OrchestratorSettings) -> int:
    """서버 속도 규칙: max(move_min_ms, ceil(최대 Δ° × ms_per_deg) + move_extra_ms)."""
    delta = max(abs(float(a) - float(b)) for a, b in zip(prev, goal))
    return max(settings.move_min_ms, int(math.ceil(delta * settings.ms_per_deg)) + settings.move_extra_ms)

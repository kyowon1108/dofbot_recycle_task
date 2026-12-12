"""현재 알고리즘을 호출하는 실기 단계. 계획기나 판정기의 내부를 복제하지 않는다."""

from __future__ import annotations

from collections.abc import Callable, Sequence, Set
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .catalog import EXECUTION, GRASP, MATERIAL, PERCEPTION, PLACEMENT, SELECTION, VERIFICATION

if TYPE_CHECKING:
    from ..ik_pair_solver import _Chosen
    from ..plan_types import PickPlan
    from ..stage_execute import PickResult
    from ..vision_bridge import DetectedObject


class PerceptionStage:
    info = PERCEPTION

    def run(self, observe: Callable[[], Sequence[DetectedObject]]) -> list[DetectedObject]:
        return list(observe())


class MaterialStage:
    info = MATERIAL

    def run(self, resolve_and_rank: Callable[[], list[DetectedObject]]) -> list[DetectedObject]:
        """재질 판정과 순위가 결합된 기존 선택 호출을 한 번만 실행한다."""
        return resolve_and_rank()


@dataclass(frozen=True, slots=True)
class SelectionMemory[Key]:
    unplannable: Set[Key]
    missed: Set[Key]
    abandoned: Set[Key]


class SelectionStage:
    info = SELECTION

    def run[Key](
        self,
        ranked: Sequence[DetectedObject],
        memory: SelectionMemory[Key],
        key: Callable[[DetectedObject], Key],
    ) -> tuple[list[DetectedObject], list[DetectedObject]]:
        """기존 순위를 유지하며 판에서 기억하는 제외·재시도 규칙을 적용한다."""
        all_candidates = [c for c in ranked if key(c) not in memory.unplannable and key(c) not in memory.missed]
        current = [c for c in all_candidates if key(c) not in memory.abandoned] or all_candidates
        return all_candidates, current


class GraspPlanStage:
    info = GRASP

    def run(self, plan_first: Callable[[], PickPlan | None]) -> PickPlan | None:
        return plan_first()


class PlacementPlanStage:
    info = PLACEMENT

    def run(self, choose_with_drop: Callable[[], _Chosen]) -> _Chosen:
        """기존 후보 평가가 plan_center_drop을 호출하고, 불통이면 같은 탐색 안에서 다음 후보를 본다."""
        return choose_with_drop()


class ExecutionStage:
    info = EXECUTION

    def run(
        self,
        execute: Callable[[PickPlan, Sequence[float], float], PickResult],
        plan: PickPlan,
        start: Sequence[float],
        deadline: float,
    ) -> PickResult:
        return execute(plan, start, deadline)


class VerificationStage:
    info = VERIFICATION

    def run(self, check_arrival: Callable[[PickPlan], bool], plan: PickPlan) -> bool:
        return bool(check_arrival(plan))


@dataclass(frozen=True, slots=True)
class RoundPipeline:
    perception: PerceptionStage = PerceptionStage()
    material: MaterialStage = MaterialStage()
    selection: SelectionStage = SelectionStage()
    grasp: GraspPlanStage = GraspPlanStage()
    placement: PlacementPlanStage = PlacementPlanStage()
    execution: ExecutionStage = ExecutionStage()
    verification: VerificationStage = VerificationStage()


PIPELINE = RoundPipeline()

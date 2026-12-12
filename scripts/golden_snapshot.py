# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pydantic>=2", "typer"]
# ///
# 실행: 지정 Mac Python에서 PYTHONPATH=src python scripts/golden_snapshot.py --help
"""선택·계획 및 모의 판의 오프라인 골든 계약. 좌표는 cm, 각도는 도, 시간은 s/ms."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Final, assert_never

import numpy as np
import typer
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from dofbot_hybrid.arm_ports import MoveAck, SimulatedArm
from dofbot_hybrid.live_detector import CupObservation, analyze_cup_observation
from dofbot_hybrid.orch_settings import OrchestratorSettings, load_orchestrator_settings
from dofbot_hybrid.round_runner import OracleOrchestrator, _RoundMemory
from dofbot_hybrid.stage_plan import PickPlan
from dofbot_hybrid.stage_select import RoundVLMInputs, select_candidates
from dofbot_hybrid.vision_bridge import DetectedObject, LocalVLMClassifier, MaterialLabel, VisionBridge, VLMResult
from dofbot_hybrid.vlm_visual_prompt import VisualInputs

ARTIFACTS: Final = Path(__file__).resolve().parents[1] / "experiments" / "20261210_oop_refactor"
BASELINE: Final = ARTIFACTS / "golden_baseline.json"
JSON_VALUE: Final = TypeAdapter(JsonValue)
app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


class Fixture(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LatentAnswer(Fixture):
    material: MaterialLabel
    mahalanobis: float = 0.0
    is_ood: bool = False
    is_bg_fp: bool = False
    probs_mat: dict[str, float]


class Scene(Fixture):
    source: str
    objects: tuple[str, ...]
    remaining_s: float = 100.0
    occupied: tuple[str, ...] = ()
    on_sheets: dict[str, str] = {}
    footprints: dict[int, tuple[tuple[float, float], ...]] = {}
    vlm: dict[int, MaterialLabel] = {}
    latent: dict[int, LatentAnswer] = {}
    other_policy: str = "allow"
    reposition: bool = True


class Round(Fixture):
    objects: tuple[str, ...]
    n_objects: int | None
    first_vision_remaining_s: float | None = None
    fail_first_verification: bool = False
    disconnected_at: int | None = None


class Cases(Fixture):
    objects: dict[str, DetectedObject]
    scenes: dict[str, Scene]
    rounds: dict[str, Round]


class FixedVLM(LocalVLMClassifier):
    """크롭에 담긴 물체 ID로만 판정하고, 생산 브리지가 호출·우회를 결정한다."""

    def __init__(self, scene: Scene) -> None:
        super().__init__()
        self.answers = scene.vlm
        self.calls: list[int] = []

    def classify_crop(self, image_bgr: np.ndarray, hint: str = "") -> VLMResult:
        track_id = int(image_bgr[0, 0, 0])
        self.calls.append(track_id)
        answer = self.answers[track_id]
        return VLMResult(answer, answer, 0.87, 0.0, "local_vlm")


def plan_snapshot(plan: PickPlan | None) -> JsonValue:
    if plan is None:
        return None
    return {
        "target": asdict(plan.target), "strategy": plan.strategy_primitive, "profile": plan.profile,
        "note": plan.plan_note, "grasp_tip_cm": plan.grasp_tip_cm, "grasp_pad_z_cm": plan.grasp_pad_z_cm,
        "open_deg": plan.open_deg, "close_deg": plan.close_deg, "grasp_servo_deg": plan.grasp.servo_deg,
        "pregrasp_servo_deg": plan.pregrasp.servo_deg,
        "requires_wrist_check": plan.requires_wrist_check, "requires_test_lift": plan.requires_test_lift,
        "regrasp_variant": plan.regrasp_variant, "waypoints": [asdict(step) for step in plan.steps],
        "drop": asdict(plan.drop),
    }


def snapshot_scene(scene: Scene, cases: Cases, settings: OrchestratorSettings) -> JsonValue:
    objects: list[DetectedObject] = []
    for key in scene.objects:
        obj = cases.objects[key]
        if key in scene.on_sheets:
            x, y = settings.sheet_centers_cm[scene.on_sheets[key]]
            obj = replace(obj, x_cm=x, y_cm=y)
        objects.append(obj)
    vlm = FixedVLM(scene)
    bridge = VisionBridge(vlm_classifier=vlm)

    def crop(obj: DetectedObject) -> np.ndarray:
        return np.full((12, 12, 3), obj.track_id, dtype=np.uint8)

    def context(obj: DetectedObject) -> RoundVLMInputs:
        return RoundVLMInputs(VisualInputs(crop(obj)), obj.material, obj.confidence, latent=scene.latent.get(obj.track_id))

    def footprint(obj: DetectedObject) -> tuple[tuple[float, float], ...] | None:
        return scene.footprints.get(obj.track_id)

    def cup(obj: DetectedObject) -> CupObservation | None:
        return analyze_cup_observation(obj, points) if (points := footprint(obj)) is not None else None

    selection_notes: list[str] = []
    candidates = select_candidates(
        objects, settings, bridge=bridge, crop_fn=crop, log=selection_notes, vlm_cache={},
        footprint_fn=footprint, placed_materials=set(scene.occupied), vlm_other_policy=scene.other_policy,
        vlm_context_fn=context,
    )
    if set(vlm.calls) - scene.vlm.keys():
        raise UnexpectedVLMCall(vlm.calls)
    orch = OracleOrchestrator(
        SimulatedArm(settings.park_pose_deg, time_scale=0), lambda: objects, settings=settings,
        allow_rim_pinch=True, allow_reposition=scene.reposition, footprint_fn=footprint, cup_obs_fn=cup,
    )
    plan = orch._plan_first_feasible(candidates, objects, settings.park_pose_deg, _RoundMemory(),
                                     remaining_s=scene.remaining_s)
    return {
        "candidate_order": [asdict(obj) for obj in candidates], "selection_notes": selection_notes,
        "vlm_calls": vlm.calls, "planning_notes": orch.log, "plan": plan_snapshot(plan),
        "status": "계획 완료" if plan is not None else ("계획 가능한 대상 없음" if candidates else "남은 대상 없음"),
    }


class UnexpectedVLMCall(RuntimeError):
    """고정 입력에 정의하지 않은 분류 호출이 들어왔다."""


class FakeClock:
    """가상 명령 및 대기 시간만 누적한다. CPU 실행 시간은 포함하지 않는다."""

    def __init__(self) -> None:
        self.elapsed_s = 0.0

    def __call__(self) -> float:
        return self.elapsed_s

    def advance(self, seconds: float) -> None:
        self.elapsed_s += seconds


def snapshot_round(case: Round, cases: Cases) -> JsonValue:
    settings = load_orchestrator_settings(n_objects=case.n_objects)
    clock = FakeClock()
    objects = {cases.objects[key].track_id: cases.objects[key] for key in case.objects}
    attempts: list[int] = []
    vision_calls = 0

    class TimedArm(SimulatedArm):
        def move(self, servo_deg: Sequence[float], ms: int) -> MoveAck:
            ack = super().move(servo_deg, ms)
            clock.advance(ms / 1000)
            return ack

    def vision() -> list[DetectedObject]:
        nonlocal vision_calls
        if vision_calls == 0 and case.first_vision_remaining_s is not None:
            clock.advance(settings.time_limit_s - case.first_vision_remaining_s)
        vision_calls += 1
        return list(objects.values())

    def verify(plan: PickPlan) -> bool:
        attempts.append(plan.target.track_id)
        if case.fail_first_verification and len(attempts) == 1:
            return False
        objects.pop(plan.target.track_id)
        return True

    faults = {} if case.disconnected_at is None else {case.disconnected_at: {"exc": ConnectionRefusedError("모의 서버 불통")}}
    arm = TimedArm(settings.park_pose_deg, time_scale=0, faults=faults)
    orch = OracleOrchestrator(arm, vision, settings=settings, success_fn=verify, clock=clock, sleep=clock.advance)
    result = orch.run_round()
    picks = [
        {**asdict(replace(pick, plan=None)), "plan": plan_snapshot(pick.plan)}
        for pick in result.picks
    ]
    return {
        "n_objects": len(case.objects), "time_limit_s": settings.time_limit_s, "max_picks": settings.max_picks,
        "elapsed_s": result.elapsed_s, "stop_reason": result.stop_reason, "log": result.log,
        "attempt_order": [pick.track_id for pick in result.picks], "picks": picks, "n_success": result.n_success,
        "vision_calls": vision_calls, "arm_commands": arm.commands,
    }


def snapshot() -> JsonValue:
    raw = (ARTIFACTS / "golden_cases.json").read_bytes()
    cases = Cases.model_validate_json(raw)
    settings = load_orchestrator_settings()
    return normalize({
        "schema": 1, "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "planning": {name: snapshot_scene(case, cases, settings) for name, case in sorted(cases.scenes.items())},
        "rounds": {name: snapshot_round(case, cases) for name, case in sorted(cases.rounds.items())},
    })


type SnapshotValue = None | bool | int | float | str | dict[str, SnapshotValue] | list[SnapshotValue] | tuple[SnapshotValue, ...]


def normalize(value: SnapshotValue) -> JsonValue:
    """모든 실수는 Python round(값, 3)를 쓰며 -0.0은 0.0으로 통일한다."""
    match value:
        case float():
            return round(value, 3) or 0.0
        case dict():
            return {key: normalize(item) for key, item in value.items()}
        case list() | tuple():
            return [normalize(item) for item in value]
        case None | str() | bool() | int():
            return value
        case unreachable:
            assert_never(unreachable)


def canonical(value: JsonValue) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def first_difference(expected: JsonValue, actual: JsonValue, path: str = "$") -> str | None:
    """키 순서와 공백을 제외한 정규 JSON에서 결정 순서상 첫 차이를 찾는다."""
    match expected, actual:  # noqa: MATCH_OK — 서로 다른 타입과 단일 값을 마지막 분기에서 직렬화 비교한다.
        case dict(), dict():
            for key in sorted(expected.keys() | actual.keys()):
                child = f"{path}.{key}"
                if key not in expected or key not in actual:
                    return f"{child}: {'현재 값 누락' if key in expected else '기준 값 누락'}"
                if (diff := first_difference(expected[key], actual[key], child)) is not None:
                    return diff
        case list(), list():
            for index, (left, right) in enumerate(zip(expected, actual)):
                if (diff := first_difference(left, right, f"{path}[{index}]")) is not None:
                    return diff
            if len(expected) != len(actual):
                return f"{path}[{min(len(expected), len(actual))}]: 배열 길이 {len(expected)} → {len(actual)}"
        case _:
            if canonical(expected) != canonical(actual):
                return f"{path}: 기준={expected!r}, 현재={actual!r}"
    return None


def compare(path: Path, actual: JsonValue) -> str | None:
    expected = JSON_VALUE.validate_json(path.read_bytes())
    return None if canonical(expected) == canonical(actual) else first_difference(expected, actual)


@app.command()
def main(
    record: Path | None = typer.Option(None, "--record", help="기준 JSON 기록"),
    baseline: Path | None = typer.Option(None, "--compare", help="기준 JSON과 비교"),
) -> None:
    """고정 장면의 동작 골든을 기록하거나 비교한다."""
    if (record is None) == (baseline is None):
        raise typer.BadParameter("--record 또는 --compare 중 하나만 지정하세요.")
    current = snapshot()
    if record is not None:
        record.write_bytes(canonical(current))
        typer.echo(f"기록: {record}")
    elif baseline is not None:
        if (diff := compare(baseline, current)) is not None:
            typer.echo(f"불일치: {diff}", err=True)
            raise typer.Exit(1)
        typer.echo(f"일치: {baseline}")



# 2026-12-11 kindpose: DetectedObject에 기본값 kind=""가 추가돼 기존 골든과 대조할 때만 빈 kind를 뺀다.
def legacy_shape(value: JsonValue) -> JsonValue:
    """기존 DetectedObject 직렬화에 없던 기본 kind만 제외한다."""
    match value:
        case dict() as mapping:
            detected = {"track_id", "material", "x_cm", "y_cm", "width_cm", "length_cm", "height_cm"} <= mapping.keys()
            return {
                key: legacy_shape(item) for key, item in mapping.items()
                if not (detected and key == "kind" and item == "")
            }
        case list() as items:
            return [legacy_shape(item) for item in items]
        case None | bool() | int() | float() | str():
            return value
        case unreachable:
            assert_never(unreachable)


if __name__ == "__main__":
    app()

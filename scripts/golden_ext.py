# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pydantic>=2", "typer"]
# ///
# 실행: 지정 Mac Python에서 PYTHONPATH=src python scripts/golden_ext.py --help
"""실기 실행·CLI 배선 골든 스냅샷. Mac Python 3.12, cm·도·ms/s, 가짜 포트 전용."""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Final, Literal
from unittest.mock import patch

import typer
from pydantic import JsonValue

from dofbot_hybrid import round_runner
from dofbot_hybrid.arm_ports import HardwareArm, HardwareFrames
from dofbot_hybrid.kinematics import solve_continuous_pitch
from dofbot_hybrid.live_detector import DetectionBatch
from dofbot_hybrid.move_faults import MAX_STEP_RECOVERIES
from dofbot_hybrid.orch_settings import OrchestratorSettings, load_orchestrator_settings
from dofbot_hybrid.placement import plan_center_drop
from dofbot_hybrid.round_runner import OracleOrchestrator
from dofbot_hybrid.stage_execute import PickResult
from dofbot_hybrid.stage_plan import PickPlan, PlanError, plan_pick, plan_pick_with_fallback
from dofbot_hybrid.vision_bridge import DetectedObject

ROOT: Final = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import golden_snapshot, run_real_round  # noqa: E402

PORTS = import_module("experiments.20261210_oop_refactor.golden_ext_ports")
CLI = import_module("experiments.20261210_oop_refactor.golden_ext_cli")
BASELINE: Final = golden_snapshot.ARTIFACTS / "golden_ext_baseline.json"
app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)

# 기존 파지·폴백 시험에서 가져온 고정 관측값. 안전 설정은 변경하지 않는다.
LYING: Final = DetectedObject(1, "plastic", 0.95, 5.9, 20.12, 4.33, 9.0, 3.95, "yolo_v10", "lying", 65.0)
FAR: Final = DetectedObject(2, "paper", 0.9, 0.0, 28.0, 4.8, 5.2, 3.6, "yolo_v10", "mound", 90.0)
PAPER: Final = DetectedObject(3, "paper", 0.99, -7.0, 14.0, 5.2, 4.8, 4.5, "yolo_v10")


@dataclass(frozen=True, slots=True)
class PickCase:
    closes: tuple[Literal["contact", "empty", "lag", "stall"], ...] = ()
    fast: bool = True
    object_budget_s: float | None = None
    wrist: Literal["blank", "missing"] | None = None
    visual: Literal["carry_origin", "drop_miss"] | None = None
    rejected_joints: int = 0
    rejected_stream: bool = False


def result_snapshot(result: PickResult) -> JsonValue:
    return {**asdict(replace(result, plan=None)), "plan": golden_snapshot.plan_snapshot(result.plan)}


def execute_case(case: PickCase, plan: PickPlan, settings: OrchestratorSettings) -> JsonValue:
    """생산 실행 경로와 실제 검사 콜백에 고정 입력을 연결한다."""
    if case.object_budget_s is not None:
        settings = replace(settings, regrasp_object_time_budget_s=case.object_budget_s)
    if case.wrist is not None:
        plan = replace(plan, requires_wrist_check=True)
    descend = next(step for step in plan.steps if step.label == "집기 하강")
    replies = PORTS.Replies(
        closes=case.closes, reject_goal=descend.servo_deg, reject_count=case.rejected_joints,
        wrist=case.wrist or "missing", reject_stream=case.rejected_stream,
    )
    clock = PORTS.FakeClock()
    client = PORTS.FakeClient(settings.park_pose_deg, clock, replies)
    arm_class = HardwareArm if case.fast else PORTS.SequentialArm
    frames = HardwareFrames(client, settings.camera_top, settings.camera_wrist)
    detector = PORTS.FakeDetector(client, ((plan.target,),))
    session = CLI.fake_session(detector, cam_url=CLI.CAM, profile=settings.profile, max_picks=1, use_depth=False)
    session.latest_batch = DetectionBatch([plan.target], {}, {})
    orch = OracleOrchestrator(
        arm_class(client), lambda: [plan.target], frames=frames, settings=settings,
        pre_insert_check_fn=session.pre_insert_check if case.wrist is not None else None,
        carry_check_fn=session.carry_check if case.visual == "carry_origin" else None,
        success_fn=session.after_pick_check if case.visual == "drop_miss" else None,
        clock=clock.monotonic, sleep=clock.sleep,
    )
    with patch.object(run_real_round, "time", clock):
        pick = orch.execute(plan, settings.park_pose_deg)
    return {
        "pick": result_snapshot(pick), "ports": client.trace, "state_reads": client.reads,
        "close_replies": client.closes, "final_deg": client.q, "elapsed_s": clock.now, "log": orch.log,
    }


def deadline_round(remaining_s: float) -> JsonValue:
    """6물체 설정을 통과한 마감 검사. 비전이 시간을 쓴 직후 정상 계획의 실행을 막는다."""
    settings = load_orchestrator_settings(n_objects=6)
    clock = PORTS.FakeClock()
    client = PORTS.FakeClient(settings.park_pose_deg, clock, PORTS.Replies())

    def vision() -> list[DetectedObject]:
        clock.sleep(settings.time_limit_s - remaining_s)
        client.log("vision", tracks=[LYING.track_id])
        return [LYING]

    orch = OracleOrchestrator(HardwareArm(client), vision, settings=settings, clock=clock.monotonic, sleep=clock.sleep)
    with patch.object(round_runner, "time", clock):
        result = orch.run_round()
    return {
        "time_limit_s": settings.time_limit_s, "max_picks": settings.max_picks, "stop_reason": result.stop_reason,
        "picks": [result_snapshot(pick) for pick in result.picks], "ports": client.trace,
        "state_reads": client.reads, "elapsed_s": result.elapsed_s, "n_success": result.n_success, "log": result.log,
    }


def profile_case(settings: OrchestratorSettings) -> JsonValue:
    """폴백 계획 자체 및 기본 서버 등가 검사의 거절 문자열을 관찰한다."""
    try:
        plan = plan_pick_with_fallback(FAR, [FAR], settings.park_pose_deg, settings)
    except PlanError as exc:
        return {"plan": None, "reason": str(exc)}
    return {"plan": golden_snapshot.plan_snapshot(plan), "reason": ""}


def polar_case(settings: OrchestratorSettings) -> JsonValue:
    """기존 polar_j1 테스트의 같은 반경·높이 조건에서 실제 놓기 IK를 호출한다."""
    radius = math.hypot(*settings.sheet_centers_cm["vinyl"])
    angle = math.radians(150.0)
    grasp = solve_continuous_pitch(
        radius * math.cos(angle), radius * math.sin(angle), 1.2, profile=settings.profile, gripper_deg=120.0,
    )
    if grasp is None:
        return {"grasp": None, "drop": None}
    drop = plan_center_drop("vinyl", grasp.servo_deg, neighbors=(), profile=settings.profile, drop_above_grasp_tip_cm=0.0)
    return {"grasp": grasp.servo_deg, "drop": asdict(drop)}


def snapshot() -> JsonValue:
    """정규 JSON 계약을 생산 코드로 다시 계산한다. 외부 네트워크 호출은 금지한다."""
    with patch("socket.socket.connect", side_effect=AssertionError("골든 확장에서 소켓 연결 금지")), \
         patch("socket.socket.connect_ex", side_effect=AssertionError("골든 확장에서 소켓 연결 금지")):
        settings = load_orchestrator_settings()
        plan = plan_pick(LYING, [LYING], settings.park_pose_deg, settings)
        cases = {
            "fast_ok": PickCase(),
            "sequential_ok": PickCase(fast=False),
            "empty_regrasp_ok": PickCase(closes=("lag", "contact")),
            "empty_regrasp_attempts_exhausted": PickCase(closes=("empty", "empty")),
            "empty_regrasp_time_exhausted": PickCase(closes=("empty",), object_budget_s=0.5),
            "j6_stall_recovers": PickCase(closes=("stall", "contact")),
            "j6_stall_retreats": PickCase(closes=("stall", "stall")),
            "wrist_blank_aborts": PickCase(wrist="blank"),
            "wrist_missing_continues": PickCase(wrist="missing"),
            "carry_check_fails": PickCase(visual="carry_origin"),
            "after_pick_fails": PickCase(visual="drop_miss"),
            "joints_recovery_succeeds": PickCase(rejected_joints=1),
            "joints_recovery_exhausted": PickCase(rejected_joints=MAX_STEP_RECOVERIES + 1),
            "stream_rejected_to_joints": PickCase(rejected_stream=True),
        }
        return golden_snapshot.normalize({
            "schema": 1, "execution": {name: execute_case(case, plan, settings) for name, case in cases.items()},
            "planning": {
                "profile_fallback_allowed": profile_case(replace(
                    settings, profile_fallback_server_check_profile=settings.profile_fallbacks[0],
                )),
                "profile_fallback_rejected": profile_case(settings),
                "polar_j1": polar_case(settings),
            },
            "rounds": {"six_endgame": deadline_round(5.0), "six_deadline": deadline_round(0.0)},
            "cli": {"parse_args": CLI.parsed_matrix(), "main": CLI.run_cli(LYING, PAPER)},
        })


@app.command()
def main(
    record: Path | None = typer.Option(None, "--record", help="분리 작업 트리에서 기준 JSON 기록"),
    baseline: Path | None = typer.Option(None, "--compare", help="기준 JSON과 비교"),
) -> None:
    """실기 경로의 네트워크 없는 확장 골든을 기록하거나 비교한다."""
    if (record is None) == (baseline is None):
        raise typer.BadParameter("--record 또는 --compare 중 하나만 지정하세요.")
    current = snapshot()
    if record is not None:
        record.write_bytes(golden_snapshot.canonical(current))
        typer.echo(f"기록: {record}")
    elif baseline is not None:
        if (diff := golden_snapshot.compare(baseline, current)) is not None:
            typer.echo(f"불일치: {diff}", err=True)
            raise typer.Exit(1)
        typer.echo(f"일치: {baseline}")


if __name__ == "__main__":
    app()

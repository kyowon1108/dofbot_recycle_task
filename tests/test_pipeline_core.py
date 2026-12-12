"""경량 단계의 호출 순서, 로그 격리 및 발표용 출력 회귀."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import replace
from itertools import count
from pathlib import Path
from unittest.mock import patch

import pytest

from dofbot_hybrid.arm_ports import MoveAck, SimulatedArm
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.pipeline import decision_log
from dofbot_hybrid.pipeline.catalog import EDGES, POLICIES, STAGES
from dofbot_hybrid.pipeline.decision_log import NullSink, RoundDecisionLog
from dofbot_hybrid.pipeline.stages import PIPELINE
from dofbot_hybrid.round_runner import OracleOrchestrator, RoundResult
from dofbot_hybrid.vision_bridge import DetectedObject
from scripts import run_real_round

ROOT = Path(__file__).resolve().parents[1]
PAPER = DetectedObject(1, "paper", 0.95, 4.0, 13.0, 5.2, 4.8, 4.5, "yolo_v10", "mound")


class _FastArm(SimulatedArm):
    supports_stream_and_gripper = True

    def move_gripper(self, target_deg: float, ms: int) -> MoveAck:
        current = self.read_state()
        assert current is not None
        return self.move((*current[:5], target_deg), ms)

    def move_stream(
        self, waypoints: Sequence[Sequence[float]], spans: Sequence[int],
        *, tol_deg: float, max_corrections: int, retry: bool,
    ) -> MoveAck:
        ack = MoveAck(True)
        for goal, ms in zip(waypoints, spans, strict=True):
            ack = self.move(goal, ms)
        return ack


class _PartialAckArm(SimulatedArm):
    def move(self, servo_deg: Sequence[float], ms: int) -> MoveAck:
        ack = super().move(servo_deg, ms)
        return replace(ack, raw={"ok": True, "actual_deg": ["불명", *servo_deg[1:]]})


def _sim_round(
    sink: RoundDecisionLog | NullSink, *, arm_cls: type[SimulatedArm] = SimulatedArm,
) -> tuple[RoundResult, list[tuple[tuple[float, ...], int]]]:
    settings = replace(load_orchestrator_settings(), settle_s=0.0)
    arm = arm_cls(settings.park_pose_deg, time_scale=0.0)
    ticks = count()
    orch = OracleOrchestrator(
        arm, lambda: [PAPER], settings=settings, success_fn=lambda _plan: True,
        clock=lambda: float(next(ticks)),
    )
    orch.decision_log = sink
    return orch.run_round(max_picks=1), arm.commands


def test_actual_round_crosses_seven_stages_in_order() -> None:
    seen: list[str] = []

    def watch[**P, R](fn: Callable[P, R], stage_id: str) -> Callable[P, R]:
        def run(*args: P.args, **kwargs: P.kwargs) -> R:
            seen.append(stage_id)
            return fn(*args, **kwargs)
        return run

    stages = (PIPELINE.perception, PIPELINE.material, PIPELINE.selection, PIPELINE.grasp,
              PIPELINE.placement, PIPELINE.execution, PIPELINE.verification)
    with ExitStack() as stack:
        for stage in stages:
            stack.enter_context(patch.object(stage, "run", watch(stage.run, stage.info.stage_id)))
        result, commands = _sim_round(NullSink())

    assert result.n_success == 1 and commands
    assert list(dict.fromkeys(seen)) == [stage.stage_id for stage in STAGES]
    assert seen.count("material") == 1


@pytest.mark.parametrize("arm_cls", [SimulatedArm, _FastArm], ids=["sequential", "fast"])
def test_trace_on_and_off_keep_result_and_commands(tmp_path: Path, arm_cls: type[SimulatedArm]) -> None:
    decisions = RoundDecisionLog()
    with_trace, traced_commands = _sim_round(decisions, arm_cls=arm_cls)
    without_trace, commands = _sim_round(NullSink(), arm_cls=arm_cls)
    assert with_trace == without_trace
    assert traced_commands == commands
    assert not list(tmp_path.iterdir())

    decisions.write(tmp_path)
    [log_path] = tmp_path.iterdir()
    data = json.loads(log_path.read_text())
    assert data["round_meta"]["stop_reason"] == with_trace.stop_reason
    [attempt] = data["attempts"]
    assert attempt["selection"]["rank"] == 1
    assert attempt["material"]["selected"]["material"] == "paper"
    assert attempt["grasp"]["strategy"] == with_trace.picks[0].plan.strategy_primitive
    assert attempt["placement"]["method"] == with_trace.picks[0].plan.drop.method
    assert attempt["execution"]["phases"] == ["approach", "grasp", "lift", "carry", "drop", "retreat"]
    assert any("actual_j6_deg" in row for row in attempt["policy_results"])
    assert attempt["verification"]["success"]
    assert attempt["episode_dir"] is None
    assert attempt["elapsed_s"] >= 0

    report = _describe("--round", str(log_path))
    assert all(f"{i}." in report for i in range(1, 7))
    assert "도착 확인" in _describe("--format", "markdown")


def test_unusable_actual_angles_do_not_change_a_successful_move() -> None:
    trace = RoundDecisionLog()
    with_trace = _sim_round(trace, arm_cls=_PartialAckArm)
    assert with_trace[0].n_success == 1
    assert with_trace == _sim_round(NullSink(), arm_cls=_PartialAckArm)


def test_log_write_failure_never_changes_cli_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    def simulated_run(decisions: RoundDecisionLog) -> int:
        result, _ = _sim_round(decisions)
        assert result.n_success == 1
        return 2

    def fail_replace(_src: Path, _dst: Path) -> None:
        raise OSError("모의 저장 실패")

    monkeypatch.setattr(run_real_round, "ROUND_DECISIONS_PATH", tmp_path)
    monkeypatch.setattr(run_real_round, "_run_real_round", simulated_run)
    monkeypatch.setattr(decision_log.os, "replace", fail_replace)
    assert run_real_round.main() == 2
    assert not list(tmp_path.iterdir())
    assert "판 결정 로그 저장 실패" in caplog.text


def test_unapproved_startup_is_recorded_without_hardware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_real_round, "ROUND_DECISIONS_PATH", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_real_round.py"])
    with patch.object(run_real_round, "HardwareClient") as hardware:
        with pytest.raises(SystemExit, match="실기 팔 구동"):
            run_real_round.main()
        hardware.assert_not_called()
    [log_path] = tmp_path.iterdir()
    data = json.loads(log_path.read_text())
    assert data["attempts"] == []
    assert data["round_meta"]["status"] == "aborted"
    assert data["failures_and_fallbacks"]


def test_policy_registry_is_complete_unique_and_references_live_config() -> None:
    expected = {
        "detect.backend", "detect.latent", "detect.stationary", "material.rejudge", "material.plastic_veto",
        "material.hold_other", "select.sheet_priority", "select.rank", "grasp.strategy", "grasp.profile",
        "grasp.outer_paper", "grasp.reposition", "place.adjacent", "place.compensate", "exec.deadline",
        "exec.wrist", "exec.regrasp", "exec.recovery", "verify.carry", "verify.arrival",
    }
    assert len(POLICIES) == len(expected)
    assert {policy.policy_id for policy in POLICIES} == expected
    assert {policy.stage for policy in POLICIES} == set(STAGES)
    stage_ids = {stage.stage_id for stage in STAGES}
    assert len(stage_ids) == 7
    assert all(source in stage_ids and dest in stage_ids for source, dest, _ in EDGES)
    for policy in POLICIES:
        for path in (policy.key, policy.basis_key):
            value = json.loads((ROOT / "configs" / policy.config).read_text())
            for part in path.split("."):
                assert part in value, (policy.policy_id, path)
                value = value[part]


def _describe(*args: str) -> str:
    return subprocess.check_output(
        [sys.executable, "-I", "-S", str(ROOT / "scripts" / "describe_pipeline.py"), *args],
        cwd=ROOT, text=True,
    )


def test_describe_is_stdlib_only_and_uses_catalog() -> None:
    diagram = _describe("--format", "mermaid")
    assert diagram.startswith("flowchart TD\n")
    assert all(f'{stage.stage_id}["{stage.name}"]' in diagram for stage in STAGES)
    markdown = _describe("--format", "markdown")
    assert all(markdown.count(f"`{policy.policy_id}`") == 1 for policy in POLICIES)


def test_decision_log_record_errors_never_propagate(tmp_path) -> None:
    """기록 메서드 내부 예외는 경고로만 남고 호출자(팔 제어 경로)로 전파되지 않는다."""
    import json as _json

    import numpy as np

    from dofbot_hybrid.pipeline.decision_log import RoundDecisionLog

    log = RoundDecisionLog()
    log._attempt = {"attempt_index": 0, "verification": "깨진 값"}  # 일부러 형식이 틀린 상태
    log._phases = None  # phase()가 내부에서 실패하도록 만든다.
    assert log.phase("집기 하강") is None
    assert log.executed(object()) is None  # 속성이 없는 결과도 예외 없이 무시
    assert log.verification_reason("기본") == "기본"
    log._phases = []
    log._attempt = None
    log.policies.append({"np_bool": np.bool_(True), "np_f32": np.float32(1.5), "pair": (1.0, float("nan"))})
    log.write(tmp_path)
    data = _json.loads((tmp_path / f"{log.round_id}.json").read_text(encoding="utf-8"))
    assert data["policy_results"][-1] == {"np_bool": True, "np_f32": 1.5, "pair": [1.0, None]}

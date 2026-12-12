"""실기 실행·배선 골든 회귀 시험. Mac Python 3.12, cm/도/ms."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scripts import golden_ext, golden_snapshot


def test_extended_hardware_decisions_match_the_pre_refactor_golden() -> None:
    assert (diff := golden_snapshot.compare(golden_ext.BASELINE, golden_snapshot.legacy_shape(golden_ext.snapshot()))) is None, diff


@pytest.mark.parametrize(("case", "success", "failure", "regrasps", "rereads"), [
    ("fast_ok", True, "", 0, 0),
    ("sequential_ok", True, "", 0, 0),
    ("empty_regrasp_ok", True, "", 1, 1),
    ("empty_regrasp_attempts_exhausted", False, "empty_close", 1, 0),
    ("empty_regrasp_time_exhausted", False, "empty_close", 0, 0),
    ("j6_stall_recovers", True, "", 0, 1),
    ("j6_stall_retreats", False, "j6_stall", 0, 1),
    ("wrist_blank_aborts", False, "wrist_blank", 0, 0),
    ("wrist_missing_continues", True, "", 0, 0),
    ("carry_check_fails", False, "empty_close", 0, 0),
    ("after_pick_fails", False, "", 0, 0),
    ("joints_recovery_succeeds", True, "", 0, 1),
    ("joints_recovery_exhausted", False, "step_abort", 0, 2),
    ("stream_rejected_to_joints", True, "", 0, 0),
])
def test_recorded_cases_reach_intended_branches(
    case: str, success: bool, failure: str, regrasps: int, rereads: int,
) -> None:
    row = json.loads(golden_ext.BASELINE.read_bytes())["execution"][case]
    result = row["pick"]
    assert (result["success"], result["failure_mode"], result["regrasps"], row["state_reads"]) == (
        success, failure, regrasps, rereads,
    )
    assert row["state_reads"] == sum(e["kind"] == "state" for e in row["ports"])


def test_recorded_main_reaches_pick_and_drop_with_material_filter_and_cleanup() -> None:
    main = json.loads(golden_ext.BASELINE.read_bytes())["cli"]["main"]
    assert main["exit_code"] == 0
    assert main["messages"][0] == {"n_objects": 6, "time_limit_s": 360.0, "max_picks": 6}
    assert [(pick["material"], pick["success"]) for pick in main["messages"][-1]["picks"]] == [("plastic", True)]
    assert [event["stage_policy"] for event in main["ports"] if event["kind"] == "speed_config"] == ["off", "risk"]
    assert main["ports"][0]["kind"] == "unapproved_exit"
    assert {event["kind"] for event in main["ports"]} >= {"joints", "gripper", "stream", "detector_close"}


def test_recorded_planner_and_deadlines_reach_intended_branches() -> None:
    baseline = json.loads(golden_ext.BASELINE.read_bytes())
    assert baseline["planning"]["profile_fallback_allowed"]["plan"]["profile"] == "extended_verified"
    assert "서버 등가 검사" in baseline["planning"]["profile_fallback_rejected"]["reason"]
    assert baseline["planning"]["polar_j1"]["drop"]["method"] == "polar_j1"
    for key, elapsed in (("six_endgame", 355.0), ("six_deadline", 360.0)):
        row = baseline["rounds"][key]
        assert row["time_limit_s"] == 360.0 and row["elapsed_s"] == elapsed
        assert all(event["kind"] not in {"joints", "gripper", "stream"} for event in row["ports"])


def test_cli_nonzero_prints_first_command_difference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = tmp_path / "command.json"
    baseline.write_bytes(b'{"ports":[{"duration_ms":1},{"duration_ms":2}]}')
    monkeypatch.setattr(golden_ext, "snapshot", lambda: {"ports": [{"duration_ms": 2}, {"duration_ms": 3}]})

    result = CliRunner().invoke(golden_ext.app, ["--compare", str(baseline)])

    assert result.exit_code == 1
    assert "$.ports[0].duration_ms" in result.stderr
    assert "$.ports[1].duration_ms" not in result.stderr

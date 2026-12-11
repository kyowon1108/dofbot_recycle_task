"""오프라인 골든 회귀 시험. Mac Python 3.12, 스냅샷 좌표 cm·각도 도."""

from importlib import import_module
from pathlib import Path

import pytest
from pydantic import JsonValue
from typer.testing import CliRunner

from scripts import golden_snapshot
from scripts.golden_snapshot import BASELINE, compare, first_difference, snapshot


def test_selection_planning_and_simulated_rounds_match_golden() -> None:
    assert (diff := compare(BASELINE, golden_snapshot.legacy_shape(snapshot()))) is None, diff


@pytest.mark.parametrize(("expected", "actual", "path"), [
    ({"waypoints": [{"servo_deg": [10.0, 20.0]}]},
     {"waypoints": [{"servo_deg": [10.0, 20.001]}]}, "$.waypoints[0].servo_deg[1]"),
    ({"attempt_order": [1, 2]}, {"attempt_order": [2, 1]}, "$.attempt_order[0]"),
    ({"picks": [1]}, {"picks": []}, "$.picks[0]"),
    ({"plan": {"strategy": "edge_pinch"}}, {"plan": {}}, "$.plan.strategy"),
    ({"goal": 1}, {"goal": 1.0}, "$.goal"),
])
def test_first_difference_pinpoints_changed_decision(expected: JsonValue, actual: JsonValue, path: str) -> None:
    assert (diff := first_difference(expected, actual)) is not None
    assert diff.split(":", 1)[0] == path


def test_cli_mismatch_exits_one_and_prints_first_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = tmp_path / "altered.json"
    baseline.write_bytes(b'{"plan":{"close_deg":90.0,"open_deg":41.0}}')
    monkeypatch.setattr(golden_snapshot, "snapshot", lambda: {"plan": {"close_deg": 91.0, "open_deg": 40.0}})

    result = CliRunner().invoke(golden_snapshot.app, ["--compare", str(baseline)])

    assert result.exit_code == 1
    assert "$.plan.close_deg" in result.stderr
    assert "$.plan.open_deg" not in result.stderr


@pytest.mark.slow
def test_local_recognition_matches_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    from _ribbon_pose_pin import pinned_ribbon_pose
    from dofbot_hybrid import live_detector
    from dofbot_hybrid.config import PACKAGE_ROOT

    recognition = import_module("experiments.20261210_oop_refactor.golden_recognition")
    # 이 골든은 재질 전용 v13을 고정한다. 운영 기본 모델 교체로 기준선을 다시 쓰지 않는다.
    v13 = PACKAGE_ROOT / "models/yolo/seg26m_v13_oblique_best.pt"
    if not v13.is_file():
        pytest.skip(f"골든 v13 가중치 없음: {v13}")
    monkeypatch.setattr(live_detector, "default_yolo_weights", lambda: v13)
    try:
        # 고정 프레임(2026-12-07 18:43 ~ 12-09)은 옛 직하방 보정 시절 사진이다(2026-12-10 23:54 비스듬 재보정 이전).
        with pinned_ribbon_pose():
            current = recognition.snapshot_recognition()
    except recognition.RecognitionUnavailable as exc:
        pytest.skip(str(exc))
    assert (diff := compare(recognition.BASELINE, current)) is None, diff

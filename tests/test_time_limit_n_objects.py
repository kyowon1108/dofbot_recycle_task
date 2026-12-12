"""물체 수 기반 판 시간 한도 시험(2026-12-02 공지: object당 1분). 팔·Pi 접속 없음."""

from __future__ import annotations

import importlib.util
import os
import urllib.request

import pytest

from dofbot_hybrid.config import PACKAGE_ROOT, load_task_spec
from dofbot_hybrid.orch_settings import load_orchestrator_settings, round_time_limit_s, task_n_objects

SCRIPT = PACKAGE_ROOT / "scripts" / "run_real_round.py"


@pytest.fixture(scope="module")
def rrr():
    """스크립트를 모듈로 불러오고 모듈 수준의 프록시 변수 제거·urllib opener 설치를 되돌린다."""
    saved_env = dict(os.environ)
    saved_opener = urllib.request._opener  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location("run_real_round_time_limit_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    os.environ.clear()
    os.environ.update(saved_env)
    urllib.request.install_opener(saved_opener)


def test_task_spec_per_object_rule() -> None:
    task = load_task_spec()
    assert task["time_limit_per_object_s"] == 60.0
    assert task["default_n_objects"] == 3
    assert "time_limit_s" not in task  # 고정 180s 키를 다시 두지 않는다(물체 수와 어긋남)


@pytest.mark.parametrize(("n", "expected_s"), [(None, 180.0), (3, 180.0), (6, 360.0), (1, 60.0)])
def test_round_time_limit_scales_with_objects(n, expected_s) -> None:
    task = load_task_spec()
    assert round_time_limit_s(task, n) == expected_s
    st = load_orchestrator_settings(n_objects=n)
    assert st.time_limit_s == expected_s
    assert st.max_picks == task_n_objects(task, n)


def test_invalid_object_count_rejected() -> None:
    with pytest.raises(ValueError):
        task_n_objects(load_task_spec(), 0)


def test_cli_default_is_small_set(rrr) -> None:
    args = rrr._parse_args(["--approved"])
    assert (args.n_objects, args.max_picks) == (3, 3)


def test_cli_six_objects_sets_picks(rrr) -> None:
    args = rrr._parse_args(["--approved", "--n-objects", "6"])
    assert (args.n_objects, args.max_picks) == (6, 6)


def test_cli_max_picks_override_keeps_time_basis(rrr) -> None:
    # --max-picks만 주면 시간 한도는 기본 물체 수(3개 180s)를 따른다(연속 루프 하네스 동작 유지).
    args = rrr._parse_args(["--approved", "--max-picks", "2"])
    assert (args.n_objects, args.max_picks) == (3, 2)


def test_cli_rejects_zero_objects(rrr) -> None:
    with pytest.raises(SystemExit):
        rrr._parse_args(["--approved", "--n-objects", "0"])

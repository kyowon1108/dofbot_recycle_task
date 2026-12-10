"""run_real_round.py `--latent` 인자 파싱·분류기 로드/예열 폴백 시험(팔·Pi 접속 없음, 모델 로드 없음)."""

from __future__ import annotations

import importlib.util
import os
import urllib.request
from typing import Any

import pytest

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config
from dofbot_hybrid.latent_classifier import LATENT_MODES

SCRIPT = PACKAGE_ROOT / "scripts" / "run_real_round.py"


@pytest.fixture(scope="module")
def rrr():
    """스크립트를 모듈로 불러온다. 모듈 수준의 프록시 변수 제거·urllib opener 설치를 테스트 뒤 되돌린다."""
    saved_env = dict(os.environ)
    saved_opener = urllib.request._opener  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location("run_real_round_latent_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    os.environ.clear()
    os.environ.update(saved_env)
    urllib.request.install_opener(saved_opener)


def test_latent_default_comes_from_vision_config(rrr) -> None:
    args = rrr._parse_args(["--approved"])
    expected = load_json_config("vision.json").get("latent", {}).get("mode", "shadow")
    assert args.latent == expected
    assert args.latent in LATENT_MODES


def test_latent_config_default_is_shadow() -> None:
    assert load_json_config("vision.json")["latent"]["mode"] == "assist"


@pytest.mark.parametrize("mode", LATENT_MODES)
def test_latent_flag_overrides_config(rrr, mode: str) -> None:
    assert rrr._parse_args(["--approved", "--latent", mode]).latent == mode


def test_latent_flag_rejects_unknown_value(rrr) -> None:
    with pytest.raises(SystemExit):
        rrr._parse_args(["--approved", "--latent", "force"])


def test_missing_latent_block_defaults_to_shadow(rrr, monkeypatch) -> None:
    monkeypatch.delitem(load_json_config("vision.json"), "latent")
    assert rrr._parse_args(["--approved"]).latent == "shadow"


def test_invalid_config_mode_is_parse_error(rrr, monkeypatch) -> None:
    monkeypatch.setitem(load_json_config("vision.json"), "latent", {"mode": "always"})
    with pytest.raises(SystemExit):
        rrr._parse_args(["--approved"])


def test_build_latent_off_does_not_load(rrr, monkeypatch) -> None:
    def _boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("off 모드에서 분류기를 로드하면 안 된다")

    monkeypatch.setattr(rrr, "build_latent_classifier", _boom)
    clf, info = rrr._build_latent("off")
    assert clf is None
    assert info == {"latent_mode": "off"}


def test_build_latent_load_failure_falls_back(rrr, monkeypatch) -> None:
    monkeypatch.setattr(rrr, "build_latent_classifier", lambda *_a, **_k: None)
    clf, info = rrr._build_latent("shadow")
    assert clf is None
    assert "latent_warning" in info


class _FakeClf:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.warm_calls = 0
        self.ood_energy_threshold = 1.5

    def warmup(self) -> float:
        self.warm_calls += 1
        if self.fail:
            raise RuntimeError("mps 오류")
        return 12.3


def test_build_latent_warms_up_once_and_passes_mode(rrr, monkeypatch) -> None:
    fake = _FakeClf()
    seen: dict = {}

    def _factory(cfg: Any, *, mode: str) -> _FakeClf:
        seen["mode"] = mode
        return fake

    monkeypatch.setattr(rrr, "build_latent_classifier", _factory)
    clf, info = rrr._build_latent("assist")
    assert clf is fake
    assert seen["mode"] == "assist"
    assert fake.warm_calls == 1
    assert info["latent_warmup_ms"] == 12.3
    assert info["latent_ood_energy_threshold"] == 1.5


def test_build_latent_warmup_failure_falls_back(rrr, monkeypatch) -> None:
    monkeypatch.setattr(rrr, "build_latent_classifier", lambda *_a, **_k: _FakeClf(fail=True))
    clf, info = rrr._build_latent("shadow")
    assert clf is None
    assert "예열 실패" in info["latent_warning"]

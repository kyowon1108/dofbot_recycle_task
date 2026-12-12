"""세운 야쿠르트 비스듬 감싸기 패드 높이가 병 높이에 비례하는지(2026-12-12 Test2 작은 병 빈손 닫힘 회귀)."""
from types import SimpleNamespace
from unittest import mock

from dofbot_hybrid import task1_mujoco_policy as pol


def _first_pad_z(height_cm):
    seen = []

    def fake_plan(target, others, obstacle, start, cfg, spec):
        seen.append(spec.pad_z_cm)
        raise pol.PlanError("시험용 거부")

    target = SimpleNamespace(x_cm=0.0, y_cm=10.4, height_cm=height_cm, track_id=1)
    settings = SimpleNamespace(profile="conservative", profile_fallbacks=(), profile_fallback_server_check_profile=None)
    with mock.patch.object(pol.stages, "_plan_with_spec", fake_plan), \
            mock.patch.object(pol, "object_obstacle", lambda *a, **k: None), \
            mock.patch.object(pol, "replace", lambda obj, **kw: obj):
        pol._plan_yakult_slant(target, (), (0,) * 6, settings, [])
    return seen[0]


def test_task1_bottle_keeps_configured_pad_z():
    assert _first_pad_z(8.5) == 6.0


def test_small_bottle_pad_below_top():
    z = _first_pad_z(5.65)
    assert z < 5.65 - 1.0 and abs(z - 6.0 * 5.65 / 8.5) < 0.02

"""종류표 계획 실패 시 기존 규칙(kind 없음)으로 한 번 더 계획하는지 확인한다(2026-12-11 사용자 결정)."""

from dataclasses import dataclass

import pytest

from dofbot_hybrid import stage_plan
from dofbot_hybrid.stage_plan import PlanError, plan_pick_with_fallback
from dofbot_hybrid.vision_bridge import DetectedObject


@dataclass(frozen=True)
class _Plan:
    kind_used: str
    plan_note: str = ""


def _bottle(kind: str) -> DetectedObject:
    return DetectedObject(1, "plastic", 0.95, 0.0, 16.0, 5.5, 9.0, 5.5, "yolo", "lying", 90.0, "", kind)


def _fake(fail_kinds: set[str]):
    calls: list[str] = []

    def plan(target, scene, start_servo, settings, **kwargs):
        calls.append(target.kind)
        assert any(o.kind == target.kind for o in scene if o.track_id == target.track_id)
        if target.kind in fail_kinds:
            raise PlanError(f"{target.kind or '기존'} 실패")
        return _Plan(target.kind)

    return plan, calls


def test_table_failure_falls_back_to_legacy_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, calls = _fake({"bottle"})
    monkeypatch.setattr(stage_plan, "_plan_pick_profiles", plan)
    obj = _bottle("bottle")
    out = plan_pick_with_fallback(obj, [obj], [90.0] * 6, None)
    assert calls == ["bottle", ""] and out.kind_used == ""
    assert out.plan_note.startswith("종류표 실패 → 기존 규칙 폴백")


def test_table_success_does_not_try_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, calls = _fake(set())
    monkeypatch.setattr(stage_plan, "_plan_pick_profiles", plan)
    obj = _bottle("bottle")
    assert plan_pick_with_fallback(obj, [obj], [90.0] * 6, None).kind_used == "bottle"
    assert calls == ["bottle"]


def test_both_failing_raises_table_error(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, calls = _fake({"bottle", ""})
    monkeypatch.setattr(stage_plan, "_plan_pick_profiles", plan)
    obj = _bottle("bottle")
    with pytest.raises(PlanError, match="bottle 실패"):
        plan_pick_with_fallback(obj, [obj], [90.0] * 6, None)
    assert calls == ["bottle", ""]


def test_empty_kind_plans_once(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, calls = _fake({""})
    monkeypatch.setattr(stage_plan, "_plan_pick_profiles", plan)
    obj = _bottle("")
    with pytest.raises(PlanError):
        plan_pick_with_fallback(obj, [obj], [90.0] * 6, None)
    assert calls == [""]

"""2026-12-12 사용자 지시: 엄격하게 먼저 계획하고, 이웃 충돌로 막히면 그 이웃 여유만 단계적으로 풀어 다시 본다."""
from __future__ import annotations

import dataclasses
import unittest
from types import SimpleNamespace
from unittest import mock

from dofbot_hybrid import stage_plan
from dofbot_hybrid.orchestrator import load_orchestrator_settings
from dofbot_hybrid.plan_types import PlanError
from dofbot_hybrid.stage_select import object_obstacle, object_obstacles


def _obj(material, posture, w, l, h, tid=1):
    return SimpleNamespace(material=material, posture=posture, width_cm=w, length_cm=l, height_cm=h,
                           x_cm=5.0, y_cm=17.0, track_id=tid, kind="", known_object="", footprint_cm=None)


def _relaxed(s, name, cm):
    return dataclasses.replace(s, neighbor_contact_ok={**dict(s.neighbor_contact_ok), "relaxed_cm": {name: cm}})


class NeighborContactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.s = load_orchestrator_settings()

    def test_default_is_strict(self) -> None:
        o = _obj("vinyl", "flat_pouch", 9.4, 12.1, 4.5)
        self.assertAlmostEqual(object_obstacles(o, self.s)[0].radius_cm, object_obstacle(o, self.s).radius_cm)

    def test_relaxed_neighbor_shrinks(self) -> None:
        o = _obj("vinyl", "flat_pouch", 9.4, 12.1, 4.5)
        (ob,) = object_obstacles(o, _relaxed(self.s, "vinyl#1", 2.0))
        self.assertAlmostEqual(ob.radius_cm, object_obstacle(o, self.s).radius_cm - 2.0, places=3)

    def test_rolling_neighbor_capped(self) -> None:
        o = _obj("plastic", "lying", 4.2, 8.5, 4.2)
        (ob,) = object_obstacles(o, _relaxed(self.s, "plastic#1", 3.0))
        self.assertAlmostEqual(ob.radius_cm, object_obstacle(o, self.s).radius_cm - 1.0, places=3)

    def test_tall_standing_neighbor_never_relaxed(self) -> None:
        o = _obj("paper", "standing", 3.5, 5.0, 12.0)
        strict = object_obstacles(o, self.s)[0].radius_cm
        self.assertAlmostEqual(object_obstacles(o, _relaxed(self.s, "paper#1", 3.0))[0].radius_cm, strict)

    def test_relax_retries_only_blocking_neighbor_then_succeeds(self) -> None:
        tgt, nb, other = _obj("plastic", "lying", 4.2, 8.5, 4.2, 5), _obj("vinyl", "flat_pouch", 9, 12, 4.5, 3), _obj("paper", "mound", 5, 5, 4.5, 9)
        seen = []

        def core(target, scene, start, settings, **kw):
            rel = dict(dict(settings.neighbor_contact_ok).get("relaxed_cm", {}) or {})
            seen.append(rel)
            if rel.get("vinyl#3", 0.0) < 2.0:
                raise PlanError("집기 자세(닫힘): 표본 0/30: 이웃 'vinyl#3' 충돌 위험")
            return SimpleNamespace(plan_note="")

        with mock.patch.object(stage_plan, "_plan_pick_core", core), \
                mock.patch.object(stage_plan, "replace", lambda obj, **kw: dataclasses.replace(obj, **kw) if dataclasses.is_dataclass(obj) else SimpleNamespace(**{**vars(obj), **kw})):
            plan = stage_plan.plan_pick_with_fallback(tgt, [tgt, nb, other], (0,) * 6, self.s)
        self.assertEqual([r.get("vinyl#3", 0.0) for r in seen], [0.0, 1.0, 2.0])
        self.assertNotIn("paper#9", seen[-1])
        self.assertIn("이웃 여유 완화 vinyl#3 -2.0cm", plan.plan_note)

    def test_drop_failure_relaxes_only_named_blocker(self) -> None:
        sx, sy = self.s.sheet_centers_cm["paper"]
        tgt = _obj("paper", "lying", 3.5, 12, 5, 5)
        near = _obj("vinyl", "mound", 6, 6, 4, 3); near.x_cm, near.y_cm = sx - 5.0, sy
        far = _obj("plastic", "standing", 5, 5, 6, 9); far.x_cm, far.y_cm = sx + 30.0, sy
        seen = []

        def core(target, scene, start, settings, **kw):
            rel = dict(dict(settings.neighbor_contact_ok).get("relaxed_cm", {}) or {})
            seen.append(rel)
            if not rel:
                raise PlanError("center_enclose: 놓기 계획 실패: 놓기 IK 해 없음 (막은 이웃 'vinyl#3')")
            return SimpleNamespace(plan_note="")

        with mock.patch.object(stage_plan, "_plan_pick_core", core), \
                mock.patch.object(stage_plan, "replace", lambda obj, **kw: dataclasses.replace(obj, **kw) if dataclasses.is_dataclass(obj) else SimpleNamespace(**{**vars(obj), **kw})):
            stage_plan.plan_pick_with_fallback(tgt, [tgt, near, far], (0,) * 6, self.s)
        self.assertEqual(seen[-1], {"vinyl#3": 1.0})

    def test_relax_gives_up_only_after_last_step(self) -> None:
        tgt, nb = _obj("plastic", "standing", 5, 5, 6, 5), _obj("plastic", "lying", 4.2, 8.5, 4.2, 3)
        calls = []

        def core(target, scene, start, settings, **kw):
            calls.append(1)
            raise PlanError("이웃 'plastic#3' 충돌 위험")

        with mock.patch.object(stage_plan, "_plan_pick_core", core), \
                mock.patch.object(stage_plan, "_last_resort_wide_inputs", lambda *a: None):
            with self.assertRaises(PlanError):
                stage_plan.plan_pick_with_fallback(tgt, [tgt, nb], (0,) * 6, self.s)
        self.assertEqual(len(calls), 2)  # 엄격 1회 + 굴러가는 이웃 상한 1cm 1회


if __name__ == "__main__":
    unittest.main()

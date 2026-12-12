"""2026-12-12 Task1 6물체 실기 회귀: 교착 시 사유 무관 프로필 폴백, 몸체 침범 폴백, 먼 야쿠르트 제자리 닫기."""
from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

from dofbot_hybrid.ik_pair_solver import _close_in_place
from dofbot_hybrid.orchestrator import load_orchestrator_settings
from dofbot_hybrid.plan_types import PlanError
from dofbot_hybrid.stage_plan import _fallback_allowed


class FallbackGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.s = load_orchestrator_settings()

    def test_body_intrusion_allows_fallback(self) -> None:
        exc = PlanError("center_enclose: 직육면체 몸체 침범(열림: 몸체 117점 충돌)")
        self.assertTrue(_fallback_allowed(exc, self.s))

    def test_neighbor_collision_needs_deadlock_flag(self) -> None:
        exc = PlanError("집기 자세(열림): 표본 0/0: 이웃 'plastic#1' 충돌 위험")
        self.assertFalse(_fallback_allowed(exc, self.s))
        self.assertTrue(_fallback_allowed(exc, replace(self.s, profile_fallback_any_reason=True)))

    def test_deadlock_threshold_loaded(self) -> None:
        self.assertGreaterEqual(self.s.profile_fallback_any_reason_after_resets, 1)


class FarYakultCloseInPlaceTests(unittest.TestCase):
    def _search(self, known: str, x: float, y: float, primitive: str = "center_enclose"):
        s = load_orchestrator_settings()
        return SimpleNamespace(settings=s, spec=SimpleNamespace(grasp_primitive=primitive),
                               target=SimpleNamespace(known_object=known), tx=x, ty=y)

    def test_far_yakult_closes_in_place(self) -> None:
        self.assertTrue(_close_in_place(self._search("yakult", 9.0, 20.7)))  # 실기 042105 자리(반경 22.6cm)

    def test_near_yakult_keeps_close_compensation(self) -> None:
        self.assertFalse(_close_in_place(self._search("yakult", 4.8, 11.0)))

    def test_other_objects_unchanged(self) -> None:
        self.assertFalse(_close_in_place(self._search("yoplait", 9.0, 20.7)))
        self.assertTrue(_close_in_place(self._search("paper_pack", 0.0, 12.0, "side_enclose")))


if __name__ == "__main__":
    unittest.main()

"""2026-12-12 사용자 설계: 목적지 색종이 막힘 사슬·서로 막기(교착) 해소 순서."""
from __future__ import annotations

import dataclasses
import unittest

from dofbot_hybrid.orchestrator import load_orchestrator_settings
from dofbot_hybrid.sheet_blocking import ChainMemory, learn_drop_blocker, plan_order, sheet_coverage
from dofbot_hybrid.vision_bridge import DetectedObject

GRID = 1.5


def _o(tid, mat, x, y, w=5.0, l=5.0, h=3.0, posture="lying"):
    return DetectedObject(track_id=tid, material=mat, confidence=0.9, x_cm=x, y_cm=y,
                          width_cm=w, length_cm=l, height_cm=h, source="yolo", posture=posture)


def _square(o, half):
    return [[o.x_cm - half, o.y_cm - half], [o.x_cm + half, o.y_cm - half],
            [o.x_cm + half, o.y_cm + half], [o.x_cm - half, o.y_cm + half]]


class SheetBlockChainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.s = load_orchestrator_settings()
        self.cfg = dict(self.s.sheet_block_chain)
        self.blue = self.s.sheet_centers_cm["paper"]
        self.green = self.s.sheet_centers_cm["vinyl"]
        self.orange = self.s.sheet_centers_cm["plastic"]

    def _order(self, cands, mem=None, rolling=lambda o: False, tall=lambda o: False, fp=None):
        return plan_order(cands, cands, self.s, fp, mem or ChainMemory(), self.cfg,
                          is_rolling=rolling, is_tall=tall, grid_cm=GRID)

    def test_coverage_half_sheet(self) -> None:
        # 파란 색종이(5×5) 왼쪽 절반을 덮는 5×5 비닐(중심을 2.5cm 왼쪽으로) → 약 50%
        v = _o(1, "vinyl", self.blue[0] - 2.5, self.blue[1])
        by, total = sheet_coverage([v], self.s, lambda o: _square(o, 2.5), 0.25)
        self.assertAlmostEqual(by["paper"][1], 0.5, delta=0.03)
        self.assertAlmostEqual(total["paper"], 0.5, delta=0.03)
        self.assertNotIn(1, by["vinyl"])  # 같은 재질은 자기 색종이 막음이 아님

    def test_no_blocking_keeps_order(self) -> None:
        a, b = _o(1, "paper", 5, 15), _o(2, "vinyl", -5, 15)
        self.assertIsNone(self._order([a, b]))

    def test_chain_picks_end_first(self) -> None:
        # 종이(1순위) 목적지 파랑을 비닐이 덮고, 비닐 목적지 초록을 플라스틱이 덮음 → 플라스틱, 비닐, 종이 순
        paper = _o(1, "paper", 5, 15)
        vinyl = _o(2, "vinyl", *self.blue)
        plastic = _o(3, "plastic", *self.green)
        d = self._order([paper, vinyl, plastic])
        self.assertEqual([o.track_id for o in d.order], [3, 2, 1])
        self.assertEqual(d.evict, [])

    def test_mutual_fully_covered_evicts(self) -> None:
        paper = _o(1, "paper", *self.green)   # 초록(비닐 목적지) 완전히 덮음
        vinyl = _o(2, "vinyl", *self.blue)    # 파랑(종이 목적지) 완전히 덮음
        d = self._order([paper, vinyl])
        self.assertEqual(len(d.evict), 2)
        self.assertIn("대피", d.note)

    def test_mutual_partial_least_covered_first(self) -> None:
        # 비닐이 파랑을 100% 덮고, 종이는 초록 가장자리만(약 20%) 덮음 → 비닐 목적지(초록)가 덜 덮임 → 비닐 먼저
        vinyl = _o(2, "vinyl", *self.blue)
        paper = _o(1, "paper", self.green[0] + 4.0, self.green[1])
        d = self._order([paper, vinyl])
        self.assertEqual(d.evict, [])
        self.assertEqual(d.order[0].track_id, 2)

    def test_partial_but_rolling_blocker_evicts(self) -> None:
        vinyl = _o(2, "vinyl", *self.blue)
        bottle = _o(1, "paper", self.green[0] + 4.0, self.green[1])
        d = self._order([bottle, vinyl], rolling=lambda o: o.track_id == 1)
        self.assertTrue(d.evict)

    def test_learned_access_edges_form_cycle_and_evict(self) -> None:
        # 색종이는 안 덮었지만 놓기 계획이 서로 이웃 때문에 실패(학습 간선) → 완화가 이미 실패했으니 대피
        pack = _o(1, "paper", self.green[0] - 7.0, self.green[1])
        vinyl = _o(2, "vinyl", self.blue[0] + 7.0, self.blue[1])
        mem = ChainMemory()
        learn_drop_blocker(mem, pack, vinyl, GRID)
        learn_drop_blocker(mem, vinyl, pack, GRID)
        d = self._order([pack, vinyl], mem=mem)
        self.assertTrue(d.evict)

    def test_lock_keeps_decision_and_escalates_only_to_evict(self) -> None:
        vinyl = _o(2, "vinyl", *self.blue)
        paper = _o(1, "paper", self.green[0] + 4.0, self.green[1])
        mem = ChainMemory()
        self.assertEqual(self._order([paper, vinyl], mem=mem).evict, [])
        # 같은 고리, 덮음 비율이 흔들려 둘 다 50% 넘게 보여도 판정 유지(완화)
        paper2 = dataclasses.replace(paper, x_cm=self.green[0] + 1.0)
        self.assertEqual(self._order([paper2, vinyl], mem=mem).evict, [])
        # 완화 놓기가 실제로 실패(학습 간선)하면 대피로 올림
        learn_drop_blocker(mem, vinyl, paper2, GRID)
        self.assertTrue(self._order([paper2, vinyl], mem=mem).evict)

    def test_three_cycle_detected(self) -> None:
        paper = _o(1, "paper", *self.green)      # 비닐 목적지 덮음
        vinyl = _o(2, "vinyl", *self.orange)     # 플라스틱 목적지 덮음
        plastic = _o(3, "plastic", *self.blue)   # 종이 목적지 덮음
        d = self._order([paper, vinyl, plastic])
        self.assertEqual(len(d.evict), 3)

    def test_disabled(self) -> None:
        self.cfg["enabled"] = False
        paper, vinyl = _o(1, "paper", *self.green), _o(2, "vinyl", *self.blue)
        self.assertIsNone(self._order([paper, vinyl]))


if __name__ == "__main__":
    unittest.main()


class RoundRunnerChainWireTests(unittest.TestCase):
    """실행기 연결: 서로 완전히 덮은 두 물체 → 첫 계획이 대피(TEMP_BUFFER)여야 한다."""

    def test_mutual_cover_first_plan_is_eviction(self) -> None:
        from dofbot_hybrid.orchestrator import OracleOrchestrator, SimulatedArm
        from dofbot_hybrid.rearrangement import is_buffer_plan
        from dofbot_hybrid.round_runner import _RoundMemory

        s = dataclasses.replace(load_orchestrator_settings(), settle_s=0.0)
        green, blue = s.sheet_centers_cm["vinyl"], s.sheet_centers_cm["paper"]
        paper = _o(1, "paper", *green, w=4.5, l=4.8, h=3.4, posture="mound")
        vinyl = _o(2, "vinyl", *blue, w=6.0, l=6.0, h=3.0, posture="mound")
        arm = SimulatedArm(s.park_pose_deg, time_scale=0.01)
        orch = OracleOrchestrator(arm, lambda: [paper, vinyl], settings=s, allow_rim_pinch=True)
        mem = _RoundMemory()
        plan = orch._plan_first_feasible([paper, vinyl], [paper, vinyl], list(s.park_pose_deg), mem)
        self.assertIsNotNone(plan, "\n".join(orch.log))
        self.assertTrue(is_buffer_plan(plan), "\n".join(orch.log))
        self.assertTrue(any("서로 막기" in n for n in orch.log))


class ReviewFixTests(unittest.TestCase):
    """2026-12-12 검토 지적 수정 확인."""

    def setUp(self) -> None:
        self.s = load_orchestrator_settings()
        self.blue = self.s.sheet_centers_cm["paper"]

    def _rank(self, obj, drops):
        from dofbot_hybrid.stage_select import _rank_by_blocking
        notes: list = []
        out = _rank_by_blocking([obj], set(), self.s, None, notes, placed_materials={"paper"}, placed_drop_spots=drops)
        return out, notes

    def test_second_same_material_object_not_hidden_by_hysteresis(self) -> None:
        far = _o(7, "paper", self.blue[0] + 4.0, self.blue[1] - 1.0)
        out, notes = self._rank(far, [("paper", *self.blue)])
        self.assertEqual(len(out), 1, notes)

    def test_placed_object_jitter_still_hidden(self) -> None:
        near = _o(7, "paper", self.blue[0] + 3.0, self.blue[1] + 0.5)
        out, notes = self._rank(near, [("paper", *self.blue)])
        self.assertEqual(out, [], notes)

    def test_mutual_side_drop_both_deferred(self) -> None:
        from types import SimpleNamespace
        from dofbot_hybrid.round_runner import OracleOrchestrator, _RoundMemory

        a, b, c = _o(1, "paper", 5, 15), _o(2, "vinyl", -5, 15), _o(3, "plastic", 0, 12)
        notes: list = []
        fake = SimpleNamespace(_note=notes.append)

        def side(t, other):
            return SimpleNamespace(target=t, drop=SimpleNamespace(method="adjacent_collision_fallback"),
                                   plan_note=f"색종이 안 놓기 막힘(막은 이웃 '{other.material}#{other.track_id}')")

        order, mem, side_plans = [a, b, c], _RoundMemory(), []
        # a 계획: b가 막음 → b를 다음으로 당기고 보류
        self.assertTrue(OracleOrchestrator._defer_side_drop(fake, side(a, b), a, [a, b, c], order, 1, mem, side_plans))
        # b 계획: a가 막음(a는 이미 보류) → 이것도 보류, plastic#3은 계속 시도됨
        self.assertTrue(OracleOrchestrator._defer_side_drop(fake, side(b, a), b, [a, b, c], order, 2, mem, side_plans))
        self.assertEqual(len(side_plans), 2)
        self.assertIs(order[2], c)

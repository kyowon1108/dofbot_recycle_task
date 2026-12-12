"""막은 물체 먼저(`round_runner` blocker_first) 회귀.

2026-12-11 다물체 MuJoCo 재생(experiments/20261211_soft_gpu/crowd/CROWD_REPORT.md): 붙은 무리에서 집는 순서가 성공 수를
바꾼다. '이웃 X 충돌'로 거부되면 X를 남은 후보 맨 앞으로 당기고, 다음 스캔에서도 그 자리를 먼저 시도한다.
"""
import sys
from pathlib import Path
from unittest import mock

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import OrchestratorTestBase, FAST_SCALE  # noqa: E402

from dofbot_hybrid import round_runner  # noqa: E402
from dofbot_hybrid.plan_types import PlanError  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402

BALL = DetectedObject(1, "paper", 0.97, -1.2, 16.3, 4.6, 5.4, 4.5, "yolo_v10", "mound", 0.0)
YOG = DetectedObject(2, "plastic", 0.90, 12.0, 20.0, 4.2, 4.2, 8.5, "yolo_v10", "standing", 0.0)
CUP = DetectedObject(3, "plastic", 0.80, -5.3, 10.9, 5.4, 6.8, 5.4, "yolo_v10", "lying", 0.0)


class TestBlockerFirst(OrchestratorTestBase):
    def _run(self, cands, mem):
        orch, _arm, _rec, _world = self.make(recorder=False, time_scale=FAST_SCALE)
        tried = []

        def fake(target, *_a, **_k):
            tried.append(target.track_id)
            if target.track_id == 1:
                raise PlanError("집기 자세(열림): 표본 0/0: 이웃 'plastic#3' 충돌 위험")
            return mock.sentinel.plan

        with mock.patch.object(round_runner, "plan_pick_with_fallback", side_effect=fake):
            plan = orch._plan_first_feasible(cands, cands, self.settings.park_pose_deg, mem)
        return plan, tried

    def test_named_blocker_jumps_ahead_in_same_scan(self):
        mem = round_runner._RoundMemory()
        plan, tried = self._run([BALL, YOG, CUP], mem)
        self.assertIs(plan, mock.sentinel.plan)
        self.assertEqual(tried, [1, 3])  # 신뢰도로는 야쿠르트(#2)가 먼저지만 공을 막은 컵(#3)을 먼저
        self.assertIn(round_runner._spot_key(CUP), mem.blocker_spots)

    def test_remembered_blocker_spot_is_tried_first_next_scan(self):
        mem = round_runner._RoundMemory()
        mem.blocker_spots.add(round_runner._spot_key(CUP))
        _plan, tried = self._run([YOG, CUP, BALL], mem)
        self.assertEqual(tried[0], 3)

    def test_switch_off_keeps_original_order(self):
        mem = round_runner._RoundMemory()
        with mock.patch.object(round_runner, "_blocker_first_enabled", return_value=False):
            _plan, tried = self._run([BALL, YOG, CUP], mem)
        self.assertEqual(tried, [1, 2])
        self.assertEqual(mem.blocker_spots, set())

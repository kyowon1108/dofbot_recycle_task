"""세운 야쿠르트 손바닥 윗면 여유 회귀 테스트(2026-12-08 실기: 패드 3.53cm 계획 → 손바닥이 병 윗면에 걸려 병이 쓰러짐)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from dofbot_hybrid.grasp_strategy import _standing_top_min_pad_z_cm, select_grasp_strategy
from dofbot_hybrid.kinematics import body_pts_m, fk_frames, servo_to_real
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.stage_plan import PlanError, plan_pick_with_fallback
from dofbot_hybrid.vision_bridge import DetectedObject


def _yakult(x: float, y: float, posture: str = "standing") -> DetectedObject:
    return DetectedObject(
        track_id=5, material="plastic", confidence=0.9, x_cm=x, y_cm=y,
        width_cm=4.06, length_cm=4.2, height_cm=8.4, source="yolo_v10", posture=posture,
    )


class StandingTopClearTest(unittest.TestCase):
    def setUp(self) -> None:
        self.s = load_orchestrator_settings("conservative")
        self.cfg = self.s.materials["plastic"]
        self.top = self.cfg["standing_top_clear"]

    def test_min_pad_formula(self) -> None:
        # 손바닥은 손끝 위 3.22cm, 패드 오프셋 1.46cm(J6=40도): 패드 하한 = 윗면 + 여유 - 3.22 + 1.46
        got = _standing_top_min_pad_z_cm(8.7, 2.03, 0.6, 40.0)
        self.assertAlmostEqual(got, 8.7 + 0.6 - 3.22 + 1.46, delta=0.05)

    def test_strategy_raises_pad_for_standing(self) -> None:
        spec = select_grasp_strategy(_yakult(0.0, 15.0), open_gap_cm=5.82, material_cfg=self.cfg, allow_rim_pinch=True)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.grasp_primitive, "center_enclose")
        self.assertGreater(spec.pad_z_cm, 7.0)  # 기존 키×0.42 = 3.53cm
        need = 8.4 + float(self.top["height_margin_cm"]) + float(self.top["palm_clear_cm"])
        self.assertAlmostEqual(spec.top_clear_min_z_cm, need, places=2)

    def test_lying_keeps_default_pad(self) -> None:
        o = DetectedObject(
            track_id=5, material="plastic", confidence=0.9, x_cm=0.0, y_cm=15.0,
            width_cm=4.0, length_cm=8.4, height_cm=3.7, source="yolo_v10", posture="lying",
        )
        spec = select_grasp_strategy(o, open_gap_cm=5.82, material_cfg=self.cfg, allow_rim_pinch=False)
        self.assertIsNotNone(spec)
        self.assertIsNone(spec.top_clear_min_z_cm)

    def test_planned_body_stays_above_top(self) -> None:
        need = 8.4 + float(self.top["height_margin_cm"]) + float(self.top["palm_clear_cm"])
        for x, y in ((0.0, 15.0), (-4.0, 18.0), (5.0, 20.0)):
            o = _yakult(x, y)
            plan = plan_pick_with_fallback(o, [o], self.s.park_pose_deg, self.s, allow_rim_pinch=True)
            steps = {m.label: m.servo_deg for m in plan.steps}
            for label, j6 in (("집기 하강", plan.open_deg), ("집게 닫기", plan.close_deg)):
                real = servo_to_real(list(steps[label]))
                mat, _ = fk_frames(real[:5])
                pts = (body_pts_m(j6) @ mat[:3, :3].T + mat[:3, 3]) * 100.0
                over = np.hypot(pts[:, 0] - x, pts[:, 1] - y) < 0.5 * 4.06
                if over.any():
                    self.assertGreaterEqual(float(pts[over, 2].min()), need - 1e-6, f"{(x, y)} {label}")

    def test_near_base_standing_is_not_planned_low(self) -> None:
        # 실기 실패 위치(r=12.2cm): 손바닥 여유를 지키는 자세가 없으면 낮게 파고드는 계획 대신 계획 불가여야 한다.
        o = _yakult(1.2, 12.1)
        try:
            plan = plan_pick_with_fallback(o, [o], self.s.park_pose_deg, self.s, allow_rim_pinch=True)
        except PlanError:
            return
        self.assertGreater(plan.grasp_pad_z_cm, 7.0)


if __name__ == "__main__":
    unittest.main()

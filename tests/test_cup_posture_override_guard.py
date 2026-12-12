"""2026-12-12 Task1 실기 회귀: 반대 자세를 맞춰 보지 않은 3D 결과로 YOLO 컵 자세를 덮어쓰지 않는다."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from dofbot_hybrid.live_detector import _KindposeGeometryPolicy
from dofbot_hybrid.oblique_observer import FitContext


def _policy() -> _KindposeGeometryPolicy:
    return _KindposeGeometryPolicy(
        min_iou=0.75, max_hidden_frac=0.18, min_pose_iou_margin=0.025, min_cuboid_iou_margin=0.05,
        carton_standing_min_ratio=1.15, carton_lying_max_ratio=0.75,
    )


def _lying_fit(scores):
    return SimpleNamespace(
        posture="lying", family="cyl_lying", profile="cup_lying", iou=0.818, occluded_frac=0.069,
        ambiguous=False, height_range_cm=(6.58, 6.58), length_cm=7.4, scores=scores,
    )


class CupPostureOverrideGuardTests(unittest.TestCase):
    def test_missing_opposite_score_keeps_yolo_inverted(self) -> None:
        # 실기 042008 장면 재현 값: 누운 원통 재맞춤만 해 세운 원통 점수가 없다.
        entry = SimpleNamespace(kind="cup", posture="inverted", name="cup_upside_down")
        fit = _lying_fit({"cyl_lying": 0.842, "cup_lying": 0.818})
        self.assertIsNone(_policy().from_oblique_fit(entry, fit))

    def test_clear_margin_with_both_scores_still_overrides(self) -> None:
        entry = SimpleNamespace(kind="cup", posture="inverted", name="cup_upside_down")
        fit = _lying_fit({"cyl_lying": 0.842, "cyl_up": 0.70, "cup_lying": 0.818})
        self.assertEqual(_policy().from_oblique_fit(entry, fit), "lying")

    def test_config_keeps_yolo_cup_posture_even_with_clear_margin(self) -> None:
        # 2026-12-12: 서 있는 요플레를 기하가 누움으로 뒤집음(Task2 7/11, Task1 대시보드). 설정상 컵은 YOLO 자세 최종.
        from dofbot_hybrid.config import load_json_config

        policy = _KindposeGeometryPolicy.from_config(load_json_config("vision.json")["kindpose_geometry"])
        entry = SimpleNamespace(kind="cup", posture="standing", name="cup_standing")
        fit = _lying_fit({"cyl_lying": 0.842, "cyl_up": 0.70, "cup_lying": 0.818})
        self.assertIsNone(policy.from_oblique_fit(entry, fit))
        bottle = SimpleNamespace(kind="bottle", posture="standing", name="bottle_standing")
        self.assertEqual(policy.from_oblique_fit(bottle, fit), "lying")  # 병(야쿠르트)은 기하가 바로잡는다

    def test_fit_context_defaults_to_no_yolo_posture(self) -> None:
        self.assertEqual(FitContext("plastic", "lying", 6.0).yolo_posture, "")


if __name__ == "__main__":
    unittest.main()

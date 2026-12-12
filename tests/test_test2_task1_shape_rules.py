"""2026-12-12 Task2 실기 지적 회귀 시험: 형상→Task1 이름 규칙 매핑, 폐기된 모서리 집기(edge_pinch) 차단.

배경(사실): 2026-12-12 04:43 Task2 3물체 실기에서 이름 없는 빨간 누운 종이팩이 비닐로 판정돼 모서리 집기(edge_pinch)로
집다 실패했다. 모서리 집기는 2026-12-10 초코파이를 중앙 저손끝 파지로 바꾼 뒤 Task1에서 쓰지 않는 옛 규칙이다.
"""

import unittest
from dataclasses import replace

from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.perception.yolo_clip_backend import apply_test2_task1_name_rules
from dofbot_hybrid.vision_bridge import DetectedObject


def _obj(tid, material, kind, posture, known=""):
    return DetectedObject(
        track_id=tid, material=material, confidence=0.9, x_cm=0.0, y_cm=18.0, width_cm=4.0, length_cm=6.0,
        height_cm=4.0, source="yolo_v10", posture=posture, kind=kind, known_object=known,
    )


class Test2ShapeRulesTests(unittest.TestCase):
    def test_config_maps_paper_carton_to_pack_and_snack_bag_to_chocopie(self) -> None:
        cfg = load_json_config("vision.json")["test2_shape_to_task1_rules"]
        objs = [
            _obj(1, "paper", "carton", "lying"),
            _obj(2, "paper", "carton", "standing"),
            _obj(3, "vinyl", "snack_bag", "flat_pouch"),
            _obj(4, "vinyl", "vinyl_bundle", "mound"),
            _obj(5, "plastic", "cup", "standing"),
            _obj(6, "paper", "", "mound"),
        ]
        notes = apply_test2_task1_name_rules(objs, cfg)
        self.assertEqual([o.known_object for o in objs], ["paper_pack", "paper_pack", "chocopie", "", "", ""])
        self.assertEqual(len(notes), 3)  # 묶은 비닐은 초코파이로 부르지 않는다(2026-12-12 사용자 지적)
        # 치수는 카메라 추정값 그대로(규격 3.5x5.0x12 덮어쓰기 아님)
        self.assertEqual((objs[1].width_cm, objs[1].length_cm, objs[1].height_cm), (4.0, 6.0, 4.0))

    def test_existing_name_is_kept_and_disabled_config_is_noop(self) -> None:
        objs = [_obj(1, "paper", "carton", "lying", known="yakult")]
        apply_test2_task1_name_rules(objs, {"enabled": True, "rules": [
            {"material": "paper", "kinds": ["carton"], "task1_name": "paper_pack"}]})
        self.assertEqual(objs[0].known_object, "yakult")
        objs = [_obj(1, "paper", "carton", "lying")]
        self.assertEqual(apply_test2_task1_name_rules(objs, {"enabled": False, "rules": [
            {"material": "paper", "task1_name": "paper_pack"}]}), [])
        self.assertEqual(objs[0].known_object, "")

    def test_edge_pinch_disabled_in_config(self) -> None:
        self.assertFalse(load_json_config("orchestrator.json")["flat_pouch_edge_pinch"]["enabled"])

    def test_unnamed_wide_flat_vinyl_never_gets_edge_pinch(self) -> None:
        from dofbot_hybrid.grasp_strategy import select_grasp_strategy
        from dofbot_hybrid.orchestrator import load_orchestrator_settings

        st = load_orchestrator_settings()
        pouch = replace(_obj(1, "vinyl", "snack_bag", "flat_pouch"), width_cm=8.5, length_cm=12.0, height_cm=2.0)
        spec = select_grasp_strategy(pouch, profile=st.profile, open_gap_cm=5.8,
                                     default_j5_deg=float(st.default_j5_deg))
        self.assertNotEqual(getattr(spec, "grasp_primitive", None), "edge_pinch")


if __name__ == "__main__":
    unittest.main()

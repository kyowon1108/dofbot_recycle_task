"""빈 색종이 3단 규칙(R0/R1/R2)·파랑 색종이 재검출·분류기 R2 보조·자세 이력·색종이에 걸친 컵 형상 불신 시험(2026-12-08).

고정 자료 `tests/fixtures/topview_20261208_1516.jpg`: 누운 흰 요플레가 파랑 색종이에 걸친 실기 탑뷰 1장(오프라인 YOLO 추론).
"""

from __future__ import annotations

import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("YOLO_OFFLINE", "1")

import cv2
import numpy as np

from dofbot_hybrid.config import FALLBACK_YOLO_WEIGHTS, PACKAGE_ROOT
from dofbot_hybrid.live_detector import CupObservation, LiveRibbonDetector
from dofbot_hybrid.vision_bridge import DetectedObject

from _ribbon_pose_pin import old_nadir_pose

# 고정 사진(2026-12-08 15:16)은 옛 직하방 보정 시절 사진이라 그 보정으로 푼다(2026-12-10 23:54 비스듬 재보정 이전).
OLD_POSE = old_nadir_pose()

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "topview_20261208_1516.jpg"
NAMES = {0: "paper", 1: "vinyl", 2: "plastic", 3: "other"}


def _fake_model(det: LiveRibbonDetector, dets):
    """[(poly_px, cls_id, conf)] 를 YOLO 원시 결과처럼 돌려주는 가짜 모델을 붙인다."""
    boxes, masks = [], []
    for poly_px, cls_id, conf in dets:
        x1, y1 = poly_px.min(axis=0) - 3.0
        x2, y2 = poly_px.max(axis=0) + 3.0
        boxes.append(SimpleNamespace(cls=np.array([float(cls_id)]), conf=np.array([conf]), xyxy=np.array([[x1, y1, x2, y2]])))
        masks.append(poly_px.astype(np.float32))
    res = SimpleNamespace(names=NAMES, boxes=boxes, masks=SimpleNamespace(xy=masks))
    det._model = SimpleNamespace(predict=lambda *_a, **_k: [res])


def _rect_px(det: LiveRibbonDetector, x0, x1, y0, y1, z=0.0):
    rob = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=float)
    return det.robot_to_pixel_3d(rob)


class TestSceneFixture1516(unittest.TestCase):
    """현재 장면 고정 회귀: 실물 5개(요플레 포함), 빈 초록·주황 색종이 검출 0개, 색종이 3장 재검출, 누운 컵 입구 방향."""

    @classmethod
    def setUpClass(cls):
        cls.img = cv2.imread(str(FIXTURE))
        assert cls.img is not None, FIXTURE
        # 색종이 필터(R1·R2)가 실제로 걸러내는지 보는 고정 회귀라, 빈 색종이를 원시 검출하던 v10 가중치로 고정한다.
        # 기본 가중치(v12)는 원시 단계에서 이미 빈 색종이를 잡지 않으므로 아래 TestSceneFixture1516DefaultWeights에서 따로 본다.
        cls.det = LiveRibbonDetector(model_path=PACKAGE_ROOT / FALLBACK_YOLO_WEIGHTS)
        cls.det.reload_pose(OLD_POSE)
        cls.batch = cls.det.detect_frame(cls.img, occupied_sheets=set(), use_state_judge=False)

    def test_five_real_objects_and_no_empty_sheet_hits(self):
        objs = self.batch.objects
        self.assertEqual(len(objs), 5, [(o.material, o.x_cm, o.y_cm) for o in objs])
        # 엄격 색 제거 마스크로 중심/형상을 재계산하면 오염(17cm²)이 빠져 중심이 (-1.7, 21.9) → (-2.51, 21.29)로 1.01cm 이동
        yop = [o for o in objs if o.material == "plastic" and math.hypot(o.x_cm + 1.7, o.y_cm - 21.9) <= 1.5]
        self.assertEqual(len(yop), 1)
        for mat in ("vinyl", "plastic"):
            sx, sy = self.det.sheets[mat]["center_cm"]
            near = [o for o in objs if math.hypot(o.x_cm - sx, o.y_cm - sy) <= 2.5]
            self.assertEqual(near, [], f"빈 {mat} 색종이 오검출")
        # 버린 원시 검출 2개가 R1(초록 순색)·R2(주황+테이프)로 기록된다
        self.assertEqual(len(self.batch.sheet_filter_notes), 2, self.batch.sheet_filter_notes)
        self.assertTrue(any("R1 vinyl" in n for n in self.batch.sheet_filter_notes))
        self.assertTrue(any("R2 plastic" in n for n in self.batch.sheet_filter_notes))

    def test_detect_sheets_finds_all_three_including_blue(self):
        found = self.det.detect_sheets(self.img)
        for mat in ("paper", "vinyl", "plastic"):
            self.assertTrue(found[mat]["detected"], mat)
            cx, cy = found[mat]["center_cm"]
            bx, by = self.det.sheets[mat]["center_cm"]
            self.assertLessEqual(math.hypot(cx - bx, cy - by), 1.0, mat)

    def test_lying_cup_on_blue_sheet_mouth_points_to_open_end(self):
        yop = [o for o in self.batch.objects if o.material == "plastic" and o.posture == "lying"][0]
        self.assertGreaterEqual(self.batch.sheet_overlap_cm2[yop.track_id], 2.0)
        obs = self.batch.cup_observations[yop.track_id]
        self.assertEqual(obs.posture, "lying")
        self.assertFalse(obs.shape_untrusted)
        # 실제 사각 플랜지 입구는 이미지 오른쪽 = 로봇 +x 쪽(정리 전 마스크는 그쪽을 바닥 (1.55, 22.48)으로 냈다)
        self.assertGreater(obs.mouth_xy_cm[0], obs.bottom_xy_cm[0] + 2.0)
        self.assertGreaterEqual(obs.bottom_width_cm, 3.5)
        self.assertLessEqual(obs.taper_asym_cm, 3.0)



class TestSceneFixture1516DefaultWeights(unittest.TestCase):
    """기본 가중치(configs/vision.json yolo_weights)로도 실물 5개, 빈 초록·주황 색종이 검출 0개를 유지한다."""

    def test_default_weights_keep_five_objects_and_no_empty_sheet_hits(self):
        img = cv2.imread(str(FIXTURE))
        det = LiveRibbonDetector()
        det.reload_pose(OLD_POSE)
        objs = det.detect_frame(img, occupied_sheets=set(), use_state_judge=False).objects
        self.assertEqual(len(objs), 5, [(o.material, o.x_cm, o.y_cm) for o in objs])
        for mat in ("vinyl", "plastic"):
            sx, sy = det.sheets[mat]["center_cm"]
            self.assertEqual([o for o in objs if math.hypot(o.x_cm - sx, o.y_cm - sy) <= 2.5], [], f"빈 {mat} 색종이 오검출")

class TestSheetFpThreeRules(unittest.TestCase):
    """합성 다각형으로 R0/R1/R2 경계를 본다."""

    @classmethod
    def setUpClass(cls):
        cls.det = LiveRibbonDetector()
        cls.bx, cls.by = cls.det.sheets["paper"]["center_cm"]
        cls.blue_hsv = cv2.cvtColor(np.full((40, 40, 3), (220, 120, 40), dtype=np.uint8), cv2.COLOR_BGR2HSV)

    def _rect(self, x0, x1, y0, y1):
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)

    def test_r0_outside_area_veto_boundary(self):
        bx, by = self.bx, self.by
        # 구역 하단(by-3.8) 밖으로 4cm 폭 × 1.5cm = 6cm² → 순색 크롭이어도 실물
        out6 = self._rect(bx - 2.0, bx + 2.0, by - 5.3, by + 2.0)
        v, why = self.det._sheet_fp_verdict(self.blue_hsv, out6, set(), detected_mat="plastic", score=0.5)
        self.assertEqual(v, "keep", why)
        self.assertIn("R0", why)
        # 밖 면적 4cm × 0.75cm = 3cm² < 4 → R0 미발동, 순색이라 R1로 버림
        out3 = self._rect(bx - 2.0, bx + 2.0, by - 4.55, by + 2.0)
        v, why = self.det._sheet_fp_verdict(self.blue_hsv, out3, set(), detected_mat="plastic", score=0.5)
        self.assertEqual(v, "drop", why)
        self.assertIn("R1", why)

    def test_r1_uses_mask_not_box(self):
        inside = self._rect(self.bx - 2.0, self.bx + 2.0, self.by - 2.0, self.by + 2.0)
        # 박스 모서리만 파랑(색종이), 마스크 안은 흰 컵: 박스 비율 0.64지만 마스크 비율 0
        bgr = np.full((40, 40, 3), (220, 120, 40), dtype=np.uint8)
        mask = np.zeros((40, 40), dtype=np.uint8)
        cv2.circle(mask, (20, 20), 13, 1, -1)
        bgr[mask > 0] = (235, 235, 235)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        v, why = self.det._sheet_fp_verdict(
            hsv, inside, set(), detected_mat="plastic", score=0.93, mask_in_crop=mask, sheet_visible={"paper": 0.40}
        )
        self.assertNotEqual(v, "drop", why)
        # 같은 크롭인데 마스크가 파랑 모서리 쪽이면 R1 순색
        corner = np.zeros((40, 40), dtype=np.uint8)
        corner[:6, :] = 1
        v, why = self.det._sheet_fp_verdict(hsv, inside, set(), detected_mat="plastic", score=0.93, mask_in_crop=corner)
        self.assertEqual(v, "drop", why)
        self.assertIn("R1", why)

    def test_r2_occlusion_keeps_but_visible_sheet_drops(self):
        ox, oy = self.det.sheets["plastic"]["center_cm"]
        inside = self._rect(ox - 2.0, ox + 2.0, oy - 2.0, oy + 2.0)
        bgr = np.full((60, 60, 3), 230, dtype=np.uint8)
        bgr[:15, :] = (30, 140, 240)  # 주황 25% + 테이프 광택 75%, 타 재질(paper 0.80)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        empty_vis = self.det.empty_visible_ratio["plastic"]
        v, why = self.det._sheet_fp_verdict(hsv, inside, set(), detected_mat="paper", score=0.80, sheet_visible={"plastic": empty_vis})
        self.assertEqual(v, "drop", why)
        self.assertIn("R2", why)
        # 색종이가 45% 가려져 있으면(보이는 비율 = 빈 기준×0.55) 기존 규칙이 참이어도 남긴다
        v, why = self.det._sheet_fp_verdict(
            hsv, inside, set(), detected_mat="paper", score=0.80, sheet_visible={"plastic": empty_vis * 0.55}
        )
        self.assertEqual(v, "occluded", why)
        self.assertFalse(
            self.det._is_empty_sheet_false_positive(
                hsv, inside, set(), detected_mat="paper", score=0.80, sheet_visible={"plastic": empty_vis * 0.55}
            )
        )


class _BgLatent:
    """색종이 구역 안 배경 판정 보조 시험용 가짜 분류기."""

    def __init__(self, is_bg_fp: bool):
        self.is_bg_fp = is_bg_fp
        self.calls = 0

    def classify(self, _crop):
        self.calls += 1
        return SimpleNamespace(
            material="other", posture="mound_flat", probs_mat={"paper": 0.1, "vinyl": 0.0, "plastic": 0.0, "other": 0.9},
            probs_pos={"mound_flat": 1.0}, is_ood=True, is_bg_fp=self.is_bg_fp, latency_ms=1.0,
        )


class TestLatentAssistOnlyInR2OccludedZone(unittest.TestCase):
    def _run(self, mode: str, is_bg_fp: bool):
        det = LiveRibbonDetector(latent_classifier=_BgLatent(is_bg_fp), latent_mode=mode)
        ox, oy = det.sheets["plastic"]["center_cm"]
        poly = _rect_px(det, ox - 2.0, ox + 2.0, oy - 2.0, oy + 2.5)
        frame = np.full((972, 1296, 3), 128, dtype=np.uint8)
        x1, y1 = (poly.min(axis=0) - 3.0).astype(int)
        x2, y2 = (poly.max(axis=0) + 3.0).astype(int)
        frame[y1:y2, x1:x2] = (230, 230, 230)  # 테이프 광택
        frame[y1 : y1 + (y2 - y1) // 4, x1:x2] = (30, 140, 240)  # 주황 25% → 색종이 대부분 가려짐(가림 >= 0.40)
        _fake_model(det, [(poly, 0, 0.80)])  # 주황 색종이 위 타 재질 paper 0.80
        return det.detect_frame(frame, use_state_judge=False), det

    def test_shadow_keeps_and_assist_drops_only_with_bg_fp(self):
        b_shadow, _ = self._run("shadow", True)
        self.assertEqual(len(b_shadow.objects), 1)
        b_assist_bg, _ = self._run("assist", True)
        self.assertEqual(len(b_assist_bg.objects), 0)
        self.assertTrue(any("latent is_bg_fp" in n for n in b_assist_bg.sheet_filter_notes))
        b_assist_obj, _ = self._run("assist", False)
        self.assertEqual(len(b_assist_obj.objects), 1)


class TestPostureHistory(unittest.TestCase):
    def test_new_posture_needs_two_consecutive_frames_and_entries_expire(self):
        det = LiveRibbonDetector()
        used: set = set()
        self.assertEqual(det._stable_posture("plastic", -5.0, 18.0, "standing", 6.2, used)[:2], ("standing", 6.2))  # 첫 관측
        used = set()
        p, h, note = det._stable_posture("plastic", -5.3, 18.2, "lying", 6.1, used)
        self.assertEqual((p, h), ("standing", 6.2))
        self.assertIn("유지", note)
        used = set()
        p, h, note = det._stable_posture("plastic", -5.1, 18.1, "lying", 6.1, used)
        self.assertEqual((p, h), ("lying", 6.1))
        self.assertIn("확정", note)
        # 한 번 튄 값(standing) 뒤 원래 값(lying)이 오면 대기 카운트가 풀린다
        for seq, expect in (("standing", "lying"), ("lying", "lying"), ("standing", "lying")):
            used = set()
            self.assertEqual(det._stable_posture("plastic", -5.1, 18.1, seq, 6.2 if seq == "standing" else 6.1, used)[0], expect)
        # 다른 재질·먼 자리는 별개 물체(첫 관측 그대로)
        used = set()
        self.assertEqual(det._stable_posture("paper", -5.1, 18.1, "mound", 3.0, used)[0], "mound")
        self.assertEqual(det._stable_posture("plastic", 5.0, 18.0, "lying", 5.0, used)[0], "lying")
        # max_age_frames 동안 안 보이면 이력이 지워진다(빈 프레임 추론으로 프레임 번호만 넘긴다)
        det._model = SimpleNamespace(predict=lambda *_a, **_k: [])
        blank = np.zeros((972, 1296, 3), dtype=np.uint8)
        for _ in range(int(det.posture_history_cfg["max_age_frames"]) + 1):
            det.detect_frame(blank, use_state_judge=False)
        self.assertEqual(det._posture_hist, [])

    def test_detect_frame_holds_single_frame_flip(self):
        det = LiveRibbonDetector()
        # 이력 기제만 보는 모의 장면이라 직하방 시점에 고정한다. 비스듬 보정(2026-12-10)에서는 같은 윗면 사각형만으로
        # 누운 야쿠르트형도 standing 8.4cm로 풀려 기제와 무관하게 순서가 바뀐다(experiments/20261210_claude_view_audit 6절).
        det.reload_pose(OLD_POSE)
        frame = np.full((972, 1296, 3), 128, dtype=np.uint8)
        cx, cy = -6.0, 18.0
        lying_px = _rect_px(det, cx - 2.2, cx + 2.2, cy - 4.6, cy + 4.6, z=2.25)  # 누운 야쿠르트형(폭 4.4, 길이 9.2)
        stand_px = _rect_px(det, cx - 2.0, cx + 2.0, cy - 2.1, cy + 2.1, z=2.25)  # 세운 야쿠르트형(4.0×4.2)
        seq = []
        for poly in (lying_px, stand_px, stand_px):
            _fake_model(det, [(poly, 2, 0.93)])
            seq.append(det.detect_frame(frame, use_state_judge=False).objects[0].posture)
        self.assertEqual(seq, ["lying", "lying", "standing"])


class TestCupShapeUntrusted(unittest.TestCase):
    def _cup_on(self, det: LiveRibbonDetector, cx: float, cy: float):
        # 축 +x, 길이 8cm, 입구 폭 6.5cm, 좁은 끝 폭 1.6cm(색종이 조각이 붙은 것 같은 비물리 형상), z=3.0 평면
        rob = np.array([[cx - 4.0, cy - 3.25, 3.0], [cx - 4.0, cy + 3.25, 3.0], [cx + 4.0, cy + 0.8, 3.0], [cx + 4.0, cy - 0.8, 3.0]])
        poly = det.robot_to_pixel_3d(rob)
        _fake_model(det, [(poly, 2, 0.93)])
        frame = np.full((972, 1296, 3), 128, dtype=np.uint8)  # 회색이라 엄격 색 제거로 바뀌는 화소가 없다
        b = det.detect_frame(frame, use_state_judge=False)
        o = b.objects[0]
        return o, b.cup_observations[o.track_id], b.sheet_overlap_cm2[o.track_id], b.footprints_cm[o.track_id]

    def test_overlapping_cup_with_implausible_taper_is_untrusted_and_blocks_precise_grasp(self):
        from dofbot_hybrid.grasp_strategy import select_grasp_strategy

        det = LiveRibbonDetector()
        bx, by = det.sheets["paper"]["center_cm"]
        o, obs, ov, fp = self._cup_on(det, bx - 4.0, by - 1.0)
        self.assertGreaterEqual(ov, 2.0)
        self.assertEqual(obs.posture, "lying")
        self.assertTrue(obs.shape_untrusted, obs.reason)
        self.assertIsNone(select_grasp_strategy(o, open_gap_cm=5.82, footprint_cm=fp, cup_obs=obs, allow_rim_pinch=True))
        spec = select_grasp_strategy(o, open_gap_cm=5.82, footprint_cm=fp, cup_obs=obs, allow_rim_pinch=True, allow_reposition=True)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.grasp_primitive, "reposition")

        # 같은 모양이라도 색종이와 겹치지 않으면 형상 불신 표시를 하지 않는다(검정 매트 위 마스크는 깨끗하다는 전제)
        det2 = LiveRibbonDetector()
        _, obs_far, ov_far, _ = self._cup_on(det2, -9.0, 16.0)
        self.assertLess(ov_far, 2.0)
        self.assertFalse(obs_far.shape_untrusted)

    def test_untrusted_flag_only_changes_cup_branch(self):
        from dataclasses import replace

        from dofbot_hybrid.grasp_strategy import select_grasp_strategy

        # test_live_detector의 주황 색종이 위 누운 컵 실측 기하(신뢰 시 taper_body_enclose)
        mouth_c, bot_c = (-13.25, 9.72), (-10.55, 7.42)
        dx, dy = mouth_c[0] - bot_c[0], mouth_c[1] - bot_c[1]
        n = math.hypot(dx, dy)
        ux, uy, vx, vy = dx / n, dy / n, -dy / n, dx / n
        m_end, b_end = (mouth_c[0] + ux, mouth_c[1] + uy), (bot_c[0] - ux, bot_c[1] - uy)
        fp = [
            [m_end[0] - 3.3 * vx, m_end[1] - 3.3 * vy], [m_end[0] + 3.3 * vx, m_end[1] + 3.3 * vy],
            [b_end[0] + 2.4 * vx, b_end[1] + 2.4 * vy], [b_end[0] - 2.4 * vx, b_end[1] - 2.4 * vy],
        ]
        obj = DetectedObject(4, "plastic", 0.857, -11.46, 9.10, 5.91, 9.27, 5.51, "yolo_v10", "lying", 139.6)
        obs = CupObservation(
            is_cup_like=True, posture="lying", axis_xy=(round(ux, 4), round(uy, 4)), mouth_xy_cm=mouth_c, bottom_xy_cm=bot_c,
            mouth_width_cm=6.6, bottom_width_cm=4.8, taper_asym_cm=1.8, mouth_confidence=0.85, reason="합성",
        )
        trusted = select_grasp_strategy(obj, open_gap_cm=5.82, footprint_cm=fp, cup_obs=obs, allow_rim_pinch=True)
        self.assertEqual(trusted.grasp_primitive, "taper_body_enclose")
        untrusted = replace(obs, shape_untrusted=True)
        self.assertIsNone(select_grasp_strategy(obj, open_gap_cm=5.82, footprint_cm=fp, cup_obs=untrusted, allow_rim_pinch=True))


if __name__ == "__main__":
    unittest.main()

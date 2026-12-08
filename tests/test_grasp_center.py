"""변형 물체(비닐·종이) 파지 중심 최대 내접원 보정 테스트.

- 볼록 도형(원·정사각형·1:2 직사각형·타원)에서는 minAreaRect 중심 그대로(발동 안 함)
- 매듭 꼬리 비닐에서는 몸통 안으로, L자·초승달처럼 사각형 중심이 마스크 밖이면 마스크 안으로 이동
- plastic은 같은 마스크여도 바뀌지 않음, 폭·길이·yaw는 사각형 값 유지
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from dofbot_hybrid.live_detector import (
    GRASP_CENTER_MIC_MAX_RECT_DEPTH_CM,
    GRASP_CENTER_MIC_MIN_DEPTH_RATIO,
    LiveRibbonDetector,
    _choose_grasp_center,
    _max_inscribed_circle,
    _rect_geometry,
)


def _rot(loc: np.ndarray, cx: float, cy: float, ang_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
    return np.asarray(loc, dtype=float) @ np.array([[c, s], [-s, c]]) + np.array([cx, cy])


def circle(cx: float, cy: float, r: float, n: int = 64) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def ellipse(cx: float, cy: float, a: float, b: float, ang_deg: float, n: int = 64) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return _rot(np.column_stack([a * np.cos(t), b * np.sin(t)]), cx, cy, ang_deg)


def rectangle(cx: float, cy: float, w: float, l: float, ang_deg: float) -> np.ndarray:
    loc = np.array([[-l / 2, -w / 2], [l / 2, -w / 2], [l / 2, w / 2], [-l / 2, w / 2]])
    return _rot(loc, cx, cy, ang_deg)


def knot_tail(cx: float, cy: float, body_r: float, tail_w: float, tail_l: float, ang_deg: float, n: int = 72) -> np.ndarray:
    """원형 몸통(반지름 body_r) + 몸통 가장자리에서 tail_l 만큼 삐져나온 폭 tail_w 매듭 꼬리(묶은 비닐봉지)."""
    a0 = math.asin(tail_w / 2.0 / body_r)
    t = np.linspace(a0, 2.0 * math.pi - a0, n)
    body = np.column_stack([body_r * np.cos(t), body_r * np.sin(t)])
    tail = np.array([[body_r + tail_l, -tail_w / 2.0], [body_r + tail_l, tail_w / 2.0]])
    return _rot(np.vstack([body, tail]), cx, cy, ang_deg)


def l_shape(x0: float, y0: float, size: float = 6.0, arm: float = 2.0) -> np.ndarray:
    loc = np.array([[0, 0], [size, 0], [size, arm], [arm, arm], [arm, size], [0, size]], dtype=float)
    return loc + np.array([x0, y0])


def crescent(cx: float, cy: float, r_out: float = 3.0, r_in: float = 2.6, off: float = 1.2, n: int = 48) -> np.ndarray:
    """반지름 r_out 원에서 off 만큼 옆으로 비킨 반지름 r_in 원을 뺀 초승달."""
    xi = (r_out * r_out - r_in * r_in + off * off) / (2.0 * off)
    yi = math.sqrt(r_out * r_out - xi * xi)
    a1 = math.atan2(yi, xi)
    ta = np.linspace(a1, 2.0 * math.pi - a1, n)
    outer = np.column_stack([r_out * np.cos(ta), r_out * np.sin(ta)])
    tb = np.linspace(math.atan2(-yi, xi - off) % (2.0 * math.pi), math.atan2(yi, xi - off), n)[1:-1]
    inner = np.column_stack([off + r_in * np.cos(tb), r_in * np.sin(tb)])
    return np.vstack([outer, inner]) + np.array([cx, cy])


def depth_cm(poly: np.ndarray, xy) -> float:
    """점에서 다각형 경계까지 부호 거리(안 +, 밖 -)."""
    cnt = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
    return float(cv2.pointPolygonTest(cnt, (float(xy[0]), float(xy[1])), True))


def depth_ratio(poly: np.ndarray) -> float:
    rx, ry = _rect_geometry(poly)[:2]
    mic = _max_inscribed_circle(poly)
    assert mic is not None
    return depth_cm(poly, (rx, ry)) / mic[2]


class TestConvexShapesNeverTrigger(unittest.TestCase):
    def test_circle_square_rect_ellipse_keep_rect_center(self) -> None:
        shapes = {}
        for ang in (0.0, 17.0, 33.0, 45.0, 90.0):
            shapes[f"square5@{ang}"] = rectangle(-3.0, 18.0, 5.0, 5.0, ang)
            shapes[f"rect3x6@{ang}"] = rectangle(-3.0, 18.0, 3.0, 6.0, ang)
            shapes[f"ellipse3x1.5@{ang}"] = ellipse(-3.0, 18.0, 3.0, 1.5, ang)
        shapes["circle2.5"] = circle(-3.0, 18.0, 2.5)
        shapes["circle1.8"] = circle(6.0, 12.0, 1.8)

        for name, poly in shapes.items():
            rect_xy = _rect_geometry(poly)[:2]
            ratio = depth_ratio(poly)
            # 중심 대칭 볼록 도형은 이론상 1.0: 래스터·다각형 근사 오차만큼만 흔들리고 발동 경계 0.5와 멀다.
            self.assertGreater(ratio, 0.95, name)
            self.assertLess(ratio, 1.05, name)
            for mat in ("vinyl", "paper"):
                xy, info = _choose_grasp_center(mat, poly, rect_xy)
                self.assertIsNone(info, f"{name}/{mat}")
                self.assertEqual(xy, (float(rect_xy[0]), float(rect_xy[1])), f"{name}/{mat}")

    def test_rectangle_non_unique_mic_center_does_not_trigger(self) -> None:
        # 1:2 직사각형(3x6cm)과 1:5 직사각형(2x10cm): 최대 내접원 중심이 중심축 위 선분(길이 L-W) 전체로 유일하지 않다.
        for w, l in ((3.0, 6.0), (2.0, 10.0)):
            for ang in (0.0, 28.0, 45.0, 61.0, 135.0):
                poly = rectangle(-2.0, 17.0, w, l, ang)
                rx, ry = _rect_geometry(poly)[:2]
                u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
                # 사각형 중심과 축 양 끝 근처(±0.45(L-W)) 모두 내접 거리 W/2 → 동률 최대 내접원 중심(평탄 영역)
                for off in (0.0, 0.45 * (l - w), -0.45 * (l - w)):
                    p = np.array([rx, ry]) + off * u
                    self.assertAlmostEqual(depth_cm(poly, p), w / 2.0, delta=0.01)
                # 사각형 중심 자체가 최대 내접원 반지름 깊이라 비율≈1 → 발동하지 않으므로 끝 쏠림이 생길 여지가 없다.
                self.assertGreater(depth_ratio(poly), 0.95)
                xy, info = _choose_grasp_center("vinyl", poly, (rx, ry))
                self.assertIsNone(info)
                self.assertEqual(xy, (float(rx), float(ry)))
                # 보조 확인: 동률 평탄 영역에서도 내접원 함수는 한쪽 끝이 아닌 가운데 근처(<=0.1cm)를 고른다.
                mx, my, r = _max_inscribed_circle(poly)
                self.assertLess(math.hypot(mx - rx, my - ry), 0.1)
                # 반지름 오차 상한: 동률 허용 1px + 경계 래스터화 0.5px = 1.5px × 0.05cm = 0.075cm
                self.assertAlmostEqual(r, w / 2.0, delta=0.075)

    def test_tapered_convex_trapezoid_margin(self) -> None:
        # 비대칭 볼록(한쪽이 좁아지는 봉지) 사다리꼴 6→2cm×10cm: 비율 0.80으로 발동 경계 0.5와 여유가 있다.
        trap = np.array([[0.0, -3.0], [10.0, -1.0], [10.0, 1.0], [0.0, 3.0]]) + np.array([-3.0, 18.0])
        self.assertGreater(depth_ratio(trap), GRASP_CENTER_MIC_MIN_DEPTH_RATIO + 0.25)
        _, info = _choose_grasp_center("vinyl", trap, _rect_geometry(trap)[:2])
        self.assertIsNone(info)


class TestConcaveMasksMoveCenter(unittest.TestCase):
    def test_knot_tail_vinyl_center_moves_into_body(self) -> None:
        body_xy = (-3.0, 18.0)
        for tail_w, tail_l, ang in ((1.0, 6.0, 20.0), (1.2, 5.5, 20.0), (1.2, 5.0, -70.0)):
            poly = knot_tail(body_xy[0], body_xy[1], 3.0, tail_w, tail_l, ang)
            rect_xy = _rect_geometry(poly)[:2]
            self.assertLess(depth_ratio(poly), GRASP_CENTER_MIC_MIN_DEPTH_RATIO)  # 전제: 사각형 중심이 꼬리 쪽 얇은 곳
            self.assertLess(depth_cm(poly, rect_xy), GRASP_CENTER_MIC_MAX_RECT_DEPTH_CM)
            for mat in ("vinyl", "paper"):
                (gx, gy), info = _choose_grasp_center(mat, poly, rect_xy)
                self.assertIsNotNone(info, mat)
                # 몸통 중심(최대 내접원) 근처로 이동, 그 점의 내접 거리는 몸통 반지름에 가깝다.
                self.assertLess(math.hypot(gx - body_xy[0], gy - body_xy[1]), 0.15, mat)
                self.assertGreater(depth_cm(poly, (gx, gy)), 2.85, mat)
                self.assertLess(info["depth_ratio"], GRASP_CENTER_MIC_MIN_DEPTH_RATIO)
                self.assertGreaterEqual(info["shift_cm"], 0.5 * info["mic_radius_cm"])

    def test_dumbbell_knotted_vinyl_keeps_rect_center(self) -> None:
        # 아령형 매듭 비닐: 중앙 매듭(rect_depth >= 0.70cm)이 단단하면 ratio < 0.50이어도 부푼 끝단으로 옮기지 않는다
        thick_neck = knot_tail(-3.0, 18.0, 3.0, 1.2, 4.0, 20.0)
        rx0, ry0 = _rect_geometry(thick_neck)[:2]
        self.assertLess(depth_ratio(thick_neck), GRASP_CENTER_MIC_MIN_DEPTH_RATIO)
        self.assertGreaterEqual(depth_cm(thick_neck, (rx0, ry0)), GRASP_CENTER_MIC_MAX_RECT_DEPTH_CM)
        xy0, info0 = _choose_grasp_center("vinyl", thick_neck, (rx0, ry0))
        self.assertIsNone(info0)
        self.assertEqual(xy0, (float(rx0), float(ry0)))

        # 대칭 아령(양끝 r=3.2cm 공기 주머니, 중앙 2.0cm 매듭 목 → depth=1.0cm >= 0.70, ratio<0.50)
        t_r = np.linspace(-math.pi / 2 + 0.35, math.pi / 2 - 0.35, 24)
        t_l = np.linspace(math.pi / 2 + 0.35, 3 * math.pi / 2 - 0.35, 24)
        dumbbell = np.vstack(
            [
                np.column_stack([-4.0 + 3.2 * np.cos(t_l), 3.2 * np.sin(t_l)]),
                [[0.0, -1.0]],
                np.column_stack([4.0 + 3.2 * np.cos(t_r), 3.2 * np.sin(t_r)]),
                [[0.0, 1.0]],
            ]
        ) + np.array([-2.0, 17.0])
        rx1, ry1 = _rect_geometry(dumbbell)[:2]
        self.assertLess(depth_ratio(dumbbell), GRASP_CENTER_MIC_MIN_DEPTH_RATIO)
        self.assertGreaterEqual(depth_cm(dumbbell, (rx1, ry1)), GRASP_CENTER_MIC_MAX_RECT_DEPTH_CM)
        xy1, info1 = _choose_grasp_center("vinyl", dumbbell, (rx1, ry1))
        self.assertIsNone(info1)
        self.assertEqual(xy1, (float(rx1), float(ry1)))

    def test_rect_center_outside_mask_moves_inside(self) -> None:
        for name, poly in (("L", l_shape(-4.0, 15.0)), ("crescent", crescent(-3.0, 18.0))):
            rect_xy = _rect_geometry(poly)[:2]
            self.assertLess(depth_cm(poly, rect_xy), 0.0, name)  # 전제: 사각형 중심이 마스크 밖(빈 곳)
            for mat in ("vinyl", "paper"):
                (gx, gy), info = _choose_grasp_center(mat, poly, rect_xy)
                self.assertIsNotNone(info, f"{name}/{mat}")
                self.assertEqual(info["reason"], "rect_center_outside_mask")
                d_new = depth_cm(poly, (gx, gy))
                self.assertGreater(d_new, 0.0, f"{name}/{mat}")
                self.assertAlmostEqual(d_new, info["mic_radius_cm"], delta=0.01)
        # L자(팔 2cm) 최대 내접원 이론값: 안쪽 모서리 쪽 r = 2√2/(1+√2) ≈ 1.17cm
        mic_l = _max_inscribed_circle(l_shape(-4.0, 15.0))
        self.assertAlmostEqual(mic_l[2], 2.0 * math.sqrt(2.0) / (1.0 + math.sqrt(2.0)), delta=0.06)

    def test_closing_chord_at_new_center_never_exceeds_rect_width(self) -> None:
        # 요구 4 검토: 집게 닫힘 방향(u_min) 직선과 마스크의 교차 범위는 어떤 점에서든 minAreaRect 폭 이하
        # (다각형이 사각형 안에 있으므로). 옮긴 중심에서도 폭이 실제보다 좁게 잡히지 않음을 수치로 확인한다.
        shapes = [
            knot_tail(-3.0, 18.0, 3.0, 1.0, 6.0, 20.0),
            knot_tail(-3.0, 18.0, 3.0, 1.2, 5.0, -70.0),
            l_shape(-4.0, 15.0),
            crescent(-3.0, 18.0),
        ]
        for poly in shapes:
            cx, cy, w, l, _, u_min, _ = _rect_geometry(poly)
            (gx, gy), info = _choose_grasp_center("vinyl", poly, (cx, cy))
            self.assertIsNotNone(info)
            ts = np.linspace(-l, l, 4001)
            inside = [t for t in ts if depth_cm(poly, (gx + t * u_min[0], gy + t * u_min[1])) >= 0.0]
            self.assertTrue(inside)
            self.assertLessEqual(max(inside) - min(inside), w + 0.01)


class TestPlasticExcluded(unittest.TestCase):
    def test_plastic_and_other_same_masks_unchanged(self) -> None:
        for poly in (knot_tail(-3.0, 18.0, 3.0, 1.0, 6.0, 20.0), l_shape(-4.0, 15.0), crescent(-3.0, 18.0)):
            rect_xy = _rect_geometry(poly)[:2]
            self.assertIsNotNone(_choose_grasp_center("vinyl", poly, rect_xy)[1])  # 같은 마스크가 비닐이면 발동
            for mat in ("plastic", "other", " Plastic "):
                xy, info = _choose_grasp_center(mat, poly, rect_xy)
                self.assertIsNone(info, mat)
                self.assertEqual(xy, (float(rect_xy[0]), float(rect_xy[1])), mat)


class TestDetectFrameIntegration(unittest.TestCase):
    """detect_frame 전체 경로(가짜 YOLO 결과)에서 vinyl만 옮겨지고 폭·길이·yaw는 사각형 값 그대로인지 확인한다."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.det = LiveRibbonDetector()
        cls.frame = np.full((972, 1296, 3), 128, dtype=np.uint8)  # 색종이·적색 마커 색이 없는 회색 합성 프레임

    def _detect(self, poly_rob: np.ndarray, cls_id: int):
        det = self.det
        poly_px = det.robot_to_pixel_3d(np.column_stack([poly_rob, np.full(len(poly_rob), 1.0)]))
        x1, y1 = poly_px.min(axis=0) - 3.0
        x2, y2 = poly_px.max(axis=0) + 3.0
        box = SimpleNamespace(cls=np.array([float(cls_id)]), conf=np.array([0.93]), xyxy=np.array([[x1, y1, x2, y2]]))
        res = SimpleNamespace(
            names={0: "paper", 1: "vinyl", 2: "plastic", 3: "other"},
            boxes=[box],
            masks=SimpleNamespace(xy=[poly_px.astype(np.float32)]),
        )
        det._model = SimpleNamespace(predict=lambda *_a, **_k: [res])
        batch = det.detect_frame(self.frame, use_state_judge=False)
        self.assertEqual(len(batch.objects), 1)
        obj = batch.objects[0]
        fp = np.asarray(batch.footprints_cm[obj.track_id], dtype=float)
        return obj, fp, batch

    def test_vinyl_tail_shifted_plastic_and_convex_unchanged(self) -> None:
        tail = knot_tail(-6.0, 16.0, 2.8, 1.2, 5.0, 20.0)

        # 비닐 매듭 꼬리: 중심만 몸통 쪽으로 이동, 폭·길이·yaw는 footprint minAreaRect 값 그대로
        obj_v, fp_v, batch_v = self._detect(tail, cls_id=1)
        self.assertEqual(obj_v.material, "vinyl")
        rcx, rcy, rw, rl, _, _, ryaw = _rect_geometry(fp_v)
        self.assertIn(obj_v.track_id, batch_v.grasp_center_shifts)
        shift = batch_v.grasp_center_shifts[obj_v.track_id]
        self.assertGreater(math.hypot(obj_v.x_cm - rcx, obj_v.y_cm - rcy), 1.0)
        self.assertGreater(depth_cm(fp_v, (obj_v.x_cm, obj_v.y_cm)), GRASP_CENTER_MIC_MIN_DEPTH_RATIO * shift["mic_radius_cm"])
        self.assertAlmostEqual(obj_v.width_cm, rw, delta=0.03)
        self.assertAlmostEqual(obj_v.length_cm, rl, delta=0.03)
        self.assertAlmostEqual((obj_v.grasp_yaw_deg - ryaw + 90.0) % 180.0 - 90.0, 0.0, delta=0.3)

        # 같은 마스크라도 plastic이면 사각형 중심 그대로, 기록 없음
        obj_p, fp_p, batch_p = self._detect(tail, cls_id=2)
        self.assertEqual(obj_p.material, "plastic")
        pcx, pcy = _rect_geometry(fp_p)[:2]
        self.assertAlmostEqual(obj_p.x_cm, pcx, delta=0.03)
        self.assertAlmostEqual(obj_p.y_cm, pcy, delta=0.03)
        self.assertEqual(batch_p.grasp_center_shifts, {})

        # 볼록 타원 비닐: 사각형 중심 그대로, 기록 없음
        obj_e, fp_e, batch_e = self._detect(ellipse(-6.0, 16.0, 3.5, 2.0, 30.0), cls_id=1)
        ecx, ecy = _rect_geometry(fp_e)[:2]
        self.assertAlmostEqual(obj_e.x_cm, ecx, delta=0.03)
        self.assertAlmostEqual(obj_e.y_cm, ecy, delta=0.03)
        self.assertEqual(batch_e.grasp_center_shifts, {})


if __name__ == "__main__":
    unittest.main()

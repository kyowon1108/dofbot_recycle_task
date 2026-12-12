"""Task2 종이팩 크기 후보 맞춤·크기 고정(free_box_fit.fit_carton) 테스트 — 합성 사선 카메라로 투영한 직육면체 윤곽."""

import math
import unittest

import cv2
import numpy as np

from dofbot_hybrid.perception import free_box_fit as F

_C = np.array([0.0, -20.0, 40.0])  # 카메라 위치(로봇 cm): 앞쪽 위에서 비스듬히 내려다봄(우리 카메라와 비슷한 사선)
_LOOK = np.array([0.0, 15.0, 0.0])
_f = 900.0
_cx, _cy = 640.0, 480.0


def _rot() -> np.ndarray:
    z = _LOOK - _C
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


_R = _rot()


def r2p(pts: np.ndarray) -> np.ndarray:
    p = (np.asarray(pts, float).reshape(-1, 3) - _C) @ _R.T
    return np.stack([_f * p[:, 0] / p[:, 2] + _cx, _f * p[:, 1] / p[:, 2] + _cy], axis=1)


def p2r(px: np.ndarray, z_cm: float = 0.0) -> np.ndarray:
    px = np.asarray(px, float).reshape(-1, 2)
    d = np.stack([(px[:, 0] - _cx) / _f, (px[:, 1] - _cy) / _f, np.ones(len(px))], axis=1) @ _R
    t = (z_cm - _C[2]) / d[:, 2]
    return (_C + d * t[:, None])[:, :2]


def _box_poly(cx: float, cy: float, yaw_deg: float, w: float, l: float, h: float) -> np.ndarray:
    yr = math.radians(yaw_deg)
    c, s = math.cos(yr), math.sin(yr)
    pts = [[cx + lx * c - ly * s, cy + lx * s + ly * c, z]
           for lx in (-w / 2, w / 2) for ly in (-l / 2, l / 2) for z in (0.0, h)]
    px = r2p(np.array(pts))
    return cv2.convexHull(px.astype(np.float32).reshape(-1, 1, 2)).reshape(-1, 2)


CFG = {"posture_keep_iou": 0.02, "carton_catalog": {
    "enabled": True, "short_range_cm": [3.0, 6.5], "mid_range_cm": [3.0, 6.5], "long_range_cm": [9.0, 13.5],
    "min_long_to_mid": 1.8, "step_cm": 0.5, "refine_top_k": 6, "min_iou": 0.8, "lock_radius_cm": 3.0,
    "relock_below_iou": 0.85}}


class CartonCatalogFitTest(unittest.TestCase):
    def setUp(self) -> None:
        F.reset_carton_locks()

    def test_catalog_excludes_cube_like_sizes(self) -> None:
        sizes = F._carton_catalog(CFG["carton_catalog"], 0.5)
        self.assertTrue(sizes)
        self.assertTrue(all(c >= 1.8 * b and a <= b for a, b, c in sizes))
        self.assertNotIn((4.5, 9.5, 9.0), sizes)

    def test_lying_carton_center_and_lock(self) -> None:
        poly = _box_poly(-9.5, 18.0, 30.0, 5.0, 12.0, 3.5)  # 넓은 면이 바닥인 누운 팩(우리 보라 팩 크기)
        fit = F.fit_carton(poly, "lying", p2r, r2p, CFG)
        self.assertIsNotNone(fit)
        self.assertEqual(fit.posture, "lying")
        self.assertFalse(fit.locked)
        self.assertLess(math.hypot(fit.cx_cm + 9.5, fit.cy_cm - 18.0), 0.8)
        self.assertLess(abs(fit.length_cm - 12.0), 1.01)
        self.assertLess(fit.height_cm, 6.0)
        # 같은 자리 다음 사진: 고정된 크기로만 맞춘다(크기가 그대로).
        again = F.fit_carton(_box_poly(-9.4, 18.1, 31.0, 5.0, 12.0, 3.5), "lying", p2r, r2p, CFG)
        self.assertIsNotNone(again)
        self.assertTrue(again.locked)
        self.assertEqual(again.size_cm, fit.size_cm)

    def test_standing_carton_kept_standing(self) -> None:
        poly = _box_poly(2.0, 14.0, 0.0, 3.5, 5.0, 12.0)
        fit = F.fit_carton(poly, "standing", p2r, r2p, CFG)
        self.assertIsNotNone(fit)
        self.assertEqual(fit.posture, "standing")
        self.assertGreater(fit.height_cm, 10.0)
        self.assertLess(math.hypot(fit.cx_cm - 2.0, fit.cy_cm - 14.0), 1.0)  # 세밀 탐색 0.2cm·크기 0.5cm 간격

    def test_lock_released_when_object_replaced(self) -> None:
        F.fit_carton(_box_poly(-9.5, 18.0, 30.0, 5.0, 12.0, 3.5), "lying", p2r, r2p, CFG)
        # 같은 자리에 크기가 아주 다른 팩(세움): 고정 크기가 안 맞아 다시 고른다.
        fit = F.fit_carton(_box_poly(-9.5, 18.0, 0.0, 4.0, 6.0, 12.0), "standing", p2r, r2p, CFG)
        self.assertIsNotNone(fit)
        self.assertEqual(fit.posture, "standing")


if __name__ == "__main__":
    unittest.main()

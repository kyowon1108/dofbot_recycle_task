"""누운 테이퍼 컵 바닥 끝 단면 감싸기(`lying_bottom_enclose`) 전략 단위 시험.

치수는 이전 작업자 전달값(재측정 아님): 누운 요플레 발자국 사다리꼴 입구 6.53cm, 바닥 5.45cm, 길이 7.4cm, 검출 높이 6.0cm.
발자국 규약은 `experiments/20261208_plan_sweep/plan_sweep.py::_footprint`와 같다(물체 좌표 -x 바닥, +x 입구).
"""

from __future__ import annotations

import math
import unittest
from typing import List, Tuple
from unittest import mock

import numpy as np

from dofbot_hybrid import grasp_strategy as gs
from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.grasp_strategy import select_grasp_strategy
from dofbot_hybrid.kinematics import body_pts_m, fk_frames, pad_mid_offset_cm, servo_to_real, solve_continuous_pitch, tcp_of
from dofbot_hybrid.live_detector import CupObservation, analyze_cup_observation
from dofbot_hybrid.orchestrator import RepositionRequired, finger_gap_cm, load_orchestrator_settings, plan_pick
from dofbot_hybrid.vision_bridge import DetectedObject

MOUTH_W, BOTTOM_W, LENGTH, HEIGHT = 6.53, 5.45, 7.4, 6.0
# (위치, 입구 방향각) — 입구 +x(0°), +y(90°), -x(180°), -y(270°). 바닥 끝 목표가 작업 반경(10~24.5cm) 안에 들도록 고른 위치.
POSITIONS: Tuple[Tuple[float, float], ...] = ((0.0, 16.0), (-8.0, 15.0), (7.0, 18.0), (-4.0, 20.0))
DIRECTIONS: Tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
# 컵 축이 방사 방향(바닥 끝이 로봇 쪽, 입구가 바깥)인 배치: 기본 설정의 방향 조건(min_axis_outward_cos)을 통과한다.
RADIAL_CASES: Tuple[Tuple[float, float, float], ...] = ((0.0, 16.0, 90.0), (8.5, 14.72, 60.0), (-10.0, 17.32, 120.0))


def _lying_cup(
    x: float, y: float, mouth_dir_deg: float, *, bottom_w: float = BOTTOM_W, mouth_w: float = MOUTH_W
) -> Tuple[DetectedObject, List[List[float]]]:
    c, s = math.cos(math.radians(mouth_dir_deg)), math.sin(math.radians(mouth_dir_deg))
    local = [(-LENGTH / 2, -bottom_w / 2), (LENGTH / 2, -mouth_w / 2), (LENGTH / 2, mouth_w / 2), (-LENGTH / 2, bottom_w / 2)]
    fp = [[x + c * px - s * py, y + s * px + c * py] for px, py in local]
    obj = DetectedObject(1, "plastic", 0.9, x, y, mouth_w, LENGTH, HEIGHT, "yolo_v10", "lying", (mouth_dir_deg + 90.0) % 180.0)
    return obj, fp


def _yaw_diff(a: float, b: float) -> float:
    return abs((a - b + 90.0) % 180.0 - 90.0)


def _body_out_cos(x: float, y: float, mouth_dir_deg: float, from_end: float) -> float:
    """바닥 끝 목표점에서 몸통(입구) 쪽 방향과 로봇->목표 방사 방향의 코사인."""
    ax = (math.cos(math.radians(mouth_dir_deg)), math.sin(math.radians(mouth_dir_deg)))
    tx, ty = x - ax[0] * (LENGTH / 2 - from_end), y - ax[1] * (LENGTH / 2 - from_end)
    return (ax[0] * tx + ax[1] * ty) / math.hypot(tx, ty)


class TestLyingBottomEnclose(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = load_orchestrator_settings("conservative")
        cls.gap = finger_gap_cm(cls.settings.open_deg)
        cls.mcfg = cls.settings.materials["plastic"]
        cls.cfg = cls.mcfg["lying_bottom_enclose"]
        cls.from_end = float(cls.cfg["end_margin_cm"]) + 0.5 * float(cls.cfg["pad_span_along_axis_cm"])
        # 방향 차단만 끈 설정: 네 방향 모두에서 목표 기하를 검사하기 위함
        cls.mcfg_no_dir_guard = dict(cls.mcfg, lying_bottom_enclose=dict(cls.cfg, min_axis_outward_cos=-1.0))

    def _select(self, obj, fp, *, material_cfg=None, **kw):
        return select_grasp_strategy(
            obj,
            open_gap_cm=self.gap,
            material_cfg=self.mcfg if material_cfg is None else material_cfg,
            profile=self.settings.profile,
            footprint_cm=fp,
            allow_rim_pinch=True,
            **kw,
        )

    def _assert_bottom_geometry(self, spec, x: float, y: float, mouth_dir_deg: float, *, bottom_w: float = BOTTOM_W) -> None:
        cfg = self.cfg
        ax = (math.cos(math.radians(mouth_dir_deg)), math.sin(math.radians(mouth_dir_deg)))
        from_end = float(cfg["end_margin_cm"]) + 0.5 * float(cfg["pad_span_along_axis_cm"])
        # 목표점: 바닥 끝 중심에서 축을 따라 (끝 여유 + 패드 띠 절반)만큼 입구 쪽, 축 위
        ex = x - ax[0] * LENGTH / 2 + ax[0] * from_end
        ey = y - ax[1] * LENGTH / 2 + ax[1] * from_end
        self.assertAlmostEqual(spec.target_xy_cm[0], ex, delta=0.02)
        self.assertAlmostEqual(spec.target_xy_cm[1], ey, delta=0.02)
        # 개방 축: 컵 축에 수직
        self.assertLess(_yaw_diff(spec.grasp_yaw_deg, mouth_dir_deg + 90.0), 0.2)
        # 국소 폭: 패드 띠 먼 쪽 경계(끝 여유 + 띠 폭)의 사다리꼴 폭 = 바닥 + (입구 - 바닥) x 축 비율
        band_far = float(cfg["end_margin_cm"]) + float(cfg["pad_span_along_axis_cm"])
        local_w = bottom_w + (MOUTH_W - bottom_w) * band_far / LENGTH
        self.assertIn(f"국소 폭 {local_w:.2f}cm", spec.reason)
        # 한쪽 여유(축 오차로 늘어난 유효 폭 기준) >= 횡 오차
        eff_w = local_w + float(cfg["pad_span_along_axis_cm"]) * math.sin(math.radians(float(cfg["axis_error_deg"])))
        self.assertGreaterEqual(0.5 * (self.gap - eff_w), float(cfg["lateral_error_cm"]))
        # 닫기 폭 입력: 무부하 목표 간격 / close_width_ratio (plan_pick이 다시 곱함)
        ratio = float(load_json_config("orchestrator.json")["close_width_ratio"])
        self.assertAlmostEqual(spec.close_width_cm * ratio, float(cfg["close_gap_cm"]), delta=0.01)
        # 패드 높이: 손끝은 단면 중심(국소 반지름)보다 tip_below_equator 이상 아래, 손바닥은 윗면 위 palm_clear 이상
        r = local_w / 2.0
        open_deg = self.settings.open_deg
        tip = spec.pad_z_cm - pad_mid_offset_cm(open_deg)
        self.assertLessEqual(tip, r - float(cfg["tip_below_equator_cm"]) + 0.01)
        body = body_pts_m(open_deg) * 100.0
        inside = np.abs(body[:, 0]) < r
        above_tip = tcp_of(open_deg) * 100.0 - body[inside, 2]
        top = r + np.sqrt(r * r - body[inside, 0] ** 2)
        self.assertGreaterEqual(float(np.min(tip + above_tip - top)), float(cfg["palm_clear_cm"]) - 0.01)
        # J5: 주 정렬 해만(±8°/±15° 미세 편차 금지)
        self.assertTrue(spec.strict_j5)
        self.assertGreaterEqual(spec.n_aligned_j5, 1)
        self.assertEqual(len(spec.j5_candidates), spec.n_aligned_j5)
        self.assertEqual(spec.cup_posture, "lying")
        self.assertTrue(spec.requires_test_lift)

    def test_four_directions_geometry(self) -> None:
        for x, y in POSITIONS:
            for d in DIRECTIONS:
                with self.subTest(pos=(x, y), mouth_dir=d):
                    obj, fp = _lying_cup(x, y, d)
                    # 림 제외 + 방향 차단 해제: 네 방향 모두 같은 규칙의 바닥 끝 감싸기 기하가 나와야 한다.
                    spec = self._select(obj, fp, material_cfg=self.mcfg_no_dir_guard, exclude_primitives=("rim_pinch",))
                    self.assertIsNotNone(spec)
                    self.assertEqual(spec.grasp_primitive, "lying_bottom_enclose", spec.reason)
                    self._assert_bottom_geometry(spec, x, y, d)

    def test_default_priority_rim_then_bottom_then_none(self) -> None:
        """기본 설정 우선순위: 입구가 접근 쪽이면 림, 아니면 컵 축이 방사 방향(몸통 cos >= 하한)일 때만 바닥 끝 감싸기, 그 밖은 계획 없음."""
        thr = float(self.cfg["min_axis_outward_cos"])
        seen = set()
        for x, y in POSITIONS:
            for d in DIRECTIONS:
                with self.subTest(pos=(x, y), mouth_dir=d):
                    obj, fp = _lying_cup(x, y, d)
                    obs = analyze_cup_observation(obj, fp)
                    spec = self._select(obj, fp)
                    if obs.mouth_facing_approach:
                        expected = "rim_pinch"
                    elif _body_out_cos(x, y, d, self.from_end) >= thr:
                        expected = "lying_bottom_enclose"
                    else:
                        expected = None
                    self.assertEqual(spec.grasp_primitive if spec else None, expected, spec.reason if spec else "")
                    seen.add(expected)
        self.assertEqual(seen, {"rim_pinch", "lying_bottom_enclose", None})

    def test_body_toward_robot_is_blocked_with_reason(self) -> None:
        # 입구 +x, 왼쪽(-x) 위치: 바닥 끝(-x)에서 몸통이 로봇 쪽(+x 성분)으로 뻗어 기울인 접근의 손바닥이 윗면을 침범한다.
        obj, fp = _lying_cup(-8.0, 15.0, 0.0)
        self.assertLess(_body_out_cos(-8.0, 15.0, 0.0, self.from_end), float(self.cfg["min_axis_outward_cos"]))
        spec = self._select(obj, fp, exclude_primitives=("rim_pinch",), allow_reposition=True)
        self.assertEqual(spec.grasp_primitive, "reposition")
        self.assertIn("몸통이 로봇 쪽", spec.reason)

    def test_axis_across_radial_is_blocked_with_reason(self) -> None:
        # 입구 +x, 오른쪽 위치: 몸통은 로봇 반대쪽이 아니지만 컵 축이 방사 방향과 크게 어긋나(cos 약 0.2) 기울인 접근의 손가락 면이 기운다.
        obj, fp = _lying_cup(7.0, 18.0, 0.0)
        cos_out = _body_out_cos(7.0, 18.0, 0.0, self.from_end)
        self.assertGreater(cos_out, 0.0)
        self.assertLess(cos_out, float(self.cfg["min_axis_outward_cos"]))
        spec = self._select(obj, fp, exclude_primitives=("rim_pinch",), allow_reposition=True)
        self.assertEqual(spec.grasp_primitive, "reposition")
        self.assertIn("컵 축이 방사 방향과 어긋남", spec.reason)

    def test_radial_cases_pass_default_guard(self) -> None:
        for x, y, d in RADIAL_CASES:
            with self.subTest(pos=(x, y), mouth_dir=d):
                self.assertGreaterEqual(_body_out_cos(x, y, d, self.from_end), float(self.cfg["min_axis_outward_cos"]))
                obj, fp = _lying_cup(x, y, d)
                spec = self._select(obj, fp)
                self.assertEqual(spec.grasp_primitive, "lying_bottom_enclose", spec.reason)
                self._assert_bottom_geometry(spec, x, y, d)

    def test_aligned_j5_opens_across_cup_axis_in_fk(self) -> None:
        for x, y, d in ((0.0, 16.0, 90.0), (7.0, 18.0, 0.0), (-8.0, 15.0, 180.0)):
            with self.subTest(pos=(x, y), mouth_dir=d):
                obj, fp = _lying_cup(x, y, d)
                # 방향 조건과 무관한 J5 정렬 기하만 본다(수직에 가까운 IK 해 기준).
                spec = self._select(obj, fp, material_cfg=self.mcfg_no_dir_guard, exclude_primitives=("rim_pinch",))
                self.assertEqual(spec.grasp_primitive, "lying_bottom_enclose")
                tx, ty = spec.target_xy_cm
                sol = solve_continuous_pitch(
                    tx, ty, spec.pad_z_cm, profile=self.settings.profile, j5_deg=spec.j5_candidates[0], gripper_deg=self.settings.open_deg
                )
                self.assertIsNotNone(sol)
                t_tcp, _ = fk_frames(servo_to_real(sol.servo_deg))
                x_world = t_tcp[:3, 0]  # 평행 집게 개방 벡터
                actual = math.degrees(math.atan2(float(x_world[1]), float(x_world[0]))) % 180.0
                # 허용 = 여유 계산에 넣은 축 오차 예산(config axis_error_deg). 실측 IK는 J1 보정으로 약 1° 어긋난다.
                self.assertLess(
                    _yaw_diff(actual, d + 90.0),
                    float(self.cfg["axis_error_deg"]),
                    f"FK 개방 축 {actual:.1f}° vs 컵 축 수직 {(d + 90.0) % 180.0:.1f}°",
                )

    def test_plan_pick_end_to_end(self) -> None:
        for x, y, d in RADIAL_CASES:
            with self.subTest(pos=(x, y), mouth_dir=d):
                obj, fp = _lying_cup(x, y, d)
                spec = self._select(obj, fp)
                plan = plan_pick(obj, (obj,), self.settings.park_pose_deg, self.settings, allow_rim_pinch=True, footprint_cm=fp)
                self.assertEqual(plan.strategy_primitive, "lying_bottom_enclose")
                self.assertEqual(plan.grasp_tip_cm[:2], spec.target_xy_cm)
                self.assertIn(round(plan.grasp.real_deg[4], 2), spec.j5_candidates)
                self.assertGreater(plan.close_deg, plan.open_deg + 3.0)

    def test_big_cup_bottom_wider_than_gap_is_rejected(self) -> None:
        # 바닥 6.2cm(> 5.82 - 0.15): 바닥 끝 감싸기 불가 -> 재배치 미허용이면 None, 허용이면 사유가 남은 reposition
        obj, fp = _lying_cup(0.0, 16.0, 90.0, bottom_w=6.2, mouth_w=7.2)
        self.assertIsNone(self._select(obj, fp))
        spec = self._select(obj, fp, allow_reposition=True)
        self.assertEqual(spec.grasp_primitive, "reposition")
        self.assertIn("바닥 끝 감싸기", spec.reason)
        self.assertIn("국소 폭", spec.reason)
        with self.assertRaises(RepositionRequired):
            plan_pick(obj, (obj,), self.settings.park_pose_deg, self.settings, allow_rim_pinch=True, allow_reposition=True, footprint_cm=fp)

    def test_no_footprint_cannot_locate_bottom(self) -> None:
        obj, _ = _lying_cup(0.0, 16.0, 90.0)
        obs = analyze_cup_observation(obj, None)
        self.assertEqual(obs.posture, "lying")
        self.assertIsNone(self._select(obj, None, cup_obs=obs))
        spec = self._select(obj, None, cup_obs=obs, allow_reposition=True)
        self.assertEqual(spec.grasp_primitive, "reposition")
        self.assertIn("발자국 없음", spec.reason)

    def test_missing_taper_axis_falls_back_to_footprint_narrow_end(self) -> None:
        # 테이퍼 분석 값(축·바닥 좌표)이 없는 관측: 발자국 주축의 좁은 끝을 바닥으로 쓴다.
        bare = CupObservation(is_cup_like=True, posture="lying", reason="테이퍼 분석 실패 가정")
        for x, y, d in RADIAL_CASES:
            with self.subTest(pos=(x, y), mouth_dir=d):
                obj, fp = _lying_cup(x, y, d)
                spec = self._select(obj, fp, cup_obs=bare)
                self.assertEqual(spec.grasp_primitive, "lying_bottom_enclose")
                self.assertIn("발자국 주축", spec.reason)
                self._assert_bottom_geometry(spec, x, y, d)

    def test_exclude_primitives_fallback_chain(self) -> None:
        obj, fp = _lying_cup(0.0, 16.0, 270.0)  # 입구가 로봇 쪽(-y)
        self.assertEqual(self._select(obj, fp).grasp_primitive, "rim_pinch")
        # 기본 설정: 림을 빼면 바닥 끝은 몸통이 로봇 쪽이라 차단 -> 계획 없음
        self.assertIsNone(self._select(obj, fp, exclude_primitives=("rim_pinch",)))
        # 방향 차단 해제 시 제외 목록대로 다음 후보로 넘어간다
        nog = self.mcfg_no_dir_guard
        self.assertEqual(self._select(obj, fp, material_cfg=nog).grasp_primitive, "rim_pinch")
        self.assertEqual(
            self._select(obj, fp, material_cfg=nog, exclude_primitives=("rim_pinch",)).grasp_primitive, "lying_bottom_enclose"
        )
        self.assertIsNone(self._select(obj, fp, material_cfg=nog, exclude_primitives=("rim_pinch", "lying_bottom_enclose")))

    def test_other_objects_do_not_reach_new_strategy(self) -> None:
        """세운 컵·야쿠르트·종이·비닐과 기존 테이퍼 허리 파지 컵은 새 전략 함수를 부르지 않고 기존 프리미티브를 유지한다."""
        rect = lambda x, y, w, l, deg: [  # noqa: E731
            [round(x + math.cos(math.radians(deg)) * px - math.sin(math.radians(deg)) * py, 3),
             round(y + math.sin(math.radians(deg)) * px + math.cos(math.radians(deg)) * py, 3)]
            for px, py in ((-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2))
        ]
        cases = [
            (DetectedObject(1, "plastic", 0.9, 0.0, 16.0, 4.2, 4.2, 8.4, "yolo_v10", "standing", 90.0), rect(0.0, 16.0, 4.2, 4.2, 0.0), "center_enclose"),
            (DetectedObject(1, "plastic", 0.9, -5.0, 17.0, 4.2, 8.4, 3.86, "yolo_v10", "lying", 135.0), rect(-5.0, 17.0, 4.2, 8.4, 45.0), "center_enclose"),
            (DetectedObject(1, "plastic", 0.9, 5.0, 18.0, 6.6, 6.6, 6.2, "yolo_v10", "standing", 90.0), rect(5.0, 18.0, 6.6, 6.6, 0.0), "rim_pinch"),
            (DetectedObject(1, "paper", 0.9, 0.0, 16.0, 4.8, 5.2, 3.6, "yolo_v10", "mound", 90.0), rect(0.0, 16.0, 4.8, 5.2, 0.0), "center_enclose"),
            (DetectedObject(1, "vinyl", 0.9, -6.0, 18.0, 7.0, 10.0, 2.21, "yolo_v10", "flat", 0.0), rect(-6.0, 18.0, 7.0, 10.0, 90.0), "center_enclose"),
            # 기존 시험의 좁은 바닥(4.0cm) 대각선 누운 컵: 허리 파지가 먼저 성립하므로 새 전략까지 가지 않는다.
            (DetectedObject(1, "plastic", 0.95, -5.2, 18.9, 5.8, 7.6, 5.5, "yolo", "lying", -45.0),
             [[-9.0, 17.9], [-6.2, 15.1], [-0.4, 18.9], [-5.2, 23.7]], "taper_body_enclose"),
        ]
        with mock.patch.object(gs, "_pick_lying_bottom_enclose_target", side_effect=AssertionError("새 전략이 호출되면 안 됨")):
            for obj, fp, expected in cases:
                with self.subTest(material=obj.material, posture=obj.posture, expected=expected):
                    spec = select_grasp_strategy(
                        obj,
                        open_gap_cm=self.gap,
                        material_cfg=self.settings.materials[obj.material],
                        profile=self.settings.profile,
                        footprint_cm=fp,
                        allow_rim_pinch=True,
                    )
                    self.assertIsNotNone(spec)
                    self.assertEqual(spec.grasp_primitive, expected, spec.reason)


if __name__ == "__main__":
    unittest.main()

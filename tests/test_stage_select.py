"""단계 2(대상 선택, `stage_select.py`) 시험: 색종이 위 제외·신뢰도 순서·VLM 재판정 규칙·VLM 판정 기억·자세 보정·고립 우선.

`TestSelectCandidates`의 4개 시험은 원본 `tests/test_orchestrator.py`(2026-12-08 단계 모듈 분리 전)에서 옮겼다. 그중
`test_low_confidence_vlm_reclassification`의 VLM 보류 기대값만 2026-12-08 선택 규칙(저신뢰 + VLM 보류 → YOLO 라벨 유지)에 맞췄다.
VLM은 가짜 predict_fn(모델 로드 없음)이다. 공용 장면·기반 클래스는 `tests/_orch_helpers.py`. Pi·로봇팔·카메라 미접속(네트워크 시도 시 실패).
실행: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $PY -m pytest -q -p no:cacheprovider tests/test_stage_select.py   (Mac Python 3.12)
"""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:  # pytest --import-mode=importlib처럼 tests 폴더를 경로에 넣지 않는 실행기 대비
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import OrchestratorTestBase, SCENE  # noqa: E402  (src 경로도 여기서 추가)

import numpy as np  # noqa: E402

from dofbot_hybrid.config import load_json_config  # noqa: E402
from dofbot_hybrid.kinematics import grip_hull_m, tcp_of  # noqa: E402
from dofbot_hybrid.live_detector import _lying_plastic_height_cm, estimate_height_and_posture  # noqa: E402
from dofbot_hybrid.orchestrator import select_candidates  # noqa: E402
from dofbot_hybrid.round_runner import _spot_key  # noqa: E402
from dofbot_hybrid.stage_select import _vlm_cache_key  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject, LocalVLMClassifier, VisionBridge  # noqa: E402

CROP = lambda obj: np.zeros((8, 8, 3), np.uint8)  # noqa: E731


class ScriptedVLM:
    """가짜 VLM 백엔드. 답(문자열 또는 예외)을 차례로 돌려주고(마지막 답 반복) 호출 수를 센다."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def __call__(self, image, hint):
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        if isinstance(answer, Exception):
            raise answer
        return answer


def _bridge(*answers):
    fake = ScriptedVLM(*answers)
    return VisionBridge(vlm_classifier=LocalVLMClassifier(fake)), fake


class TestSelectCandidates(OrchestratorTestBase):
    """`select_candidates` 후보 선택 규칙(기존 정렬 회귀)."""

    def test_select_candidates_skips_on_sheet_and_orders_by_confidence(self):
        cx, cy = self.settings.sheet_centers_cm["vinyl"]
        placed = replace(SCENE[1], x_cm=cx, y_cm=cy)
        low = replace(SCENE[2], confidence=0.30)
        log = []
        out = select_candidates([low, placed, SCENE[0]], self.settings, log=log)
        self.assertEqual([o.track_id for o in out], [1, 3])
        self.assertTrue(any("색종이 위" in m for m in log))

    def test_low_confidence_vlm_reclassification(self):
        bridge = VisionBridge(vlm_classifier=LocalVLMClassifier(predict_fn=lambda img, hint: "rigid plastic"))
        low = replace(SCENE[0], material="paper", confidence=0.2)
        out = select_candidates([low], self.settings, bridge=bridge, crop_fn=CROP)
        self.assertEqual(out[0].material, "plastic")
        self.assertEqual(out[0].source, "local_vlm")
        # VLM 보류(other)면 저신뢰라도 YOLO 색종이 재질로 돌아간다(예전: 후보에서 제외 → 집지 않아 확정 실점)
        bridge_other = VisionBridge(vlm_classifier=LocalVLMClassifier(predict_fn=lambda img, hint: "other"))
        self.assertEqual(select_candidates([low], self.settings, bridge=bridge_other, crop_fn=CROP), [low])

    def test_select_candidates_defers_tall_object_whose_sheet_blocks_behind_object(self) -> None:
        v = DetectedObject(1, "vinyl", 0.94, -1.37, 11.34, 6.75, 14.09, 2.21, "yolo_v10", "flat", 0.0)
        p = DetectedObject(2, "plastic", 0.945, 8.07, 18.49, 4.08, 6.67, 8.4, "yolo_v10", "standing", 0.0)
        pa = DetectedObject(3, "paper", 0.94, -11.68, 15.8, 4.9, 5.41, 3.66, "yolo_v10", "mound", 0.0)
        ordered = select_candidates([v, p, pa], self.settings)
        self.assertLess(
            [o.track_id for o in ordered].index(3),
            [o.track_id for o in ordered].index(2),
        )

    def test_select_candidates_defers_object_whose_own_sheet_is_occupied(self) -> None:
        """2026-12-11 실기: 종이팩이 파랑을 차지한 상태에서 종이공을 먼저 고르면 색종이 밖 인접 놓기(시험 실패)."""
        bx, by = self.settings.sheet_centers_cm["paper"]
        pack_on_blue = DetectedObject(9, "paper", 0.95, bx, by, 3.5, 5.0, 12.0, "yolo_v10", "standing", 0.0)
        ball = DetectedObject(1, "paper", 0.99, 5.3, 10.7, 4.7, 4.9, 4.5, "yolo_v10", "mound", 0.0)
        cup = DetectedObject(2, "plastic", 0.80, -6.0, 15.0, 4.2, 4.2, 8.5, "yolo_v10", "standing", 0.0)
        ordered = [o.track_id for o in select_candidates([pack_on_blue, ball, cup], self.settings)]
        self.assertEqual(ordered, [2, 1])  # 신뢰도는 종이공이 높지만 파랑이 차 있어 뒤로

    def test_select_candidates_vlm_relabel_excludes_already_on_own_sheet(self) -> None:
        gx, gy = self.settings.sheet_centers_cm["vinyl"]
        misread_vinyl = DetectedObject(7, "paper", 0.45, gx, gy, 5.5, 8.0, 2.2, "yolo_v10", "flat", 0.0)
        vlm = LocalVLMClassifier(lambda _img, _hint: "vinyl")
        bridge = VisionBridge(vlm_classifier=vlm)
        log = []
        cands = select_candidates(
            [misread_vinyl],
            self.settings,
            bridge=bridge,
            crop_fn=lambda _o: np.zeros((10, 10, 3), dtype=np.uint8),
            log=log,
        )
        self.assertEqual(cands, [])
        self.assertTrue(any("이미 vinyl 색종이 위" in line for line in log))


class TestVLMMaterialRules(OrchestratorTestBase):
    """2-1 재질 확정: VLM이 YOLO 라벨을 망치지 못하게 한다(실기 33크롭 YOLO 32/33, VLM 14/33)."""

    OTHER = DetectedObject(9, "other", 0.90, 4.0, 13.0, 5.0, 8.0, 3.5, "yolo_v10", "unknown", 0.0)
    LOW_PAPER = DetectedObject(4, "paper", 0.30, 4.0, 13.0, 4.5, 5.0, 3.4, "yolo_v10", "mound", 0.0)

    def test_yolo_other_is_asked_and_adopts_vlm_material(self) -> None:
        bridge, fake = _bridge("thin plastic film")
        log = []
        out = select_candidates([self.OTHER], self.settings, bridge=bridge, crop_fn=CROP, log=log)
        self.assertEqual(fake.calls, 1)
        self.assertEqual([(o.track_id, o.material, o.source) for o in out], [(9, "vinyl", "local_vlm")])
        # 재질이 바뀌었으니 높이·자세도 새 재질(비닐 flat)로 다시 추정한다
        self.assertEqual((out[0].posture, out[0].height_cm), estimate_height_and_posture("vinyl", 4.0, 13.0, 5.0, 8.0, (0.0, 1.0)))
        self.assertTrue(any("VLM 재라벨: other#9 → vinyl" in m for m in log))

    def test_yolo_other_is_excluded_when_vlm_abstains_fails_or_is_missing(self) -> None:
        for answer, reason in (("other", "VLM 보류(other)"), ("paper or vinyl", "VLM 보류(other)"),
                               (RuntimeError("MPS 오류"), "VLM 실패")):
            with self.subTest(answer=answer):
                bridge, fake = _bridge(answer)
                log = []
                self.assertEqual(select_candidates([self.OTHER], self.settings, bridge=bridge, crop_fn=CROP, log=log), [])
                self.assertEqual(fake.calls, 1)
                self.assertTrue(any(m.startswith("제외: other#9") and reason in m for m in log), log)
        log = []
        self.assertEqual(select_candidates([self.OTHER], self.settings, log=log), [])
        self.assertTrue(any("제외: other#9" in m and "VLM 없음" in m for m in log), log)

    def test_low_confidence_yolo_label_returns_when_vlm_abstains_fails_to_parse_or_raises(self) -> None:
        for answer in ("other", "paper or vinyl", RuntimeError("MPS 오류")):
            with self.subTest(answer=answer):
                bridge, fake = _bridge(answer)
                log = []
                out = select_candidates([self.LOW_PAPER], self.settings, bridge=bridge, crop_fn=CROP, log=log)
                self.assertEqual(out, [self.LOW_PAPER])  # 재질·신뢰도·출처 그대로
                self.assertEqual(fake.calls, 1)
                self.assertTrue(any("YOLO 라벨 유지: paper#4" in m for m in log), log)

    def test_confident_yolo_label_never_asks_vlm(self) -> None:
        confident = replace(self.LOW_PAPER, confidence=0.90)
        bridge, fake = _bridge("rigid plastic")
        out = select_candidates([confident], self.settings, bridge=bridge, crop_fn=CROP)
        self.assertEqual(fake.calls, 0)
        self.assertEqual(out, [confident])

    def test_vlm_override_policy(self) -> None:
        self.assertEqual(load_json_config("vision.json")["vlm_override"], "low_conf_only")
        bridge, _ = _bridge("rigid plastic")
        out = select_candidates([self.LOW_PAPER], self.settings, bridge=bridge, crop_fn=CROP)
        self.assertEqual([o.material for o in out], ["plastic"])  # 기본: YOLO 저신뢰라 VLM을 따른다

        log = []
        out = select_candidates([self.LOW_PAPER], self.settings, bridge=bridge, crop_fn=CROP, log=log,
                                vlm_override="never")
        self.assertEqual(out, [self.LOW_PAPER])
        self.assertTrue(any("불일치 → YOLO 라벨 유지(vlm_override=never)" in m for m in log), log)
        # never여도 YOLO other는 VLM이 판정한다
        out = select_candidates([self.OTHER], self.settings, bridge=bridge, crop_fn=CROP, vlm_override="never")
        self.assertEqual([o.material for o in out], ["plastic"])

        with self.assertRaises(ValueError):
            select_candidates([self.LOW_PAPER], self.settings, vlm_override="always")

    def test_vlm_other_policy_skip_blocks_escalation_without_breaking_allow_default(self) -> None:
        bridge, fake = _bridge("rigid plastic")
        log_skip = []
        out_skip = select_candidates(
            [self.OTHER, SCENE[0]],
            self.settings,
            bridge=bridge,
            crop_fn=CROP,
            log=log_skip,
            vlm_other_policy="skip",
        )
        self.assertEqual(fake.calls, 0)
        self.assertEqual([o.track_id for o in out_skip], [SCENE[0].track_id])
        self.assertTrue(any("other#9" in m and "vlm_other_policy=skip" in m for m in log_skip), log_skip)

        # 기본값 allow는 기존대로 VLM에 묻고 승격 가능
        out_allow = select_candidates([self.OTHER], self.settings, bridge=bridge, crop_fn=CROP)
        self.assertEqual(fake.calls, 1)
        self.assertEqual([o.material for o in out_allow], ["plastic"])

        with self.assertRaises(ValueError):
            select_candidates([self.OTHER], self.settings, vlm_other_policy="invalid")


class TestVLMCache(OrchestratorTestBase):
    """판 안 VLM 판정 기억: 물체를 옮길 때마다 `select_candidates`가 다시 불려도 같은 자리는 다시 묻지 않는다."""

    LOW_PAPER = TestVLMMaterialRules.LOW_PAPER

    def test_cache_reuses_answer_for_same_spot_within_round(self) -> None:
        bridge, fake = _bridge("rigid plastic")
        cache = {}
        log = []
        for _ in range(3):
            out = select_candidates([self.LOW_PAPER], self.settings, bridge=bridge, crop_fn=CROP, log=log, vlm_cache=cache)
            self.assertEqual([o.material for o in out], ["plastic"])
        self.assertEqual(fake.calls, 1)
        self.assertEqual(sum("VLM 판정 재사용: paper#4" in m for m in log), 2)

        # 다음 프레임: track_id가 바뀌고 중심이 같은 격자(2.5cm) 안에서 흔들려도 재사용
        jitter = replace(self.LOW_PAPER, track_id=12, x_cm=4.3, y_cm=12.8)
        select_candidates([jitter], self.settings, bridge=bridge, crop_fn=CROP, vlm_cache=cache)
        self.assertEqual(fake.calls, 1)
        # 다른 자리 물체는 새로 묻는다
        select_candidates([replace(self.LOW_PAPER, x_cm=12.0)], self.settings, bridge=bridge, crop_fn=CROP, vlm_cache=cache)
        self.assertEqual(fake.calls, 2)

    def test_without_cache_every_call_asks_again(self) -> None:
        bridge, fake = _bridge("rigid plastic")
        for _ in range(2):
            select_candidates([self.LOW_PAPER], self.settings, bridge=bridge, crop_fn=CROP)
        self.assertEqual(fake.calls, 2)

    def test_cache_keeps_abstain_but_not_exceptions(self) -> None:
        other = TestVLMMaterialRules.OTHER
        bridge, fake = _bridge("other")
        cache = {}
        for _ in range(2):
            self.assertEqual(select_candidates([other], self.settings, bridge=bridge, crop_fn=CROP, vlm_cache=cache), [])
        self.assertEqual(fake.calls, 1)

        bridge, fake = _bridge(RuntimeError("일시 오류"), "thin plastic film")
        cache = {}
        self.assertEqual(select_candidates([other], self.settings, bridge=bridge, crop_fn=CROP, vlm_cache=cache), [])
        self.assertEqual(cache, {})
        out = select_candidates([other], self.settings, bridge=bridge, crop_fn=CROP, vlm_cache=cache)
        self.assertEqual(([o.material for o in out], fake.calls), (["vinyl"], 2))

    def test_cache_key_matches_round_runner_spot_key(self) -> None:
        for obj in (*SCENE, self.LOW_PAPER, replace(self.LOW_PAPER, x_cm=-3.76, y_cm=21.26), TestVLMMaterialRules.OTHER):
            self.assertEqual(_vlm_cache_key(obj), _spot_key(obj))


class TestPlasticRelabelPosture(OrchestratorTestBase):
    """VLM이 plastic으로 고친 물체도 검출기와 같은 테이퍼 비대칭 강등(누운 사다리꼴 컵 → lying)을 받는다."""

    # 6.5×6.72cm(세장비 1.034 ≤ 1.06)라 estimate_height_and_posture만으로는 정립 컵(standing 6.2cm)이 된다
    CUP = DetectedObject(11, "vinyl", 0.30, -6.0, 14.0, 6.5, 6.72, 2.2, "yolo_v10", "flat", 0.0)
    # 입구 6.5cm ↔ 바닥 5.0cm 사다리꼴 외곽선(누운 컵)
    TRAPEZOID = [[-8.5, 10.64], [-3.5, 10.64], [-2.75, 17.36], [-9.25, 17.36]]
    # 대칭 사각 플랜지 외곽선(정립 컵)
    SQUARE = [[-9.25, 10.64], [-2.75, 10.64], [-2.75, 17.36], [-9.25, 17.36]]

    def _relabel(self, footprint):
        bridge, _ = _bridge("rigid plastic")
        log = []
        fp_fn = None if footprint is None else (lambda _o: footprint)
        out = select_candidates([self.CUP], self.settings, bridge=bridge, crop_fn=CROP, footprint_fn=fp_fn, log=log)
        self.assertEqual([o.material for o in out], ["plastic"])
        return out[0], log

    def test_tapered_footprint_demotes_relabeled_cup_to_lying(self) -> None:
        cup, log = self._relabel(self.TRAPEZOID)
        self.assertEqual((cup.posture, cup.height_cm), ("lying", _lying_plastic_height_cm(6.5)))
        self.assertTrue(any("자세 보정: plastic#11 standing→lying" in m for m in log), log)

    def test_symmetric_footprint_or_missing_footprint_keeps_standing(self) -> None:
        for footprint in (self.SQUARE, None):
            with self.subTest(footprint=footprint):
                cup, log = self._relabel(footprint)
                self.assertEqual((cup.posture, cup.height_cm), ("standing", 6.2))
                self.assertFalse(any("자세 보정" in m for m in log))


class TestIsolatedFirst(OrchestratorTestBase):
    """2-3 정렬: 같은 우선순위 안에서 고립된 물체를 먼저(혼잡 = 가장 가까운 이웃 후보와의 가장자리 거리 < 열린 손가락 여유)."""

    def test_crowded_pair_goes_after_isolated_object(self) -> None:
        a = DetectedObject(1, "paper", 0.95, -4.0, 14.0, 4.0, 4.0, 3.0, "yolo_v10", "mound", 0.0)
        b = DetectedObject(2, "vinyl", 0.90, 0.5, 14.0, 4.0, 4.0, 2.0, "yolo_v10", "flat", 0.0)  # a와 가장자리 0.5cm
        c = DetectedObject(3, "plastic", 0.70, 8.0, 20.0, 4.2, 4.2, 3.0, "yolo_v10", "lying", 0.0)
        log = []
        self.assertEqual([o.track_id for o in select_candidates([a, b, c], self.settings, log=log)], [3, 1, 2])
        # 여유 = (7.31 - 4.0)/2 = 1.655cm > 0.5cm
        self.assertTrue(any("혼잡(뒤로): paper#1 이웃 vinyl#2 가장자리 거리 0.50cm < 열린 손가락 여유 1.65cm" in m
                            for m in log), log)
        # 떨어져 있으면 기존 순서(신뢰도)
        b_far = replace(b, x_cm=6.0, y_cm=12.0)
        self.assertEqual([o.track_id for o in select_candidates([a, b_far, c], self.settings)], [1, 2, 3])

    def test_footprint_gap_overrides_equivalent_circle(self) -> None:
        # 2×10cm 비닐 둘이 중심 5cm 간격: 등가 원으로는 가장자리 0.53cm(혼잡), 실제 외곽선 간격은 3.0cm(여유 2.655cm보다 큼)
        a = DetectedObject(1, "vinyl", 0.95, -4.0, 15.0, 2.0, 10.0, 2.0, "yolo_v10", "flat", 0.0)
        b = DetectedObject(2, "vinyl", 0.90, 1.0, 15.0, 2.0, 10.0, 2.0, "yolo_v10", "flat", 0.0)
        c = DetectedObject(3, "paper", 0.70, 10.0, 22.0, 4.0, 4.0, 3.0, "yolo_v10", "mound", 0.0)
        rect = lambda o: [[o.x_cm - 1.0, o.y_cm - 5.0], [o.x_cm + 1.0, o.y_cm - 5.0],  # noqa: E731
                          [o.x_cm + 1.0, o.y_cm + 5.0], [o.x_cm - 1.0, o.y_cm + 5.0]]
        self.assertEqual([o.track_id for o in select_candidates([a, b, c], self.settings)], [3, 1, 2])
        self.assertEqual([o.track_id for o in select_candidates([a, b, c], self.settings, footprint_fn=rect)], [1, 2, 3])

    def test_blocking_keys_stay_ahead_of_isolation(self) -> None:
        px, py = self.settings.sheet_centers_cm["paper"]
        wrong_vinyl = DetectedObject(1, "vinyl", 0.80, px, py, 4.0, 4.0, 2.0, "yolo_v10", "flat", 0.0)
        paper = DetectedObject(2, "paper", 0.90, px + 4.3, py, 4.0, 4.0, 3.0, "yolo_v10", "mound", 0.0)  # 가장자리 0.3cm
        plastic = DetectedObject(3, "plastic", 0.95, -6.0, 12.0, 4.0, 4.0, 3.0, "yolo_v10", "lying", 0.0)
        out = select_candidates([paper, plastic, wrong_vinyl], self.settings)
        # 다른 색종이 점유 회수(혼잡이어도 최우선) → 고립 → 혼잡
        self.assertEqual([o.track_id for o in out], [1, 3, 2])

    def test_crowd_config_matches_gripper_geometry(self) -> None:
        # orchestrator.json 값이 집게 형상 표(열린 J6에서 손끝 4cm 띠의 개방축 폭) 계산값과 같은지 확인
        j6 = self.settings.open_deg
        hull_cm = grip_hull_m(j6) * 100.0
        band = hull_cm[hull_cm[:, 2] >= tcp_of(j6) * 100.0 - 4.0]
        width = float(band[:, 0].max() - band[:, 0].min())
        self.assertAlmostEqual(load_json_config("orchestrator.json")["select_crowd_open_outer_width_cm"], width, delta=0.01)


if __name__ == "__main__":
    unittest.main()

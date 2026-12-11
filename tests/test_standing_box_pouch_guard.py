"""납작 봉지(초코파이) 오인 방지: 세운 빨강 종이팩은 종이, 실제 납작 초코파이 봉지는 비닐로 남는지 합성 마스크로 검증한다.

2026-12-11 사용자 실기 보고: 세운 빨강·흰 'Picnic' 종이팩을 v14가 snack_bag(비닐 0.96)로 보고 초코파이 색 규칙이
flat_pouch 4.5cm로 덮어썼다(`configs/vision.json` `standing_box_pouch_guard`, `.omc/research/picnic_vinyl/REPORT.md`).
"""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dofbot_hybrid.live_detector import DetectionBatch, LiveRibbonDetector

KINDPOSE_NAMES = dict(enumerate((
    "paper_ball", "carton_standing", "carton_lying", "snack_bag_front", "snack_bag_back",
    "vinyl_bundle", "bottle_standing", "bottle_lying", "cup_standing", "cup_lying", "cup_upside_down",
)))
LEGACY_NAMES = {0: "paper", 1: "plastic", 2: "vinyl"}
RED_BGR = (30, 30, 200)  # 초코파이 색 규칙(H 172~8) 안의 빨강
PICNIC_LIKE_CM = (6.0, 4.0, 11.0)  # 세운 소형 종이팩 근사(Picnic 실제 치수 미확인)
CHOCOPIE_FLAT_CM = (12.0, 8.5, 3.5)  # task_spec.json chocopie.size_cm
FAR_CENTER = (10.0, 20.0)  # 카메라 직하점에서 먼 작업판 자리(세운 상자 1차 투영 길이/폭 약 2.2, 납작 초코파이 약 1.4)


@pytest.fixture
def detector() -> LiveRibbonDetector:
    det = LiveRibbonDetector(latent_mode="off")
    assert det.oblique_fitter is not None, "현재 비스듬 보정에서만 규칙이 동작한다"
    return det


def _observe(
    detector: LiveRibbonDetector, names: dict[int, str], class_id: int, size_cm: tuple[float, float, float],
    *, center: tuple[float, float] = FAR_CENTER, color: tuple[int, int, int] = RED_BGR, confidence: float = 0.96,
) -> DetectionBatch:
    """W×L×H 직육면체를 실제 카메라 보정으로 투영해 칠하고, 모델 호출에서만 같은 마스크의 합성 검출을 넘긴다."""
    width, length, height = size_cm
    points = np.array([
        [center[0] + x, center[1] + y, z]
        for x in (-width / 2, width / 2) for y in (-length / 2, length / 2) for z in (0.0, height)
    ])
    mask = cv2.convexHull(detector.robot_to_pixel_3d(points).astype(np.float32)).reshape(-1, 2)
    frame = np.full((972, 1296, 3), 85, dtype=np.uint8)
    cv2.fillConvexPoly(frame, np.rint(mask).astype(np.int32), color)
    box = SimpleNamespace(cls=np.array([class_id]), conf=np.array([confidence]),
                          xyxy=np.array([[*mask.min(0), *mask.max(0)]]))
    res = SimpleNamespace(names=names, boxes=[box], masks=SimpleNamespace(xy=[mask]))
    detector._model = SimpleNamespace(predict=lambda *_a, **_kw: [res])
    return detector.detect_frame(frame, use_state_judge=False)


@pytest.mark.parametrize("class_id", [3, 4])
def test_standing_red_carton_labeled_snack_bag_becomes_paper(detector: LiveRibbonDetector, class_id: int) -> None:
    batch = _observe(detector, KINDPOSE_NAMES, class_id, PICNIC_LIKE_CM)
    obj, = batch.objects
    assert (obj.material, obj.kind, obj.posture, obj.known_object) == ("paper", "carton", "standing", "")
    assert obj.height_cm >= 7.0
    assert any("세운 직육면체라 납작 봉지 아님" in line for line in batch.latent_notes)


def test_flat_chocopie_pouch_stays_vinyl(detector: LiveRibbonDetector) -> None:
    batch = _observe(detector, KINDPOSE_NAMES, 3, CHOCOPIE_FLAT_CM)
    obj, = batch.objects
    assert (obj.material, obj.kind, obj.posture, obj.known_object) == ("vinyl", "snack_bag", "flat_pouch", "chocopie")
    assert not any("세운 직육면체" in line for line in batch.latent_notes)


def test_legacy_material_model_standing_red_carton_becomes_paper_and_pouch_stays(detector: LiveRibbonDetector) -> None:
    carton, = _observe(detector, LEGACY_NAMES, 2, PICNIC_LIKE_CM).objects
    assert (carton.material, carton.kind, carton.known_object) == ("paper", "", "")
    pouch, = _observe(detector, LEGACY_NAMES, 2, CHOCOPIE_FLAT_CM).objects
    assert (pouch.material, pouch.known_object) == ("vinyl", "chocopie")


def test_vinyl_bundle_is_not_reinterpreted(detector: LiveRibbonDetector) -> None:
    # 묶은 비닐은 높게 뭉칠 수 있어 규칙 대상이 아니다(흰 비닐 색).
    obj, = _observe(detector, KINDPOSE_NAMES, 5, PICNIC_LIKE_CM, color=(200, 200, 200)).objects
    assert (obj.material, obj.kind) == ("vinyl", "vinyl_bundle")


def test_guard_disabled_keeps_previous_snack_bag_result(detector: LiveRibbonDetector) -> None:
    detector._pouch_box_guard = None
    obj, = _observe(detector, KINDPOSE_NAMES, 3, PICNIC_LIKE_CM).objects
    assert (obj.material, obj.kind, obj.known_object) == ("vinyl", "snack_bag", "chocopie")


def test_test2_mode_defers_mismatched_snack_bag_to_clip_without_kind_or_name(detector: LiveRibbonDetector) -> None:
    # Test2(yolo_clip 팩토리가 켬): 형상이 납작 봉지와 맞지 않으면 종이로 강제하지 않고 종류·규격 이름만 비워 CLIP 판정 대상으로 둔다.
    detector.pouch_guard_defer_to_judge = True
    batch = _observe(detector, KINDPOSE_NAMES, 3, PICNIC_LIKE_CM)
    obj, = batch.objects
    assert (obj.material, obj.kind, obj.known_object, obj.posture) == ("vinyl", "", "", "standing")
    assert obj.height_cm >= 7.0
    assert any("CLIP 판정 위임" in line for line in batch.latent_notes)


def test_test2_mode_keeps_flat_chocopie_as_task1_object(detector: LiveRibbonDetector) -> None:
    detector.pouch_guard_defer_to_judge = True
    obj, = _observe(detector, KINDPOSE_NAMES, 3, CHOCOPIE_FLAT_CM).objects
    assert (obj.material, obj.kind, obj.known_object) == ("vinyl", "snack_bag", "chocopie")


def test_factory_enables_clip_deferral_only_for_test2() -> None:
    from dofbot_hybrid.perception.detectors import DetectorFactory

    assert DetectorFactory.create("yolo", latent_mode="off").detector.pouch_guard_defer_to_judge is False


def test_relabel_to_paper_keeps_measured_standing_box() -> None:
    from dofbot_hybrid.stage_select import _relabeled
    from dofbot_hybrid.vision_bridge import DetectedObject

    obj = DetectedObject(track_id=1, material="vinyl", confidence=0.54, x_cm=10.0, y_cm=20.0, width_cm=3.5,
                         length_cm=5.0, height_cm=13.0, source="yolo_v10", posture="standing")
    new = _relabeled(obj, "paper", 0.6, "local_vlm", None, [])
    assert (new.material, new.posture, new.height_cm) == ("paper", "standing", 13.0)

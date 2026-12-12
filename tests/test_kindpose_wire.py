"""v14 메타데이터·기하·Test2 배선을 합성 마스크와 CLIP 경계 대역으로 검증한다."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.live_detector import (
    DetectionBatch,
    LiveRibbonDetector,
    _BottleGeometry,
    _KindposeGeometryPolicy,
    resolve_kindpose_classes,
)
from dofbot_hybrid.oblique_shape import ShapeFit, family_footprint
from dofbot_hybrid.perception.detectors import DetectorFactory, YoloSceneDetector
from dofbot_hybrid.perception.yolo_clip_backend import (
    MaterialJudgeConfig,
    YoloClipConfig,
    YoloClipSceneDetector,
    _BATCH_ITEM_FIELDS,
)
from dofbot_hybrid.vision_bridge import DetectedObject, VLMResult

NAMES = dict(enumerate((
    "paper_ball", "carton_standing", "carton_lying", "snack_bag_front", "snack_bag_back",
    "vinyl_bundle", "bottle_standing", "bottle_lying", "cup_standing", "cup_lying", "cup_upside_down",
)))


@pytest.fixture
def detector() -> LiveRibbonDetector:
    return LiveRibbonDetector(latent_mode="off")


def _observe(
    detector: LiveRibbonDetector, names: dict[int, str], class_id: int, *, top: float = 0.0,
    width: float = 3.5, length: float = 5.0, color: tuple[int, int, int] = (100, 100, 100),
    confidence: float = 0.97, duplicate_id: int | None = None, top_only: bool = False,
    center: tuple[float, float] = (-6.0, 19.0),
) -> DetectionBatch:
    """지정한 직육면체를 실제 카메라 보정으로 투영하고 모델 호출에서만 합성 검출을 넘긴다."""
    points = np.array([
        [center[0] + x, center[1] + y, z]
        for x in (-width / 2, width / 2) for y in (-length / 2, length / 2) for z in ((top,) if top_only else (0, top))
    ])
    mask = cv2.convexHull(detector.robot_to_pixel_3d(points).astype(np.float32)).reshape(-1, 2)
    frame = np.full((972, 1296, 3), 85, dtype=np.uint8)
    cv2.fillConvexPoly(frame, np.rint(mask).astype(np.int32), color)
    box = SimpleNamespace(cls=np.array([class_id]), conf=np.array([confidence]),
                          xyxy=np.array([[*mask.min(0), *mask.max(0)]]))
    boxes = [box]
    if duplicate_id is not None:
        boxes.insert(0, SimpleNamespace(cls=np.array([duplicate_id]), conf=np.array([0.42]), xyxy=box.xyxy))
    res = SimpleNamespace(names=names, boxes=boxes, masks=SimpleNamespace(xy=[mask] * len(boxes)))
    detector._model = SimpleNamespace(predict=lambda *_a, **_kw: [res])
    return detector.detect_frame(frame, use_state_judge=False)


@pytest.mark.parametrize("names", [
    {i: name for i, name in NAMES.items() if i != 10},
    {**NAMES, 11: "extra"},
    {**NAMES, 10: "cup_inverted"},
    {**NAMES, 0: NAMES[1], 1: NAMES[0]},
    {i + 1: name for i, name in NAMES.items()},
    {str(i): name for i, name in NAMES.items()},
    {0: "paper", 1: "plastic", 2: "vinyl"},
])
def test_kindpose_disabled_unless_all_ids_and_names_match(names: dict[int, str]) -> None:
    assert resolve_kindpose_classes(names) == ()


@pytest.mark.parametrize(("cid", "expected"), [
    (0, ("paper", "paper_ball", "mound")),
    (1, ("paper", "carton", "standing")),
    (2, ("paper", "carton", "lying")),
    (3, ("vinyl", "snack_bag", "flat_pouch")),
    (4, ("vinyl", "snack_bag", "flat_pouch")),
    (5, ("vinyl", "vinyl_bundle", "mound")),
    (6, ("plastic", "bottle", "standing")),
    (7, ("plastic", "bottle", "lying")),
    (8, ("plastic", "cup", "standing")),
    (9, ("plastic", "cup", "lying")),
    (10, ("plastic", "cup", "inverted")),
])
def test_detection_maps_all_classes_with_no_confident_geometry_dispute(
    detector: LiveRibbonDetector, cid: int, expected: tuple[str, str, str],
) -> None:
    detector.oblique_fitter = None
    batch = _observe(detector, NAMES, cid)
    obj, = batch.objects
    assert (obj.material, obj.kind, obj.posture) == expected
    assert batch.raw_material_evidence[obj.track_id] == (expected[0], pytest.approx(0.97))


def test_legacy_detection_uses_material_name_and_keeps_kind_empty(detector: LiveRibbonDetector) -> None:
    detector.oblique_fitter = None
    batch = _observe(detector, {0: "paper", 1: "plastic", 2: "vinyl"}, 0)
    obj, = batch.objects
    assert (obj.material, obj.kind, obj.posture) == ("paper", "", "mound")


def test_kindpose_detection_rejects_unknown_id(detector: LiveRibbonDetector) -> None:
    assert not _observe(detector, NAMES, 11).objects


def test_same_mask_of_different_postures_keeps_stronger_detection(detector: LiveRibbonDetector) -> None:
    detector.oblique_fitter = None
    batch = _observe(detector, NAMES, 1, duplicate_id=2)
    obj, = batch.objects
    assert (obj.kind, obj.posture, obj.confidence) == ("carton", "standing", 0.97)
    assert any("YOLO 중복 마스크" in line for line in batch.latent_notes)


@pytest.mark.parametrize(("class_id", "top", "length", "posture"), [
    (2, 12.0, 5.0, "standing"),
    (1, 5.0, 12.0, "lying"),
])
def test_carton_uses_strong_cuboid_evidence_for_both_directions(
    detector: LiveRibbonDetector, class_id: int, top: float, length: float, posture: str,
) -> None:
    # 기하 덮어쓰기 장치 자체의 회귀 검사(설정 kindpose_geometry.enabled=true일 때). 기본 설정은 꺼짐(아래 검사).
    cfg = {**load_json_config("vision.json")["kindpose_geometry"], "enabled": True}
    detector._kindpose_geometry = _KindposeGeometryPolicy.from_config(cfg)
    batch = _observe(detector, NAMES, class_id, top=top, length=length, color=(195, 55, 180))
    obj, = batch.objects
    assert (obj.known_object, obj.kind, obj.posture) == ("paper_pack", "carton", posture)
    assert (obj.width_cm, obj.length_cm, obj.height_cm) == (3.5, length, top)
    assert any("기하 채택" in line for line in batch.latent_notes)


@pytest.mark.parametrize(("class_id", "top", "length", "yolo_posture"), [
    (2, 12.0, 5.0, "lying"),
    (1, 5.0, 12.0, "standing"),
])
def test_default_config_keeps_yolo_posture_final(
    detector: LiveRibbonDetector, class_id: int, top: float, length: float, yolo_posture: str,
) -> None:
    # 2026-12-12 사용자 결정: 자세는 YOLO 클래스가 최종. 기하가 반대로 강하게 맞아도 덮어쓰지 않는다.
    assert detector._kindpose_geometry is None
    batch = _observe(detector, NAMES, class_id, top=top, length=length, color=(195, 55, 180))
    obj, = batch.objects
    assert obj.posture == yolo_posture
    assert not any("기하 채택" in line for line in batch.latent_notes)


@pytest.mark.parametrize("center", [(-8.0, 20.0), (-8.0, 21.0)])
def test_standing_carton_top_only_recovers_base_contact_not_far_ground_projection(
    detector: LiveRibbonDetector, center: tuple[float, float],
) -> None:
    batch = _observe(detector, NAMES, 1, top=12.0, top_only=True, center=center, color=(195, 55, 180))
    obj, = batch.objects
    assert (obj.kind, obj.posture, obj.known_object) == ("carton", "standing", "paper_pack")
    assert (obj.width_cm, obj.length_cm, obj.height_cm) == (3.5, 5.0, 12.0)
    assert (obj.x_cm, obj.y_cm) == pytest.approx(center, abs=0.1)
    footprint = np.asarray(batch.footprints_cm[obj.track_id])
    assert footprint.mean(axis=0) == pytest.approx(center, abs=0.1)
    assert np.ptp(footprint, axis=0) == pytest.approx((3.5, 5.0), abs=0.1)
    assert any("윗면만 관측" in line for line in batch.latent_notes)


def test_standing_carton_does_not_use_top_plane_when_top_size_is_wrong(detector: LiveRibbonDetector) -> None:
    batch = _observe(detector, NAMES, 1, top=12.0, length=8.0, top_only=True, color=(195, 55, 180))
    assert not any("윗면만 관측" in line for line in batch.latent_notes)


def _box_fit() -> ShapeFit:
    params = (-6.0, 19.0, 0.0, 3.5, 5.0, 10.0)
    return ShapeFit(
        family="box", params=params, iou=0.91, height_cm=10.0, cx_cm=-6.0, cy_cm=19.0,
        width_cm=3.5, length_cm=5.0, yaw_deg=0.0, u_min=(1.0, 0.0), u_maj=(0.0, 1.0),
        footprint_cm=tuple(tuple(point) for point in family_footprint("box", params)),
        tall=True, scores={"box": 0.91, "mound": 0.77}, height_range_cm=(8.0, 11.0),
        occluded_frac=0.04, elapsed_ms=0.0,
    )


@pytest.mark.parametrize("change", (
    {"occluded_frac": 0.20}, {"iou": 0.72}, {"height_range_cm": (3.0, 11.0)}, {"scores": {"mound": 0.90}},
))
def test_carton_keeps_yolo_if_generic_shape_evidence_is_weak(change: dict) -> None:
    entry = resolve_kindpose_classes(NAMES)[2]
    policy = _KindposeGeometryPolicy.from_config(load_json_config("vision.json")["kindpose_geometry"])
    assert policy.from_oblique_fit(entry, replace(_box_fit(), **change)) is None


def test_carton_uses_generic_shape_evidence_without_task1_color() -> None:
    entry = resolve_kindpose_classes(NAMES)[2]
    policy = _KindposeGeometryPolicy.from_config(load_json_config("vision.json")["kindpose_geometry"])
    assert policy.from_oblique_fit(entry, _box_fit()) == "standing"


@pytest.mark.parametrize(("cid", "expected"), [
    (6, (4.2, 4.2, 8.5)),
    (7, (4.2, 8.5, 4.2)),
])
def test_bottle_color_confirms_task1_yakult_dimensions(
    detector: LiveRibbonDetector, cid: int, expected: tuple[float, float, float],
) -> None:
    detector.oblique_fitter = None
    batch = _observe(detector, NAMES, cid, color=(35, 180, 90))
    obj, = batch.objects
    assert obj.known_object == "yakult"
    assert (obj.width_cm, obj.length_cm, obj.height_cm) == expected
    _, (w, l), _ = cv2.minAreaRect(np.asarray(batch.footprints_cm[obj.track_id], dtype=np.float32))
    assert sorted((w, l)) == pytest.approx(sorted(expected[:2]), abs=0.06)


@pytest.mark.parametrize(("cid", "color"), [(6, (100, 100, 100)), (8, (35, 180, 90))])
def test_task1_yakult_requires_bottle_class_and_color(
    detector: LiveRibbonDetector, cid: int, color: tuple[int, int, int],
) -> None:
    detector.oblique_fitter = None
    obj, = _observe(detector, NAMES, cid, color=color).objects
    assert obj.known_object == ""


def test_default_test2_never_uses_task1_yakult_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dofbot_hybrid.perception.detectors._build_yolo_clip_material_judge", lambda *_: None)
    scene = DetectorFactory.create("yolo_clip")
    assert isinstance(scene, YoloClipSceneDetector)
    detector = scene.yolo.detector
    detector.oblique_fitter = None
    obj, = _observe(detector, NAMES, 6, color=(35, 180, 90)).objects
    assert obj.known_object == ""
    assert obj.height_cm <= 8.6


@pytest.mark.parametrize(("posture", "height", "length", "expected"), [
    ("standing", 7.1, 4.2, (7.1, 4.2)),
    ("standing", 9.1, 4.2, (8.6, 4.2)),
    ("lying", 4.2, 7.1, (4.2, 7.1)),
    ("lying", 4.2, 9.1, (4.2, 8.6)),
])
def test_unknown_bottle_only_caps_axis_and_keeps_short_bottles(
    posture: str, height: float, length: float, expected: tuple[float, float],
) -> None:
    foot = np.array([(-2.1, -length / 2), (2.1, -length / 2), (2.1, length / 2), (-2.1, length / 2)])
    geo = _BottleGeometry(4.2, length, height, foot).cap_axis(posture, (0.0, 0.0), 0.0, 8.6)
    assert (geo.height_cm, geo.length_cm) == expected
    assert np.ptp(geo.footprint, axis=0) == pytest.approx((4.2, expected[1]))


def test_clip_renumbers_but_only_relabels_untyped_residual(
    detector: LiveRibbonDetector, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 실제 검출 객체를 넘기고 외부 CLIP 결과 및 잔여 제안만 대역으로 둔다.
    detector.oblique_fitter = None
    primary = _observe(detector, NAMES, 0)
    legacy = DetectedObject(7, "other", 0.42, 5.0, 18.0, 4.0, 5.0, 3.1, "open_world")
    crops = {name: {} for name in _BATCH_ITEM_FIELDS}
    crops["crops_bgr"][7] = np.full((20, 20, 3), 33, dtype=np.uint8)
    seen = []

    def classify(crop: np.ndarray) -> tuple[VLMResult, SimpleNamespace]:
        seen.append(int(crop[0, 0, 0]))
        return (
            VLMResult("vinyl", None, 0.9, 0.0, "local_vlm", reason="siglip2_accept:vinyl"),
            SimpleNamespace(top_ood_bucket="empty_background", lse_score=2.0, material_margin=0.0),
        )

    yolo_scene = YoloSceneDetector(detector)
    monkeypatch.setattr(yolo_scene, "detect", lambda *_a, **_kw: primary)
    scene = YoloClipSceneDetector(
        yolo_scene, config=YoloClipConfig(material_judge=MaterialJudgeConfig(enabled=True)),
        material_judge=SimpleNamespace(classify_with_score=classify),
    )
    monkeypatch.setattr(scene, "_extract_residual_objects", lambda *_a, **_kw: ([legacy], crops, [], []))

    batch = scene.detect(np.zeros((80, 80, 3), dtype=np.uint8))
    a, b = batch.objects
    assert a == replace(primary.objects[0], track_id=1)
    assert (b.track_id, b.kind, b.material, b.source) == (2, "", "vinyl", "local_vlm")
    assert seen == [33]

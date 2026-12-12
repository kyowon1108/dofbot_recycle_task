"""어안 합성 마스크로 이력 흔들림을 검증한다. Mac Python 3.12, cm·도·px."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dofbot_hybrid.grasp_policies import PaperPackPolicy
from dofbot_hybrid.grasp_strategy import select_grasp_strategy
from dofbot_hybrid.kinematics import base_angle
from dofbot_hybrid.live_detector import DetectionBatch, LiveRibbonDetector, _PoseTrack
from dofbot_hybrid.oblique_shape import ShapeFit, family_footprint
from dofbot_hybrid.perception.detectors import YoloSceneDetector


def _axis_delta(a: float, b: float) -> float:
    return abs((a - b + 90) % 180 - 90)


def _mask(det: LiveRibbonDetector, yaw: float, x: float = -11.0) -> np.ndarray:
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    xyz = np.array([
        [x + w * c - l * s, 16.3 + w * s + l * c, z]
        for w in (-1.75, 1.75) for l in (-2.5, 2.5) for z in (0, 12)
    ])
    return cv2.convexHull(det.robot_to_pixel_3d(xyz).astype(np.float32)).reshape(-1, 2)


def _detect(det: LiveRibbonDetector, mask: np.ndarray, *, material: str = "paper") -> DetectionBatch:
    frame = np.full((972, 1296, 3), 80, dtype=np.uint8)
    cv2.fillConvexPoly(frame, np.rint(mask).astype(np.int32), (195, 55, 180))
    xyxy = np.array([[*(mask.min(0) - 3), *(mask.max(0) + 3)]])
    box = SimpleNamespace(cls=np.array([0]), conf=np.array([0.98]), xyxy=xyxy)
    res = SimpleNamespace(names={0: material}, boxes=[box], masks=SimpleNamespace(xy=[mask]))
    det._model = SimpleNamespace(predict=lambda *_a, **_kw: [res])
    batch = det.detect_frame(frame, use_state_judge=False)
    assert len(batch.objects) == 1
    if material == "paper":
        assert batch.objects[0].known_object == "paper_pack"
    return batch


def test_vertex_jitter_does_not_switch_yaw_footprint_or_j5_axis() -> None:
    det = LiveRibbonDetector()
    mask = _mask(det, 132)
    jittered = mask.copy()
    jittered[0, 0] += 3
    before = _detect(det, mask).objects[0]
    batch = _detect(det, jittered)
    obj = batch.objects[0]
    assert obj.grasp_yaw_deg == before.grasp_yaw_deg

    points = np.asarray(batch.footprints_cm[obj.track_id])
    edge = points[1] - points[0]
    assert _axis_delta(math.degrees(math.atan2(edge[1], edge[0])), obj.grasp_yaw_deg) < 0.3
    side = select_grasp_strategy(obj, open_gap_cm=5.82, profile="conservative")
    top = select_grasp_strategy(obj, open_gap_cm=5.82, profile="conservative", exclude_primitives=("side_enclose",))
    assert side is not None and side.grasp_primitive == "side_enclose" and side.strict_j5
    assert top is not None and top.grasp_primitive == "center_enclose" and top.strict_j5
    assert side.cuboid_yaw_deg == top.cuboid_yaw_deg == obj.grasp_yaw_deg
    for spec in (side, top):
        assert spec.recommended_j5_deg == spec.j5_candidates[0]
        assert _axis_delta(base_angle(*spec.target_xy_cm) - spec.recommended_j5_deg, spec.grasp_yaw_deg) < 0.1
    assert _axis_delta(top.grasp_yaw_deg, obj.grasp_yaw_deg) < 0.1
    assert PaperPackPolicy.eff_width_cm(obj.width_cm, obj.length_cm, side.grasp_yaw_deg, obj.grasp_yaw_deg) <= 5.82

    YoloSceneDetector(det).reset_history()
    fresh = _detect(det, jittered)
    assert fresh.objects[0].grasp_yaw_deg != before.grasp_yaw_deg
    raw_top = select_grasp_strategy(fresh.objects[0], open_gap_cm=5.82, exclude_primitives=("side_enclose",))
    assert raw_top is not None and abs(raw_top.recommended_j5_deg - top.recommended_j5_deg) > 4
    independent = _detect(LiveRibbonDetector(), jittered)
    assert fresh.objects == independent.objects
    assert fresh.footprints_cm == independent.footprints_cm
    assert fresh.grasp_axes_px == independent.grasp_axes_px


@pytest.mark.parametrize("true_yaw", [102, 42])
def test_physical_rotation_updates_axis(true_yaw: float) -> None:
    det = LiveRibbonDetector()
    before = _detect(det, _mask(det, 132)).objects[0]
    rotated = _detect(det, _mask(det, true_yaw)).objects[0]
    assert _axis_delta(rotated.grasp_yaw_deg, true_yaw) <= 6
    assert _axis_delta(rotated.grasp_yaw_deg, before.grasp_yaw_deg) > 20


def test_translation_drops_old_geometry() -> None:
    det = LiveRibbonDetector()
    start = _detect(det, _mask(det, 132)).objects[0]
    mask = _mask(det, 132, x=-10.2)
    mask[0, 0] += 3
    moved = _detect(det, mask)
    fresh = _detect(LiveRibbonDetector(), mask)
    assert moved.objects[0].x_cm - start.x_cm > 0.35
    assert moved.objects == fresh.objects
    assert moved.footprints_cm == fresh.footprints_cm


def test_anchor_mask_rejects_nearby_object_with_disjoint_observation() -> None:
    det = LiveRibbonDetector()
    square = np.array([[0, 0], [12, 0], [12, 12], [0, 12]])
    anchor = _PoseTrack(("cuboid",), (0.0, 12.0), square, yaw_deg=135.0)
    current = _PoseTrack(anchor.kind, (0.08, 12.0), square + (10, 0))
    assert det._match_pose_track({1: anchor}, current) is current
    displaced = replace(current, anchor_xy=(0.4, 12.0), anchor_mask=square)
    assert det._match_pose_track({1: anchor}, displaced) is displaced
    pending = {1: anchor}
    near = replace(current, anchor_mask=square)
    assert det._match_pose_track(pending, near) is anchor
    assert det._match_pose_track(pending, near) is near  # 한 프레임에서 이력을 두 번 빌리지 않는다.


def _cylinder(height: float, radius: float) -> ShapeFit:
    params = (3.0, 16.0, radius, round(radius + 0.2, 4), height)
    return ShapeFit(
        family="cyl_up", params=params, iou=0.95, height_cm=height, cx_cm=params[0], cy_cm=params[1],
        width_cm=round(2 * radius, 2), length_cm=round(2 * radius, 2), yaw_deg=0.0,
        u_min=(1.0, 0.0), u_maj=(0.0, 1.0), tall=True, scores={"cyl_up": 0.95},
        footprint_cm=tuple(tuple(point) for point in family_footprint("cyl_up", params)),
        height_range_cm=(4.0, height + 0.2), occluded_frac=0.0, elapsed_ms=1.0, ambiguous=True,
    )


def test_ambiguous_cylinder_medians_rebuild_consistent_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    det = LiveRibbonDetector()
    mask = _mask(det, 132, x=3.0)
    first, low, high = _cylinder(7.9, 2.1), _cylinder(7.4, 2.3), _cylinder(8.4, 2.0)
    certain = replace(high, ambiguous=False)
    frames = iter((first, low, high, certain, low))
    monkeypatch.setattr("dofbot_hybrid.live_detector.fit_mask_geometry", lambda *_: next(frames))

    first_batch = _detect(det, mask, material="plastic")
    assert first_batch.oblique_fits[1] is first
    second = _detect(det, mask, material="plastic").objects[0]
    assert (second.height_cm, second.width_cm, second.length_cm) == (7.65, 4.4, 4.4)
    smoothed = _detect(det, mask, material="plastic")
    obj, fit = smoothed.objects[0], smoothed.oblique_fits[1]
    assert (obj.height_cm, obj.width_cm, obj.length_cm) == (7.9, 4.2, 4.2)
    assert fit.params == first.params and fit.ambiguous and fit.height_range_cm == high.height_range_cm
    assert smoothed.footprints_cm[1] == [[round(float(p), 2) for p in point] for point in first.footprint_cm]

    assert _detect(det, mask, material="plastic").oblique_fits[1] is certain
    det.reset_posture_history()
    assert _detect(det, mask, material="plastic").oblique_fits[1] is low

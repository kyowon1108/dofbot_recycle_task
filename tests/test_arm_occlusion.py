"""실측 장치 없이 팔 픽셀 제거와 가림 지도 전환을 검증한다."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dofbot_hybrid.dashboard.server import DashboardHandler
from dofbot_hybrid.perception.arm_masker import ArmSilhouette, OcclusionMap, subtract_arm_mask
from dofbot_hybrid.perception.nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector


@pytest.fixture(scope="module")
def projector() -> VirtualNadirProjector:
    return VirtualNadirProjector()


def _object(projector: VirtualNadirProjector, tid: int, x: float, y: float, *, height: float = 3.5) -> dict:
    fp = [[x-2, y-3], [x+2, y-3], [x+2, y+3], [x-2, y+3]]
    pixels = projector.robot_xy_to_nadir_px(np.asarray(fp), z_cm=height)
    return {"track_id": tid, "x_cm": x, "y_cm": y, "width_cm": 4.0, "length_cm": 6.0,
            "height_cm": height, "posture": "lying", "object_yaw_deg": 32.0,
            "footprint_cm": fp, "mask_px": projector.nadir_poly_to_fisheye_px(pixels, z_cm=height).tolist()}


def _arm(projector: VirtualNadirProjector, *, x: float | None = None, y: float = 16.0) -> ArmSilhouette:
    core = np.zeros((NADIR_H, NADIR_W), np.uint8)
    if x is not None:
        uv = projector.robot_xy_to_nadir_px(np.array([[x, y]]), z_cm=3.5)[0]
        # configs/arm_occlusion.json hidden_overlap_ratio(0.15)를 넘겨 실제 가림 동결을 재현한다(이웃 x=13cm와는 미겹침).
        cv2.circle(core, tuple(np.rint(uv).astype(int)), 30, 1, -1)
    return ArmSilhouette(core > 0, core > 0)


def test_subtraction_only_removes_arm_overlap_and_keeps_input() -> None:
    detected = np.array([[0, 1, 1], [1, 1, 0]], dtype=np.uint8)
    arm = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.uint8)
    clean = subtract_arm_mask(detected, arm)
    assert clean.tolist() == [[False, False, True], [False, True, False]]
    assert int(detected.sum()) == 4


def test_subtraction_rejects_mixed_pixel_spaces() -> None:
    with pytest.raises(ValueError):
        subtract_arm_mask(np.zeros((2, 2)), np.zeros((2, 1)))


def test_occlusion_keeps_position_dimensions_posture_and_yaw_only_for_covered_object(projector) -> None:
    stable = _object(projector, 1, 0.0, 16.0)
    neighbor = _object(projector, 2, 13.0, 18.0)
    scene = OcclusionMap()
    scene.update([stable, neighbor], projector, _arm(projector))
    warped = dict(_object(projector, 7, 1.2, 16.3, height=8.5), width_cm=1.2,
                  length_cm=10.5, posture="standing", object_yaw_deg=102.0)
    moved = _object(projector, 2, 14.3, 18.0)

    fixed, clear = scene.update([warped, moved], projector, _arm(projector, x=0.0))

    assert {key: fixed[key] for key in stable} == stable
    assert fixed["map_frozen"] and fixed["map_frozen_reason"] == "arm_mask_overlap"
    assert clear["x_cm"] == 14.3 and not clear["map_frozen"]


def test_occlusion_retains_missing_object_until_arm_leaves(projector) -> None:
    scene = OcclusionMap()
    scene.update([_object(projector, 1, 0.0, 16.0)], projector, _arm(projector))
    hidden = scene.update([], projector, _arm(projector, x=0.0))
    assert len(hidden) == 1 and hidden[0]["map_frozen_reason"] == "arm_occluded_missing"
    assert scene.update([], projector, _arm(projector)) == []


def test_occlusion_does_not_add_first_seen_contaminated_detection(projector) -> None:
    result = OcclusionMap().update([_object(projector, 1, 0.0, 16.0)], projector, _arm(projector, x=0.0))
    assert result == []


def test_padded_overlap_alone_can_freeze_a_stable_object(projector) -> None:
    scene = OcclusionMap()
    obj = _object(projector, 1, 0.0, 16.0)
    empty = _arm(projector)
    scene.update([obj], projector, empty)
    padded = ArmSilhouette(empty.core, np.ones_like(empty.core))
    result = scene.update([obj], projector, padded)
    assert result[0]["map_frozen_reason"] == "arm_overlap_ratio"


def test_footprint_overlap_freezes_even_without_image_polygon(projector) -> None:
    scene = OcclusionMap()
    obj = dict(_object(projector, 1, 0.0, 16.0), mask_px=[])
    scene.update([obj], projector, _arm(projector))
    result = scene.update([obj], projector, _arm(projector, x=0.0))
    assert result[0]["map_frozen_reason"] == "arm_footprint_overlap"


def test_hand_teaching_bypasses_freezing_and_forgets_old_stable_objects(projector) -> None:
    scene = OcclusionMap()
    scene.update([_object(projector, 1, 0.0, 16.0)], projector, _arm(projector))
    server = SimpleNamespace(_occlusion_map=scene)
    obj = _object(projector, 2, 0.0, 16.0, height=8.5)

    shown = DashboardHandler._apply_occlusion_map(server, [obj], {"arm_joints_deg": [90.0] * 6, "hand_teaching": True})

    assert shown[0]["height_cm"] == 8.5 and not shown[0]["map_frozen"]
    assert scene.update([], projector, _arm(projector, x=0.0)) == []

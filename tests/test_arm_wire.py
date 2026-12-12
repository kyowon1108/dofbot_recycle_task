"""저장/합성 프레임만으로 원본 어안 팔 차감과 대시보드 배선을 검증한다."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from dofbot_hybrid.config import load_arm_limits
from dofbot_hybrid.dashboard import server as srv_mod
from dofbot_hybrid.grasp_policies import load_object_classes
from dofbot_hybrid.live_detector import (
    DetectionBatch,
    LiveRibbonDetector,
    _clip_with_arm_silhouette,
    _prepare_cuboid_obs_grid,
)
from dofbot_hybrid.perception.arm_masker import ArmSilhouette, OcclusionMap, RobotArmMasker
from dofbot_hybrid.perception.detectors import HybridSceneDetector, YoloSceneDetector
from dofbot_hybrid.perception.yolo_clip_backend import YoloClipSceneDetector
from dofbot_hybrid.vision_bridge import DetectedObject
from test_dashboard_arm_vision import _srv


def _polygon(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea).reshape(-1, 2)


def _carton_prediction(polygon: np.ndarray) -> SimpleNamespace:
    names = {entry.id: entry.name for entry in load_object_classes()}
    class_id = next(idx for idx, name in names.items() if name == "carton_standing")
    xyxy = np.array([[*polygon.min(axis=0), *(polygon.max(axis=0) + 1)]])
    box = SimpleNamespace(cls=np.array([class_id]), conf=np.array([0.97]), xyxy=xyxy)
    return SimpleNamespace(names=names, boxes=[box], masks=SimpleNamespace(xy=[polygon]))


def test_crop_preserves_hole_and_refuses_almost_entirely_hidden_component() -> None:
    contour = np.array([[8, 9], [64, 9], [64, 64], [8, 64]])
    hole = np.zeros((80, 80), dtype=bool)
    hole[24:35, 20:33] = True
    clipped, insufficient = _clip_with_arm_silhouette(contour, ArmSilhouette(hole, hole))
    assert clipped is not None and not insufficient and clipped.occluded
    assert clipped.bounds == (8, 9, 65, 65)
    assert not clipped.crop[24 - 9:35 - 9, 20 - 8:33 - 8].any()
    grid = _prepare_cuboid_obs_grid(clipped.contour, arm_clipped=clipped)
    plain = _prepare_cuboid_obs_grid(clipped.contour)
    assert grid is not None and plain is not None
    assert plain[2] - grid[2] > 35

    almost_all = np.ones_like(hole)
    almost_all[10:15, 10:15] = False  # 4px 하한은 넘지만 새 치수로 삼기에는 총 면적이 부족하다.
    assert _clip_with_arm_silhouette(contour, ArmSilhouette(almost_all, almost_all)) == (None, True)


def test_primary_clips_before_fitting_and_computes_fisheye_fk_once(monkeypatch: pytest.MonkeyPatch) -> None:
    detector = LiveRibbonDetector(latent_mode="off")
    corners = np.array([[x, y, z] for x in (-7.75, -4.25) for y in (16.5, 21.5) for z in (0.0, 12.0)])
    clean = np.zeros((972, 1296), dtype=np.uint8)
    hull = cv2.convexHull(np.rint(detector.robot_to_pixel_3d(corners)).astype(np.int32))
    cv2.fillConvexPoly(clean, hull, 1)
    frame = np.full((*clean.shape, 3), 85, dtype=np.uint8)
    frame[clean > 0] = (195, 55, 180)
    angles = load_arm_limits()["park_pose_deg"]

    right = int(np.nonzero(clean)[1].max())
    y = int(np.flatnonzero(clean[:, right])[0])
    arm = np.zeros_like(clean)
    cv2.rectangle(arm, (right, y - 2), (right + 65, y + 8), 1, thickness=-1)
    observed = clean | arm
    contaminated = frame.copy()
    contaminated[arm > 0] = (15, 20, 30)

    detector._model = Mock()
    detector._model.predict.return_value = [_carton_prediction(_polygon(clean))]
    expected, = detector.detect_frame(frame, use_state_judge=False).objects
    detector.reset_posture_history()
    dirty = _carton_prediction(_polygon(observed))
    dirty.boxes.append(dirty.boxes[0])
    dirty.masks.xy.append(dirty.masks.xy[0])
    # 두 번째 후보는 팔로 완전히 가린 별도 검출이다.
    arm_only = _carton_prediction(_polygon(arm))
    dirty.boxes[-1] = arm_only.boxes[0]
    dirty.masks.xy[-1] = arm_only.masks.xy[0]
    detector._model.predict.return_value = [dirty]

    projection = Mock(return_value=ArmSilhouette(arm > 0, arm > 0))
    monkeypatch.setattr(RobotArmMasker, "gripper_silhouette", projection)
    actual = YoloSceneDetector(detector).detect(contaminated, arm_joints_deg=angles, use_state_judge=False)
    obj, = actual.objects
    assert (obj.kind, obj.posture, obj.known_object) == (expected.kind, expected.posture, expected.known_object)
    assert (obj.width_cm, obj.length_cm, obj.height_cm) == (expected.width_cm, expected.length_cm, expected.height_cm)
    assert actual.boxes_px[obj.track_id][2] <= right + 1
    assert actual.arm_occluded_ids == {obj.track_id}
    assert actual.arm_mask_reason == "fk_ready"
    projection.assert_called_once_with(angles, fisheye=True)


@pytest.mark.parametrize(("joints", "expected"), [
    (None, "missing_joint_sample"), ([90.0] * 5, "invalid_joint_sample"),
    ([90.0] * 5 + [float("nan")], "invalid_joint_sample"), ([90.0] * 6, "fisheye_frame_size_mismatch"),
])
def test_yolo_does_not_project_missing_invalid_or_unregistered_frame(
    monkeypatch: pytest.MonkeyPatch, joints: list[float] | None, expected: str,
) -> None:
    detector = LiveRibbonDetector(latent_mode="off")
    detector._model = Mock()
    detector._model.predict.return_value = []
    projection = Mock()
    monkeypatch.setattr(RobotArmMasker, "gripper_silhouette", projection)
    batch = detector.detect_frame(np.zeros((32, 32, 3), np.uint8), arm_joints_deg=joints)
    assert batch.arm_mask_reason == expected
    projection.assert_not_called()


def test_hybrid_and_yolo_clip_forward_joints_and_remap_occlusion_id(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    angles = tuple(load_arm_limits()["park_pose_deg"])
    obj = DetectedObject(9, "paper", 0.97, 0, 20, 4, 6, 3.5, "test", kind="carton")
    primary = DetectionBatch([obj], {}, {}, arm_mask_reason="fk_ready", arm_occluded_ids=frozenset({9}))
    yolo = YoloSceneDetector()
    boundary = Mock(return_value=primary)
    monkeypatch.setattr(yolo.detector, "detect_frame", boundary)
    residual = Mock()
    residual.detect.return_value = DetectionBatch([], {}, {})

    hybrid = HybridSceneDetector(yolo, residual).detect(frame, arm_joints_deg=angles)
    assert hybrid.arm_occluded_ids == {1}
    assert hybrid.objects == [replace(obj, track_id=1)]
    assert residual.detect.call_args.kwargs["arm_joints_deg"] == angles
    clip = YoloClipSceneDetector(yolo=yolo)
    extraction = Mock(return_value=([], {}, [], []))
    monkeypatch.setattr(clip, "_extract_residual_objects", extraction)
    result = clip.detect(frame, arm_joints_deg=angles)
    assert result.arm_occluded_ids == {1}
    # 2026-12-12 Test2 형상 매핑: 종이 상자(carton)는 보라팩 이름 규칙(paper_pack)을 받는다(vision.json test2_shape_to_task1_rules).
    assert result.objects == [replace(obj, track_id=1, known_object="paper_pack")]
    assert extraction.call_args.kwargs["arm_joints_deg"] == angles
    assert [call.kwargs["arm_joints_deg"] for call in boundary.call_args_list] == [angles, angles]
    assert all(call.args[0] is frame for call in boundary.call_args_list)


@pytest.mark.parametrize(("elapsed", "robot_fields", "mode", "reason"), [
    (0.1, {}, "fk", "fk_ready"),
    (0.25, {}, "off", "joint_frame_window_expired"),
    (0.1, {"actual_deg": [None] * 6}, "off", "joint_sample_missing_or_expired"),
    (0.1, {"dry_run": True}, "off", "joint_state_simulated"),
    (0.1, {"torque_released": True}, "off", "hand_teaching"),
])
def test_dashboard_only_passes_frame_matched_measured_joints(
    monkeypatch: pytest.MonkeyPatch,
    elapsed: float,
    robot_fields: dict[str, bool | list[None]],
    mode: str,
    reason: str,
) -> None:
    angles = list(load_arm_limits()["park_pose_deg"])
    detector = YoloSceneDetector()
    times = iter((10.0, 10.0, 10.0, 10.0 + elapsed))
    arm_clock = lambda: next(times, 11.0)
    monkeypatch.setattr(srv_mod, "time", SimpleNamespace(monotonic=arm_clock, perf_counter=lambda: 11.0,
                                                        strftime=lambda _: "00:00:00"))
    monkeypatch.setattr(srv_mod, "fetch_robot_state", Mock(return_value={"online": True, "actual_deg": angles, **robot_fields}))
    monkeypatch.setattr(detector, "grab_frame", Mock(return_value=np.zeros((972, 1296, 3), dtype=np.uint8)))
    infer = Mock(return_value=DetectionBatch([], {}, {}, arm_mask_reason="fk_ready"))
    monkeypatch.setattr(detector.detector, "detect_frame", infer)
    monkeypatch.setattr(srv_mod, "load_json_config", Mock(return_value={"mode": "off"}))
    handler = srv_mod.DashboardHandler.__new__(srv_mod.DashboardHandler)
    handler._read_live_run_state = lambda: None
    payload = handler._vision_payload(_srv(detector), force=True)
    assert payload["ok"], payload.get("reason")
    assert payload["arm_mask_mode"] == mode
    assert payload["arm_mask_reason"] == reason
    assert infer.call_args.kwargs.get("arm_joints_deg") == (angles if mode == "fk" else None)


def test_map_keeps_dimensions_when_clipped_pixels_no_longer_overlap() -> None:
    detector = YoloSceneDetector()
    projector = detector.drift_projector()
    empty = np.zeros_like(projector.valid_fov_mask, dtype=bool)
    arm = ArmSilhouette(empty, empty)
    scene = OcclusionMap()
    stable = {"track_id": 1, "x_cm": 0.0, "y_cm": 20.0, "width_cm": 3.5,
              "length_cm": 5.0, "height_cm": 12.0, "posture": "standing"}
    scene.update([stable], projector, arm)
    uncertain = dict(stable, track_id=4, width_cm=1.0, height_cm=4.0, arm_mask_subtracted=True)
    held, = scene.update([uncertain], projector, arm)
    assert {key: held[key] for key in stable} == stable
    assert held["map_frozen_reason"] == "arm_mask_subtracted"
    visible, = scene.update([dict(stable, width_cm=3.6)], projector, arm)
    assert visible["width_cm"] == 3.6 and not visible["map_frozen"]

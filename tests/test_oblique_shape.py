"""현재 어안 보정에서 3D 형상 복원과 구 보정의 기존 경로를 검증한다."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dofbot_hybrid.live_detector import LiveRibbonDetector
from dofbot_hybrid.material_classifier import VLMResult
from dofbot_hybrid.oblique_shape import ObliqueShapeFitter, _Raster, load_oblique_view_config
from dofbot_hybrid.perception.detectors import YoloSceneDetector
from dofbot_hybrid.perception.nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector
from dofbot_hybrid.perception.yolo_clip_backend import MaterialJudgeConfig, YoloClipConfig, YoloClipSceneDetector
from dofbot_hybrid.perception.yoloe_sam_backend import RawYoloeMask

_CALIB = Path(__file__).resolve().parents[1] / "configs/calib"


def _pose(name: str) -> dict:
    return json.loads((_CALIB / name).read_text(encoding="utf-8"))


def _sample(
    family: str, xy: tuple[float, float], yaw_deg: float, size: tuple[float, float, float],
) -> np.ndarray:
    """맞춤 코드와 독립적으로 측면 경계를 밀집 표본화한다."""
    w, l, h = size
    t = np.linspace(0.0, 2.0 * math.pi, 181)
    if family == "box":
        # 각 면의 변을 조밀하게 표본화해 왜곡된 어안 곡선도 유지한다.
        edges = []
        corners = np.array([[-l / 2, -w / 2], [l / 2, -w / 2], [l / 2, w / 2], [-l / 2, w / 2]])
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            points = np.linspace(a, b, 40)
            for z in (0.0, h):
                edges.append(np.c_[points, np.full(len(points), z)])
            edges.append(np.c_[np.tile(a, (40, 1)), np.linspace(0.0, h, 40)])
        xyz = np.vstack(edges)
    elif family == "cyl_up":
        end = np.c_[w / 2 * np.cos(t), l / 2 * np.sin(t)]
        xyz = np.vstack([np.c_[end, np.full(len(end), z)] for z in (0.0, h)])
    elif family == "cyl_lying":
        xyz = np.vstack([np.c_[np.full(len(t), x), w / 2 * np.cos(t), h / 2 * (1 + np.sin(t))]
                         for x in (-l / 2, l / 2)])
    else:
        center_z = load_oblique_view_config().mound_mid_height_ratio * h
        vertical_radius = h - center_z
        rings = []
        for z in np.linspace(0.0, h, 57):
            section = math.sqrt(max(0.0, 1.0 - ((z - center_z) / vertical_radius) ** 2))
            rings.append(np.c_[l / 2 * section * np.cos(t), w / 2 * section * np.sin(t), np.full(len(t), z)])
        xyz = np.vstack(rings)
    a = math.radians(yaw_deg)
    x, y = xyz[:, 0].copy(), xyz[:, 1].copy()
    xyz[:, 0] = xy[0] + math.cos(a) * x - math.sin(a) * y
    xyz[:, 1] = xy[1] + math.sin(a) * x + math.cos(a) * y
    return xyz


def _silhouette(det: LiveRibbonDetector, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rays = det.pixel_to_robot_plane(det.robot_to_pixel_3d(xyz))
    floor_poly = cv2.convexHull(rays.astype(np.float32)).reshape(-1, 2)
    # 어안에서 픽셀 마스크를 만들어 반올림·경계 추출을 거친다.
    ring = np.vstack([np.linspace(a, b, 18) for a, b in zip(floor_poly, np.roll(floor_poly, -1, axis=0))])
    mask = np.zeros((972, 1296), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(det.robot_to_pixel(ring)).astype(np.int32)], 1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_poly = max(contours, key=cv2.contourArea).reshape(-1, 2)
    return image_poly, det.pixel_to_robot_plane(image_poly)


@pytest.mark.parametrize(
    ("family", "xy", "yaw", "size", "tol"),
    [
        ("box", (-7.0, 17.0), 32.0, (3.5, 5.0, 12.0), (0.6, 0.9, 1.1)),
        ("box", (-12.0, 13.0), -25.0, (5.0, 12.0, 3.5), (0.6, 0.9, 1.1)),
        ("cyl_up", (2.0, 16.0), 0.0, (4.2, 4.2, 8.4), (0.6, 0.6, 1.0)),
        ("cyl_up", (11.0, 13.0), 0.0, (5.4, 5.4, 6.2), (0.6, 0.6, 1.0)),
        ("cyl_lying", (8.0, 18.0), 135.0, (5.0, 7.4, 5.0), (0.8, 1.1, 1.0)),
        ("mound", (-14.0, 16.0), -35.0, (4.8, 7.5, 4.5), (1.0, 1.2, 1.6)),
        ("mound", (10.0, 18.0), 20.0, (5.0, 8.0, 3.5), (1.0, 1.2, 1.6)),
    ],
)
def test_reconstruct_shape_after_fisheye_projection(family, xy, yaw, size, tol):
    det = LiveRibbonDetector(latent_mode="off")
    det.reload_pose(_pose("ribbon_pose_current.json"))
    _, poly = _silhouette(det, _sample(family, xy, yaw, size))
    fit = ObliqueShapeFitter(det.c_rob).fit(poly, families=(family,))
    assert fit is not None
    assert fit.iou > 0.86
    assert math.dist((fit.cx_cm, fit.cy_cm), xy) < 0.9
    for actual, target, tolerance in zip((fit.width_cm, fit.length_cm, fit.height_cm), size, tol):
        assert actual == pytest.approx(target, abs=tolerance)
    if family == "box":
        assert abs((fit.yaw_deg - yaw) % 180 - 90) < 15


def _detect_one(det: LiveRibbonDetector, poly: np.ndarray):
    frame = np.full((972, 1296, 3), 128, dtype=np.uint8)
    box = SimpleNamespace(cls=np.array([0.0]), conf=np.array([0.93]),
                          xyxy=np.array([[*(poly.min(axis=0) - 4), *(poly.max(axis=0) + 4)]]))
    preds = SimpleNamespace(names={0: "paper"}, boxes=[box], masks=SimpleNamespace(xy=[poly]))
    det._model = SimpleNamespace(predict=lambda *_a, **_k: [preds])
    det.task1_known_cfg = {}
    det.reset_posture_history()
    return det.detect_frame(frame, use_state_judge=False)


def test_colorless_standing_carton_changes_detector_outputs() -> None:
    det = LiveRibbonDetector(latent_mode="off")
    det.reload_pose(_pose("ribbon_pose_current.json"))
    px, _ = _silhouette(det, _sample("box", (-8.0, 18.0), 32.0, (3.5, 5.0, 12.0)))
    batch = _detect_one(det, px)
    (obj,) = batch.objects
    assert obj.known_object == ""
    assert obj.posture == "standing"
    assert obj.height_cm == pytest.approx(12.0, abs=1.0)
    assert obj.width_cm == pytest.approx(3.5, abs=0.6)
    assert math.dist((obj.x_cm, obj.y_cm), (-8.0, 18.0)) < 0.7
    assert cv2.contourArea(np.asarray(batch.footprints_cm[obj.track_id], dtype=np.float32)) == pytest.approx(17.5, abs=3)


def test_nadir_detection_is_identical_when_feature_is_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    det = LiveRibbonDetector(latent_mode="off")
    pose = _pose("ribbon_pose_nadir_20261207.json")
    det.reload_pose(pose)
    px, _ = _silhouette(det, _sample("box", (-8.0, 18.0), 32.0, (3.5, 5.0, 12.0)))
    enabled = _detect_one(det, px)
    cfg = replace(load_oblique_view_config(), enabled=False)
    monkeypatch.setattr("dofbot_hybrid.live_detector.load_oblique_view_config", lambda: cfg)
    det.reload_pose(pose)
    disabled = _detect_one(det, px)
    assert enabled.objects == disabled.objects and enabled.objects
    assert enabled.footprints_cm == disabled.footprints_cm
    assert enabled.cup_observations == disabled.cup_observations
    assert enabled.oblique_fits == disabled.oblique_fits == {}


def test_residual_carton_is_fit_after_material_relabel() -> None:
    pose = _pose("ribbon_pose_current.json")
    det = LiveRibbonDetector(latent_mode="off")
    det.reload_pose(pose)
    det._model = SimpleNamespace(predict=lambda *_a, **_k: [])
    projector = VirtualNadirProjector(pose_payload=pose)
    px, _ = _silhouette(det, _sample("box", (-6.0, 16.0), 38.0, (3.5, 5.0, 12.0)))
    nadir_px = projector.fisheye_pts_to_nadir(px)
    mask = np.zeros((NADIR_H, NADIR_W), np.uint8)
    cv2.fillPoly(mask, [np.rint(nadir_px).astype(np.int32)], 1)
    x, y, w, h = cv2.boundingRect(mask)
    proposal = RawYoloeMask(mask.astype(bool), 0.90, "object", (x, y, x + w, y + h), int(mask.sum()))
    score = SimpleNamespace(top_ood_bucket="empty_background", lse_score=3.0, material_margin=0.2)
    verdict = VLMResult("paper", None, None, 0.0, "local_vlm", reason="siglip2_accept:paper")
    backend = YoloClipSceneDetector(
        YoloSceneDetector(det), projector=projector, latent_mode="off",
        config=YoloClipConfig(max_area_nadir_px=50000, material_judge=MaterialJudgeConfig(enabled=True)),
        yoloe_proposer=SimpleNamespace(propose=lambda *_a, **_k: ([proposal], 0.0)),
        material_judge=SimpleNamespace(classify_with_score=lambda _crop: (verdict, score),
                                       config=SimpleNamespace(model_key="test")),
    )
    frame = np.full((972, 1296, 3), 45, dtype=np.uint8)
    cv2.fillPoly(frame, [px.astype(np.int32)], (230, 230, 230))
    batch = backend.detect(frame, use_state_judge=False)
    (obj,) = batch.objects
    assert obj.material == "paper"
    assert obj.posture == "standing"
    assert obj.height_cm == pytest.approx(12.0, abs=0.8)
    assert math.dist((obj.x_cm, obj.y_cm), (-6.0, 16.0)) < 0.9


def test_hidden_silhouette_is_unknown_rather_than_background() -> None:
    visible = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 3.0]])
    model = np.array([[[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]]])
    cfg = load_oblique_view_config()
    observed = _Raster(visible, (), cfg.raster_px, cfg.raster_margin_cm)
    cropped = _Raster(visible, (), cfg.raster_px, cfg.raster_margin_cm, lambda xy: xy[:, 0] > 2.0)
    assert cropped.iou_many(model)[0] > 0.95
    assert observed.iou_many(model)[0] < 0.75
    assert cropped.hidden_fraction(model[0]) == pytest.approx(1 / 3, abs=0.07)

"""윗면 영상과 사선 3D를 함께 쓰는 컵 충돌 판정 검증. cm·픽셀, Mac Python 3.12."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import dofbot_hybrid.live_detector as live
from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.cup_posture import CupPosturePolicy, VERTICAL_HYPOTHESES
from dofbot_hybrid.oblique_shape import ShapeFit, family_footprint
from test_kindpose_wire import NAMES, _observe


@pytest.fixture
def policy():
    return CupPosturePolicy.from_config(load_json_config("vision.json")["cup_vertical_conflict"])


def _fit(posture="inverted"):
    profile = "cup_inverted" if posture == "inverted" else "cup_upright"
    params = (-6.0, 19.0, 2.9, 2.2, 5.0) if posture == "inverted" else (-6.0, 19.0, 2.2, 2.9, 5.0)
    return ShapeFit(
        family="cyl_up", params=params, iou=0.92, height_cm=5.0, cx_cm=-6.0, cy_cm=19.0,
        width_cm=5.8, length_cm=5.8, yaw_deg=0.0, u_min=(1.0, 0.0), u_maj=(0.0, 1.0),
        footprint_cm=tuple(map(tuple, family_footprint("cyl_up", params))),
        tall=True, scores={"cup_inverted": 0.80, "cup_upright": 0.80, "cup_lying": 0.79, profile: 0.92},
        height_range_cm=(5.0, 5.0), occluded_frac=0.01, elapsed_ms=0.0, profile=profile,
    )


def _image(opening: bool):
    gray = np.full((96, 96), 210, np.uint8)
    if opening:
        # 색 없이 밝게 보이는 벽과 그늘진 안쪽을 나타낸다.
        gray[:, 48:] = 178
    return np.repeat(gray[:, :, None], 3, axis=2)


def _project(points):
    return (points[:, :2] - (-6.0, 19.0)) * 18.0 + (48.0, 48.0)


@pytest.mark.parametrize(("fit_posture", "opening", "expected"), [
    ("inverted", False, "inverted"), ("standing", True, "standing"),
    ("inverted", True, "unknown"), ("standing", False, "unknown"),
])
def test_geometry_and_grayscale_must_agree(policy, fit_posture, opening, expected):
    result = policy.decide(
        _fit(fit_posture), _image(opening), np.ones((96, 96), np.uint8), (0, 0), _project, arm_occluded=False,
    )
    assert result.posture == expected


@pytest.mark.parametrize("changes", [
    {"scores": {"cup_inverted": 0.92}},
    {"scores": {"cup_upright": 0.90, "cup_lying": 0.79}},
    {"scores": {"cup_upright": 0.80, "cup_lying": 0.90}},
    {"occluded_frac": 0.15},
])
def test_uncertain_geometry_preserves_both_hypotheses(policy, changes):
    result = policy.decide(
        replace(_fit(), **changes), _image(False), np.ones((96, 96), np.uint8), (0, 0), _project, arm_occluded=False,
    )
    assert result.posture == "unknown"


@pytest.mark.parametrize(("opening", "expected"), [(False, "inverted"), (True, "standing")])
def test_ambiguous_geometry_uses_clear_top_face(policy, opening, expected):
    # 2026-12-12 Test2 실기: 3D 모호해도 윗면 명암이 막힘·열림 범위에 확실히 들면 그 자세로 정한다.
    result = policy.decide(
        replace(_fit(), ambiguous=True), _image(opening), np.ones((96, 96), np.uint8), (0, 0), _project, arm_occluded=False,
    )
    assert result.posture == expected


@pytest.mark.parametrize("cause", ["mask", "border", "dark", "arm", "small"])
def test_incomplete_or_dark_face_is_not_used_as_closed_evidence(policy, cause):
    mask = np.ones((96, 96), np.uint8)
    frame = _image(False)
    if cause == "mask":
        mask[:, :48] = 0
    if cause == "dark":
        frame.fill(10)
    origin = (44, 0) if cause == "border" else (0, 0)
    projector = (lambda points: (_project(points) - 48.0) * 0.1 + 48.0) if cause == "small" else _project
    result = policy.decide(_fit(), frame, mask, origin, projector, arm_occluded=cause == "arm")
    assert result.posture == "unknown"


@pytest.mark.parametrize(("decision", "expected", "cup_posture"), [
    # 모호(unknown)는 보류하지 않고 YOLO 자세(합성 장면에서는 세움)로 집는다.
    ("unknown", "standing", "upright"), ("inverted", "inverted", "inverted"),
    (None, "standing", "upright"),
])
def test_overlapping_vertical_masks_keep_one_object_and_transport_result(monkeypatch, decision, expected, cup_posture):
    detector = live.LiveRibbonDetector(latent_mode="off")
    if decision is None:
        detector._cup_posture_policy = None
    else:
        monkeypatch.setattr(live, "fit_mask_geometry", lambda *_args: _fit())
        detector._cup_posture_policy = SimpleNamespace(
            decide=lambda *_args, **_kwargs: SimpleNamespace(posture=decision, reason="합성 판정"),
        )
    batch = _observe(detector, NAMES, 8, duplicate_id=10, top=5.0, center=(-6.0, 19.0))
    obj, = batch.objects
    cup = batch.cup_observations[obj.track_id]
    assert (obj.kind, obj.posture, cup.posture) == ("cup", expected, cup_posture)
    assert not cup.shape_untrusted
    assert cup.posture_hypotheses == (VERTICAL_HYPOTHESES if decision is not None else ())
    assert obj.track_id in batch.footprints_cm


def test_lying_candidate_does_not_activate_vertical_conflict():
    detector = live.LiveRibbonDetector(latent_mode="off")
    detector.oblique_fitter = None
    batch = _observe(detector, NAMES, 9, duplicate_id=8)
    obj, = batch.objects
    assert obj.posture == "lying"
    assert not batch.cup_observations[obj.track_id].posture_hypotheses

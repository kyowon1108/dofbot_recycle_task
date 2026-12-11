"""비스듬 리본 카메라 보정의 작업판 창과 대시보드 투영 회귀."""

from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from dofbot_hybrid.config import CONFIG_DIR, load_sheets_5cm
from dofbot_hybrid.dashboard import twin_model
from dofbot_hybrid.perception.nadir_geometry import VirtualNadirProjector

from _ribbon_pose_pin import old_nadir_pose


def test_oblique_pose_keeps_floor_coordinates_and_sees_arc() -> None:
    projector = VirtualNadirProjector(pose_payload=old_nadir_pose())
    x, y = projector.arc_center
    a = np.linspace(0.0, np.pi, 121)
    boundary = np.column_stack((x + projector.arc_radius_cm * np.cos(a),
                                y + projector.arc_radius_cm * np.sin(a)))
    prior = projector.robot_xy_to_nadir_px(boundary)
    prior_raw = projector.nadir_poly_to_fisheye_px(prior)

    projector.reload_pose()

    after = projector.robot_xy_to_nadir_px(boundary)
    np.testing.assert_allclose(after, prior, atol=1.0e-7)
    u, v = np.rint(after).astype(int).T
    valid = projector.valid_fov_mask
    assert np.all((0 <= u) & (u < valid.shape[1]) & (0 <= v) & (v < valid.shape[0]))
    assert np.all(valid[v, u])
    raw = projector.nadir_poly_to_fisheye_px(after)
    assert np.max(np.linalg.norm(raw - prior_raw, axis=1)) > 25.0
    np.testing.assert_allclose(projector.fisheye_pts_to_nadir(raw), after, atol=1.0e-5)


def test_dashboard_overlay_rereads_pose_after_file_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = CONFIG_DIR / "calib"
    scratch = tmp_path / "configs" / "calib"
    scratch.mkdir(parents=True)
    copyfile(source / "ribbon_1296x972_fisheye_kdu_20261116.json",
             scratch / "ribbon_1296x972_fisheye_kdu_20261116.json")
    target = scratch / "ribbon_pose_current.json"
    copyfile(source / "ribbon_pose_nadir_20261207.json", target)
    monkeypatch.setattr(twin_model, "PACKAGE_ROOT", tmp_path)
    projector = VirtualNadirProjector(pose_payload=old_nadir_pose())
    args = (projector.arc_center, projector.arc_radius_cm, load_sheets_5cm()["bins"])
    before = twin_model._project_ribbon_overlay(*args)

    replacement = target.with_suffix(".new")
    copyfile(source / target.name, replacement)
    replacement.replace(target)
    after = twin_model._project_ribbon_overlay(*args)

    assert before["ready"] and after["ready"]
    assert before["measured"] != after["measured"]
    assert before["arc_px"] != after["arc_px"]
    assert before["sheets"][0]["center_px"] != after["sheets"][0]["center_px"]

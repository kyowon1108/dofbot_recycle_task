"""오프라인 가상 보드로 감시, 5계층 가드 및 포즈 트랜잭션을 검증한다."""

from __future__ import annotations

import copy
import json
import threading
from dataclasses import replace

import numpy as np
import pytest

from dofbot_hybrid.config import load_arm_limits, load_json_config, load_ribbon_pose
from dofbot_hybrid.perception.camera_checkpoint import CameraDriftCheckpoint, PoseStore
from dofbot_hybrid.perception.camera_drift import CameraDriftMonitor, MarkerBoard, OnlineExtrinsicCalibrator, ParkObservation
from dofbot_hybrid.perception.nadir_geometry import VirtualNadirProjector

PARK = load_arm_limits()["park_pose_deg"]


def shifted_pose(projector, dxyz):
    payload = copy.deepcopy(load_ribbon_pose())
    center = projector.c_rob + dxyz
    payload["robot"]["C_cm"] = center.tolist()
    payload["robot"]["tvec_cm"] = (-projector.r_mat @ center).tolist()
    return payload


@pytest.fixture
def setup():
    projector = VirtualNadirProjector()
    board = MarkerBoard(projector)
    frame = np.zeros((projector.img_h, projector.img_w, 3), np.uint8)
    observation = ParkObservation(frame, PARK)
    return projector, board, observation


def projected(board, delta_cm=(0.0, 0.0, 0.0), offset=(0, 0)):
    p = board.projector
    tv = p.t_vec - p.r_mat @ np.asarray(delta_cm, dtype=float).reshape(3, 1)
    return {k: board.project(value, rvec=p.r_vec, tvec=tv) + offset for k, value in board.points.items()}


def test_fast_check_confirms_shock_on_two_parked_frames(setup):
    _, board, obs = setup
    monitor = CameraDriftMonitor(board)
    shifted = projected(board, offset=(4, 0))
    first = monitor.inspect(obs, corners=shifted)
    second = monitor.inspect(obs, corners=shifted, scene_static=True)
    assert first.trigger_reason == "none" and not first.ok
    assert second.trigger_reason == "abrupt_shock" and second.scene_static
    assert second.bias_px == pytest.approx(4) and second.dir_consistency == pytest.approx(1)


def test_cusum_detects_subshock_drift(setup):
    _, board, obs = setup
    monitor = CameraDriftMonitor(board)
    c = monitor.cfg
    # 한 번에 trigger/5.5씩 쌓이는 치우침: 5회째는 아직, 6회째에 누적 경보(기준값이 보정마다 바뀌어도 같은 의미).
    offset = c["cusum_baseline_px"] + c["cusum_slack_px"] + c["cusum_trigger_px"] / 5.5
    assert offset < c["shock_bias_px"]
    corners = projected(board, offset=(offset, 0))
    reports = [monitor.inspect(obs, corners=corners) for _ in range(6)]
    assert reports[4].trigger_reason == "none"
    assert reports[5].trigger_reason == "cusum_drift"


@pytest.mark.parametrize("case", ["not_parked", "busy", "corner_motion", "pixel_motion", "one_side", "hull_area",
                                  "deadband", "implausible_pose", "reprojection_outlier", "dlt_condition",
                                  "prune_would_lose_side", "shadow_fov", "shadow_work_mask", "ready"])
def test_recalibration_guard_outcomes(setup, monkeypatch, case):
    p, board, obs = setup
    cfg = {**load_json_config("camera_drift.json"), "min_hull_fraction": 0.04}
    delta = (0.5, 0.0, 0.0)
    expected = case
    if case in ("not_parked", "busy"):
        delta_deg = float(cfg["park_tolerance_deg"]) + 0.5
        obs = replace(obs, actual_deg=[PARK[0] + delta_deg, *PARK[1:]]) if case == "not_parked" else replace(obs, busy=True)
        expected = "park_or_frame_count"
    if case == "hull_area":
        cfg["min_hull_fraction"] = 0.12
    if case == "deadband":
        delta = (0.0, 0.0, 0.0)
    if case == "dlt_condition":
        cfg["max_dlt_condition"] = 1.0
    if case == "implausible_pose":
        cfg["max_center_shift_cm"] = 0.3
    if case == "shadow_work_mask":
        cfg["work_mask_ratio_min"] = 1.2
    if case == "shadow_fov":
        monkeypatch.setattr(p, "arc_radius_cm", 90.0)
    monitor = CameraDriftMonitor(board, cfg)
    calibrator = OnlineExtrinsicCalibrator(monitor)
    corners = projected(board, delta)
    observations = [obs] * cfg["n_frames"]
    if case == "one_side":
        # 양쪽 정지 확인은 통과하되 최종 합의에는 우측 마커 하나만 남긴다.
        corners = {k: v for k, v in corners.items() if k in board.left or k == min(board.right)}
        expected = "marker_spread"
    if case == "corner_motion":
        observations[-1] = replace(obs, frame_bgr=obs.frame_bgr.copy())
        expected = "scene_motion_or_occlusion"
    if case == "pixel_motion":
        observations[-1] = replace(obs, frame_bgr=np.full_like(obs.frame_bgr, 255))
        expected = "scene_motion_or_occlusion"
    if case == "reprojection_outlier":
        corners[min(board.left)] += (0, 25)
        expected = "ready"
    if case == "prune_would_lose_side":
        # 측면 수 가드만 본다. 남긴 9개 마커의 볼록 껍질은 시점에 따라 0.04 아래일 수 있다(비스듬 보정 0.04 미만).
        cfg["min_hull_fraction"] = 0.0
        monitor = CameraDriftMonitor(board, cfg)
        calibrator = OnlineExtrinsicCalibrator(monitor)
        retained = set(sorted(board.left)[:2]) | board.right
        corners = {k: v for k, v in corners.items() if k in retained}
        corners[min(board.left)] += (0, 25)
        expected = "marker_spread"

    def detect(frame):
        if case == "corner_motion" and frame is observations[-1].frame_bgr:
            return {k: v + 0.9 for k, v in corners.items()}
        return corners

    monkeypatch.setattr(board, "detect", detect)
    result = calibrator.propose(observations, load_ribbon_pose())
    assert result.reason == expected
    if case in ("ready", "reprojection_outlier"):
        assert result.error_px < 0.01
        assert result.shadow.c_rob == pytest.approx(p.c_rob + delta, abs=1e-3)
        if case == "reprojection_outlier":
            assert min(board.left) not in result.marker_ids


@pytest.mark.parametrize(("post", "mode", "action"), [
    ("good", "auto", "committed"), ("bad", "auto", "rolled_back"),
    ("missing", "auto", "rolled_back"), ("good", "shadow", "shadow_ready"),
])
def test_checkpoint_commits_or_restores_disk_and_projector(setup, monkeypatch, tmp_path, post, mode, action):
    p, _, obs = setup
    path = tmp_path / "current.json"
    before = json.dumps(load_ribbon_pose()).encode()
    path.write_bytes(before)
    original = p.c_rob.copy()
    cfg = {**load_json_config("camera_drift.json"), "min_hull_fraction": 0.04,
           "settle_s": 0.0, "confirm_gap_s": 0.0, "sample_gap_s": 0.0}
    service = CameraDriftCheckpoint(p, mode=mode, config=cfg, store=PoseStore(path))
    corners = projected(service.monitor.board, (0.5, 0, 0))
    the_post = obs.frame_bgr.copy()
    stream = iter([obs.frame_bgr] * (cfg["n_frames"] + 2) + [the_post])

    def grab(_timeout):
        img = next(stream)
        if img is the_post and post == "missing":
            raise TimeoutError()
        return img

    def detect(img):
        return {k: v + (4, 0) for k, v in corners.items()} if img is the_post and post == "bad" else corners

    monkeypatch.setattr(service.monitor.board, "detect", detect)
    result = service.run(lambda: (PARK, False), grab)
    assert result.action == action
    if action == "committed":
        assert path.read_bytes() != before
        assert service.store.backup.read_bytes() == before
        assert p.c_rob == pytest.approx(original + [0.5, 0, 0], abs=1e-3)
    else:
        assert path.read_bytes() == before
        assert p.c_rob == pytest.approx(original)
    assert service.store.in_cooldown(60.0) == (action == "rolled_back")


def test_reload_is_atomic_for_existing_readers(setup):
    projector, _, _ = setup
    payload = shifted_pose(projector, [0.5, 0.0, 0.5])
    old = projector.snapshot()
    thread = threading.Thread(target=projector.reload_pose, args=(payload,))
    with projector.using_snapshot():
        thread.start()
        thread.join(timeout=3.0)
        assert not thread.is_alive()
        assert projector.work_mask is old.work_mask and projector.map1 is old.map1
    assert projector.snapshot() is not old
    assert projector.c_rob == pytest.approx(old.c_rob + [0.5, 0.0, 0.5])
    assert projector.work_mask is not old.work_mask
    with pytest.raises(ValueError):
        projector.map1[:] = 0


def test_invalid_reload_does_not_publish_partial_state(setup):
    projector, _, _ = setup
    old = projector.snapshot()
    bad = shifted_pose(projector, [0, 0, -70])
    with pytest.raises(ValueError):
        projector.reload_pose(bad)
    assert projector.snapshot() is old


def test_other_reader_cannot_open_provisional_pose(tmp_path):
    path = tmp_path / "current.json"
    path.write_bytes(b"old")
    store = PoseStore(path)
    with store.writer():
        assert store.commit(b"old", {"generation": 2}) is not None
        with pytest.raises(BlockingIOError):
            PoseStore(path).read_stable()
    assert json.loads(store.read_stable()) == {"generation": 2}


def test_safety_reads_new_camera_center_after_atomic_commit(setup, monkeypatch, tmp_path):
    from dofbot_hybrid import config, safety

    p, _, _ = setup
    old = load_ribbon_pose()
    new = shifted_pose(p, [0.5, 0, 0])
    path = tmp_path / "calib" / "ribbon_pose_current.json"
    path.parent.mkdir()
    original = json.dumps(old).encode()
    path.write_bytes(original)
    with monkeypatch.context() as m:
        m.setattr(config, "CONFIG_DIR", tmp_path)
        config.load_json_config.cache_clear()
        assert safety.ribbon_camera_center_cm() == tuple(old["robot"]["C_cm"])
        assert PoseStore(path).commit(original, new) is not None
        assert safety.ribbon_camera_center_cm() == tuple(new["robot"]["C_cm"])
    config.load_json_config.cache_clear()

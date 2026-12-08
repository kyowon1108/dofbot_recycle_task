"""객체지향 `dofbot_hybrid.perception` 계층·팩토리·세션·분산기 파서 단위 테스트."""

from __future__ import annotations

import importlib.util
import os
import sys
import urllib.request
from types import SimpleNamespace
from typing import Any, Dict, Optional, Set, Tuple, Union

import numpy as np
import pytest

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config
from dofbot_hybrid.live_detector import DetectionBatch
from dofbot_hybrid.perception import (
    DetectorFactory,
    OpenWorldSceneDetector,
    SceneDetector,
    YoloSceneDetector,
)
from dofbot_hybrid.vision_bridge import DetectedObject


def _load_script_module(rel_path: str, mod_name: str):
    saved_env = dict(os.environ)
    saved_opener = urllib.request._opener  # type: ignore[attr-defined]
    try:
        spec = importlib.util.spec_from_file_location(mod_name, PACKAGE_ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        urllib.request.install_opener(saved_opener)


class _FakeRawYolo:
    def __init__(self) -> None:
        self.state_judge = object()
        self.posture_history_cfg = {"decision_frames": 3}
        self.latent_assist_cfg = {"near_standing_guard_r_cm": 11.0}
        self.k_mat = np.eye(3)
        self.d_vec = np.zeros(4)
        self.r_mat = np.eye(3)
        self.c_rob = np.array([0.0, 10.0, 40.0])
        self.arc_center = (0.0, 0.0)
        self.arc_radius_cm = 27.5
        self.calls: list[tuple[Any, Any]] = []
        self.reset_calls = 0

    def detect_frame(self, frame_bgr, *, occupied_sheets=None, use_state_judge=True):
        self.calls.append((occupied_sheets, use_state_judge))
        return DetectionBatch(objects=[], boxes_px={}, crops_bgr={})

    def reset_posture_history(self) -> None:
        self.reset_calls += 1

    def pixel_to_robot_plane(self, pts_px, *, z_cm: float = 0.0):
        return np.zeros((len(pts_px), 2), dtype=float)

    def save_debug_overlay(self, frame_bgr, batch, out_path) -> None:
        pass


class _FakeOpenWorldBackend:
    def __init__(self) -> None:
        self.deadline: Optional[float] = None
        self.calls: list[tuple[Any, Any, bool, Any]] = []

    def set_deadline(self, deadline: Optional[float]) -> None:
        self.deadline = deadline

    def detect_batch(
        self,
        frame_bgr,
        *,
        latent_classifier=None,
        fast_only: bool = False,
        occupied_sheets=None,
    ) -> DetectionBatch:
        self.calls.append((frame_bgr.shape, latent_classifier, fast_only, occupied_sheets))
        return DetectionBatch(objects=[], boxes_px={}, crops_bgr={})


class _FakeSceneDetector(SceneDetector):
    def __init__(self, batch: DetectionBatch) -> None:
        self._batch = batch
        self.deadline: Optional[float] = None
        self.detect_calls: list[tuple[Any, Any, Any]] = []
        self.grabbed = 0
        self.reset_count = 0

    @property
    def name(self) -> str:
        return "open_world"

    @property
    def supports_internal_depth(self) -> bool:
        return True

    @property
    def calib_dict(self) -> Dict[str, Any]:
        return {
            "k_mat": np.eye(3).tolist(),
            "d_vec": np.zeros(4).tolist(),
            "r_mat": np.eye(3).tolist(),
            "c_rob": [0.0, 10.0, 40.0],
            "arc_center": [0.0, 0.0],
            "arc_radius_cm": 27.5,
        }

    def set_deadline(self, deadline_monotonic: Optional[float]) -> None:
        self.deadline = deadline_monotonic

    def reset_history(self) -> None:
        self.reset_count += 1

    def grab_frame(self, cam_url: str, timeout_s: float = 5.0) -> np.ndarray:
        self.grabbed += 1
        return np.zeros((16, 16, 3), dtype=np.uint8)

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        occupied_sheets: Optional[Set[str]] = None,
        use_state_judge: bool = True,
        fast_only: Optional[bool] = None,
    ) -> DetectionBatch:
        self.detect_calls.append((occupied_sheets, use_state_judge, fast_only))
        return self._batch

    def save_debug_overlay(self, frame_bgr: np.ndarray, batch: DetectionBatch, out_path: Union[str, Any]) -> None:
        pass


def test_detector_factory_resolve_backend_and_validation() -> None:
    assert load_json_config("vision.json")["proposal_backend"] == "open_world"
    assert DetectorFactory.resolve_backend() == "open_world"
    assert DetectorFactory.resolve_backend("yolo") == "yolo"
    assert DetectorFactory.resolve_backend(None, {"proposal_backend": "yolo"}) == "yolo"
    with pytest.raises(ValueError, match="알 수 없는 제안 백엔드"):
        DetectorFactory.resolve_backend("invalid_backend")


def test_scene_detector_adapters_contract() -> None:
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    raw_yolo = _FakeRawYolo()
    yolo_det = YoloSceneDetector(raw_yolo)  # type: ignore[arg-type]
    assert yolo_det.name == "yolo"
    assert not yolo_det.supports_internal_depth
    assert yolo_det.decision_frames == 3
    assert yolo_det.state_judge_enabled
    yolo_det.reset_history()
    assert raw_yolo.reset_calls == 1
    yolo_det.detect(frame, occupied_sheets={"paper"}, use_state_judge=False)
    assert raw_yolo.calls == [({"paper"}, False)]

    ow_raw = _FakeOpenWorldBackend()
    marker_clf = object()
    ow_det = OpenWorldSceneDetector(
        ow_raw,  # type: ignore[arg-type]
        latent_classifier=marker_clf,
        fast_only=False,
        helper_detector=raw_yolo,  # type: ignore[arg-type]
    )
    assert ow_det.name == "open_world"
    assert ow_det.supports_internal_depth
    assert ow_det.decision_frames == 1
    ow_det.set_deadline(123.4)
    assert ow_raw.deadline == 123.4
    ow_det.detect(frame, occupied_sheets={"vinyl"}, fast_only=True)
    assert ow_raw.calls == [((8, 8, 3), marker_clf, True, {"vinyl"})]


def test_live_vision_session_oop_delegation(monkeypatch) -> None:
    rrr = _load_script_module("scripts/run_real_round.py", "rrr_oop_test")
    obj = DetectedObject(
        track_id=1,
        material="plastic",
        confidence=0.88,
        x_cm=-1.0,
        y_cm=14.0,
        width_cm=4.0,
        length_cm=7.0,
        height_cm=4.1,
        source="open_world",
        posture="lying",
        grasp_yaw_deg=0.0,
    )
    crop = np.zeros((10, 10, 3), dtype=np.uint8)
    fp = [[0.0, 0.0], [1.0, 1.0]]
    batch = DetectionBatch(
        objects=[obj],
        boxes_px={1: (0, 0, 10, 10)},
        crops_bgr={1: crop},
        footprints_cm={1: fp},
    )
    fake_det = _FakeSceneDetector(batch)
    states: list[dict[str, Any]] = []
    session = rrr.LiveVisionSession(
        fake_det,
        cam_url="http://127.0.0.1:1",
        profile="conservative",
        max_picks=3,
        use_depth=False,
        write_state_fn=states.append,
    )
    session.set_deadline(99.5)
    assert fake_det.deadline == 99.5

    detected = session()
    assert len(detected) == 1
    assert session.crop_for(obj) is crop
    assert session.footprint_for(obj) == fp
    assert states[-1]["phase"] == "detect"

    monkeypatch.setattr(rrr, "is_spot_visible", lambda *_a, **_k: True)
    plan = SimpleNamespace(
        target=obj,
        drop=SimpleNamespace(target_xy_cm=(-13.13, 8.34)),
        grasp_tip_cm=(-1.0, 14.0, 1.2),
        strategy_primitive="center_enclose",
    )
    ok_carry, msg_carry = session.carry_check(plan, (0.0,) * 6, 124.0)
    assert not ok_carry and msg_carry == "empty_close"

    # 물체가 목표(drop) 근처로 옮겨졌을 때 after_pick_check가 occupied_sheets를 갱신하는지 확인
    moved_batch = DetectionBatch(
        objects=[
            DetectedObject(
                track_id=2,
                material="other",
                confidence=0.28,
                x_cm=-13.1,
                y_cm=8.3,
                width_cm=4.0,
                length_cm=7.0,
                height_cm=4.1,
                source="open_world",
                posture="lying",
                grasp_yaw_deg=0.0,
            )
        ],
        boxes_px={},
        crops_bgr={},
    )
    fake_det._batch = moved_batch
    assert session.after_pick_check(plan)
    assert "plastic" in session.occupied_sheets
    assert fake_det.detect_calls[-1] == ({"plastic"}, False, True)


def test_scatter_scene_defaults_to_open_world_and_allows_yolo_override() -> None:
    ss = _load_script_module("scripts/scatter_scene.py", "scatter_oop_test")
    assert ss._parse_args(["--approved"]).proposal_backend == "open_world"
    assert ss._parse_args(["--approved", "--proposal-backend", "yolo"]).proposal_backend == "yolo"


def test_merge_touching_vinyl_proposals_merges_vinyl_but_preserves_distinct_materials() -> None:
    from dofbot_hybrid.perception import NADIR_H, NADIR_W, OpenWorldTabletopBackend, Proposal, VirtualNadirProjector

    backend = OpenWorldTabletopBackend.__new__(OpenWorldTabletopBackend)
    backend.projector = VirtualNadirProjector()

    m1 = np.zeros((NADIR_H, NADIR_W), dtype=bool)
    m2 = np.zeros((NADIR_H, NADIR_W), dtype=bool)
    m3 = np.zeros((NADIR_H, NADIR_W), dtype=bool)
    m1[140:210, 180:250] = True
    m2[140:210, 252:320] = True  # m1과 2px 간격(9x9 dilate 겹침) -> 동일 비닐 병합 대상
    m3[140:210, 322:390] = True  # m2와 2px 간격이지만 paper -> 비병합

    p1 = Proposal(1, (100, 100, 200, 200), [[100, 100], [200, 100], [200, 200], [100, 200]], m1, "yoloe_pf", 0.65, "other", height_p90_cm=1.8, height_p50_cm=1.2, mat_mae_cm=0.1, valid_depth=True, dino_peak=0.3, nadir_area_px=int(m1.sum()))
    p2 = Proposal(2, (200, 100, 300, 200), [[200, 100], [300, 100], [300, 200], [200, 200]], m2, "yoloe_pf", 0.55, "other", height_p90_cm=2.2, height_p50_cm=1.5, mat_mae_cm=0.1, valid_depth=True, dino_peak=0.3, nadir_area_px=int(m2.sum()))
    p3 = Proposal(3, (300, 100, 400, 200), [[300, 100], [400, 100], [400, 200], [300, 200]], m3, "yoloe_pf", 0.70, "other", height_p90_cm=2.5, height_p50_cm=1.8, mat_mae_cm=0.1, valid_depth=True, dino_peak=0.3, nadir_area_px=int(m3.sum()))

    lat_vinyl = SimpleNamespace(is_ood=False)
    lat_paper = SimpleNamespace(is_ood=False)
    out = backend._merge_touching_vinyl_proposals(
        [(p1, "vinyl", 0.85, lat_vinyl), (p2, "vinyl", 0.90, lat_vinyl), (p3, "paper", 0.88, lat_paper)],
        (972, 1296),
    )
    assert len(out) == 2
    assert [it[1] for it in out] == ["vinyl", "paper"]
    assert out[0][0].nadir_area_px == int(m1.sum() + m2.sum())
    assert out[0][0].height_p90_cm == 2.2


def test_continuous_loop_presets_and_safety_policy(tmp_path, monkeypatch) -> None:
    import math

    rcl = _load_script_module("scripts/run_continuous_loop.py", "continuous_loop_test")
    args = rcl._parse_args(["--approved"])
    assert args.max_cycles == 0
    assert args.cooldown_s == 8.0
    assert args.max_consecutive_failures == 2

    # 모든 프리셋은 마지막 단계만 중앙(|x|<=2.0, y<=15.5)에 두고 세 물체 간 >= 7.0cm 간격을 확보해야 한다.
    for preset in rcl.SCATTER_PRESETS:
        assert len(preset.steps) == 3
        for idx, step in enumerate(preset.steps):
            x, y = step.target_xy
            is_center = abs(x) <= 2.0 and y <= 15.5
            if idx < 2:
                assert not is_center, f"{preset.name} step {idx} blocks center meridian"
            else:
                assert is_center, f"{preset.name} final step should use center spot"
        for i in range(3):
            for j in range(i + 1, 3):
                d = math.hypot(
                    preset.steps[i].target_xy[0] - preset.steps[j].target_xy[0],
                    preset.steps[i].target_xy[1] - preset.steps[j].target_xy[1],
                )
                assert d >= 7.0, f"{preset.name} pair ({i},{j}) too close: {d:.2f}cm"

    stop_file = tmp_path / "STOP_LOOP"
    policy = rcl.LoopSafetyPolicy(cooldown_s=0.1, max_consecutive_failures=2, min_free_gb=0.01, stop_file=stop_file)
    runner = rcl.ContinuousLoopRunner(policy=policy, log_jsonl=tmp_path / "log.jsonl", status_json=tmp_path / "st.json")
    monkeypatch.setattr(runner, "_fetch_robot_state", lambda: {"read_only": False, "stop_reason": None, "stalled_axes": []})
    ok, reason = runner.check_safety()
    assert ok and reason == "ok"

    stop_file.write_text("stop", encoding="utf-8")
    ok_stop, reason_stop = runner.check_safety()
    assert not ok_stop and "stop_file_present" in reason_stop
    stop_file.unlink()

    monkeypatch.setattr(runner, "_fetch_robot_state", lambda: {"read_only": True, "stop_reason": None, "stalled_axes": []})
    ok_ro, reason_ro = runner.check_safety()
    assert not ok_ro and reason_ro == "robot_read_only"

    monkeypatch.setattr(runner, "_fetch_robot_state", lambda: {"read_only": False, "stop_reason": None, "stalled_axes": [2]})
    ok_st, reason_st = runner.check_safety()
    assert not ok_st and "robot_stalled_axes" in reason_st



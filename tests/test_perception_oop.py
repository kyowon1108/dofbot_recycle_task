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
        self.calls: list[tuple[Any, Any, Any, bool, Any]] = []

    def set_deadline(self, deadline: Optional[float]) -> None:
        self.deadline = deadline

    def detect_batch(
        self,
        frame_bgr,
        *,
        latent_classifier=None,
        latent_mode: str = "assist",
        fast_only: bool = False,
        occupied_sheets=None,
    ) -> DetectionBatch:
        self.calls.append((frame_bgr.shape, latent_classifier, latent_mode, fast_only, occupied_sheets))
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
    assert load_json_config("vision.json")["proposal_backend"] == "yolo"
    assert DetectorFactory.resolve_backend() == "yolo"
    assert DetectorFactory.resolve_backend("open_world") == "open_world"
    assert DetectorFactory.resolve_backend("yolo") == "yolo"
    assert DetectorFactory.resolve_backend("yolo_clip") == "yolo_clip"
    assert DetectorFactory.resolve_backend(None, {"proposal_backend": "hybrid"}) == "hybrid"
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
    assert ow_raw.calls == [((8, 8, 3), marker_clf, "assist", True, {"vinyl"})]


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


def test_scatter_scene_defaults_to_vision_cfg_and_allows_override() -> None:
    ss = _load_script_module("scripts/scatter_scene.py", "scatter_oop_test")
    assert ss._parse_args(["--approved"]).proposal_backend == "yolo"
    assert ss._parse_args(["--approved", "--proposal-backend", "hybrid"]).proposal_backend == "hybrid"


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

    # 모든 프리셋: plastic 마지막, 중앙 자오선(|x|<=2.0, y<=15.5) 마지막 전용, 작업원호 <=17.0cm, 쌍별 간격 >=8.0cm
    for preset in rcl.SCATTER_PRESETS:
        assert len(preset.steps) == 3
        assert preset.steps[-1].material == "plastic"
        for idx, step in enumerate(preset.steps):
            x, y = step.target_xy
            assert math.hypot(x, y - 4.8) <= 17.0, f"{preset.name} step {idx} near arc boundary"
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
                assert d >= 8.0, f"{preset.name} pair ({i},{j}) too close: {d:.2f}cm"

    stop_file = tmp_path / "STOP_LOOP"
    policy = rcl.LoopSafetyPolicy(cooldown_s=0.1, max_consecutive_failures=2, min_free_gb=0.01, stop_file=stop_file)
    runner = rcl.ContinuousLoopRunner(policy=policy, log_jsonl=tmp_path / "log.jsonl", status_json=tmp_path / "st.json")
    monkeypatch.setattr(runner, "_fetch_robot_state", lambda: {"read_only": False, "stop_reason": None, "stalled_axes": [], "busy": False})
    ok, reason = runner.check_safety()
    assert ok and reason == "ok"

    monkeypatch.setattr(runner, "_fetch_robot_state", lambda: {"read_only": False, "stop_reason": None, "stalled_axes": [], "busy": True})
    ok_busy, reason_busy = runner.check_safety()
    assert not ok_busy and reason_busy == "robot_busy"

    monkeypatch.setattr(runner, "_fetch_robot_state", lambda: {"read_only": False, "stop_reason": None, "stalled_axes": []})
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


def test_safe_return_to_park_blocks_unsafe_segments_zero_moves(monkeypatch) -> None:
    from dofbot_hybrid.orchestrator import load_orchestrator_settings

    rrr = _load_script_module("scripts/run_real_round.py", "rrr_park_test")
    st = load_orchestrator_settings("conservative")

    class _CountingClient:
        def __init__(self, state_dict: dict[str, Any]) -> None:
            self._state = state_dict
            self.moves: list[tuple[str, Any]] = []

        def get_robot_state(self) -> dict[str, Any]:
            return dict(self._state)

        def move_joints(self, goal, ms):
            self.moves.append(("joints", list(goal)))
            return {"ok": True}

        def move_gripper(self, deg, ms):
            self.moves.append(("gripper", deg))
            return {"ok": True}

    # 1) read_only / stalled_axes -> 이동 0건 + park_failed
    for bad_state in (
        {"actual_deg": [90.0, 90.0, 45.0, 45.0, 90.0, 120.0], "read_only": True},
        {"actual_deg": [90.0, 90.0, 45.0, 45.0, 90.0, 120.0], "stalled_axes": [2]},
        {"actual_deg": [90.0, 90.0, 45.0, 45.0, 90.0, 120.0], "stop_reason": "estop"},
    ):
        cli = _CountingClient(bad_state)
        res = rrr._safe_return_to_park("http://127.0.0.1:1", st, client=cli)
        assert not res["ok"] and res["status"] == "park_failed"
        assert cli.moves == []

    # 2) check_segment 불합격 시 폴백 이동 없이 0건 + park_failed
    cli_unsafe = _CountingClient({"actual_deg": [90.0, 75.0, 45.0, 45.0, 90.0, 130.0]})
    monkeypatch.setattr(rrr, "check_segment", lambda *_a, **_k: SimpleNamespace(ok=False, reason="floor_hit"))
    res_unsafe = rrr._safe_return_to_park("http://127.0.0.1:1", st, client=cli_unsafe)
    assert not res_unsafe["ok"] and res_unsafe["status"] == "park_failed"
    assert cli_unsafe.moves == []


def test_trim_exposed_sheet_border_removes_blue_border_preserves_white_and_interior() -> None:
    import cv2
    from dofbot_hybrid.perception import NADIR_H, NADIR_W, OpenWorldTabletopBackend, VirtualNadirProjector

    backend = OpenWorldTabletopBackend.__new__(OpenWorldTabletopBackend)
    backend.projector = VirtualNadirProjector()
    backend.min_area_nadir_px = 200

    sm_blue = backend.projector.sheet_masks["paper"]
    ys, xs = np.where(sm_blue)
    cy, cx = int(round(float(ys.mean()))), int(round(float(xs.mean())))

    nadir_bgr = np.full((NADIR_H, NADIR_W, 3), 40, dtype=np.uint8)
    nadir_bgr[sm_blue] = (210, 80, 20)  # 강한 파랑 색종이(BGR)
    white_core = np.zeros((NADIR_H, NADIR_W), dtype=bool)
    cv2.circle(white_core.view(np.uint8), (cx, cy), 19, 1, -1)
    nadir_bgr[white_core] = (235, 235, 235)
    # 물체 내부(경계와 분리된 작은 파란 무늬)는 경계 비연결이라 유지돼야 함
    interior_dot = np.zeros((NADIR_H, NADIR_W), dtype=bool)
    cv2.circle(interior_dot.view(np.uint8), (cx, cy), 4, 1, -1)
    nadir_bgr[interior_dot] = (210, 80, 20)

    nadir_hsv = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2HSV)
    # 흰 종이 + 노출된 파랑 색종이 경계가 통째로 잡힌 오염 마스크
    dirty_mask = white_core | sm_blue
    cleaned = backend._trim_exposed_sheet_border(dirty_mask, nadir_hsv, None, False)

    assert int((cleaned & white_core).sum()) >= int(white_core.sum()) * 0.85
    assert int((cleaned & interior_dot).sum()) == int(interior_dot.sum())
    assert int((cleaned & sm_blue & (~white_core)).sum()) <= 30

    # 순수 빈 파랑 시트 전체 마스크는 비율 가드로 무분별 파괴하지 않고 보존 또는 0 아님
    only_blue = sm_blue.copy()
    guarded = backend._trim_exposed_sheet_border(only_blue, nadir_hsv, None, False)
    assert int(guarded.sum()) >= 200


def test_open_world_latent_mode_off_shadow_assist_and_bg_fp(monkeypatch) -> None:
    import cv2
    from dofbot_hybrid.perception import NADIR_H, NADIR_W, OpenWorldTabletopBackend, Proposal, VirtualNadirProjector

    proj = VirtualNadirProjector()
    base_nadir = np.full((NADIR_H, NADIR_W, 3), 40, dtype=np.uint8)
    cv2.circle(base_nadir, (250, 175), 30, (220, 220, 220), -1)

    m = np.zeros((NADIR_H, NADIR_W), dtype=bool)
    cv2.circle(m.view(np.uint8), (250, 175), 30, 1, -1)
    fish_poly = proj.nadir_poly_to_fisheye_px(np.array([[220, 145], [280, 145], [280, 205], [220, 205]], dtype=float))
    x1, y1 = int(fish_poly[:, 0].min()), int(fish_poly[:, 1].min())
    x2, y2 = int(fish_poly[:, 0].max()), int(fish_poly[:, 1].max())
    prop = Proposal(
        1,
        (x1, y1, x2, y2),
        fish_poly.tolist(),
        m,
        "yoloe_pf",
        0.85,
        "other",
        height_p90_cm=3.2,
        height_p50_cm=2.2,
        mat_mae_cm=0.1,
        valid_depth=True,
        dino_peak=0.35,
        nadir_area_px=int(m.sum()),
    )

    class _StubLatent:
        preprocess_mode = "raw"

        def __init__(self, is_bg_fp: bool = False) -> None:
            self.calls = 0
            self.is_bg_fp = is_bg_fp

        def classify(self, _crop):
            self.calls += 1
            return SimpleNamespace(
                material="paper",
                posture="mound_flat",
                probs_mat={"paper": 0.92, "vinyl": 0.03, "plastic": 0.03, "other": 0.02},
                probs_pos={"mound_flat": 0.95},
                is_ood=False,
                is_bg_fp=self.is_bg_fp,
            )

    backend = OpenWorldTabletopBackend.__new__(OpenWorldTabletopBackend)
    backend.projector = proj
    backend.min_area_nadir_px = 200
    monkeypatch.setattr(backend, "propose", lambda *_a, **_k: ([prop], {"height_map_cm": None}))
    frame = np.full((972, 1296, 3), 40, dtype=np.uint8)

    c_off = _StubLatent()
    b_off = backend.detect_batch(frame, latent_classifier=c_off, latent_mode="off", fast_only=True)
    assert c_off.calls == 0 and b_off.objects[0].material == "other"

    c_sh = _StubLatent()
    b_sh = backend.detect_batch(frame, latent_classifier=c_sh, latent_mode="shadow", fast_only=True)
    assert c_sh.calls == 1 and b_sh.objects[0].material == "other" and 1 in b_sh.latent_results

    c_as = _StubLatent()
    b_as = backend.detect_batch(frame, latent_classifier=c_as, latent_mode="assist", fast_only=True)
    assert c_as.calls == 1 and b_as.objects[0].material == "paper"

    c_bg = _StubLatent(is_bg_fp=True)
    b_bg = backend.detect_batch(frame, latent_classifier=c_bg, latent_mode="assist", fast_only=True)
    assert len(b_bg.objects) == 1 and b_bg.objects[0].material == "other" and b_bg.objects[0].confidence <= 0.35

    from dataclasses import replace as _dc_replace

    prop_flat = _dc_replace(prop, valid_depth=False, height_p90_cm=None)
    monkeypatch.setattr(backend, "propose", lambda *_a, **_k: ([prop_flat], {"height_map_cm": None}))
    b_bg_flat = backend.detect_batch(frame, latent_classifier=c_bg, latent_mode="assist", fast_only=True)
    assert len(b_bg_flat.objects) == 0


def test_grasp_coverage_paper_compression_cup_rim_v2_and_tip_band() -> None:
    from dofbot_hybrid.depth_height import fuse_cylinder_posture_log_odds
    from dofbot_hybrid.grasp_strategy import select_grasp_strategy
    from dofbot_hybrid.orch_settings import load_orchestrator_settings
    from dofbot_hybrid.stage_plan import plan_pick_with_fallback

    settings = load_orchestrator_settings("conservative")
    # 1) 정립 넓은 컵: fuse_cylinder_posture_log_odds가 standing/중립을 해치지 않는지
    _sc, pos_cup = fuse_cylinder_posture_log_odds(
        6.8,
        16.0,
        1.04,
        depth_height_cm=6.2,
        depth_valid=True,
        probs_pos={"cup_upright_inv": 0.72, "cup_lying": 0.20, "standing_cyl": 0.05, "lying_cyl": 0.03},
    )
    assert pos_cup == "standing"

    # 2) 구긴 종이 폭 6.1cm (사각형 살짝 초과, 몸통 현 <=6.47): 연질 종이 통과 vs 상자(h>=5.5) 거부
    soft_paper = DetectedObject(1, "paper", 0.90, 0.0, 17.0, 6.1, 6.4, 2.8, "open_world", "mound", 0.0)
    fp_paper = [[-3.1, 13.8], [3.0, 13.8], [3.0, 20.2], [-3.1, 20.2]]
    spec_soft = select_grasp_strategy(
        soft_paper,
        open_gap_cm=5.82,
        material_cfg=settings.materials["paper"],
        footprint_cm=fp_paper,
        allow_reposition=False,
    )
    assert spec_soft is not None and spec_soft.grasp_primitive == "center_enclose"

    rigid_box = DetectedObject(2, "paper", 0.90, 0.0, 17.0, 6.1, 6.4, 5.8, "open_world", "standing", 0.0)
    spec_box = select_grasp_strategy(
        rigid_box,
        open_gap_cm=5.82,
        material_cfg=settings.materials["paper"],
        footprint_cm=fp_paper,
        allow_reposition=False,
    )
    assert spec_box is None

    # 3) 누운 컵 r=15cm 입구 정면: cup_ends_cm V2로 rim_pinch 통과 확인
    lying_cup = DetectedObject(3, "plastic", 0.92, 0.0, 16.5, 6.2, 7.4, 5.6, "open_world", "lying", 90.0)
    from dofbot_hybrid.live_detector import CupObservation

    obs = CupObservation(
        is_cup_like=True,
        posture="lying",
        mouth_facing_approach=True,
        mouth_confidence=0.95,
        mouth_xy_cm=(0.0, 14.3),
        bottom_xy_cm=(0.0, 18.7),
        axis_xy=(0.0, -1.0),
        approach_delta_deg=0.0,
        mouth_width_cm=6.5,
        bottom_width_cm=5.5,
        taper_asym_cm=1.0,
        mouth_end_xy_cm=(0.0, 12.8),
        bottom_end_xy_cm=(0.0, 20.2),
        reason="front_mouth_cup",
    )
    plan_cup = plan_pick_with_fallback(
        lying_cup,
        [lying_cup],
        settings.park_pose_deg,
        settings,
        allow_rim_pinch=True,
        allow_reposition=False,
        cup_obs=obs,
    )
    assert plan_cup.strategy_primitive == "rim_pinch"

    # 4) 원거리 비닐 r=24.5cm: tip_z > 2.2cm 허공으로 뜨지 않는지
    far_vinyl = DetectedObject(4, "vinyl", 0.88, 0.0, 24.5, 7.5, 11.7, 2.2, "open_world", "flat", 90.0)
    plan_v = plan_pick_with_fallback(far_vinyl, [far_vinyl], settings.park_pose_deg, settings, allow_rim_pinch=True)
    assert float(plan_v.grasp.tip_cm[2]) <= 2.15


def test_scatter_after_check_requires_both_and_detects_collateral_loss(monkeypatch) -> None:
    from dofbot_hybrid.orchestrator import load_orchestrator_settings

    ss = _load_script_module("scripts/scatter_scene.py", "scatter_col_test")
    st = load_orchestrator_settings("conservative")
    st = st.__class__(**{**st.__dict__, "settle_s": 0.0})

    vinyl = DetectedObject(1, "vinyl", 0.90, 11.3, 10.9, 5.0, 7.0, 2.0, "open_world", "flat", 0.0)
    plastic = DetectedObject(2, "plastic", 0.92, 7.8, 17.6, 5.4, 7.2, 5.2, "open_world", "lying", 0.0)
    fake_det = _FakeSceneDetector(DetectionBatch(objects=[vinyl, plastic], boxes_px={}, crops_bgr={}))
    scatterer = ss.SceneScatterer(fake_det, st, cam_url="http://127.0.0.1:1", robot_url="http://127.0.0.1:1")
    monkeypatch.setattr(ss.time, "sleep", lambda *_a: None)

    scatterer.vision()
    plan = SimpleNamespace(
        target=vinyl,
        drop=SimpleNamespace(target_xy_cm=(-9.5, 17.5)),
    )

    # 1) 원래 자리만 비고 목적지에 미도착 -> False
    fake_det._batch = DetectionBatch(objects=[plastic], boxes_px={}, crops_bgr={})
    assert not scatterer.after_scatter_check(plan)

    # 2) 대상은 도착·이탈했지만 비대상 plastic(7.8, 17.6) 소실 -> collateral_loss + False
    moved_vinyl = DetectedObject(10, "vinyl", 0.90, -9.5, 17.5, 5.0, 7.0, 2.0, "open_world", "flat", 0.0)
    fake_det._batch = DetectionBatch(objects=[moved_vinyl], boxes_px={}, crops_bgr={})
    assert not scatterer.after_scatter_check(plan)
    assert scatterer.collateral_loss is not None and scatterer.collateral_loss["material"] == "plastic"

    # 3) 대상 도착+이탈 AND 비대상 보존 -> True
    fake_det._batch = DetectionBatch(objects=[moved_vinyl, plastic], boxes_px={}, crops_bgr={})
    assert scatterer.after_scatter_check(plan)
    assert scatterer.collateral_loss is None


def test_continuous_loop_materials_stop_pipe_timeout_and_moge_cleanup(tmp_path, monkeypatch) -> None:
    import json
    import sys
    from dofbot_hybrid.perception import moge_surface

    rcl = _load_script_module("scripts/run_continuous_loop.py", "rcl_ext_test")

    # 1) --materials 2물체 모드 vs 3물체 1유실 구분
    policy = rcl.LoopSafetyPolicy(
        cooldown_s=0.0,
        max_consecutive_failures=2,
        min_free_gb=0.01,
        stop_file=tmp_path / "STOP_LOOP",
        lock_file=tmp_path / "robot.lock",
    )
    runner_2 = rcl.ContinuousLoopRunner(
        policy=policy,
        materials=("vinyl", "paper"),
        log_jsonl=tmp_path / "log2.jsonl",
        status_json=tmp_path / "st2.json",
    )
    monkeypatch.setattr(runner_2, "_fetch_robot_state", lambda: {"read_only": False, "stop_reason": None, "stalled_axes": [], "busy": False})

    def _fake_sub_2(cmd, timeout_s):
        if "scatter_scene.py" in cmd[1]:
            return 0, {"n_success": 1, "stop_reason": "ok", "park_status": {"ok": True}}, "", None
        return 0, {
            "n_success": 2,
            "stop_reason": "목표 2개 성공 완료",
            "post_park_status": {"ok": True},
            "picks": [{"material": "vinyl", "success": True}, {"material": "paper", "success": True}],
        }, "", None

    monkeypatch.setattr(runner_2, "_run_subprocess", _fake_sub_2)
    assert runner_2.run(max_cycles=1) == 0

    # 3물체 모드에서 2개만 성공 -> cycle_ok=False & exit 1
    runner_3 = rcl.ContinuousLoopRunner(
        policy=policy,
        materials=("paper", "vinyl", "plastic"),
        log_jsonl=tmp_path / "log3.jsonl",
        status_json=tmp_path / "st3.json",
    )
    monkeypatch.setattr(runner_3, "_fetch_robot_state", lambda: {"read_only": False, "stop_reason": None, "stalled_axes": [], "busy": False})
    monkeypatch.setattr(runner_3, "_run_subprocess", _fake_sub_2)
    assert runner_3.run(max_cycles=1) == 1

    # 2) 대용량 stdout(128KB) 무데드락 + 실행 중 STOP_LOOP 감지 즉시 중단 및 status 기록
    runner_pipe = rcl.ContinuousLoopRunner(policy=policy, status_json=tmp_path / "st_pipe.json")
    out_code = (
        "import sys, time, json; "
        "sys.stdout.write(('X' * 1024 + '\\n') * 128); sys.stdout.flush(); "
        "print(json.dumps({'ok': True})); sys.stdout.flush()"
    )
    rc_pipe, summ_pipe, _, intr_pipe = runner_pipe._run_subprocess([sys.executable, "-c", out_code], timeout_s=10.0)
    assert rc_pipe == 0 and summ_pipe == {"ok": True} and intr_pipe is None

    stop_file = tmp_path / "STOP_LOOP2"
    policy_intr = rcl.LoopSafetyPolicy(
        cooldown_s=0.0,
        max_consecutive_failures=2,
        min_free_gb=0.01,
        terminate_grace_s=2.0,
        stop_file=stop_file,
        lock_file=tmp_path / "robot2.lock",
    )
    runner_intr = rcl.ContinuousLoopRunner(policy=policy_intr, status_json=tmp_path / "st_intr.json")
    import threading
    threading.Timer(0.25, lambda: stop_file.write_text("1", encoding="utf-8")).start()
    _, _, _, intr_seen = runner_intr._run_subprocess(
        [sys.executable, "-c", "import time; time.sleep(15)"],
        timeout_s=10.0,
    )
    assert intr_seen is not None and "stop_file_present" in intr_seen

    # 3) moge_surface 워커 예외 시 동일 인스턴스일 때만 pop (교체된 새 워커는 보존)
    closed_ids: list[str] = []

    class _FakeWk:
        def __init__(self, wid: str, fail: bool) -> None:
            self.wid = wid
            self.fail = fail
            self.alive = True

        def infer(self, *_a, **_k):
            if self.fail:
                # 다른 스레드가 이미 같은 키에 새 워커를 등록한 경쟁 상태 모사
                moge_surface._WORKERS[next(iter(moge_surface._WORKERS))] = _FakeWk("new_wk", False)
                raise RuntimeError("boom")
            return {"height_map_cm": np.zeros((2, 2)), "mat_mae_cm": 0.1, "latency_ms": 1.0}

        def close(self) -> None:
            closed_ids.append(self.wid)

    saved_workers = dict(moge_surface._WORKERS)
    try:
        moge_surface._WORKERS.clear()
        fake_p = tmp_path / "python"
        fake_p.write_text("", encoding="utf-8")
        key = f"{fake_p}|{tmp_path}"
        w_old = _FakeWk("old_wk", True)
        moge_surface._WORKERS[key] = w_old
        res_m = moge_surface.infer_nadir_surface(
            np.zeros((10, 10, 3), dtype=np.uint8),
            {},
            python_bin=fake_p,
            moge_repo=tmp_path,
        )
        assert res_m is not None
        assert closed_ids == ["old_wk"]
        assert moge_surface._WORKERS[key].wid == "new_wk"
    finally:
        moge_surface._WORKERS.clear()
        moge_surface._WORKERS.update(saved_workers)


def test_open_world_ood_gate_and_id_confidence_calibration() -> None:
    from dofbot_hybrid.perception.open_world_engine import _calibrate_id_mat_conf

    vision_cfg = load_json_config("vision.json")
    assert vision_cfg["latent"]["ood_gate_mode"] == "mahalanobis"

    c_vinyl = _calibrate_id_mat_conf(
        {"vinyl": 0.4794, "paper": 0.1913, "plastic": 0.1738, "other": 0.1555},
        "vinyl",
        0.5,
    )
    assert 0.78 <= c_vinyl <= 0.90

    c_paper = _calibrate_id_mat_conf(
        {"paper": 0.4125, "vinyl": 0.1865, "plastic": 0.1954, "other": 0.2056},
        "paper",
        0.5,
    )
    assert 0.68 <= c_paper <= 0.80

    c_ambig = _calibrate_id_mat_conf(
        {"paper": 0.28, "vinyl": 0.26, "plastic": 0.24, "other": 0.22},
        "paper",
        0.5,
    )
    assert c_ambig < 0.55


def test_continuous_loop_accepts_scatter_already_at_target(tmp_path, monkeypatch) -> None:
    rcl = _load_script_module("scripts/run_continuous_loop.py", "continuous_loop_already_test")
    policy = rcl.LoopSafetyPolicy(
        cooldown_s=0.0,
        max_consecutive_failures=2,
        min_free_gb=0.01,
        stop_file=tmp_path / "STOP_LOOP",
        lock_file=tmp_path / "robot.lock",
    )
    runner = rcl.ContinuousLoopRunner(
        policy=policy,
        materials=("vinyl", "paper"),
        log_jsonl=tmp_path / "log.jsonl",
        status_json=tmp_path / "status.json",
    )
    monkeypatch.setattr(runner, "_fetch_robot_state", lambda: {"read_only": False, "stop_reason": None, "stalled_axes": [], "busy": False})
    monkeypatch.setattr(rcl.shutil, "disk_usage", lambda _p: SimpleNamespace(total=100 * 1024**3, used=10 * 1024**3, free=90 * 1024**3))

    cmds_seen: list[list[str]] = []

    def fake_run(cmd: list[str], *, timeout_s: float = 120.0):
        cmds_seen.append(cmd)
        if any("scatter_scene.py" in arg for arg in cmd):
            if "vinyl" in cmd:
                return 0, {"n_success": 1, "already_at_target": False, "stop_reason": "목표 1개 성공 완료", "park_status": {"ok": True}}, "", None
            return 0, {"n_success": 0, "already_at_target": True, "stop_reason": "이미 분산 목표 구역에 있음", "park_status": {"ok": True}}, "", None
        return 0, {"n_success": 2, "stop_reason": "목표 2개 성공 완료", "elapsed_s": 40.0, "post_park_status": {"ok": True}, "picks": [{"material": "vinyl", "success": True}, {"material": "paper", "success": True}]}, "", None

    monkeypatch.setattr(runner, "_run_subprocess", fake_run)
    ok, rec = runner.run_cycle(1)
    assert ok and rec.get("cycle_ok"), rec
    assert rec["scatter"][1]["already_at_target"] is True
    assert any("run_real_round.py" in arg for c in cmds_seen for arg in c)


def test_yoloe_proposer_preserves_unclipped_mask_with_clip_mask() -> None:
    import torch
    from dofbot_hybrid.perception.nadir_geometry import NADIR_H, NADIR_W
    from dofbot_hybrid.perception.yoloe_sam_backend import YoloePromptFreeProposer

    prop = YoloePromptFreeProposer.__new__(YoloePromptFreeProposer)
    prop.device = "cpu"
    prop.imgsz = 640
    prop.conf = 0.08
    prop.iou = 0.55
    prop.min_area_px = 180
    prop.max_area_px = 26000
    prop.min_work_frac = 0.45
    prop.max_box_w = 340
    prop.max_box_h = 260

    # 두 물체 합성: #1은 work_mask 경계를 살짝 걸침(65% 내부 + 35% 바깥), #2는 거의 바깥(20% 내부)
    m_edge = np.zeros((NADIR_H, NADIR_W), dtype=np.float32)
    m_edge[200:260, 560:640] = 1.0  # 60*80=4800px
    m_out = np.zeros((NADIR_H, NADIR_W), dtype=np.float32)
    m_out[50:110, 620:700] = 1.0

    work_mask = np.zeros((NADIR_H, NADIR_W), dtype=bool)
    work_mask[180:300, 500:612] = True  # m_edge 왼쪽 52px(=65%)만 포함
    clip_mask = np.ones((NADIR_H, NADIR_W), dtype=bool)

    class _FakeBoxes:
        def __init__(self, xyxy, conf, cls) -> None:
            self.xyxy = xyxy
            self.conf = conf
            self.cls = cls

        def __len__(self) -> int:
            return len(self.xyxy)

    class _FakeModel:
        names = {0: "bottle", 1: "board"}

        def predict(self, *_a, **_k):
            masks_t = torch.from_numpy(np.stack([m_edge, m_out], axis=0))
            boxes = _FakeBoxes(
                torch.tensor([[560.0, 200.0, 640.0, 260.0], [620.0, 50.0, 700.0, 110.0]]),
                torch.tensor([0.89, 0.80]),
                torch.tensor([0, 1]),
            )
            return [SimpleNamespace(masks=SimpleNamespace(data=masks_t), boxes=boxes)]

    prop.model = _FakeModel()
    raw, _ = prop.propose(np.zeros((NADIR_H, NADIR_W, 3), dtype=np.uint8), work_mask, clip_mask=clip_mask)
    assert len(raw) == 1
    assert raw[0].cls_name == "bottle"
    # work_mask로 잘리지 않고 전체 4800px 보존
    assert raw[0].area_px == 4800


def test_p0_03_is_bg_fp_preserved_as_other_when_3d_depth_real(monkeypatch) -> None:
    from dofbot_hybrid.perception import OpenWorldTabletopBackend, Proposal, VirtualNadirProjector
    from dofbot_hybrid.perception.nadir_geometry import NADIR_H, NADIR_W

    proj = VirtualNadirProjector()
    mask = np.zeros((NADIR_H, NADIR_W), dtype=bool)
    mask[220:300, 320:400] = True
    nadir_poly = np.array([[320, 220], [400, 220], [400, 300], [320, 300]], dtype=float)
    fisheye_poly = proj.nadir_poly_to_fisheye_px(nadir_poly).tolist()
    xs = [p[0] for p in fisheye_poly]
    ys = [p[1] for p in fisheye_poly]
    prop = Proposal(
        1,
        (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))),
        fisheye_poly,
        mask,
        "yoloe_pf",
        0.82,
        "other",
        height_p90_cm=3.5,
        height_p50_cm=2.2,
        mat_mae_cm=0.1,
        valid_depth=True,
        dino_peak=0.35,
        nadir_area_px=int(mask.sum()),
    )

    class _Bg3DLatent:
        preprocess_mode = "raw"

        def classify(self, _crop):
            return SimpleNamespace(
                material="plastic",
                posture="lying",
                probs_mat={"paper": 0.05, "vinyl": 0.05, "plastic": 0.25, "other": 0.65},
                probs_pos={"lying_cyl": 0.8},
                is_ood=True,
                is_bg_fp=True,
            )

    backend = OpenWorldTabletopBackend.__new__(OpenWorldTabletopBackend)
    backend.projector = proj
    backend.min_area_nadir_px = 200
    monkeypatch.setattr(backend, "propose", lambda *_a, **_k: ([prop], {"height_map_cm": None}))
    frame = np.full((972, 1296, 3), 40, dtype=np.uint8)
    batch = backend.detect_batch(frame, latent_classifier=_Bg3DLatent(), latent_mode="assist", fast_only=False)
    assert len(batch.objects) == 1
    assert batch.objects[0].material == "other"
    assert batch.objects[0].confidence <= 0.35
    assert any("3D 실물" in n for n in batch.latent_notes)


def test_hybrid_scene_detector_merges_residuals_and_guards_arm_busy() -> None:
    from dofbot_hybrid.perception import HybridSceneDetector

    raw_yolo = _FakeRawYolo()
    yolo_det = YoloSceneDetector(raw_yolo)  # type: ignore[arg-type]

    o_cup = DetectedObject(1, "plastic", 0.94, -10.0, 15.0, 5.0, 6.0, 4.8, "yolo", "inverted", 0.0)
    o_low = DetectedObject(2, "paper", 0.40, 0.0, 15.0, 4.0, 4.0, 3.0, "yolo", "mound", 0.0)
    yolo_batch = DetectionBatch(
        objects=[o_cup, o_low],
        boxes_px={1: (100, 100, 180, 180), 2: (200, 200, 240, 240)},
        crops_bgr={1: np.zeros((10, 10, 3), dtype=np.uint8), 2: np.zeros((10, 10, 3), dtype=np.uint8)},
        masks_px={
            1: [[100, 100], [180, 100], [180, 180], [100, 180]],
            2: [[200, 200], [240, 200], [240, 240], [200, 240]],
        },
        footprints_cm={1: [[-12, 12], [-8, 12], [-8, 18], [-12, 18]]},
        raw_material_evidence={1: ("plastic", 0.94)},
        latent_notes=["yolo_note"],
    )
    yolo_det.detect = lambda *_a, **_k: yolo_batch  # type: ignore[method-assign]

    ow_dup = DetectedObject(3, "other", 0.35, -10.0, 15.0, 5.0, 6.0, 4.8, "open_world", "lying", 0.0)
    ow_snack = DetectedObject(4, "other", 0.35, 12.0, 16.0, 6.0, 8.0, 2.5, "open_world", "flat", 15.0)
    ow_batch = DetectionBatch(
        objects=[ow_dup, ow_snack],
        boxes_px={3: (102, 102, 178, 178), 4: (400, 120, 480, 200)},
        crops_bgr={3: np.zeros((10, 10, 3), dtype=np.uint8), 4: np.full((12, 12, 3), 77, dtype=np.uint8)},
        masks_px={
            3: [[102, 102], [178, 102], [178, 178], [102, 178]],
            4: [[400, 120], [480, 120], [480, 200], [400, 200]],
        },
        footprints_cm={4: [[9, 12], [15, 12], [15, 20], [9, 20]]},
        latent_notes=["ow_note"],
        sheet_filter_notes=["ow_filter"],
    )
    ow_calls: list[Any] = []

    class _StubOW:
        supports_internal_depth = True

        def detect(self, _frame, **kwargs):
            ow_calls.append(kwargs)
            return ow_batch

        def drift_projector(self):
            return None

        def refresh_pose_dependents(self, _p):
            pass

        def set_deadline(self, _d):
            pass

        def close(self):
            pass

    hyb = HybridSceneDetector(yolo_det, _StubOW())  # type: ignore[arg-type]
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    merged = hyb.detect(frame, occupied_sheets={"vinyl"}, arm_joints_deg=[90, 90, 90, 90, 90, 40], arm_busy=False)
    assert hyb.name == "hybrid"
    assert hyb.supports_arm_mask is True
    assert len(merged.objects) == 2
    assert [o.track_id for o in merged.objects] == [1, 2]
    assert merged.objects[0].material == "plastic" and merged.objects[0].source == "yolo"
    assert merged.objects[1].material == "other" and merged.objects[1].source == "open_world"
    assert 1 in merged.boxes_px and 2 in merged.boxes_px
    assert int(merged.crops_bgr[2][0, 0, 0]) == 77
    assert any("hybrid 융합: yolo=1, ow_residual=1" in n for n in merged.latent_notes)

    yolo_called_when_busy = []
    yolo_det.detect = lambda *_a, **_k: (yolo_called_when_busy.append(True) or yolo_batch)  # type: ignore[method-assign]
    busy_res = hyb.detect(frame, arm_joints_deg=[120, 80, 90, 90, 90, 40], arm_busy=True)
    assert yolo_called_when_busy == []
    assert busy_res is ow_batch
    assert ow_calls[-1]["arm_busy"] is True







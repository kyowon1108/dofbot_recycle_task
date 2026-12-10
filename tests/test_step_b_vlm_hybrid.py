"""Step B 회귀 테스트. 팔, 카메라와 모델은 오프라인 대역으로 시험한다."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from threading import Event
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dofbot_hybrid.arm_ports import MoveAck
from dofbot_hybrid.live_detector import DetectionBatch
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.perception.active_peek import ActivePeekController, ActivePeekMotionError, ActivePeekPreset
from dofbot_hybrid.perception.detectors import HybridSceneDetector, OpenWorldSceneDetector
from dofbot_hybrid.qwen3_mlx_classifier import Qwen3MLXClassifier, load_qwen3_mlx_settings
from dofbot_hybrid.qwen_material_classifier import TwoStageMaterialClassifier
from dofbot_hybrid.stage_select import _ask_vlm, invalidate_vlm_cache, prune_vlm_cache, select_candidates
from dofbot_hybrid.vision_bridge import DetectedObject, LocalVLMClassifier, VisionBridge
from test_perception_oop import _load_script_module

PAPER = DetectedObject(17, "paper", 0.3, 0.0, 19.0, 4.1, 8.2, 3.3, "yolo_v10", "mound")
BOTTLE = replace(PAPER, material="plastic", confidence=0.95, height_cm=8.4, posture="standing")
BOX = (4, 4, 36, 36)
POLYGON = [[12, 12], [27, 12], [27, 27], [12, 27]]


def crop(_obj: DetectedObject, fill: int = 48) -> np.ndarray:
    return np.full((32, 32, 3), fill, dtype=np.uint8)


@pytest.fixture
def live_script():
    return _load_script_module("scripts/run_real_round.py", "step_b_run_real_round")


def test_cache_reuses_label_flip_but_requeries_after_visual_change_and_invalidation():
    calls = []
    bridge = VisionBridge(vlm_classifier=LocalVLMClassifier(lambda image, _: calls.append(image) or "paper"))
    cache, notes = {}, []
    first = _ask_vlm(PAPER, bridge, crop, cache, notes, force=True)

    flipped = replace(PAPER, material="other", track_id=92)
    assert _ask_vlm(flipped, bridge, crop, cache, notes, force=True) is first
    assert _ask_vlm(flipped, bridge, lambda o: crop(o, 200), cache, notes, force=True) is not first
    invalidate_vlm_cache(cache, (PAPER.x_cm, PAPER.y_cm))
    _ask_vlm(flipped, bridge, lambda o: crop(o, 200), cache, notes, force=True)
    _ask_vlm(flipped, bridge, lambda o: crop(o, 200), cache, notes, force=True, bypass_cache=True)

    assert len(calls) == 4
    assert len(cache) == 1


def test_cache_prunes_vacated_spots_without_a_vlm_query():
    bridge = VisionBridge(vlm_classifier=LocalVLMClassifier(lambda *_: "paper"))
    cache = {}
    _ask_vlm(PAPER, bridge, crop, cache, [])
    moved = replace(PAPER, x_cm=8.0)

    prune_vlm_cache(cache, [moved], {moved.track_id: crop(moved)})

    assert not cache


@pytest.mark.parametrize("primitive,success", [("pick", False), ("reposition", True), ("pick", True)])
def test_round_attempt_invalidates_origin_and_destination(live_script, primitive, success):
    bridge = VisionBridge(vlm_classifier=LocalVLMClassifier(lambda *_: "paper"))
    dest = replace(PAPER, x_cm=10.0)
    neighbor = replace(PAPER, x_cm=-10.0)
    cache = {}
    for obj in (PAPER, dest, neighbor):
        _ask_vlm(obj, bridge, crop, cache, [])
    plan = SimpleNamespace(target=PAPER, drop=SimpleNamespace(target_xy_cm=(dest.x_cm, dest.y_cm)),
                           grasp_tip_cm=(PAPER.x_cm, PAPER.y_cm, 3.0), strategy_primitive=primitive)
    orch = SimpleNamespace(execute=lambda *_a, **_k: SimpleNamespace(success=success))
    live_script._attach_pick_cache_invalidation(orch, cache)

    result = orch.execute(plan, [])

    assert result.success is success
    assert len(cache) == 1
    assert next(iter(cache))[:2] == (-4, 8)


@pytest.mark.parametrize("answer,expected", [("paper", ["plastic"]), ("other", []), ("", ["plastic"])])
def test_escalated_plastic_keeps_height_or_is_held(live_script, answer, expected):
    settings = load_orchestrator_settings()
    latent = SimpleNamespace(is_ood=True, material="paper", mahalanobis=-20.0, probs_mat={"paper": .9})
    batch = DetectionBatch([BOTTLE], {17: BOX}, {17: crop(BOTTLE)}, latent_results={17: latent})
    empty = DetectionBatch([], {}, {})
    det = HybridSceneDetector(SimpleNamespace(detect=lambda *_a, **_k: batch),
                              SimpleNamespace(detect=lambda *_a, **_k: empty),
                              vlm_conf_threshold=settings.vlm_conf_threshold, latent_escalation={"enabled": True})
    session = live_script.LiveVisionSession(det, cam_url="", profile="conservative", max_picks=1, use_depth=False)
    session.latest_batch = det.detect(crop(BOTTLE))
    classifier = LocalVLMClassifier(lambda *_: answer)

    selected = select_candidates(session.latest_batch.objects, settings, bridge=VisionBridge(vlm_classifier=classifier),
                                 crop_fn=session.crop_for, vlm_context_fn=session.vlm_context_for)

    assert [o.material for o in selected] == expected
    assert all(o.height_cm == BOTTLE.height_cm for o in selected)
    assert batch.objects == [BOTTLE]


@pytest.mark.parametrize("probability,demoted", [(0.69, False), (0.70, True)])
def test_plastic_disagreement_requires_strong_latent_probability(probability, demoted):
    latent = SimpleNamespace(is_ood=False, material="paper", probs_mat={"paper": probability})
    batch = DetectionBatch([BOTTLE], {}, {}, latent_results={17: latent})
    det = HybridSceneDetector(None, None, vlm_conf_threshold=.55,
                              latent_escalation={"enabled": True, "min_latent_material_prob": .5})

    objects, _ = det._escalate_latent_disputes(batch, [BOTTLE])

    assert (objects[0].confidence < .55) is demoted


def test_legacy_classifier_receives_masked_panel_and_object_dimensions(live_script):
    session = live_script.LiveVisionSession(None, cam_url="", profile="conservative", max_picks=1, use_depth=False)
    session.latest_batch = DetectionBatch([PAPER], {17: BOX}, {17: crop(PAPER)}, masks_px={17: POLYGON})
    calls = []
    classifier = LocalVLMClassifier(lambda image, hint: calls.append((np.asarray(image), hint)) or "paper")

    select_candidates([PAPER], load_orchestrator_settings(), bridge=VisionBridge(vlm_classifier=classifier),
                      crop_fn=session.crop_for, vlm_context_fn=session.vlm_context_for)

    [(image, hint)] = calls
    assert image.shape == (32, 68, 3)
    assert image[0, 0, 0] == 114 and image[0, -1, 0] == 48
    assert hint == "4.1x8.2x3.3cm, posture=mound"


def test_wrist_json_uses_long_worker_budget_without_changing_legacy_budget(monkeypatch):
    settings = replace(load_qwen3_mlx_settings(), prompt_name="MATERIAL_PROMPT", max_new_tokens=12)
    model = Qwen3MLXClassifier(settings)
    budgets = []

    def request(payload, _timeout):
        budgets.append(payload["max_tokens"])
        return {"text": '{"object_noun":"paper wad","material":"paper"}'}

    monkeypatch.setattr(model, "load", lambda: None)
    monkeypatch.setattr(model, "_worker", SimpleNamespace(request=request))

    wrist = model.classify_wrist_views(crop(PAPER), hint="4.1x8.2x3.3cm")
    regular = model.classify_crop(crop(PAPER))

    assert budgets == [64, 12]
    assert wrist.label == regular.label == "paper"


@pytest.mark.parametrize("valid_depth", [True, False])
def test_hybrid_shares_only_measured_depth_and_remaps_rim(valid_depth):
    yolo_batch = DetectionBatch([BOTTLE], {17: BOX}, {17: crop(BOTTLE)}, masks_px={17: POLYGON})
    open_obj = replace(BOTTLE, track_id=42, material="other", source="open_world", posture="lying", height_cm=4.4)
    ow_batch = DetectionBatch([open_obj], {42: BOX}, {}, masks_px={42: POLYGON}, rim_hints_cm={42: [0.1, 19.2]})
    meta = {"height_map_cm": np.full((40, 40), 4.4), "mat_mae_cm": 0.1 if valid_depth else None}
    projector = SimpleNamespace(using_snapshot=nullcontext, fisheye_pts_to_nadir=lambda pts: pts)
    from dofbot_hybrid.perception.open_world_engine import OpenWorldTabletopBackend
    backend = SimpleNamespace(projector=projector, _evaluate_scene=lambda *_a, **_k: (ow_batch, meta),
                              _mask_height_p90_p50=lambda *a: OpenWorldTabletopBackend._mask_height_p90_p50(None, *a))
    detector = HybridSceneDetector(SimpleNamespace(detect=lambda *_a, **_k: yolo_batch),
                                   OpenWorldSceneDetector(backend, helper_detector=SimpleNamespace()))

    merged = detector.detect(crop(BOTTLE))

    assert len(merged.objects) == 1
    assert merged.objects[0].posture == ("lying" if valid_depth else "standing")
    assert merged.objects[0].height_cm == (4.4 if valid_depth else 8.4)
    assert merged.rim_hints_cm == ({1: [0.1, 19.2]} if valid_depth else {})


class FakeArm:
    def __init__(self):
        self.state = [90.0] * 6
        self.moves = []

    def read_state(self):
        return list(self.state)

    def move(self, pose, _ms):
        self.state = list(pose)
        self.moves.append(self.state)
        return MoveAck(True)


class RecordingQwen(TwoStageMaterialClassifier):
    def __init__(self):
        super().__init__()
        self.requests = []
        self.wrist_queries = 0

    def load(self):
        pass

    def _generate(self, image, prompt):
        self.requests.append(image.size)
        return '{"object_noun":"paper wad","material":"paper"}'

    def classify_wrist_views(self, image_bgr, hint=""):
        self.wrist_queries += 1
        return super().classify_wrist_views(image_bgr, hint)


@pytest.mark.parametrize("frozen", [True, False])
def test_active_peek_routes_frozen_usb_to_top_and_fresh_usb_to_json(live_script, frozen):
    arm = FakeArm()
    frames = iter(cv2.imencode(".png", crop(PAPER, level))[1].tobytes()
                  for level in (50, 50 if frozen else 90))
    waits = []
    peek = ActivePeekController(arm, lambda: next(frames), wait=waits.append)
    session = live_script.LiveVisionSession(None, cam_url="", profile="conservative", max_picks=1, use_depth=False)
    session.latest_batch = DetectionBatch([PAPER], {}, {17: crop(PAPER)})
    session.peek_wrist = lambda o: peek.capture(o, approve_segment=lambda *_: 100)
    model = RecordingQwen()

    select_candidates([PAPER], load_orchestrator_settings(), bridge=VisionBridge(vlm_classifier=model),
                      crop_fn=session.crop_for, vlm_context_fn=session.vlm_context_for)

    assert model.wrist_queries == int(not frozen)
    assert model.requests == ([(32, 32)] if frozen else [(68, 32)])
    assert waits == [0.15, 0.15]
    assert arm.moves == [[90.0, 130.0, 0.0, 0.0, 86.0, 40.0], [90.0] * 6]


def test_active_peek_does_not_move_when_return_path_is_denied():
    arm = FakeArm()
    peek = ActivePeekController(arm, lambda: pytest.fail("이동이 거부되면 촬영하지 않는다"))

    found = peek.capture(PAPER, approve_segment=lambda start, _: 100 if start[1] == 90 else None)

    assert found is None
    assert not arm.moves


def test_active_peek_restore_failure_is_distinct_from_top_fallback():
    arm = FakeArm()
    approvals = iter((100, 100, None))
    peek = ActivePeekController(arm, lambda: None, wait=lambda _: None)

    with pytest.raises(ActivePeekMotionError):
        peek.capture(PAPER, approve_segment=lambda *_: next(approvals))

    assert len(arm.moves) == 1


def test_live_peek_stops_round_when_restore_safety_fails(live_script, monkeypatch):
    arm = FakeArm()
    checks = iter((True, True, False))
    obstacle_counts = []
    orch = SimpleNamespace(arm=arm, settings=load_orchestrator_settings(),
                           stop_event=Event(), endgame_min_remaining_s=10)
    session = live_script.LiveVisionSession(None, cam_url="", profile="conservative", max_picks=1, use_depth=False)
    session.latest_batch = DetectionBatch([PAPER], {}, {17: crop(PAPER)})
    session._deadline = monotonic() + 120

    def check(_start, _goal, obstacles, *, profile):
        obstacle_counts.append(len(obstacles))
        return SimpleNamespace(ok=next(checks))

    monkeypatch.setattr(live_script, "check_segment", check)
    monkeypatch.setattr(live_script, "ActivePeekController",
                        lambda arm, read: ActivePeekController(arm, read, wait=lambda _: None))
    live_script._connect_peek(orch, session, SimpleNamespace(get_frame_jpeg=lambda _: b""))

    with pytest.raises(ActivePeekMotionError):
        session.peek_wrist(PAPER)

    assert orch.stop_event.is_set()
    assert len(arm.moves) == 1
    assert obstacle_counts == [1, 1, 1]


@pytest.mark.parametrize("xy,high,expected", [((19, 0), False, (5, 130)), ((-19, 0), False, (175, 130)),
                                             ((0, 23), False, (90, 130)), ((0, 24), False, (90, 135)),
                                             ((0, 19), True, (90, 135))])
def test_active_peek_preset_clamps_base_and_uses_two_pitches(xy, high, expected):
    pose = ActivePeekPreset().pose_for(*xy, high_obstacle=high)

    assert pose == (*expected, 0, 0, 86, 40)


def test_latent_mode_respects_explicit_and_config_flags(live_script):
    parse = live_script._parse_args
    args = ("--proposal-backend", "hybrid")

    assert live_script._effective_latent_mode(parse([*args])) == "assist"
    assert live_script._effective_latent_mode(parse([*args, "--respect-vision-latent"])) == "assist"
    assert live_script._effective_latent_mode(parse([*args, "--latent", "shadow"])) == "shadow"
    assert not parse([*args]).enable_active_peek

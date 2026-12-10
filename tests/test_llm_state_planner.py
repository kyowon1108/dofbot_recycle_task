"""SoM-상태-결정론 계획의 경계와 모의 안전 계약."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dofbot_hybrid import llm_state_planner as planner
from dofbot_hybrid.arm_ports import SimulatedArm
from dofbot_hybrid.live_detector import DetectionBatch
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.vision_bridge import DetectedObject


def _row(tid: int, mat: str = "paper", **changes):
    return {
        "id": tid, "name": f"object_{tid}", "material": mat, "confidence": 0.91,
        "posture": "mound", "estimated_height_cm": 4.5, "rigidity": "paper_fold",
        "graspable": True, "recommended_primitive": "center_enclose",
        "needs_wrist_peek": False, "rationale": "관찰 근거", **changes,
    }


def _raw(rows, target=1, action="pick_and_place"):
    return json.dumps({"objects": rows, "next_action": {"target_id": target, "action_type": action, "reason": "테스트"},
                       "scene_notes": ""})


@pytest.fixture
def scene():
    target = DetectedObject(1, "paper", 0.95, 4.0, 13.0, 5.2, 4.8, 4.5, "yolo_v10")
    obstacle = DetectedObject(2, "vinyl", 0.8, 12.0, 19.0, 10.0, 7.0, 4.0, "yolo_v10")
    return DetectionBatch(
        [target, obstacle], {1: (50, 48, 90, 82), 2: (205, 140, 258, 180)}, {},
        masks_px={1: [[51, 49], [88, 49], [87, 80], [51, 80]]},
        footprints_cm={1: [[1.4, 10.6], [6.6, 10.6], [6.6, 15.4], [1.4, 15.4]]},
    )


@pytest.fixture
def annotation(scene):
    rows, cols = np.indices((240, 320))
    image = np.stack((rows, cols % 256, rows + cols), axis=-1).astype(np.uint8)
    before = image.copy()
    wrist = np.zeros((53, 72, 3), dtype=np.uint8)

    def project(xyz):
        return xyz[:, :2] * 3 + [150, 95]

    annotated = planner.SetOfMarkAnnotator().annotate(
        image, scene, load_orchestrator_settings(), project, wrist_bgr=wrist, moge_heights_cm={1: 4.2},
    )
    return image, before, annotated


def test_som_marks_without_mutating_frame_and_uses_native_roi(annotation):
    frame, before, som = annotation
    assert np.array_equal(frame, before)
    assert not np.array_equal(som.top_bgr, frame)
    assert np.array_equal(som.crops[0][1], before[48:82, 50:90])
    assert [(m.id, m.moge_height_cm) for m in som.marks] == [(1, 4.2), (2, None)]
    assert som.wrist_bgr.shape == (53, 72, 3)


@pytest.mark.parametrize("changes", [
    {"material": "metal"}, {"confidence": 1.01}, {"confidence": True},
    {"estimated_height_cm": float("nan")}, {"estimated_height_cm": 0.29},
    {"posture": "upright"}, {"id": "1"}, {"graspable": "false"},
    {"recommended_primitive": "direct_servo"}, {"servo_deg": [90] * 6},
])
def test_parser_rejects_invalid_values(changes):
    row = {**_row(1), **changes}
    with pytest.raises(planner.StateError):
        planner.parse_llm_world_state(_raw([row]), expected_ids={1})


@pytest.mark.parametrize(("raw", "ids"), [
    ("not JSON", {1}),
    (_raw([_row(1), _row(1)]), {1}),
    (_raw([_row(1)]), {1, 2}),
    (_raw([_row(1)], 2), {1}),
    (_raw([_row(1)], None, "hook_pull"), {1}),
    (_raw([_row(1)], 1, "done"), {1}),
    (_raw([_row(1)]).replace('"id": 1', '"id": 9, "id": 1'), {1}),
])
def test_parser_rejects_inconsistent_scene(raw, ids):
    with pytest.raises(planner.StateError):
        planner.parse_llm_world_state(raw, expected_ids=ids)


@pytest.mark.parametrize(("model", "effort"), [(None, "medium"), ("gpt-6.1-terra", "low"), ("gpt-4.1", None)])
def test_openai_mock_validates_wire_images_schema_and_never_persists_key(tmp_path: Path, annotation, model, effort):
    keyfile = tmp_path / "token"
    keyfile.write_text("export OPENAI_API_KEY=\"test-secret-for-mock\"\n")
    raw = _raw([_row(1, rationale="test-secret-for-mock"), _row(2, "vinyl")])

    def transport(body, header_key, timeout):
        request = json.loads(body)
        assert header_key == "test-secret-for-mock" and timeout > 0
        assert header_key not in body.decode()
        assert request["store"] is False and request["text"]["format"]["strict"] is True
        assert request["model"] == (model or "gpt-6.2-sol")
        if effort is None:
            assert request["temperature"] == 0 and "reasoning" not in request
        else:
            assert request["reasoning"] == {"effort": effort} and "temperature" not in request
        pictures = [x for x in request["input"][0]["content"] if x["type"] == "input_image"]
        assert len(pictures) == 4
        assert all(p["detail"] == "high" and p["image_url"].startswith("data:image/jpeg;base64,") for p in pictures)
        return {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": raw}]}]}

    args = {} if model is None else {"model": model}
    state = planner.OpenAIStateBackend(keyfile, transport=transport, **args).infer(annotation[2])

    assert "test-secret-for-mock" not in state.raw_response
    assert state.objects[0].rationale == "[REDACTED]"
    assert state.next_action.target_id == 1


def test_qwen_mock_uses_shared_parser_and_closes_local_worker(annotation):
    class FakeQwen:
        closed = False

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True

        def _generate(self, image, prompt):
            assert image.height > annotation[2].top_bgr.shape[0]
            return _raw([_row(1), _row(2, "vinyl")])

    worker = FakeQwen()
    state = planner.Qwen3LocalStateBackend(worker).infer(annotation[2])

    assert state.backend == "qwen3_local" and worker.closed
    assert [row.id for row in state.objects] == [1, 2]


def test_real_pick_uses_geometry_and_preserves_ood_obstacle(scene):
    settings = load_orchestrator_settings()
    state = planner.parse_llm_world_state(_raw([_row(1), _row(2, "other", graspable=False, estimated_height_cm=1.2)]))

    result = planner.StateToActionTranslator().translate(state, scene, settings)

    assert result.status == "planned", result.attempts
    assert result.obstacle_ids == (2,)
    assert result.plan.target.x_cm == scene.objects[0].x_cm
    assert result.plan.neighbors[0].name == "other#2"
    assert result.plan.neighbors[0].height_cm == 4.0
    assert result.plan.drop.ok and result.plan.drop.target_xy_cm == pytest.approx(settings.sheet_centers_cm["paper"])
    assert result.plan.steps[-1].servo_deg == settings.park_pose_deg
    assert any(step.phase == "drop" and step.servo_deg[5] == settings.open_deg for step in result.plan.steps)


def test_real_ik_checks_original_ood_on_approach(scene):
    enemy = replace(scene.objects[1], x_cm=4.0, y_cm=13.0, height_cm=16.0, width_cm=5.0)
    scene = replace(scene, objects=[scene.objects[0], enemy])
    state = planner.parse_llm_world_state(_raw([_row(1), _row(2, "other", graspable=False)]))

    result = planner.StateToActionTranslator().translate(state, scene, load_orchestrator_settings())

    assert result.status == "blocked" and result.plan is None
    assert result.obstacle_ids == (1, 2)
    assert "other#2" in result.attempts[0][1]


def test_explicitly_occupied_sheet_fails_closed(scene):
    state = planner.parse_llm_world_state(_raw([_row(1), _row(2, "other", graspable=False)]))

    result = planner.StateToActionTranslator().translate(state, scene, load_orchestrator_settings(), {"paper"})

    assert result.status == "blocked"
    assert (1, "paper 색종이 점유") in result.attempts


def test_deterministic_candidate_fallback_uses_full_scene(scene, monkeypatch):
    real = planner.plan_pick_with_fallback
    checked = []

    def reject_first(obj, objects, start, settings, **kwargs):
        checked.append((obj.track_id, {o.track_id for o in objects}, kwargs["footprint_cm"]))
        if obj.track_id == 2:
            raise planner.PlanError("지정 후보의 IK 해 없음")
        return real(obj, objects, start, settings, **kwargs)

    monkeypatch.setattr(planner, "plan_pick_with_fallback", reject_first)
    state = planner.parse_llm_world_state(_raw([_row(1), _row(2, "vinyl")], target=2))

    result = planner.StateToActionTranslator().translate(state, scene, load_orchestrator_settings())

    assert result.status == "planned" and result.target_id == 1
    assert result.requested_target_id == 2
    assert checked == [(2, {1, 2}, None), (1, {1, 2}, scene.footprints_cm[1])]


def test_wrist_flag_blocks_pick_until_a_new_observation(scene):
    state = planner.parse_llm_world_state(_raw([_row(1, needs_wrist_peek=True), _row(2, "other")]))

    result = planner.StateToActionTranslator().translate(state, scene, load_orchestrator_settings())

    assert result.plan is None and result.status == "blocked"
    assert "손목 확인" in result.attempts[0][1]


def test_wrist_peek_is_checked_observation_only(scene):
    state = planner.parse_llm_world_state(_raw([_row(1), _row(2, "other")], action="wrist_peek"))
    settings = load_orchestrator_settings()

    result = planner.StateToActionTranslator().translate(state, scene, settings)

    assert result.status == "observation_only" and result.plan is None
    assert result.wrist_peek.target_xy_cm == (4.0, 13.0)
    assert result.wrist_peek.return_servo_deg == settings.park_pose_deg
    assert result.obstacle_ids == (1, 2)


def test_plan_waypoints_replay_in_memory_and_return_to_park(scene):
    settings = load_orchestrator_settings()
    arm = SimulatedArm(settings.park_pose_deg, time_scale=0)
    state = planner.parse_llm_world_state(_raw([_row(1), _row(2, "other", graspable=False)]))
    result = planner.StateToActionTranslator().translate(state, scene, settings, start_servo=arm.read_state())

    acks = [arm.move(step.servo_deg, settings.move_min_ms) for step in result.plan.steps]

    assert all(ack.ok for ack in acks) and len(acks) >= 8
    assert arm.read_state() == list(settings.park_pose_deg)


def test_real_hook_is_inward():
    obj = DetectedObject(1, "vinyl", 0.95, 0, 20.0, 3.0, 4.0, 2.0, "yolo_v10", "flat")
    state = planner.parse_llm_world_state(_raw([_row(1, "vinyl", recommended_primitive="hook_pull")], action="hook_pull"))
    settings = load_orchestrator_settings()

    result = planner.StateToActionTranslator().translate(state, DetectionBatch([obj], {}, {}), settings)

    assert result.status == "planned", result.attempts
    assert result.plan.drop.method == "hook"
    assert math.hypot(*result.plan.drop.target_xy_cm) <= 19.5

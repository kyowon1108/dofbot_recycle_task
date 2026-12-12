"""2026-12-10 파지·IK·운반·비전·TAMP·대시보드 오버홀 회귀 시험(오프라인, Pi·팔·카메라 접속 없음).

명세: experiments/20261210_oop_refactor/CLAUDE_OVERHAUL_SPEC.md D1~D6, 사용자 결정(초코파이 중앙 저손끝 파지,
투명 비닐 실측 높이 4.5cm, 요플레 세운 컵 자세 되돌림). 단위: cm·도.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

from dofbot_hybrid.config import load_json_config, load_task_spec
from dofbot_hybrid.dashboard.active_plan import ActivePlanOverlay
from dofbot_hybrid.dashboard.ik_worker import BackgroundIKWorker
from dofbot_hybrid.grasp_policies import (
    AttachedObject,
    CarryHeightPolicy,
    ChocopieCenterGraspPolicy,
    ElongatedObstacleDecomposer,
    EmptyGraspDetectionPolicy,
    GripperFingerModel,
    HeldObjectSweepChecker,
    OverhaulConfig,
    PaperPackPolicy,
    RigidCuboidBodyChecker,
    VinylGraspGuardPolicy,
    VinylSteepWristFloorPolicy,
)
from dofbot_hybrid.kinematics import solve_continuous_pitch
from dofbot_hybrid.live_detector import CupObservation, analyze_cup_observation, vinyl_flat_height_cm
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.perception.geometry import RayPlaneReprojector, RimPatchGate
from dofbot_hybrid.rearrangement import TempBufferPlanner, is_buffer_plan
from dofbot_hybrid.round_runner import (
    OracleOrchestrator,
    _pull_transition_reason,
    _RoundMemory,
    _spot_key,
    active_plan_summary,
)
from dofbot_hybrid.safety import Obstacle
from dofbot_hybrid.stage_execute import COMPRESSIBLE_MATERIALS, EMPTY_CLOSE_MIN_CMD_DEG, _empty_check_applies
from dofbot_hybrid.stage_plan import _return_shallow_top, plan_pick_with_fallback
from dofbot_hybrid.stage_select import _footprint_overlaps_mat, object_obstacles
from dofbot_hybrid.vision_bridge import DetectedObject

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = load_orchestrator_settings(n_objects=3)
PARK = list(SETTINGS.park_pose_deg)


def _obj(tid: int, mat: str, x: float, y: float, w: float, l: float, h: float, posture: str = "unknown",
         yaw: float = 0.0, known: str = "") -> DetectedObject:
    return DetectedObject(tid, mat, 0.95, x, y, w, l, h, "yolo_v10", posture, yaw, known_object=known)


@pytest.fixture
def overhaul(monkeypatch: pytest.MonkeyPatch):
    """`grasp_tamp_overhaul` 절 값을 시험 동안만 바꾼다(lru_cache 사전을 제자리 수정 후 복원)."""
    root = load_json_config("orchestrator.json")["grasp_tamp_overhaul"]

    def set_(section: str, **values: Any) -> None:
        sec = dict(root[section])
        sec.update(values)
        monkeypatch.setitem(root, section, sec)

    return set_


# ---------------------------------------------------------------------------
# D1.1 실측 집게 메시 · 손가락 하강 경로
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("j6", "tcp", "gap"), [(40.0, 8.616, 5.824), (119.74, 10.732, 3.300), (125.37, 10.830, 3.000)])
def test_gripper_finger_model_matches_measured_mesh_catalog(j6: float, tcp: float, gap: float) -> None:
    assert GripperFingerModel.tcp_cm(j6) == pytest.approx(tcp, abs=0.01)
    assert GripperFingerModel.inner_gap_cm(j6) == pytest.approx(gap, abs=0.01)
    pts = GripperFingerModel.finger_pts_m(j6)
    assert len(pts) > 0 and float(pts[:, 2].min()) > GripperFingerModel.palm_z_m(j6)


def test_finger_path_rejects_open_fingers_plunging_into_standing_pack() -> None:
    cx, cy, dims, yaw = 0.0, 15.0, (7.0, 7.0, 12.0), 0.0  # 열린 내폭 5.82cm보다 넓은 직육면체
    above = solve_continuous_pitch(cx, cy, 16.0, preferred_mode="vertical", gripper_deg=40.0, j5_deg=90.0)
    inside = solve_continuous_pitch(cx, cy, 7.0, preferred_mode="vertical", gripper_deg=40.0, j5_deg=90.0)
    assert above is not None and inside is not None
    ok_in, why = RigidCuboidBodyChecker.finger_path_clear(above.servo_deg, inside.servo_deg, 40.0, cx, cy, yaw, dims)
    assert not ok_in and "손가락" in why
    beside = solve_continuous_pitch(cx + 10.0, cy, 7.0, preferred_mode="vertical", gripper_deg=40.0, j5_deg=90.0)
    above_b = solve_continuous_pitch(cx + 10.0, cy, 16.0, preferred_mode="vertical", gripper_deg=40.0, j5_deg=90.0)
    assert beside is not None and above_b is not None
    ok_out, _ = RigidCuboidBodyChecker.finger_path_clear(above_b.servo_deg, beside.servo_deg, 40.0, cx, cy, yaw, dims)
    assert ok_out


# ---------------------------------------------------------------------------
# D1.2 종이팩 측면 파지 J5 회전 확장 · 얕은 상단 파지 미반환
# ---------------------------------------------------------------------------
def test_paper_pack_side_search_rotates_j5_past_attempt13_width() -> None:
    # R Attempt 13: yaw=165°, J5=90°에서 eff_w 6.03 > 5.42cm로 측면 탈락 → 얕은 상단(tip 11.42cm) 빈손
    gap = GripperFingerModel.inner_gap_cm(40.0)
    tx, ty, yaw, narrow, major = -12.24, 20.55, 165.0, 3.5, 5.0
    cands = PaperPackPolicy.side_j5_candidates(tx, ty, yaw, narrow, major, gap, "conservative")
    assert cands, "J5 회전 확장 후보가 있어야 한다"
    assert all(eff <= gap - PaperPackPolicy.side_eff_margin_cm() + 1e-9 for _, eff, _ in cands)
    pack = _obj(4, "paper", tx, ty, 3.5, 5.0, 12.0, "standing", yaw, "paper_pack")
    assert PaperPackPolicy.side_first(pack)
    plan = plan_pick_with_fallback(pack, [pack], PARK, SETTINGS, allow_rim_pinch=True)
    assert plan.strategy_primitive == "side_enclose"
    eff_fk = PaperPackPolicy.fk_side_eff_width_cm(plan.grasp.real_deg[:5], narrow, major, yaw)
    wide = PaperPackPolicy.task1_side_wide_open()  # 2026-12-11 사용자 지시: 세운 팩 옆잡기는 넓게 벌린다
    limit_gap = max(gap, wide[1]) if wide is not None else gap
    assert eff_fk <= limit_gap - PaperPackPolicy.side_eff_margin_cm() + 1e-6


def test_shallow_top_paper_pack_plan_is_not_returned_by_default() -> None:
    assert _return_shallow_top() is False


# ---------------------------------------------------------------------------
# D3 강체 종이팩 빈손 즉시 감지
# ---------------------------------------------------------------------------
def _fake_plan(target: DetectedObject, primitive: str, close_deg: float) -> Any:
    return SimpleNamespace(target=target, strategy_primitive=primitive, close_deg=close_deg)


def test_empty_check_includes_rigid_paper_pack_but_not_soft_materials() -> None:
    pack = _obj(1, "paper", 0, 15, 3.5, 5.0, 12.0, "standing", known="paper_pack")
    ball = _obj(2, "paper", 0, 15, 4.5, 4.8, 3.4, "mound")
    vinyl = _obj(3, "vinyl", 0, 15, 6.0, 12.0, 4.5, "flat")
    cup = _obj(4, "plastic", 0, 15, 4.2, 7.0, 4.0, "lying")
    assert _empty_check_applies(_fake_plan(pack, "side_enclose", 120.0))
    assert _empty_check_applies(_fake_plan(pack, "center_enclose", 120.0))
    assert not _empty_check_applies(_fake_plan(ball, "center_enclose", 140.0))
    assert not _empty_check_applies(_fake_plan(vinyl, "center_enclose", 158.0))
    assert _empty_check_applies(_fake_plan(cup, "center_enclose", 120.0))
    assert not EmptyGraspDetectionPolicy.applies(
        _fake_plan(pack, "side_enclose", EMPTY_CLOSE_MIN_CMD_DEG - 1.0),
        compressible_materials=COMPRESSIBLE_MATERIALS, min_cmd_deg=EMPTY_CLOSE_MIN_CMD_DEG,
    )


# ---------------------------------------------------------------------------
# D1.3 초코파이 중앙 저손끝·최대 닫힘(사용자 결정, edge_pinch 기본 아님)
# ---------------------------------------------------------------------------
def test_chocopie_center_low_grasp_opens_max_closes_max_and_keeps_tips_level() -> None:
    cfg = load_task_spec()["task1_known_objects"]["chocopie"]["center_low_grasp"]
    safety = load_json_config("safety.json")
    choco = _obj(6, "vinyl", 2.27, 10.89, 8.5, 12.0, 4.5, "flat_pouch", -60.6, "chocopie")
    plan = plan_pick_with_fallback(choco, [choco], PARK, SETTINGS, allow_rim_pinch=True)
    assert plan.strategy_primitive == "center_enclose"
    assert plan.open_deg == pytest.approx(40.0)
    assert plan.close_deg >= float(cfg["max_close_j6_deg"]) - 0.1
    tip_z = float(plan.grasp.tip_cm[2])
    assert tip_z <= float(cfg["max_closed_tip_z_cm"]) and tip_z < 0.89  # 실패 계획(0.89/1.40cm)보다 낮게
    assert plan.grasp.pad_low_cm >= float(safety["pad_floor_cm"])
    assert GripperFingerModel.finger_dz_cm(plan.grasp.real_deg[:5], plan.close_deg) <= float(cfg["max_finger_dz_cm"])
    assert abs(float(plan.grasp.real_deg[4]) - 90.0) < 1.0  # 중립 J5 1순위
    assert math.hypot(plan.grasp_tip_cm[0] - choco.x_cm, plan.grasp_tip_cm[1] - choco.y_cm) < 0.6  # 봉지 중앙


def test_chocopie_safety_floors_are_not_lowered() -> None:
    safety = load_json_config("safety.json")
    assert float(safety["pad_floor_cm"]) >= 0.2 and float(safety["body_floor_cm"]) >= 1.0


def test_chocopie_edge_candidates_stay_offline_only() -> None:
    choco = _obj(6, "vinyl", 0.0, 15.0, 8.5, 12.0, 4.5, "flat_pouch", 0.0, "chocopie")
    fp = [[-4.25, 9.0], [4.25, 9.0], [4.25, 21.0], [-4.25, 21.0]]
    cands = ChocopieCenterGraspPolicy.offline_edge_candidates(choco, fp, 5.82)
    assert isinstance(cands, list)
    plan = plan_pick_with_fallback(choco, [choco], PARK, SETTINGS, allow_rim_pinch=True, footprint_cm=fp)
    assert plan.strategy_primitive != "edge_pinch"


# ---------------------------------------------------------------------------
# D1.4 비닐 가파른 J5 여유(기본 꺼짐: 저장 판 근거로 빈손 증가 우려)
# ---------------------------------------------------------------------------
def test_vinyl_steep_wrist_margin_is_flagged(overhaul) -> None:
    assert VinylSteepWristFloorPolicy.extra_margin_cm("vinyl", 165.0, 158.41) == 0.0
    overhaul("vinyl_steep_wrist", enabled=True)
    steep = VinylSteepWristFloorPolicy.extra_margin_cm("vinyl", 165.0, 158.41)
    assert 0.0 < steep <= 0.6
    assert VinylSteepWristFloorPolicy.extra_margin_cm("vinyl", 120.0, 158.41) == 0.0
    assert VinylSteepWristFloorPolicy.extra_margin_cm("paper", 165.0, 158.41) == 0.0


# ---------------------------------------------------------------------------
# 투명 비닐 실측 높이 · 허공 파지 판정 · 끌어오기 전환
# ---------------------------------------------------------------------------
def test_vinyl_height_uses_user_measurement_and_floating_guard_reads_config() -> None:
    assert vinyl_flat_height_cm(7.37) == pytest.approx(4.5)
    plan = SimpleNamespace(grasp=SimpleNamespace(tip_cm=(0.0, 0.0, 3.30)))
    assert not VinylGraspGuardPolicy.is_floating_grasp(_obj(2, "vinyl", -8.09, 23.9, 7.37, 14.26, 4.5, "flat"), plan)
    assert VinylGraspGuardPolicy.is_floating_grasp(_obj(2, "vinyl", -8.09, 23.9, 7.37, 14.26, 2.21, "flat"), plan)
    assert not VinylGraspGuardPolicy.is_floating_grasp(_obj(3, "plastic", 0, 15, 4, 7, 2.0, "lying"), plan)


def test_far_vinyl_from_2248_round_plans_with_measured_height() -> None:
    vinyl = _obj(2, "vinyl", -8.09, 23.9, 7.37, 14.26, vinyl_flat_height_cm(7.37), "flat", 90.0)
    plan = plan_pick_with_fallback(vinyl, [vinyl], PARK, SETTINGS, allow_rim_pinch=True, allow_reposition=True)
    assert plan.profile == "conservative"
    assert float(plan.grasp.tip_cm[2]) < float(vinyl.height_cm)


@pytest.mark.parametrize(("text", "expected"), [
    ("허공 파지 차단: vinyl#2 tip_z=3.30cm > 높이 2.21cm", True),
    ("extended_verified: '위 대기' 서버 등가 검사(conservative) 불통", True),
    ("작업 범위/어깨 부하 한계 초과 (r=25.9, load=70.0/70.0)", True),
    ("집기 IK 해 없음 (패드 z 1.50cm)", True),
    ("놓기 계획 실패: 놓기 IK 해 없음", False),
])
def test_pull_transition_reasons_cover_floating_and_fallback_failures(text: str, expected: bool) -> None:
    assert _pull_transition_reason(text) is expected


# ---------------------------------------------------------------------------
# D2 부착물 스윕 · 장축 다중 원기둥 · 동적 운반 높이(기본 꺼짐)
# ---------------------------------------------------------------------------
def _pack_grasp() -> tuple[DetectedObject, Any]:
    pack = _obj(4, "paper", 4.0, 16.0, 3.5, 5.0, 12.0, "standing", 165.0, "paper_pack")
    return pack, plan_pick_with_fallback(pack, [pack], PARK, SETTINGS, allow_rim_pinch=True)


def test_attached_object_round_trips_through_j5_frame() -> None:
    pack, plan = _pack_grasp()
    att = AttachedObject.from_grasp(pack, plan.grasp.servo_deg, xy_inflate_cm=0.0)
    pts = att.world_pts_cm(plan.grasp.servo_deg)
    assert float(pts[:, 2].min()) == pytest.approx(0.0, abs=1e-6)
    assert float(pts[:, 2].max()) == pytest.approx(12.0, abs=1e-6)
    assert np.allclose(pts[:, :2].mean(axis=0), [pack.x_cm, pack.y_cm], atol=1e-6)
    assert att.standing_rigid and att.below_tip_extent_cm(plan.grasp.servo_deg) > 6.0


def test_held_object_sweep_detects_neighbor_and_respects_support_band() -> None:
    pack, plan = _pack_grasp()
    att = AttachedObject.from_grasp(pack, plan.grasp.servo_deg)
    q = plan.grasp.servo_deg
    ok, _ = HeldObjectSweepChecker.check(q, q, att, (), steps=3)
    assert ok
    nb = Obstacle(x_cm=pack.x_cm + 2.0, y_cm=pack.y_cm, radius_cm=1.5, height_cm=5.0, name="paper#9")
    hit, why = HeldObjectSweepChecker.check(q, q, att, (nb,), steps=3)
    assert not hit and "paper#9" in why
    # 집기 직후 들어 올리기 구간: 원래 맞닿아 있던 이웃은 면제, 들어 올린 뒤 새로 쓸고 가는 이웃은 잡는다
    tip = plan.grasp.tip_cm
    lift = solve_continuous_pitch(tip[0], tip[1], tip[2] + 6.0, j5_deg=plan.grasp.real_deg[4],
                                  gripper_deg=plan.close_deg)
    assert lift is not None
    exempt, _ = HeldObjectSweepChecker.check(q, lift.servo_deg, att, (nb,), steps=11, support_start=True)
    assert exempt
    far_nb = Obstacle(x_cm=pack.x_cm + 30.0, y_cm=pack.y_cm, radius_cm=1.5, height_cm=5.0, name="far")
    ok_far, _ = HeldObjectSweepChecker.check(q, lift.servo_deg, att, (far_nb,), steps=11, support_start=True)
    assert ok_far


def test_carry_height_policy_raises_for_tall_protrusion_only_when_enabled(overhaul) -> None:
    pack, plan = _pack_grasp()
    att = AttachedObject.from_grasp(pack, plan.grasp.servo_deg)
    base = [12.0, 14.0]
    overhaul("dynamic_carry_height", enabled=False)
    same, note = CarryHeightPolicy.ordered_heights(base, att, (), plan.grasp.servo_deg)
    assert same == base and note == ""
    overhaul("dynamic_carry_height", enabled=True)
    tall, note = CarryHeightPolicy.ordered_heights(base, att, (), plan.grasp.servo_deg)
    assert tall and min(tall) >= 16.0 and "돌출" in note


def test_elongated_obstacles_split_into_cylinders_only_when_enabled(overhaul) -> None:
    long_bag = _obj(7, "vinyl", 5.0, 18.0, 4.0, 12.0, 2.0, "flat", 0.0)
    assert ElongatedObstacleDecomposer.parts(long_bag, 1.0) is None
    assert len(object_obstacles(long_bag, SETTINGS)) == 1
    overhaul("multi_cylinder_obstacles", enabled=True)
    parts = ElongatedObstacleDecomposer.parts(long_bag, 1.0)
    assert parts is not None and len(parts) == 3
    ys = sorted(p[1] for p in parts)  # yaw=0: width가 x축 → 장축은 y축
    assert ys[0] < long_bag.y_cm < ys[-1] and all(abs(p[0] - long_bag.x_cm) < 1e-6 for p in parts)
    mid = _obj(8, "plastic", 0.0, 15.0, 4.0, 7.0, 4.0, "lying")
    assert len(ElongatedObstacleDecomposer.parts(mid, 1.0) or []) == 2
    assert len(object_obstacles(long_bag, SETTINGS)) == 3


# ---------------------------------------------------------------------------
# D4 색종이 교착: 선분 교차 · TEMP_BUFFER
# ---------------------------------------------------------------------------
def test_sheet_overlap_detects_crossing_edges_and_enclosing_polygons() -> None:
    cx, cy, hx, hy = 10.0, 10.0, 2.5, 2.5
    crossing = [[0.0, 9.0], [20.0, 9.5], [20.0, 0.0], [0.0, 0.0]]  # 꼭짓점은 모두 밖, 윗변이 색종이를 가로지름
    assert _footprint_overlaps_mat(crossing, cx, cy, hx, hy)
    enclosing = [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]]
    assert _footprint_overlaps_mat(enclosing, cx, cy, hx, hy)
    far = [[20.0, 20.0], [25.0, 20.0], [25.0, 25.0]]
    assert not _footprint_overlaps_mat(far, cx, cy, hx, hy)


def test_temp_buffer_spot_avoids_sheets_and_neighbors(overhaul) -> None:
    planner = TempBufferPlanner(SETTINGS)
    # 2026-12-12 temp_buffer 켬(orchestrator.json _basis_20261212: 교착 장면) → 설정 기본값은 켜져 있다.
    assert planner.enabled
    overhaul("temp_buffer", enabled=True)
    planner = TempBufferPlanner(SETTINGS)
    obj = _obj(1, "plastic", 0.0, 15.0, 4.0, 7.0, 4.0, "lying")
    nb = _obj(2, "paper", 3.0, 15.0, 4.0, 4.0, 3.0, "mound")
    buf = planner.find_buffer_xy(obj, [obj, nb])
    assert buf is not None
    r_obj = 0.5 * math.hypot(obj.width_cm, obj.length_cm)
    for m, (sx, sy) in SETTINGS.sheet_centers_cm.items():
        hx, hy = SETTINGS.sheet_half_cm[m]
        assert not (abs(buf[0] - sx) <= hx + r_obj and abs(buf[1] - sy) <= hy + r_obj)
    assert math.hypot(buf[0] - nb.x_cm, buf[1] - nb.y_cm) >= r_obj + 0.5 * math.hypot(4.0, 4.0)
    assert 11.0 <= math.hypot(*buf) <= 22.0


def test_temp_buffer_plan_is_marked_and_not_counted(overhaul) -> None:
    overhaul("temp_buffer", enabled=True)
    planner = TempBufferPlanner(SETTINGS)
    obj = _obj(1, "paper", -6.0, 15.0, 4.5, 4.8, 3.4, "mound")
    plan = planner.plan_eviction(obj, [obj], PARK, plan_pick_with_fallback, allow_rim_pinch=True)
    assert plan is not None and is_buffer_plan(plan) and "TEMP_BUFFER" in plan.plan_note
    sheet = SETTINGS.sheet_centers_cm["paper"]
    assert math.hypot(plan.drop.target_xy_cm[0] - sheet[0], plan.drop.target_xy_cm[1] - sheet[1]) > 3.0


# ---------------------------------------------------------------------------
# 같은 자리 계획 불가 반복 상한
# ---------------------------------------------------------------------------
def test_repeated_unplannable_spot_is_dropped_after_limit() -> None:
    notes: list[str] = []
    fake = SimpleNamespace(_note=notes.append)
    mem = _RoundMemory()
    yakult = _obj(2, "plastic", 9.6, 19.2, 4.1, 7.0, 8.4, "standing")
    spot = _spot_key(yakult)
    limit = int(OverhaulConfig.section("unplannable_retry")["max_plan_failures_per_spot"])
    for _ in range(limit - 1):
        OracleOrchestrator._count_plan_failure(fake, mem, spot, yakult)
    assert spot not in mem.missed_spots
    OracleOrchestrator._count_plan_failure(fake, mem, spot, yakult)
    assert spot in mem.missed_spots and notes


# ---------------------------------------------------------------------------
# D5 대시보드 정합: spot_key 자세 포함 · 확정 계획 표시
# ---------------------------------------------------------------------------
def test_ik_worker_spot_key_separates_postures() -> None:
    a = _obj(1, "plastic", 14.3, 13.5, 6.5, 7.2, 6.2, "standing")
    b = _obj(1, "plastic", 14.3, 13.5, 6.5, 7.2, 6.2, "lying")
    up = CupObservation(is_cup_like=True, posture="upright")
    ly = CupObservation(is_cup_like=True, posture="lying")
    assert BackgroundIKWorker.spot_key(a, up) != BackgroundIKWorker.spot_key(b, ly)
    assert BackgroundIKWorker.spot_key(a, up) != BackgroundIKWorker.spot_key(a, ly)
    assert BackgroundIKWorker.spot_key(a, up) == BackgroundIKWorker.spot_key(a, up)


def test_active_plan_summary_and_overlay_match_only_fresh_same_object() -> None:
    choco = _obj(6, "vinyl", 2.27, 10.89, 8.5, 12.0, 4.5, "flat_pouch", -60.6, "chocopie")
    plan = plan_pick_with_fallback(choco, [choco], PARK, SETTINGS, allow_rim_pinch=True)
    summary = active_plan_summary(plan)
    assert summary["strategy"] == "center_enclose" and summary["known_object"] == "chocopie"
    state: Dict[str, Any] = {"phase": "executing", "active_plan": summary, "age_s": 1.0}
    assert ActivePlanOverlay.match(state, choco) == summary
    assert ActivePlanOverlay.match({**state, "age_s": 999.0}, choco) is None
    assert ActivePlanOverlay.match({**state, "phase": "placed"}, choco) is None
    other = _obj(9, "paper", 2.27, 10.89, 4.0, 4.0, 3.0, "mound")
    assert ActivePlanOverlay.match(state, other) is None


def test_run_real_round_publishes_active_plan_to_live_state() -> None:
    from scripts.run_real_round import LiveVisionSession

    written: list[Dict[str, Any]] = []
    fake = SimpleNamespace(_write_state=written.append, profile="conservative", occupied_sheets={"paper"})
    LiveVisionSession.publish_active_plan(fake, {"track_id": 3, "material": "vinyl", "strategy": "center_enclose"})
    assert written and written[0]["phase"] == "executing" and written[0]["active_plan"]["track_id"] == 3


# ---------------------------------------------------------------------------
# D1.5 비전: 림 힌트 게이트 · 광선 재투영 · 요플레 세운 컵 되돌림
# ---------------------------------------------------------------------------
def test_rim_patch_gate_requires_valid_depth() -> None:
    assert RimPatchGate.hint({"valid_depth": False, "rim_world_xy_cm": [1.0, 2.0]}) is None
    assert RimPatchGate.hint({"valid_depth": True, "rim_world_xy_cm": [1.0, 2.0]}) == (1.0, 2.0)
    assert RimPatchGate.hint(None) is None


def test_ray_plane_reprojection_bias_matches_advice_and_flag_is_off() -> None:
    rp = RayPlaneReprojector()
    c = rp.c
    p = (float(c[0]) + 20.0, float(c[1]))  # 카메라 직하점에서 수평 20cm
    assert rp.bias_cm(p, 8.4) == pytest.approx(20.0 * 8.4 / float(c[2]), abs=1e-6)
    assert rp.bias_cm(p, 8.4) == pytest.approx(4.19, abs=0.01)
    assert RayPlaneReprojector.enabled() is False


def _square_cup_footprint(cx: float, cy: float, half: float, skew: float) -> list[list[float]]:
    return [[cx - half, cy - half], [cx + half + skew, cy - half - skew], [cx + half + skew, cy + half + skew],
            [cx - half, cy + half]]


def test_latent_upright_revert_overrides_small_taper_lying_only() -> None:
    cup = _obj(1, "plastic", -12.4, 12.3, 6.47, 7.17, 6.2, "lying")
    fp = _square_cup_footprint(cup.x_cm, cup.y_cm, 3.2, 0.3)
    plain = analyze_cup_observation(cup, fp, latent_posture="cup_upright_inv", red_ratio=0.0)
    reverted = analyze_cup_observation(cup, fp, latent_posture="cup_upright_inv", red_ratio=0.0,
                                       latent_upright_revert_max_asym_cm=1.2)
    assert plain.posture == "lying" and plain.taper_asym_cm < 1.2
    assert reverted.posture == "upright"
    strong = _square_cup_footprint(cup.x_cm, cup.y_cm, 3.2, 1.6)
    real_lying = analyze_cup_observation(cup, strong, latent_posture="cup_upright_inv", red_ratio=0.0,
                                         latent_upright_revert_max_asym_cm=1.2)
    assert real_lying.posture == "lying"  # 실제 누운 컵 비대칭(2cm대)은 되돌리지 않는다


_YOPLAIT_DIR = ROOT / "experiments" / "20261210_claude_yoplait"


@pytest.mark.skipif(not (_YOPLAIT_DIR / "after_raw.jpg").is_file(), reason="22:54 요플레 판 원본 프레임 없음")
@pytest.mark.parametrize("frame", ["after_raw.jpg", "before.jpg"])
def test_yoplait_on_sheet_stays_upright_in_real_frames(frame: str) -> None:
    cv2 = pytest.importorskip("cv2")
    from dofbot_hybrid.latent_classifier import build_latent_classifier
    from dofbot_hybrid.live_detector import LiveRibbonDetector

    clf = build_latent_classifier(load_json_config("vision.json"), mode="assist")
    if clf is None:
        pytest.skip("잠재 분류기 가중치 없음")
    from _ribbon_pose_pin import old_nadir_pose

    det = LiveRibbonDetector(state_judge=None, latent_classifier=clf, latent_mode="assist")
    det.reload_pose(old_nadir_pose())  # 22:54 사진은 2026-12-10 23:54 비스듬 재보정 이전(옛 직하방 보정) 사진
    batch = det.detect_frame(cv2.imread(str(_YOPLAIT_DIR / frame)), occupied_sheets=set(), use_state_judge=False)
    cups = [batch.cup_observations.get(o.track_id) for o in batch.objects if o.material == "plastic"]
    cups = [c for c in cups if c is not None and c.is_cup_like]
    assert cups and all(c.posture == "upright" for c in cups)


def test_overhaul_flags_default_off_where_review_required() -> None:
    for name in ("held_object_sweep", "multi_cylinder_obstacles", "vinyl_steep_wrist"):
        assert OverhaulConfig.enabled(name) is False, name
    # temp_buffer는 2026-12-12 교착 장면 근거로 켰다(orchestrator.json grasp_tamp_overhaul.temp_buffer._basis_20261212).
    assert OverhaulConfig.enabled("temp_buffer") is True
    # 2026-12-11 실기(야쿠르트 옆잡기 운반 중 세운 팩 충돌) 후 켬: 동적 운반 높이만.
    # 부착물 경로 검사는 같은 색종이 두 번째 플라스틱 인접 놓기까지 막아(test_grasp_strategy 다중 플라스틱) 다시 끔.
    assert OverhaulConfig.enabled("dynamic_carry_height") is True
    assert OverhaulConfig.enabled("finger_path_check") is True

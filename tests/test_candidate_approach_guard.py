"""후보 단위 대상 접근 가드(2026-12-11 Codex 6종 검토 공통 P0).

가드가 `plan_pick` 사후에만 있으면 Task1 이름 경로를 건너뛰고, 걸리면 다음 IK 후보 대신 전략 전체를 버린다.
이제 후보 평가(`_evaluate_candidate`) 안에서 검사해 이름 경로에도 적용되고 다음 후보로 넘어가야 한다.
"""

import pytest

from dofbot_hybrid import ik_pair_solver
from dofbot_hybrid.plan_types import PlanError, RepositionRequired
from dofbot_hybrid.orchestrator import load_orchestrator_settings, plan_pick_with_fallback
from dofbot_hybrid.vision_bridge import DetectedObject


def _standing_pack() -> DetectedObject:
    # 실기 20261211_184506_paper 대상(서 있는 보라 종이팩, Task1 이름 경로)
    return DetectedObject(
        track_id=3, material="paper", confidence=0.87, x_cm=7.07, y_cm=19.54, width_cm=3.5, length_cm=5.0,
        height_cm=12.0, source="yolo_v10", posture="standing", grasp_yaw_deg=144.0,
        known_object="paper_pack", kind="carton",
    )


def test_named_task1_path_runs_guard_and_falls_through_to_next_candidate(monkeypatch) -> None:
    settings = load_orchestrator_settings()
    pack = _standing_pack()
    calls = []

    def fake_violation(plan, target, spec=None, cup_obs=None):
        calls.append(tuple(st.servo_deg for st in plan.steps))
        return "테스트 거부" if len(calls) == 1 else None

    monkeypatch.setattr(ik_pair_solver.TargetApproachGuard, "violation", staticmethod(fake_violation))
    plan = plan_pick_with_fallback(pack, [pack], settings.park_pose_deg, settings,
                                   allow_rim_pinch=True, allow_reposition=False)
    assert len(calls) >= 2, "이름 경로 후보 평가에서 가드가 불려야 한다"
    approach = tuple(st.servo_deg for st in plan.steps if st.phase == "approach")
    # 채택 계획은 가드가 통과시킨 뒤 후보(2번째 이후 호출)여야 한다. 넓은 열림 수평 옆잡기(J5 90° 단일)에서는
    # 다음 IK 후보의 접근 자세가 첫 후보와 같을 수 있어 값 비교 대신 '통과한 호출' 소속을 본다.
    assert approach in calls[1:], "거부되지 않은 후보로 넘어가야 한다"


def test_guard_violation_raises_plan_error_inside_candidate(monkeypatch) -> None:
    settings = load_orchestrator_settings()
    pack = _standing_pack()
    monkeypatch.setattr(ik_pair_solver.TargetApproachGuard, "violation",
                        staticmethod(lambda *a, **k: "항상 거부"))
    with pytest.raises((PlanError, RepositionRequired)):
        plan_pick_with_fallback(pack, [pack], settings.park_pose_deg, settings,
                                allow_rim_pinch=True, allow_reposition=False)


def test_diagonal_standing_pack_uses_rotated_side_j5() -> None:
    """2026-12-11 19:23 실기: 사선 세운 팩(-10.1,19.8)이 J5 90° 고정 측면 폭 초과로 계획 불가 → 제한 회전 J5 허용."""
    from dofbot_hybrid.kinematics import servo_to_real

    settings = load_orchestrator_settings()
    pack = DetectedObject(
        track_id=1, material="paper", confidence=0.99, x_cm=-10.13, y_cm=19.76, width_cm=3.5, length_cm=5.0,
        height_cm=12.0, source="yolo_v10", posture="standing", grasp_yaw_deg=80.0,
        known_object="paper_pack", kind="carton",
    )
    plan = plan_pick_with_fallback(pack, [pack], settings.park_pose_deg, settings,
                                   allow_rim_pinch=True, allow_reposition=False)
    assert plan.strategy_primitive == "side_enclose"
    closed = [st for st in plan.steps if st.label == "집게 닫기"][0]
    j5_real = float(servo_to_real(closed.servo_deg)[4])
    # 2026-12-11 21시 사용자 지시: 넓게 벌려(J6 10°) 수평(J5 90°)으로 잡는다. 넓은 열림이 꺼지면 제한 회전 J5.
    from dofbot_hybrid import pack_axis_grasp
    from dofbot_hybrid.grasp_policies import PaperPackPolicy
    if pack_axis_grasp.enabled_for(pack):
        # 2026-12-12 축 관통 감싸기(기울여 좌우 감싸기)가 세운 팩 옆잡기를 대체했다 — 수평 J5 90° 기대는 꺼졌을 때만.
        assert str(plan.plan_note).startswith("세운 팩 축 관통"), plan.plan_note
    elif PaperPackPolicy.task1_side_wide_open() is not None:
        assert abs(j5_real - 90.0) <= 0.5
    else:
        assert 0.5 < abs(j5_real - 90.0) <= 55.0 + 1e-6


def test_far_diagonal_standing_pack_prefers_side_over_top() -> None:
    """2026-12-11 20:43 실기: (10.95,21.5) yaw 45° 세운 포도 팩을 위에서 집다 빈손 2회 → 앞(옆)으로 집어야 한다."""
    settings = load_orchestrator_settings()
    for yaw in (45.0, 90.0):
        pack = DetectedObject(
            track_id=3, material="paper", confidence=0.95, x_cm=10.95, y_cm=21.5, width_cm=3.5, length_cm=5.0,
            height_cm=12.0, source="yolo_v10", posture="standing", grasp_yaw_deg=yaw,
            known_object="paper_pack", kind="carton",
        )
        plan = plan_pick_with_fallback(pack, [pack], settings.park_pose_deg, settings,
                                       allow_rim_pinch=True, allow_reposition=False)
        assert plan.strategy_primitive == "side_enclose", yaw

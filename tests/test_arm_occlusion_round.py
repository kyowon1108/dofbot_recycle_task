"""실기 라운드의 대기 자세 관측 계약을 가짜 장치로 실행한다."""

from types import SimpleNamespace

import numpy as np
import pytest

from dofbot_hybrid.config import load_arm_limits
from dofbot_hybrid.live_detector import DetectionBatch
from dofbot_hybrid.perception.arm_masker import RobotArmMasker
from dofbot_hybrid.perception.nadir_geometry import VirtualNadirProjector
from dofbot_hybrid.vision_bridge import DetectedObject
from scripts import run_real_round as round_script


class _Frames:
    decision_frames = 1
    state_judge_enabled = False

    def __init__(self, batch: DetectionBatch) -> None:
        self.batch = batch
        self.frames = 0
        self.detections = 0

    def grab_frame(self, _url: str, *, timeout_s: float = 5.0) -> np.ndarray:
        assert timeout_s > 0
        self.frames += 1
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def detect(self, _frame: np.ndarray, **_kwargs) -> DetectionBatch:
        self.detections += 1
        return self.batch

    def reset_history(self) -> None:
        pass


@pytest.fixture(scope="module")
def masker() -> RobotArmMasker:
    return RobotArmMasker(VirtualNadirProjector())


def _obj(tid: int, x: float, y: float, material: str = "paper") -> DetectedObject:
    return DetectedObject(tid, material, .91, x, y, 3., 4., 3.5, "test", "lying", 0.)


def _session(masker: RobotArmMasker, states, batch: DetectionBatch, write_state_fn=lambda _state: None):
    park = load_arm_limits()["park_pose_deg"]
    gate = round_script.ParkedObservationGate(lambda: next(states), park, masker)
    cam = _Frames(batch)
    return round_script.LiveVisionSession(cam, cam_url="", profile="conservative", max_picks=1,
                                         use_depth=False, park_gate=gate, write_state_fn=write_state_fn), cam


@pytest.mark.parametrize("actual,busy", [(None, False), ([90.] * 6, False), (load_arm_limits()["park_pose_deg"], True)])
def test_pick_frame_is_not_requested_when_park_is_not_confirmed(masker, actual, busy) -> None:
    session, camera = _session(masker, iter([(actual, busy)]), DetectionBatch([], {}, {}))
    with pytest.raises(round_script.ParkedObservationError):
        session._grab_parked_frame()
    assert camera.frames == 0


def test_frame_is_discarded_when_arm_leaves_park_during_capture(masker) -> None:
    states = iter([(load_arm_limits()["park_pose_deg"], False), ([90.] * 6, False)])
    session, camera = _session(masker, states, DetectionBatch([], {}, {}))
    with pytest.raises(round_script.ParkedObservationError):
        session._grab_parked_frame()
    assert camera.frames == 1 and camera.detections == 0


def test_park_check_excludes_target_in_real_projected_arm_area(masker) -> None:
    park = load_arm_limits()["park_pose_deg"]
    silhouette = masker.fk_silhouette(park).core & masker.projector.work_mask
    ys, xs = np.where(silhouette)
    xy = masker.projector.nadir_pts_to_robot_xy(np.array([[np.median(xs), np.median(ys)]]))[0]
    covered = _obj(1, float(xy[0]), float(xy[1]))
    visible = _obj(2, 10.0, 18.0)
    session, _ = _session(masker, iter([(park, False)] * 2), DetectionBatch([covered, visible], {}, {}))

    scene = session()

    assert {o.track_id for o in scene} == {1, 2}
    assert session.park_hidden_tracks == {1}


def test_verified_park_reobservation_replaces_old_origin_in_map(masker, monkeypatch) -> None:
    monkeypatch.setattr(round_script.time, "sleep", lambda _delay: None)
    park = load_arm_limits()["park_pose_deg"]
    origin = _obj(1, 10.0, 18.0)
    placed = _obj(9, -0.1, 23.4)  # 종이(파랑) 색종이 중심(configs/sheets_5cm.json): 성공은 자기 색종이 안이어야 한다
    batch = DetectionBatch([placed], {}, {})
    session, _ = _session(masker, iter([(park, False)] * 2), batch)
    session.latest_batch = DetectionBatch([origin], {}, {})
    plan = SimpleNamespace(target=origin, drop=SimpleNamespace(target_xy_cm=(-0.1, 23.4)),
                           grasp_tip_cm=(10.0, 18.0, 2.0), strategy_primitive="center_enclose")

    assert session.after_pick_check(plan)
    assert session.latest_batch is not None and session.latest_batch.objects == [placed]
    assert session.occupied_sheets == {"paper"}


def test_round_map_freezes_previous_geometry_without_returning_it_as_a_pick_candidate(masker) -> None:
    park = load_arm_limits()["park_pose_deg"]
    gate = round_script.ParkedObservationGate(lambda: (park, False), park, masker)
    gate.require_park(None)
    stable = _obj(1, 10.0, 18.0)
    warped = _obj(7, 9.0, 18.0)
    gate.update_map(DetectionBatch([stable], {}, {}), [stable])
    ys, xs = np.where(masker.fk_silhouette(park).core & masker.projector.work_mask)
    x, y = np.median(xs), np.median(ys)
    contaminated_nadir = np.array([[x-20, y-20], [x+20, y-20], [x+20, y+20], [x-20, y+20]])
    contaminated_raw = masker.projector.nadir_poly_to_fisheye_px(contaminated_nadir).tolist()
    dirty = DetectionBatch([warped], {}, {}, masks_px={7: contaminated_raw})

    fixed, hidden, frozen = gate.update_map(dirty, [warped])

    assert fixed.objects == [stable]
    assert frozen == {1: "arm_mask_overlap"} and stable.track_id in hidden


def test_origin_relabel_is_not_absence() -> None:
    origin = _obj(1, 10.0, 18.0)
    relabeled = _obj(7, 10.0, 18.0, "vinyl")
    assert round_script._origin_still_present(DetectionBatch([relabeled], {}, {}), origin, None)


def test_origin_close_to_sheet_does_not_count_as_a_success_without_leaving() -> None:
    origin = _obj(1, 10.0, 18.0)
    plan = SimpleNamespace(target=origin, drop=SimpleNamespace(target_xy_cm=(11.0, 22.0)))
    unchanged = DetectionBatch([origin], {}, {})

    verified, _ = round_script._evaluate_after_pick(unchanged, plan, unchanged)

    assert not verified


def test_adjacent_drop_outside_own_sheet_is_not_success() -> None:
    """2026-12-11 Codex 검토 공통 P0: 인접 놓기 목표 근처에 있어도 자기 색종이 밖이면 성공이 아니다."""
    origin = _obj(1, 10.0, 18.0)
    adjacent = _obj(9, 3.9, 23.4)  # 종이 색종이 중심에서 4.0cm(반변 2.5 + 여유 0.5 = 3.0 밖)
    plan = SimpleNamespace(target=origin, drop=SimpleNamespace(target_xy_cm=(3.9, 23.4)))
    verified, reason = round_script._evaluate_after_pick(DetectionBatch([adjacent], {}, {}), plan, None)
    assert not verified, reason


def test_center_inside_own_sheet_is_success_even_if_drop_target_differs() -> None:
    origin = _obj(1, 10.0, 18.0)
    placed = _obj(9, 0.9, 22.6)  # 종이 색종이 안(1.0, -0.8cm)
    plan = SimpleNamespace(target=origin, drop=SimpleNamespace(target_xy_cm=(5.0, 23.4)))
    verified, reason = round_script._evaluate_after_pick(DetectionBatch([placed], {}, {}), plan, None)
    assert verified, reason


def test_cleared_after_drop_counts_as_success() -> None:
    """2026-12-12 사용자 결정: 놓은 뒤 사람이 치워 판 어디에도 안 보이면 성공(색종이 점유로는 표시하지 않음)."""
    origin = _obj(1, 10.0, 18.0)
    other = _obj(2, -8.0, 12.0, "vinyl")
    plan = SimpleNamespace(target=origin, drop=SimpleNamespace(target_xy_cm=(-0.1, 23.4)))
    verified, reason = round_script._evaluate_after_pick(
        DetectionBatch([other], {}, {}), plan, DetectionBatch([origin, other], {}, {}),
    )
    assert verified, reason
    assert reason.startswith(round_script.CLEARED_REASON_PREFIX)


def test_dropped_elsewhere_on_mat_is_not_cleared_success() -> None:
    """운반 중 매트 위 다른 곳에 떨어지면(직전 장면에 없던 새 검출) 치워짐 성공으로 치지 않는다."""
    origin = _obj(1, 10.0, 18.0)
    other = _obj(2, -8.0, 12.0, "vinyl")
    fallen = _obj(7, 5.0, 14.0)
    plan = SimpleNamespace(target=origin, drop=SimpleNamespace(target_xy_cm=(-0.1, 23.4)))
    verified, reason = round_script._evaluate_after_pick(
        DetectionBatch([other, fallen], {}, {}), plan, DetectionBatch([origin, other], {}, {}),
    )
    assert not verified, reason
    assert "new_elsewhere" in reason

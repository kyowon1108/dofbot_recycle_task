"""대시보드 3D 지도 표시 흔들림 억제(2026-12-11) 회귀 시험."""
from dofbot_hybrid.dashboard.display_stabilizer import DisplayStabilizer

CFG = dict(enabled=True, hold_xy_cm=1.0, hold_yaw_deg=10.0, confirm_frames=3, match_cm=3.0)


def _o(x, y, h=5.0, yaw=90.0, tid=3, mat="paper", post="lying"):
    return dict(track_id=tid, material=mat, x_cm=x, y_cm=y, height_cm=h, object_yaw_deg=yaw, posture=post,
                width_cm=3.5, length_cm=12.0, footprint_cm=[[x, y]])


def test_small_jitter_is_held_and_large_move_passes() -> None:
    st = DisplayStabilizer(CFG)
    st.apply([_o(-1.0, 24.0)])
    held = st.apply([_o(-0.6, 24.7)])[0]  # 0.8cm 흔들림 → 직전 값 유지
    assert (held["x_cm"], held["y_cm"], held["footprint_cm"]) == (-1.0, 24.0, [[-1.0, 24.0]])
    moved = st.apply([_o(3.0, 24.0)])[0]  # 4cm 이동 → 그대로 반영
    assert moved["x_cm"] == 3.0


def test_height_flip_needs_consecutive_frames_and_yaw_symmetry() -> None:
    st = DisplayStabilizer(CFG)
    st.apply([_o(0, 20, h=5.0, yaw=176.0)])
    assert st.apply([_o(0, 20, h=3.5, yaw=2.0)])[0]["height_cm"] == 5.0  # 1회: 유지, 176↔2는 6° 차이라 유지
    assert st.apply([_o(0, 20, h=5.0)])[0]["height_cm"] == 5.0
    for _ in range(2):
        assert st.apply([_o(0, 20, h=3.5)])[0]["height_cm"] == 5.0
    assert st.apply([_o(0, 20, h=3.5)])[0]["height_cm"] == 3.5  # 3회 연속이면 바뀜


def test_new_track_id_matches_nearest_same_material() -> None:
    st = DisplayStabilizer(CFG)
    st.apply([_o(5.0, 15.0, tid=1)])
    out = st.apply([_o(5.4, 15.2, tid=9)])[0]
    assert (out["x_cm"], out["y_cm"], out["track_id"]) == (5.0, 15.0, 9)

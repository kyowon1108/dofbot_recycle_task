"""대시보드 `_vision_payload`의 팔 상태 전달·실행 상태 신뢰 정책 통합 테스트."""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from dofbot_hybrid.perception.base import SceneDetector


class _ArmAwareDetector(SceneDetector):
    """`supports_arm_mask=True` 검출기 대역: 받은 인자를 기록하고 빈 배치를 돌려준다."""

    supports_arm_mask = True
    name = "open_world"
    latent_classifier = None

    def __init__(self) -> None:
        self.calls = []

    @property
    def calib_dict(self):
        return {"c_rob": [0.0, 0.0, 40.0]}

    def save_debug_overlay(self, *_a, **_k):
        return None

    def grab_frame(self, *_a, **_k):
        return np.zeros((972, 1296, 3), dtype=np.uint8)

    def detect(self, frame_bgr, *, occupied_sheets=None, use_state_judge=True, fast_only=None,
               arm_joints_deg=None, arm_busy=False):
        self.calls.append(dict(occupied_sheets=occupied_sheets, fast_only=fast_only,
                               arm_joints_deg=arm_joints_deg, arm_busy=arm_busy))
        return SimpleNamespace(objects=[], boxes_px={}, masks_px={}, footprints_cm={}, grasp_axes_px={}, overlaps={},
                               cup_observations={}, latent_results={}, latent_notes=["n"], sheet_filter_notes=["유령 기각 #3"])


class _LegacyDetector(_ArmAwareDetector):
    """팔 인자를 모르는 구형 검출기(기존 시그니처)."""

    supports_arm_mask = False

    def detect(self, frame_bgr, *, occupied_sheets=None, use_state_judge=True, fast_only=None):  # type: ignore[override]
        self.calls.append(dict(occupied_sheets=occupied_sheets, fast_only=fast_only))
        return super().detect(frame_bgr, occupied_sheets=occupied_sheets, fast_only=fast_only)


def _srv(det):
    return SimpleNamespace(
        _vision_lock=threading.Lock(),
        _vision_cache=None,
        _vision_ts=0.0,
        vision_ttl_s=1.2,
        enable_vision=True,
        vision_fast_only=True,
        _detector=det,
        cam_base_url="http://127.0.0.1:59991",
        robot_base_url="http://127.0.0.1:59992",
    )


class TestDashboardArmVision(unittest.TestCase):
    def _payload(self, det, run_state, robot, snapshot=None):
        from dofbot_hybrid.dashboard import server as srv_mod

        handler = srv_mod.DashboardHandler.__new__(srv_mod.DashboardHandler)
        handler._read_live_run_state = lambda: run_state
        handler._live_run_snapshot = lambda _rs: snapshot  # 디스크의 실기 스냅샷과 무관하게(밀폐) 시험한다.
        with mock.patch.object(srv_mod, "fetch_robot_state", return_value=robot):
            return handler._vision_payload(_srv(det), force=True)

    def test_arm_state_forwarded_and_done_run_state_not_trusted(self) -> None:
        det = _ArmAwareDetector()
        robot = {"online": True, "actual_deg": [90.0, 120.0, 30.0, 20.0, 90.0, 40.0], "busy": True}
        run_state = {"phase": "done", "occupied_sheets": ["vinyl"], "updated_at_epoch": time.time(), "age_s": 1.0}
        payload = self._payload(det, run_state, robot)
        self.assertTrue(payload["ok"], payload.get("reason"))
        call = det.calls[-1]
        self.assertEqual(call["arm_joints_deg"], [90.0, 120.0, 30.0, 20.0, 90.0, 40.0])
        self.assertTrue(call["arm_busy"])
        self.assertIsNone(call["occupied_sheets"])  # 끝난 판의 점유 색종이는 무시
        self.assertTrue(payload["arm_busy"])
        self.assertEqual(payload["arm_mask_mode"], "fk+visual")
        self.assertIn("비활성", payload["occupied_sheets_trust"])
        self.assertEqual(payload["sheet_filter_notes"], ["유령 기각 #3"])

    def test_active_fresh_run_state_is_used_and_offline_robot_gives_visual_only(self) -> None:
        det = _ArmAwareDetector()
        robot = {"online": False, "actual_deg": None, "busy": False}
        run_state = {"phase": "detect", "occupied_sheets": ["paper"], "age_s": 4.0}
        payload = self._payload(det, run_state, robot)
        call = det.calls[-1]
        self.assertEqual(call["occupied_sheets"], {"paper"})
        self.assertIsNone(call["arm_joints_deg"])
        self.assertFalse(call["arm_busy"])
        self.assertEqual(payload["arm_mask_mode"], "visual")
        self.assertEqual(payload["occupied_sheets_used"], ["paper"])

    def test_live_run_snapshot_is_rendered_without_camera_or_model_calls(self) -> None:
        """2026-12-12 사용자 지시: 실기 중 대시보드는 실기 판정을 그리기만 한다(카메라 재요청·검출 0회)."""

        class _NoCallDetector(_ArmAwareDetector):
            def grab_frame(self, *_a, **_k):
                raise AssertionError("실기 중 카메라를 다시 부르면 안 된다")

        det = _NoCallDetector()
        batch = _ArmAwareDetector().detect(None)
        snapshot = {"epoch": 123.0, "backend": "yolo_clip", "frame": np.zeros((972, 1296, 3), dtype=np.uint8), "batch": batch}
        run_state = {"phase": "detect", "occupied_sheets": [], "age_s": 2.0}
        payload = self._payload(det, run_state, {"online": False, "actual_deg": None, "busy": False}, snapshot=snapshot)
        self.assertTrue(payload["ok"], payload.get("reason"))
        self.assertEqual(det.calls, [])
        self.assertEqual(payload["render_source"], "live_run")
        self.assertEqual(payload["live_backend"], "yolo_clip")

    def test_legacy_detector_without_arm_kwargs_still_works(self) -> None:
        det = _LegacyDetector()
        robot = {"online": True, "actual_deg": [90.0] * 6, "busy": False}
        payload = self._payload(det, None, robot)
        self.assertTrue(payload["ok"], payload.get("reason"))
        self.assertEqual(payload["arm_mask_mode"], "off")
        self.assertNotIn("arm_joints_deg", det.calls[0])

    def test_robot_state_exception_does_not_break_vision(self) -> None:
        from dofbot_hybrid.dashboard import server as srv_mod

        det = _ArmAwareDetector()
        handler = srv_mod.DashboardHandler.__new__(srv_mod.DashboardHandler)
        handler._read_live_run_state = lambda: None
        handler._live_run_snapshot = lambda _rs: None
        with mock.patch.object(srv_mod, "fetch_robot_state", side_effect=RuntimeError("timeout")):
            payload = handler._vision_payload(_srv(det), force=True)
        self.assertTrue(payload["ok"], payload.get("reason"))
        self.assertFalse(payload["arm_busy"])
        self.assertIsNone(det.calls[-1]["arm_joints_deg"])


if __name__ == "__main__":
    unittest.main()

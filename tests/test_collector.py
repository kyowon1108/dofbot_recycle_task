"""Track C (Stage 5) 단위·계약 시험: collector.py 5대 스키마 보강 + 비동기 저장 + recording.py 연동."""

from __future__ import annotations

import json
import pickle
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dofbot_hybrid.collector import (  # noqa: E402
    EpisodeRecorder,
    StepFrame,
    load_episode,
)
from dofbot_hybrid.orch_settings import load_orchestrator_settings  # noqa: E402
from dofbot_hybrid.recording import RecordStats, _PhaseTicker, rec_finish, rec_start  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402


def _make_dummy_plan() -> SimpleNamespace:
    target = DetectedObject(
        track_id=7,
        material="paper",
        confidence=0.92,
        x_cm=2.5,
        y_cm=16.0,
        width_cm=4.0,
        length_cm=5.0,
        height_cm=0.5,
        source="yolo_v10",
        posture="flat",
        grasp_yaw_deg=15.0,
    )
    grasp = SimpleNamespace(signed_tilt_deg=12.5, shoulder_load=0.45)
    drop = SimpleNamespace(target_xy_cm=(-10.0, 14.0))
    return SimpleNamespace(
        target=target,
        neighbors=(SimpleNamespace(), SimpleNamespace()),
        strategy_primitive="center_enclose",
        profile="conservative",
        grasp_pad_z_cm=1.2,
        open_deg=40.0,
        close_deg=122.0,
        grasp=grasp,
        drop=drop,
    )


class _FakeArm:
    def __init__(self) -> None:
        self.calls = 0

    def read_state(self):
        self.calls += 1
        return [10.0, 20.0, 30.0, 40.0, 90.0, 40.0]


class _FakeFrames:
    def __init__(self, frames):
        self._frames = list(frames)
        self._idx = 0

    def grab(self):
        if self._idx < len(self._frames):
            pair = self._frames[self._idx]
            self._idx += 1
            return pair
        return self._frames[-1]


class TestCollectorSchemaAndAsync(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="collector_t_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_stepframe_v1_v2_backward_compat(self) -> None:
        # 1) v2 dict without the 3 new fields
        v2_dict = {
            "t_mono": 1.25,
            "state_deg": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "action_deg": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            "top_jpeg": b"top",
            "wrist_jpeg": b"wrist",
            "phase": "grasp",
            "frame_index": 3,
        }
        sf_v2 = StepFrame.from_any(v2_dict)
        self.assertEqual(sf_v2.attempt_index, 0)
        self.assertEqual(sf_v2.step_label, "")
        self.assertTrue(sf_v2.wrist_is_fresh)
        d = sf_v2.to_dict()
        self.assertEqual(d["attempt_index"], 0)
        self.assertEqual(d["step_label"], "")
        self.assertTrue(d["wrist_is_fresh"])

        # 2) v1 pickled StepFrame object whose __dict__ lacks the 3 new fields
        legacy_obj = StepFrame(t_mono=2.0, state_deg=[0.0] * 6, action_deg=[1.0] * 6, phase="run", frame_index=-1)
        for attr in ("attempt_index", "step_label", "wrist_is_fresh"):
            legacy_obj.__dict__.pop(attr, None)

        ep_dir = self.tmp / "v1_ep"
        ep_dir.mkdir(parents=True)
        (ep_dir / "meta.json").write_text(json.dumps({"schema": "dofbot_real_raw_v1"}), encoding="utf-8")
        with (ep_dir / "frames.pkl").open("wb") as fh:
            pickle.dump([legacy_obj, v2_dict], fh)

        _, loaded = load_episode(ep_dir)
        self.assertEqual(loaded[0].phase, "run")
        self.assertEqual(loaded[0].attempt_index, 0)
        self.assertEqual(loaded[0].step_label, "")
        self.assertTrue(loaded[0].wrist_is_fresh)
        self.assertIn("wrist_is_fresh", loaded[0].__dict__)
        self.assertEqual(loaded[1].phase, "grasp")
        self.assertEqual(loaded[1].attempt_index, 0)

    def test_wrist_is_fresh_and_camera_health(self) -> None:
        rec = EpisodeRecorder(out_dir=self.tmp / "raw", fps=10)
        rec.start("paper", episode_id="cam_health")
        rec.set_phase("approach")

        # wrist sequence: A, A, A, None, B, B, C
        # top sequence:   T1, T1, T2, T2, T2, T3, T3 -> unique=3, max_stale_run=2
        top_seq = [b"T1", b"T1", b"T2", b"T2", b"T2", b"T3", b"T3"]
        wrist_seq = [b"A", b"A", b"A", None, b"B", b"B", b"C"]
        for i, (t_b, w_b) in enumerate(zip(top_seq, wrist_seq)):
            rec.record_step([float(i)] * 6, [float(i)] * 6, top_jpeg=t_b, wrist_jpeg=w_b)

        ep_dir = rec.finish(success=True)
        meta, steps = load_episode(ep_dir)

        self.assertEqual(
            [s.wrist_is_fresh for s in steps],
            [True, False, False, True, True, False, True],
        )
        self.assertEqual(
            meta["camera_health"],
            {
                "unique_frames": {"top": 3, "wrist": 3},
                "max_stale_run": {"top": 2, "wrist": 2},
            },
        )

    def test_attempt_index_and_step_label_across_regrasp(self) -> None:
        rec = EpisodeRecorder(out_dir=self.tmp / "raw", fps=10)
        rec.start("vinyl", episode_id="regrasp_ep")

        rec.set_phase("approach")
        rec.set_attempt(0, "pregrasp")
        rec.record_step([0.0] * 6, [0.0] * 6)

        rec.set_phase("grasp")
        rec.set_attempt(0, "close_1")
        rec.record_step([1.0] * 6, [1.0] * 6)

        rec.set_attempt(1, "regrasp_close")
        rec.record_step([2.0] * 6, [2.0] * 6)

        rec.set_phase("lift")
        rec.set_attempt(1, "lift_up")
        rec.record_step([3.0] * 6, [3.0] * 6)

        ep_dir = rec.finish(success=True)
        _, steps = load_episode(ep_dir)
        self.assertEqual(
            [(s.phase, s.attempt_index, s.step_label) for s in steps],
            [
                ("approach", 0, "pregrasp"),
                ("grasp", 0, "close_1"),
                ("grasp", 1, "regrasp_close"),
                ("lift", 1, "lift_up"),
            ],
        )

        # Next episode must reset attempt_index and step_label
        rec.start("paper", episode_id="fresh_ep")
        rec.set_phase("approach")
        rec.record_step([0.0] * 6, [0.0] * 6)
        _, fresh_steps = load_episode(rec.finish(success=True))
        self.assertEqual((fresh_steps[0].attempt_index, fresh_steps[0].step_label), (0, ""))

    def test_set_episode_meta_and_rec_start_isolation(self) -> None:
        rec = EpisodeRecorder(out_dir=self.tmp / "raw", fps=10)
        plan = _make_dummy_plan()
        stats = RecordStats()
        ok = rec_start(rec, plan, stats)
        self.assertTrue(ok)
        self.assertTrue(stats.enabled)

        rec.set_phase("grasp")
        rec.record_step([1.0] * 6, [2.0] * 6)
        rec.set_episode_meta(
            outcome="success",
            regrasp_history=[{"attempt": 0, "empty": True}, {"attempt": 1, "empty": False}],
            settled_acks=["grasp_close", "drop_open"],
        )
        ep_dir = rec.finish(success=True, note="ok")
        meta, _ = load_episode(ep_dir)

        self.assertEqual(meta["target_obs"]["material"], "paper")
        self.assertEqual(meta["target_obs"]["track_id"], 7)
        self.assertEqual(meta["plan_meta"]["strategy_primitive"], "center_enclose")
        self.assertEqual(meta["plan_meta"]["profile"], "conservative")
        self.assertEqual(meta["plan_meta"]["grasp_pad_z_cm"], 1.2)
        self.assertEqual(meta["plan_meta"]["open_deg"], 40.0)
        self.assertEqual(meta["plan_meta"]["close_deg"], 122.0)
        self.assertEqual(meta["plan_meta"]["grasp_signed_tilt_deg"], 12.5)
        self.assertEqual(meta["plan_meta"]["grasp_shoulder_load"], 0.45)
        self.assertEqual(meta["plan_meta"]["n_neighbors"], 2)
        self.assertEqual(meta["plan_meta"]["drop_target_xy_cm"], [-10.0, 14.0])
        self.assertEqual(meta["outcome"], "success")
        self.assertEqual(len(meta["regrasp_history"]), 2)
        self.assertEqual(meta["settled_acks"], ["grasp_close", "drop_open"])

        # Isolated failure inside set_episode_meta must NOT prevent rec_start from succeeding
        bad_rec = EpisodeRecorder(out_dir=self.tmp / "raw2", fps=10)
        stats2 = RecordStats()
        with mock.patch.object(bad_rec, "set_episode_meta", side_effect=RuntimeError("meta boom")):
            self.assertTrue(rec_start(bad_rec, plan, stats2))
        self.assertTrue(stats2.enabled)
        self.assertEqual(stats2.errors, 1)
        bad_rec.discard()

    def test_finish_async_flush_pending_and_conflict(self) -> None:
        rec = EpisodeRecorder(out_dir=self.tmp / "raw_async", fps=10)

        write_started = threading.Event()
        allow_finish = threading.Event()
        from dofbot_hybrid import collector as collector_mod

        orig_write = collector_mod._write_episode_files

        def slow_write(ep_dir, buf_snap, meta_dict):
            write_started.set()
            allow_finish.wait(timeout=5.0)
            return orig_write(ep_dir, buf_snap, meta_dict)

        with mock.patch.object(collector_mod, "_write_episode_files", side_effect=slow_write):
            rec.start("paper", episode_id="ep_async_1")
            rec.set_phase("approach")
            rec.record_step([1.0] * 6, [1.5] * 6, top_jpeg=b"t1", wrist_jpeg=b"w1")
            rec.set_episode_meta(outcome="async_ok")

            t0 = time.monotonic()
            ep1_dir = rec.finish_async(success=True, note="fast_return")
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.2)
            # Buffer must be immediately cleared so next episode starts right away
            self.assertIsNone(rec._buf)
            self.assertIsNone(rec.current_phase)

            self.assertTrue(write_started.wait(timeout=2.0))

            # Conflict check while ep_async_1 is still pending in background thread
            rec.start("vinyl", episode_id="ep_async_1")
            rec.set_phase("grasp")
            rec.record_step([2.0] * 6, [2.5] * 6)
            with self.assertRaises(FileExistsError):
                rec.finish_async(success=True)

            # Rename resolves conflict and succeeds even while ep_async_1 is still blocked
            rec.rename_episode("ep_async_2")
            ep2_dir = rec.finish_async(success=False, note="second")
            self.assertIsNone(rec._buf)

            allow_finish.set()
            rec.flush_pending(timeout=5.0)

        meta1, steps1 = load_episode(ep1_dir)
        meta2, steps2 = load_episode(ep2_dir)
        self.assertTrue(meta1["success"])
        self.assertEqual(meta1["outcome"], "async_ok")
        self.assertEqual(len(steps1), 1)
        self.assertFalse(meta2["success"])
        self.assertEqual(len(steps2), 1)
        self.assertEqual(list(ep1_dir.glob("*.tmp")), [])
        self.assertEqual(list(ep2_dir.glob("*.tmp")), [])

    def test_ticker_and_rec_finish_async_plus_wrist_stale_warning(self) -> None:
        settings = load_orchestrator_settings()
        rec = EpisodeRecorder(out_dir=self.tmp / "raw_rec", fps=50)
        plan = _make_dummy_plan()
        stats = RecordStats()
        self.assertTrue(rec_start(rec, plan, stats))

        # 25 frames with identical wrist bytes -> unique_frames["wrist"] == 1 <= 2
        arm = _FakeArm()
        frames = _FakeFrames([(b"top_0", b"same_wrist")] + [(f"top_{i}".encode(), b"same_wrist") for i in range(1, 25)])
        ticker = _PhaseTicker(rec, arm, frames, settings, stats, "approach", [0.0] * 6)

        # Verify 2-arg backward compatibility AND keyword step_label / attempt_index
        ticker.set_target("approach", [1.0] * 6)
        ticker._tick()
        ticker.set_target("grasp", [2.0] * 6, step_label="close_1", attempt_index=1)
        for _ in range(21):
            ticker._tick()

        self.assertGreaterEqual(stats.frames, 20)
        rec_finish(rec, stats, None, success=True, note="done", async_write=True)
        rec.flush_pending(timeout=5.0)

        self.assertIsNotNone(stats.episode_dir)
        self.assertTrue(stats.warnings)
        meta, steps = load_episode(Path(stats.episode_dir))
        self.assertIn("정체", meta["note"])
        self.assertEqual(steps[0].attempt_index, 0)
        self.assertEqual(steps[0].step_label, "")
        self.assertEqual(steps[1].attempt_index, 1)
        self.assertEqual(steps[1].step_label, "close_1")
        self.assertEqual(meta["camera_health"]["unique_frames"]["wrist"], 1)


if __name__ == "__main__":
    unittest.main()

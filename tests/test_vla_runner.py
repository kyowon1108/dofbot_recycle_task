"""VLARunner 및 train_smolvla_colab 옵션 3 스키마 호환성 오프라인 테스트."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from dofbot_hybrid.safety import Obstacle  # noqa: E402
from dofbot_hybrid.vla_runner import (  # noqa: E402
    PolicyActionResult,
    VLARunner,
    _ensure_smolvla_compat,
    _to_chw_float_tensor,
)
from train_smolvla_colab import (  # noqa: E402
    RENAME_SMOLVLA,
    build_train_command,
    prepare_data,
    validate_dataset_schema,
)


class _FakePolicy:
    def __init__(self, config, action_vec):
        self.config = config
        self._action_vec = list(action_vec)
        self._queues = {"action": []}
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1
        self._queues["action"].clear()

    def select_action(self, batch):
        return torch.tensor([self._action_vec], dtype=torch.float32)

    def predict_action_chunk(self, batch):
        return torch.tensor([[self._action_vec, self._action_vec]], dtype=torch.float32)


class TestVLARunnerOffline(unittest.TestCase):
    def test_load_missing_checkpoint_raises(self):
        runner = VLARunner(Path("/nonexistent/ckpt_dir_12345"), device="cpu")
        with self.assertRaises(FileNotFoundError):
            runner.load()

    def test_to_chw_float_tensor_formats(self):
        hwc_u8 = np.full((240, 320, 3), 255, dtype=np.uint8)
        t1 = _to_chw_float_tensor(hwc_u8)
        self.assertEqual(tuple(t1.shape), (3, 240, 320))
        self.assertEqual(t1.dtype, torch.float32)
        self.assertAlmostEqual(float(t1.max()), 1.0, places=5)

        pil_img = Image.fromarray(hwc_u8)
        t2 = _to_chw_float_tensor(pil_img)
        self.assertEqual(tuple(t2.shape), (3, 240, 320))
        self.assertEqual(t2.dtype, torch.float32)

        batched = torch.rand(1, 3, 240, 320, dtype=torch.float32)
        t3 = _to_chw_float_tensor(batched)
        self.assertEqual(tuple(t3.shape), (3, 240, 320))

        with self.assertRaises(ValueError):
            _to_chw_float_tensor(np.zeros((240, 320), dtype=np.uint8))

    def test_smolvla_compat_patch_dynamic_cache_crop(self):
        from transformers.cache_utils import DynamicCache

        _ensure_smolvla_compat()
        _ensure_smolvla_compat()  # 멱등성 확인

        cache = DynamicCache()
        prefix_len = 8
        suffix_len = 5
        # 0번 층(self-attn): suffix가 추가되어 길이 13, 1번 층(cross-attn): prefix 길이 8 유지
        cache.update(torch.zeros(1, 2, prefix_len + suffix_len, 4), torch.zeros(1, 2, prefix_len + suffix_len, 4), 0)
        cache.update(torch.zeros(1, 2, prefix_len, 4), torch.zeros(1, 2, prefix_len, 4), 1)

        cache.crop(prefix_len)
        self.assertEqual(cache.layers[0].get_seq_length(), prefix_len)
        self.assertEqual(cache.layers[1].get_seq_length(), prefix_len)

    def _make_stub_runner(self, *, policy_type: str, input_keys: tuple[str, ...], action_vec):
        runner = VLARunner(Path("/tmp/fake_ckpt"), device="cpu", profile="conservative", policy_type=policy_type)
        cfg = SimpleNamespace(
            type=policy_type,
            input_features={k: SimpleNamespace() for k in input_keys},
            n_action_steps=50,
            chunk_size=50,
        )
        seen_obs = []

        def fake_pre(obs):
            seen_obs.append(dict(obs))
            return obs

        runner._config = cfg
        runner._policy = _FakePolicy(cfg, action_vec)
        runner._pre = fake_pre
        runner._post = lambda x: x
        return runner, seen_obs

    def test_smolvla_rename_map_and_safety_gate(self):
        safe_q = [120.0, 95.0, 15.0, 20.0, 90.0, 40.0]
        runner, seen = self._make_stub_runner(
            policy_type="smolvla",
            input_keys=("observation.state", "observation.images.camera1", "observation.images.camera2"),
            action_vec=safe_q,
        )
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        res = runner.step(
            state_deg=safe_q,
            top_image=img,
            wrist_image=img,
            task_prompt="pick up the paper ball and put it in the blue sheet",
        )
        self.assertIsInstance(res, PolicyActionResult)
        self.assertTrue(res.safe, res.safety_report.reason)
        self.assertEqual(res.raw_action_deg, tuple(safe_q))
        self.assertIn("observation.images.camera1", seen[0])
        self.assertIn("observation.images.camera2", seen[0])
        self.assertEqual(tuple(seen[0]["observation.images.camera1"].shape), (3, 240, 320))

        # 한계 밖(J6=-1.0 < 10) 행동은 안전 게이트가 차단해야 함
        runner._policy._action_vec = [120.0, 95.0, 15.0, 20.0, 90.0, -1.0]
        blocked = runner.step(
            state_deg=safe_q,
            top_image=img,
            wrist_image=img,
            task_prompt="test",
        )
        self.assertFalse(blocked.safe)
        self.assertIn("한계 밖", blocked.safety_report.reason)

        # 이웃 장애물 충돌 구간 차단 확인 (safe_q 끝단 (-8.49, 14.53, 7.76))
        runner._policy._action_vec = safe_q
        obs = Obstacle(x_cm=-8.5, y_cm=14.5, radius_cm=5.0, height_cm=15.0, name="yakult")
        blocked_obs = runner.step(
            state_deg=safe_q,
            top_image=img,
            wrist_image=img,
            task_prompt="test",
            neighbors=(obs,),
        )
        self.assertFalse(blocked_obs.safe)

    def test_act_keeps_top_wrist_keys_and_predict_chunk_and_reset(self):
        safe_q = [120.0, 95.0, 15.0, 20.0, 90.0, 40.0]
        runner, seen = self._make_stub_runner(
            policy_type="act",
            input_keys=("observation.state", "observation.images.top", "observation.images.wrist"),
            action_vec=safe_q,
        )
        img = torch.zeros(3, 240, 320, dtype=torch.float32)
        chunk = runner.predict_chunk(
            state_deg=safe_q,
            top_image=img,
            wrist_image=img,
            task_prompt="test",
        )
        self.assertEqual(len(chunk), 2)
        self.assertEqual(chunk[0], tuple(safe_q))
        self.assertIn("observation.images.top", seen[0])
        self.assertIn("observation.images.wrist", seen[0])

        runner.reset()
        self.assertEqual(runner._policy.reset_calls, 1)

        with self.assertRaises(ValueError):
            runner.step(state_deg=[1.0, 2.0], top_image=img, wrist_image=img, task_prompt="bad")

    def test_train_smolvla_colab_option3_schema_and_command(self):
        from build_option3_datasets import FPS, build_features

        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "real_o3_v1_full"
            (ds / "meta").mkdir(parents=True)
            info = {
                "codebase_version": "v3.0",
                "fps": FPS,
                "total_episodes": 2,
                "total_frames": 40,
                "features": build_features((240, 320)),
            }
            (ds / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
            (ds / "meta" / "._info.json").write_bytes(b"appledouble")

            prepared = prepare_data(str(ds))
            schema = validate_dataset_schema(prepared, "smolvla")
            self.assertEqual(schema["top_shape"], [240, 320, 3])
            self.assertEqual(schema["rename_map"], RENAME_SMOLVLA)

            ns = argparse.Namespace(
                policy="smolvla",
                policy_path="",
                device="cuda",
                logger="auto",
                batch=64,
                workers=8,
                smoke=True,
                resume=False,
                trackio=False,
                extra=[],
            )
            cmd = build_train_command(ns, prepared, Path(td) / "out", "smolvla_test", 200, 200)
            self.assertIn(f"--rename_map={json.dumps(RENAME_SMOLVLA)}", cmd)
            self.assertIn("--steps=200", cmd)

            # 필수 카메라 키 누락 시 ValueError 확인
            bad = info["features"].copy()
            del bad["observation.images.wrist"]
            info["features"] = bad
            (ds / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_dataset_schema(prepared, "smolvla")


if __name__ == "__main__":
    unittest.main()

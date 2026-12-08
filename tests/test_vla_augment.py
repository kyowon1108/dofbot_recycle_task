"""VLA 카메라 흔들림 · 도메인 랜덤화 증강 단위 테스트."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from dofbot_hybrid.collector import EpisodeRecorder  # noqa: E402
from dofbot_hybrid.vla_augment import (  # noqa: E402
    AUG_PRESETS,
    OFFLINE_AUG_PROFILES,
    augment_episode_slice,
    compute_motion_envelope,
    lerobot_aug_cli_args,
)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_textured_frame(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
    arr[20:60, 40:100] = (40, 140, 235)  # 파란 색종이 영역 흉내
    arr[70:110, 120:170] = (230, 125, 30)  # 주황 물체 영역 흉내
    return arr


def _encode_jpeg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


class TestVlaAugment(unittest.TestCase):
    @pytest.mark.slow  # 단독 실행 6.7초, 거의 전부 lerobot.configs.train·torch import (2026-12-08 실측)
    def test_online_presets_parse_and_transform_with_lerobot(self):
        import draccus
        import torch
        from lerobot.configs.train import TrainPipelineConfig
        from lerobot.policies.act.configuration_act import ACTConfig  # noqa: F401
        from lerobot.transforms.transforms import ImageTransforms

        sample = torch.rand(3, 240, 320, dtype=torch.float32)
        for preset_name in AUG_PRESETS:
            args = [
                "--dataset.repo_id=local/dummy",
                "--policy.type=act",
                *lerobot_aug_cli_args(preset_name),
            ]
            cfg = draccus.parse(TrainPipelineConfig, args=args)
            tf = ImageTransforms(cfg.dataset.image_transforms)
            out = tf(sample)
            self.assertEqual(tuple(out.shape), (3, 240, 320))
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)
            if preset_name != "none":
                self.assertTrue(cfg.dataset.image_transforms.enable)
                # 좌우/상하 반전 금지, 과도한 hue 변경 금지 확인
                self.assertNotIn("RandomHorizontalFlip", str(cfg.dataset.image_transforms.tfs))
                self.assertNotIn("RandomVerticalFlip", str(cfg.dataset.image_transforms.tfs))
            else:
                self.assertFalse(cfg.dataset.image_transforms.enable)

        with self.assertRaises(ValueError):
            lerobot_aug_cli_args("unknown_preset")

    def test_train_smolvla_colab_aug_preset_flags(self):
        train_mod = _load_script("train_smolvla_colab")
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "dummy_full"
            (ds / "meta").mkdir(parents=True)
            for preset, expected_flag in (
                ("dofbot_shake", "--dataset.image_transforms.enable=true"),
                ("none", "--dataset.image_transforms.enable=false"),
            ):
                ns = argparse.Namespace(
                    policy="smolvla",
                    policy_path="",
                    device="cuda",
                    logger="auto",
                    aug_preset=preset,
                    batch=64,
                    workers=8,
                    smoke=True,
                    resume=False,
                    trackio=False,
                    extra=[],
                )
                cmd = train_mod.build_train_command(ns, ds, Path(td) / "out", f"test_{preset}", 200, 200)
                self.assertIn(expected_flag, cmd)

    def test_offline_physics_shake_and_state_only_noise(self):
        t_len = 12
        states = np.tile(np.array([90.0, 90.0, 60.0, 45.0, 90.0, 40.0], dtype=np.float32), (t_len, 1))
        actions = states.copy()
        # 앞 4프레임은 정지, 4~8프레임은 급격한 서보 이동 명령
        actions[4:8, 0] += 18.0
        actions[4:8, 1] += 15.0
        states[5:9, 0] += np.array([4.0, 9.0, 14.0, 18.0], dtype=np.float32)

        env = compute_motion_envelope(states, actions, decay=0.55)
        self.assertEqual(env.shape, (t_len,))
        self.assertLess(float(env[:4].max()), 0.01)
        self.assertGreater(float(env[4:8].max()), 0.9)
        # 잔진동 감쇠 확인 (frame 8이 0보다 큼)
        self.assertGreater(float(env[8]), 0.1)

        base_top = [_make_textured_frame(120, 160, 10) for _ in range(t_len)]
        base_wrist = [_make_textured_frame(120, 160, 20) for _ in range(t_len)]

        s1, a1, t1, w1, m1 = augment_episode_slice(states, actions, base_top, base_wrist, profile="dofbot_shake", seed=123)
        s2, a2, t2, w2, m2 = augment_episode_slice(states, actions, base_top, base_wrist, profile="dofbot_shake", seed=123)

        # 동일 시드 결정성 & action 불변 & state 노이즈
        self.assertTrue(np.array_equal(a1, actions))
        self.assertTrue(np.allclose(s1, s2))
        self.assertFalse(np.allclose(s1, states))
        self.assertEqual(m1, m2)
        for ft1, ft2, fw1, fw2 in zip(t1, t2, w1, w2):
            self.assertEqual(ft1.shape, (120, 160, 3))
            self.assertEqual(ft1.dtype, np.uint8)
            self.assertTrue(np.array_equal(ft1, ft2))
            self.assertTrue(np.array_equal(fw1, fw2))

        # wrist가 top보다 흔들림·투시 진폭이 더 크게 설정되었는지 확인
        self.assertGreaterEqual(
            OFFLINE_AUG_PROFILES["dofbot_shake"].wrist_shake_deg,
            OFFLINE_AUG_PROFILES["dofbot_shake"].top_shake_deg,
        )
        self.assertGreaterEqual(m1["max_wrist_blur_px"], m1["max_top_blur_px"])

    @pytest.mark.slow  # LeRobot 데이터셋 실제 빌드
    def test_build_option3_datasets_with_aug_copies(self):
        builder = _load_script("build_option3_datasets")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "real_raw"
            out_root = root / "lerobot"
            rec = EpisodeRecorder(out_dir=raw, fps=10)
            rec.start("paper", episode_id="ep00_paper")
            phases = [("approach", 8), ("grasp", 4), ("lift", 8)]
            k = 0
            for ph, cnt in phases:
                rec.set_phase(ph)
                for _ in range(cnt):
                    top_arr = _make_textured_frame(96, 128, 100 + k)
                    wrist_arr = _make_textured_frame(96, 128, 500 + k)
                    rec.record_step(
                        [90.0 + k * 0.5, 95.0, 45.0, 50.0, 86.0, 40.0 if ph != "grasp" else 115.0],
                        [90.0 + (k + 1) * 0.5, 95.0, 45.0, 50.0, 86.0, 115.0],
                        top_jpeg=_encode_jpeg(top_arr),
                        wrist_jpeg=_encode_jpeg(wrist_arr),
                    )
                    k += 1
            rec.finish(success=True)

            summary = builder.build(
                src=raw,
                out_root=out_root,
                name="aug_test",
                only="grasp",
                pre=6,
                post=6,
                aug_copies=1,
                aug_profile="dofbot_shake",
                aug_seed=77,
                # 차례 인코딩: 기본 경로와 산출물이 같음은 test_option3_pipeline이 바이트 단위로 확인한다.
                # 에피소드 2개(원본+증강)분 spawn 비용(약 4초씩)만 줄고 증강·검증 경로는 그대로다.
                parallel_encoding=False,
                log=lambda *_: None,
            )
            self.assertEqual(summary["datasets"]["grasp"]["episodes"], 2)
            self.assertEqual(summary["datasets"]["grasp"]["verify"]["episodes"], 2)
            idx_json = json.loads((out_root / "aug_test_grasp" / "option3_index.json").read_text(encoding="utf-8"))
            self.assertEqual(len(idx_json["episodes"]), 2)
            self.assertEqual(idx_json["episodes"][0]["aug_copy"], 0)
            self.assertEqual(idx_json["episodes"][1]["aug_copy"], 1)
            self.assertEqual(idx_json["episodes"][1]["aug_profile"], "dofbot_shake")
            self.assertIn("aug_meta", idx_json["episodes"][1])


if __name__ == "__main__":
    unittest.main()

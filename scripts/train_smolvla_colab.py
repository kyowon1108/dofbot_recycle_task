"""Colab(A100) / Vast.ai(H100)에서 SmolVLA · ACT 학습 실행기 (`lerobot 0.6.1` / `0.7.0` 호환).

기존 `dofbot-team/members/LKW/colab/train_colab.py` 기반으로 경로와 exFAT AppleDouble(`._*`) 정리,
옵션 3 데이터셋 스키마 검증 및 `--dry-run`을 통합했다.
실행 예:
  python train_smolvla_colab.py --policy smolvla --data /content/real_o3_v1_full.tar --smoke
  python train_smolvla_colab.py --policy smolvla --data /content/real_o3_v1_full.tar --steps 20000 --batch 64
  python train_smolvla_colab.py --policy act     --data /content/real_o3_v1_grasp.tar --steps 30000 --batch 64
  python train_smolvla_colab.py --policy smolvla --data datasets/lerobot/real_o3_v1_full --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dofbot_hybrid.vla_augment import AUG_PRESETS, lerobot_aug_cli_args  # noqa: E402

DRIVE = Path("/content/drive/MyDrive/dofbot")
RENAME_SMOLVLA = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}
DEFAULTS: Dict[str, Dict[str, Any]] = {
    "act": dict(batch=64, steps=30000, save_freq=5000, extra=["--policy.type=act"]),
    "smolvla": dict(
        batch=64,
        steps=20000,
        save_freq=5000,
        extra=["--policy.path=lerobot/smolvla_base", "--rename_map=" + json.dumps(RENAME_SMOLVLA)],
    ),
}


def _default_extract_root(tar_path: Path) -> Path:
    if Path("/content").exists():
        return Path("/content/data")
    return tar_path.parent / "_extracted"


def _default_out_root() -> Path:
    if DRIVE.parent.exists():
        return DRIVE / "checkpoints"
    if Path("/content").exists():
        return Path("/content/checkpoints")
    return Path.cwd() / "checkpoints"


def detect_logger_flag(logger_mode: str = "auto") -> str:
    """설치된 `lerobot` 버전(`TrainPipelineConfig`)에 맞는 로거 플래그 이름을 고른다."""
    if logger_mode in ("trackio", "wandb"):
        return f"--{logger_mode}.enable"
    try:
        from lerobot.configs.train import TrainPipelineConfig

        fields = getattr(TrainPipelineConfig, "__dataclass_fields__", {})
        if "trackio" in fields:
            return "--trackio.enable"
        if "wandb" in fields:
            return "--wandb.enable"
    except Exception:
        pass
    return "--trackio.enable"


def prepare_data(path: str, *, extract_dir: str = "") -> Path:
    """폴더 또는 `.tar` 데이터셋을 준비하고 exFAT AppleDouble(`._*`)을 제거한다."""
    p = Path(path)
    if p.suffix == ".tar":
        if not p.exists():
            raise FileNotFoundError(f"tar 파일을 찾을 수 없습니다: {p}")
        extract_root = Path(extract_dir) if extract_dir else _default_extract_root(p)
        dst = extract_root / p.stem
        if not (dst / "meta" / "info.json").exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            with tarfile.open(p) as tf:
                tf.extractall(dst.parent)
            print(f"[prepare_data] 풀기 {time.time() - t0:.1f}s -> {dst}", flush=True)
        p = dst
    for junk in p.rglob("._*"):
        if junk.is_file():
            junk.unlink()
    if not (p / "meta" / "info.json").exists():
        raise FileNotFoundError(f"LeRobot 데이터셋이 아님(meta/info.json 없음): {p}")
    return p


def validate_dataset_schema(data_dir: Path, policy: str) -> Dict[str, Any]:
    """옵션 3 / `sim_small_v1` LeRobot v3.0 데이터셋 스키마 호환성을 점검한다."""
    info_path = data_dir / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = info.get("features", {})

    required_base = ("observation.state", "action", "observation.images.top", "observation.images.wrist")
    missing = [k for k in required_base if k not in features]
    if missing:
        raise ValueError(f"필수 feature 누락: {missing} (현재: {sorted(features)})")

    for vec_key in ("observation.state", "action"):
        shape = list(features[vec_key].get("shape", []))
        if shape != [6]:
            raise ValueError(f"{vec_key} shape 불일치: 기대=[6], 실제={shape}")

    if policy == "smolvla":
        missing_rename = [k for k in RENAME_SMOLVLA if k not in features]
        if missing_rename:
            raise ValueError(f"SmolVLA rename_map 원본 키 누락: {missing_rename}")

    apple_double = [str(p) for p in data_dir.rglob("._*") if p.is_file()]
    if apple_double:
        raise ValueError(f"AppleDouble(._*) 파일이 남아 있음({len(apple_double)}개): {apple_double[:3]}")

    return {
        "fps": info.get("fps"),
        "total_episodes": info.get("total_episodes"),
        "total_frames": info.get("total_frames"),
        "state_shape": features["observation.state"].get("shape"),
        "action_shape": features["action"].get("shape"),
        "top_shape": features["observation.images.top"].get("shape"),
        "wrist_shape": features["observation.images.wrist"].get("shape"),
        "rename_map": RENAME_SMOLVLA if policy == "smolvla" else {},
    }


def build_train_command(args: argparse.Namespace, data: Path, out: Path, name: str, steps: int, save_freq: int) -> List[str]:
    """`lerobot-train` 실행 인자 목록을 조립한다."""
    d = DEFAULTS[args.policy]
    if args.resume:
        cfg = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        cmd = ["lerobot-train", f"--config_path={cfg}", "--resume=true"]
    else:
        policy_extra = list(d["extra"])
        if args.policy == "smolvla" and args.policy_path:
            policy_extra = [
                f"--policy.path={args.policy_path}" if item.startswith("--policy.path=") else item
                for item in policy_extra
            ]
        logger_flag = detect_logger_flag(args.logger)
        aug_preset = getattr(args, "aug_preset", "dofbot_shake")
        cmd = [
            "lerobot-train",
            f"--dataset.repo_id=local/{data.name}",
            f"--dataset.root={data}",
            *policy_extra,
            *lerobot_aug_cli_args(aug_preset),
            f"--policy.device={args.device}",
            "--policy.push_to_hub=false",
            f"--output_dir={out}",
            f"--job_name={name}",
            f"--steps={steps}",
            f"--batch_size={args.batch or d['batch']}",
            f"--save_freq={save_freq}",
            f"--log_freq={20 if args.smoke else 200}",
            f"--num_workers={args.workers}",
            f"{logger_flag}={'true' if args.trackio else 'false'}",
        ]
    cmd += args.extra
    return cmd


def _resolve_subprocess_cmd(cmd: List[str]) -> List[str]:
    """`lerobot-train` 실행 시 비-smolvla venv(`num2words` 부재) 및 PATH 미포함 환경을 보정한다."""
    if cmd and cmd[0] == "lerobot-train" and (
        importlib.util.find_spec("num2words") is None or shutil.which("lerobot-train") is None
    ):
        bootstrap = (
            "import sys; "
            "from dofbot_hybrid.vla_runner import _ensure_smolvla_compat; "
            "_ensure_smolvla_compat(); "
            "from lerobot.scripts.lerobot_train import main; "
            "sys.argv = ['lerobot-train'] + sys.argv[1:]; "
            "main()"
        )
        return [sys.executable, "-c", bootstrap, *cmd[1:]]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=list(DEFAULTS), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--out-root", default="")
    ap.add_argument("--extract-dir", default="")
    ap.add_argument("--policy-path", default="", help="smolvla 기본 --policy.path 대체(예: models/smolvla_base)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--logger", choices=("auto", "trackio", "wandb"), default="auto")
    ap.add_argument(
        "--aug-preset",
        choices=tuple(AUG_PRESETS.keys()),
        default="dofbot_shake",
        help="카메라 흔들림·모션블러·조명 온라인 증강 프리셋 (기본 dofbot_shake)",
    )
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--save-freq", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--trackio", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="데이터셋 스키마와 lerobot-train 명령만 점검하고 실행하지 않음")
    ap.add_argument("extra", nargs="*")
    a = ap.parse_args()

    d = DEFAULTS[a.policy]
    data = prepare_data(a.data, extract_dir=a.extract_dir)
    schema = validate_dataset_schema(data, a.policy)

    out_root = Path(a.out_root) if a.out_root else _default_out_root()
    name = a.name or f"{a.policy}_{data.name}{'_smoke' if a.smoke else ''}"
    out = out_root / name
    steps = 200 if a.smoke else (a.steps or d["steps"])
    save_freq = steps if a.smoke else (a.save_freq or d["save_freq"])

    if not a.resume and out.exists() and not a.dry_run:
        raise SystemExit(f"이미 존재함: {out} (이어 하기는 --resume)")

    cmd = build_train_command(a, data, out, name, steps, save_freq)
    print("스키마 점검:", json.dumps(schema, ensure_ascii=False), flush=True)
    print("실행:", " ".join(shlex.quote(c) for c in cmd), flush=True)
    if a.dry_run:
        return

    out_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    src_dir = str(ROOT / "src")
    py_path = env.get("PYTHONPATH", "")
    if src_dir not in py_path.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{py_path}" if py_path else src_dir
    proc = subprocess.Popen(
        _resolve_subprocess_cmd(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        env=env,
    )
    re_loss = re.compile(r"step:\S+ .*?\bloss:([0-9.eE+-]+)")
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip()
        if line and "Svt[info]" not in line:
            print(line, flush=True)
            _ = re_loss.search(line)
    sys.exit(proc.wait())


if __name__ == "__main__":
    main()

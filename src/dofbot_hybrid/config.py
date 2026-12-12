"""외장 워크스페이스(`configs/*.json`) 단일 로더.

실행 환경: Mac Python 3.12 (`.venv`). Pi 3.8 호환 코드는 `hw_client.py` 등 별도 분리.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PACKAGE_ROOT / "configs"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MODELS_DIR = PACKAGE_ROOT / "models"
DATASETS_DIR = PACKAGE_ROOT / "datasets"


@lru_cache(maxsize=16)
def load_json_config(relative_path: str) -> Dict[str, Any]:
    """`configs/` 아래 JSON 파일을 캐시해 읽는다."""
    target = CONFIG_DIR / relative_path
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_arm_limits() -> Dict[str, Any]:
    return load_json_config("arm_limits.json")


def load_sheets_5cm() -> Dict[str, Any]:
    return load_json_config("sheets_5cm.json")


def load_safety_config() -> Dict[str, Any]:
    return load_json_config("safety.json")


def load_task_spec() -> Dict[str, Any]:
    return load_json_config("task_spec.json")


def load_cameras_config() -> Dict[str, Any]:
    return load_json_config("cameras.json")


def load_server_speed_config() -> Dict[str, Any]:
    return load_json_config("server_speed.json")


FALLBACK_YOLO_WEIGHTS = "models/yolo/seg26m_v10_best.pt"


def default_yolo_weights() -> Path:
    """`configs/vision.json`의 `yolo_weights`(워크스페이스 상대경로)를 돌려준다.

    키가 없거나 파일이 없으면 기존 v10(`FALLBACK_YOLO_WEIGHTS`)으로 되돌린다.
    """
    rel = load_json_config("vision.json").get("yolo_weights") or FALLBACK_YOLO_WEIGHTS
    path = Path(rel) if Path(rel).is_absolute() else PACKAGE_ROOT / rel
    return path if path.is_file() else PACKAGE_ROOT / FALLBACK_YOLO_WEIGHTS


def load_ribbon_pose() -> Dict[str, Any]:
    return load_json_config("calib/ribbon_pose_current.json")


def get_arm_profile(profile: str = "") -> Dict[str, Any]:
    """`arm_limits.json`에서 프로필(`conservative` | `extended_unverified`)을 반환한다."""
    cfg = load_arm_limits()
    name = profile or cfg.get("default_profile", "conservative")
    profiles = cfg["profiles"]
    if name not in profiles:
        raise ValueError(f"알 수 없는 관절 프로필: {name} (가능: {list(profiles)})")
    out = dict(profiles[name])
    out["name"] = name
    out["offsets_deg"] = list(cfg["servo_zero_offsets_deg"])
    out["base_z_m"] = float(cfg["base_z_m"])
    out["tip_corr_cm"] = list(cfg["tip_corr_cm"])
    out["ms_per_deg"] = int(cfg["ms_per_deg"])
    out["park_pose_deg"] = list(cfg["park_pose_deg"])
    return out

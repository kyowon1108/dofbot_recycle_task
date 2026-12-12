"""저장된 로컬 탑뷰 10장의 실기 기본 검출 결과를 고정한다. Mac Python 3.12, cm/도."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import typer
from pydantic import JsonValue

from dofbot_hybrid.collector import load_episode
from dofbot_hybrid.config import PACKAGE_ROOT
from dofbot_hybrid.perception import DetectorFactory
from scripts.golden_snapshot import ARTIFACTS, canonical, compare, normalize
from scripts.run_real_round import _build_latent, _effective_latent_mode, _parse_args

BASELINE: Final = ARTIFACTS / "golden_recognition_baseline.json"
RAW: Final = PACKAGE_ROOT / "datasets" / "real_raw"
# 에피소드마다 실제 기록 파일 안의 고정 인덱스 하나를 사용한다.
FRAMES: Final = (
    ("20261207_184314_paper", 0), ("20261207_193236_vinyl", 0), ("20261207_193307_plastic", 0),
    ("20261208_145802_paper", 0), ("20261208_145340_vinyl", 0), ("20261208_145510_plastic", 0),
    ("20261209_010546_paper", 0), ("20261209_010506_vinyl", 0), ("20261209_010726_plastic", 0),
    ("20261209_161703_plastic", 0),
)
app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


class RecognitionUnavailable(RuntimeError):
    """선택 테스트에 필요한 로컬 원자료 또는 모델이 없거나 로드되지 않았다."""


def snapshot_recognition() -> JsonValue:
    """실기 CLI와 같은 기본 백엔드·latent 모드로 네트워크 없는 단일 프레임 추론."""
    for episode, _ in FRAMES:
        for filename in ("meta.json", "frames.pkl"):
            if not (RAW / episode / filename).is_file():
                raise RecognitionUnavailable(f"로컬 원자료 없음: {episode}/{filename}")
    args = _parse_args([])
    mode = _effective_latent_mode(args)
    latent, info = _build_latent(mode)
    if mode != "off" and latent is None:
        raise RecognitionUnavailable(str(info["latent_warning"]))
    try:
        detector = DetectorFactory.create(args.proposal_backend, latent_classifier=latent, latent_mode=mode,
                                          fast_only=args.open_world_fast)
    except FileNotFoundError as exc:
        raise RecognitionUnavailable(str(exc)) from exc
    rows: list[JsonValue] = []
    try:
        for episode, index in FRAMES:
            _, frames = load_episode(RAW / episode)
            frame = frames[index]
            jpeg = frame.top_jpeg
            if not jpeg:
                raise RecognitionUnavailable(f"로컬 탑뷰 없음: {episode}[{index}]")
            bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RecognitionUnavailable(f"탑뷰 디코딩 실패: {episode}[{index}]")
            detector.reset_history()
            batch = detector.detect(bgr, arm_joints_deg=frame.state_deg, arm_busy=False)
            rows.append({
                "episode": episode, "index": index, "sha256": hashlib.sha256(jpeg).hexdigest(),
                "objects": [asdict(obj) for obj in batch.objects],
            })
    finally:
        detector.close()
    return normalize({"schema": 1, "backend": detector.name, "latent_mode": mode, "frames": rows})


@app.command()
def main(record: bool = typer.Option(False, "--record", help="선택 인식 기준선 기록")) -> None:
    """선택 인식 기준선을 기록하거나 대조한다. 로컬 캐시와 원자료만 사용한다."""
    current = snapshot_recognition()
    if record:
        BASELINE.write_bytes(canonical(current))
        typer.echo(f"기록: {BASELINE}")
    elif (diff := compare(BASELINE, current)) is not None:
        typer.echo(f"불일치: {diff}", err=True)
        raise typer.Exit(1)
    else:
        typer.echo(f"일치: {BASELINE}")


if __name__ == "__main__":
    app()

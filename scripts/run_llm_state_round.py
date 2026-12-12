#!/usr/bin/env python3
"""저장 프레임에서 한 번 계획하거나 SimulatedArm으로 경유점만 재생한다."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import Annotated

import cv2
import typer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for key, value in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("YOLO_OFFLINE", "true")):
    os.environ[key] = value

from dofbot_hybrid.arm_ports import SimulatedArm
from dofbot_hybrid.depth_height import close_moge2_worker, estimate_moge2_scene_details
from dofbot_hybrid.llm_state_planner import (
    DEFAULT_OPENAI_MODEL, OPENAI_MODELS, OpenAIStateBackend, Qwen3LocalStateBackend, SetOfMarkAnnotator, StateBackend,
    StateError, StateToActionTranslator, TranslatedActionPlan,
)
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.perception.detectors import DetectorFactory
from dofbot_hybrid.plan_types import move_ms
from dofbot_hybrid.qwen3_mlx_classifier import VLMWorkerError

OUTPUT = ROOT / "experiments" / "20261209_llm_state_agent"
app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


class Backend(str, Enum):
    openai = "openai"
    qwen3_local = "qwen3_local"


class Detector(str, Enum):
    hybrid = "hybrid"
    open_world = "open_world"
    yolo = "yolo"


def _replay(result: TranslatedActionPlan, arm: SimulatedArm) -> str:
    """검증된 지정 경유점만 모의 포트에 전달한다. 관측과 물체 접촉은 모의하지 않는다."""
    plan = result.plan
    if plan is None:
        return "계획 없음"
    if plan.requires_wrist_check or plan.requires_test_lift:
        return "런타임 재확인이 필요한 계획으로 명령 재생 생략"
    settings = load_orchestrator_settings(plan.profile)
    for step in plan.steps:
        previous = arm.read_state()
        if previous is None or not arm.move(step.servo_deg, move_ms(previous, step.servo_deg, settings)).ok:
            return "모의 이동 실패로 중단"
    return "경유점 모의 재생 완료"


@app.command()
def run(
    image: Annotated[Path, typer.Option(exists=True, dir_okay=False, readable=True, help="저장한 탑뷰 이미지")],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="계획만 출력하고 모의 이동도 하지 않음")] = False,
    approved: Annotated[bool, typer.Option("--approved", help="--simulated와 함께 모의 재생만 허용")] = False,
    simulated: Annotated[bool, typer.Option("--simulated")] = False,
    llm_backend: Annotated[Backend, typer.Option("--llm-backend")] = Backend.openai,
    model: Annotated[str, typer.Option(help="OpenAI 모델. Sol은 정밀, Terra는 고속, GPT-4.1은 기준선.")] = DEFAULT_OPENAI_MODEL,
    detector: Annotated[Detector, typer.Option()] = Detector.hybrid,
    wrist_image: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    run_tag: Annotated[str | None, typer.Option()] = None,
    occupied_sheet: Annotated[list[str] | None, typer.Option("--occupied-sheet")] = None,
    target_fallback: Annotated[bool, typer.Option("--target-fallback/--no-target-fallback")] = True,
    moge: Annotated[bool, typer.Option("--moge/--no-moge")] = True,
) -> None:
    """하드웨어 클라이언트 없이 SoM → 상태 → 행동 계획을 한 프레임에서 검증한다."""
    if not ((dry_run and not approved and not simulated) or (approved and simulated and not dry_run)):
        raise typer.BadParameter("--dry-run 또는 --approved --simulated만 허용합니다. 실기 모드는 없습니다.")
    if llm_backend == Backend.openai and model not in OPENAI_MODELS:
        raise typer.BadParameter("지원 OpenAI 모델: " + ", ".join(OPENAI_MODELS))
    tag = run_tag or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}", tag):
        raise typer.BadParameter("run-tag는 영문·숫자·밑줄·하이픈만 허용합니다.")
    out = OUTPUT / tag
    occupied = set(occupied_sheet or ())
    settings = load_orchestrator_settings()
    if not occupied.issubset(settings.sheet_centers_cm):
        raise typer.BadParameter("점유 색종이는 paper, vinyl, plastic 중 하나여야 합니다.")
    frame = cv2.imread(str(image))
    wrist = cv2.imread(str(wrist_image)) if wrist_image else None
    if frame is None or (wrist_image is not None and wrist is None):
        raise typer.BadParameter("저장 영상을 디코딩할 수 없습니다.")
    if out.exists():
        raise typer.BadParameter("같은 run-tag 출력이 이미 있습니다. 다른 태그를 사용하세요.")

    arm = SimulatedArm(settings.park_pose_deg, time_scale=0.0)
    start = arm.read_state()
    assert start is not None
    timer = perf_counter()
    vision = DetectorFactory.create(detector.value, latent_mode="off")
    try:
        batch = vision.detect(frame, occupied_sheets=occupied, use_state_judge=False)
        detector_ms = (perf_counter() - timer) * 1000
        depth_heights: dict[int, float] = {}
        if moge and batch.masks_px:
            depth_rows = [
                {"track_id": obj.track_id, "mask_px": batch.masks_px[obj.track_id]}
                for obj in batch.objects if obj.track_id in batch.masks_px and len(batch.masks_px[obj.track_id]) >= 3
            ]
            details = estimate_moge2_scene_details(image, depth_rows, calib_dict=vision.calib_dict)
            for tid, row in details.items():
                height = row.get("height_cm")
                if row.get("valid_depth") and height is not None and math.isfinite(height) and height > 0:
                    depth_heights[tid] = float(height)
        annotated = SetOfMarkAnnotator().annotate(
            frame, batch, settings, vision.robot_to_pixel_3d, wrist_bgr=wrist, moge_heights_cm=depth_heights,
        )
    finally:
        close_moge2_worker()
        vision.close()

    out.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(out / "som_annotated.jpg"), annotated.top_bgr):
        raise StateError("SoM JPEG 저장 실패")
    backend: StateBackend
    reasoning_effort = None
    if llm_backend == Backend.openai:
        backend = openai_backend = OpenAIStateBackend(model=model)
        reasoning_effort = openai_backend.reasoning_effort
    else:
        backend = Qwen3LocalStateBackend()
    try:
        state = backend.infer(annotated)
    except (StateError, VLMWorkerError) as err:
        # 워커/HTTP 원문과 요청 내용은 사용자 출력에 포함하지 않는다.
        message = str(err) if isinstance(err, StateError) else "로컬 Qwen 워커 추론 실패"
        typer.echo(message, err=True)
        raise typer.Exit(1) from None

    (out / "world_state.json").write_text(
        json.dumps({**asdict(state), "physical_context": [asdict(mark) for mark in annotated.marks],
                    "image": str(image), "detector": detector.value, "detector_latency_ms": detector_ms,
                    "reasoning_effort": reasoning_effort},
                   ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    timer = perf_counter()
    action = StateToActionTranslator().translate(
        state, batch, settings, occupied_sheets=occupied, start_servo=start, allow_target_fallback=target_fallback,
    )
    planner_ms = (perf_counter() - timer) * 1000
    execution = _replay(action, arm) if simulated else "dry-run: 이동 없음"
    (out / "action_plan.json").write_text(
        json.dumps({**asdict(action), "planner_latency_ms": planner_ms, "execution": execution,
                    "simulated_command_count": len(arm.commands), "simulated_start_deg": start,
                    "simulated_end_deg": arm.read_state()}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    typer.echo(f"{out.relative_to(ROOT)} | 검출 {len(batch.objects)}개 | {action.status} | #{action.target_id} | {execution}")


if __name__ == "__main__":
    app()

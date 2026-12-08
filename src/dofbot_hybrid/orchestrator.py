"""실기 1판 Oracle 오케스트레이터 (System 1-A 규칙 실행 + 10Hz 자동 녹화) — 얇은 파사드.

흐름(물체 1개 = 에피소드 1개, 1판 = 시간 제한 안에서 물체를 하나씩 반복):
  1. `vision_bridge`: live_map 물체 목록 → 이미 색종이 위에 놓인 물체 제외 → 신뢰도순 후보 선택
     (저신뢰 물체는 크롭 공급자가 있으면 `VisionBridge.classify_with_fallback`으로 재판정)
  2. `kinematics.solve_continuous_pitch`: 집기 자세(열린 집게) + 위 대기 자세
  3. `placement.plan_center_drop`: 들기 → 운반 → 5cm 색종이 중심 놓기 → 후퇴 경유점
  4. 실행: 단계(`collector.STANDARD_PHASES`)별 관절 명령. 녹화 스레드가 `EpisodeRecorder.set_phase()` +
     `record_step()`을 10Hz로 호출한다.

모듈 지도(단계 → 모듈, 의존 방향은 위에서 아래로만):
  공통     `orch_settings`(전역 상수·설정 로더·집게 각 규칙), `arm_ports`(팔·카메라 포트·어댑터), `recording`(10Hz 녹화)
  1 인식   `live_detector`, `vision_bridge`
  2 선택   `stage_select.select_candidates`
  3 계획   `stage_plan.plan_pick`(3-1~3-6 하위 단계) / `plan_reposition` / `move_ms`
  4 실행   `stage_execute`(`_StepRunner` 명령·실패 분류·복구, `PickExecutor` 순차/고속 경로와 단계별 검사)
  5 놓기   `placement.plan_center_drop`(단계 3이 호출)
  6 판     `round_runner.OracleOrchestrator.run_round`
이 파일은 기존 `from dofbot_hybrid.orchestrator import ...`와 CLI(`python -m dofbot_hybrid.orchestrator`)가 그대로 동작하도록
위 이름을 다시 내보내고, 조립 도우미(`build_hardware_orchestrator`·`live_map_vision`)와 dry-run CLI(`main`)만 직접 둔다.
주의: `mock.patch`로 함수·상수를 바꿀 때는 이 파사드가 아니라 실제로 쓰는 모듈 경로를 패치한다
(예: `dofbot_hybrid.round_runner.plan_pick`, `dofbot_hybrid.stage_execute.check_pose`). 파사드 이름을 바꿔도 실행 경로에는 반영되지 않는다.

격리 원칙:
  - 녹화기 호출(`start`/`set_phase`/`record_step`/`finish`)은 전부 try/except로 감싸며, `set_phase`·`record_step`은
    녹화 스레드에서만 부른다. 녹화가 예외를 내거나 멈춰도 팔 명령 흐름은 기다리거나 멈추지 않는다.
  - 팔 이동 실패(응답 `ok is not True`·HTTP 오류·통신 예외)는 `move_faults`로 분류해 판 전체를 멈추는 일을 치명 실패로 좁힌다
    (2026-12-08 사용자 요구: 180초 무개입 시험에서 사소한 실패 하나가 0점이 되면 안 됨).
      (가) 연성 도착('부정확 도착'·'잔차 초과' ≤ HARD_RESIDUAL): 경고로 남기고 실측 자세를 시작점으로 다음 명령을 잇는다.
      (나) 경로 거부(400 경로 검사 등): 실측을 다시 읽고 살짝 들어 올린 뒤 그 단계만 재시도(상한 MAX_STEP_RECOVERIES).
      (다) 집게 부정확 도착: 물체에 막혀 덜 닫힌 것은 정상 파지로 보고 실측 J6로 진행(빈손 판정은 기존 검사).
      복구가 안 되거나 놓침이면 그 물체만 포기하고(먼저 들어 올린 뒤 열고 대기 자세) 다음 물체로 넘어가며, 나중에 1회 재시도한다.
      (라) 치명(서버 불통·읽기 전용 잠김·I2C·충돌/끼임 의심 잔차·외부 정지)만 판을 멈춘다.

안전(`AGENTS.md`): 이 모듈은 스스로 Pi에 접속하지 않는다. 실기 연결은 `build_hardware_orchestrator(approved=True)`로만
만들며, 그 호출은 사용자 승인 뒤에만 한다. 오프라인 dry-run은 `SimulatedArm`을 쓴다.
실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

# 분리 전 모듈이 가져오던 이름도 그대로 둔다(기존 `orchestrator.X` 참조 호환).
import argparse
import json
import logging  # noqa: F401
import math  # noqa: F401
import threading  # noqa: F401
import time  # noqa: F401
from dataclasses import dataclass, field, replace  # noqa: F401
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple  # noqa: F401

import numpy as np  # noqa: F401

from .collector import STANDARD_PHASES, EpisodeRecorder  # noqa: F401
from .config import ASSETS_DIR, get_arm_profile, load_json_config, load_sheets_5cm, load_task_spec  # noqa: F401
from .grasp_strategy import GraspTargetSpec, aligned_j5_candidates, select_grasp_strategy  # noqa: F401
from .hw_client import HardwareClient, RobotHTTPError  # noqa: F401
from .kinematics import IKSolution, base_angle, pad_center_cm, pad_mid_offset_cm, solve_continuous_pitch  # noqa: F401
from .live_detector import CupObservation, estimate_height_and_posture  # noqa: F401
from .move_faults import (  # noqa: F401
    MAX_STEP_RECOVERIES,
    OBJECT_ABORT,
    OK,
    PATH_REJECT,
    SOFT_ARRIVAL,
    MoveFault,
    classify_move,
    recovery_lift_pose,
)
from .placement import DropPlan, gripper_open_deg, plan_center_drop  # noqa: F401
from .safety import Obstacle, check_pose, check_rim_insertion_path, check_segment  # noqa: F401
from .vision_bridge import DetectedObject, VisionBridge

# --- 공통: 상수·설정·집게 각 -------------------------------------------------
from .orch_settings import (  # noqa: F401
    ADJACENT_PLACED_SKIP_RADIUS_CM,
    CLOSE_COMP_MIDPOINT_MIN_DELTA_DEG,
    CLOSE_SEG_MIN_PAD_LOW_CM,
    CLOSE_TILT_TOL_DEG,
    COARSE_MOVE_TOL_DEG,
    COMP_CLOSE_ARM_DELTA_MIN_DEG,
    COMPRESSIBLE_MATERIALS,
    CONSERVATIVE_MIN_J34_DEG,
    EMPTY_CLOSE_MIN_CMD_DEG,
    EMPTY_CLOSE_TOL_DEG,
    FINE_MOVE_TOL_DEG,
    GRASP_HIGH_LOAD_THRESH,
    GRASP_MIN_PAD_LOW_HIGH_LOAD_CM,
    GRASP_MIN_PAD_LOW_LOW_LOAD_CM,
    GRASP_MIN_PAD_LOW_SOFT_CM,
    GRASP_MIN_PAD_LOW_SOFT_HIGH_LOAD_CM,
    HIGH_LOAD_MOVE_TOL_DEG,
    J2_GRAVITY_DROOP_DEG,
    J6_HOLD_EXTRA_DEG,
    J6_SETTLE_REREAD_WAIT_S,
    J6_STALL_DELTA_DEG,
    MAX_IK_CANDIDATES_TO_CHECK,
    MAX_OBJECT_ATTEMPTS,
    MIN_RELOCATE_SHIFT_CM,
    OPEN_GRIPPER_MAX_PAD_OFFSET_CM,
    PAD_OFFSET_CANDIDATES_CM,
    PAD_OFFSET_FALLBACK_CM,
    PAD_OFFSET_PRIMARY_CM,
    PREGRASP_MIN_TOP_CLEAR_CM,
    PREGRASP_PAD_Z_EXTRA_CM,
    REPOS_PAD_MIN_LOW_CM,
    SHEET_BLOCK_NEIGHBOR_RADIUS_CM,
    SHEET_BLOCK_TALL_HEIGHT_CM,
    SPATIAL_MEMORY_GRID_CM,
    VINYL_ALIGNED_CLOSE_OFFSETS_CM,
    VINYL_ALIGNED_CLOSE_TILT_TOL_DEG,
    VINYL_ALIGNED_MAX_CLOSED_TIP_Z_CM,
    VINYL_ALIGNED_OPEN_OFFSETS_CM,
    VINYL_ELONGATED_MIN_ASPECT,
    OrchestratorSettings,
    Servo,
    _GAP_TABLE_CM,
    _GEOM,
    _J6_TABLE,
    _KEEP,
    close_angle_for_width,
    finger_gap_cm,
    load_orchestrator_settings,
)

# --- 공통: 팔·카메라 포트, 녹화 ---------------------------------------------
from .arm_ports import ArmPort, FramePort, HardwareArm, HardwareFrames, MoveAck, SimulatedArm, _valid_state  # noqa: F401
from .recording import RecordStats, _PhaseTicker  # noqa: F401

# --- 단계 2~6 ---------------------------------------------------------------
from .stage_select import _footprint_overlaps_sheet, object_obstacle, on_sheet, select_candidates  # noqa: F401
from .stage_plan import (  # noqa: F401
    MoveStep,
    PickPlan,
    PlanError,
    RepositionRequired,
    _check,
    _plan_close_path,
    move_ms,
    plan_pick,
    plan_pick_with_fallback,
    plan_regrasp,
    plan_reposition,
)
from .stage_execute import LOG, PickAbort, PickResult, _StepRunner  # noqa: F401
from .round_runner import OracleOrchestrator, RoundResult  # noqa: F401


# ---------------------------------------------------------------------------
# 조립 도우미
# ---------------------------------------------------------------------------


def live_map_vision(path: Path) -> Callable[[], List[DetectedObject]]:
    """`latest.json`을 매번 다시 읽는 비전 공급자."""
    return lambda: VisionBridge.parse_live_map(Path(path))


def build_hardware_orchestrator(
    live_map_path: Path,
    *,
    approved: bool = False,
    robot_base_url: str = "http://127.0.0.1:5560",
    cam_base_url: str = "http://169.254.10.10:5558",
    recorder: Optional[EpisodeRecorder] = None,
    settings: Optional[OrchestratorSettings] = None,
) -> OracleOrchestrator:
    """실기 오케스트레이터. `AGENTS.md` 1-1: 사용자 명시 승인 후 `approved=True`로만 만든다."""
    if not approved:
        raise PermissionError("실기 팔 제어는 사용자 명시 승인 후 approved=True로만 생성합니다.")
    st = settings or load_orchestrator_settings()
    client = HardwareClient(cam_base_url=cam_base_url, robot_base_url=robot_base_url, dry_run=False)
    return OracleOrchestrator(
        HardwareArm(client),
        live_map_vision(live_map_path),
        recorder=recorder if recorder is not None else EpisodeRecorder(fps=st.record_fps),
        frames=HardwareFrames(client, st.camera_top, st.camera_wrist),
        settings=st,
    )


def _plan_summary(plan: PickPlan) -> Dict[str, Any]:
    return {
        "target": {"material": plan.target.material, "track_id": plan.target.track_id,
                   "xy_cm": [plan.target.x_cm, plan.target.y_cm]},
        "grasp_tip_cm": list(plan.grasp_tip_cm),
        "grasp_tilt_deg": plan.grasp.tilt_from_vertical_deg,
        "open_deg": plan.open_deg,
        "close_deg": plan.close_deg,
        "drop": {"method": plan.drop.method, "target_xy_cm": list(plan.drop.target_xy_cm),
                 "carry_height_cm": plan.drop.carry_height_cm},
        "steps": [{"phase": s.phase, "label": s.label, "servo_deg": list(s.servo_deg)} for s in plan.steps],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """오프라인 dry-run 전용 CLI(Pi 미접속): live_map JSON으로 1판을 모의 팔에서 실행·기록한다."""
    ap = argparse.ArgumentParser(description="Oracle 오케스트레이터 오프라인 dry-run (Pi 미접속)")
    ap.add_argument("--live-map", type=Path, required=True, help="latest.json 형식 물체 목록")
    ap.add_argument("--out", type=Path, default=None, help="에피소드 저장 폴더(생략 시 기록 안 함)")
    ap.add_argument("--time-scale", type=float, default=0.05, help="모의 이동 시간 배율")
    args = ap.parse_args(argv)
    st = load_orchestrator_settings()
    objects = VisionBridge.parse_live_map(args.live_map)
    placed: Dict[int, Tuple[float, float]] = {}

    def vision() -> List[DetectedObject]:
        return [replace(o, x_cm=placed[o.track_id][0], y_cm=placed[o.track_id][1]) if o.track_id in placed else o
                for o in objects]

    arm = SimulatedArm(st.park_pose_deg, time_scale=args.time_scale)
    rec = EpisodeRecorder(out_dir=args.out, fps=st.record_fps) if args.out else None
    orch = OracleOrchestrator(arm, vision, recorder=rec, settings=st)
    orch.success_fn = lambda p: placed.__setitem__(p.target.track_id, p.drop.target_xy_cm) or True
    result = orch.run_round()
    print(json.dumps({
        "stop_reason": result.stop_reason,
        "n_success": result.n_success,
        "picks": [{"material": p.material, "motion_ok": p.motion_ok, "frames": p.record.frames,
                   "episode_dir": p.record.episode_dir, "plan": _plan_summary(p.plan) if p.plan else None}
                  for p in result.picks],
        "log": result.log,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

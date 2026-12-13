"""오케스트레이터 공통부: 전역 상수, 실행 설정(`OrchestratorSettings`)과 로더, 집게 각 규칙.

단계별 모듈(`stage_select`·`stage_plan`·`stage_execute`·`round_runner`)이 모두 여기서 상수·설정을 읽는다.
이 모듈은 다른 오케스트레이터 모듈을 가져오지 않는다(의존 방향: settings → ports → select/plan → execute → round → facade).
단위: 길이 cm, 각도 서보도(deg), 시간 s/ms. 실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from .config import ASSETS_DIR, get_arm_profile, load_json_config, load_sheets_5cm, load_task_spec
from .placement import gripper_open_deg

Servo = Tuple[float, ...]

_ORCH_CFG = load_json_config("orchestrator.json")

# 계획·실행·빈손 판정 전역 상수 (원인 파악 및 일관된 제어 규약 관리)
GRASP_MIN_PAD_LOW_LOW_LOAD_CM: float = 0.55  # 저부하 영역(load < 52)에서 집기 시 손끝 패드 최저 여유 하한(cm, 바닥 금지선 0.20cm + 처짐 마진)
GRASP_MIN_PAD_LOW_SOFT_CM: float = 0.48  # 비닐·구긴 종이(압축성 바닥 물체) 저부하 손끝 최저 여유 하한(cm, 바닥 0.20cm + J2 중력 처짐 -0.9° 여유 0.28cm)
GRASP_MIN_PAD_LOW_HIGH_LOAD_CM: float = 0.58  # 고부하 영역(load >= 52)에서 서보 중력 처짐을 감안한 손끝 최저 여유 하한(cm)
GRASP_MIN_PAD_LOW_SOFT_HIGH_LOAD_CM: float = 0.52  # 압축성 물체 고부하(load >= 52) 영역 손끝 최저 여유(cm)
CLOSE_SEG_MIN_PAD_LOW_CM: float = 0.38  # 닫기 보상 구간(open→mid→closed) 중 J2 처짐 시 Pi 0.20cm 바닥 위반을 막는 구간 최저 여유(cm)
GRASP_HIGH_LOAD_THRESH: float = 52.0  # 고부하 어깨 모멘트 기준치(kinematics.shoulder_load 기준)
CONSERVATIVE_MIN_J34_DEG: float = 1.2  # conservative 프로필에서 J3·J4 기계적 한계 근접 방지 최소각(deg)
PAD_OFFSET_CANDIDATES_CM: Tuple[float, ...] = (1.50, 1.10, 0.70, 0.35, 0.0)  # 레거시 LKW_skills 규약: 원거리/부하 한계 시 패드 오프셋 단계 완화(cm)
PAD_OFFSET_PRIMARY_CM: Tuple[float, ...] = (1.50, 1.10)  # 1순위 패드 중심 파지 오프셋(cm, 손끝 얕은 파지로 튀는 현상 방지)
PAD_OFFSET_FALLBACK_CM: Tuple[float, ...] = (0.70, 0.35, 0.0)  # 2순위 원거리/한계 구역 얕은 손끝 파지 폴백 오프셋(cm)
OPEN_GRIPPER_MAX_PAD_OFFSET_CM: float = 1.46  # 열린 집게(J6=40°)의 실제 패드 오프셋 상한(cm)
VINYL_ELONGATED_MIN_ASPECT: float = 1.35  # 단축 정렬 비대칭 스쿱 파지를 우선 적용할 길쭉한 비닐 최소 세장비
VINYL_ALIGNED_OPEN_OFFSETS_CM: Tuple[float, ...] = (1.10, 0.70, 0.35, 0.20, 0.0)  # 길쭉한 비닐 단축 정렬 시 열린 손가락 바닥 간섭 회피용 오픈 패드 오프셋 후보(cm)
VINYL_ALIGNED_CLOSE_OFFSETS_CM: Tuple[float, ...] = (1.10, 0.85, 0.75, 0.65, 0.55, 0.50)  # 길쭉한 비닐 단축 정렬 시 닫히면서 바닥 근처로 파고드는 닫힘 패드 오프셋 후보(cm)
VINYL_ALIGNED_MAX_CLOSED_TIP_Z_CM: float = float(_ORCH_CFG.get("vinyl_aligned_max_closed_tip_z_cm", 1.45))  # 단축 정렬 비닐 파지가 중립 J5=90°보다 우선 선택되기 위한 최대 닫힘 손끝 높이(cm, configs/orchestrator.json)
VINYL_ALIGNED_CLOSE_TILT_TOL_DEG: Tuple[float, ...] = (0.0, 2.0, -2.0, 4.0, -4.0, 6.0, -6.0, 8.0, -8.0, 10.0, -10.0)  # 비닐 비대칭 스쿱 닫기 보상 피치 허용 편차(deg)
CLOSE_TILT_TOL_DEG: Tuple[float, ...] = (0.0, 2.0, -2.0, 4.0, -4.0)  # 열린 접근 기울기 기준으로 닫힘 보상 IK가 허용하는 피치 편차 순서(deg)
COMP_CLOSE_ARM_DELTA_MIN_DEG: float = 0.05  # 집게 닫기 단계에서 팔(J1~J5) 보상 이동량이 이 값 초과 시 /joints 6축 동시 이동(close_comp) 사용(deg)
ADJACENT_PLACED_SKIP_RADIUS_CM: float = 9.2  # 자기 색종이 인접 다중 놓기 구역(최대 반경 8.6cm+여유)에 이미 정렬 완료로 간주해 재집기를 막는 반경(cm)
EMPTY_CLOSE_MIN_CMD_DEG: float = 102.0  # J6 빈손 끝까지 닫힘 조기 차단 검사를 활성화할 최소 닫기 목표각(deg, 야쿠르트·요플레 몸통 105~119° 포함)
COMPRESSIBLE_MATERIALS: Tuple[str, ...] = ("vinyl", "paper")  # 비닐·구긴 종이는 눌려 목표 닫힘각까지 쉽게 수축하므로 J6 빈손 조기 차단 제외
EMPTY_CLOSE_TOL_DEG: float = 2.2  # 목표 닫기각 대비 이 범위 안까지 닫히면 물체를 잡지 못한 빈손으로 판정(deg)
J6_STALL_DELTA_DEG: float = 3.0  # 닫기 명령 후 J6이 열림각+이 값 이내면 집게 닫힘 무반응(j6_stall)으로 판정(deg)
J6_HOLD_EXTRA_DEG: float = 8.0  # 물체 파지 후 운반 중 쥠 유지용 추가 닫힘 여유각(deg). 2026-12-14 사용자 승인 3→8: 서버 상한 HOLD_EXTRA_MAX 8°. 04:20 분홍 팩이 눌려 멈춤각 +6° 닫힘·초코파이 얇은 비닐 빠짐 대응
J6_SETTLE_REREAD_WAIT_S: float = 0.4  # J6 서보 추종 지연 해소를 위한 재판독 대기 시간(s)
SPATIAL_MEMORY_GRID_CM: float = 2.5  # unplannable·missed_spots를 프레임별 track_id 대신 위치 기반으로 기억할 격자 크기(cm)
MIN_RELOCATE_SHIFT_CM: float = 2.5  # 재배치 목표가 최소 이만큼 떨어지도록 밀기 거리(cm)
REPOS_PAD_MIN_LOW_CM: float = 0.55  # 사전 1회 재배치(밀기) 경로의 손끝 최저 여유 하한(cm)
PREGRASP_PAD_Z_EXTRA_CM: Tuple[float, ...] = (1.5, 0.8, 0.0, 4.5)  # 근거리(r<12cm)에서 tip 기준 위 대기 IK가 막힐 때 pad_offset 기준으로 재시도할 추가 높이 후보(cm)
PREGRASP_MIN_TOP_CLEAR_CM: float = 1.0  # pad_offset 기준 위 대기 자세에서 대상 상단 위로 확보할 손끝 최저 여유(cm)
SHEET_BLOCK_NEIGHBOR_RADIUS_CM: float = 8.5  # 내 목적지 색종이 뒤쪽(r_other > r_sheet) 이 반경 안에 미배치 물체가 있으면 먼저 치우도록 내 배치를 미루는 거리(cm)
SHEET_BLOCK_TALL_HEIGHT_CM: float = 4.5  # 빈 색종이에 먼저 놓였을 때 뒤쪽 물체 접근을 막는 최소 높이(cm, 세운 야쿠르트·컵 등)
FINE_MOVE_TOL_DEG: float = 1.5  # 일반 정밀 이동(하강·닫기 보상·놓기) 도착 허용 잔차(deg, Pi 기본 1.0°의 정상 처짐 중단 방지)
HIGH_LOAD_MOVE_TOL_DEG: float = 2.0  # 고부하(load >= 52) 정밀 이동 도착 허용 잔차(deg, Pi 서버 상한 2.0° 이내)
COARSE_MOVE_TOL_DEG: float = 2.0  # 경유점(위 대기·들기·운반·복귀) 대이동 허용 잔차(deg)
CLOSE_COMP_MIDPOINT_MIN_DELTA_DEG: float = 40.0  # 열림→닫힘 J6 변화량이 이 각도를 넘고 선형 보간이 바닥 여유를 치면 중간 경유 IK 1점을 분할 삽입(deg)
J2_GRAVITY_DROOP_DEG: float = float(_ORCH_CFG["j2_gravity_droop_deg"])  # 집기 하강 직후 실측 J2 중력 처짐(deg). 값·근거는 configs/orchestrator.json j2_gravity_droop_*(계획기는 OrchestratorSettings.j2_gravity_droop_deg를 쓴다, 이 이름은 파사드 호환용)
MAX_IK_CANDIDATES_TO_CHECK: int = 18  # 비용 정렬된 IK 쌍 중 위 대기·놓기·안전 검사를 순서대로 확인할 최대 후보 수
MAX_OBJECT_ATTEMPTS: int = 2  # 단계 복구 실패로 포기한 물체의 판 내 최대 시도 수(첫 시도 + 나머지 처리 뒤 1회 재시도, 2026-12-08 사용자 요구)


# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrchestratorSettings:
    """`configs/*.json`에서 모은 실행 설정(숫자 출처는 각 JSON의 *_basis)."""

    profile: str
    park_pose_deg: Servo
    open_deg: float
    ms_per_deg: float
    move_min_ms: int
    move_extra_ms: int
    settle_s: float
    record_fps: int
    record_max_consecutive_errors: int
    record_join_timeout_s: float
    camera_top: str
    camera_wrist: str
    default_j5_deg: float
    approach_above_tip_cm: float
    approach_clear_above_top_cm: float
    pad_mid_from_tip_cm: float
    grasp_z_raise_steps_cm: Tuple[float, ...]
    close_width_ratio: float
    obstacle_margin_cm: float
    on_sheet_margin_cm: float
    materials: Mapping[str, Mapping[str, Any]]
    sheet_centers_cm: Mapping[str, Tuple[float, float]]
    sheet_half_cm: Mapping[str, Tuple[float, float]]
    time_limit_s: float
    vlm_conf_threshold: float
    max_picks: int
    j2_gravity_droop_deg: float = J2_GRAVITY_DROOP_DEG  # 열린 집기 자세 J2 처짐(닫기 경로 검사 시작점)
    gravity_droop_j234_deg: Tuple[float, float, float] = (-0.94, -0.64, -0.66)  # 고부하(load>=gravity_droop_j234_min_load) J2~J4 복합 처짐 벡터(deg)
    gravity_droop_j234_min_load: float = 64.0  # J3·J4 복합 처짐을 적용할 최소 어깨 부하(실측 load_65 기준)
    task1_drop_above_cm: Optional[float] = None
    profile_fallbacks: Tuple[str, ...] = ()  # 기본 프로필 계획이 IK 해 없음 계열로 실패했을 때 순서대로 다시 계획할 프로필
    profile_fallback_on_reasons: Tuple[str, ...] = ()  # 폴백을 허용하는 실패 사유 문구(부분 일치)
    # 거짓이면 선택 단계(stage_select)가 재질을 다시 묻지 않고 검출기 판정을 최종으로 쓴다(Test2 yolo_clip: 검출기 안에서 CLIP 판정 끝).
    select_material_rejudge: bool = True
    test2_carton_grasp: bool = False  # 치수가 알려지지 않은 Test2 종이팩 파지 보정
    profile_fallback_any_reason: bool = False  # 참이면 사유와 상관없이 폴백(판 교착 시 라운드 실행기가 켠다)
    profile_fallback_any_reason_after_resets: int = 0  # 제외 기억 초기화가 이 횟수 이상이면 사유 무관 폴백(0 = 안 함)
    profile_fallback_server_check_profile: Optional[str] = None  # 폴백 계획의 실행 구간을 다시 검사할 서버 등가 프로필(None = 안 함)
    lying_body_enclose_min_tilt: Mapping[str, Any] = field(default_factory=dict)
    drop_fail_fast: Mapping[str, Any] = field(default_factory=dict)  # 놓기 자리 막힘 조기 포기
    close_in_place: Mapping[str, Any] = field(default_factory=dict)  # 팔 고정·집게만 닫기(닫기 보상 생략) 대상 전략
    neighbor_contact_ok: Mapping[str, Any] = field(default_factory=dict)  # 굴러가지 않는 이웃은 약간 닿아도 허용
    sheet_block_chain: Mapping[str, Any] = field(default_factory=dict)  # 목적지 색종이 막힘 사슬·서로 막기 해소
    tall_neighbor_obstacle: Mapping[str, Any] = field(default_factory=dict)  # 세운 키 큰 이웃 외접 원기둥 장애물
    approach_via_lift: Mapping[str, Any] = field(default_factory=dict)  # 대기→위 대기가 이웃을 쓸면 들기 자세 경유
    tall_first: Mapping[str, Any] = field(default_factory=dict)  # 세운 키 큰 물체 먼저 집기
    lying_release: Mapping[str, Any] = field(default_factory=dict)  # 누운 물체 놓기: 판 바로 위·활짝 열기  # 누운 컵 몸통 감싸기 최소 기울기 우선 탐색
    lying_body_enclose_pad_raise_cm: Tuple[float, ...] = ()  # 누운 컵 몸통 감싸기가 접근 검사에 걸릴 때 패드를 올려 다시 볼 값(cm)
    regrasp_max_attempts: int = 0  # 빈손 닫힘 뒤 제자리 재파지 횟수(물체당)
    regrasp_variants: Tuple[Mapping[str, Any], ...] = ()  # 재파지 변형(순서대로 계획을 시도, 처음 통과한 것 1개)
    regrasp_object_time_budget_s: Optional[float] = None  # 물체당 시간 예산: 경과+추정이 넘으면 재파지 생략(None = 안 봄)
    close_tilt_co_solve_max_delta_deg: float = float(_ORCH_CFG.get("close_tilt_co_solve_max_delta_deg", 6.0))
    pull_into_workspace: Mapping[str, Any] = field(
        default_factory=lambda: dict(_ORCH_CFG.get("pull_into_workspace") or {})
    )
    meridian_blocking: Mapping[str, Any] = field(
        default_factory=lambda: dict(_ORCH_CFG.get("meridian_blocking") or {})
    )
    vinyl_aligned_max_closed_tip_z_cm: float = float(_ORCH_CFG.get("vinyl_aligned_max_closed_tip_z_cm", 1.45))
    vinyl_aligned_asym_z: Mapping[str, Any] = field(
        default_factory=lambda: dict(_ORCH_CFG.get("vinyl_aligned_asym_z") or {})
    )
    near_field_paddle_nudge: Mapping[str, Any] = field(
        default_factory=lambda: dict(_ORCH_CFG.get("near_field_paddle_nudge") or {})
    )
    on_sheet_exit_margin_cm: float = float(_ORCH_CFG.get("on_sheet_exit_margin_cm", 2.2))
    # 같은 물체(반경 매칭) 재배치·끌어오기 상한(configs/orchestrator.json reposition_same_object, 2026-12-09 hook_pull 4연속 대응)
    reposition_same_object: Mapping[str, Any] = field(
        default_factory=lambda: dict(_ORCH_CFG.get("reposition_same_object") or {})
    )
    # 넓은 납작 봉지 모서리 집기(configs/orchestrator.json flat_pouch_edge_pinch)
    flat_pouch_edge_pinch: Mapping[str, Any] = field(
        default_factory=lambda: dict(_ORCH_CFG.get("flat_pouch_edge_pinch") or {})
    )
    # YOLO 고신뢰여도 latent 이견(OOD·재질 불일치)이면 VLM 재판정(configs/vision.json latent_vlm_escalation). 빈 dict = 끔
    latent_vlm_escalation: Mapping[str, Any] = field(default_factory=dict)


def task_n_objects(task: Mapping[str, Any], n_objects: Optional[int] = None) -> int:
    """판의 물체 수. 지정이 없으면 `task_spec.json`의 `default_n_objects`(small set 3개)."""
    n = int(task["default_n_objects"]) if n_objects is None else int(n_objects)
    if n < 1:
        raise ValueError(f"물체 수는 1 이상이어야 합니다: {n}")
    return n


def round_time_limit_s(task: Mapping[str, Any], n_objects: Optional[int] = None) -> float:
    """판 시간 한도 = 물체당 시간(`time_limit_per_object_s`, 공지상 60s) × 물체 수."""
    return float(task["time_limit_per_object_s"]) * task_n_objects(task, n_objects)


def load_orchestrator_settings(profile: str = "conservative", n_objects: Optional[int] = None) -> OrchestratorSettings:
    """`orchestrator.json` + `arm_limits.json` + `sheets_5cm.json` + `task_spec.json` + `vision.json`.

    `n_objects`가 판 시간 한도(물체 수 × 60s)와 기본 성공 목표 수(`max_picks`)를 정한다. None이면 small set 3개.
    """
    orch = load_json_config("orchestrator.json")
    regrasp = dict(orch.get("regrasp") or {})
    arm = get_arm_profile(profile)
    sheets = load_sheets_5cm()
    task = load_task_spec()
    vision = load_json_config("vision.json")
    bins = sheets["bins"]
    return OrchestratorSettings(
        profile=arm["name"],
        park_pose_deg=tuple(float(v) for v in arm["park_pose_deg"]),
        open_deg=gripper_open_deg(profile=profile),
        ms_per_deg=float(arm["ms_per_deg"]),
        move_min_ms=int(orch["move_min_ms"]),
        move_extra_ms=int(orch["move_extra_ms"]),
        settle_s=float(sheets["settle_s"]),
        record_fps=int(orch["record_fps"]),
        record_max_consecutive_errors=int(orch["record_max_consecutive_errors"]),
        record_join_timeout_s=2.0,
        camera_top=str(orch["cameras"]["top"]),
        camera_wrist=str(orch["cameras"]["wrist"]),
        default_j5_deg=float(orch["default_j5_deg"]),
        approach_above_tip_cm=float(orch["approach_above_tip_cm"]),
        approach_clear_above_top_cm=float(orch["approach_clear_above_top_cm"]),
        pad_mid_from_tip_cm=float(orch["pad_mid_from_tip_cm"]),
        grasp_z_raise_steps_cm=tuple(float(v) for v in orch["grasp_z_raise_steps_cm"]),
        close_width_ratio=float(orch["close_width_ratio"]),
        obstacle_margin_cm=float(sheets["obstacle_margin_cm"]),
        on_sheet_margin_cm=float(orch["on_sheet_margin_cm"]),
        materials=dict(orch["materials"]),
        sheet_centers_cm={m: (float(b["center_cm"][0]), float(b["center_cm"][1])) for m, b in bins.items()},
        sheet_half_cm={m: (float(b["size_cm"][0]) / 2.0, float(b["size_cm"][1]) / 2.0) for m, b in bins.items()},
        time_limit_s=round_time_limit_s(task, n_objects),
        vlm_conf_threshold=float(vision["vlm_yolo_conf_threshold"]),
        max_picks=task_n_objects(task, n_objects),
        j2_gravity_droop_deg=float(orch["j2_gravity_droop_deg"]),
        gravity_droop_j234_deg=tuple(
            float(v) for v in orch.get("gravity_droop_j234_deg", (orch["j2_gravity_droop_deg"], -0.64, -0.66))
        ),  # type: ignore[arg-type]
        gravity_droop_j234_min_load=float(orch.get("gravity_droop_j234_min_load", 64.0)),
        lying_body_enclose_min_tilt=dict(orch.get("lying_body_enclose_min_tilt") or {}),
        drop_fail_fast=dict(orch.get("drop_fail_fast") or {}),
        close_in_place=dict(orch.get("close_in_place") or {}),
        neighbor_contact_ok=dict(orch.get("neighbor_contact_ok") or {}),
        sheet_block_chain=dict(orch.get("sheet_block_chain") or {}),
        tall_neighbor_obstacle=dict(orch.get("tall_neighbor_obstacle") or {}),
        approach_via_lift=dict(orch.get("approach_via_lift") or {}),
        tall_first=dict(orch.get("tall_first") or {}),
        lying_release=dict(orch.get("lying_release") or {}),
        lying_body_enclose_pad_raise_cm=tuple(float(v) for v in orch.get("lying_body_enclose_pad_raise_cm") or ()),
        profile_fallbacks=tuple(str(p) for p in orch.get("profile_fallbacks") or ()),
        profile_fallback_on_reasons=tuple(str(r) for r in orch.get("profile_fallback_on_reasons") or ()),
        profile_fallback_any_reason_after_resets=int(orch.get("profile_fallback_any_reason_after_resets") or 0),
        profile_fallback_server_check_profile=(
            str(orch["profile_fallback_server_check_profile"])
            if orch.get("profile_fallback_server_check_profile")
            else None
        ),
        regrasp_max_attempts=int(regrasp.get("max_attempts", 0)),
        regrasp_variants=tuple(dict(v) for v in regrasp.get("variants") or ()),
        regrasp_object_time_budget_s=(
            float(regrasp["object_time_budget_s"]) if regrasp.get("object_time_budget_s") is not None else None
        ),
        close_tilt_co_solve_max_delta_deg=float(orch.get("close_tilt_co_solve_max_delta_deg", 6.0)),
        pull_into_workspace=dict(orch.get("pull_into_workspace") or {}),
        meridian_blocking=dict(orch.get("meridian_blocking") or {}),
        vinyl_aligned_max_closed_tip_z_cm=float(orch.get("vinyl_aligned_max_closed_tip_z_cm", 1.45)),
        vinyl_aligned_asym_z=dict(orch.get("vinyl_aligned_asym_z") or {}),
        near_field_paddle_nudge=dict(orch.get("near_field_paddle_nudge") or {}),
        on_sheet_exit_margin_cm=float(orch.get("on_sheet_exit_margin_cm", 2.2)),
        reposition_same_object=dict(orch.get("reposition_same_object") or {}),
        flat_pouch_edge_pinch=dict(orch.get("flat_pouch_edge_pinch") or {}),
        latent_vlm_escalation=dict(vision.get("latent_vlm_escalation") or {}),
    )


# ---------------------------------------------------------------------------
# 집게 닫힘 각
# ---------------------------------------------------------------------------

_GEOM = np.load(str(ASSETS_DIR / "gripper_geom.npz"))
_J6_TABLE = np.asarray(_GEOM["j6"], float)
_GAP_TABLE_CM = np.asarray(_GEOM["gap"], float) * 100.0
_KEEP = (_J6_TABLE >= 30.0) & (_J6_TABLE <= 165.0)  # 원본 LKW_robot.py:218 과 같은 유효 구간
_J6_TABLE, _GAP_TABLE_CM = _J6_TABLE[_KEEP], _GAP_TABLE_CM[_KEEP]


def finger_gap_cm(j6_deg: float) -> float:
    """J6(도)에서 두 손끝 안쪽 간격(cm). `gripper_geom.npz` gap 표 보간."""
    return float(np.interp(j6_deg, _J6_TABLE, _GAP_TABLE_CM))


def close_angle_for_width(width_cm: float, ratio: float) -> float:
    """물체 폭×ratio 간격이 되는 J6(도). 원본 `LKW_robot.close_angle()`과 같은 규칙."""
    if not math.isfinite(width_cm) or width_cm <= 0.0:
        raise ValueError(f"물체 폭이 잘못되었습니다: {width_cm}")
    target = width_cm * ratio
    if target > float(_GAP_TABLE_CM.max()):
        raise ValueError(f"닫기 간격 {target:.2f}cm가 집게 최대 간격 {_GAP_TABLE_CM.max():.2f}cm보다 큼")
    order = np.argsort(_GAP_TABLE_CM, kind="stable")
    return float(np.interp(target, _GAP_TABLE_CM[order], _J6_TABLE[order]))

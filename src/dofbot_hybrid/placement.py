"""5×5cm 색종이 중심 판정 기반 초경량 놓기 계획기.

기존 15cm 색종이 전제 발자국 격자 탐색(`LKW_place_motion.py`) 대신:
1. 전 재질(`paper`, `vinyl`, `plastic`)을 5cm 색종이 중심 판정으로 통일.
2. 1순위로 집은 자세에서 J1만 회전(극좌표 보존) + 반경 보정을 시도하고,
   불가 시 색종이 중심 `±0.5cm`에서 `solve_continuous_pitch`로 최적 해를 고른다.
3. 운반 높이(`14, 16, 12, 10cm`) 중 이웃 원기둥 충돌을 피하는 경유점을 생성한다.
4. 놓기·후퇴의 집게 열림 각은 `configs/arm_limits.json`의 `park_pose_deg[5]`를 읽는다
   (키가 없으면 `DEFAULT_GRIPPER_OPEN_DEG=40.0`, 근거 `experiments/20261207_hw_calib/README.md`).

실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import get_arm_profile, load_arm_limits, load_sheets_5cm, load_task_spec
from .drop_orientation import (
    DropOrientationChoice,
    DropOrientationConfig,
    DropOrientationOptimizer,
    HeldObjectFootprint,
    sheet_yaw_from_config,
)
from .grasp_policies import AttachedObject, CarryHeightPolicy, DropRelaxationPolicy, HeldObjectSweepChecker, OverhaulConfig
from .kinematics import (
    OFFSETS_DEG,
    TIP_CORR_CM,
    base_angle,
    gripper_low_points_cm,
    servo_to_real,
    solve_continuous_pitch,
    tip_state,
)
from .safety import Obstacle, check_segment


# 2026-12-07 실기 4조건 대조(`experiments/20261207_hw_calib/README.md`): 열림 출발 30°는 닫기 무반응 3/20,
# 40°는 0/20. `arm_limits.json`에 `park_pose_deg`가 없을 때만 쓰는 기본값이다(실값은 설정 파일이 우선).
DEFAULT_GRIPPER_OPEN_DEG: float = 40.0
_J6 = 5  # 집게 관절 인덱스
DROP_MIN_PAD_LOW_CM: float = 0.75  # 놓기 자세에서 서보 ~1° 중력 처짐이 발생해도 Pi 금지선(0.20cm)에 걸리지 않도록 확보하는 손끝 최소 여유(cm)
DROP_Z_RAISE_CANDIDATES_CM: Tuple[float, ...] = (0.0, 0.4, 0.8, 1.2)  # 놓기 자세 바닥 여유 확보를 위해 z를 단계적으로 올리는 후보(cm)
POLAR_RADIUS_MATCH_TOL_CM: float = 0.5  # 집기↔놓기 반경 차가 색종이 중심 여유(0.5cm) 이내일 때만 J1 극좌표 회전 후보 허용(cm)
POLAR_TIP_Z_DROP_TOL_CM: float = 0.15  # J1 회전 시 베이스 기울기로 실제 손끝 높이가 drop_z_cm 대비 이 값보다 더 낮아지면 거부(cm)
OCCUPIED_SHEET_RADIUS_CM: float = 4.5  # 같은 재질 물체가 색종이 중심에 이미 있다고 판단하는 반경(cm)
ADJACENT_DROP_RADII_CM: Tuple[float, ...] = (6.8, 7.8, 8.6)  # 색종이 점유 시 인접 다중 놓기 반경 후보(cm)
ADJACENT_DROP_MIN_CLEAR_CM: float = 3.0  # 인접 놓기 시 이웃 장애물 외곽과의 최소 여유 거리(cm)
ADJACENT_MAX_PER_RADIUS: int = 3  # 인접 다중 놓기 각 반경별 상위 후보 탐색 개수
DROP_CENTER_COMPENSATE_MIN_CM: float = 1.5  # Step C 지시서 C.1의 편심 보정 시작점
WORKSPACE_MIN_DROP_RADIUS_CM: float = 9.5  # 기존 인접 놓기·운반 작업 반경 하한
WORKSPACE_MIN_DROP_Y_CM: float = 6.0  # 기존 인접 놓기의 전방 작업 하한
PLACEMENT_CONSERVATIVE_MIN_J34_DEG: float = 1.2  # conservative 프로필 J3/J4 0° 경계 이탈(-0.3° 등) 방지 최소각(deg)
DEFAULT_EXTRA_CARRY_HEIGHT_CM: float = 18.0  # 운반 중 이웃 회피를 위한 최상위 추가 통로 높이(cm)
DROP_ORIENTATION_MAX_J5_TRIES: int = 4  # 놓기 방위 최적화 시 지점마다 IK를 시도할 상위 J5 후보 수(탐색 시간 상한)

_DropOption = Tuple[float, float, float, DropOrientationChoice | None]
_DropCandidate = Tuple[str, Tuple[float, float], float, Tuple[float, ...], float, DropOrientationChoice | None]


def gripper_open_deg(arm_cfg: Optional[Mapping[str, Any]] = None, *, profile: str = "conservative") -> float:
    """집게 열림 각(도) = `arm_limits.json`의 `park_pose_deg[5]`. 키가 없거나 짧으면 40.0.

    값이 프로필의 J6 한계 밖이면 조용히 자르지 않고 `ValueError`를 낸다(설정 오류를 실기 전에 드러내기 위함).
    `arm_cfg`는 시험용 주입 인자이며, 생략하면 `configs/arm_limits.json`을 읽는다.
    """
    cfg = load_arm_limits() if arm_cfg is None else arm_cfg
    park = cfg.get("park_pose_deg")
    value = float(park[_J6]) if isinstance(park, (list, tuple)) and len(park) > _J6 else DEFAULT_GRIPPER_OPEN_DEG
    lo, hi = (float(v) for v in get_arm_profile(profile)["limits"][_J6])
    if not lo <= value <= hi:
        raise ValueError(f"집게 열림 각 {value}°가 '{profile}' J6 한계 [{lo}, {hi}] 밖입니다.")
    return value


@dataclass(frozen=True)
class DropPlan:
    """5cm 색종이 놓기 경로 계획 결과."""

    ok: bool
    material: str
    method: str  # polar_j1 | center_continuous_ik | center_upright_ik | adjacent_occupied_sheet | adjacent_collision_fallback | none
    reason: str
    target_xy_cm: Tuple[float, float]
    drop_z_cm: float
    carry_height_cm: float
    waypoints_servo: Tuple[Tuple[float, ...], ...]  # (lift, carry_above, drop, retreat)
    gripper_open_deg: float = DEFAULT_GRIPPER_OPEN_DEG  # 놓기·후퇴에 쓴 집게 열림 각
    drop_open_servo: Tuple[float, ...] = ()  # drop 자세에서 J6만 열림 각으로 바꾼 자세(실패 시 빈 튜플)
    drop_j5_real_deg: Optional[float] = None  # 놓기 자세 실제 J5각(방위 최적화 시 집기 J5와 다를 수 있음)
    retreat_pre_servo: Tuple[float, ...] = ()  # 연 뒤 수직 후퇴 전 집게 축 방향으로 손가락을 빼는 자세(없으면 빈 튜플)
    orientation: Optional[Mapping[str, Any]] = field(default=None, compare=False)  # 놓인 뒤 OBB 평가 요약

    @property
    def failure_detail(self) -> str:
        """이웃 충돌 / 경계 이탈 / IK 실패를 구분한 진단 문자열(골든 스냅샷 필드 비파괴)."""
        return str(getattr(self, "_failure_detail", self.reason))


def _axial_retreat_pose(
    q_open: Sequence[float], dists_cm: Sequence[float], *, profile: str, min_j34: float,
) -> Optional[Tuple[float, ...]]:
    """연 놓기 자세에서 집게 축을 따라 손끝을 뒤로 뺀 자세(기울기·J5·J6 유지). 긴 거리부터 시도한다.

    DOFBOT은 반경 15cm 근처에서 기울기를 그대로 둔 채 수직으로는 1~2cm밖에 못 올린다(1cm당 최소 기울기 약 4°↑, 2026-12-12
    오프라인 IK). 집게 축 방향은 3cm 안팎까지 같은 기울기로 풀린다. IK 기울기 기준이 FK와 약 0.5° 달라 ±2° 안에서 찾고
    FK 방향(코사인 ≥ cos 2°)·손끝 위치(0.3cm)로 확인한다.
    """
    real = servo_to_real(list(q_open))
    tip_m, dir_v, t_abs = tip_state(real)
    d = [float(v) for v in dir_v]
    x0, y0, z0 = (float(v) * 100.0 for v in tip_m)
    cos_tol = math.cos(math.radians(2.0))
    for dist in dists_cm:
        px, py, pz = x0 - dist * d[0], y0 - dist * d[1], z0 - dist * d[2]
        for k in (0, -1, 1, -2, 2, -3, 3, -4, 4):
            for sgn in (1.0, -1.0):
                t_try = round(sgn * (t_abs + 0.5 * k), 2)
                sol = solve_continuous_pitch(
                    px, py, pz, profile=profile, preferred_mode="auto", j5_deg=float(real[4]),
                    gripper_deg=float(q_open[5]), pitch_candidates=(t_try,), min_servo_j34_deg=min_j34,
                    preferred_tilt_deg=t_try,
                )
                if sol is None:
                    continue
                tip2, dir2, _ = tip_state(servo_to_real(list(sol.servo_deg)))
                ok_pos = math.dist((float(tip2[0]) * 100.0, float(tip2[1]) * 100.0, float(tip2[2]) * 100.0), (px, py, pz)) <= 0.3
                if ok_pos and sum(float(u) * float(v) for u, v in zip(dir2, d)) >= cos_tol:
                    return tuple(float(v) for v in sol.servo_deg[:5]) + (float(q_open[5]),)
    return None


# 누운 물체 놓기 후보에 더할 기울기(°): 손가락 축 방향 빼기용 J4 여유를 만든다(오프라인 IK 2026-12-12: 기울기 26~28° 놓기는 2~3cm 빼기 가능).
TILTED_RELEASE_EXTRA_DEG: Tuple[float, ...] = (6.0, 10.0, 14.0, 18.0)

def _polar_j1_candidate(
    grasp_servo: Sequence[float],
    target_x_cm: float,
    target_y_cm: float,
    drop_z_cm: float,
    center_margin_cm: float,
) -> Optional[Tuple[float, ...]]:
    """집은 자세의 J2~J6을 유지하고 J1만 돌린 뒤 실제 FK가 목표 중심·높이를 만족하는지 검증한다."""
    j1_servo = base_angle(target_x_cm + float(TIP_CORR_CM[0]), target_y_cm + float(TIP_CORR_CM[1])) - float(OFFSETS_DEG[0])
    cand = list(grasp_servo)
    cand[0] = round(j1_servo, 3)
    real = servo_to_real(cand)
    tip_m, _, _ = tip_state(real)
    act_x_cm = float(tip_m[0]) * 100.0
    act_y_cm = float(tip_m[1]) * 100.0
    act_z_cm = float(tip_m[2]) * 100.0
    if math.hypot(act_x_cm - target_x_cm, act_y_cm - target_y_cm) > center_margin_cm:
        return None
    if act_z_cm < drop_z_cm - POLAR_TIP_Z_DROP_TOL_CM:
        return None
    return tuple(cand)


def _plan_stack_on_same_material(
    material: str,
    grasp_servo_deg: Sequence[float],
    neighbors: Sequence[Obstacle],
    cx: float,
    cy: float,
    above_cm: float,
    *,
    profile: str,
    open_deg: Optional[float],
    sheet_centers_cm: Optional[Mapping[str, Tuple[float, float]]],
    attached: Optional[AttachedObject],
) -> Optional[DropPlan]:
    """같은 재질 물체가 색종이를 점유해 중심·인접 놓기가 모두 막히면, 말랑한 재질만 그 위에 얹어 놓는다.

    2026-12-11 실기: 비닐 색종이에 걸친 투명 비닐(약 16cm) 때문에 초코파이 놓기가 '놓기 IK 해 없음'으로 반복 실패.
    시험은 물체를 해당 색종이 위로 옮기는 것이라 같은 재질 두 개는 겹칠 수밖에 없다(5×5cm 색종이, 물체가 더 큼).
    허용 재질·여유는 `configs/sheets_5cm.json` stack_on_same_material. 점유 물체는 충돌 지도에서 빼고, 놓는 높이를
    점유 물체 높이 + 여유만큼 올린다. 다른 재질 이웃은 그대로 검사한다.
    """
    rule = load_sheets_5cm().get("stack_on_same_material") or {}
    if material not in tuple(rule.get("materials", ())):
        return None
    occ = [
        obs for obs in neighbors
        if obs.name.startswith(f"{material}#") and math.hypot(obs.x_cm - cx, obs.y_cm - cy) <= OCCUPIED_SHEET_RADIUS_CM
    ]
    if not occ:
        return None
    occ_h = max(float(obs.height_cm) for obs in occ)
    # 높은 점유 물체(세운 종이팩 12cm 등) 위에 얹으면 꼭대기 면이 좁아 굴러 떨어진다(2026-12-11 실기 장면: 파랑 위 세운 팩).
    if occ_h > float(rule.get("max_occupant_height_cm", 99.0)):
        return None
    rest = tuple(obs for obs in neighbors if obs not in occ)
    plan = plan_center_drop(
        material, grasp_servo_deg, rest,
        profile=profile,
        drop_above_grasp_tip_cm=float(above_cm) + occ_h + float(rule.get("extra_clear_cm", 0.5)),
        open_deg=open_deg,
        sheet_centers_cm=sheet_centers_cm,
        attached=attached,
    )
    if not plan.ok:
        return None
    return replace(plan, method="stack_on_same_material", reason=f"OK(같은 재질 {len(occ)}개 위에 얹기, 높이 +{occ_h:.1f}cm)")


def sheet_local_offset_cm(material: str, x_cm: float, y_cm: float,
                          sheets_cfg: Optional[Mapping[str, Any]] = None) -> Optional[Tuple[float, float]]:
    """점(x,y)을 `material` 색종이 좌표계(중심 원점, 색종이 yaw 반영)로 옮긴 (u, v). 모르는 재질이면 None."""
    cfg = sheets_cfg if sheets_cfg is not None else load_sheets_5cm()
    b = (cfg.get("bins") or {}).get(material)
    if b is None:
        return None
    cx, cy = float(b["center_cm"][0]), float(b["center_cm"][1])
    yaw = math.radians(float(b.get("yaw_deg", 0.0)))
    dx, dy = float(x_cm) - cx, float(y_cm) - cy
    return (dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw))


def inside_sheet(material: str, x_cm: float, y_cm: float, margin_cm: Optional[float] = None,
                 sheets_cfg: Optional[Mapping[str, Any]] = None) -> bool:
    """물체 중심이 자기 색종이 사각형(반변 + 여유) 안인지. 시험 성공 판정용(작업 호 안 판정 `inside`와 다르다).

    여유 기본값은 `sheets_5cm.json` success_on_sheet_margin_cm.
    """
    cfg = sheets_cfg if sheets_cfg is not None else load_sheets_5cm()
    uv = sheet_local_offset_cm(material, x_cm, y_cm, cfg)
    if uv is None:
        return False
    b = cfg["bins"][material]
    hx, hy = float(b["size_cm"][0]) / 2.0, float(b["size_cm"][1]) / 2.0
    m = float(cfg.get("success_on_sheet_margin_cm", 0.5) if margin_cm is None else margin_cm)
    return abs(uv[0]) <= hx + m and abs(uv[1]) <= hy + m


def plan_center_drop(
    material: str,
    grasp_servo_deg: Sequence[float],
    neighbors: Sequence[Obstacle] = (),
    *,
    profile: str = "conservative",
    drop_above_grasp_tip_cm: Optional[float] = None,
    open_deg: Optional[float] = None,
    sheet_centers_cm: Optional[Mapping[str, Tuple[float, float]]] = None,
    held_footprint: Optional[HeldObjectFootprint] = None,
    orientation_optimizer: Optional[DropOrientationOptimizer] = None,
    allow_relaxed_edge_drop: bool = False,
    attached: Optional[AttachedObject] = None,
    upright_max_tilt_deg: Optional[float] = None,
    release_open_deg: Optional[float] = None,
    level_release_clear_cm: Optional[float] = None,
    release_retreat_cm: Optional[Sequence[float]] = None,
    allow_collision_fallback: bool = True,
) -> DropPlan:
    """집은 물체를 5cm 색종이 중심으로 옮겨 놓는 경유점 계획을 생성한다.

    `attached`(D2, 기본 꺼짐 플래그와 함께): 집은 물체 표본점. `dynamic_carry_height.enabled`면 하단 돌출로 운반 높이 후보를
    다시 고르고, `held_object_sweep.enabled`면 운반 3구간(lift·carry·하강)에서 물체가 바닥·이웃을 쓸지 않는지 추가 검사한다.

    `open_deg`를 생략하면 `gripper_open_deg()`(= `park_pose_deg[5]`, 기본 40.0)를 쓴다.
    `sheet_centers_cm`를 주면 해당 좌표를 우선 사용하고, 생략하면 `load_sheets_5cm()`를 읽는다.
    `held_footprint`를 주면 `DropOrientationOptimizer`로 놓인 뒤 OBB(이웃 여유·경계·색종이 정렬·J5 회전량)를
    평가해 놓기 J5를 고른다. `polar_j1`도 놓인 OBB가 이웃 충돌/경계 침범이면 건너뛴다.
    생략하면 기존 동작(집기 J5 고정)과 동일하다.
    `upright_max_tilt_deg`가 주어지면 부착물의 바닥 축으로 중심·하단 여유를 맞추고 인접·적층 폴백 없이 검사한다.
    `release_open_deg`: 놓을 때 이 각도까지 활짝 연다(구간 검사 실패 시 `open_deg`로 되돌림). 누운 물체가 40° 열림에서
    손가락에 걸려 끌려가는 것 방지(orchestrator.json lying_release).
    `level_release_clear_cm`: 부착물(`attached`) 최저점이 판 위 이 높이에 오도록 놓기 높이를 맞춘다(집을 때와 놓을 때
    기울기 차이로 한쪽 끝이 먼저 닿아 밀리는 것 방지, 너무 높으면 내림).
    `allow_collision_fallback`: False면 색종이 안이 이웃에 막혔을 때 색종이 옆(adjacent_collision_fallback, 시험상 실패)으로
    빠지지 않고 막은 이웃 이름과 함께 실패를 돌려준다(호출자가 그 이웃만 완화하거나 그 이웃을 먼저 옮기게, 2026-12-12).
    `release_retreat_cm`: 연 뒤 먼저 집게 축을 따라 이 거리(긴 것부터)만큼 빼고 위 대기로 간다(운반 위 대기 자세로 곧장 가면
    기울기가 크게 바뀌며 벌어진 손가락이 물체 높이에서 옆으로 쓸어 친다, 2026-12-12 5차 실기 요플레). 안 풀리면 기존.
    """
    open_j6 = gripper_open_deg(profile=profile) if open_deg is None else float(open_deg)
    cfg = load_sheets_5cm()
    arc_cfg = load_task_spec()["workspace_arc"]
    arc_x, arc_y = (float(v) for v in arc_cfg["center_cm"])
    arc_r = float(arc_cfg["radius_cm"])
    if sheet_centers_cm is not None:
        if material not in sheet_centers_cm:
            raise ValueError(f"알 수 없는 재질: {material}")
        cx, cy = float(sheet_centers_cm[material][0]), float(sheet_centers_cm[material][1])
    else:
        if material not in cfg["bins"]:
            raise ValueError(f"알 수 없는 재질: {material}")
        bin_info = cfg["bins"][material]
        cx, cy = float(bin_info["center_cm"][0]), float(bin_info["center_cm"][1])

    real_grasp = servo_to_real(grasp_servo_deg)
    grasp_tip_m, _, grasp_tilt = tip_state(real_grasp)
    grasp_x_cm = float(grasp_tip_m[0]) * 100.0
    grasp_y_cm = float(grasp_tip_m[1]) * 100.0
    grasp_z_cm = float(grasp_tip_m[2]) * 100.0

    above = float(cfg["drop_above_grasp_tip_cm"] if drop_above_grasp_tip_cm is None else drop_above_grasp_tip_cm)
    drop_z_cm = max(1.0, round(grasp_z_cm + above, 2))
    j5_deg = float(real_grasp[4])
    j6_deg = float(grasp_servo_deg[5])

    # 놓기 방위 최적화(선택): 지점별 상위 J5 후보 목록과 평가 결과
    optimizer: Optional[DropOrientationOptimizer] = None
    sheet_yaw = 0.0
    if held_footprint is not None:
        optimizer = orientation_optimizer or DropOrientationOptimizer(profile, DropOrientationConfig(
            min_clearance_cm=float(cfg["obstacle_margin_cm"]),
            arc_center_cm=(arc_x, arc_y),
            arc_radius_cm=arc_r,
        ))
        sheet_yaw = sheet_yaw_from_config(material, cfg)
    compensate = held_footprint is not None and held_footprint.eccentric_cm >= DROP_CENTER_COMPENSATE_MIN_CM
    reach_max = float(get_arm_profile(profile)["reach_max_cm"])
    center_free = False
    saw_collision_reject = False
    saw_boundary_reject = False
    saw_ik_attempt = False
    blocker_names: Dict[str, None] = {}  # 놓기 후보를 막은 이웃 이름(실패 사유 보고 → 막힌 이웃만 완화, 2026-12-12)

    def _blocked_by(c: Any) -> None:
        name = str(getattr(c, "blocker", "") or "")
        if name:
            blocker_names[name] = None

    def _in_workspace(px: float, py: float) -> bool:
        return (
            WORKSPACE_MIN_DROP_RADIUS_CM <= math.hypot(px, py) <= reach_max
            and math.hypot(px - arc_x, py - arc_y) <= arc_r
            and py >= WORKSPACE_MIN_DROP_Y_CM
        )

    def _drop_options(
        px: float, py: float, *, compensated: bool = False, strict: bool = False, adjacent: bool = False,
    ) -> List[_DropOption]:
        nonlocal center_free, saw_collision_reject, saw_boundary_reject
        if optimizer is None or held_footprint is None:
            return [(px, py, j5_deg, None)]
        ranked = optimizer.rank(
            held_footprint, (px, py), neighbors=neighbors, sheet_yaw_deg=sheet_yaw,
            center_compensate=compensated,
        )
        options: List[_DropOption] = []
        has_margin = any(optimizer.acceptable(c) for c in ranked)
        for c in ranked:
            if not c.collision_free:
                if float(c.clearance_cm) < 0.0:
                    saw_collision_reject = True
                    _blocked_by(c)
                if not c.inside:
                    saw_boundary_reject = True
                continue
            xy = held_footprint.drop_xy_for_object_center((px, py), c.j5_real_deg) if compensated else (px, py)
            if xy is None or ((compensated or strict) and not _in_workspace(*xy)):
                saw_boundary_reject = True
                continue
            if adjacent and not _adjacent_clear(*xy):
                saw_collision_reject = True
                _adjacent_blockers(*xy)
                continue
            if not adjacent and not strict:
                center_free = True
            if (has_margin or compensated or strict) and not optimizer.acceptable(c):
                saw_collision_reject = True
                _blocked_by(c)
                continue
            tx, ty = xy
            options.append((tx, ty, c.j5_real_deg, c))
            if len(options) >= DROP_ORIENTATION_MAX_J5_TRIES:
                break
        return options

    def _drop_floor_ok(q_closed: Sequence[float]) -> bool:
        """닫힌 놓기 자세와 연 직후(open_j6) 자세 모두 서보 처짐 여유(`DROP_MIN_PAD_LOW_CM`) 이상인지 확인한다."""
        q_open = tuple(q_closed[:5]) + (open_j6,)
        for q_chk in (q_closed, q_open):
            _, _, p_low = gripper_low_points_cm(servo_to_real(q_chk))
            if p_low < DROP_MIN_PAD_LOW_CM:
                return False
        return True

    def _adjacent_blockers(px: float, py: float) -> None:
        for obs in neighbors:
            if math.hypot(px - obs.x_cm, py - obs.y_cm) < obs.radius_cm + ADJACENT_DROP_MIN_CLEAR_CM:
                blocker_names[str(obs.name)] = None

    def _adjacent_clear(px: float, py: float) -> bool:
        return all(
            math.hypot(px - obs.x_cm, py - obs.y_cm) >= obs.radius_cm + ADJACENT_DROP_MIN_CLEAR_CM
            for obs in neighbors
        )

    offset = float(cfg.get("center_margin_cm", 0.5))
    xy_candidates = [
        (cx, cy),
        (cx, cy - offset),
        (cx, cy + offset),
        (cx - offset, cy),
        (cx + offset, cy),
    ]

    grasp_r = math.hypot(grasp_x_cm, grasp_y_cm)
    target_r = math.hypot(cx, cy)

    drop_candidates: List[_DropCandidate] = []
    orientation_notes: List[str] = []

    # 같은 재질 물체가 이미 색종이 중심에 놓여 있으면 중심 후보 대신 인접 안전 구역(다중 놓기)을 우선 탐색
    occupied_same_mat = any(
        obs.name.startswith(f"{material}#") and math.hypot(obs.x_cm - cx, obs.y_cm - cy) <= OCCUPIED_SHEET_RADIUS_CM
        for obs in neighbors
    )

    tilts = [float(t) for t in sorted(range(0, 85, 2), key=lambda t: abs(t - grasp_tilt))]
    min_j34 = PLACEMENT_CONSERVATIVE_MIN_J34_DEG if profile == "conservative" else 0.0

    def _solve_drop(
        option: _DropOption, z_try: float, method: str, *, strict_obb: bool = False, adjacent: bool = False,
    ) -> _DropCandidate | None:
        nonlocal saw_ik_attempt, saw_boundary_reject, saw_collision_reject
        saw_ik_attempt = True
        px, py, j5_try, choice = option
        sol = solve_continuous_pitch(
            px, py, z_try, profile=profile, preferred_mode="auto", j5_deg=j5_try,
            gripper_deg=j6_deg, pitch_candidates=tilts, min_pad_low_cm=DROP_MIN_PAD_LOW_CM,
            min_servo_j34_deg=min_j34, preferred_tilt_deg=grasp_tilt, also_check_open_deg=open_j6,
        )
        if sol is None or not _drop_floor_ok(sol.servo_deg):
            return None
        if level_release_clear_cm is not None and attached is not None:
            # 판 바로 위: 쥔 물체 최저점을 판 위 level_release_clear_cm에 맞춘다(2회 반복 보정).
            for _ in range(2):
                low = float(attached.world_pts_cm(sol.servo_deg)[:, 2].min())
                dz = float(level_release_clear_cm) - low
                if abs(dz) <= 0.05:
                    break
                z_new = round(z_try + dz, 2)
                sol_new = solve_continuous_pitch(
                    px, py, z_new, profile=profile, preferred_mode="auto", j5_deg=j5_try,
                    gripper_deg=j6_deg, pitch_candidates=tilts, min_pad_low_cm=DROP_MIN_PAD_LOW_CM,
                    min_servo_j34_deg=min_j34, preferred_tilt_deg=grasp_tilt, also_check_open_deg=open_j6,
                )
                if sol_new is None or not _drop_floor_ok(sol_new.servo_deg):
                    break
                sol, z_try = sol_new, z_new
        if strict_obb and optimizer is not None and held_footprint is not None and choice is not None:
            actual = (sol.tip_cm[0] - TIP_CORR_CM[0], sol.tip_cm[1] - TIP_CORR_CM[1])
            actual_choice = optimizer.evaluate(
                held_footprint, actual, j5_try, neighbors=neighbors, sheet_yaw_deg=sheet_yaw,
                tags=choice.tags,
            )
            if not _in_workspace(*actual) or not optimizer.acceptable(actual_choice):
                if not _in_workspace(*actual) or not actual_choice.inside:
                    saw_boundary_reject = True
                else:
                    saw_collision_reject = True
                    _blocked_by(actual_choice)
                return None
            if adjacent and not _adjacent_clear(*actual):
                saw_collision_reject = True
                _adjacent_blockers(*actual)
                return None
            choice = actual_choice
        return method, (px, py), z_try, sol.servo_deg, j5_try, choice

    if upright_max_tilt_deg is not None:
        # 기존 평면 편심 보정은 피치가 바뀌어 생기는 바닥축 이동을 보지 못한다.
        # 원래 색종이 중심에서 병 바닥을 풀고 인접점·높은 투하는 후보에 넣지 않는다.
        choice = (
            optimizer.evaluate(held_footprint, (cx, cy), j5_deg, neighbors=neighbors, sheet_yaw_deg=sheet_yaw)
            if optimizer is not None and held_footprint is not None and not occupied_same_mat else None
        )
        if choice is not None and (not _in_workspace(cx, cy) or not optimizer.acceptable(choice)):
            choice = None
        if attached is None or held_footprint is None or choice is None:
            return DropPlan(False, material, "none", "병 바닥 중심 놓기 자리 점유 또는 이웃 간섭",
                            (cx, cy), drop_z_cm, 0.0, (), open_j6)
        for pitch in tilts:
            # 초기 손끝은 기존 중심 목표. 이후 부착 모델의 바닥 중심·최저점 오차만큼 수정한다.
            px, py, pz = cx, cy, drop_z_cm
            for _ in range(3):
                sol = solve_continuous_pitch(
                    px, py, pz, profile=profile, preferred_mode="auto", j5_deg=j5_deg,
                    gripper_deg=j6_deg, pitch_candidates=(pitch,), min_pad_low_cm=DROP_MIN_PAD_LOW_CM,
                    min_servo_j34_deg=min_j34, also_check_open_deg=open_j6,
                )
                if sol is None or not _drop_floor_ok(sol.servo_deg) or not _in_workspace(px, py):
                    break
                # 부착물의 3×3 수직선에서 바닥·꼭지 중심과 가장 낮은 바닥점을 얻는다.
                pts = attached.world_pts_cm(sol.servo_deg).reshape(-1, 3, 3)
                bottom = pts[:, 0, :].mean(axis=0)
                axis = pts[:, 2, :].mean(axis=0) - bottom
                tilt = math.degrees(math.atan2(math.hypot(*axis[:2]), axis[2]))
                if tilt > upright_max_tilt_deg:
                    break
                bottom_z = float(pts[:, 0, 2].min())
                dx, dy, dz = cx - bottom[0], cy - bottom[1], above - bottom_z
                # 연속 IK의 FK 목표 정밀도(~0.01cm)보다 넓고 색종이 여유보다 좁은 수렴 문턱.
                if math.dist((dx, dy, dz), (0.0, 0.0, 0.0)) <= 0.03:
                    drop_candidates.append(("center_upright_ik", (float(px), float(py)), float(sol.tip_cm[2]),
                                            sol.servo_deg, j5_deg, choice))
                    break
                px, py, pz = px + dx, py + dy, pz + dz
        if not drop_candidates:
            return DropPlan(False, material, "none", "병 바닥 중심·직립 놓기 IK 해 없음",
                            (cx, cy), drop_z_cm, 0.0, (), open_j6)

    if upright_max_tilt_deg is None and not occupied_same_mat:
        if not compensate and abs(grasp_r - target_r) <= POLAR_RADIUS_MATCH_TOL_CM:
            polar_q = _polar_j1_candidate(grasp_servo_deg, cx, cy, drop_z_cm, offset)
            polar_ok = polar_q is not None and _drop_floor_ok(polar_q)
            pc: DropOrientationChoice | None = None
            if polar_ok and optimizer is not None and held_footprint is not None:
                # J1만 돌리면 J5 실제각은 그대로 → 물체가 J1 회전만큼 같이 돈다. 놓인 OBB가 나쁘면 건너뛴다.
                pc = optimizer.evaluate(held_footprint, (cx, cy), j5_deg, neighbors=neighbors, sheet_yaw_deg=sheet_yaw)
                if not optimizer.acceptable(pc):
                    polar_ok = False
                    orientation_notes.append(
                        f"polar_j1 건너뜀: 여유 {pc.clearance_cm:.2f}cm, 경계 이탈 {pc.outside_cm:.2f}cm"
                    )
            if polar_ok and polar_q is not None:
                drop_candidates.append(("polar_j1", (cx, cy), drop_z_cm, polar_q, j5_deg, pc))

        for compensated in ((True, False) if compensate else (False,)):
            options = [_drop_options(px, py, compensated=compensated) for px, py in xy_candidates]
            for dz_drop in DROP_Z_RAISE_CANDIDATES_CM:
                z_try = round(drop_z_cm + dz_drop, 2)
                found = False
                for point_options in options:
                    for option in point_options:
                        candidate = _solve_drop(option, z_try, "center_continuous_ik", strict_obb=compensated)
                        if candidate is not None:
                            drop_candidates.append(candidate)
                            found = True
                            if not compensated:
                                break
                    if found:
                        break
    center_blocked = upright_max_tilt_deg is None and held_footprint is not None and not occupied_same_mat and not center_free
    if center_blocked:
        # 중심 주변이 막히면 가장자리 여유를 뺀 색종이 내부부터 탐색한다. OBB는 줄이지 않는다.
        size = cfg["bins"].get(material, {}).get("size_cm")
        if size is not None:
            hx, hy = (max(0.0, float(v) / 2.0 - float(cfg["edge_margin_cm"])) for v in size)
            a = math.radians(sheet_yaw)
            cos_a, sin_a = math.cos(a), math.sin(a)
            # 0.5cm 중심 탐색 이후에는 가장자리 안쪽과 그 중간을 중심에 가까운 순서로 본다.
            offsets = (
                (i * hx / 2, j * hy / 2)
                for i in range(-2, 3) for j in range(-2, 3) if i or j
            )
            for dx, dy in sorted(offsets, key=lambda xy: math.hypot(*xy)):
                px, py = cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a
                for option in _drop_options(px, py, compensated=compensate, strict=True):
                    for dz_drop in DROP_Z_RAISE_CANDIDATES_CM:
                        candidate = _solve_drop(
                            option, round(drop_z_cm + dz_drop, 2), "center_continuous_ik", strict_obb=True,
                        )
                        if candidate is not None:
                            drop_candidates.append(candidate)
    if occupied_same_mat or (center_blocked and allow_collision_fallback):
        method = "adjacent_occupied_sheet" if occupied_same_mat else "adjacent_collision_fallback"
        adjacent_options: List[List[_DropOption]] = []
        for r_adj in ADJACENT_DROP_RADII_CM:
            picked = 0
            for deg in range(0, 360, 30):
                rad = math.radians(deg)
                px = round(cx + r_adj * math.cos(rad), 2)
                py = round(cy + r_adj * math.sin(rad), 2)
                if not _in_workspace(px, py) or not _adjacent_clear(px, py):
                    continue
                options = _drop_options(px, py, compensated=compensate, strict=center_blocked, adjacent=True)
                if compensate:
                    options += _drop_options(px, py, strict=center_blocked, adjacent=True)
                # OBB가 막힌 방향은 반경별 상한에서 빼고 다음 방향을 본다.
                if options:
                    adjacent_options.append(options)
                    picked += 1
                    if picked == ADJACENT_MAX_PER_RADIUS:
                        break
        for dz_drop in DROP_Z_RAISE_CANDIDATES_CM:
            z_try = round(drop_z_cm + dz_drop, 2)
            for point_options in adjacent_options:
                for option in point_options:
                    choice = option[3]
                    strict = center_blocked or (choice is not None and "center_compensate" in choice.tags)
                    candidate = _solve_drop(option, z_try, method, strict_obb=strict, adjacent=True)
                    if candidate is not None:
                        drop_candidates.append(candidate)
                        if not strict:
                            break

    if allow_relaxed_edge_drop and not drop_candidates and optimizer is not None and held_footprint is not None:
        # 2차 놓기 폴백: 이웃 여유(>=min_clearance_cm)와 베이스 회피는 엄격히 지키되 매트 경계 미세 이탈(<=1.5cm)만 허용
        min_clr = float(cfg["obstacle_margin_cm"])
        relaxed_pts: List[Tuple[float, float]] = list(xy_candidates) if not occupied_same_mat else []
        if occupied_same_mat or not relaxed_pts:
            for r_adj in ADJACENT_DROP_RADII_CM:
                for deg in range(0, 360, 30):
                    rad = math.radians(deg)
                    px_r = round(cx + r_adj * math.cos(rad), 2)
                    py_r = round(cy + r_adj * math.sin(rad), 2)
                    if _in_workspace(px_r, py_r) and _adjacent_clear(px_r, py_r):
                        relaxed_pts.append((px_r, py_r))
        relaxed_method = "adjacent_relaxed_edge" if occupied_same_mat else "center_continuous_ik"
        for px_r, py_r in relaxed_pts:
            ranked_r = optimizer.rank(
                held_footprint, (px_r, py_r), neighbors=neighbors, sheet_yaw_deg=sheet_yaw,
                center_compensate=compensate,
            )
            relaxed_opts: List[_DropOption] = []
            for cr in ranked_r:
                if not DropRelaxationPolicy.is_relaxed_acceptable(cr, min_clearance_cm=min_clr):
                    continue
                xy_r = held_footprint.drop_xy_for_object_center((px_r, py_r), cr.j5_real_deg) if compensate else (px_r, py_r)
                if xy_r is None or not _in_workspace(*xy_r):
                    continue
                relaxed_opts.append((xy_r[0], xy_r[1], cr.j5_real_deg, cr))
                if len(relaxed_opts) >= DROP_ORIENTATION_MAX_J5_TRIES:
                    break
            if not relaxed_opts:
                continue
            for dz_drop in DROP_Z_RAISE_CANDIDATES_CM:
                z_try = round(drop_z_cm + dz_drop, 2)
                for option in relaxed_opts:
                    candidate = _solve_drop(option, z_try, relaxed_method, strict_obb=False, adjacent=occupied_same_mat)
                    if candidate is not None:
                        drop_candidates.append(candidate)
                        orientation_notes.append(
                            f"2차 경계 미세 이탈 허용({option[3].outside_cm:.2f}cm, 여유 {option[3].clearance_cm:.2f}cm)"
                        )
                        break
                if drop_candidates:
                    break
            if drop_candidates:
                break

    if not drop_candidates and occupied_same_mat:
        stacked = _plan_stack_on_same_material(
            material, grasp_servo_deg, neighbors, cx, cy, above,
            profile=profile, open_deg=open_deg, sheet_centers_cm=sheet_centers_cm, attached=attached,
        )
        if stacked is not None:
            return stacked

    if not drop_candidates:
        if saw_collision_reject and not saw_ik_attempt:
            fail_detail = "이웃 충돌로 중심·인접 놓기 불가"
        elif saw_boundary_reject and not saw_ik_attempt:
            fail_detail = "작업 영역 경계 이탈로 놓기 불가"
        elif (saw_collision_reject or saw_boundary_reject) and saw_ik_attempt:
            fail_detail = "이웃·경계 제약 또는 놓기 IK 해 없음"
        else:
            fail_detail = "놓기 IK 해 없음"
        failed_plan = DropPlan(
            False, material, "none", "놓기 IK 해 없음", (cx, cy), drop_z_cm, 0.0, (), open_j6,
        )
        object.__setattr__(failed_plan, "_failure_detail", fail_detail)
        object.__setattr__(failed_plan, "_blockers", tuple(blocker_names))
        return failed_plan

    carry_heights = [float(h) for h in cfg["carry_heights_cm"]]
    if DEFAULT_EXTRA_CARRY_HEIGHT_CM not in carry_heights:
        carry_heights.append(DEFAULT_EXTRA_CARRY_HEIGHT_CM)
    carry_heights, _carry_note = CarryHeightPolicy.ordered_heights(carry_heights, attached, neighbors, grasp_servo_deg)
    held_sweep = attached is not None and (upright_max_tilt_deg is not None or OverhaulConfig.enabled("held_object_sweep"))
    last_err = "운반 경로 안전 검사 실패"
    prof_reach_max = reach_max

    if release_retreat_cm and drop_candidates and upright_max_tilt_deg is None:
        # 낮은 기울기 놓기는 J4가 하한 근처라 손가락을 집게 축 방향으로 뺄 여유가 없다(2026-12-12 요플레: 기울기 11°, 1cm만 가능).
        # 같은 손끝 목표·J5에서 기울기를 더 준 후보를 뒤에 붙인다(최저점은 부착물로 판 위 level_release_clear_cm에 다시 맞춤).
        extra: List[_DropCandidate] = []
        for method_c, (px_c, py_c), z_c, q_c, j5_c, choice_c in list(drop_candidates[:3]):
            t_c = float(tip_state(servo_to_real(list(q_c)))[2])
            for dt in TILTED_RELEASE_EXTRA_DEG:
                t_new = round(t_c + dt, 1)
                z_new = float(z_c)
                sol_t = None
                for _ in range(3):
                    sol_t = solve_continuous_pitch(
                        px_c, py_c, z_new, profile=profile, preferred_mode="auto", j5_deg=j5_c,
                        gripper_deg=j6_deg, pitch_candidates=(t_new,), min_pad_low_cm=DROP_MIN_PAD_LOW_CM,
                        min_servo_j34_deg=min_j34, preferred_tilt_deg=t_new, also_check_open_deg=open_j6,
                    )
                    if sol_t is None or not _drop_floor_ok(sol_t.servo_deg):
                        sol_t = None
                        break
                    if level_release_clear_cm is None or attached is None:
                        break
                    dz = float(level_release_clear_cm) - float(attached.world_pts_cm(sol_t.servo_deg)[:, 2].min())
                    if abs(dz) <= 0.05:
                        break
                    z_new = round(z_new + dz, 2)
                if sol_t is not None:
                    extra.append((f"{method_c}_tilted", (px_c, py_c), float(sol_t.tip_cm[2]), sol_t.servo_deg, j5_c, choice_c))
                    break
        drop_candidates = list(drop_candidates) + extra

    # 누운 물체(release_retreat_cm)는 집게 축 방향 손가락 빼기가 되는 놓기 후보를 먼저 고른다. 하나도 없으면 기존 후퇴.
    for strict_axial in ((True, False) if release_retreat_cm else (False,)):
        for method, (tx, ty), z_try, drop_q, drop_j5, chosen in drop_candidates:
            for ch in carry_heights:
                if ch <= z_try + 2.0:
                    continue
                lift_sol = solve_continuous_pitch(
                    grasp_x_cm,
                    grasp_y_cm,
                    ch,
                    profile=profile,
                    preferred_mode="auto",
                    j5_deg=j5_deg,
                    gripper_deg=j6_deg,
                    min_servo_j34_deg=min_j34,
                    preferred_tilt_deg=grasp_tilt,
                )
                if lift_sol is None and grasp_r > 1e-6:
                    ux, uy = grasp_x_cm / grasp_r, grasp_y_cm / grasp_r
                    lift_r_cands = [
                        r for r in (round(grasp_r + 1.5, 2), round(max(9.5, grasp_r - 1.5), 2), 14.0, 15.5, 17.0)
                        if 9.5 <= r <= prof_reach_max
                    ]
                    for r_lift in lift_r_cands:
                        if abs(r_lift - grasp_r) <= 0.4:
                            continue
                        lift_sol = solve_continuous_pitch(
                            round(ux * r_lift, 2),
                            round(uy * r_lift, 2),
                            ch,
                            profile=profile,
                            preferred_mode="auto",
                            j5_deg=j5_deg,
                            gripper_deg=j6_deg,
                            min_servo_j34_deg=min_j34,
                            preferred_tilt_deg=grasp_tilt,
                        )
                        if lift_sol is not None:
                            break
                above_sol = solve_continuous_pitch(
                    tx,
                    ty,
                    ch,
                    profile=profile,
                    preferred_mode="auto",
                    j5_deg=drop_j5,  # 운반 구간(lift→above)에서 놓기 J5로 미리 돌린다
                    gripper_deg=j6_deg,
                    min_servo_j34_deg=min_j34,
                    preferred_tilt_deg=grasp_tilt,
                )
                if lift_sol is None or above_sol is None:
                    continue

                carry_segs = [
                    (grasp_servo_deg, lift_sol.servo_deg),
                    (lift_sol.servo_deg, above_sol.servo_deg),
                    (above_sol.servo_deg, drop_q),
                ]
                ok = True
                for s0, s1 in carry_segs:
                    rep = check_segment(s0, s1, neighbors=neighbors, steps=31, profile=profile)
                    if not rep.ok:
                        ok = False
                        last_err = rep.reason
                        break
                rel_j6 = open_j6
                if ok:
                    # 열림 후 수직 후퇴 자세. 활짝 열기(release_open_deg) 먼저, 막히면 기본 열림(park_pose_deg[5]).
                    rel_opts = [float(release_open_deg)] if release_open_deg is not None else []
                    rel_opts += [open_j6] if open_j6 not in rel_opts else []
                    ok = False
                    for rel_j6 in rel_opts:
                        retreat_q = tuple(above_sol.servo_deg[:5]) + (rel_j6,)
                        drop_open_q = tuple(drop_q[:5]) + (rel_j6,)
                        axial_q = None
                        if release_retreat_cm:
                            axial_q = _axial_retreat_pose(drop_open_q, release_retreat_cm, profile=profile, min_j34=min_j34)
                            if axial_q is None and strict_axial:
                                last_err = "놓기 뒤 집게 축 방향 손가락 빼기 IK 해 없음"
                                continue
                        rel_segs = ((drop_q, drop_open_q), (drop_open_q, retreat_q)) if axial_q is None else (
                            (drop_q, drop_open_q), (drop_open_q, axial_q), (axial_q, retreat_q))
                        rel_ok = True
                        for s0, s1 in rel_segs:  # 놓는 높이에서 열기·(손가락 빼기)·수직 후퇴
                            rep = check_segment(s0, s1, neighbors=neighbors, steps=31, profile=profile)
                            if not rep.ok:
                                rel_ok = False
                                last_err = rep.reason
                                break
                        if rel_ok:
                            ok = True
                            break
                segs = carry_segs
                if ok and held_sweep and attached is not None:
                    for k_seg, (s0, s1) in enumerate(segs[:3]):
                        ok_h, why_h = HeldObjectSweepChecker.check(
                            s0, s1, attached, neighbors, steps=31, support_start=(k_seg == 0), support_end=(k_seg == 2),
                        )
                        if not ok_h:
                            ok = False
                            last_err = f"운반 {ch:.0f}cm: {why_h}"
                            break
                if ok:
                    orient: Optional[Dict[str, Any]] = None
                    if chosen is not None:
                        orient = chosen.as_dict()
                        orient["grasp_j5_real_deg"] = round(j5_deg, 2)
                        orient["rel_yaw_deg"] = round(held_footprint.rel_yaw_deg, 1) if held_footprint is not None else None
                        orient["notes"] = list(orientation_notes)
                    return DropPlan(
                        ok=True,
                        material=material,
                        method=method,
                        reason="OK",
                        target_xy_cm=(round(tx, 2), round(ty, 2)),
                        drop_z_cm=round(z_try, 2),
                        carry_height_cm=ch,
                        waypoints_servo=(lift_sol.servo_deg, above_sol.servo_deg, tuple(drop_q), retreat_q),
                        gripper_open_deg=rel_j6,
                        drop_open_servo=drop_open_q,
                        drop_j5_real_deg=round(float(drop_j5), 2),
                        orientation=orient,
                        retreat_pre_servo=tuple(axial_q) if axial_q is not None else (),
                    )

    return DropPlan(False, material, "none", last_err, (cx, cy), drop_z_cm, 0.0, (), open_j6)

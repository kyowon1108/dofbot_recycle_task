"""3D 디지털 트윈 기하 계산, 리본 SVG 오버레이 투영, 무구동 IK 경로 미리보기 모듈.

기존 `wt/integ2/members/LKW/twin/LKW_twin_server.py` 의 Three.js 3D 메시·URDF 수식을
`dofbot_hybrid.kinematics` 및 12-07 최신 설정(`ribbon_pose_current.json`, `sheets_5cm.json`,
`arm_limits.json`)과 통합한다. 팔은 절대 움직이지 않는다(계산 전용).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree

import cv2
import numpy as np

from ..config import PACKAGE_ROOT, load_arm_limits, load_sheets_5cm, load_task_spec
from ..kinematics import (
    BASE_Z_M,
    ORIGINS,
    _rot_z,
    _rpy,
    _frame,
    arm_points,
    fk_frames,
    gripper_low_points_cm,
    servo_to_real,
    shoulder_load,
    solve_continuous_pitch,
    tip_state,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
BODY_DIR = ASSETS_DIR / "body"
GRIPPER_DIR = ASSETS_DIR / "gripper"
URDF_PATH = ASSETS_DIR / "dofbot.urdf"

GRIP_LINKS = ("arm_link5", "rlink1", "rlink2", "rlink3", "llink1", "llink2", "llink3")
SIM_LIFT1_M = -0.0023
PIECE_SQUARE_MM = 25.0
PIECE_ROWS = 5
PIECE_MARGIN_MM = 3.0


@lru_cache(maxsize=1)
def read_gripper_urdf() -> Dict[str, Tuple[str, np.ndarray, float]]:
    """`assets/dofbot.urdf`에서 그리퍼 손가락 6링크의 부모·변환·mimic 계수를 읽는다."""
    joints: Dict[str, Tuple[str, np.ndarray, float]] = {}
    root = ElementTree.parse(str(URDF_PATH)).getroot()
    for joint in root.findall("joint"):
        child_el = joint.find("child")
        if child_el is None:
            continue
        name = child_el.get("link", "")
        if name not in GRIP_LINKS[1:]:
            continue
        origin = joint.find("origin")
        parent_el = joint.find("parent")
        if origin is None or parent_el is None:
            continue
        rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
        xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        frame = _frame(_rpy(*rpy), xyz)
        mimic = joint.find("mimic")
        mult = float(mimic.get("multiplier", "1.0")) if mimic is not None else 1.0
        joints[name] = (parent_el.get("link", "arm_link5"), frame, mult)
    return joints


@lru_cache(maxsize=128)
def gripper_matrices(j6_rounded: float) -> Dict[str, List[List[float]]]:
    """J6 각도(도)에 따른 그리퍼 각 링크의 J5 기준 4×4 로컬 변환 행렬을 반환한다."""
    angle = -1.54 * float(np.clip((175.0 - j6_rounded) / 145.0, 0.0, 1.0))
    root = _rot_z(math.pi / 2.0)
    root[2, 3] = 0.17455 - 0.07385
    frames: Dict[str, np.ndarray] = {"arm_link5": root}
    urdf = read_gripper_urdf()
    for name in GRIP_LINKS[1:]:
        parent, origin, mult = urdf[name]
        frames[name] = frames[parent] @ origin @ _rot_z(mult * angle)
    return {k: v.tolist() for k, v in frames.items()}


def compute_robot_geometry(servo_deg: Sequence[float]) -> Dict[str, Any]:
    """서보 각도 6개(도)로부터 3D 트윈 렌더링용 링크 행렬·손끝·어깨 부하를 계산한다."""
    q_servo = [float(v) for v in servo_deg[:6]]
    real = servo_to_real(q_servo)
    pts, direction = arm_points(real)
    j5_mat, origins = fk_frames(real[:5])
    links = [origin @ _rot_z(math.radians(a - 90.0)) for origin, a in zip(origins, real[:5])]
    _, body_low_cm, pad_low_cm = gripper_low_points_cm(real)
    tip_m, _, tilt_deg = tip_state(real)
    load = shoulder_load(pts)
    j6_real = float(real[5])

    return {
        "servo_deg": [round(v, 2) for v in q_servo],
        "points_cm": [[0.0, 0.0, 0.0], *(pts * 100.0).tolist()],
        "direction": direction.tolist(),
        "j5_matrix": j5_mat.tolist(),
        "link_matrices": [mat.tolist() for mat in links],
        "gripper_local": gripper_matrices(round(j6_real, 1)),
        "tip_cm": [round(float(v) * 100.0, 2) for v in tip_m],
        "low_z_cm": round(float(pad_low_cm), 2),
        "body_low_cm": round(float(body_low_cm), 2),
        "shoulder_load": round(float(load), 2),
        "tilt_deg": round(float(tilt_deg), 1),
        "j6_deg": round(j6_real, 1),
    }


def _build_marker_board() -> Dict[str, Any]:
    mm_path = PACKAGE_ROOT / "configs" / "calib" / "marker_map_20261128.json"
    out: Dict[str, Any] = {
        "plate": [[-25.0, 0.0], [25.0, 0.0], [25.0, 36.0], [-25.0, 36.0]],
        "pieces": [],
        "markers": {},
        "source": mm_path.name,
    }
    if not mm_path.is_file():
        return out
    try:
        d = json.loads(mm_path.read_text(encoding="utf-8"))
    except Exception:
        return out
    for pc in d.get("_조각") or []:
        c0, c1 = pc["cols"]
        m = PIECE_MARGIN_MM
        uv = [
            (c0 * PIECE_SQUARE_MM - m, -m),
            (c1 * PIECE_SQUARE_MM + m, -m),
            (c1 * PIECE_SQUARE_MM + m, PIECE_ROWS * PIECE_SQUARE_MM + m),
            (c0 * PIECE_SQUARE_MM - m, PIECE_ROWS * PIECE_SQUARE_MM + m),
        ]
        ang = math.radians(float(pc["yaw_deg"]))
        ox, oy = pc["origin_cm"][:2]
        pts = []
        for u, v in uv:
            lu, lv = (u - c0 * PIECE_SQUARE_MM) / 10.0, -v / 10.0
            pts.append(
                [
                    round(ox + math.cos(ang) * lu - math.sin(ang) * lv, 2),
                    round(oy + math.sin(ang) * lu + math.cos(ang) * lv, 2),
                ]
            )
        out["pieces"].append({"name": pc["name"], "outline_cm": pts})
    out["markers"] = {
        k: [[round(float(c[0]), 2), round(float(c[1]), 2)] for c in v]
        for k, v in d.items()
        if k.isdigit()
    }
    return out


def _project_ribbon_overlay(
    arc_center_cm: Sequence[float],
    arc_radius_cm: float,
    bins: Dict[str, Any],
) -> Dict[str, Any]:
    """최신 12-07 리본 보정으로 23cm 호·5cm 색종이 3곳·보정 마커를 1296×972 SVG 좌표로 투영한다."""
    intr_path = PACKAGE_ROOT / "configs" / "calib" / "ribbon_1296x972_fisheye_kdu_20261116.json"
    pose_path = PACKAGE_ROOT / "configs" / "calib" / "ribbon_pose_current.json"
    mm_path = PACKAGE_ROOT / "configs" / "calib" / "marker_map_20261128.json"
    if not (intr_path.is_file() and pose_path.is_file()):
        return {"ready": False, "width": 1296, "height": 972, "arc": [], "sheets": [], "markers": []}

    intr = json.loads(intr_path.read_text(encoding="utf-8"))
    pose = json.loads(pose_path.read_text(encoding="utf-8"))
    mm = json.loads(mm_path.read_text(encoding="utf-8")) if mm_path.is_file() else {}
    rob = pose.get("robot") or {}
    if "rvec" not in rob or "tvec_cm" not in rob:
        return {"ready": False, "width": 1296, "height": 972, "arc": [], "sheets": [], "markers": []}

    k_mat = np.array(intr["K"], dtype=float)
    d_vec = np.array(intr["dist"], dtype=float).reshape(-1, 1)
    rv = np.array(rob["rvec"], dtype=float).reshape(3, 1)
    tv = np.array(rob["tvec_cm"], dtype=float).reshape(3, 1)

    def proj(pts_3d: np.ndarray) -> List[List[float]]:
        out, _ = cv2.fisheye.projectPoints(pts_3d.reshape(-1, 1, 3).astype(float), rv, tv, k_mat, d_vec)
        return [[round(float(x), 1), round(float(y), 1)] for x, y in out.reshape(-1, 2)]

    acx, acy = float(arc_center_cm[0]), float(arc_center_cm[1])
    thetas = np.linspace(0.0, math.pi, 61)
    arc_3d = np.array(
        [[acx + arc_radius_cm * math.cos(t), acy + arc_radius_cm * math.sin(t), 0.0] for t in thetas],
        dtype=float,
    )

    labels_ko = {"paper": "종이", "vinyl": "비닐", "plastic": "플라스틱"}
    sheets_out = []
    for mat, info in bins.items():
        bx, by = float(info["center_cm"][0]), float(info["center_cm"][1])
        bw, bh = [float(v) for v in (info.get("size_cm") or [5.0, 5.0])]
        yaw = math.radians(float(info.get("yaw_deg", 0.0)))
        ca, sa = math.cos(yaw), math.sin(yaw)
        hw, hh = bw / 2.0, bh / 2.0
        local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=float)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=float)
        xy = (local @ rot.T) + np.array([bx, by], dtype=float)
        pts_3d = np.column_stack([xy, np.zeros(4, dtype=float)])
        center_px = proj(np.array([[bx, by, 0.0]], dtype=float))[0]
        sheets_out.append(
            {
                "material": mat,
                "label": labels_ko.get(mat, mat),
                "center_cm": [bx, by],
                "center_px": center_px,
                "points_px": proj(pts_3d),
            }
        )

    markers_out = []
    for mid in pose.get("markers") or []:
        ms = str(mid)
        if ms in mm:
            markers_out.append({"id": int(mid), "points_px": proj(np.array(mm[ms], dtype=float))})

    return {
        "ready": True,
        "width": 1296,
        "height": 972,
        "measured": pose.get("measured"),
        "err_px": pose.get("err_px"),
        "arc_px": proj(arc_3d),
        "sheets": sheets_out,
        "markers": markers_out,
    }


def build_scene_config() -> Dict[str, Any]:
    """3D 뷰어와 리본 오버레이 초기화에 필요한 씬 설정 전체를 반환한다."""
    task_spec = load_task_spec()
    sheets = load_sheets_5cm()
    arc_center = task_spec["workspace_arc"]["center_cm"]
    arc_radius = float(task_spec["workspace_arc"]["radius_cm"])

    body_meshes = sorted(p.name for p in BODY_DIR.glob("body_*.obj") if not p.name.startswith("._"))
    gripper_meshes = sorted(p.stem for p in GRIPPER_DIR.glob("*.STL") if not p.name.startswith("._"))

    return {
        "arc_center_cm": arc_center,
        "radius_cm": arc_radius,
        "bins": sheets["bins"],
        "marker_board": _build_marker_board(),
        "sim_body": {
            "meshes": body_meshes,
            "base_z_m": BASE_Z_M,
            "lift1_m": SIM_LIFT1_M,
        },
        "available_meshes": gripper_meshes,
        "ribbon_overlay": _project_ribbon_overlay(arc_center, arc_radius, sheets["bins"]),
    }


def compute_ik_preview(
    x_cm: float,
    y_cm: float,
    z_cm: float,
    *,
    profile: str = "extended_verified",
    mode: str = "auto",
    j5_deg: float = 90.0,
    j6_deg: float = 40.0,
    current_servo_deg: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """무구동 연속-피치 IK 경로 미리보기를 계산한다(팔은 움직이지 않음)."""
    for val in (x_cm, y_cm, z_cm, j5_deg, j6_deg):
        if not math.isfinite(val):
            return {"path_ok": False, "reason": "좌표와 집게 각도는 유한한 숫자여야 합니다."}

    sol = solve_continuous_pitch(
        x_cm,
        y_cm,
        z_cm,
        profile=profile,
        preferred_mode=mode,
        j5_deg=j5_deg,
        gripper_deg=j6_deg,
    )
    if sol is None:
        return {
            "path_ok": False,
            "reason": f"{profile} ({mode})로 ({x_cm:.1f}, {y_cm:.1f}, {z_cm:.1f})cm 도달 불가 (어깨 부하·바닥 여유·관절 한계 초과)",
        }

    goal_geo = compute_robot_geometry(sol.servo_deg)
    start_q = list(current_servo_deg[:6]) if current_servo_deg else list(load_arm_limits()["park_pose_deg"])
    goal_q = list(sol.servo_deg)

    path_cm: List[List[float]] = []
    for alpha in np.linspace(0.0, 1.0, 25):
        q_interp = [s + float(alpha) * (g - s) for s, g in zip(start_q, goal_q)]
        real_interp = servo_to_real(q_interp)
        tip_m, _, _ = tip_state(real_interp)
        path_cm.append([round(float(v) * 100.0, 2) for v in tip_m])

    return {
        "path_ok": True,
        "profile": sol.profile,
        "approach_class": sol.approach_class,
        "tilt_from_vertical_deg": sol.tilt_from_vertical_deg,
        "shoulder_load": sol.shoulder_load,
        "body_low_cm": sol.body_low_cm,
        "pad_low_cm": sol.pad_low_cm,
        "tip_cm": list(sol.tip_cm),
        "servo_deg": list(sol.servo_deg),
        "geometry": goal_geo,
        "path_cm": path_cm,
    }

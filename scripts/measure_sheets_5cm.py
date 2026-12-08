"""빛 가린 상태에서 리본 카메라 라이브 프레임 5장을 캡처해 5x5cm 색종이 3장(특히 주황 플라스틱)을
로봇 평면(z=0)으로 정밀 역투영·측정하고 configs/sheets_5cm.json 및 verify_overlay.jpg를 갱신한다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / "configs" / "calib"
INTR_PATH = CALIB / "ribbon_1296x972_fisheye_kdu_20261116.json"
POSE_PATH = CALIB / "ribbon_pose_current.json"
MARKER_MAP_PATH = CALIB / "marker_map_20261128.json"
SHEETS_PATH = ROOT / "configs" / "sheets_5cm.json"
TASK_SPEC_PATH = ROOT / "configs" / "task_spec.json"

CAM_BASE = os.environ.get("LKW_CAM_BASE", "http://169.254.10.10:5558").rstrip("/")
_NO_PROXY = build_opener(ProxyHandler({}))

HSV_RANGES = {
    "plastic": ((5, 90, 80), (28, 255, 255)),
    "paper": ((95, 80, 60), (130, 255, 255)),
    "vinyl": ((45, 70, 60), (90, 255, 255)),
}


def grab_median_frame(n: int = 5, gap: float = 0.15) -> np.ndarray:
    url = f"{CAM_BASE}/cam/ribbon/frame.jpg"
    frames: List[np.ndarray] = []
    for _ in range(n):
        try:
            with _NO_PROXY.open(url, timeout=8.0) as resp:
                raw = resp.read()
            if len(raw) > 4 and raw[-2:] == b"\xff\xd9":
                im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    frames.append(im)
        except Exception:
            pass
        time.sleep(gap)
    if not frames:
        raise RuntimeError(f"리본 카메라 프레임 수신 실패: {url}")
    if len(frames) == 1:
        return frames[0]
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def pixel_to_robot_z0(
    pts_px: np.ndarray,
    k_mat: np.ndarray,
    d_vec: np.ndarray,
    r_mat: np.ndarray,
    t_vec: np.ndarray,
) -> np.ndarray:
    """어안 픽셀 좌표 (N,2) -> 로봇 평면 z=0 좌표 (N,2) cm."""
    und = cv2.fisheye.undistortPoints(
        pts_px.reshape(-1, 1, 2).astype(float), k_mat, d_vec
    ).reshape(-1, 2)
    c_rob = (-r_mat.T @ t_vec.reshape(3, 1)).ravel()
    out = []
    for u_n, v_n in und:
        d_rob = r_mat.T @ np.array([u_n, v_n, 1.0], dtype=float)
        s = -c_rob[2] / d_rob[2]
        p = c_rob + s * d_rob
        out.append([float(p[0]), float(p[1])])
    return np.array(out, dtype=float)


def robot_to_pixel(
    pts_rob_cm: np.ndarray,
    k_mat: np.ndarray,
    d_vec: np.ndarray,
    r_vec: np.ndarray,
    t_vec: np.ndarray,
) -> np.ndarray:
    pts_3d = np.column_stack([pts_rob_cm, np.zeros(len(pts_rob_cm), dtype=float)])
    proj, _ = cv2.fisheye.projectPoints(pts_3d.reshape(-1, 1, 3), r_vec, t_vec, k_mat, d_vec)
    return proj.reshape(-1, 2)


def measure_sheet(
    frame: np.ndarray,
    hsv: np.ndarray,
    mat: str,
    approx_center_cm: List[float],
    k_mat: np.ndarray,
    d_vec: np.ndarray,
    r_mat: np.ndarray,
    r_vec: np.ndarray,
    t_vec: np.ndarray,
    roi_half_cm: float = 8.0,
) -> Dict[str, Any]:
    cx0, cy0 = approx_center_cm
    roi_rob = np.array(
        [
            [cx0 - roi_half_cm, cy0 - roi_half_cm],
            [cx0 + roi_half_cm, cy0 - roi_half_cm],
            [cx0 + roi_half_cm, cy0 + roi_half_cm],
            [cx0 - roi_half_cm, cy0 + roi_half_cm],
        ],
        dtype=float,
    )
    roi_px = robot_to_pixel(roi_rob, k_mat, d_vec, r_vec, t_vec).astype(np.int32)
    roi_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(roi_mask, [roi_px], 255)

    lo, hi = HSV_RANGES[mat]
    color_mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
    mask = cv2.bitwise_and(color_mask, roi_mask)
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"ok": False, "material": mat, "reason": "윤곽선 없음"}

    best = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(best))
    if area_px < 400.0:
        return {"ok": False, "material": mat, "reason": f"면적 부족({area_px:.0f}px)"}

    rect = cv2.minAreaRect(best)
    box_px = cv2.boxPoints(rect)
    box_rob = pixel_to_robot_z0(box_px, k_mat, d_vec, r_mat, t_vec)

    center_rob = box_rob.mean(axis=0)
    e1 = box_rob[1] - box_rob[0]
    e2 = box_rob[2] - box_rob[1]
    w_cm = float(np.linalg.norm(e1))
    h_cm = float(np.linalg.norm(e2))
    yaw_rad = math.atan2(float(e1[1]), float(e1[0]))
    yaw_deg = math.degrees(yaw_rad)
    # 90도 대칭 정사각형이므로 [-45, 45] 범위로 정규화
    while yaw_deg > 45.0:
        yaw_deg -= 90.0
    while yaw_deg < -45.0:
        yaw_deg += 90.0

    valid_size = 3.5 <= w_cm <= 7.5 and 3.5 <= h_cm <= 7.5
    return {
        "ok": valid_size,
        "material": mat,
        "old_center_cm": [round(float(cx0), 2), round(float(cy0), 2)],
        "center_cm": [round(float(center_rob[0]), 2), round(float(center_rob[1]), 2)],
        "size_cm": [round(w_cm, 2), round(h_cm, 2)],
        "yaw_deg": round(yaw_deg, 1),
        "area_px": round(area_px, 1),
        "box_px": box_px.tolist(),
        "reason": "" if valid_size else f"크기 범위 이탈: {w_cm:.2f}x{h_cm:.2f}cm",
    }


def render_verify_overlay(
    frame: np.ndarray,
    results: Dict[str, Dict[str, Any]],
    sheets_cfg: Dict[str, Any],
    k_mat: np.ndarray,
    d_vec: np.ndarray,
    r_vec: np.ndarray,
    t_vec: np.ndarray,
    out_path: Path,
) -> None:
    vis = frame.copy()
    task_spec = json.loads(TASK_SPEC_PATH.read_text(encoding="utf-8"))
    pose = json.loads(POSE_PATH.read_text(encoding="utf-8"))
    mm = json.loads(MARKER_MAP_PATH.read_text(encoding="utf-8"))

    # 1. 마커 재투영 (초록 얇은 윤곽)
    for mid_str in (str(m) for m in (pose.get("markers") or [])):
        if mid_str in mm:
            obj = np.array(mm[mid_str], dtype=float).reshape(-1, 1, 3)
            proj, _ = cv2.fisheye.projectPoints(obj, r_vec, t_vec, k_mat, d_vec)
            cv2.polylines(vis, [proj.reshape(-1, 2).astype(int)], True, (0, 220, 0), 1)

    # 2. 23cm 작업 호
    acx, acy = task_spec["workspace_arc"]["center_cm"]
    arad = float(task_spec["workspace_arc"]["radius_cm"])
    thetas = np.linspace(0.0, math.pi, 60)
    arc_rob = np.array([[acx + arad * math.cos(t), acy + arad * math.sin(t)] for t in thetas], dtype=float)
    arc_px = robot_to_pixel(arc_rob, k_mat, d_vec, r_vec, t_vec).astype(int)
    cv2.polylines(vis, [arc_px], False, (255, 190, 60), 2)

    # 3. 갱신된 5x5cm 색종이 박스(굵은 실선) + 검출 minAreaRect(흰 점/윤곽)
    colors = {
        "paper": (255, 110, 30),
        "vinyl": (40, 210, 60),
        "plastic": (20, 145, 255),
    }
    for mat, info in sheets_cfg["bins"].items():
        bx, by = info["center_cm"]
        bw, bh = info["size_cm"]
        yaw = math.radians(float(info.get("yaw_deg", 0.0)))
        ca, sa = math.cos(yaw), math.sin(yaw)
        hw, hh = bw / 2.0, bh / 2.0
        local_corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=float)
        rot = np.array([[ca, -sa], [sa, ca]], dtype=float)
        rob_corners = (local_corners @ rot.T) + np.array([bx, by], dtype=float)
        px_corners = robot_to_pixel(rob_corners, k_mat, d_vec, r_vec, t_vec).astype(int)
        col = colors.get(mat, (255, 255, 255))
        cv2.polylines(vis, [px_corners], True, col, 3)

        # 실측 검출 윤곽(흰색 얇은 선)
        r_info = results.get(mat) or {}
        if r_info.get("ok") and r_info.get("box_px"):
            cv2.polylines(vis, [np.array(r_info["box_px"], dtype=int)], True, (255, 255, 255), 1)

        c_px = robot_to_pixel(np.array([[bx, by]], dtype=float), k_mat, d_vec, r_vec, t_vec)[0].astype(int)
        cv2.circle(vis, (int(c_px[0]), int(c_px[1])), 4, col, -1)
        cv2.putText(
            vis,
            f"{mat} ({bx},{by})",
            (int(c_px[0]) - 42, int(c_px[1]) - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            col,
            2,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def main() -> int:
    ap = argparse.ArgumentParser(description="5x5cm 색종이 실측 및 매핑 갱신")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--raw-out", type=str, default=str(ROOT / "experiments/20261207_cam_recal/shaded_sheets_frame.jpg"))
    ap.add_argument("--overlay", type=str, default=str(ROOT / "experiments/20261207_cam_recal/verify_overlay.jpg"))
    args = ap.parse_args()

    intr = json.loads(INTR_PATH.read_text(encoding="utf-8"))
    k_mat = np.array(intr["K"], dtype=float)
    d_vec = np.array(intr["dist"], dtype=float).reshape(-1, 1)
    pose = json.loads(POSE_PATH.read_text(encoding="utf-8"))
    rob = pose["robot"]
    r_mat = np.array(rob["R_robot_to_cam"], dtype=float)
    r_vec = np.array(rob["rvec"], dtype=float).reshape(3, 1)
    t_vec = np.array(rob["tvec_cm"], dtype=float).reshape(3, 1)
    sheets = json.loads(SHEETS_PATH.read_text(encoding="utf-8"))

    frame = grab_median_frame(args.frames)
    raw_path = Path(args.raw_out)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(raw_path), frame)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    results: Dict[str, Dict[str, Any]] = {}
    updated: Dict[str, Any] = {}
    for mat in ("plastic", "paper", "vinyl"):
        old_c = sheets["bins"][mat]["center_cm"]
        res = measure_sheet(frame, hsv, mat, old_c, k_mat, d_vec, r_mat, r_vec, t_vec)
        results[mat] = res
        if args.save and res.get("ok"):
            dx = abs(res["center_cm"][0] - old_c[0])
            dy = abs(res["center_cm"][1] - old_c[1])
            if mat == "plastic" or dx >= 0.2 or dy >= 0.2:
                sheets["bins"][mat]["center_cm"] = res["center_cm"]
                sheets["bins"][mat]["yaw_deg"] = res["yaw_deg"]
                updated[mat] = {"old": old_c, "new": res["center_cm"], "yaw_deg": res["yaw_deg"]}

    if args.save and updated:
        bak = ROOT / "configs" / f"sheets_5cm_bak_{time.strftime('%Y%m%d_%H%M%S')}.json"
        shutil.copy2(SHEETS_PATH, bak)
        sheets["_source"] = (
            "2026-12-07 17:37 리본 재보정 + 빛 가린 실측 역투영 갱신 "
            "(wt/real 12-07 기준 → measure_sheets_5cm.py 실측 보완)"
        )
        SHEETS_PATH.write_text(json.dumps(sheets, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    render_verify_overlay(frame, results, sheets, k_mat, d_vec, r_vec, t_vec, Path(args.overlay))
    out_summary = {
        "raw_frame": str(raw_path),
        "overlay": args.overlay,
        "updated": updated,
        "results": {m: {k: v for k, v in r.items() if k != "box_px"} for m, r in results.items()},
    }
    print(json.dumps(out_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

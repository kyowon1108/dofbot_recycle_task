"""위(리본) 카메라 위치 변경 시 ArUco 기반 재보정 스크립트 (팔 미구동, 사진만 수신).

기존 LKW_ribbon_recal.py 알고리즘을 /Volumes/KAPR/Dofbot_LKW/configs/calib/ 구조에 맞춰 이식하고,
프록시 우회 및 5x5cm 색종이·23cm 작업 호 검증 오버레이 생성을 지원한다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / "configs" / "calib"
INTR_PATH = CALIB / "ribbon_1296x972_fisheye_kdu_20261116.json"
MARKER_MAP_PATH = CALIB / "marker_map_20261128.json"
BOARD_REF_PATH = CALIB / "ribbon_pose_board_ref_20261124.json"
CURRENT_POSE_PATH = CALIB / "ribbon_pose_current.json"
SHEETS_PATH = ROOT / "configs" / "sheets_5cm.json"
TASK_SPEC_PATH = ROOT / "configs" / "task_spec.json"

CAM_BASE = os.environ.get("LKW_CAM_BASE", "http://169.254.10.10:5558").rstrip("/")
MAX_MARKER_PX = 3.0
MIN_MARKERS = 5
_NO_PROXY = build_opener(ProxyHandler({}))


def grab_frames(n: int = 8, gap: float = 0.5) -> List[np.ndarray]:
    """리본 카메라에서 완전한 JPEG 프레임 n장을 수신한다."""
    out: List[np.ndarray] = []
    url = f"{CAM_BASE}/cam/ribbon/frame.jpg"
    for _ in range(n):
        try:
            with _NO_PROXY.open(url, timeout=10.0) as resp:
                raw = resp.read()
            if len(raw) > 4 and raw[-2:] == b"\xff\xd9":
                im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    out.append(im)
        except Exception:
            pass
        time.sleep(gap)
    return out


def detect_markers(im: np.ndarray, ids_ok: set[int]) -> Dict[int, np.ndarray]:
    """다중 전처리(CLAHE × scale 1/2 × adaptiveThresh)로 ArUco 마커 모서리 중앙값을 구한다."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    found: Dict[int, List[np.ndarray]] = {}
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for use_clahe in (False, True):
        g1 = cv2.createCLAHE(3.0, (8, 8)).apply(gray) if use_clahe else gray
        for sc in (1, 2):
            g2 = cv2.resize(g1, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) if sc > 1 else g1
            for win in ((3, 23, 10), (3, 53, 4)):
                params = cv2.aruco.DetectorParameters()
                params.adaptiveThreshWinSizeMin = win[0]
                params.adaptiveThreshWinSizeMax = win[1]
                params.adaptiveThreshWinSizeStep = win[2]
                params.minMarkerPerimeterRate = 0.005
                params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                det = cv2.aruco.ArucoDetector(dictionary, params)
                corners, ids, _ = det.detectMarkers(g2)
                if ids is None:
                    continue
                for mid, cc in zip(ids.ravel(), corners):
                    mid_i = int(mid)
                    if mid_i in ids_ok:
                        found.setdefault(mid_i, []).append(cc.reshape(4, 2) / float(sc))
    return {mid: np.median(np.array(vals), axis=0) for mid, vals in found.items()}


def solve_pose(n_frames: int = 8) -> Tuple[Dict[str, Any], Optional[np.ndarray], Optional[Dict[int, np.ndarray]]]:
    """RANSAC + LM 어안 PnP로 카메라-로봇 외부 파라미터를 푼다."""
    intr = json.loads(INTR_PATH.read_text(encoding="utf-8"))
    k_mat = np.array(intr["K"], dtype=float)
    d_vec = np.array(intr["dist"], dtype=float).reshape(-1, 1)
    mm = json.loads(MARKER_MAP_PATH.read_text(encoding="utf-8"))
    ids_ok = {int(k) for k in mm if k.isdigit()}

    ims = grab_frames(n_frames)
    if not ims:
        return {"ok": False, "why": f"사진 없음 ({CAM_BASE})"}, None, None

    per_marker: Dict[int, List[np.ndarray]] = {}
    for im in ims:
        for mid, cc in detect_markers(im, ids_ok).items():
            per_marker.setdefault(mid, []).append(cc)

    need = max(2, len(ims) // 2)
    corners = {mid: np.median(np.array(vals), axis=0) for mid, vals in per_marker.items() if len(vals) >= need}
    seen = {mid: len(vals) for mid, vals in per_marker.items()}

    def run_pnp(ids_list: List[int]):
        obj = np.array([pt for mid in ids_list for pt in mm[str(mid)]], dtype=float)
        img = np.array([pt for mid in ids_list for pt in corners[mid]], dtype=float)
        und = cv2.fisheye.undistortPoints(img.reshape(-1, 1, 2), k_mat, d_vec).reshape(-1, 2)
        ok, rv, tv, _ = cv2.solvePnPRansac(
            obj,
            und,
            np.eye(3),
            None,
            reprojectionError=0.004,
            iterationsCount=500,
            flags=cv2.SOLVEPNP_SQPNP,
        )
        if not ok:
            return None
        rv, tv = cv2.solvePnPRefineLM(obj, und, np.eye(3), None, rv, tv)
        proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rv, tv, k_mat, d_vec)
        errs = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).reshape(-1, 4).mean(axis=1)
        return rv, tv, {mid: round(float(e), 2) for mid, e in zip(ids_list, errs)}

    ids = sorted(corners)
    if len(ids) < MIN_MARKERS:
        return {
            "ok": False,
            "why": f"마커 {len(ids)}개(<{MIN_MARKERS}): {ids}",
            "seen": seen,
            "frames": len(ims),
        }, ims[-1], corners

    res = run_pnp(ids)
    dropped: List[int] = []
    while res is not None:
        worst = max(res[2], key=lambda k: res[2][k])
        if res[2][worst] <= MAX_MARKER_PX or len(ids) <= MIN_MARKERS:
            break
        ids = [mid for mid in ids if mid != worst]
        dropped.append(worst)
        res = run_pnp(ids)

    if res is None:
        return {"ok": False, "why": "PnP 실패", "seen": seen, "frames": len(ims)}, ims[-1], corners

    rv, tv, per_err = res
    rot_mat, _ = cv2.Rodrigues(rv)
    cam_pos = (-rot_mat.T @ tv).ravel()
    z_cam = rot_mat.T @ np.array([0.0, 0.0, 1.0])
    tilt = math.degrees(math.acos(min(1.0, abs(float(z_cam[2])))))
    mean_err = float(np.mean(list(per_err.values())))
    max_err = max(per_err.values())
    ok = len(ids) >= MIN_MARKERS and mean_err <= 2.5 and max_err <= MAX_MARKER_PX

    return (
        {
            "ok": ok,
            "frames": len(ims),
            "markers": ids,
            "dropped": dropped,
            "seen": seen,
            "per_marker_px": per_err,
            "err_px": round(mean_err, 2),
            "max_err_px": round(max_err, 2),
            "R": rot_mat,
            "rv": rv.ravel(),
            "tv": tv.ravel(),
            "C_cm": [round(float(v), 3) for v in cam_pos],
            "tilt_deg": round(tilt, 2),
            "why": "" if ok else f"오차 큼(평균 {mean_err:.2f}px, 최대 {max_err:.2f}px) 또는 마커 부족",
        },
        ims[-1],
        corners,
    )


def save_pose(res: Dict[str, Any]) -> Path:
    """기존 ribbon_pose_current.json 을 백업하고 새 재보정 결과를 저장한다."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    old_board = json.loads(BOARD_REF_PATH.read_text(encoding="utf-8"))
    orb = old_board["robot"]
    r_br = np.array(orb["R_robot_to_cam"], dtype=float).T @ np.array(
        old_board["rotation_board_to_cam"], dtype=float
    )
    b_vec = np.array(orb["C_cm"], dtype=float) - r_br @ (
        np.array(old_board["center_board_mm"], dtype=float) / 10.0
    )

    r1 = res["R"]
    c1 = np.array(res["C_cm"], dtype=float)
    r_bc = r1 @ r_br
    c_b = r_br.T @ (c1 - b_vec)

    if CURRENT_POSE_PATH.exists():
        bak_path = CALIB / f"ribbon_pose_bak_{time.strftime('%Y%m%d_%H%M%S')}.json"
        shutil.copy2(CURRENT_POSE_PATH, bak_path)

    payload = {
        "_설명": (
            f"recal_ribbon {stamp}: 카메라 이동 재보정. "
            f"마커 {len(res['markers'])}개({res['markers']}), 사진 {res['frames']}장 중앙값, "
            f"평균 재투영 {res['err_px']:.2f}px (최대 {res['max_err_px']:.2f}px)."
        ),
        "measured": stamp,
        "intrinsics": "configs/calib/ribbon_1296x972_fisheye_kdu_20261116.json",
        "markers": res["markers"],
        "err_px": res["err_px"],
        "max_err_px": res["max_err_px"],
        "robot": {
            "R_robot_to_cam": r1.tolist(),
            "C_cm": res["C_cm"],
            "rvec": res["rv"].tolist(),
            "tvec_cm": res["tv"].tolist(),
            "height_cm": round(float(c1[2]), 2),
            "tilt_deg": res["tilt_deg"],
        },
        "per_marker_px": res["per_marker_px"],
        "rotation_board_to_cam": r_bc.tolist(),
        "center_board_mm": (c_b * 10.0).round(3).tolist(),
    }
    CURRENT_POSE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return CURRENT_POSE_PATH


def render_overlay(
    frame: np.ndarray,
    corners: Dict[int, np.ndarray],
    res: Dict[str, Any],
    out_path: Path,
) -> Path:
    """검출·재투영 마커, 23cm 작업 호, 5x5cm 색종이 3곳을 투영한 검증 이미지를 저장한다."""
    intr = json.loads(INTR_PATH.read_text(encoding="utf-8"))
    k_mat = np.array(intr["K"], dtype=float)
    d_vec = np.array(intr["dist"], dtype=float).reshape(-1, 1)
    mm = json.loads(MARKER_MAP_PATH.read_text(encoding="utf-8"))
    sheets = json.loads(SHEETS_PATH.read_text(encoding="utf-8"))
    task_spec = json.loads(TASK_SPEC_PATH.read_text(encoding="utf-8"))

    rv = np.array(res["rv"], dtype=float).reshape(3, 1)
    tv = np.array(res["tv"], dtype=float).reshape(3, 1)
    vis = frame.copy()

    # 1. 마커 검출(초록) vs 재투영(빨강)
    for mid in res["markers"]:
        obs = corners[mid].astype(int)
        cv2.polylines(vis, [obs], True, (0, 220, 0), 2)
        obj = np.array(mm[str(mid)], dtype=float).reshape(-1, 1, 3)
        proj, _ = cv2.fisheye.projectPoints(obj, rv, tv, k_mat, d_vec)
        pts_p = proj.reshape(-1, 2).astype(int)
        cv2.polylines(vis, [pts_p], True, (0, 0, 255), 1)
        cx, cy = int(obs[:, 0].mean()), int(obs[:, 1].mean())
        cv2.putText(
            vis,
            f"#{mid} {res['per_marker_px'][mid]:.1f}px",
            (cx - 28, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

    # 2. 23cm 작업 호 투영 (하늘색)
    acx, acy = task_spec["workspace_arc"]["center_cm"]
    arad = float(task_spec["workspace_arc"]["radius_cm"])
    thetas = np.linspace(0.0, math.pi, 60)
    arc_3d = np.array([[acx + arad * math.cos(t), acy + arad * math.sin(t), 0.0] for t in thetas], dtype=float)
    arc_2d, _ = cv2.fisheye.projectPoints(arc_3d.reshape(-1, 1, 3), rv, tv, k_mat, d_vec)
    cv2.polylines(vis, [arc_2d.reshape(-1, 2).astype(int)], False, (255, 190, 60), 2)

    # 3. 5x5cm 색종이 3곳 투영 (파랑=paper, 초록=vinyl, 주황=plastic)
    colors = {
        "paper": (255, 110, 30),
        "vinyl": (40, 210, 60),
        "plastic": (20, 145, 255),
    }
    for mat, info in sheets["bins"].items():
        bx, by = info["center_cm"]
        bw, bh = info["size_cm"]
        hw, hh = bw / 2.0, bh / 2.0
        box_3d = np.array(
            [
                [bx - hw, by - hh, 0.0],
                [bx + hw, by - hh, 0.0],
                [bx + hw, by + hh, 0.0],
                [bx - hw, by + hh, 0.0],
            ],
            dtype=float,
        )
        box_2d, _ = cv2.fisheye.projectPoints(box_3d.reshape(-1, 1, 3), rv, tv, k_mat, d_vec)
        pts_b = box_2d.reshape(-1, 2).astype(int)
        col = colors.get(mat, (255, 255, 255))
        cv2.polylines(vis, [pts_b], True, col, 3)
        center_2d, _ = cv2.fisheye.projectPoints(
            np.array([[[bx, by, 0.0]]], dtype=float), rv, tv, k_mat, d_vec
        )
        px, py = center_2d.reshape(2).astype(int)
        cv2.circle(vis, (int(px), int(py)), 4, col, -1)
        cv2.putText(
            vis,
            f"{mat} ({bx},{by})",
            (int(px) - 36, int(py) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            col,
            2,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="리본 카메라 재보정(팔 미구동)")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--overlay", type=str, default="")
    args = ap.parse_args()

    res, last_frame, corners = solve_pose(args.frames)
    summary = {k: v for k, v in res.items() if k not in ("R", "rv", "tv")}
    print(json.dumps(summary, ensure_ascii=False))
    if not res.get("ok"):
        return 1
    if args.save:
        saved = save_pose(res)
        print(f"SAVED: {saved}")
    if args.overlay and last_frame is not None and corners is not None:
        ov = render_overlay(last_frame, corners, res, Path(args.overlay))
        print(f"OVERLAY: {ov}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

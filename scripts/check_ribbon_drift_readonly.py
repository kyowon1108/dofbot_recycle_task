"""리본 카메라 JPEG GET만으로 마커 관측·잔차·5계층 가드 입력 범위를 기록한다."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.dashboard.camera_proxy import fetch_frame_jpeg
from dofbot_hybrid.perception.camera_drift import MarkerBoard
from dofbot_hybrid.perception.extrinsic_geometry import ExtrinsicGeometry, dlt_condition
from dofbot_hybrid.perception.nadir_geometry import VirtualNadirProjector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cam-url", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    p = VirtualNadirProjector()
    b = MarkerBoard(p)
    cfg = load_json_config("camera_drift.json")

    def area(pix: np.ndarray) -> float:
        return cv2.contourArea(cv2.convexHull(pix.astype(np.float32))) / (p.img_w * p.img_h)

    def stats(ids: tuple[int, ...], pixels: np.ndarray) -> dict:
        pts = np.concatenate([b.points[mid] for mid in ids])
        und = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), p.k_mat, p.d_vec).reshape(-1, 2)
        return {"hull_fraction": area(pixels), "x_span_cm": float(np.ptp(pts[:, 0])),
                "dlt_condition": dlt_condition(pts, und) if len(pts) >= 6 else None}

    all_pix = b.project(np.concatenate(list(b.points.values())), rvec=p.r_vec, tvec=p.t_vec)
    summary = {"scope": "카메라 JPEG GET 전용, Park 관절 상태 및 보정 적용 미확인",
               "all_14_projected": stats(tuple(b.points), all_pix),
               "hull_gate": cfg["min_hull_fraction"],
               "current_pose_shadow_geometry": ExtrinsicGeometry(p, cfg).shadow_rejection(p) or "pass",
               "frames": []}
    for i in range(3):
        if i:
            time.sleep(cfg["confirm_gap_s"])
        try:
            raw, meta = fetch_frame_jpeg(args.cam_url, "ribbon", timeout_s=2.0)
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("JPEG 디코딩 실패")
            started = time.perf_counter()
            corners = b.detect(frame)
            elapsed = (time.perf_counter() - started) * 1000
            row = {"camera_seq": meta["X-Seq"], "shape": list(frame.shape), "ids": sorted(corners),
                   "left_right": b.sides(corners), "detect_ms": elapsed}
            if corners:
                r = np.linalg.norm(b.residuals(corners, p.r_vec, p.t_vec), axis=1)
                row.update(stats(tuple(corners), np.concatenate(list(corners.values()))))
                row.update(mean_error_px=float(r.mean()), max_corner_error_px=float(r.max()))
            summary["frames"].append(row)
        except (OSError, ValueError) as exc:
            summary["camera_error"] = f"{type(exc).__name__}: {exc}"
            break
    result = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None:
        args.out.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()

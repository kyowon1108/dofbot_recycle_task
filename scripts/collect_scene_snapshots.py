"""사람이 직접 배치한 장면 사진(30~80장) + YOLO 검출 + 선택적 MoGe-2 깊이 메타데이터 수집기.

사용 규칙:
  - 반드시 사용자 명시 승인 후 `--approved`를 지정해 실행한다.
  - 카메라 서버(`:5558`)에는 GET 요청만 보내고 HEAD 요청을 절대 보내지 않는다.
  - 프록시 환경변수를 무시하고 직접 연결한다.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import ProxyHandler, build_opener

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)
urllib.request.install_opener(build_opener(ProxyHandler({})))

import cv2

from dofbot_hybrid.config import PACKAGE_ROOT
from dofbot_hybrid.depth_height import estimate_moge2_scene_details
from dofbot_hybrid.live_detector import LiveRibbonDetector


def build_scene_record(
    scene_idx: int,
    frame_bgr: Any,
    detector: LiveRibbonDetector,
    out_dir: Path,
    *,
    use_depth: bool = False,
) -> Dict[str, Any]:
    """단일 장면 프레임에서 검출·마스크·좌표(및 선택적 MoGe-2 높이)를 추출해 디스크에 저장한다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = detector.detect_frame(frame_bgr, use_state_judge=False)
    img_name = f"scene_{scene_idx:03d}.jpg"
    img_path = out_dir / img_name
    cv2.imwrite(str(img_path), frame_bgr)

    depth_map: Dict[int, Dict[str, Any]] = {}
    if use_depth and batch.objects:
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_jpg = Path(tmpd) / img_name
            cv2.imwrite(str(tmp_jpg), frame_bgr)
            depth_in = [
                {"track_id": o.track_id, "mask_px": batch.masks_px.get(o.track_id, [])}
                for o in batch.objects
            ]
            depth_map = estimate_moge2_scene_details(tmp_jpg, depth_in)

    objects_meta: List[Dict[str, Any]] = []
    for obj in batch.objects:
        tid = int(obj.track_id)
        lat_res = batch.latent_results.get(tid)
        ddet = depth_map.get(tid) or {}
        objects_meta.append(
            {
                "track_id": tid,
                "material": obj.material,
                "confidence": obj.confidence,
                "x_cm": obj.x_cm,
                "y_cm": obj.y_cm,
                "width_cm": obj.width_cm,
                "length_cm": obj.length_cm,
                "height_cm": obj.height_cm,
                "posture": obj.posture,
                "grasp_yaw_deg": obj.grasp_yaw_deg,
                "box_px": list(batch.boxes_px.get(tid, (0, 0, 0, 0))),
                "mask_px": batch.masks_px.get(tid, []),
                "latent_posture": getattr(lat_res, "posture", None) if lat_res is not None else None,
                "moge2_height_cm": ddet.get("height_cm"),
                "rim_world_xy_cm": ddet.get("rim_world_xy_cm"),
            }
        )

    record = {
        "scene_id": f"scene_{scene_idx:03d}_{int(time.time())}",
        "image_name": img_name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "objects": objects_meta,
    }
    meta_path = out_dir / f"scene_{scene_idx:03d}.json"
    meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="사람 배치 장면 스냅샷 및 YOLO/MoGe-2 메타데이터 수집기")
    ap.add_argument("--approved", action="store_true", help="실기 카메라(:5558) GET 접근 승인 플래그")
    ap.add_argument("--count", type=int, default=40, help="수집할 장면 수")
    ap.add_argument("--out", type=Path, default=PACKAGE_ROOT / "datasets" / "scene_snapshots")
    ap.add_argument("--cam-url", default="http://169.254.10.10:5558")
    ap.add_argument("--use-depth", action="store_true", help="장면별 1회 MoGe-2 높이 함께 기록")
    ap.add_argument("--auto-interval-s", type=float, default=0.0, help="0이면 매 장면 Enter 대기, 양수면 지정 초 간격 자동 촬영")
    args = ap.parse_args(argv)

    if not args.approved:
        raise SystemExit("오류: :5558 카메라 접근을 위해서는 --approved 플래그가 필요합니다.")

    detector = LiveRibbonDetector()
    for i in range(1, int(args.count) + 1):
        if args.auto_interval_s <= 0.0:
            input(f"[{i}/{args.count}] 물체를 배치한 뒤 Enter를 누르세요 (중단 Ctrl+C): ")
        else:
            time.sleep(float(args.auto_interval_s))
        frame = detector.grab_frame(args.cam_url)
        rec = build_scene_record(i, frame, detector, args.out, use_depth=args.use_depth)
        print(json.dumps({"saved": rec["image_name"], "n_objects": len(rec["objects"])}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

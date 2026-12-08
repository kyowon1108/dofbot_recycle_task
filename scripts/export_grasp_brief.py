"""GPT-6 Astra / 프런티어 VLM 집기 전략 판정용 장면 브리핑 + JSON 스키마 생성기.

기존 YOLO 기하·픽셀 세그멘테이션·높이/겹침 분석과 DOFBOT 물리 제약(`open_deg=40°`, 최대 간격 `5.82cm`)을
이미지 오버레이(`scene_annotated.jpg`) 및 구조화 프롬프트(`brief.json`)로 묶어 내보낸다.
요플레 컵(폭 6.8cm > 5.82cm)처럼 중앙 통째 파지가 안 되는 물체에 대해 `rim_pinch` / `topple_then_pick` /
`center_enclose` / `skip` 전략을 VLM에 질의할 때 바로 입력으로 사용할 수 있다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import ProxyHandler, build_opener

import cv2

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)
_NO_PROXY = build_opener(ProxyHandler({}))
urllib.request.install_opener(_NO_PROXY)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dofbot_hybrid.config import load_arm_limits, load_sheets_5cm  # noqa: E402
from dofbot_hybrid.depth_height import estimate_moge2_scene_details, fuse_height_cm  # noqa: E402
from dofbot_hybrid.grasp_strategy import select_grasp_strategy  # noqa: E402
from dofbot_hybrid.live_detector import LiveRibbonDetector  # noqa: E402
from dofbot_hybrid.orchestrator import finger_gap_cm, load_orchestrator_settings  # noqa: E402


ASTRA_PROMPT_TEMPLATE = """You are planning tabletop pick-and-place grasp strategies for a 6-DOF DOFBOT arm.
Hardware limits:
- Profile: {profile}
- Gripper open angle: 40.0 deg (maximum parallel finger gap = {max_gap_cm:.2f} cm).
- If an object's narrow width exceeds {max_gap_cm:.2f} cm, `center_enclose` is physically impossible; evaluate `rim_pinch` (grasp thin cup/container rim edge <= 1.2 cm thick) or `topple_then_pick` or `skip`.
- J5 wrist roll range: [0, 270] deg; target `grasp_yaw_deg` aligns fingers along the narrowest graspable axis.

Detected scene objects (calibrated robot frame, z=0 mat plane):
{objects_json}

Target destination 5x5 cm color sheets:
{sheets_json}

Return ONLY a valid JSON array matching this schema (one object per `track_id`, ordered by recommended execution priority):
[
  {{
    "track_id": 1,
    "grasp_primitive": "center_enclose | rim_pinch | topple_then_pick | skip",
    "target_xy_cm": [0.0, 0.0],
    "grasp_yaw_deg": 0.0,
    "pad_z_cm": 2.0,
    "close_width_cm": 2.5,
    "posture_detail": "short visual description (upright/lying/tilted/opening_direction)",
    "reason": "short concise rationale"
  }}
]
"""


def build_brief(
    *,
    image_path: Optional[Path] = None,
    cam_url: str = "http://169.254.10.10:5558",
    out_dir: Path = ROOT / "experiments" / "20261207_grasp_brief",
    profile: str = "conservative",
    use_depth: bool = False,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    det = LiveRibbonDetector()
    if image_path is not None:
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {image_path}")
    else:
        frame = det.grab_frame(cam_url)

    batch = det.detect_frame(frame)
    ov_path = out_dir / "scene_annotated.jpg"
    det.save_debug_overlay(frame, batch, ov_path)

    wrist_path: Optional[Path] = None
    if image_path is None:
        try:
            with _NO_PROXY.open(f"{cam_url.rstrip('/')}/cam/wrist/frame.jpg", timeout=3.0) as resp:
                w_bytes = resp.read()
            wp = out_dir / "wrist_snapshot.jpg"
            wp.write_bytes(w_bytes)
            wrist_path = wp
        except Exception:
            wrist_path = None

    raw_frame_path = out_dir / "raw_scene.jpg"
    cv2.imwrite(str(raw_frame_path), frame)
    depth_details: Dict[int, Dict[str, Any]] = {}
    if use_depth:
        depth_input = [
            {"track_id": o.track_id, "mask_px": batch.masks_px.get(o.track_id, [])}
            for o in batch.objects
        ]
        calib_dict = {
            "k_mat": det.k_mat.tolist(),
            "d_vec": det.d_vec.tolist(),
            "r_mat": det.r_mat.tolist(),
            "c_rob": det.c_rob.tolist(),
            "arc_center": list(det.arc_center),
            "arc_radius_cm": float(det.arc_radius_cm),
        }
        depth_details = estimate_moge2_scene_details(raw_frame_path, depth_input, calib_dict=calib_dict)

    max_gap = round(float(finger_gap_cm(40.0)), 2)
    bins = load_sheets_5cm()["bins"]
    limits = load_arm_limits()
    orch_materials = load_orchestrator_settings(profile).materials

    objs_payload: List[Dict[str, Any]] = []
    for o in batch.objects:
        ddet = depth_details.get(o.track_id) or {}
        dh = ddet.get("height_cm")
        rim_hint = ddet.get("rim_world_xy_cm")
        fused_h = fuse_height_cm(
            o.height_cm,
            dh,
            material=o.material,
            posture=o.posture,
            mask_area_px=len(batch.masks_px.get(o.track_id, [])),
        )
        fp = batch.footprints_cm.get(o.track_id, [])
        spec = select_grasp_strategy(
            o,
            open_gap_cm=max_gap,
            material_cfg=orch_materials.get(o.material),
            profile=profile,
            footprint_cm=fp,
            rim_hint_xy_cm=rim_hint,
            allow_rim_pinch=True,
        )
        objs_payload.append(
            {
                "track_id": o.track_id,
                "material": o.material,
                "posture": o.posture,
                "confidence": o.confidence,
                "center_xy_cm": [o.x_cm, o.y_cm],
                "width_cm": o.width_cm,
                "length_cm": o.length_cm,
                "height_cm": fused_h,
                "geom_height_cm": o.height_cm,
                "depth_height_cm": dh,
                "depth_detail": ddet if ddet else None,
                "grasp_yaw_deg": o.grasp_yaw_deg,
                "center_enclose_feasible": bool(o.material == "vinyl" or o.width_cm <= max_gap),
                "auto_strategy": (
                    {
                        "grasp_primitive": spec.grasp_primitive,
                        "target_xy_cm": list(spec.target_xy_cm),
                        "grasp_yaw_deg": spec.grasp_yaw_deg,
                        "recommended_j5_deg": spec.recommended_j5_deg,
                        "pad_z_cm": spec.pad_z_cm,
                        "close_width_cm": spec.close_width_cm,
                        "reason": spec.reason,
                    }
                    if spec is not None
                    else None
                ),
                "overlaps_or_close": batch.overlaps.get(o.track_id, []),
                "footprint_cm": fp,
                "mask_px": batch.masks_px.get(o.track_id, []),
            }
        )

    prompt_text = ASTRA_PROMPT_TEMPLATE.format(
        profile=profile,
        max_gap_cm=max_gap,
        objects_json=json.dumps(objs_payload, ensure_ascii=False, indent=2),
        sheets_json=json.dumps({k: v["center_cm"] for k, v in bins.items()}, ensure_ascii=False),
    )

    brief = {
        "profile": profile,
        "gripper_open_deg": 40.0,
        "max_open_gap_cm": max_gap,
        "park_pose_deg": limits["park_pose_deg"],
        "images": {
            "ribbon_annotated": str(ov_path),
            "wrist": str(wrist_path) if wrist_path else None,
        },
        "sheets_cm": bins,
        "objects": objs_payload,
        "astra_prompt": prompt_text,
    }
    brief_path = out_dir / "brief.json"
    brief_path.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "astra_prompt.txt").write_text(prompt_text, encoding="utf-8")
    return {"brief_json": str(brief_path), "annotated": str(ov_path), "objects": len(objs_payload)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Astra 6 / VLM 집기 전략 브리핑 내보내기")
    ap.add_argument("--image", type=Path, default=None, help="기존 리본 이미지 경로 (생략 시 라이브 카메라 5558)")
    ap.add_argument("--cam-url", default="http://169.254.10.10:5558")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments" / "20261207_grasp_brief")
    ap.add_argument("--profile", default="conservative")
    ap.add_argument("--use-depth", action="store_true", help="별도 MoGe-2 venv로 매트 크롭 높이 융합 활성화")
    args = ap.parse_args()
    res = build_brief(
        image_path=args.image,
        cam_url=args.cam_url,
        out_dir=args.out_dir,
        profile=args.profile,
        use_depth=bool(args.use_depth),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

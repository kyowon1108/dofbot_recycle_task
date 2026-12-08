"""색종이 위에 정렬된 물체들을 다음 실기 라운드 시험을 위해 빈 작업 공간으로 안전하게 재배치(분산)한다.

사용자 실기 승인(`--approved`) 후에만 실행하며, `OrchestratorSettings.sheet_centers_cm`를
목표 분산 좌표로 바꿔 `OracleOrchestrator` 안전 경로 계획/실행/복귀를 그대로 사용한다.
실행 예:
  env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Volumes/KAPR/Dofbot_LKW/src \
    /Users/kapr/Projects/University/dofbot/.venv/bin/python scripts/scatter_scene.py --approved
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import os
import sys
import time
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import ProxyHandler, build_opener

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)
urllib.request.install_opener(build_opener(ProxyHandler({})))

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config  # noqa: E402
from dofbot_hybrid.hw_client import HardwareClient  # noqa: E402
from dofbot_hybrid.latent_classifier import build_latent_classifier  # noqa: E402
from dofbot_hybrid.live_detector import DetectionBatch, LiveRibbonDetector  # noqa: E402
from dofbot_hybrid.orchestrator import (  # noqa: E402
    OracleOrchestrator,
    PickPlan,
    build_hardware_orchestrator,
    load_orchestrator_settings,
)
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402

SCATTER_TARGETS_CM: Dict[str, Tuple[float, float]] = {
    "vinyl": (-11.5, 17.5),
    "paper": (7.5, 18.5),
    "plastic": (-1.5, 14.5),
}


def _build_open_world() -> Tuple[Any, Any]:
    exp_dir = str(PACKAGE_ROOT / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    mod = importlib.import_module("20261208_open_world_engine.open_world_engine")
    ow = mod.OpenWorldTabletopBackend(use_yoloe=True, use_sam_refine=True, use_self_cal_anomaly=True)
    lat = build_latent_classifier(load_json_config("vision.json"), mode="assist")
    if lat is not None:
        lat.warmup()
    return ow, lat


def _relabel_sheet_others(
    batch: DetectionBatch,
    sheet_centers_cm: Dict[str, Tuple[float, float]],
    radius_cm: float = 5.5,
) -> DetectionBatch:
    new_objs: List[DetectedObject] = []
    for o in batch.objects:
        if o.material == "other":
            best_mat: Optional[str] = None
            best_d = radius_cm
            for mat, (sx, sy) in sheet_centers_cm.items():
                d = math.hypot(float(o.x_cm) - float(sx), float(o.y_cm) - float(sy))
                if d <= best_d:
                    best_d = d
                    best_mat = mat
            if best_mat is not None:
                o = replace(o, material=best_mat, confidence=max(0.75, float(o.confidence)))
        new_objs.append(o)
    return replace(batch, objects=new_objs)


def main() -> int:
    ap = argparse.ArgumentParser(description="색종이 위 정렬 물체를 빈 작업 공간으로 안전 분산")
    ap.add_argument("--approved", action="store_true", help="사용자 실기 실행 승인 플래그")
    ap.add_argument("--profile", default="conservative", choices=("conservative", "extended_verified"))
    ap.add_argument("--cam-url", default="http://169.254.10.10:5558")
    ap.add_argument("--robot-url", default="http://127.0.0.1:5560")
    ap.add_argument("--only", choices=("paper", "vinyl", "plastic"), default=None, help="특정 재질 1개만 분산 이동")
    ap.add_argument("--vinyl-xy", type=float, nargs=2, default=None, metavar=("X", "Y"), help="비닐 목표 분산 좌표(cm)")
    ap.add_argument(
        "--proposal-backend",
        choices=("yolo", "open_world"),
        default="yolo",
        help="물체 인식 백엔드 (yolo=기존, open_world=OpenWorld+Latent)",
    )
    ap.add_argument(
        "--snapshot-out",
        type=Path,
        default=Path("/Volumes/KAPR/Dofbot_LKW/experiments/20261208_postfix_run/before_round7.jpg"),
    )
    args = ap.parse_args()
    if not args.approved:
        raise SystemExit("오류: 실기 팔 구동을 위해서는 --approved 플래그가 필요합니다.")

    logging.basicConfig(level=logging.WARNING, stream=sys.stdout, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("dofbot_hybrid").setLevel(logging.INFO)

    # run_real_round._safe_return_to_park 재사용
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_real_round import _safe_return_to_park  # noqa: E402

    st = load_orchestrator_settings(profile=args.profile)
    targets = dict(SCATTER_TARGETS_CM)
    if args.vinyl_xy is not None:
        targets["vinyl"] = (float(args.vinyl_xy[0]), float(args.vinyl_xy[1]))
    scatter_st = replace(
        st,
        sheet_centers_cm=targets,
        on_sheet_margin_cm=2.0,
        on_sheet_exit_margin_cm=2.5,
    )
    detector = LiveRibbonDetector()
    ow_backend, latent_clf = _build_open_world() if args.proposal_backend == "open_world" else (None, None)
    orig_sheet_centers = dict(st.sheet_centers_cm)
    latest: Dict[str, Optional[DetectionBatch]] = {"batch": None}
    all_sheets_occupied = {"paper", "vinyl", "plastic"}

    def _detect(
        frame_bgr: Any,
        *,
        occupied_set: set[str],
        fast_only: bool = False,
        relabel: bool = False,
    ) -> DetectionBatch:
        if ow_backend is not None:
            b = ow_backend.detect_batch(
                frame_bgr,
                latent_classifier=latent_clf,
                fast_only=fast_only,
                occupied_sheets=occupied_set,
            )
        else:
            b = detector.detect_frame(frame_bgr, occupied_sheets=occupied_set, use_state_judge=False)
        return _relabel_sheet_others(b, orig_sheet_centers) if relabel else b

    # --only 지정 시 나머지 재질의 목표 좌표를 현재 감지 위치로 맞춰 후보는 제외하되 이웃 장애물(scene)에는 유지한다.
    if args.only is not None:
        probe_frame = detector.grab_frame(args.cam_url)
        detector.reset_posture_history()
        probe_batch = _detect(probe_frame, occupied_set=all_sheets_occupied, fast_only=False, relabel=True)
        for po in probe_batch.objects:
            if po.material != args.only and po.material in targets:
                targets[po.material] = (float(po.x_cm), float(po.y_cm))
        scatter_st = replace(scatter_st, sheet_centers_cm=targets)

    def vision_fn() -> List[DetectedObject]:
        time.sleep(0.35)
        detector.reset_posture_history()
        n_frames = 1 if ow_backend is not None else 3
        batch: Optional[DetectionBatch] = None
        for _ in range(n_frames):
            frame = detector.grab_frame(args.cam_url)
            batch = _detect(frame, occupied_set=all_sheets_occupied, fast_only=False, relabel=True)
        assert batch is not None
        latest["batch"] = batch
        return list(batch.objects)

    def after_scatter_check(plan: PickPlan) -> bool:
        time.sleep(float(st.settle_s))
        detector.reset_posture_history()
        frame = detector.grab_frame(args.cam_url)
        v_batch = _detect(frame, occupied_set=all_sheets_occupied, fast_only=True, relabel=False)
        tx, ty = float(plan.drop.target_xy_cm[0]), float(plan.drop.target_xy_cm[1])
        gx, gy = float(plan.target.x_cm), float(plan.target.y_cm)
        at_target = any(
            (o.material == plan.target.material or o.material == "other") and math.hypot(o.x_cm - tx, o.y_cm - ty) <= 6.5
            for o in v_batch.objects
        )
        left_origin = not any(
            math.hypot(o.x_cm - gx, o.y_cm - gy) <= 2.5
            for o in v_batch.objects
        )
        return at_target or left_origin

    speed_cli = HardwareClient(robot_base_url=args.robot_url, dry_run=False, timeout_s=5.0)
    prev_pol = "risk"
    try:
        prev_pol = str((speed_cli.get_robot_state().get("speed_config") or {}).get("stage_policy") or "risk")
        speed_cli.set_speed_config(stage_policy="off", note="scatter_scene")
    except Exception:
        pass

    res = None
    try:
        _safe_return_to_park(args.robot_url, st)
        orch: OracleOrchestrator = build_hardware_orchestrator(
            Path("/dev/null"),
            approved=True,
            robot_base_url=args.robot_url,
            cam_base_url=args.cam_url,
            recorder=None,
            settings=scatter_st,
        )
        orch.vision = vision_fn
        orch.footprint_fn = lambda o: (latest["batch"].footprints_cm.get(o.track_id) if latest["batch"] else None)
        orch.cup_obs_fn = lambda o: (latest["batch"].cup_observations.get(o.track_id) if latest["batch"] else None)
        orch.allow_rim_pinch = True
        orch.allow_reposition = False
        orch.success_fn = after_scatter_check

        res = orch.run_round(max_picks=1 if args.only is not None else 3)
    finally:
        try:
            speed_cli.set_speed_config(stage_policy=prev_pol, note="restore_after_scatter")
        except Exception:
            pass
        _safe_return_to_park(args.robot_url, st)

    time.sleep(0.4)
    snap_frame = detector.grab_frame(args.cam_url)
    detector.reset_posture_history()
    snap_batch = _detect(snap_frame, occupied_set=set(), fast_only=False, relabel=False)
    detector.save_debug_overlay(snap_frame, snap_batch, args.snapshot_out)

    summary = {
        "stop_reason": res.stop_reason if res else "aborted",
        "elapsed_s": res.elapsed_s if res else 0.0,
        "n_success": res.n_success if res else 0,
        "picks": [
            {
                "material": p.material,
                "from_xy": [p.plan.target.x_cm, p.plan.target.y_cm] if p.plan else None,
                "to_xy": list(p.plan.drop.target_xy_cm) if p.plan else None,
                "motion_ok": p.motion_ok,
                "success": p.success,
                "reason": p.reason,
            }
            for p in (res.picks if res else [])
        ],
        "post_scatter_objects": [
            {"id": o.track_id, "material": o.material, "posture": o.posture, "xy": [o.x_cm, o.y_cm], "h": o.height_cm}
            for o in snap_batch.objects
        ],
        "snapshot": str(args.snapshot_out),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

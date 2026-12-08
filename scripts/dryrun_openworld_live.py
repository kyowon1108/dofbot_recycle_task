"""하드웨어(:5560)·팔 구동 0회 조건에서 OpenWorld 전 모델 동시 상주 드라이런 및 Stage 1->2->3 검증.

목적:
  1. 탑뷰 카메라(`http://169.254.10.10:5558/cam/ribbon/frame.jpg`) 1장 획득(오프라인 시 최신 `datasets/real_raw` 폴백).
  2. `OpenWorldTabletopBackend`(YOLOE-26m-seg-pf + MoGe-2 + DINOv2-s14 + SAM 2.1 Tiny)
     + `LatentMaterialClassifier`(dinov2_vitb14__lora_last2) + `Qwen3MLXClassifier`(8B, OPEN_WORLD_JSON_PROMPT)
     동시 상주 상태에서 RAM/RSS 및 콜드/웜 지연을 실측한다.
  3. Stage 1(`DetectionBatch`) -> Stage 2(`select_grasp_strategy`) -> Stage 3(`plan_pick_with_fallback` 오프라인 IK)을
     물체별로 시뮬레이션하고, 오버레이(`live_dryrun_overlay.jpg`)와 보고서(`live_dryrun_report.json`)를 저장한다.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pickle
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config
from dofbot_hybrid.grasp_strategy import select_grasp_strategy
from dofbot_hybrid.latent_classifier import build_latent_classifier
from dofbot_hybrid.live_detector import DetectionBatch, LiveRibbonDetector
from dofbot_hybrid.orch_settings import finger_gap_cm
from dofbot_hybrid.orchestrator import load_orchestrator_settings
from dofbot_hybrid.plan_types import PlanError, RepositionRequired
from dofbot_hybrid.qwen3_mlx_classifier import PROMPTS, Qwen3MLXClassifier
from dofbot_hybrid.qwen_material_classifier import make_two_panel_crop
from dofbot_hybrid.stage_plan import plan_pick_with_fallback

OUT_DIR = PACKAGE_ROOT / "experiments" / "20261208_open_world_engine"
OVERLAY_PATH = OUT_DIR / "live_dryrun_overlay.jpg"
REPORT_PATH = OUT_DIR / "live_dryrun_report.json"


def _process_rss_tree_mb() -> Dict[str, Any]:
    """현재 파이썬 프로세스와 직계/자손 워커(`MoGe-2`, `Qwen3-VL-8B` 등)의 RSS를 MB 단위로 집계한다."""
    root_pid = os.getpid()
    proc_map: Dict[int, Tuple[int, float, str]] = {}
    children_of: Dict[int, List[int]] = {}
    try:
        out = subprocess.check_output(
            ["/bin/ps", "-eo", "pid=,ppid=,rss=,command="],
            text=True,
            timeout=5.0,
        )
        for line in out.splitlines():
            parts = line.strip().split(None, 3)
            if len(parts) < 4:
                continue
            pid = int(parts[0])
            ppid = int(parts[1])
            rss_mb = int(parts[2]) / 1024.0
            cmd = parts[3]
            proc_map[pid] = (ppid, rss_mb, cmd)
            children_of.setdefault(ppid, []).append(pid)
    except Exception as exc:
        return {"error": str(exc), "main_rss_mb": 0.0, "total_tree_rss_mb": 0.0, "children": []}

    visited: List[int] = []
    stack = [root_pid]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in proc_map:
            continue
        seen.add(cur)
        visited.append(cur)
        for ch in children_of.get(cur, []):
            stack.append(ch)

    main_rss = proc_map.get(root_pid, (0, 0.0, ""))[1]
    child_rows: List[Dict[str, Any]] = []
    total_rss = main_rss
    for pid in visited:
        if pid == root_pid:
            continue
        _ppid, rss_mb, cmd = proc_map[pid]
        total_rss += rss_mb
        label = "worker"
        if "qwen3_mlx_worker" in cmd or "mlx" in cmd.lower():
            label = "qwen3_mlx_worker"
        elif "moge" in cmd.lower() or "depth_height" in cmd.lower():
            label = "moge2_worker"
        child_rows.append(
            {
                "pid": pid,
                "label": label,
                "rss_mb": round(rss_mb, 2),
                "cmd_tail": cmd[-100:],
            }
        )

    mps_info: Dict[str, Any] = {}
    try:
        import torch

        if torch.backends.mps.is_available():
            mps_info = {
                "mps_allocated_mb": round(torch.mps.current_allocated_memory() / (1024.0 * 1024.0), 2),
                "mps_driver_mb": round(torch.mps.driver_allocated_memory() / (1024.0 * 1024.0), 2),
            }
    except Exception:
        pass

    return {
        "main_rss_mb": round(main_rss, 2),
        "total_tree_rss_mb": round(total_rss, 2),
        "children": child_rows,
        "mps": mps_info,
    }


def _acquire_frame(cam_url: str, fallback_path: Optional[Path]) -> Tuple[np.ndarray, str, Optional[str]]:
    """실시간 카메라 프레임 1장을 가져오고, 오프라인이면 최신 `datasets/real_raw` 에피소드로 폴백한다."""
    cam_err: Optional[str] = None
    if not fallback_path:
        try:
            frame = LiveRibbonDetector.grab_frame(cam_url, timeout_s=3.5)
            return frame, f"live:{cam_url.rstrip('/')}/cam/ribbon/frame.jpg", None
        except Exception as exc:
            cam_err = f"{type(exc).__name__}: {exc}"

    cand_paths: List[Path] = []
    if fallback_path is not None:
        cand_paths.append(fallback_path)
    raw_dir = PACKAGE_ROOT / "datasets" / "real_raw"
    if raw_dir.is_dir():
        cand_paths.extend(sorted(raw_dir.glob("**/frames.pkl"), reverse=True))

    for p in cand_paths:
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            img = cv2.imread(str(p))
            if img is not None:
                return img, f"fallback_image:{p}", cam_err
        elif p.suffix.lower() == ".pkl" and p.is_file():
            with open(p, "rb") as f:
                rows = pickle.load(f)
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and row.get("top_jpeg"):
                        img = cv2.imdecode(np.frombuffer(row["top_jpeg"], np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            return img, f"fallback_pkl:{p}#idx={row.get('frame_index', 0)}", cam_err

    raise RuntimeError(f"카메라 획득 실패({cam_err}) 및 폴백 프레임도 찾지 못했습니다.")


def _draw_overlay(
    frame_bgr: np.ndarray,
    batch: DetectionBatch,
    stage_rows: List[Dict[str, Any]],
    *,
    frame_source: str,
    warm_full_ms: float,
    warm_fast_ms: float,
) -> np.ndarray:
    """검출·전략·IK 결과를 리본 카메라 원본 프레임 위에 시각화한다."""
    vis = frame_bgr.copy()
    row_by_tid = {int(r["track_id"]): r for r in stage_rows}
    colors = {
        "plastic": (0, 210, 80),
        "vinyl": (255, 190, 0),
        "paper": (0, 180, 255),
        "other": (60, 80, 255),
    }

    for obj in batch.objects:
        tid = int(obj.track_id)
        row = row_by_tid.get(tid, {})
        mat = str(row.get("effective_material", obj.material))
        col = colors.get(mat, (220, 220, 220))
        poly = batch.masks_px.get(tid) or []
        if len(poly) >= 3:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, col, 2, cv2.LINE_AA)
        box = batch.boxes_px.get(tid)
        if box is not None:
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        else:
            x1, y1 = int(obj.cx_px), int(obj.cy_px)

        stage3_status = row.get("stage3_status", "?")
        prim = row.get("stage2_primitive") or "-"
        vlm_noun = row.get("vlm_noun")
        vlm_tag = f" vlm:{vlm_noun}->{mat}" if vlm_noun else ""
        label = (
            f"#{tid} {mat}({obj.posture}) h={obj.height_cm:.1f}cm "
            f"[{prim} | IK:{stage3_status}]{vlm_tag}"
        )
        ty = max(22, y1 - 8)
        cv2.putText(vis, label, (max(6, x1), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (max(6, x1), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    banner = f"OpenWorld DryRun | src={Path(frame_source.split(':')[-1]).name} | full={warm_full_ms:.0f}ms fast={warm_fast_ms:.0f}ms | n={len(batch.objects)}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(vis, banner, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenWorld 전 모델 동시 상주 오프라인 드라이런(하드웨어 무구동)")
    ap.add_argument("--cam-url", default="http://169.254.10.10:5558")
    ap.add_argument("--fallback", type=Path, default=None, help="강제 폴백 이미지/frames.pkl 경로")
    ap.add_argument("--profile", default="conservative")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame, frame_source, cam_err = _acquire_frame(args.cam_url, args.fallback)
    rss_baseline = _process_rss_tree_mb()

    # 1) Latent classifier (dinov2_vitb14__lora_last2)
    vision_cfg = load_json_config("vision.json")
    t_lat0 = time.perf_counter()
    latent_clf = build_latent_classifier(vision_cfg, mode="assist")
    lat_warm_ms = float(latent_clf.warmup()) if latent_clf is not None else 0.0
    lat_init_ms = (time.perf_counter() - t_lat0) * 1000.0
    rss_after_latent = _process_rss_tree_mb()

    # 2) OpenWorld backend (YOLOE-26m-seg-pf + MoGe-2 + DINOv2-s14 + SAM 2.1 Tiny)
    exp_dir = str(PACKAGE_ROOT / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    ow_mod = importlib.import_module("20261208_open_world_engine.open_world_engine")
    t_ow0 = time.perf_counter()
    ow_backend = ow_mod.OpenWorldTabletopBackend(
        use_yoloe=True,
        use_sam_refine=True,
        use_self_cal_anomaly=True,
    )
    ow_init_ms = (time.perf_counter() - t_ow0) * 1000.0
    rss_after_ow_init = _process_rss_tree_mb()

    # 3) Qwen3-VL-8B MLX worker (OPEN_WORLD_JSON_PROMPT)
    vlm = Qwen3MLXClassifier.from_config(vision_cfg["qwen3_mlx"])
    vlm.settings = replace(vlm.settings, prompt_name="OPEN_WORLD_JSON_PROMPT")
    vlm.profile = replace(vlm.profile, prompt=PROMPTS["OPEN_WORLD_JSON_PROMPT"], answer_format="json")
    t_vlm0 = time.perf_counter()
    vlm.load()
    try:
        vlm_load_wall_ms = (time.perf_counter() - t_vlm0) * 1000.0
        rss_after_vlm_load = _process_rss_tree_mb()

        # 4) Stage 1 Cold + Warm x2 (Full: YOLOE+MoGe2+SelfCalDINO+SAM2) + Fast-Only x2
        t_c0 = time.perf_counter()
        cold_batch, cold_debug = ow_backend._evaluate_scene(frame, latent_classifier=latent_clf, fast_only=False)
        cold_full_ms = (time.perf_counter() - t_c0) * 1000.0
        rss_after_cold_full = _process_rss_tree_mb()

        warm_full_runs: List[float] = []
        warm_batch = cold_batch
        warm_debug = cold_debug
        for _ in range(2):
            t_w0 = time.perf_counter()
            warm_batch, warm_debug = ow_backend._evaluate_scene(frame, latent_classifier=latent_clf, fast_only=False)
            warm_full_runs.append((time.perf_counter() - t_w0) * 1000.0)

        warm_fast_runs: List[float] = []
        for _ in range(2):
            t_f0 = time.perf_counter()
            _fb, _fd = ow_backend._evaluate_scene(frame, latent_classifier=latent_clf, fast_only=True)
            warm_fast_runs.append((time.perf_counter() - t_f0) * 1000.0)

        # 5) VLM 에스컬레이션(other/is_ood 대상 + 워밍업 최소 1회) & Stage 2 -> Stage 3 시뮬레이션
        settings = load_orchestrator_settings(profile=args.profile)
        stage_rows: List[Dict[str, Any]] = []
        vlm_ran_count = 0
        for idx, obj in enumerate(warm_batch.objects):
            tid = int(obj.track_id)
            lat_res = warm_batch.latent_results.get(tid)
            cup_obs = warm_batch.cup_observations.get(tid)
            footprint = warm_batch.footprints_cm.get(tid)
            crop_bgr = warm_batch.crops_bgr.get(tid)

            needs_vlm = bool(obj.material == "other" or (lat_res is not None and lat_res.is_ood) or idx == 0)
            vlm_out: Optional[Dict[str, Any]] = None
            eff_obj = obj
            if needs_vlm and crop_bgr is not None:
                vlm_ran_count += 1
                two_panel = make_two_panel_crop(crop_bgr, None)
                vres = vlm.classify_crop(two_panel)
                raw_text = vres.raw_response or ""
                vlm_out = {
                    "material": vres.label,
                    "raw_text": raw_text,
                    "latency_ms": round(float(vres.latency_ms), 2),
                }
                try:
                    if "{" in raw_text and "}" in raw_text:
                        parsed = json.loads(raw_text[raw_text.find("{") : raw_text.rfind("}") + 1])
                        vlm_out["object_noun"] = parsed.get("object_noun")
                except Exception:
                    pass
                if obj.material == "other" and vres.label in ("plastic", "vinyl", "paper"):
                    eff_obj = replace(obj, material=vres.label, confidence=max(float(obj.confidence), 0.70))

            # Stage 2
            st2_spec = None
            st2_err = None
            try:
                mat_cfg = settings.materials.get(eff_obj.material)
                if mat_cfg is None:
                    st2_err = f"unsupported_material:{eff_obj.material}"
                else:
                    st2_spec = select_grasp_strategy(
                        eff_obj,
                        open_gap_cm=finger_gap_cm(settings.open_deg),
                        material_cfg=mat_cfg,
                        profile=settings.profile,
                        footprint_cm=footprint,
                        allow_rim_pinch=True,
                        allow_reposition=True,
                        cup_obs=cup_obs,
                    )
            except Exception as exc:
                st2_err = f"{type(exc).__name__}: {exc}"

            # Stage 3 (오프라인 IK 계획, 팔 이동 없음)
            st3_status = "skipped"
            st3_detail: Dict[str, Any] = {}
            try:
                plan = plan_pick_with_fallback(
                    eff_obj,
                    warm_batch.objects,
                    settings.park_pose_deg,
                    settings,
                    allow_rim_pinch=True,
                    allow_reposition=True,
                    footprint_cm=footprint,
                    cup_obs=cup_obs,
                )
                st3_status = "ok"
                st3_detail = {
                    "strategy_primitive": plan.strategy_primitive,
                    "profile": plan.profile,
                    "approach_class": plan.grasp.approach_class,
                    "below_horizontal_deg": round(float(plan.grasp.below_horizontal_deg), 2),
                    "open_deg": round(float(plan.open_deg), 1),
                    "close_deg": round(float(plan.close_deg), 1),
                    "grasp_tip_cm": [round(float(v), 2) for v in plan.grasp_tip_cm],
                    "n_steps": len(plan.steps),
                }
            except RepositionRequired as rep:
                st3_status = "reposition_required"
                st3_detail = {"reason": str(rep)}
            except PlanError as exc:
                st3_status = "plan_error"
                st3_detail = {"reason": str(exc)}

            stage_rows.append(
                {
                    "track_id": tid,
                    "stage1_material": obj.material,
                    "effective_material": eff_obj.material,
                    "posture": eff_obj.posture,
                    "confidence": round(float(obj.confidence), 4),
                    "x_cm": round(float(obj.x_cm), 2),
                    "y_cm": round(float(obj.y_cm), 2),
                    "width_cm": round(float(obj.width_cm), 2),
                    "length_cm": round(float(obj.length_cm), 2),
                    "height_cm": round(float(obj.height_cm), 2),
                    "latent": (
                        {
                            "material": lat_res.material,
                            "posture": lat_res.posture,
                            "is_ood": bool(lat_res.is_ood),
                            "ood_reason": lat_res.ood_reason,
                            "energy_target": round(float(lat_res.energy_target), 4),
                        }
                        if lat_res is not None
                        else None
                    ),
                    "vlm": vlm_out,
                    "vlm_noun": vlm_out.get("object_noun") if vlm_out else None,
                    "stage2_primitive": st2_spec.grasp_primitive if st2_spec is not None else None,
                    "stage2_error": st2_err,
                    "stage3_status": st3_status,
                    "stage3_plan": st3_detail,
                }
            )

        vlm_stats = vlm.worker_stats()
        rss_peak_coresident = _process_rss_tree_mb()
    finally:
        vlm.close()

    warm_full_mean = float(np.mean(warm_full_runs))
    warm_fast_mean = float(np.mean(warm_fast_runs))
    vis = _draw_overlay(
        frame,
        warm_batch,
        stage_rows,
        frame_source=frame_source,
        warm_full_ms=warm_full_mean,
        warm_fast_ms=warm_fast_mean,
    )
    cv2.imwrite(str(OVERLAY_PATH), vis)

    report = {
        "frame_source": frame_source,
        "live_cam_error": cam_err,
        "frame_shape": list(frame.shape),
        "init_ms": {
            "latent_init_plus_warmup_ms": round(lat_init_ms, 1),
            "latent_warmup_only_ms": round(lat_warm_ms, 1),
            "open_world_init_ms": round(ow_init_ms, 1),
            "qwen3_vlm_load_ms": round(vlm_load_wall_ms, 1),
        },
        "latency_ms": {
            "cold_full_ms": round(cold_full_ms, 1),
            "warm_full_runs_ms": [round(v, 1) for v in warm_full_runs],
            "warm_full_mean_ms": round(warm_full_mean, 1),
            "warm_fast_runs_ms": [round(v, 1) for v in warm_fast_runs],
            "warm_fast_mean_ms": round(warm_fast_mean, 1),
            "stage1_breakdown_ms": warm_debug.get("timings_ms", {}),
            "vlm_calls": vlm_ran_count,
        },
        "memory_mb": {
            "baseline": rss_baseline,
            "after_latent": rss_after_latent,
            "after_open_world_init": rss_after_ow_init,
            "after_qwen_load": rss_after_vlm_load,
            "after_cold_full": rss_after_cold_full,
            "coresident_peak": rss_peak_coresident,
            "qwen3_worker_stats_mb": {
                k: round(float(v) / (1024.0 * 1024.0), 2) if isinstance(v, (int, float)) else v
                for k, v in vlm_stats.items()
            },
        },
        "n_detected": len(warm_batch.objects),
        "objects": stage_rows,
        "overlay_path": str(OVERLAY_PATH),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

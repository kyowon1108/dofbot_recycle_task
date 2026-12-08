"""Head-to-Head Offline A/B Benchmark: YoloV10Backend vs OpenWorldTabletopBackend (Virtual Nadir + MoGe-2 + AnomalyDINO)."""

from __future__ import annotations

import importlib
import json
import math
import os
import pickle
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "YOLO_OFFLINE"):
    os.environ[_k] = "1"

import cv2
import numpy as np

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

_geom = importlib.import_module("20261208_open_world_engine.nadir_geometry")
_anom = importlib.import_module("20261208_open_world_engine.anomaly_fg")
_moge = importlib.import_module("20261208_open_world_engine.moge_surface")
_eng = importlib.import_module("20261208_open_world_engine.open_world_engine")

from dofbot_hybrid.config import PACKAGE_ROOT
from dofbot_hybrid.latent_classifier import LatentMaterialPostureClassifier
from dofbot_hybrid.live_detector import _rect_geometry

OUT_DIR = Path(__file__).resolve().parent
RAW_DIR = PACKAGE_ROOT / "datasets" / "real_raw"
DISTILL_DIR = PACKAGE_ROOT / "experiments" / "20261208_latent_distill"


def _load_top_frame(ep_dir: Path) -> Optional[np.ndarray]:
    with open(ep_dir / "frames.pkl", "rb") as f:
        frames = pickle.load(f)
    if not frames:
        return None
    raw = frames[0].get("top_jpeg") if isinstance(frames[0], dict) else getattr(frames[0], "top_jpeg", None)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None


def _draw_overlay(frame_bgr: np.ndarray, proposals: List[Any], title: str, color: Tuple[int, int, int]) -> np.ndarray:
    vis = frame_bgr.copy()
    for p in proposals:
        pts = np.asarray(p.mask_px, dtype=np.int32).reshape(-1, 1, 2)
        if len(pts) >= 3:
            cv2.polylines(vis, [pts], True, color, 2)
        x1, y1, x2, y2 = p.box_xyxy
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
        tag = f"#{p.track_id} {p.cue_source}" if p.cue_source != "yolo_v10" else f"#{p.track_id} {p.raw_material}"
        if p.height_p90_cm is not None:
            tag += f" h={p.height_p90_cm:.1f}"
        cv2.putText(vis, tag, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
    cv2.putText(vis, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 3)
    cv2.putText(vis, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 220, 255), 2)
    return cv2.resize(vis, (648, 486), interpolation=cv2.INTER_AREA)


def _match_target_proposals(proposals: List[Any], projector: Any, tx: float, ty: float, max_dist_cm: float = 3.5) -> Tuple[bool, Optional[float], Optional[Any]]:
    best_d = 999.0
    best_p = None
    for p in proposals:
        if len(p.mask_px) < 3:
            continue
        rob = projector.nadir_pts_to_robot_xy(projector.fisheye_pts_to_nadir(np.asarray(p.mask_px, dtype=float)), z_cm=2.0)
        cx, cy, *_ = _rect_geometry(rob)
        d = math.hypot(cx - tx, cy - ty)
        if d < best_d:
            best_d = d
            best_p = p
    return best_d <= max_dist_cm, (None if best_p is None else round(best_d, 2)), best_p


def _sheet_fp_count(proposals: List[Any], projector: Any) -> int:
    fp = 0
    for p in proposals:
        if p.mask_nadir.size > 0:
            inter = int((p.mask_nadir & projector.sheet_union_mask).sum())
            if inter / max(1, int(p.mask_nadir.sum())) > 0.65 and (p.height_p90_cm is None or p.height_p90_cm < 0.65):
                fp += 1
    return fp


def _composite_test2_ood_scenes(projector: Any, median_nadir: np.ndarray, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """other_11 미학습 물체(종이상자 5 + 공구 6)를 빈 매트 어안 프레임(1296×972) 작업영역에 배치해 테스트한다."""
    o11 = [r for r in rows if r.get("in_other_11")]
    # fisheye (1296, 972) -> nadir (440, 760) 역매핑으로 빈 매트 어안 복원
    u_f, v_f = np.meshgrid(np.arange(projector.img_w, dtype=np.float32), np.arange(projector.img_h, dtype=np.float32))
    fish_grid = np.column_stack([u_f.ravel(), v_f.ravel()])
    nadir_coords = projector.fisheye_pts_to_nadir(fish_grid).reshape(projector.img_h, projector.img_w, 2)
    inv_mx = nadir_coords[..., 0].astype(np.float32)
    inv_my = nadir_coords[..., 1].astype(np.float32)

    # 3개씩 4장 장면에 배치 (색종이·팔 구역을 피한 빈 매트 좌표)
    spots_xy = [(-13.0, 17.5), (0.0, 16.5), (13.0, 17.5)]
    scenes = []
    for si in range(0, len(o11), 3):
        chunk = o11[si : si + 3]
        canvas_nadir = median_nadir.copy()
        placed = []
        for idx, r in enumerate(chunk):
            crop = cv2.imread(str(DISTILL_DIR / r["crop_path"]))
            if crop is None:
                continue
            # 크롭을 ~72px (~5.3cm) 크기로 리사이즈하고 테두리 배경과의 차분으로 부드럽게 합성
            scale = 76.0 / max(crop.shape[:2])
            nh, nw = max(24, int(round(crop.shape[0] * scale))), max(24, int(round(crop.shape[1] * scale)))
            cr = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            px_c, py_c = projector.robot_xy_to_nadir_px(np.array([spots_xy[idx]]), z_cm=0.0)[0]
            x0 = int(round(px_c - nw / 2))
            y0 = int(round(py_c - nh / 2))
            # 가우시안 원형/타원 알파로 중앙 물체 보존 (외곽 모서리 직선 단절 최소화)
            yy, xx = np.ogrid[:nh, :nw]
            rx, ry = 0.45 * nw, 0.45 * nh
            rad = np.sqrt(((xx - nw / 2.0) / rx) ** 2 + ((yy - nh / 2.0) / ry) ** 2)
            alpha = np.clip((1.05 - rad) / 0.25, 0.0, 1.0)[..., None].astype(np.float32)
            roi = canvas_nadir[y0 : y0 + nh, x0 : x0 + nw].astype(np.float32)
            canvas_nadir[y0 : y0 + nh, x0 : x0 + nw] = np.clip(alpha * cr.astype(np.float32) + (1.0 - alpha) * roi, 0, 255).astype(np.uint8)
            placed.append({"sample_id": r["sample_id"], "gt": r["material"], "x_cm": spots_xy[idx][0], "y_cm": spots_xy[idx][1]})

        fish_bgr = cv2.remap(canvas_nadir, inv_mx, inv_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        scenes.append({"scene_id": f"test2_ood_scene_{len(scenes)+1}", "frame_bgr": fish_bgr, "placed": placed})
    return scenes


def main() -> None:
    projector = _geom.VirtualNadirProjector()
    ep_dirs = sorted(p for p in RAW_DIR.glob("20261208_1*") if not p.name.startswith("._") and (p / "frames.pkl").is_file())
    assert len(ep_dirs) >= 30, f"실기 에피소드 부족: {len(ep_dirs)}"

    # 1. Phase 2 엔진은 외부 빈 매트 기준사진 없이 동작 (median_nadir는 Test 2 OOD 합성 캔버스용으로만 유지)
    cal_eps = ep_dirs[:20]
    eval_eps = ep_dirs[20:]
    vit, dev = _anom.load_dinov2_vits14_patch_extractor()
    nadir_cal = []
    for ep in cal_eps:
        bgr = _load_top_frame(ep)
        if bgr is not None:
            nadir_cal.append(projector.warp_to_nadir(bgr))
    ref_bank = _anom.build_nominal_bank_from_nadir_frames(nadir_cal, vit, dev, projector=projector)

    yolo_be = _eng.YoloV10Backend()
    ow_be = _eng.OpenWorldTabletopBackend(projector=projector, use_yoloe=True, use_sam_refine=True, use_self_cal_anomaly=True)
    lat_clf = LatentMaterialPostureClassifier(PACKAGE_ROOT / "models" / "latent_distill", ood_energy_threshold=1.47321)
    lat_clf.warmup()

    # 2. Suite A: 전체 38 실기 에피소드 (held-out 18 + 전체 38 + 121035 조명 급변 분리 집계)
    metrics: Dict[str, Any] = {
        "n_cal": len(cal_eps),
        "n_eval_heldout": len(eval_eps),
        "n_total": len(ep_dirs),
        "yolo": {"heldout_hit": 0, "heldout_tot": 0, "all_hit": 0, "all_tot": 0, "vinyl_hit": 0, "vinyl_tot": 0, "lat_ms": [], "sheet_fp": 0},
        "open_world": {"heldout_hit": 0, "heldout_tot": 0, "all_hit": 0, "all_tot": 0, "vinyl_hit": 0, "vinyl_tot": 0, "lat_ms": [], "fast_lat_ms": [], "sheet_fp": 0, "giant_bg_masks": 0, "mat_mae": []},
        "dim_warm_121035": {},
        "round7_lying_yakult": {},
        "test2_ood": {"yolo_hit": 0, "ow_hit": 0, "ow_fast_hit": 0, "total": 0, "items": []},
    }

    visual_map: Dict[str, np.ndarray] = {}
    for idx, ep in enumerate(ep_dirs):
        is_heldout = ep in eval_eps
        meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
        bgr = _load_top_frame(ep)
        if bgr is None:
            continue
        tobs = meta.get("target_obs") or {}
        gt_mat = str(meta.get("material", "")).lower().strip()
        has_t = isinstance(tobs, dict) and "x_cm" in tobs and "y_cm" in tobs

        y_props, y_dbg = yolo_be.propose(bgr)
        o_props, o_dbg = ow_be.propose(bgr, fast_only=False)
        _, f_dbg = ow_be.propose(bgr, fast_only=True)

        metrics["yolo"]["lat_ms"].append(y_dbg["latency_ms"])
        metrics["open_world"]["lat_ms"].append(o_dbg["timings_ms"]["total"])
        metrics["open_world"]["fast_lat_ms"].append(f_dbg["timings_ms"]["total"])
        if o_dbg["mat_mae_cm"] is not None:
            metrics["open_world"]["mat_mae"].append(o_dbg["mat_mae_cm"])
        metrics["open_world"]["sheet_fp"] += _sheet_fp_count(o_props, projector)
        giant_cnt = sum(1 for p in o_props if p.nadir_area_px > 20000)
        metrics["open_world"]["giant_bg_masks"] += giant_cnt

        if has_t:
            tx, ty = float(tobs["x_cm"]), float(tobs["y_cm"])
            y_ok, _, y_p = _match_target_proposals(y_props, projector, tx, ty)
            o_ok, _, o_p = _match_target_proposals(o_props, projector, tx, ty)
            for tag, is_ok in (("yolo", y_ok), ("open_world", o_ok)):
                metrics[tag]["all_tot"] += 1
                metrics[tag]["all_hit"] += int(is_ok)
                if is_heldout:
                    metrics[tag]["heldout_tot"] += 1
                    metrics[tag]["heldout_hit"] += int(is_ok)
                if gt_mat == "vinyl":
                    metrics[tag]["vinyl_tot"] += 1
                    metrics[tag]["vinyl_hit"] += int(is_ok)
        else:
            o_ok = None

        if ep.name.startswith("20261208_121035"):
            metrics["dim_warm_121035"] = {
                "episode": ep.name,
                "yolo_count": len(y_props),
                "ow_count": len(o_props),
                "ow_giant_bg_masks_gt20000": giant_cnt,
                "ow_cues": [p.cue_source for p in o_props],
                "target_hit": o_ok,
            }

        if "194852_plastic" in ep.name:
            y_objs = y_dbg["batch"].objects
            ow_objs, _ = ow_be.detect_objects(bgr, latent_classifier=lat_clf, fast_only=False)
            metrics["round7_lying_yakult"] = {
                "yolo": [(o.material, o.posture, o.height_cm, o.x_cm, o.y_cm) for o in y_objs],
                "open_world": [(o.material, o.posture, o.height_cm, o.x_cm, o.y_cm) for o in ow_objs],
            }

        for key_tag in ("20261208_121035", "20261208_164626", "190819_vinyl", "194852_plastic"):
            if key_tag in ep.name and key_tag not in visual_map:
                left = _draw_overlay(bgr, y_props, f"YOLO v10 ({ep.name[:15]})", (0, 200, 255))
                right = _draw_overlay(bgr, o_props, f"OpenWorld v2 ({len(o_props)} objs)", (80, 255, 80))
                visual_map[key_tag] = np.concatenate([left, right], axis=1)

    ordered_keys = ["20261208_121035", "20261208_164626", "190819_vinyl", "194852_plastic"]
    visual_pairs = [visual_map[k] for k in ordered_keys if k in visual_map]
    if visual_pairs:
        cv2.imwrite(str(OUT_DIR / "ab_visual_real_v2.jpg"), np.concatenate(visual_pairs, axis=0))

    # 3. Suite B: Test 2 Unseen OOD (other_11) 비교
    manifest = json.loads((DISTILL_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    ood_scenes = _composite_test2_ood_scenes(projector, ref_bank.median_nadir_bgr, manifest["rows"])
    ood_vis = []
    for sc in ood_scenes:
        fb = sc["frame_bgr"]
        y_props, _ = yolo_be.propose(fb)
        o_props, _ = ow_be.propose(fb, fast_only=False)
        f_props, _ = ow_be.propose(fb, fast_only=True)
        for item in sc["placed"]:
            tx, ty = item["x_cm"], item["y_cm"]
            y_ok, _, _ = _match_target_proposals(y_props, projector, tx, ty)
            o_ok, _, _ = _match_target_proposals(o_props, projector, tx, ty)
            f_ok, _, _ = _match_target_proposals(f_props, projector, tx, ty)
            metrics["test2_ood"]["total"] += 1
            metrics["test2_ood"]["yolo_hit"] += int(y_ok)
            metrics["test2_ood"]["ow_hit"] += int(o_ok)
            metrics["test2_ood"]["ow_fast_hit"] += int(f_ok)
            metrics["test2_ood"]["items"].append({**item, "yolo_ok": y_ok, "ow_ok": o_ok, "ow_fast_ok": f_ok})
        left = _draw_overlay(fb, y_props, f"YOLO v10 ({sc['scene_id']})", (0, 200, 255))
        right = _draw_overlay(fb, o_props, f"OpenWorld ({len(o_props)} objs)", (80, 255, 80))
        ood_vis.append(np.concatenate([left, right], axis=1))
    if ood_vis:
        cv2.imwrite(str(OUT_DIR / "ab_visual_test2_ood_v2.jpg"), np.concatenate(ood_vis, axis=0))

    _moge.close_surface_worker()

    summary = {
        "yolo_heldout_recall": f"{metrics['yolo']['heldout_hit']}/{metrics['yolo']['heldout_tot']}",
        "ow_heldout_recall": f"{metrics['open_world']['heldout_hit']}/{metrics['open_world']['heldout_tot']}",
        "yolo_all38_recall": f"{metrics['yolo']['all_hit']}/{metrics['yolo']['all_tot']}",
        "ow_all38_recall": f"{metrics['open_world']['all_hit']}/{metrics['open_world']['all_tot']}",
        "yolo_vinyl_recall": f"{metrics['yolo']['vinyl_hit']}/{metrics['yolo']['vinyl_tot']}",
        "ow_vinyl_recall": f"{metrics['open_world']['vinyl_hit']}/{metrics['open_world']['vinyl_tot']}",
        "ow_sheet_fp_total": metrics["open_world"]["sheet_fp"],
        "ow_giant_bg_masks_total": metrics["open_world"]["giant_bg_masks"],
        "dim_warm_121035": metrics["dim_warm_121035"],
        "ow_mat_mae_median_cm": round(statistics.median(metrics["open_world"]["mat_mae"]), 3) if metrics["open_world"]["mat_mae"] else None,
        "yolo_latency_median_ms": round(statistics.median(metrics["yolo"]["lat_ms"]), 1),
        "ow_full_latency_median_ms": round(statistics.median(metrics["open_world"]["lat_ms"]), 1),
        "ow_fast_latency_median_ms": round(statistics.median(metrics["open_world"]["fast_lat_ms"]), 1),
        "test2_ood_yolo_recall": f"{metrics['test2_ood']['yolo_hit']}/{metrics['test2_ood']['total']}",
        "test2_ood_ow_recall": f"{metrics['test2_ood']['ow_hit']}/{metrics['test2_ood']['total']}",
        "test2_ood_ow_fast_recall": f"{metrics['test2_ood']['ow_fast_hit']}/{metrics['test2_ood']['total']}",
        "round7_lying_yakult": metrics["round7_lying_yakult"],
    }
    (OUT_DIR / "ab_benchmark_results_v2.json").write_text(
        json.dumps({"summary": summary, "details": metrics}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# Option B Phase 2 (조명 불변) YOLO 대체 오픈월드 엔진 A/B 벤치마크 보고서\n",
        f"- **Held-out 실기 18에피소드 Target Recall**: YOLO v10 `{summary['yolo_heldout_recall']}` vs **OpenWorld v2 `{summary['ow_heldout_recall']}`**",
        f"- **전체 실기 38에피소드 Target Recall**: YOLO v10 `{summary['yolo_all38_recall']}` vs **OpenWorld v2 `{summary['ow_all38_recall']}`**",
        f"- **투명 비닐(`vinyl`) Recall**: YOLO v10 `{summary['yolo_vinyl_recall']}` vs **OpenWorld v2 `{summary['ow_vinyl_recall']}`**",
        f"- **Test 2 미학습 OOD(`other_11`) Recall**: YOLO v10 `{summary['test2_ood_yolo_recall']}` vs **OpenWorld v2(Full) `{summary['test2_ood_ow_recall']}`** / **OpenWorld v2(Fast-Only) `{summary['test2_ood_ow_fast_recall']}`**",
        f"- **조명 급변 `20261208_121035` 상태**: `{summary['dim_warm_121035']}` (거대 배경 FP 전체 `{summary['ow_giant_bg_masks_total']}`건)",
        f"- **빈 5×5cm 색종이 FP**: OpenWorld v2 `{summary['ow_sheet_fp_total']}`건 (`mat_mae` 중앙값 `{summary['ow_mat_mae_median_cm']} cm`)",
        f"- **M4 Pro MPS 중앙 지연**: YOLO v10 `{summary['yolo_latency_median_ms']} ms` vs OpenWorld v2(Full) `{summary['ow_full_latency_median_ms']} ms` vs OpenWorld v2(Fast-Only) `{summary['ow_fast_latency_median_ms']} ms`",
        f"- **Round 7 누운 야쿠르트 판정**: `{summary['round7_lying_yakult']}`",
    ]
    (OUT_DIR / "ab_benchmark_report_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

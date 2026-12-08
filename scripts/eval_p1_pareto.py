"""Carbon v2 P1 6-Gate 오프라인 Pareto 평가기 (M4 Pro MPS, HF_HUB_OFFLINE=1, Pi/로봇팔 비접속)."""

from __future__ import annotations

import json
import os
import pickle
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "YOLO_OFFLINE"):
    os.environ[_k] = "1"

import cv2
import numpy as np

from dofbot_hybrid.config import PACKAGE_ROOT
from dofbot_hybrid.latent_classifier import LatentMaterialPostureClassifier, _compute_auroc_fpr95
from dofbot_hybrid.live_detector import LiveRibbonDetector

DISTILL_DIR = PACKAGE_ROOT / "experiments" / "20261208_latent_distill"
RAW_DIR = PACKAGE_ROOT / "datasets" / "real_raw"


def _rot8_variants(crop: np.ndarray) -> List[np.ndarray]:
    out = []
    for flip in (False, True):
        base = cv2.flip(crop, 1) if flip else crop
        for k in range(4):
            out.append(np.ascontiguousarray(np.rot90(base, k)))
    return out


def evaluate_model_dir(name: str, model_dir: Path, rows: List[Dict[str, Any]], ep_dirs: List[Path], *, gate_mode: str = "mahalanobis", mask_crop: bool = False) -> Dict[str, Any]:
    clf = LatentMaterialPostureClassifier(model_dir, ood_gate_mode=gate_mode)
    warm_ms = clf.warmup()

    # Gate 1: M4 Pro MPS latency
    sample_crop = cv2.imread(str(DISTILL_DIR / rows[0]["crop_path"]))
    lats = [clf.classify(sample_crop).latency_ms for _ in range(30)]
    lat_med = round(statistics.median(lats), 2)

    def eval_subset(sub_rows: List[Dict[str, Any]], *, rot8: bool = False) -> Dict[str, Any]:
        mat_ok = 0
        pos_ok = 0
        pos_tot = 0
        ood_true = 0
        bg_fp = 0
        n = 0
        maha_scores: List[float] = []
        energy_scores: List[float] = []
        for r in sub_rows:
            c = cv2.imread(str(DISTILL_DIR / r["crop_path"]))
            variants = _rot8_variants(c) if rot8 else [c]
            for v in variants:
                res = clf.classify(v)
                n += 1
                mat_ok += int(res.material == r["material"])
                if r.get("posture"):
                    pos_tot += 1
                    pos_ok += int(res.posture == r["posture"])
                ood_true += int(res.is_ood)
                bg_fp += int(res.is_bg_fp)
                maha_scores.append(res.mahalanobis)
                energy_scores.append(res.energy_target)
        return {
            "n": n,
            "mat_acc": round(mat_ok / max(1, n), 4),
            "pos_acc": round(pos_ok / max(1, pos_tot), 4) if pos_tot else None,
            "ood_rate": round(ood_true / max(1, n), 4),
            "bg_fp_rate": round(bg_fp / max(1, n), 4),
            "maha": maha_scores,
            "energy": energy_scores,
        }

    r33 = eval_subset([r for r in rows if r.get("in_real_33")], rot8=False)
    r33_r8 = eval_subset([r for r in rows if r.get("in_real_33")], rot8=True)
    lcs78 = eval_subset([r for r in rows if r.get("in_replay_lying_cup_side_78")], rot8=False)
    n9 = eval_subset([r for r in rows if r.get("in_nine_9")], rot8=False)
    sfp = eval_subset([r for r in rows if r.get("subtype") == "other_bg_fp"], rot8=False)
    sfp_r8 = eval_subset([r for r in rows if r.get("subtype") == "other_bg_fp"], rot8=True)
    o11_paper = eval_subset([r for r in rows if r.get("in_other_11") and r["material"] != "other"], rot8=True)
    o11_tools = eval_subset([r for r in rows if r.get("in_other_11") and r["material"] == "other"], rot8=True)

    id_maha = np.asarray(r33_r8["maha"], dtype=np.float32)
    tools_maha = np.asarray(o11_tools["maha"], dtype=np.float32)
    id_en = np.asarray(r33_r8["energy"], dtype=np.float32)
    tools_en = np.asarray(o11_tools["energy"], dtype=np.float32)
    maha_r8_roc = _compute_auroc_fpr95(id_maha, tools_maha)
    energy_r8_roc = _compute_auroc_fpr95(id_en, tools_en)

    # Gate 5: Real episodes (including Round 7 lying yakult & r=9.3cm vinyl)
    det = LiveRibbonDetector(latent_classifier=clf, latent_mode="assist")
    ep_agree = 0
    ep_crops = 0
    ep_target_ok = 0
    ep_target_tot = 0
    ep_target_present = 0
    r7_lying_fixed = None
    r93_vinyl_ood = None
    for ep in ep_dirs:
        meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
        with open(ep / "frames.pkl", "rb") as f:
            frames = pickle.load(f)
        if not frames:
            continue
        raw = frames[0].get("top_jpeg") if isinstance(frames[0], dict) else getattr(frames[0], "top_jpeg", None)
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
        if bgr is None:
            continue
        batch = det.detect_frame(bgr, use_state_judge=False, mask_latent_crop=mask_crop)
        for o in batch.objects:
            lr = batch.latent_results.get(o.track_id)
            if lr is None:
                continue
            ep_crops += 1
            ep_agree += int(lr.material == o.material)
            if "194852_plastic" in ep.name and o.material == "plastic" and o.x_cm < -10.0:
                r7_lying_fixed = {"posture": o.posture, "height_cm": o.height_cm, "latent_pos": lr.posture, "latent_ood": lr.is_ood}
            if "190819_vinyl" in ep.name and o.track_id == 3:
                r93_vinyl_ood = {"material": lr.material, "is_ood": lr.is_ood, "ood_reason": lr.ood_reason}
        tobs = meta.get("target_obs") or {}
        if isinstance(tobs, dict) and "x_cm" in tobs:
            ep_target_present += 1
            if batch.objects:
                tx, ty = float(tobs["x_cm"]), float(tobs["y_cm"])
                near = min(batch.objects, key=lambda o: (o.x_cm - tx) ** 2 + (o.y_cm - ty) ** 2)
                if (near.x_cm - tx) ** 2 + (near.y_cm - ty) ** 2 <= 9.0:
                    ep_target_tot += 1
                    ep_target_ok += int(near.material == meta.get("material"))

    for d in (r33, r33_r8, lcs78, n9, sfp, sfp_r8, o11_paper, o11_tools):
        d.pop("maha", None)
        d.pop("energy", None)

    return {
        "name": name,
        "backbone": clf.backbone_name,
        "tuning_mode": clf.tuning_mode,
        "gate_mode": gate_mode,
        "mask_crop": mask_crop,
        "warmup_ms": warm_ms,
        "latency_median_ms": lat_med,
        "real_33": r33,
        "real_33_rot8": r33_r8,
        "lying_cup_side_78": lcs78,
        "nine_9": n9,
        "sheet_fp_267": sfp,
        "sheet_fp_267_rot8": sfp_r8,
        "other11_paper_rot8": o11_paper,
        "other11_tools_rot8": o11_tools,
        "rot8_maha_vs_tools": maha_r8_roc,
        "rot8_energy_vs_tools": energy_r8_roc,
        "episodes": {
            "count": len(ep_dirs),
            "crops": ep_crops,
            "yolo_agree": f"{ep_agree}/{ep_crops}",
            "target_acc_detected": f"{ep_target_ok}/{ep_target_tot}",
            "target_acc_all_present": f"{ep_target_ok}/{ep_target_present}",
            "round7_lying_yakult": r7_lying_fixed,
            "r93_vinyl3": r93_vinyl_ood,
        },
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-dir", type=Path, default=PACKAGE_ROOT / "experiments" / "20261208_colab_a100" / "outputs_v2")
    args = ap.parse_args()

    manifest = json.loads((DISTILL_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    rows = manifest["rows"]
    ep_dirs = sorted(p for p in RAW_DIR.glob("20261208_1*") if not p.name.startswith("._") and (p / "frames.pkl").is_file())

    results: List[Dict[str, Any]] = []
    # Baseline v1 frozen
    results.append(evaluate_model_dir("baseline_vits14_frozen_energy", PACKAGE_ROOT / "models" / "latent_distill", rows, ep_dirs, gate_mode="energy", mask_crop=False))

    runs_root = args.outputs_dir / "runs"
    if runs_root.is_dir():
        for rdir in sorted(p for p in runs_root.iterdir() if p.is_dir() and (p / "head.pt").is_file()):
            for gm in ("softmax_maha",):
                results.append(evaluate_model_dir(f"{rdir.name}__{gm}", rdir, rows, ep_dirs, gate_mode=gm, mask_crop=False))

    out_json = args.outputs_dir / "p1_pareto_summary.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Carbon v2 P1 오프라인 6-Gate Pareto 평가 결과\n"]
    for r in results:
        lines.append(
            f"- **{r['name']}**: lat=`{r['latency_median_ms']}ms` | "
            f"real33=`{r['real_33']['mat_acc']}` | lcs78=`{r['lying_cup_side_78']['pos_acc']}` | "
            f"sheet_fp_r8_ood=`{r['sheet_fp_267_rot8']['ood_rate']}` | "
            f"r33_r8_ood=`{r['real_33_rot8']['ood_rate']}` | "
            f"tools_r8_block=`{r['other11_tools_rot8']['ood_rate']}` | "
            f"maha_r8_auroc=`{r['rot8_maha_vs_tools']['auroc']}` (FPR95=`{r['rot8_maha_vs_tools']['fpr95']}`) | "
            f"r7=`{r['episodes']['round7_lying_yakult']}` | r93=`{r['episodes']['r93_vinyl3']}`"
        )
    out_md = args.outputs_dir / "p0_p1_eval_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

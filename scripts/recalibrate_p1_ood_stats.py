"""최종 배포 모델(`head.pt` + `ft_delta.pt`) 특징 기반 완전 이차형식 Mahalanobis + Softmax OOD 통계 독립(5-fold GroupKFold OOF) 재보정."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "YOLO_OFFLINE"):
    os.environ[_k] = "1"

import cv2
import numpy as np
import torch

from dofbot_hybrid.config import PACKAGE_ROOT
from dofbot_hybrid.latent_classifier import (
    MAT_TO_IDX,
    TARGET_MATERIALS,
    LatentMaterialPostureClassifier,
    _compute_auroc_fpr95,
    _energy_from_logits,
    _evaluate_classification_decisions,
    _fit_ood_stats,
    _knn_similarity,
    _mahalanobis_scores,
    letterbox_256,
    preprocess_crop_bgr,
)

DISTILL_DIR = PACKAGE_ROOT / "experiments" / "20261208_latent_distill"


def _rot8_variants(crop: np.ndarray) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for flip in (False, True):
        base = cv2.flip(crop, 1) if flip else crop
        for k in range(4):
            out.append(np.ascontiguousarray(np.rot90(base, k)))
    return out


def _extract_batch(clf: LatentMaterialPostureClassifier, imgs: List[np.ndarray], batch_size: int = 32) -> Dict[str, np.ndarray]:
    prep_mode = str(getattr(clf, "preprocess_mode", "raw"))
    tensors: List[torch.Tensor] = []
    for img in imgs:
        c = preprocess_crop_bgr(img, pad_val=clf.pad_val, apply_gray_world=("wb" in prep_mode)) if "wb" in prep_mode else img
        lb = letterbox_256(c, size=clf.input_size, pad_val=clf.pad_val)
        rgb = np.ascontiguousarray(lb[:, :, ::-1])
        tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float().mul_(1.0 / 255.0))
    xs = torch.stack(tensors, dim=0)

    lms: List[np.ndarray] = []
    zns: List[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(xs), batch_size):
            xb = xs[start : start + batch_size].to(clf.device)
            feat = clf.backbone(xb)
            lm, _, zn = clf.head(feat)
            if clf.device.type == "mps":
                torch.mps.synchronize()
            lms.append(lm.float().cpu().numpy())
            zns.append(zn.float().cpu().numpy())
    logits_mat = np.concatenate(lms, axis=0)
    Z_raw = np.concatenate(zns, axis=0)
    Z_64 = Z_raw.astype(np.float64)
    Z_n = (Z_64 / np.maximum(np.linalg.norm(Z_64, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    probs = torch.softmax(torch.from_numpy(logits_mat), dim=-1).numpy()
    energy = _energy_from_logits(logits_mat)
    sm_max_target = probs[:, :3].max(axis=1).astype(np.float32)
    return {
        "logits_mat": logits_mat,
        "probs_mat": probs,
        "Z_n": Z_n,
        "energy_target": energy,
        "softmax_max_target": sm_max_target,
    }


def recalibrate_run(run_dir: Path, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    stats_path = run_dir / "ood_stats.npz"
    backup_path = run_dir / "ood_stats.pre_recal.npz"
    if stats_path.is_file() and not backup_path.is_file():
        shutil.copy2(stats_path, backup_path)

    clf = LatentMaterialPostureClassifier(run_dir)
    clf.warmup()

    # 1. Domain ID (in_other_11 / in_nine_9 제외) vs Sheet FP vs Other 11 (rot8 포함)
    id_rows = [
        r for r in rows
        if r.get("material") in TARGET_MATERIALS and not r.get("in_other_11") and not r.get("in_nine_9")
    ]
    r33_rows = [r for r in rows if r.get("in_real_33") and r.get("material") in TARGET_MATERIALS]
    sfp_rows = [r for r in rows if r.get("subtype") == "other_bg_fp"]
    o11_paper_rows = [r for r in rows if r.get("in_other_11") and r.get("material") != "other"]
    o11_tools_rows = [r for r in rows if r.get("in_other_11") and r.get("material") == "other"]

    def _load(rs: List[Dict[str, Any]], rot8: bool = False) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for r in rs:
            c = cv2.imread(str(DISTILL_DIR / r["crop_path"]))
            if c is None:
                raise FileNotFoundError(DISTILL_DIR / r["crop_path"])
            out.extend(_rot8_variants(c) if rot8 else [c])
        return out

    id_res = _extract_batch(clf, _load(id_rows, rot8=False))
    r33_r8_res = _extract_batch(clf, _load(r33_rows, rot8=True))
    sfp_res = _extract_batch(clf, _load(sfp_rows, rot8=False))
    sfp_r8_res = _extract_batch(clf, _load(sfp_rows, rot8=True))
    o11_p_r8_res = _extract_batch(clf, _load(o11_paper_rows, rot8=True))
    o11_t_r8_res = _extract_batch(clf, _load(o11_tools_rows, rot8=True))

    y_id = np.array([MAT_TO_IDX[str(r["material"])] for r in id_rows], dtype=np.int64)
    groups = np.array([str(r.get("object_group") or r.get("episode") or r["sample_id"]) for r in id_rows])

    # 2. 독립 5-fold GroupKFold OOF Mahalanobis & kNN 점수 계산 (적합-평가 표본 완전 분리)
    uniq_groups = sorted(set(groups.tolist()))
    n_splits = min(5, max(2, len(uniq_groups)))
    group_to_fold = {g: i % n_splits for i, g in enumerate(uniq_groups)}
    fold_ids = np.array([group_to_fold[g] for g in groups], dtype=np.int64)
    oof_maha = np.empty(len(id_rows), dtype=np.float32)
    oof_knn = np.empty(len(id_rows), dtype=np.float32)
    for f in range(n_splits):
        va_mask = fold_ids == f
        tr_idx = np.where(~va_mask)[0]
        va_idx = np.where(va_mask)[0]
        st_fold = _fit_ood_stats(id_res["Z_n"][tr_idx], y_id[tr_idx])
        oof_maha[va_idx] = _mahalanobis_scores(id_res["Z_n"][va_idx], st_fold["means"], st_fold["inv_cov"])
        oof_knn[va_idx] = _knn_similarity(id_res["Z_n"][va_idx], st_fold["id_latents_norm"], k=1)

    thr95_maha = float(np.quantile(oof_maha, 0.05))
    thr95_sm = float(np.quantile(id_res["softmax_max_target"], 0.05))
    thr95_en = float(np.quantile(id_res["energy_target"], 0.05))
    thr95_knn = float(np.quantile(oof_knn, 0.05))

    # 3. 전체 Domain ID 기준 최종 배포 통계 적합 + rot8 기준 여유 보정
    full_stats = _fit_ood_stats(id_res["Z_n"], y_id)
    r33_r8_maha = _mahalanobis_scores(r33_r8_res["Z_n"], full_stats["means"], full_stats["inv_cov"])
    sfp_maha = _mahalanobis_scores(sfp_res["Z_n"], full_stats["means"], full_stats["inv_cov"])
    sfp_r8_maha = _mahalanobis_scores(sfp_r8_res["Z_n"], full_stats["means"], full_stats["inv_cov"])
    o11_p_r8_maha = _mahalanobis_scores(o11_p_r8_res["Z_n"], full_stats["means"], full_stats["inv_cov"])
    o11_t_r8_maha = _mahalanobis_scores(o11_t_r8_res["Z_n"], full_stats["means"], full_stats["inv_cov"])

    thr95_maha_rot8 = float(np.quantile(r33_r8_maha, 0.05))
    thr98_maha_rot8 = float(np.quantile(r33_r8_maha, 0.02))

    # 기존 ood_stats.npz 업데이트 (완전 이차형식 기반 inv_cov + OOF thr95)
    np.savez_compressed(
        stats_path,
        id_latents_norm=full_stats["id_latents_norm"].astype(np.float32),
        prototypes=full_stats["prototypes"].astype(np.float32),
        means=full_stats["means"].astype(np.float32),
        inv_cov=full_stats["inv_cov"].astype(np.float32),
        thr95_energy=np.float32(thr95_en),
        thr95_energy_target=np.float32(thr95_en),
        thr95_knn=np.float32(thr95_knn),
        thr95_maha=np.float32(thr95_maha),
        thr95_mahalanobis=np.float32(thr95_maha),
        thr95_softmax_target=np.float32(thr95_sm),
        thr95_softmax_max_target=np.float32(thr95_sm),
        thr95_maha_rot8=np.float32(thr95_maha_rot8),
        thr98_maha_rot8=np.float32(thr98_maha_rot8),
        knn_k=np.int64(1),
    )

    # 독립 OOF ID vs rot8 tools / sheet_fp 지표 산출 + 결합 softmax_maha 게이트 성능 검증
    roc_oof_vs_tools = _compute_auroc_fpr95(oof_maha, o11_t_r8_maha)
    roc_oof_vs_sheet = _compute_auroc_fpr95(oof_maha, sfp_maha)
    roc_sm_vs_sheet = _compute_auroc_fpr95(id_res["softmax_max_target"], sfp_res["softmax_max_target"])

    def _gate_rate(probs: np.ndarray, en: np.ndarray, maha: np.ndarray, gm: str) -> Dict[str, float]:
        ood, bg = _evaluate_classification_decisions(
            probs, en, thr95_en, thr95_en,
            mahalanobis=maha,
            ood_maha_threshold=thr95_maha,
            softmax_target_threshold=thr95_sm,
            ood_gate_mode=gm,
        )
        return {"ood_rate": round(float(ood.mean()), 4), "bg_fp_rate": round(float(bg.mean()), 4)}

    return {
        "run": run_dir.name,
        "backbone": clf.backbone_name,
        "tuning_mode": clf.tuning_mode,
        "n_domain_id": len(id_rows),
        "thr95_maha_oof": round(thr95_maha, 5),
        "thr95_softmax_target_oof": round(thr95_sm, 5),
        "thr95_energy": round(thr95_en, 5),
        "thr95_maha_rot8": round(thr95_maha_rot8, 5),
        "oof_maha_vs_tools_rot8": roc_oof_vs_tools,
        "oof_maha_vs_sheet_fp": roc_oof_vs_sheet,
        "softmax_vs_sheet_fp": roc_sm_vs_sheet,
        "gate_mahalanobis": {
            "id_oof_ood": round(float((oof_maha < thr95_maha).mean()), 4),
            "r33_rot8": _gate_rate(r33_r8_res["probs_mat"], r33_r8_res["energy_target"], r33_r8_maha, "mahalanobis"),
            "sheet_fp_rot8": _gate_rate(sfp_r8_res["probs_mat"], sfp_r8_res["energy_target"], sfp_r8_maha, "mahalanobis"),
            "tools_rot8": _gate_rate(o11_t_r8_res["probs_mat"], o11_t_r8_res["energy_target"], o11_t_r8_maha, "mahalanobis"),
            "paper_rot8": _gate_rate(o11_p_r8_res["probs_mat"], o11_p_r8_res["energy_target"], o11_p_r8_maha, "mahalanobis"),
        },
        "gate_softmax_maha": {
            "id_oof_ood": round(float(((oof_maha < thr95_maha) | (id_res["softmax_max_target"] < thr95_sm)).mean()), 4),
            "r33_rot8": _gate_rate(r33_r8_res["probs_mat"], r33_r8_res["energy_target"], r33_r8_maha, "softmax_maha"),
            "sheet_fp_rot8": _gate_rate(sfp_r8_res["probs_mat"], sfp_r8_res["energy_target"], sfp_r8_maha, "softmax_maha"),
            "tools_rot8": _gate_rate(o11_t_r8_res["probs_mat"], o11_t_r8_res["energy_target"], o11_t_r8_maha, "softmax_maha"),
            "paper_rot8": _gate_rate(o11_p_r8_res["probs_mat"], o11_p_r8_res["energy_target"], o11_p_r8_maha, "softmax_maha"),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--outputs-dir",
        type=Path,
        default=PACKAGE_ROOT / "experiments" / "20261208_colab_a100" / "outputs_v2",
    )
    args = ap.parse_args()

    manifest = json.loads((DISTILL_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    rows = manifest["rows"]
    runs_root = args.outputs_dir / "runs"
    results: List[Dict[str, Any]] = []
    for rdir in sorted(p for p in runs_root.iterdir() if p.is_dir() and (p / "head.pt").is_file()):
        res = recalibrate_run(rdir, rows)
        results.append(res)
        print(
            f"[{res['run']}] thr95_maha={res['thr95_maha_oof']:.2f}, thr95_sm={res['thr95_softmax_target_oof']:.3f} | "
            f"OOF maha_vs_tools AUROC={res['oof_maha_vs_tools_rot8']['auroc']} FPR95={res['oof_maha_vs_tools_rot8']['fpr95']} | "
            f"softmax_maha(r33_r8_ood={res['gate_softmax_maha']['r33_rot8']['ood_rate']}, "
            f"sheet_ood={res['gate_softmax_maha']['sheet_fp_rot8']['ood_rate']}, "
            f"tools_blk={res['gate_softmax_maha']['tools_rot8']['ood_rate']}, "
            f"paper_ood={res['gate_softmax_maha']['paper_rot8']['ood_rate']})"
        )

    out_path = args.outputs_dir / "recalibration_summary.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()

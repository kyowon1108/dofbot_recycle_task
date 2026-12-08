"""저장된 실기 Round 1~5 에피소드(원본 top_jpeg 프레임 27개) 대상 튜닝 모델 검출·분류 오프라인 평가.

비교 대상:
  1) YOLO v10 단독 (detector baseline)
  2) YOLO v10 + dinov2_vits14__frozen (`models/latent_distill/`, shadow vs assist 모드, energy_thr=1.47321)
  3) (로컬 캐시 존재 시) siglip_base_224__last2_ft (`experiments/20261208_colab_a100/outputs/best_head.pt`)

로봇 팔·Pi 서버를 전혀 호출하지 않는 읽기 전용 오프라인 검증이다.
실행:
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Volumes/KAPR/Dofbot_LKW/src \
    /Users/kapr/Projects/University/dofbot/.venv/bin/python /Volumes/KAPR/Dofbot_LKW/scripts/eval_tuned_models_on_rounds.py
"""

from __future__ import annotations

import json
import os
import pickle
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dofbot_hybrid.config import PACKAGE_ROOT, load_json_config
from dofbot_hybrid.latent_classifier import (
    MATERIALS,
    MultiTaskStudentMLP,
    POSTURES,
    build_latent_classifier,
    latent_detector_kwargs,
    letterbox_256,
)
from dofbot_hybrid.live_detector import LiveRibbonDetector


def _load_target_xy_mat(ep_dir: Path) -> Tuple[str, Optional[Tuple[float, float]]]:
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    mat = str(meta.get("material", "")).lower().strip()
    tobs = meta.get("target_obs") or {}
    if isinstance(tobs, dict) and "x_cm" in tobs and "y_cm" in tobs:
        return mat, (float(tobs["x_cm"]), float(tobs["y_cm"]))
    return mat, None


def _decode_first_top_bgr(ep_dir: Path) -> Optional[np.ndarray]:
    pkl_path = ep_dir / "frames.pkl"
    if not pkl_path.is_file():
        return None
    with open(pkl_path, "rb") as f:
        frames = pickle.load(f)
    if not frames:
        return None
    raw = frames[0].get("top_jpeg") if isinstance(frames[0], dict) else getattr(frames[0], "top_jpeg", None)
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _try_load_siglip_last2(out_dir: Path, device: torch.device) -> Tuple[Optional[Any], str]:
    """Colab A100에서 학습한 siglip_base_224__last2_ft 로드(캐시 미보유 시 안전 폴백)."""
    head_pt = out_dir / "best_head.pt"
    delta_pt = out_dir / "best_ft_delta.pt"
    if not head_pt.is_file() or not delta_pt.is_file():
        return None, "missing_checkpoint_files"
    os.environ["HF_HUB_OFFLINE"] = "1"
    # timm HuggingFace Hub 캐시 사전 확인(실제 가중치 파일까지 있을 때만 오프라인 로드)
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    siglip_weights = list(hub_dir.glob("*siglip*224*/snapshots/*/model.safetensors")) if hub_dir.is_dir() else []
    if not siglip_weights:
        return None, "offline_cache_unavailable: timm vit_base_patch16_siglip_224 model.safetensors not cached locally"
    try:
        import timm

        ckpt = torch.load(head_pt, map_location="cpu", weights_only=False)
        if ckpt.get("backbone") != "siglip_base_224":
            return None, f"unexpected_backbone:{ckpt.get('backbone')}"
        m = timm.create_model("vit_base_patch16_siglip_224", pretrained=True, num_classes=0)
        delta = torch.load(delta_pt, map_location="cpu", weights_only=False)
        clean_delta = {
            (k[len("model.") :] if k.startswith("model.") else k): v
            for k, v in delta.items()
        }
        m.load_state_dict(clean_delta, strict=False)
        m.to(device).eval()

        head = MultiTaskStudentMLP(
            in_dim=int(ckpt.get("in_dim", 1536)),
            hidden_dim=int(ckpt.get("hidden_dim", 256)),
        )
        head.load_state_dict(ckpt["head_state_dict"], strict=True)
        head.to(device).eval()
        return (m, head, ckpt), "loaded_offline"
    except Exception as exc:
        return None, f"offline_cache_unavailable: {type(exc).__name__}: {str(exc)[:140]}"


def _infer_siglip(
    bundle: Tuple[Any, Any, Dict[str, Any]],
    crop_bgr: np.ndarray,
    device: torch.device,
) -> Tuple[str, str, float]:
    vit, head, ckpt = bundle
    img_sz = int(ckpt.get("input_size", 256))
    pad_val = int(ckpt.get("pad_val", 114))
    lb = letterbox_256(crop_bgr, size=img_sz, pad_val=pad_val)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    ten = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    if ten.shape[-1] != 224:
        ten = F.interpolate(ten, size=(224, 224), mode="bilinear", align_corners=False)
    ten = (ten - 0.5) / 0.5
    with torch.inference_mode():
        toks = vit.forward_features(ten)
        cls_or_pool = toks[:, 0, :]
        mean_tok = toks[:, 1:, :].mean(dim=1) if toks.shape[1] > 1 else cls_or_pool
        feat = torch.cat([cls_or_pool, mean_tok], dim=1)
        m_log, p_log, _ = head(feat)
        mat_idx = int(m_log.argmax(dim=-1).item())
        pos_idx = int(p_log.argmax(dim=-1).item())
        energy = float(torch.logsumexp(m_log[0, :3], dim=-1).item())
    return MATERIALS[mat_idx], POSTURES[pos_idx], energy


def main() -> int:
    vision_cfg = load_json_config("vision.json")
    raw_root = PACKAGE_ROOT / "datasets" / "real_raw"
    ep_dirs = sorted(
        p for p in raw_root.glob("20261208_1*") if not p.name.startswith("._") and (p / "frames.pkl").is_file()
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    clf_shadow = build_latent_classifier(vision_cfg, mode="shadow")
    clf_assist = build_latent_classifier(vision_cfg, mode="assist")
    if clf_shadow is None or clf_assist is None:
        raise RuntimeError("models/latent_distill 분류기를 로드할 수 없습니다.")
    clf_shadow.warmup()
    clf_assist.warmup()

    det_shadow = LiveRibbonDetector(**latent_detector_kwargs(LiveRibbonDetector, clf_shadow, "shadow"))
    det_assist = LiveRibbonDetector(**latent_detector_kwargs(LiveRibbonDetector, clf_assist, "assist"))

    siglip_bundle, siglip_status = _try_load_siglip_last2(
        PACKAGE_ROOT / "experiments" / "20261208_colab_a100" / "outputs", device
    )

    all_crops = 0
    yolo_agree_latent = 0
    latent_ood_cnt = 0
    latent_bg_fp_cnt = 0
    assist_changed_frames = 0
    target_gt_total = 0
    yolo_target_correct = 0
    latent_target_correct = 0
    siglip_target_correct = 0
    siglip_agree_yolo = 0
    latencies_ms: List[float] = []
    ood_examples: List[Dict[str, Any]] = []
    assist_diffs: List[str] = []
    mat_confusion = Counter()

    for ep in ep_dirs:
        frame = _decode_first_top_bgr(ep)
        if frame is None:
            continue
        gt_mat, gt_xy = _load_target_xy_mat(ep)
        det_shadow.reset_posture_history()
        b_sh = det_shadow.detect_frame(frame, occupied_sheets=set())
        det_assist.reset_posture_history()
        b_as = det_assist.detect_frame(frame, occupied_sheets=set())

        if len(b_as.objects) != len(b_sh.objects) or [
            (o.material, o.posture) for o in b_as.objects
        ] != [(o.material, o.posture) for o in b_sh.objects]:
            assist_changed_frames += 1
            assist_diffs.append(
                f"{ep.name}: shadow={[(o.material, o.posture) for o in b_sh.objects]} -> assist={[(o.material, o.posture) for o in b_as.objects]}"
            )

        # Match target object nearest gt_xy if available
        matched_tid: Optional[int] = None
        if gt_xy is not None and b_sh.objects:
            best = min(
                b_sh.objects,
                key=lambda o: ((o.x_cm - gt_xy[0]) ** 2 + (o.y_cm - gt_xy[1]) ** 2),
            )
            if ((best.x_cm - gt_xy[0]) ** 2 + (best.y_cm - gt_xy[1]) ** 2) <= 9.0:
                matched_tid = best.track_id

        for obj in b_sh.objects:
            lr = b_sh.latent_results.get(obj.track_id)
            crop = b_sh.crops_bgr.get(obj.track_id)
            if lr is None:
                continue
            all_crops += 1
            latencies_ms.append(float(lr.latency_ms))
            if lr.material == obj.material:
                yolo_agree_latent += 1
            mat_confusion[(obj.material, lr.material)] += 1
            if lr.is_ood:
                latent_ood_cnt += 1
                ood_examples.append(
                    {
                        "ep": ep.name,
                        "tid": obj.track_id,
                        "yolo_mat": obj.material,
                        "yolo_conf": round(float(obj.confidence), 3),
                        "xy_cm": [obj.x_cm, obj.y_cm],
                        "latent_mat": lr.material,
                        "latent_posture": lr.posture,
                        "energy_target": round(float(lr.energy_target), 3),
                        "knn_sim": round(float(lr.knn_sim), 3),
                        "reason": lr.ood_reason,
                    }
                )
            if lr.is_bg_fp:
                latent_bg_fp_cnt += 1

            sig_mat = None
            if siglip_bundle is not None and crop is not None:
                sig_mat, _sig_pos, _sig_e = _infer_siglip(siglip_bundle, crop, device)
                if sig_mat == obj.material:
                    siglip_agree_yolo += 1

            if obj.track_id == matched_tid and gt_mat in ("paper", "vinyl", "plastic"):
                target_gt_total += 1
                if obj.material == gt_mat:
                    yolo_target_correct += 1
                if lr.material == gt_mat and not lr.is_ood:
                    latent_target_correct += 1
                if sig_mat is not None and sig_mat == gt_mat:
                    siglip_target_correct += 1

    out_md = PACKAGE_ROOT / "experiments" / "20261208_postfix_run" / "tuned_model_eval_20261208.md"
    out_json = PACKAGE_ROOT / "experiments" / "20261208_postfix_run" / "tuned_model_eval_20261208.json"
    summary = {
        "episodes_evaluated": len(ep_dirs),
        "total_crops": all_crops,
        "yolo_vs_dinov2_agree": f"{yolo_agree_latent}/{all_crops}",
        "yolo_vs_dinov2_agree_pct": round(100.0 * yolo_agree_latent / max(1, all_crops), 1),
        "latent_ood_flagged": latent_ood_cnt,
        "latent_bg_fp_flagged": latent_bg_fp_cnt,
        "assist_changed_frames": assist_changed_frames,
        "target_gt_total": target_gt_total,
        "yolo_target_acc": f"{yolo_target_correct}/{target_gt_total}",
        "dinov2_id_target_acc": f"{latent_target_correct}/{target_gt_total}",
        "siglip_status": siglip_status,
        "siglip_target_acc": f"{siglip_target_correct}/{target_gt_total}" if siglip_bundle else "N/A",
        "siglip_agree_yolo": f"{siglip_agree_yolo}/{all_crops}" if siglip_bundle else "N/A",
        "latency_median_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else None,
        "ood_examples": ood_examples[:15],
        "assist_diffs": assist_diffs[:10],
        "confusion": {f"{k[0]}->{k[1]}": v for k, v in sorted(mat_confusion.items())},
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 튜닝 모델 실기 프레임 오프라인 검출·분류 검증 (2026-12-08)",
        "",
        f"- **평가 대상**: `datasets/real_raw/20261208_1*` 실기 에피소드 **{len(ep_dirs)}건**의 초기 정지 프레임 (`top_jpeg`, 총 검출 크롭 **{all_crops}개**)",
        f"- **배포 잠재 모델**: `models/latent_distill` (`dinov2_vits14__frozen`, `ood_energy_threshold={clf_shadow.ood_energy_threshold:.5f}`, median latency **{summary['latency_median_ms']} ms/crop**)",
        f"- **Colab 최고 OOD 모델 (`siglip_base_224__last2_ft`)**: `{siglip_status}`",
        "",
        "### 정량 요약",
        "",
        "| 모델 / 정책 | 목표 물체 일치율 | 전체 크롭 YOLO 일치율 | OOD/BG-FP 플래그 |",
        "|---|---|---|---|",
        f"| YOLO v10 (baseline) | {yolo_target_correct}/{target_gt_total} | 기준 | - |",
        f"| YOLO + dinov2_vits14 (`shadow`, non-OOD) | {latent_target_correct}/{target_gt_total} | {yolo_agree_latent}/{all_crops} ({summary['yolo_vs_dinov2_agree_pct']}%) | OOD {latent_ood_cnt} / BG-FP {latent_bg_fp_cnt} |",
        f"| YOLO + dinov2_vits14 (`assist`) | 프레임 변경 {assist_changed_frames}/{len(ep_dirs)}건 | - | - |",
        f"| siglip_base_224 (`last2_ft`) | {summary['siglip_target_acc']} | {summary['siglip_agree_yolo']} | - |",
        "",
        "### YOLO → DINOv2 혼동/일치 분포",
    ]
    for (ym, lm), cnt in sorted(mat_confusion.items()):
        lines.append(f"- `{ym}` → `{lm}`: **{cnt}건**")
    if ood_examples:
        lines.append("")
        lines.append("### DINOv2 OOD 플래그 상세 사례")
        for ex in ood_examples[:10]:
            lines.append(
                f"- `{ex['ep']}` #{ex['tid']} YOLO=`{ex['yolo_mat']}`({ex['yolo_conf']}) @ ({ex['xy_cm'][0]},{ex['xy_cm'][1]}) "
                f"→ latent=`{ex['latent_mat']}/{ex['latent_posture']}` E={ex['energy_target']} ({ex['reason']})"
            )
    if assist_diffs:
        lines.append("")
        lines.append("### Assist 모드 변경 내역")
        for d in assist_diffs[:10]:
            lines.append(f"- {d}")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

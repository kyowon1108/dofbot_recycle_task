"""Colab A100 / 로컬 스모크용 DINOv2 16x16 밀집 패치 멀티태스크 헤드 학습 스크립트.

사용 예:
  - 오프라인 스모크 검증:
      PYTHONPATH=src python experiments/20261208_colab_a100/train_dense_patch.py --smoke
  - Colab A100 학습:
      PYTHONPATH=src python experiments/20261208_colab_a100/train_dense_patch.py \
          --extra-scenes-dir datasets/scene_snapshots --out-dir experiments/20261208_colab_a100/outputs/dense_patch
"""

from __future__ import annotations

import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dofbot_hybrid.dense_patch_head import (
    MATERIALS,
    POSTURES,
    STRUCTURES,
    DensePatchAffordanceHead,
)

MAT_TO_IDX = {m: i for i, m in enumerate(MATERIALS)}
STR_TO_IDX = {s: i for i, s in enumerate(STRUCTURES)}
POS_TO_IDX = {p: i for i, p in enumerate(POSTURES)}


def _infer_structure(material: str, posture: str) -> str:
    mat = str(material).lower().strip()
    pos = str(posture).lower().strip()
    if pos in ("cup_upright_inv", "cup_lying"):
        return "hollow_rimmed"
    if mat in ("vinyl", "other"):
        return "deformable"
    if mat == "plastic":
        return "solid_rigid"
    return "deformable" if pos == "mound_flat" else "solid_rigid"


def _make_gaussian_heatmap(
    u_norm: float,
    v_norm: float,
    grid_size: int = 16,
    sigma: float = 1.6,
) -> np.ndarray:
    xs = np.arange(grid_size, dtype=np.float32) + 0.5
    ys = np.arange(grid_size, dtype=np.float32) + 0.5
    gx, gy = np.meshgrid(xs / float(grid_size), ys / float(grid_size))
    dist2 = (gx - float(u_norm)) ** 2 + (gy - float(v_norm)) ** 2
    denom = 2.0 * (float(sigma) / float(grid_size)) ** 2
    return np.exp(-dist2 / max(denom, 1e-6)).astype(np.float32)


class SyntheticDenseDataset(Dataset):
    """네트워크/체크포인트 없이 `--smoke` 및 단위 시험을 검증하는 합성 16x16 패치 데이터셋."""

    def __init__(self, n_samples: int = 16, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.samples: List[Dict[str, Any]] = []
        for idx in range(n_samples):
            mat_i = idx % len(MATERIALS)
            pos_i = idx % len(POSTURES)
            str_i = idx % len(STRUCTURES)
            patch = rng.normal(0.0, 0.25, size=(256, 384)).astype(np.float32)
            patch[:, mat_i * 16 : (mat_i + 1) * 16] += 0.9
            patch[:, 128 + pos_i * 16 : 128 + (pos_i + 1) * 16] += 0.7
            cls_tok = patch.mean(axis=0).astype(np.float32)
            gu, gv = 0.35 + 0.1 * (idx % 4), 0.40 + 0.08 * (idx % 3)
            pu, pv = 0.65 - 0.08 * (idx % 3), 0.70 - 0.1 * (idx % 4)
            aff = np.stack(
                [
                    _make_gaussian_heatmap(gu, gv),
                    _make_gaussian_heatmap(pu, pv),
                ],
                axis=0,
            )
            self.samples.append(
                {
                    "patch": torch.from_numpy(patch),
                    "cls": torch.from_numpy(cls_tok),
                    "mat": mat_i,
                    "str": str_i,
                    "pos": pos_i,
                    "aff": torch.from_numpy(aff),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.samples[index]


class SceneCropPatchDataset(Dataset):
    """장면 스냅샷 디렉터리(`scene_*.json` + 이미지)에서 에피소드/장면 단위로 크롭을 로드한다."""

    def __init__(self, scenes_dir: Path, img_size: int = 224) -> None:
        self.samples: List[Dict[str, Any]] = []
        self.img_size = int(img_size)
        for meta_path in sorted(scenes_dir.glob("scene_*.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            img_path = scenes_dir / str(meta.get("image_name", ""))
            if not img_path.exists():
                continue
            scene_id = str(meta.get("scene_id", meta_path.stem))
            for obj in meta.get("objects", []):
                box = obj.get("box_px")
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                mat = str(obj.get("material", "other")).lower().strip()
                pos = str(obj.get("latent_posture") or obj.get("posture") or "mound_flat")
                pos_key = pos if pos in POS_TO_IDX else "mound_flat"
                struct = str(obj.get("structure") or _infer_structure(mat, pos_key))
                struct_key = struct if struct in STR_TO_IDX else "deformable"
                self.samples.append(
                    {
                        "scene_id": scene_id,
                        "image_path": str(img_path),
                        "box_px": [int(v) for v in box],
                        "mat": MAT_TO_IDX.get(mat, MAT_TO_IDX["other"]),
                        "str": STR_TO_IDX[struct_key],
                        "pos": POS_TO_IDX[pos_key],
                        "grasp_uv": obj.get("grasp_uv_norm", [0.5, 0.5]),
                        "pull_uv": obj.get("pull_uv_norm", [0.5, 0.8]),
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.samples[index]
        img = cv2.imread(item["image_path"])
        x1, y1, x2, y2 = item["box_px"]
        crop = img[max(0, y1) : max(y1 + 1, y2), max(0, x1) : max(x1 + 1, x2)]
        rgb = cv2.cvtColor(cv2.resize(crop, (self.img_size, self.img_size)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1))
        gu, gv = item["grasp_uv"]
        pu, pv = item["pull_uv"]
        aff = torch.from_numpy(np.stack([_make_gaussian_heatmap(gu, gv), _make_gaussian_heatmap(pu, pv)], axis=0))
        return {
            "scene_id": item["scene_id"],
            "img": tensor,
            "mat": int(item["mat"]),
            "str": int(item["str"]),
            "pos": int(item["pos"]),
            "aff": aff,
        }


def _scene_disjoint_split(samples: Sequence[Dict[str, Any]], val_ratio: float = 0.2, seed: int = 42) -> Tuple[List[int], List[int]]:
    scene_ids = sorted({str(s.get("scene_id", i)) for i, s in enumerate(samples)})
    rng = random.Random(seed)
    rng.shuffle(scene_ids)
    n_val = max(1, int(round(len(scene_ids) * val_ratio))) if len(scene_ids) > 1 else 0
    val_scenes = set(scene_ids[:n_val])
    tr_idx = [i for i, s in enumerate(samples) if str(s.get("scene_id", i)) not in val_scenes]
    va_idx = [i for i, s in enumerate(samples) if str(s.get("scene_id", i)) in val_scenes]
    return tr_idx, va_idx


def _compute_loss(out: Dict[str, torch.Tensor], batch: Dict[str, Any], device: torch.device) -> torch.Tensor:
    y_mat = torch.as_tensor(batch["mat"], dtype=torch.long, device=device)
    y_str = torch.as_tensor(batch["str"], dtype=torch.long, device=device)
    y_pos = torch.as_tensor(batch["pos"], dtype=torch.long, device=device)
    y_aff = torch.as_tensor(batch["aff"], dtype=torch.float32, device=device)
    loss_mat = F.cross_entropy(out["material_logits"], y_mat)
    loss_str = F.cross_entropy(out["structure_logits"], y_str)
    loss_pos = F.cross_entropy(out["posture_logits"], y_pos)
    loss_aff = F.binary_cross_entropy_with_logits(out["affordance_maps"], y_aff)
    return loss_mat + 0.8 * loss_str + 0.7 * loss_pos + 1.5 * loss_aff


def run_smoke(out_dir: Path, steps: int = 2) -> Dict[str, Any]:
    """외부 가중치/실기 데이터 없이 2스텝 오프라인 스모크 학습과 저장·로드를 검증한다."""
    torch.manual_seed(42)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ds = SyntheticDenseDataset(n_samples=16)
    dl = DataLoader(ds, batch_size=8, shuffle=True)
    head = DensePatchAffordanceHead(embed_dim=384, hidden_dim=192).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)

    losses: List[float] = []
    head.train()
    it = iter(dl)
    for _ in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)
        patch = batch["patch"].to(dev)
        cls_tok = batch["cls"].to(dev)
        out = head(patch, cls_tok)
        loss = _compute_loss(out, batch, dev)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 5))

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "dense_head_smoke.pt"
    torch.save({"state_dict": head.state_dict(), "embed_dim": 384, "hidden_dim": 192}, ckpt_path)
    metrics = {"mode": "smoke", "device": str(dev), "steps": steps, "losses": losses, "checkpoint": str(ckpt_path)}
    (out_dir / "metrics_dense_smoke.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def _load_dinov2_vits14(device: torch.device, lora_last2: bool = False) -> nn.Module:
    import timm

    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0)
    for p in model.parameters():
        p.requires_grad = False
    if lora_last2:
        for p in model.blocks[-2:].parameters():
            p.requires_grad = True
    return model.to(device)


def run_train(
    scenes_dir: Path,
    out_dir: Path,
    *,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 3e-4,
    lora_last2: bool = False,
) -> Dict[str, Any]:
    if not scenes_dir.exists():
        raise FileNotFoundError(f"장면 스냅샷 디렉터리가 없습니다: {scenes_dir}")
    ds = SceneCropPatchDataset(scenes_dir)
    if len(ds) == 0:
        raise RuntimeError(f"유효한 객체 크롭이 없습니다: {scenes_dir}")

    tr_idx, va_idx = _scene_disjoint_split(ds.samples)
    tr_subset = torch.utils.data.Subset(ds, tr_idx)
    va_subset = torch.utils.data.Subset(ds, va_idx or tr_idx)
    tr_dl = DataLoader(tr_subset, batch_size=batch_size, shuffle=True)
    va_dl = DataLoader(va_subset, batch_size=batch_size, shuffle=False)

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    amp_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16))
        if dev.type == "cuda"
        else nullcontext
    )

    backbone = _load_dinov2_vits14(dev, lora_last2=lora_last2)
    head = DensePatchAffordanceHead(embed_dim=384, hidden_dim=192).to(dev)
    params = list(head.parameters()) + [p for p in backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

    history: List[Dict[str, float]] = []
    for ep in range(1, epochs + 1):
        head.train()
        backbone.train(lora_last2)
        tr_loss = 0.0
        for batch in tr_dl:
            imgs = batch["img"].to(dev)
            with amp_ctx():
                if lora_last2:
                    feats = backbone.forward_features(imgs)
                else:
                    with torch.no_grad():
                        feats = backbone.forward_features(imgs)
                out = head(feats[:, 1:, :], feats[:, 0, :])
                loss = _compute_loss(out, batch, dev)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(imgs)

        head.eval()
        backbone.eval()
        va_loss = 0.0
        mat_hit = str_hit = n_val = 0
        with torch.no_grad():
            for batch in va_dl:
                imgs = batch["img"].to(dev)
                feats = backbone.forward_features(imgs)
                out = head(feats[:, 1:, :], feats[:, 0, :])
                va_loss += float(_compute_loss(out, batch, dev).item()) * len(imgs)
                mat_hit += int((out["material_logits"].argmax(-1).cpu() == batch["mat"]).sum())
                str_hit += int((out["structure_logits"].argmax(-1).cpu() == batch["str"]).sum())
                n_val += len(imgs)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss / max(len(tr_subset), 1), 5),
                "val_loss": round(va_loss / max(n_val, 1), 5),
                "val_mat_acc": round(mat_hit / max(n_val, 1), 4),
                "val_struct_acc": round(str_hit / max(n_val, 1), 4),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "dense_head.pt"
    torch.save({"state_dict": head.state_dict(), "embed_dim": 384, "hidden_dim": 192, "lora_last2": lora_last2}, ckpt_path)
    metrics = {"mode": "train", "device": str(dev), "n_train": len(tr_subset), "n_val": len(va_subset), "history": history}
    (out_dir / "metrics_dense.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="DINOv2 16x16 밀집 패치 어포던스 헤드 학습")
    ap.add_argument("--smoke", action="store_true", help="외부 가중치 없이 2스텝 오프라인 스모크 실행")
    ap.add_argument("--extra-scenes-dir", type=Path, default=Path("datasets/scene_snapshots"))
    ap.add_argument("--out-dir", type=Path, default=Path("experiments/20261208_colab_a100/outputs/dense_patch"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-last2", action="store_true")
    args = ap.parse_args(argv)

    if args.smoke:
        metrics = run_smoke(args.out_dir)
    else:
        metrics = run_train(
            args.extra_scenes_dir,
            args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            lora_last2=args.lora_last2,
        )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

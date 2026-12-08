"""Pack unified Dofbot + AI-Hub crop bundle for Google Colab A100 training & distillation.

Collects crops offline from:
1. `experiments/20261208_latent_distill/dataset_manifest.json` (872 domain + OOD/nine crops)
2. `/Volumes/KAPR/Dofbot_LKW/datasets/aihub/71362` (BOX/POLYGON annotations)
3. `/Volumes/KAPR/Dofbot_LKW/datasets/aihub/71385` (`objects` JSON bbox annotations)
4. Optional `/Volumes/KAPR/Dofbot_LKW/datasets/aihub/140_val` (auto-detected if present,
   with `--max-per-class` cap and Korean folder/JSON label mapping)

All crops are normalized via aspect-preserving square letterbox (pad=114) to 256x256 JPEG (Q=90)
and packaged into `dofbot_a100_bundle.tar.gz` alongside `colab_manifest.json` and `bundle_stats.json`.
"""

from __future__ import annotations

import os

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "YOLO_OFFLINE"):
    os.environ[_k] = "1"

import argparse
import json
import shutil
import tarfile
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DISTILL_DIR = REPO_ROOT / "experiments" / "20261208_latent_distill"
AIHUB_ROOT = REPO_ROOT / "datasets" / "aihub"

CLASS_MAP_71362: Dict[str, str] = {
    "종이": "paper",
    "비닐": "vinyl",
    "플라스틱": "plastic",
    "페트병": "plastic",
    "유리병": "other",
    "금속캔": "other",
    "스티로폼": "other",
    "건전지": "other",
    "형광등": "other",
}

# Verified visually from 71385_grid.jpg:
# c_1: paper/box, c_2: paper cup/pack, c_3: metal can, c_4: glass bottle,
# c_5: PET bottle, c_6: plastic container, c_7: vinyl bag/wrapper, c_8: styrofoam
CLASS_PREFIX_MAP_71385: Dict[str, str] = {
    "c_1": "paper",
    "c_2": "paper",
    "c_3": "other",
    "c_4": "other",
    "c_5": "plastic",
    "c_6": "plastic",
    "c_7": "vinyl",
    "c_8": "other",
}

# Mapping rules for 140_val (if downloaded/extracted)
KEYWORDS_140_VAL: List[Tuple[str, Tuple[str, ...]]] = [
    ("paper", ("음료수곽", "상자류", "종이", "종이팩", "우유팩", "골판지", "종이컵", "박스", "paper", "cardboard")),
    ("vinyl", ("봉투", "비닐", "포장재", "랩", "vinyl", "film", "bag")),
    ("plastic", ("일회용음료수잔", "플라스틱", "페트", "pet", "용기", "병", "plastic", "cup")),
    ("other", ("통조림캔", "캔", "금속", "철캔", "알루미늄", "유리", "스티로폼", "건전지", "형광등", "can", "glass")),
]


def letterbox_256(bgr: np.ndarray, size: int = 256, pad_val: int = 114) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), pad_val, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def save_256_jpeg(staging_images: Path, sample_id: str, crop_bgr: np.ndarray, size: int = 256, quality: int = 90) -> str:
    safe = sample_id.replace(":", "__").replace("#", "_").replace("/", "_")
    rel = f"images/{safe}.jpg"
    out_path = staging_images / f"{safe}.jpg"
    img_256 = letterbox_256(crop_bgr, size=size, pad_val=114)
    cv2.imwrite(str(out_path), img_256, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return rel


def collect_domain_manifest(distill_dir: Path, staging_images: Path, size: int, quality: int) -> List[Dict[str, Any]]:
    manifest = json.loads((distill_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    out_rows: List[Dict[str, Any]] = []
    for r in manifest["rows"]:
        src_img = distill_dir / r["crop_path"]
        bgr = cv2.imread(str(src_img))
        if bgr is None or bgr.size == 0:
            raise FileNotFoundError(f"Missing crop: {src_img}")
        rel = save_256_jpeg(staging_images, r["sample_id"], bgr, size=size, quality=quality)
        rec = dict(r)
        rec["image_path"] = rel
        rec["orig_crop_path"] = r["crop_path"]
        rec.pop("crop_path", None)
        out_rows.append(rec)
    return out_rows


def collect_71362(aihub_dir: Path, staging_images: Path, size: int, quality: int, max_samples: int = 1200) -> List[Dict[str, Any]]:
    p71362 = aihub_dir / "71362"
    if not p71362.is_dir():
        return []
    img_by_name = {
        f.name: f
        for f in p71362.rglob("*")
        if not f.name.startswith("._") and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    rows: List[Dict[str, Any]] = []
    for jf in sorted(p71362.rglob("*.json")):
        if len(rows) >= max_samples:
            break
        if jf.name.startswith("._"):
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        fname = (data.get("IMAGE_INFO") or {}).get("FILE_NAME")
        img_path = img_by_name.get(fname) if fname else None
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            continue
        h_img, w_img = img.shape[:2]
        for ai, ann in enumerate(data.get("ANNOTATION_INFO", [])):
            cls_name = ann.get("CLASS")
            if cls_name not in CLASS_MAP_71362:
                continue
            mat = CLASS_MAP_71362[cls_name]
            pts = ann.get("POINTS") or []
            if not pts:
                continue
            if ann.get("SHAPE_TYPE") == "BOX" and len(pts[0]) == 4:
                x, y, w, h = [float(v) for v in pts[0]]
                box = [int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))]
            else:
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                box = [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]
            x1 = max(0, min(w_img - 1, box[0]))
            y1 = max(0, min(h_img - 1, box[1]))
            x2 = max(x1 + 1, min(w_img, box[2]))
            y2 = max(y1 + 1, min(h_img, box[3]))
            if (x2 - x1) < 24 or (y2 - y1) < 24:
                continue
            crop = img[y1:y2, x1:x2]
            sid = f"aihub71362_{jf.stem}_{ai}"
            rel = save_256_jpeg(staging_images, sid, crop, size=size, quality=quality)
            rows.append({
                "sample_id": sid,
                "image_path": rel,
                "source": "aihub_71362",
                "episode": f"aihub71362_{jf.stem}",
                "object_group": f"aihub71362:{jf.stem}_{ai}",
                "frame_index": 0,
                "box_px": [x1, y1, x2, y2],
                "crop_hw_px": [int(crop.shape[0]), int(crop.shape[1])],
                "material": mat,
                "posture": None,
                "subtype": f"aihub71362_{cls_name}",
                "in_real_33": False,
                "real_33_split": None,
                "in_other_11": False,
                "in_nine_9": False,
                "in_replay_lying_cup_side_78": False,
            })
    return rows


def collect_71385(aihub_dir: Path, staging_images: Path, size: int, quality: int, max_samples: int = 1600) -> List[Dict[str, Any]]:
    p71385 = aihub_dir / "71385"
    if not p71385.is_dir():
        return []
    img_by_name = {
        f.name: f
        for f in p71385.rglob("*")
        if not f.name.startswith("._") and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    rows: List[Dict[str, Any]] = []
    for jf in sorted(p71385.rglob("*.json")):
        if len(rows) >= max_samples:
            break
        if jf.name.startswith("._"):
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        im_name = data.get("Image")
        img_path = img_by_name.get(im_name) if im_name else None
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            continue
        h_img, w_img = img.shape[:2]
        for oi, obj in enumerate(data.get("objects", [])):
            cname = str(obj.get("class_name", ""))
            prefix = "_".join(cname.split("_")[:2])
            if prefix not in CLASS_PREFIX_MAP_71385:
                continue
            mat = CLASS_PREFIX_MAP_71385[prefix]
            ann = obj.get("annotation") or {}
            if obj.get("annotation_type") != "box" or "coord" not in ann:
                continue
            c = ann["coord"]
            x1 = max(0, min(w_img - 1, int(round(float(c["x"])))))
            y1 = max(0, min(h_img - 1, int(round(float(c["y"])))))
            x2 = max(x1 + 1, min(w_img, int(round(float(c["x"]) + float(c["width"])))))
            y2 = max(y1 + 1, min(h_img, int(round(float(c["y"]) + float(c["height"])))))
            if (x2 - x1) < 24 or (y2 - y1) < 24:
                continue
            crop = img[y1:y2, x1:x2]
            sid = f"aihub71385_{jf.stem}_{oi}"
            rel = save_256_jpeg(staging_images, sid, crop, size=size, quality=quality)
            rows.append({
                "sample_id": sid,
                "image_path": rel,
                "source": "aihub_71385",
                "episode": f"aihub71385_{jf.stem}",
                "object_group": f"aihub71385:{jf.stem}_{oi}",
                "frame_index": 0,
                "box_px": [x1, y1, x2, y2],
                "crop_hw_px": [int(crop.shape[0]), int(crop.shape[1])],
                "material": mat,
                "posture": None,
                "subtype": f"aihub71385_{cname}",
                "in_real_33": False,
                "real_33_split": None,
                "in_other_11": False,
                "in_nine_9": False,
                "in_replay_lying_cup_side_78": False,
            })
    return rows


def _map_140_label(text: str) -> Optional[str]:
    low = text.lower()
    for mat, kws in KEYWORDS_140_VAL:
        if any(kw in low for kw in kws):
            return mat
    return None


def collect_140_val(aihub_dir: Path, staging_images: Path, size: int, quality: int, max_per_class: int) -> List[Dict[str, Any]]:
    p140 = aihub_dir / "140_val"
    if not p140.is_dir():
        return []
    sub_entries = [e for e in p140.iterdir() if not e.name.startswith("._")]
    if not sub_entries:
        return []

    rows: List[Dict[str, Any]] = []
    per_mat: Counter[str] = Counter()
    img_by_stem = {
        f.stem: f
        for f in p140.rglob("*")
        if not f.name.startswith("._") and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    }
    if not img_by_stem:
        return []

    # Match JSON/.Json files ONLY for stems that exist in extracted image folders (avoids reading 76k unrelated JSONs)
    lbl_root = p140 / "라벨링데이터"
    search_root = lbl_root if lbl_root.is_dir() else p140
    jsons = sorted(
        f
        for f in search_root.rglob("*")
        if not f.name.startswith("._") and f.suffix.lower() == ".json" and f.stem in img_by_stem
    )
    used_imgs = set()

    for jf in jsons:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        rel_str = str(jf.relative_to(p140))
        img_path = img_by_stem.get(jf.stem)
        if img_path is None:
            fn = (data.get("IMAGE_INFO") or {}).get("FILE_NAME") or data.get("Image") or data.get("FILE NAME") or ""
            if fn:
                img_path = img_by_stem.get(Path(fn).stem)
        if img_path is None:
            continue
        if all(per_mat[m] >= max_per_class for m in ("paper", "vinyl", "plastic", "other")):
            break
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            continue
        used_imgs.add(img_path)
        h_img, w_img = img.shape[:2]

        anns = (
            data.get("Bounding")
            or data.get("ANNOTATION_INFO")
            or data.get("objects")
            or data.get("annotations")
            or []
        )
        if isinstance(anns, list) and anns:
            for ai, ann in enumerate(anns):
                lbl_txt = " ".join(
                    str(ann.get(k, "")) for k in ("CLASS", "DETAILS", "class_name", "category", "label", "name")
                ) + " " + rel_str
                mat = _map_140_label(lbl_txt)
                if mat is None or per_mat[mat] >= max_per_class:
                    continue
                box: Optional[List[int]] = None
                if all(k in ann for k in ("x1", "y1", "x2", "y2")):
                    box = [
                        int(round(float(ann["x1"]))),
                        int(round(float(ann["y1"]))),
                        int(round(float(ann["x2"]))),
                        int(round(float(ann["y2"]))),
                    ]
                elif "POLYGON_POINTS" in ann and ann["POLYGON_POINTS"]:
                    pts = ann["POLYGON_POINTS"]
                    xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
                    box = [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]
                elif "POINTS" in ann and ann["POINTS"]:
                    pts = ann["POINTS"]
                    if ann.get("SHAPE_TYPE") == "BOX" and len(pts[0]) == 4:
                        x, y, w, h = [float(v) for v in pts[0]]
                        box = [int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))]
                    else:
                        xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
                        box = [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]
                elif "annotation" in ann and isinstance(ann["annotation"], dict) and "coord" in ann["annotation"]:
                    c = ann["annotation"]["coord"]
                    box = [int(round(float(c["x"]))), int(round(float(c["y"]))),
                           int(round(float(c["x"]) + float(c["width"]))), int(round(float(c["y"]) + float(c["height"])))]
                elif "bbox" in ann and len(ann["bbox"]) == 4:
                    x, y, w, h = [float(v) for v in ann["bbox"]]
                    box = [int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))]
                else:
                    box = [0, 0, w_img, h_img]
                x1 = max(0, min(w_img - 1, box[0]))
                y1 = max(0, min(h_img - 1, box[1]))
                x2 = max(x1 + 1, min(w_img, box[2]))
                y2 = max(y1 + 1, min(h_img, box[3]))
                if (x2 - x1) < 24 or (y2 - y1) < 24:
                    continue
                crop = img[y1:y2, x1:x2]
                per_mat[mat] += 1
                sid = f"aihub140val_{jf.stem}_{ai}"
                rel = save_256_jpeg(staging_images, sid, crop, size=size, quality=quality)
                sub_lbl = str(ann.get("DETAILS") or jf.parent.parent.name or jf.parent.name)
                rows.append({
                    "sample_id": sid,
                    "image_path": rel,
                    "source": "aihub_140_val",
                    "episode": f"aihub140val_{jf.stem}",
                    "object_group": f"aihub140val:{jf.stem}_{ai}",
                    "frame_index": 0,
                    "box_px": [x1, y1, x2, y2],
                    "crop_hw_px": [int(crop.shape[0]), int(crop.shape[1])],
                    "material": mat,
                    "posture": None,
                    "subtype": f"aihub140val_{sub_lbl}",
                    "in_real_33": False,
                    "real_33_split": None,
                    "in_other_11": False,
                    "in_nine_9": False,
                    "in_replay_lying_cup_side_78": False,
                })

    # Fallback: folder-labeled images without JSON annotations
    for img_path in sorted(img_by_stem.values()):
        if img_path in used_imgs:
            continue
        rel_str = str(img_path.relative_to(p140))
        mat = _map_140_label(rel_str)
        if mat is None or per_mat[mat] >= max_per_class:
            continue
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            continue
        per_mat[mat] += 1
        sid = f"aihub140val_img_{img_path.stem}"
        rel = save_256_jpeg(staging_images, sid, img, size=size, quality=quality)
        rows.append({
            "sample_id": sid,
            "image_path": rel,
            "source": "aihub_140_val",
            "episode": f"aihub140val_{img_path.parent.name}_{img_path.stem}",
            "object_group": f"aihub140val:{img_path.stem}",
            "frame_index": 0,
            "box_px": [0, 0, int(img.shape[1]), int(img.shape[0])],
            "crop_hw_px": [int(img.shape[0]), int(img.shape[1])],
            "material": mat,
            "posture": None,
            "subtype": f"aihub140val_{img_path.parent.name}",
            "in_real_33": False,
            "real_33_split": None,
            "in_other_11": False,
            "in_nine_9": False,
            "in_replay_lying_cup_side_78": False,
        })

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--distill-dir", type=Path, default=DISTILL_DIR)
    ap.add_argument("--aihub-dir", type=Path, default=AIHUB_ROOT)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--max-per-class", type=int, default=600, help="Max samples per material class from 140_val")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dofbot_bundle_") as tmp_dir:
        staging = Path(tmp_dir)
        staging_images = staging / "images"
        staging_images.mkdir(parents=True, exist_ok=True)

        rows: List[Dict[str, Any]] = []
        rows.extend(collect_domain_manifest(args.distill_dir, staging_images, args.size, args.quality))
        rows.extend(collect_71362(args.aihub_dir, staging_images, args.size, args.quality))
        rows.extend(collect_71385(args.aihub_dir, staging_images, args.size, args.quality))
        rows.extend(collect_140_val(args.aihub_dir, staging_images, args.size, args.quality, args.max_per_class))

        stats: Dict[str, Any] = {
            "total_samples": len(rows),
            "image_size": args.size,
            "jpeg_quality": args.quality,
            "by_source": dict(Counter(r["source"] for r in rows)),
            "by_material": dict(Counter(r["material"] for r in rows)),
            "by_posture": dict(Counter(str(r["posture"]) for r in rows)),
            "n_real_33": sum(1 for r in rows if r["in_real_33"]),
            "n_other_11": sum(1 for r in rows if r["in_other_11"]),
            "n_nine_9": sum(1 for r in rows if r["in_nine_9"]),
            "n_replay_lying_cup_side_78": sum(1 for r in rows if r["in_replay_lying_cup_side_78"]),
            "n_unique_episodes": len({r["episode"] for r in rows}),
            "has_140_val": (args.aihub_dir / "140_val").is_dir() and any(r["source"] == "aihub_140_val" for r in rows),
        }

        manifest_payload = {"summary": stats, "rows": rows}
        (staging / "colab_manifest.json").write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.out_dir / "colab_manifest.json").write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        train_script = args.out_dir / "train_a100.py"
        if train_script.is_file():
            shutil.copy2(train_script, staging / "train_a100.py")

        # Write stats before tar so bundle_stats.json is inside tar as well
        bundle_path = args.out_dir / "dofbot_a100_bundle.tar.gz"
        (staging / "bundle_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

        with tarfile.open(bundle_path, "w:gz") as tf:
            for item in sorted(staging.rglob("*")):
                if item.name.startswith("._"):
                    continue
                tf.add(item, arcname=str(item.relative_to(staging)))

        stats["bundle_path"] = str(bundle_path)
        stats["bundle_bytes"] = bundle_path.stat().st_size
        stats["bundle_mb"] = round(stats["bundle_bytes"] / (1024 * 1024), 2)
        (args.out_dir / "bundle_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

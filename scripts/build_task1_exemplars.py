"""Task1 녹화 첫 프레임의 물체 크롭으로 CLIP 이미지 사진첩(src/dofbot_hybrid/assets/task1_exemplars_<model>.npz)을 만든다.

사용: PYTHONPATH=src python scripts/build_task1_exemplars.py --until 20261212_0153 [--model openai_clip]
--until 이전(사전순) 녹화만 쓴다. 다른 조 물체를 올린 녹화는 넣지 않는다(2026-12-12 01:53 친구 조 비닐부터 제외).
팔은 움직이지 않는다(오프라인).
"""
from __future__ import annotations

import argparse
import glob
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dofbot_hybrid.latent_classifier import build_latent_classifier, latent_detector_kwargs, resolve_latent_mode  # noqa: E402
from dofbot_hybrid.live_detector import LiveRibbonDetector  # noqa: E402
from dofbot_hybrid.perception.detectors import YoloSceneDetector  # noqa: E402
from dofbot_hybrid.perception.task1_gate import exemplar_label, known_object_materials  # noqa: E402
from dofbot_hybrid.siglip2_judge import SigLIP2MaterialJudge, load_siglip2_judge_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai_clip", choices=("openai_clip", "siglip2"))
    ap.add_argument("--since", default="20261211_0000", help="이 시각(사전순) 이상 녹화만")
    ap.add_argument("--until", required=True, help="이 시각(사전순) 미만 녹화만. 다른 조 물체 녹화 제외용")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    mode = resolve_latent_mode()
    # 사진첩 이름표는 관문 없는 Task1 단독 경로(YOLO) 판정을 쓴다(관문이 자기 자신을 거르지 않게).
    l_kwargs = latent_detector_kwargs(LiveRibbonDetector, build_latent_classifier(mode=mode), mode)
    det = YoloSceneDetector(LiveRibbonDetector(**l_kwargs))
    judge = SigLIP2MaterialJudge(load_siglip2_judge_config(model=args.model))
    known_mat = known_object_materials()
    embs, labels, mats, eps = [], [], [], []
    for p in sorted(glob.glob(str(ROOT / "datasets/real_raw/*/frames.pkl"))):
        ep = Path(p).parent.name
        if ep.startswith("._") or not (args.since <= ep < args.until):
            continue
        fr = pickle.load(open(p, "rb"))
        fr = fr["frames"] if isinstance(fr, dict) else fr
        img = cv2.imdecode(np.frombuffer(fr[0]["top_jpeg"], np.uint8), 1)
        b = det.detect(img, use_state_judge=False)
        for o in b.objects:
            crop = b.crops_bgr.get(o.track_id)
            if o.material not in ("paper", "vinyl", "plastic") or crop is None or not crop.size:
                continue
            e = judge.embed_crop(crop)
            if e is None:
                raise SystemExit("CLIP 로드 실패")
            lab = exemplar_label(o)
            embs.append(e.astype(np.float16))
            labels.append(lab)
            mats.append(known_mat.get(lab, o.material) if o.known_object else o.material)
            eps.append(ep)
    out = args.out or ROOT / f"src/dofbot_hybrid/assets/task1_exemplars_{args.model}.npz"
    np.savez_compressed(out, emb=np.stack(embs), labels=np.array(labels), materials=np.array(mats),
                        episodes=np.array(eps), model_key=np.array(args.model), until=np.array(args.until))
    uniq, cnt = np.unique(labels, return_counts=True)
    print(f"저장 {out}: {len(labels)}개, 회차 {len(set(eps))}개", dict(zip(uniq.tolist(), cnt.tolist())))


if __name__ == "__main__":
    main()

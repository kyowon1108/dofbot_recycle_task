"""운영 CLIP 판정기(openai_clip, softmax_sum, TTA 4뷰)로 615 평가 크롭 + 종이 과자상자 진단 크롭을 판정한다.

사용: python crop_eval.py <variants.json> <out.json>
variants.json: {"이름": {"버킷": [문구...], ...}} — openai_clip id_bucket_phrases_patch에 버킷 단위로 덮어쓴다. "base"는 {}.
팔·Pi·네트워크 호출 없음. 과자상자 크롭(다른 조 물체)은 진단용으로만 보고, 문구 선택 기준은 우리 평가 세트 회귀다.
"""
import copy, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2

ROOT = Path("/Volumes/KAPR/Dofbot_LKW")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/20261210_claude_clip_recheck"))
from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.siglip2_judge import SigLIP2MaterialJudge, load_siglip2_judge_config
from recheck_items import collect_eval_items

HERE = Path(__file__).resolve().parent
MATS = ("paper", "vinyl", "plastic")
items = collect_eval_items()
diag = [{"kind": "diag_box", "id": p.stem, "path": p, "truth": "paper"} for p in (HERE / "box_front_photo.jpg", HERE / "box_back_text.jpg")]
variants = json.loads(Path(sys.argv[1]).read_text())
out = {}
for name, patch in variants.items():
    if name.startswith("_"):
        continue
    vis = copy.deepcopy(load_json_config("vision.json"))
    oc = vis["siglip2_judge"]["models"]["openai_clip"]
    oc["id_bucket_phrases_patch"] = {**oc["id_bucket_phrases_patch"], **patch}
    judge = SigLIP2MaterialJudge(load_siglip2_judge_config(vis))
    rows = []
    for it in items + diag:
        img = cv2.imread(str(it["path"]))
        if img is None:
            continue
        res, sc = judge.classify_with_score(img)
        lab = str(res.label)
        final = lab if lab in MATS else str(getattr(sc, "pred_material", lab))
        rows.append({"kind": it["kind"], "id": it["id"], "truth": it["truth"], "label": lab, "final": final,
                     "probs": {m: round(float(sc.material_scores.get(m, 0)), 3) for m in MATS} if sc else {},
                     "bucket": getattr(sc, "top_material_bucket", "")})
    tab = defaultdict(lambda: [0, 0])
    for r in rows:
        tab[r["kind"]][1] += 1
        tab[r["kind"]][0] += int(r["final"] == r["truth"])
    mat3 = [r for r in rows if r["truth"] in MATS and r["kind"] != "diag_box"]
    print(f"== {name}: 3재질 최종 {sum(r['final'] == r['truth'] for r in mat3)}/{len(mat3)} | " +
          " | ".join(f"{k} {a}/{n}" for k, (a, n) in sorted(tab.items())), flush=True)
    for r in rows:
        if r["kind"] == "diag_box":
            print("   ", r["id"], r["final"], r["probs"], r["bucket"], flush=True)
    out[name] = rows
Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=0))

"""운영 CLIP 판정기(openai_clip, softmax_sum, TTA 4뷰)로 문구 후보를 비교한다.

사용: python phrase_eval.py <variants.json> <out.json> [후보이름 ...]
- variants.json: {"이름": {"id": {버킷: [문구...]}, "ood": {버킷: [문구...]}}}. "base"는 {} (현재 운영 문구).
  id/ood 패치는 openai_clip 프리셋의 *_bucket_phrases_patch에 버킷 단위로 덮어쓴다.
- 채택 기준은 우리 615크롭 회귀(20261210_claude_clip_recheck collect_eval_items)다.
  diag/ 크롭(2026-12-13 Test2 다른 조 물체)은 진단용으로만 출력하며 선택 기준에 쓰지 않는다.
팔·Pi·네트워크 호출 없음.
"""
import copy, json, sys
from collections import defaultdict
from pathlib import Path
import cv2

ROOT = Path("/Volumes/KAPR/Dofbot_LKW")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/20261210_claude_clip_recheck"))
from dofbot_hybrid.config import load_json_config
from dofbot_hybrid.siglip2_judge import SigLIP2MaterialJudge, load_siglip2_judge_config
from recheck_items import collect_eval_items

HERE = Path(__file__).resolve().parent
MATS = ("paper", "vinyl", "plastic")
DIAG_TRUTH = {"tissue": "paper", "chipbag": "vinyl", "yogurt": "plastic", "plastic": "plastic"}
items = collect_eval_items()
diag = [{"kind": "diag", "id": p.stem, "path": p, "truth": DIAG_TRUTH.get(p.stem.split("_")[0], "?")}
        for p in sorted((HERE / "diag").glob("[!._]*.jpg"))]
variants = json.loads(Path(sys.argv[1]).read_text())
only = set(sys.argv[3:])
out = {}
for name, patch in variants.items():
    if name.startswith("_") or (only and name not in only):
        continue
    vis = copy.deepcopy(load_json_config("vision.json"))
    oc = vis["siglip2_judge"]["models"]["openai_clip"]
    oc["id_bucket_phrases_patch"] = {**oc["id_bucket_phrases_patch"], **patch.get("id", {})}
    oc["ood_bucket_phrases_patch"] = {**oc["ood_bucket_phrases_patch"], **patch.get("ood", {})}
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
                     "none": round(float(getattr(sc, "none_prob", 0) or 0), 3),
                     "bucket": getattr(sc, "top_material_bucket", ""),
                     "buckets": {k: round(v, 3) for k, v in sorted((getattr(sc, "bucket_probs", None) or {}).items(), key=lambda kv: -kv[1])[:3]}})
    tab = defaultdict(lambda: [0, 0])
    for r in rows:
        tab[r["kind"]][1] += 1
        tab[r["kind"]][0] += int(r["final"] == r["truth"])
    mat3 = [r for r in rows if r["truth"] in MATS and r["kind"] != "diag"]
    ood = [r for r in rows if r["truth"] not in MATS and r["kind"] != "diag"]
    print(f"== {name}: 3재질 {sum(r['final'] == r['truth'] for r in mat3)}/{len(mat3)} | other {sum(r['label'] == 'other' for r in ood)}/{len(ood)} | " +
          " | ".join(f"{k} {a}/{n}" for k, (a, n) in sorted(tab.items())), flush=True)
    for r in rows:
        if r["kind"] == "diag":
            print(f"    {r['id']:22s} {r['final']:8s} {r['probs']} none={r['none']} {r['buckets']}", flush=True)
    out[name] = rows
Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=0))

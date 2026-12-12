"""구현 완료 후 End-to-End 검증 스크립트:
1) STRICT HOLD-OUT: experiments/20261212_t2_run4/holdout/ (문구·문턱 선택에 미사용)
2) Test2 23장면(오전 40 + 오후 20, 누출 없음, 교정 기억 꺼짐): 실제 DetectorFactory('yolo_clip') 전과정
3) Task1 6물체 회차(20261212_154003~154211): 실제 DetectorFactory('yolo') + Task1 관문 회귀 확인
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path("/Volumes/KAPR/Dofbot_LKW")
sys.path.insert(0, str(ROOT / "src"))

from dofbot_hybrid.perception.detectors import DetectorFactory
from dofbot_hybrid.perception.free_box_fit import reset_carton_locks

RUN4 = ROOT / "experiments/20261212_t2_run4"
OUT_DIR = RUN4 / "clip_agy_work"


def match_by_xy(objs, boxes, h, w, truth_rows, x_key="x_400", y_key="y_300", sx=400.0, sy=300.0):
    used = set()
    matched = []
    for t in truth_rows:
        tx = float(t[x_key]) * w / sx
        ty = float(t[y_key]) * h / sy
        best, bd = None, 1e9
        for o in objs:
            if o.track_id in used:
                continue
            b = boxes.get(o.track_id)
            if not b:
                continue
            x1, y1, x2, y2 = b
            dist = math.hypot(0.5 * (x1 + x2) - tx, 0.5 * (y1 + y2) - ty)
            if dist < bd:
                bd, best = dist, o
        if best is not None and bd < 140:
            used.add(best.track_id)
            matched.append((t, best, bd))
        else:
            matched.append((t, None, bd))
    extras = [o for o in objs if o.track_id not in used]
    return matched, extras


def main():
    det_t2 = DetectorFactory.create("yolo_clip", latent_mode="off")
    print(f"Created yolo_clip: single_judge={det_t2.single_judge}, mem={det_t2.correction_memory}, "
          f"score_mode={det_t2.material_judge.config.score_mode}, tta={det_t2.material_judge.config.tta_views}, "
          f"mask={det_t2.material_judge.config.mask_crop_enabled}, bg={det_t2.material_judge.config.mask_bg_val}", flush=True)

    # 1) STRICT HOLD-OUT
    holdout_dir = RUN4 / "holdout"
    holdout_report = []
    if (holdout_dir / "labels.csv").exists():
        print("\n=== 1) STRICT HOLD-OUT EVALUATION (ZERO TUNING) ===")
        h_rows = list(csv.DictReader(open(holdout_dir / "labels.csv")))
        print("Holdout columns:", list(h_rows[0].keys()) if h_rows else [])
        by_img = {}
        img_col = "image" if (h_rows and "image" in h_rows[0]) else ("frame" if (h_rows and "frame" in h_rows[0]) else "file")
        for r in h_rows:
            by_img.setdefault(r[img_col], []).append(r)
        for img_name, trows in by_img.items():
            img_path = holdout_dir / img_name
            if not img_path.exists():
                print("  MISSING:", img_path)
                continue
            img = cv2.imread(str(img_path))
            det_t2.reset_history()
            reset_carton_locks()
            t0 = perf_counter()
            batch = det_t2.detect(img, occupied_sheets=set(), use_state_judge=False)
            ms = (perf_counter() - t0) * 1000.0
            print(f"\n  [{img_name}] total={ms:.0f}ms, detected={len(batch.objects)}")
            for o in batch.objects:
                raw_ev = batch.raw_material_evidence.get(o.track_id)
                print(f"    DET #{o.track_id}: mat={o.material:7s} kind={o.kind or '-':12s} pos={o.posture:10s} "
                      f"conf={o.confidence:.2f} src={o.source:10s} xy=({o.x_cm:5.1f},{o.y_cm:4.1f}) "
                      f"sz={o.width_cm:.1f}x{o.length_cm:.1f}x{o.height_cm:.1f} rule={o.known_object or '-'} raw={raw_ev}")
            print("    TRUTH:")
            for r in trows:
                print("     ", dict(r))
            print("    CLIP/KIND NOTES:")
            for n in batch.latent_notes:
                if any(k in n for k in ("CLIP", "YOLOE", "잔여", "직육면체", "종이팩", "묶은 비닐", "재질")):
                    print("     ", n)
            holdout_report.append({
                "image": img_name,
                "ms": round(ms, 1),
                "truth": trows,
                "detections": [
                    dict(id=o.track_id, mat=o.material, kind=o.kind, posture=o.posture,
                         conf=round(float(o.confidence), 3), src=o.source,
                         x=o.x_cm, y=o.y_cm, w=o.width_cm, l=o.length_cm, h=o.height_cm,
                         rule=o.known_object, box=batch.boxes_px.get(o.track_id))
                    for o in batch.objects
                ],
                "notes": [n for n in batch.latent_notes if any(k in n for k in ("CLIP", "YOLOE", "잔여", "직육면체", "종이팩", "묶은 비닐", "재질"))],
            })

    # 2) Test2 scenes end-to-end (using material_eval/labels.csv)
    print("\n=== 2) TEST2 SCENES END-TO-END (MEMORY OFF) ===")
    labels = list(csv.DictReader(open(RUN4 / "material_eval/labels.csv")))
    by_fr = {}
    for r in labels:
        by_fr.setdefault(r["episode"], []).append(r)

    morn_ok = morn_n = aft_ok = aft_n = g1716_ok = g1716_n = live_ok = live_n = 0
    kind_ok = kind_n = 0
    times_ms = []
    e2e_errors = []
    live_top3_dets = []
    for fr, trows in by_fr.items():
        if fr == "live_top3.jpg":
            img = cv2.imread(str(RUN4 / "live_top3.jpg"))
        else:
            p = ROOT / "datasets/real_raw" / fr / "frames.pkl"
            if not p.exists():
                continue
            with p.open("rb") as f:
                fr_idx = int(trows[0].get("frame_index", 0) or 0)
                img = cv2.imdecode(np.frombuffer(pickle.load(f)[fr_idx]["top_jpeg"], np.uint8), cv2.IMREAD_COLOR)
        det_t2.reset_history()
        reset_carton_locks()
        t0 = perf_counter()
        batch = det_t2.detect(img, occupied_sheets=set(), use_state_judge=False)
        ms = (perf_counter() - t0) * 1000.0
        times_ms.append(ms)
        h, w = img.shape[:2]
        matched, extras = match_by_xy(batch.objects, batch.boxes_px, h, w, trows)
        if fr == "live_top3.jpg":
            live_top3_dets = [(o.track_id, o.material, o.kind, o.posture, round(float(o.confidence), 2), o.source, o.x_cm, o.y_cm) for o in batch.objects]
        for t, o, bd in matched:
            is_aft = t["correction_overlap"].strip() == "no"
            ok = o is not None and o.material == t["material"]
            if is_aft:
                aft_n += 1; aft_ok += int(ok)
            else:
                morn_n += 1; morn_ok += int(ok)
            if t["group"] == "1716":
                g1716_n += 1; g1716_ok += int(ok)
            if fr == "live_top3.jpg":
                live_n += 1; live_ok += int(ok)
            if o is not None:
                kind_n += 1
                kind_ok += int(o.kind == t["category"])
            if not ok:
                e2e_errors.append((fr, t["category"], t["material"], None if o is None else (o.track_id, o.material, o.kind, o.posture, o.confidence)))
    print(f"  All: {morn_ok+aft_ok}/{morn_n+aft_n} | Morning(nomem): {morn_ok}/{morn_n} | Afternoon(leak-free): {aft_ok}/{aft_n} | 1716+: {g1716_ok}/{g1716_n} | live_top3: {live_ok}/{live_n}")
    print(f"  Kind match: {kind_ok}/{kind_n} | Latency: median={np.median(times_ms):.0f}ms, max={max(times_ms):.0f}ms")
    print(f"  live_top3.jpg detections: {live_top3_dets}")
    if e2e_errors:
        print("  Errors:", e2e_errors)

    # 3) Task1 6-object live regression check (20261212_154003..154211)
    print("\n=== 3) TASK1 REGRESSION CHECK (yolo + task1_gate, 20261212_154003..154211) ===")
    det_t1 = DetectorFactory.create("yolo", latent_mode="off")
    t1_eps = sorted(p.parent.name for p in (ROOT / "datasets/real_raw").glob("20261212_154*/frames.pkl"))
    t1_summary = []
    for ep in t1_eps:
        with (ROOT / "datasets/real_raw" / ep / "frames.pkl").open("rb") as f:
            img = cv2.imdecode(np.frombuffer(pickle.load(f)[0]["top_jpeg"], np.uint8), cv2.IMREAD_COLOR)
        det_t1.reset_history()
        t0 = perf_counter()
        b = det_t1.detect(img, occupied_sheets=set(), use_state_judge=False)
        ms = (perf_counter() - t0) * 1000.0
        rerouted = [n for n in b.latent_notes if "Task1 관문 불통과" in n]
        passed = [n for n in b.latent_notes if "Task1 관문 통과" in n]
        mats = [(o.track_id, o.material, o.kind, o.posture, o.known_object) for o in b.objects]
        print(f"  {ep}: {ms:.0f}ms, n={len(b.objects)}, gate_pass={len(passed)}, gate_fail={len(rerouted)}, objs={mats}")
        for r in rerouted:
            print("    !", r)
        t1_summary.append({"ep": ep, "ms": round(ms, 1), "n": len(b.objects), "pass": len(passed), "fail": len(rerouted), "objs": mats})

    json.dump({
        "holdout": holdout_report,
        "t2_e2e": {
            "all": [morn_ok + aft_ok, morn_n + aft_n],
            "morning_nomem": [morn_ok, morn_n],
            "afternoon_leak_free": [aft_ok, aft_n],
            "group_1716": [g1716_ok, g1716_n],
            "live_top3": [live_ok, live_n],
            "kind_match": [kind_ok, kind_n],
            "median_ms": round(float(np.median(times_ms)), 1),
            "max_ms": round(float(max(times_ms)), 1),
            "live_top3_dets": live_top3_dets,
            "errors": e2e_errors,
        },
        "task1_regression": t1_summary,
    }, open(OUT_DIR / "e2e_verify.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

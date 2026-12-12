"""CLIP이 틀린 물체를 교정 기억에 등록한다(Task2 단일 판정 전용, 팔·카메라 사용 없음).

실기(run_real_round)가 판정할 때마다 남기는 experiments/live_vision_snapshot.pkl의 물체 크롭을
datasets/clip_corrections/<정답>/에 저장한다. 다음 판정부터 닮은 크롭은 그 정답을 쓴다(configs/vision.json clip_correction_memory).

사용:
    python scripts/clip_correct.py --list                  # 마지막 판정의 물체 목록
    python scripts/clip_correct.py --id 3 --label vinyl    # 3번 물체를 비닐로 등록
    python scripts/clip_correct.py --id 5 --label not_object  # 물체가 아닌 것(그림자·팔 부품 등)
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dofbot_hybrid.config import load_json_config  # noqa: E402


def main() -> int:
    cfg = dict(load_json_config("vision.json").get("clip_correction_memory") or {})
    labels = list(cfg.get("labels") or ["paper", "vinyl", "plastic", "not_object"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=str(ROOT / "experiments" / "live_vision_snapshot.pkl"))
    ap.add_argument("--list", action="store_true", help="물체 목록만 보인다")
    ap.add_argument("--id", type=int, help="등록할 물체 번호(--list의 #)")
    ap.add_argument("--label", choices=labels, help="정답 라벨")
    a = ap.parse_args()

    snap = pickle.loads(Path(a.snapshot).read_bytes())
    crops = dict(snap.get("crops_jpeg") or {})
    objs = list(snap["batch"].objects)
    age = time.time() - float(snap.get("epoch", 0.0))
    print(f"판정 시각: {age:.0f}초 전, 물체 {len(objs)}개")
    for o in objs:
        has = "크롭 있음" if int(o.track_id) in crops else "크롭 없음"
        print(f"  #{o.track_id} {o.material}/{o.kind or '-'}/{o.posture} ({o.x_cm:.1f},{o.y_cm:.1f}) "
              f"신뢰도 {float(o.confidence):.2f} {o.known_object or ''} [{has}]")
    if a.list or a.id is None:
        return 0
    if a.label is None:
        ap.error("--label이 필요합니다")
    jpg = crops.get(int(a.id))
    if jpg is None:
        print(f"#{a.id} 크롭이 스냅샷에 없습니다(--list로 번호 확인).")
        return 1
    out_dir = ROOT / str(cfg.get("dir", "datasets/clip_corrections")) / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_t{a.id}.jpg"
    out.write_bytes(jpg)
    print(f"등록: #{a.id} → {a.label} ({out.relative_to(ROOT)}). 다음 판정부터 반영됩니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""`lerobot/smolvla_base` 사전학습 가중치를 외장 드라이브 `models/smolvla_base/`로 내려받는다.

주의: `/Volumes/KAPR`는 exFAT이므로 symlink 없이 실제 파일로 저장하며, 완료 후 AppleDouble(`._*`)을 정리한다.
실행:
  HF_HOME=/Volumes/KAPR/Dofbot_LKW/models/hf_cache \
    /Users/kapr/Projects/University/dofbot/.venv/bin/python \
    /Volumes/KAPR/Dofbot_LKW/scripts/download_smolvla.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    default_dst = root / "models" / "smolvla_base"
    default_cache = root / "models" / "hf_cache"

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="lerobot/smolvla_base")
    ap.add_argument("--dst", default=str(default_dst))
    ap.add_argument("--cache", default=str(default_cache))
    args = ap.parse_args()

    os.environ.setdefault("HF_HOME", args.cache)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # exFAT에서 hf_xet 정체 방지

    dst = Path(args.dst)
    cache = Path(args.cache)
    dst.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    print(f"[download_smolvla] repo={args.repo} -> dst={dst}", flush=True)
    out_path = snapshot_download(
        repo_id=args.repo,
        local_dir=str(dst),
        cache_dir=str(cache),
    )

    removed = 0
    for p in dst.rglob("._*"):
        if p.is_file():
            p.unlink()
            removed += 1

    files = sorted(p for p in dst.rglob("*") if p.is_file() and not p.name.startswith("._"))
    total_bytes = sum(p.stat().st_size for p in files)
    print(f"[download_smolvla] 완료: {out_path} (파일 {len(files)}개, {total_bytes / (1024**2):.1f} MB, ._* 정리 {removed}개)")
    for p in files:
        print(f"  - {p.relative_to(dst)} ({p.stat().st_size / (1024**2):.2f} MB)")


if __name__ == "__main__":
    main()

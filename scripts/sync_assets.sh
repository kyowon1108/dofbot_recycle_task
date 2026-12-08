#!/usr/bin/env bash
# 내부 SSD(/Users/kapr/Projects/University/dofbot)의 대용량 학습 자산을 외장 드라이브로 선택 복사한다.
# exFAT 이므로 symlink 없이 실제 복사하며, 복사 후 ._* AppleDouble 파일을 정리한다.
set -euo pipefail

SRC_ROOT="/Users/kapr/Projects/University/dofbot/dofbot-team"
DST_ROOT="/Volumes/KAPR/Dofbot_LKW"

mkdir -p "$DST_ROOT/datasets/lerobot" "$DST_ROOT/models/yolo"

if [[ -f "$SRC_ROOT/data/lkw/lerobot/sim_small_v1.tar" ]]; then
  echo "[sync_assets] sim_small_v1.tar 복사 중..."
  cp "$SRC_ROOT/data/lkw/lerobot/sim_small_v1.tar" "$DST_ROOT/datasets/lerobot/sim_small_v1.tar"
else
  echo "[sync_assets] sim_small_v1.tar 없음 — 건너뜀"
fi

if [[ -d "$SRC_ROOT/data/lkw/lerobot/lkw_sort" ]]; then
  echo "[sync_assets] lkw_sort (실기 2에피소드) 복사 중..."
  rm -rf "$DST_ROOT/datasets/lerobot/lkw_sort"
  cp -R "$SRC_ROOT/data/lkw/lerobot/lkw_sort" "$DST_ROOT/datasets/lerobot/lkw_sort"
fi

find "$DST_ROOT" -name '._*' -delete
echo "[sync_assets] 완료"

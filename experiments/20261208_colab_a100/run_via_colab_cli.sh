#!/usr/bin/env bash
# Mac 일반 터미널(프록시 샌드박스 밖)에서 `colab` CLI로 A100/L4/T4 를 임대해
# 5,341크롭 전체 학습·OOD 보정을 수행하고 결과 회수 후 즉시 런타임을 반납한다.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BUNDLE="$HERE/dofbot_a100_bundle.tar.gz"
TRAIN="$HERE/train_a100.py"
OUT_DIR="${OUT_DIR:-$HERE/outputs}"
SESSION="${COLAB_SESSION:-dofbot_gpu_run}"
GPU_ORDER="${GPU_ORDER:-A100 L4 T4}"
BACKBONES="${BACKBONES:-dinov2_vits14 dinov2_vitb14 siglip_base_224 convnext_small}"
MODES="${MODES:-frozen last2_ft lora_last2}"
FT_EPOCHS="${FT_EPOCHS:-8}"
LP_EPOCHS="${LP_EPOCHS:-10}"
LOGIT_NORM_TAU="${LOGIT_NORM_TAU:-0.05}"

if [[ ! -f "$BUNDLE" || ! -f "$TRAIN" ]]; then
  echo "[ERR] Missing $BUNDLE or $TRAIN" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
TMP_CHUNKS="$(mktemp -d /tmp/dofbot_colab_chunks_XXXXXX)"
LEASED=0

cleanup() {
  rm -rf "$TMP_CHUNKS"
  if [[ "$LEASED" -eq 1 ]]; then
    echo "[cleanup] Stopping Colab session '$SESSION'..."
    colab stop -s "$SESSION" || true
  fi
}
trap cleanup EXIT

for gpu in $GPU_ORDER; do
  echo "[1/6] Trying colab new -s $SESSION --gpu $gpu ..."
  if colab new -s "$SESSION" --gpu "$gpu"; then
    LEASED=1
    echo "[OK] Leased --gpu $gpu as '$SESSION'"
    break
  fi
done

if [[ "$LEASED" -ne 1 ]]; then
  echo "[ERR] Could not lease any GPU from: $GPU_ORDER" >&2
  exit 2
fi

echo "[2/6] Verifying CUDA GPU & installing timm/scikit-learn..."
colab exec -s "$SESSION" --timeout 60 <<'PY'
import subprocess, torch
print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip())
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY
colab install -s "$SESSION" timm scikit-learn

echo "[3/6] Splitting bundle into 35MB chunks & uploading..."
split -b 35m "$BUNDLE" "$TMP_CHUNKS/bundle.part."
colab upload -s "$SESSION" "$TRAIN" "/content/train_a100.py"
for part in "$TMP_CHUNKS"/bundle.part.*; do
  bname="$(basename "$part")"
  echo "  uploading $bname ..."
  colab upload -s "$SESSION" "$part" "/content/$bname"
done

echo "[4/6] Reassembling & extracting bundle into /content/work..."
colab exec -s "$SESSION" --timeout 180 <<'PY'
import glob, os, shutil, tarfile
parts = sorted(glob.glob("/content/bundle.part.*"))
assert parts, "No uploaded chunks found!"
bundle_path = "/content/dofbot_a100_bundle.tar.gz"
with open(bundle_path, "wb") as out:
    for p in parts:
        with open(p, "rb") as src:
            shutil.copyfileobj(src, out)
work = "/content/work"
if os.path.exists(work):
    shutil.rmtree(work)
os.makedirs(work, exist_ok=True)
with tarfile.open(bundle_path, "r:gz") as tf:
    tf.extractall(work)
os.makedirs("/content/outputs", exist_ok=True)
print("Unpacked chunks:", len(parts), "to", work)
PY

download_outputs() {
  colab exec -s "$SESSION" --timeout 120 <<'PY' >/dev/null || true
import os, tarfile
runs_dir = "/content/outputs/runs"
if os.path.isdir(runs_dir):
    with tarfile.open("/content/outputs/runs_artifacts.tar.gz", "w:gz") as tf:
        tf.add(runs_dir, arcname="runs")
PY
  for fname in metrics_a100.json best_head.pt ood_stats.npz best_ft_delta.pt runs_artifacts.tar.gz; do
    colab download -s "$SESSION" "/content/outputs/$fname" "$OUT_DIR/$fname" 2>/dev/null || true
  done
  if [[ -f "$OUT_DIR/runs_artifacts.tar.gz" ]]; then
    tar -xzf "$OUT_DIR/runs_artifacts.tar.gz" -C "$OUT_DIR" || true
  fi
}

echo "[5/6] Running train_a100.py per backbone with immediate sync..."
for bb in $BACKBONES; do
  echo "  -> [$bb] modes=($MODES) lp_epochs=$LP_EPOCHS ft_epochs=$FT_EPOCHS tau=$LOGIT_NORM_TAU ..."
  colab exec -s "$SESSION" --timeout 0 <<PY
import subprocess, sys
cmd = [
    sys.executable, "-u", "/content/train_a100.py",
    "--bundle-dir", "/content/work",
    "--out-dir", "/content/outputs",
    "--backbones", "$bb",
    "--modes", *"$MODES".split(),
    "--lp-epochs", "$LP_EPOCHS",
    "--ft-epochs", "$FT_EPOCHS",
    "--logit-norm-tau", "$LOGIT_NORM_TAU",
]
print("CMD:", " ".join(cmd), flush=True)
rc = subprocess.call(cmd)
if rc != 0:
    raise SystemExit(rc)
PY
  echo "  -> [$bb] Syncing outputs to $OUT_DIR ..."
  download_outputs
done

echo "[6/6] Finalizing outputs in $OUT_DIR ..."
download_outputs
echo "[DONE] Results saved under $OUT_DIR (runtime will stop automatically via trap)."

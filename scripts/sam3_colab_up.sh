#!/usr/bin/env bash
# Colab GPU에 SAM3 분할 서버를 띄우고 맥북 로컬 포트로 SSH 터널을 연다(Test2 잔여 물체 분할용).
#
# 사용: 터미널에서 직접 실행한다.  scripts/sam3_colab_up.sh
#   - Drive 마운트는 Google 계정 승인이 필요해 사람이 브라우저에서 눌러야 한다(세션을 새로 잡을 때마다 1회).
#   - 이미 떠 있는 단계는 건너뛴다. 여러 번 실행해도 된다.
#   - 세션은 끄지 않는다. 끌 때는 사람이 직접 `colab stop -s <세션>`을 실행한다.
#   - 실기(`scripts/run_real_round.py --test2`)보다 먼저 실행한다. 늦게 열어도 실기 쪽이 60초 간격으로 다시 확인해
#     붙지만(`reprobe_interval_s`), 그 전까지는 맥북 MPS(약 2.7초)로 돈다.
#
# 근거(2026-12-13 실측, experiments/20261213_sam3_l4_bench/):
#   L4 왕복 중앙 0.87초(GPU 추론 0.26초), Drive→VM 로컬 복사 82초, 세션 할당 4초.
#   가중치와 서버 코드는 Google Drive `MyDrive/LKW_dofbot/`에 있다(2026-12-12 업로드).
# 로컬 포트는 configs/vision.json `yolo_clip_fastpath.sam3.endpoints`의 127.0.0.1 항목에서 읽는다.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="${SAM3_COLAB_SESSION:-sam3l4}"
GPU="${SAM3_COLAB_GPU:-L4}"
DRIVE_DIR="/content/drive/MyDrive/LKW_dofbot"
REMOTE_PORT=8766  # tools/sam3_remote/sam3_server.py 기본 포트

LOCAL_PORT="$(python3 - "$ROOT/configs/vision.json" <<'PY'
import json, sys
from urllib.parse import urlparse
cands = json.load(open(sys.argv[1], encoding="utf-8"))["yolo_clip_fastpath"]["sam3"].get("endpoints") or []
ports = [urlparse(c).port for c in cands if urlparse(c).hostname == "127.0.0.1"]
print(ports[0] if ports else "")
PY
)"
if [ -z "$LOCAL_PORT" ]; then
  echo "[실패] configs/vision.json의 sam3.endpoints에 127.0.0.1 항목이 없습니다."; exit 1
fi

health() { curl -s --noproxy '*' -m 3 "http://127.0.0.1:${LOCAL_PORT}/health"; }
# cexec <제한 초> <코드 줄...>: Colab 세션에서 코드를 실행한다. colab exec가 응답 없이 매달리는 경우가 있어
# (2026-12-13 터널을 끊은 직후 1회 6분 넘게 무응답) 제한 시간이 지나면 강제로 끊는다.
cexec() {
  local limit="$1"; shift
  ( printf '%s\n' "$@" | COLUMNS=200 colab exec -s "$SESSION" --timeout "$limit" 2>&1 ) &
  local pid=$!
  ( sleep "$((limit + 15))"; pkill -P "$pid" 2>/dev/null; kill "$pid" 2>/dev/null ) >/dev/null 2>&1 &
  local guard=$!
  wait "$pid" 2>/dev/null
  # 감시자를 먼저 끈다(안의 sleep을 먼저 죽이면 감시자가 깨어나 이미 끝난 PID에 kill을 보낸다).
  kill "$guard" 2>/dev/null; wait "$guard" 2>/dev/null
}
# 확인 명령은 한 번 매달려도 넘어가도록 두 번까지 시도한다.
# 표식은 명령문에 `X_''OK`처럼 끊어 적는다. 보낸 명령이 오류 출력에 되비쳐도 표식으로 읽히지 않게 하려는 것이다.
check() { cexec 60 "$1" | grep -q "$2" || cexec 60 "$1" | grep -q "$2"; }
ssh_opts=(-o "ProxyCommand=colab ssh --proxy-mode --force -s ${SESSION}" -o StrictHostKeyChecking=no
          -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes)

if health | grep -q '"ok": true'; then
  echo "[완료] 이미 연결돼 있습니다: http://127.0.0.1:${LOCAL_PORT}  $(health)"; exit 0
fi

echo "[1/4] Colab 세션 확인: ${SESSION} (${GPU})"
if ! COLUMNS=200 colab sessions 2>&1 | grep -q "^\[${SESSION}\]"; then
  COLUMNS=200 colab new -s "$SESSION" --gpu "$GPU" 2>&1 | tail -2
  COLUMNS=200 colab sessions 2>&1 | grep -q "^\[${SESSION}\]" || { echo "[실패] 세션을 만들지 못했습니다."; exit 1; }
fi

echo "[2/4] Google Drive 마운트 확인"
drive_ok() { check "!test -f ${DRIVE_DIR}/sam3/model.safetensors && test -f ${DRIVE_DIR}/sam3_server.py && echo DRIVE_''OK" DRIVE_OK; }
if ! drive_ok; then
  echo "      브라우저에서 Drive 접근을 승인한 뒤 이 창에서 Enter를 누르세요."
  colab drivemount -s "$SESSION"
  if ! drive_ok; then
    echo "      마운트가 붙지 않아 한 번 더 시도합니다(첫 시도는 인증 전달 오류로 실패할 수 있음)."
    colab drivemount -s "$SESSION"
    drive_ok || { echo "[실패] Drive에서 ${DRIVE_DIR}/sam3 을 찾지 못했습니다."; exit 1; }
  fi
fi

echo "[3/4] SAM3 서버 확인"
# 대괄호는 pgrep이 자기 자신(명령줄에 같은 글자가 있는 셸)을 찾지 않게 하는 장치다.
if ! check "!pgrep -f '[s]am3_server.py --weights' >/dev/null && echo SERVER_''UP" SERVER_UP; then
  echo "      가중치를 VM 로컬 디스크로 복사하고 서버를 시작합니다(약 1분 30초)."
  cexec 900 'import shutil, subprocess, os' \
        "src = '${DRIVE_DIR}'" \
        'w = "/model.safetensors"' \
        'same = os.path.exists("/content/sam3" + w) and os.path.getsize("/content/sam3" + w) == os.path.getsize(src + "/sam3" + w)' \
        'same or shutil.copytree(src + "/sam3", "/content/sam3", dirs_exist_ok=True)  # 크기가 다르면(복사가 끊긴 경우) 다시 복사' \
        'shutil.copy(src + "/sam3_server.py", "/content/sam3_server.py")' \
        "subprocess.Popen('cd /content && nohup python -u sam3_server.py --weights /content/sam3 --host 127.0.0.1 --port ${REMOTE_PORT} > /content/sam3_server.log 2>&1 &', shell=True)" \
        'print("STARTED")' | tail -1
  up=""
  for _ in $(seq 1 30); do
    log="$(cexec 60 '!tail -2 /content/sam3_server.log' | tail -2)"
    case "$log" in *"SAM3 서버"*) up=1; break;; *Traceback*|*Error*) break;; esac
    sleep 6
  done
  [ -n "$up" ] || { echo "[실패] 서버가 뜨지 않았습니다. 마지막 로그: $log"; exit 1; }
fi

echo "[4/4] 터널 열기: 127.0.0.1:${LOCAL_PORT} → Colab 127.0.0.1:${REMOTE_PORT}"
pkill -f "ssh -N .*127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" 2>/dev/null && sleep 1  # 포트가 풀릴 시간
mkdir -p "$ROOT/logs"
nohup ssh -N "${ssh_opts[@]}" -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" "root@colab-${SESSION}" \
  > "$ROOT/logs/sam3_colab_tunnel.log" 2>&1 &
for _ in $(seq 1 40); do
  if health | grep -q '"ok": true'; then
    echo "[완료] http://127.0.0.1:${LOCAL_PORT}  $(health)"
    echo "       세션은 켜 둔 채입니다. 사용량: $(COLUMNS=200 colab usage 2>&1 | sed -n 2p)"
    exit 0
  fi
  sleep 1
done
echo "[실패] 터널이 열리지 않았습니다. logs/sam3_colab_tunnel.log 를 확인하세요."; tail -3 "$ROOT/logs/sam3_colab_tunnel.log"
exit 1

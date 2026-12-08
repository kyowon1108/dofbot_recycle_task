#!/usr/bin/env bash
# Herdr(hc)에서 사람이 직접 들어가 이어서 대화할 수 있는 interactive 병렬 subchat을 연다.
# 사용법:
#   ./scripts/spawn_subchat.sh codex vlm-chat "초기 지시사항..."
#   ./scripts/spawn_subchat.sh claude data-chat "초기 지시사항..."
# 접속:
#   hc attach vlm-chat    (Ctrl+\ 로 분리)
#   hc send vlm-chat "추가 메시지"
set -euo pipefail

AGENT="${1:-}"
NAME="${2:-}"
shift 2 || true
INITIAL_PROMPT="${*:-}"

if [[ -z "$AGENT" || -z "$NAME" ]]; then
  echo "사용법: $0 <codex|claude> <세션이름> [초기 프롬프트]" >&2
  exit 2
fi

ROOT="/Volumes/KAPR/Dofbot_LKW"
PARENT="${HC_PARENT:-${HC_TERMINAL_ID:-}}"
HC_BIN="${HC_BIN:-$HOME/.local/bin/hc}"

if [[ -n "$PARENT" ]]; then
  PARENT_ARGS=(--parent "$PARENT" --outlive-parent)
else
  PARENT_ARGS=(--no-parent --label where="dofbot / app")
fi

case "$AGENT" in
  codex)
    "$HC_BIN" run --bg "${PARENT_ARGS[@]}" --name "$NAME" --cwd "$ROOT" -- \
      codex --no-daemon --dangerously-bypass-approvals-and-sandbox
    ;;
  claude)
    "$HC_BIN" run --bg "${PARENT_ARGS[@]}" --name "$NAME" --cwd "$ROOT" -- \
      "$HOME/.local/bin/claude" --dangerously-skip-permissions --effort high
    ;;
  *)
    echo "지원하지 않는 에이전트: $AGENT (codex 또는 claude)" >&2
    exit 1
    ;;
esac

if [[ -n "$INITIAL_PROMPT" ]]; then
  # interactive TUI 준비 대기 후 첫 프롬프트 전달
  "$HC_BIN" wait "$NAME" >/dev/null
  PREAMBLE="[Dofbot_LKW 공용 세션] 작업 경로는 ${ROOT} 입니다. /Users/kapr/Projects/University/dofbot 은 읽기 전용으로만 보고, Pi(169.254.10.10)와 로봇팔에는 승인 없이 접속하지 마세요. Python은 /Users/kapr/Projects/University/dofbot/.venv/bin/python 을 사용하세요."
  "$HC_BIN" send "$NAME" "${PREAMBLE}

${INITIAL_PROMPT}"
fi

echo "[spawn_subchat] ${NAME} (${AGENT}) 시작됨. 접속: hc attach ${NAME}"

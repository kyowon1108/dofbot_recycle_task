#!/usr/bin/env bash
# Codex(Astra 6) 또는 Claude(Fable 5.2 high)를 읽기 전용 검토·자문으로 호출하는 래퍼.
# 사용: ./scripts/run_advisor.sh codex "질문..."  |  ./scripts/run_advisor.sh claude "질문..."
set -euo pipefail

AGENT="${1:-}"
shift || true
PROMPT="${*:-}"

if [[ -z "$AGENT" || -z "$PROMPT" ]]; then
  echo "사용법: $0 <codex|claude> <질문>" >&2
  exit 2
fi

ROOT="/Volumes/KAPR/Dofbot_LKW"
PREAMBLE="[읽기 전용 자문] 작업 경로는 ${ROOT} 입니다. 어떤 파일도 수정하지 말고, Raspberry Pi(169.254.10.10)와 로봇팔에는 절대 접속하지 마세요. 한국어로 핵심 근거와 함께 답하세요."

case "$AGENT" in
  codex)
    # git 저장소가 아니므로 --skip-git-repo-check 필요. 표준 입력을 닫지 않으면 codex exec가 입력을 기다리며 멈춘다(2026-12-08 실측).
    exec codex exec --sandbox read-only --skip-git-repo-check -C "$ROOT" "${PREAMBLE}

${PROMPT}" </dev/null
    ;;
  claude)
    exec "$HOME/.local/bin/claude" -p --permission-mode plan "${PREAMBLE}

${PROMPT}"
    ;;
  *)
    echo "지원하지 않는 에이전트: $AGENT (codex 또는 claude)" >&2
    exit 1
    ;;
esac

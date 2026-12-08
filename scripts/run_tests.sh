#!/usr/bin/env bash
# 테스트 실행기 (2026-12-08).
# 사용: scripts/run_tests.sh [fast|full] [pytest 추가 인자...]
#   fast (기본): slow 마커(LeRobot 데이터셋 실제 빌드 등)를 뺀 빠른 반복용
#   full       : 전부
# 예:  scripts/run_tests.sh full --durations=10
#      scripts/run_tests.sh fast tests/test_safety.py -k floor     (경로는 프로젝트 루트 기준)
# 추가 인자에 -m 을 주면 fast 의 -m "not slow" 대신 그것이 적용된다(pytest는 마지막 -m 사용).
# 실행 전 tests/ src/ scripts/ 아래 AppleDouble(._*) 파일을 지운다(exFAT 규약, AGENTS.md §2).
# 설정(마커 등록, -p no:cacheprovider)은 프로젝트 루트 pytest.ini. 파이썬은 DOFBOT_PY 로 바꿀 수 있다.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${DOFBOT_PY:-/Users/kapr/Projects/University/dofbot/.venv/bin/python}"

MODE=fast
if [[ $# -gt 0 && ( "$1" == "fast" || "$1" == "full" ) ]]; then
  MODE="$1"
  shift
fi

removed=$(find "$ROOT/tests" "$ROOT/src" "$ROOT/scripts" -name '._*' -type f -print -delete | wc -l | tr -d ' ')
echo "[run_tests] 모드=$MODE, AppleDouble(._*) 삭제 ${removed}개"

MARK=()
if [[ "$MODE" == "fast" ]]; then
  MARK=(-m "not slow")
fi

cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1  # exFAT에 __pycache__ 를 만들지 않음
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
# ${MARK[@]+...}: macOS 기본 bash 3.2 에서 set -u 와 빈 배열을 함께 쓰기 위한 형태
exec "$PY" -m pytest -c "$ROOT/pytest.ini" -q ${MARK[@]+"${MARK[@]}"} "$@"

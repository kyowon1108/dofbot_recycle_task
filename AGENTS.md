# AGENTS.md — `/Volumes/KAPR/Dofbot_LKW` 공용 작업 규약

이 문서는 **Antigravity**, **Codex (Astra 6)**, **Claude (Fable 5.2 high)** 및 사람 팀원(LKW)이 이 워크스페이스에서 따르는 공용 규약이다.

## 0. 언어와 검증 원칙
- 사용자에게 보이는 모든 응답·문서·커밋 메시지·코드 주석은 **한국어**로 작성한다(코드 식별자·공식 API·명령어·로그 원문은 원문 유지).
- **사실 / 추정 / 미확인 구분**: 실측하지 않은 값은 `미확인`, 추론은 `추정`으로 명시한다.
- 실행하지 않은 코드나 테스트를 통과했다고 보고하지 않는다.

## 1. 로봇 및 Pi 절대 안전 규약
1. **팔 이동·Pi 서버 제어 전 사용자 명시 승인 필수**: 팔을 움직이거나 Pi 로봇 서버(`5560`)·카메라 서버(`5558`)를 시작/중지/재시작하기 전에 반드시 사람에게 먼저 묻는다.
2. **기존 팀 저장소 읽기 전용 유지**: `/Users/kapr/Projects/University/dofbot/` 아래 `dofbot-team/`, `wt/*`는 참고용 원본으로만 읽고 직접 수정하지 않는다. 새 모듈화·실험 작업은 `/Volumes/KAPR/Dofbot_LKW/`에서만 수행한다.
3. **단일 I2C 점유**: 서보는 한 번에 한 프로그램만 연다. 카메라는 통일 카메라 서버(`5558`)를 경유한다.
4. **Pi 코드 Python 3.8 호환**: Pi 5 실환경은 Python 3.11이지만 팀 규약상 Pi 실행 코드(`hw_client`의 서버측 확장 등)는 Python 3.8 문법을 지킨다. 맥북(`src/dofbot_hybrid/`)은 `/Users/kapr/Projects/University/dofbot/.venv/bin/python` (Python 3.12)을 사용한다.
5. **하드코딩 금지**: 관절 한계·색종이 좌표·카메라 보정·안전 여유는 모두 `configs/*.json`에서 읽고, 숫자 출처를 함께 남긴다.

## 2. exFAT 외장 드라이브 규칙 (`/Volumes/KAPR`)
- `/Volumes/KAPR`는 **exFAT** 파일시스템이다.
  - **심볼릭 링크(`ln -s`) 금지**: 반드시 실제 파일을 복사한다.
  - **Python `.venv` 생성 금지**: 기존 APFS `.venv` (`/Users/kapr/Projects/University/dofbot/.venv`)를 사용한다.
  - **AppleDouble(`._*`) 정리**: macOS가 exFAT에 생성하는 `._*` 파일이 LeRobot `parquet` 로더나 `unittest`를 깨뜨릴 수 있다(2026-12-05 A100 실측). `tar` 생성 시 `COPYFILE_DISABLE=1`을 쓰고, 데이터셋·테스트 전 `._*`를 제거한다.

## 3. 외부 에이전트 병렬 subchat 규약 (`hc`)
- 병렬 작업은 일회성 CLI보다 Herdr(`hc`) **interactive 대화 세션**을 표준으로 열어 사용자가 언제든 `hc attach <이름>` 또는 `hc send <이름>`으로 이어서 대화할 수 있게 한다:
  - 표준 런처: `scripts/spawn_subchat.sh <codex|claude> <이름> [초기 프롬프트]`
  - 단발성 읽기 전용 검토만 필요할 때는 `scripts/run_advisor.sh`를 사용한다.
- subchat 호출 프롬프트에는 반드시 **"읽기 전용 원본 보존(`/Users/kapr/Projects/University/dofbot`), 쓰기는 `/Volumes/KAPR/Dofbot_LKW` 전용, Pi(`169.254.10.10`) 및 로봇팔 승인 없이 접속 금지"**를 포함한다.

## 4. 핵심 문서 맵
- [`README.md`](README.md): 전체 개요, 하이브리드 아키텍처, D-7 로드맵
- [`docs/CONVENTIONS.md`](docs/CONVENTIONS.md): 폴더 구조, 네이밍, 코드 주석, 문서·실험 로그 규칙
- [`docs/RULE_MAPPING.md`](docs/RULE_MAPPING.md): 기존 `wt/integ2`(12/06) 및 `wt/real`(12/07) 규칙 1:1 매핑
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): 하이브리드 제어·비전·VLA 아키텍처
- [`docs/DATA_AND_VLA.md`](docs/DATA_AND_VLA.md): 고속 실기 데이터 수집, Colab A100/Vast H100 학습, M4 Pro MPS 추론

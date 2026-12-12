# Dofbot_LKW — DOFBOT 재활용 분리수거 실기 워크스페이스

> **Physical AI 6조 (Dofbot 분리수거 과제)**: 기존 팀 저장소(`dofbot-team`, `wt/integ2`)에서 검증된 안전·카메라·비전 자산을 이어받았다. 그 위에 연속 피치 IK, YOLO·CLIP·SAM3 비전, 물체별 집기 규칙을 새로 짠 외장 SSD(`exFAT`) 작업 공간이다.
> 공개 저장소: <https://github.com/kyowon1108/dofbot_recycle_task> (기본 브랜치 `feat/fast-yolo-clip-task12`)

## 현재 상태 (2026-12-12 기준, 시험 2026-12-14)

- **과제**:
  - Test1은 우리 물체, Test2는 다른 조 물체로 치른다.
  - 3물체 또는 6물체를 각 색종이(종이=파랑, 비닐=초록, 플라스틱=주황)로 옮긴다.
  - 시간은 물체당 1분이고, 사람 개입은 금지다.
- **실기 본선 경로**: 규칙 기반 Oracle 실행기(System 1-A)를 쓴다. 초기 설계의 SmolVLA/ACT 학습 정책(System 1-B)은 본선 판 루프에 연결돼 있지 않다.
- **인식 경로**: Task1과 Test2가 다르다. 자세한 내용은 [docs/ARCHITECTURE.md 5절](docs/ARCHITECTURE.md#5-현행-실기-파이프라인-2026-12-12-기준)에 있다.
  - Task1(기본): YOLO v14c(`seg26m_v14_kindpose_best.pt`, 재질+종류·자세 11클래스)와 Task1 물체 규격 보정을 쓴다.
  - Test2(`--test2`):
    - YOLO가 1차로 찾고, YOLO가 놓친 나머지는 SAM3 `object` 분할로 찾는다.
    - 재질은 OpenAI CLIP(ViT-B-16, 4뷰 TTA) **단독**으로 판정한다.
    - 형상이 Task1 물체와 같으면 그 물체의 집기 규칙을 그대로 쓴다.
- **SAM3 원격 서버**: 설정에 적힌 순서대로(1순위 Colab L4 터널 `scripts/sam3_colab_up.sh`, 2순위 diglab GPU) 상태를 물어 처음 응답한 서버를 쓴다. 둘 다 응답이 없으면 맥북 MPS, 그다음 YOLOE로 넘어간다.
  - 실측 왕복 중앙값: Colab L4 0.87초(2026-12-13), diglab 0.85초·Colab T4 1.13초(2026-12-12).
  - 실기 전에 `scripts/sam3_colab_up.sh`를 먼저 실행한다(Drive 승인은 사람이 누른다).
- **최근 실기(2026-12-12, 사실)**:
  - Test2 단일 물체 성공 사례: 작은 야쿠르트 23초, 큰 초록 병 23초, 흰 병 23초.
  - 규격 밖 과자 종이상자(약 22cm): 재질은 종이로 맞혔지만, 놓은 뒤 상자가 색종이 밖에 세워진 채 남아 실패했다. 규격 밖 물체라 집기·놓기는 조정하지 않는다.

## 빠른 시작

```bash
# 기존 APFS 가상환경 사용 (외장 exFAT에 venv 생성 금지)
PY=/Users/kapr/Projects/University/dofbot/.venv/bin/python
cd /Volumes/KAPR/Dofbot_LKW

# 1) 오프라인 테스트 (Pi/팔 접속 없음). exFAT의 ._* 파일이 수집을 깨므로 먼저 지운다.
COPYFILE_DISABLE=1 /usr/bin/find . -path ./.git -prune -o -name '._*' -delete
env -u http_proxy -u HTTP_PROXY -u HTTPS_PROXY -u https_proxy PYTHONPATH=src:tests \
  HF_HOME=/Users/kapr/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  $PY -m pytest -q -p no:cacheprovider tests/
#    2026-12-12 기준선: golden 스냅샷 테스트 5개만 실패하고 나머지는 통과(이 5개 말고 새 실패가 생기면 회귀)

# 2) 실기 1판 (사람 승인 후에만. 팔이 움직인다)
env -u http_proxy -u HTTP_PROXY -u HTTPS_PROXY -u https_proxy PYTHONPATH=src \
  HF_HOME=/Users/kapr/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  $PY -u scripts/run_real_round.py --approved [--test2] --n-objects 3

# 3) 실시간 대시보드 (로컬 + Tailscale)
$PY scripts/run_dashboard.py --host 0.0.0.0 --port 8795

# 4) 병렬 subchat / 읽기 전용 자문
scripts/spawn_subchat.sh codex vlm-chat "주제"
scripts/run_advisor.sh codex "docs/ARCHITECTURE.md 검토"
```

## 실기 산출물 위치

| 경로 | 내용 |
|---|---|
| `logs/real_*.log` | 실기 1판 콘솔 로그 |
| `logs/round_decisions/<round_id>.json` | 판 결정 기록: `attempts[]`(인식·재질·선택·파지·놓기·실행·확인), `scans[]`, 실패·폴백 |
| `datasets/real_raw/<시각>_<재질>/frames.pkl` | 시도별 10Hz 관절·명령·리본/손목 JPEG |
| `experiments/YYYYMMDD_<주제>/` | 실험 보고서와 평가 스크립트(대용량 산출물은 git에 넣지 않음) |

## 문서 목록

- [AGENTS.md](AGENTS.md): 에이전트 공용 규약, 로봇 안전, exFAT 규칙
- [docs/CONVENTIONS.md](docs/CONVENTIONS.md): 폴더, 코드 주석, 문서, 실험 로그, 테스트 규약
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): 초기 하이브리드 설계, 모듈 지도, **현행 실기 파이프라인(5절)**
- [docs/OOP_PIPELINE_DESIGN_V2.md](docs/OOP_PIPELINE_DESIGN_V2.md): 실기 판 7단계 객체와 결정 기록 형식
- [docs/OOP_PIPELINE_DESIGN.md](docs/OOP_PIPELINE_DESIGN.md): 객체지향 재구성 원본 설계서(규칙 1:1 대응표)
- [docs/RULE_MAPPING.md](docs/RULE_MAPPING.md): `wt/integ2`(12/06)와 `wt/real`(12/07) 규칙 매핑
- [docs/DATA_AND_VLA.md](docs/DATA_AND_VLA.md): 실기 데이터 수집과 SmolVLA/ACT 학습·추론(본선 미연결)

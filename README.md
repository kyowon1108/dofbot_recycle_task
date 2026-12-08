# Dofbot_LKW — 하이브리드 분리수거 로봇팔 워크스페이스

> **Physical AI 6조 (Dofbot 분리수거 과제)** — 기존 [`dofbot-team` / `wt/integ2`](file:///Users/kapr/Projects/University/dofbot/wt/integ2)의 검증된 안전·카메라·비전 자산을 계승하면서, **과도한 규칙 분기를 다이어트**하고 **고속 실기 데이터 수집 + SmolVLA/ACT (Colab A100/H100 학습, M4 Pro MPS 추론)**를 결합하기 위한 외장 SSD(`exFAT`) 독립 작업 공간이다.

## 현재 목표 (2026-12-07 ~ 12-14 시험)

1. **환경 고정 + 5cm 색종이 규격 적용**: 반경 23cm 호, 5×5cm 색종이(`paper/vinyl/plastic`) 중심 판정으로 전환.
2. **연속-피치 통합 IK**: 기존 6개 집기 모드(`vtop/top/side/low/flat/lying`)를 거리·요청 기반 단일 연속 피치 탐색(`solve_continuous_pitch`)으로 통합하고, 12/07 손 교시 2자세를 프로필로 분리 관리.
3. **하이브리드 + 고속 데이터 공장**:
   - **System 2**: 리본 YOLO v10 (+ Test 2 미지 물체 대응 로컬 VLM 보강 훅)
   - **System 1-A**: 연속-피치 IK + 5cm 중심 놓기 + 3D 안전 게이트 (본선 안전망 & 10Hz Oracle 데이터 생성)
   - **System 1-B**: Colab A100/H100 학습 → M4 Pro 48GB MPS에서 SmolVLA / ACT 추론

## 빠른 시작 (오프라인 검증)

```bash
# 기존 APFS 가상환경 사용 (외장 exFAT에 venv 생성 금지)
PY=/Users/kapr/Projects/University/dofbot/.venv/bin/python

# 1) 단위 테스트 (Pi/팔 접속 없이 기구학·5cm 놓기 검증)
PYTHONPATH=/Volumes/KAPR/Dofbot_LKW/src $PY -m unittest discover -s /Volumes/KAPR/Dofbot_LKW/tests -v

# 2) SmolVLA base 다운로드 (models/smolvla_base)
HF_HOME=/Volumes/KAPR/Dofbot_LKW/models/hf_cache $PY /Volumes/KAPR/Dofbot_LKW/scripts/download_smolvla.py

# 3) interactive 병렬 subchat 열기 (Codex / Claude 대화형)
/Volumes/KAPR/Dofbot_LKW/scripts/spawn_subchat.sh codex vlm-chat "Test 2 로컬 VLM 논의"
/Volumes/KAPR/Dofbot_LKW/scripts/spawn_subchat.sh claude data-chat "옵션 3 데이터 논의"

# 4) 단발성 읽기 전용 자문
/Volumes/KAPR/Dofbot_LKW/scripts/run_advisor.sh codex "docs/RULE_MAPPING.md와 src/dofbot_hybrid/kinematics.py 검토"

# 5) Toss 스타일 실시간 대시보드 (로컬 + Tailscale)
$PY /Volumes/KAPR/Dofbot_LKW/scripts/run_dashboard.py --host 0.0.0.0 --port 8795
```

## 문서 목록

- [AGENTS.md](AGENTS.md) — 에이전트 공용 규약·로봇 안전·exFAT 규칙
- [docs/CONVENTIONS.md](docs/CONVENTIONS.md) — 폴더·코드 주석·문서·실험 로그 규약
- [docs/RULE_MAPPING.md](docs/RULE_MAPPING.md) — `wt/integ2`(12/06) · `wt/real`(12/07) 규칙 1:1 매핑
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 하이브리드 제어·비전·VLA 구조도
- [docs/DATA_AND_VLA.md](docs/DATA_AND_VLA.md) — 실기 고속 데이터 수집 & A100/H100 학습 & M4 Pro MPS 추론

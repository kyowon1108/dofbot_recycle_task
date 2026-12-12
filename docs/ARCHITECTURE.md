# 하이브리드 아키텍처 설계 (`ARCHITECTURE.md`)

## 1. 설계 철학

- **고정 환경 + 규칙 다이어트 + AI(VLM/VLA)의 적재적소 결합**
- [`[PhysicalAI]_10.VLA1.pdf`](../../study/[PhysicalAI]_10.VLA1.pdf) (π0.5/π0.7 HL/LL 분리)와 교수님 수업 가이드("VLM에서 필요한 정보만 뽑아 사후처리/제어와 결합", "다물체 경로 충돌·Shortcut Learning 원인 분석")를 반영한다.
- **절대 원칙**: 충돌/안전/180초 예산 제어는 수학적 안전 게이트(`safety.py`)가 보증하고, 비전 일반화와 연속 동작 학습은 VLM / SmolVLA / ACT가 담당한다.

## 2. 전체 계층 구조

```mermaid
flowchart TD
    CAM["리본(5558) + 손목(5558) + 관절 상태(5560)"] --> SYS2
    subgraph SYS2["System 2: 인식 및 작업 분해 (판 시작 / 물체 단위)"]
        YOLO["YOLO v10 (models/yolo/seg26m_v10_best.pt)"] --> VLM["선택 2단 보강: 로컬 VLM (Test 2 미지 물체)"]
        VLM --> PLAN["남은 물체 중 안전·거리 우선 1개 선택 + 프롬프트/목표 생성"]
    end

    PLAN -->|"모드 A: 단순 통합 규칙 (Oracle / 본선 안전망)"| SYS1A
    PLAN -->|"모드 B: 학습 정책 (SmolVLA / ACT on M4 Pro MPS)"| SYS1B

    subgraph SYS1A["System 1-A: 연속-피치 IK + 5cm 중심 놓기"]
        IK["kinematics.solve_continuous_pitch (수직↔비스듬↔정면)"] --> PLACE["placement.plan_center_drop (J1 극좌표 우선 + 5cm 중심)"]
    end

    subgraph SYS1B["System 1-B: VLA 비동기 추론 (M4 Pro MPS)"]
        VLA["vla_runner (SmolVLA 450M ~252ms / ACT 52M ~15ms)"] --> CHUNK["Action Chunk 50/100 (10Hz)"]
    end

    SYS1A --> GATE["safety.py 안전 게이트 (이웃 원기둥·베이스·바닥·어깨부하)"]
    SYS1B --> GATE
    GATE --> HW["hw_client.py (Pi /stream & /joints)"]
    HW -->|"10Hz 자동 녹화 (사람 손 없음)"| DATA["collector.py → datasets/lerobot"]
```

## 3. 핵심 개선 3가지 (기존 `wt/integ2` 대비)

1. **6모드 분기 → 연속 피치 통합 IK (`kinematics.py`)**:
   - 기존: `vtop / top / side / low / flat / lying` 6갈래로 분기되어 예외마다 코드가 불어남.
   - 개선: `solve_continuous_pitch(x, y, z, preferred_mode="auto")`가 목표 반경과 상황에 맞춰 수직(`0~25°`), 비스듬(`25~55°`), 정면(`50~78°`) 연속 피치를 스윕해 관절 한계·바닥·어깨 부하가 최소인 해를 선택.
   - 12/07 손 교시 기준 `extended_unverified` 프로필을 별도로 분리해, 토크 ON 실측만 통과하면 26~28cm 외곽까지 확장 가능.
2. **15cm 발자국 격자 탐색 → 5cm 중심 놓기 (`placement.py`)**:
   - 5cm 색종이에 맞춰 **전 재질 중심 판정**으로 통일.
   - 집은 자세에서 J1만 색종이 중심으로 회전(극좌표 1순위)하거나 중심 좌표 IK로 바로 해결해 기존 `TIME_BUDGET` 병목 제거.
3. **고속 자동 데이터 공장 (`collector.py`) → SmolVLA / ACT (`vla_runner.py`)**:
   - System 1-A가 실기에서 3물체를 연속 분류하는 과정을 손 가림 없이 10Hz LeRobot v3.0 포맷으로 자동 녹화.
   - Colab A100(24h) / Vast H100에서 학습 후 M4 Pro 48GB MPS에서 실기 추론 검증.

## 4. 모듈 지도 (실기 1판 Oracle 실행기, 2026-12-08 단계별 분리)

`src/dofbot_hybrid/orchestrator.py`(약 2,100줄)를 동작 변경 없이 단계 모듈로 나눴다. 의존 방향은 한쪽뿐이다(순환 없음): 설정 → 포트 → 선택·계획 → 녹화 → 실행 → 1판 → 파사드.
`orchestrator.py`는 옛 공개·비공개 이름을 전부 다시 내보내므로 `from dofbot_hybrid.orchestrator import ...`와 `python -m dofbot_hybrid.orchestrator`는 그대로 동작한다.
아래 명령의 `$T` = `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $PY -m pytest -q -p no:cacheprovider` (`$PY` = 맥 `.venv` Python 3.12).

| 단계 | 모듈 파일 | 주요 함수 | 시험 파일 | 빠른 pytest 명령 |
|---|---|---|---|---|
| 0. 설정·상수 | `orch_settings.py` | `load_orchestrator_settings`, `close_angle_for_width`, `finger_gap_cm`, 계획·실행 전역 상수 | `test_stage_plan.py` (집게 각) | `$T tests/test_stage_plan.py -k "GripperOpenAngle or close_angle"` |
| 팔·카메라 포트 | `arm_ports.py` | `MoveAck`, `HardwareArm`, `HardwareFrames`, `SimulatedArm` | `test_arm_ports.py` | `$T tests/test_arm_ports.py` |
| 1. 비전 선택 | `stage_select.py` | `select_candidates`(`_resolve_materials` → `_rank_by_blocking` → 정렬), `on_sheet`, `object_obstacle` | `test_stage_select.py` | `$T tests/test_stage_select.py` |
| 2·3. 집기·놓기 계획 | `stage_plan.py` | `plan_pick`(`_select_spec` → IK 후보 → `_plan_close_path` → `_solve_pregrasp` → 놓기 → `_check_pick_segments` → `_assemble_steps`), `plan_reposition`, `move_ms` | `test_stage_plan.py` | `$T tests/test_stage_plan.py` |
| 녹화(10Hz) | `recording.py` | `RecordStats`, `_PhaseTicker`, `rec_start`, `rec_finish` | `test_round_runner.py` (녹화 격리) | `$T tests/test_round_runner.py -k "record or hanging"` |
| 4. 실행 | `stage_execute.py` | `PickExecutor.execute`, `_execute_sequential`, `_execute_fast_hw`(`_fast_approach` → `_fast_grasp` → `_fast_lift` → `_fast_carry` → `_fast_drop` → `_fast_retreat`), `_StepRunner` | `test_stage_execute.py`, `test_move_faults.py` | `$T tests/test_stage_execute.py tests/test_move_faults.py` |
| 5. 1판 반복 | `round_runner.py` | `OracleOrchestrator.run_round`(`_round_candidates` → `_plan_first_feasible` → `execute` → `_record_outcome`) | `test_round_runner.py` | `$T tests/test_round_runner.py` |
| 파사드·CLI | `orchestrator.py` | 옛 이름 재수출, `build_hardware_orchestrator`, `live_map_vision`, `main` | 위 6개 전체 | `$T tests/test_stage_*.py tests/test_round_runner.py tests/test_move_faults.py tests/test_arm_ports.py` |

시험 공용 장면·모의 세계·녹화기·기반 클래스는 `tests/_orch_helpers.py`에 있다. `mock.patch`는 파사드(`dofbot_hybrid.orchestrator.X`)가 아니라 **쓰는 모듈 경로**(예: `dofbot_hybrid.round_runner.plan_pick`, `dofbot_hybrid.stage_execute.check_pose`)를 겨눠야 효과가 있다.

# 하이브리드 아키텍처 설계 (`ARCHITECTURE.md`)

> 1~3절은 2026-12-07 초기 설계, 4절은 2026-12-08 모듈 분리 기록이다. **지금 실기 본선에서 쓰는 경로는 [5절](#5-현행-실기-파이프라인-2026-12-12-기준)** 에 있다. 초기 설계의 System 1-B(SmolVLA/ACT)는 실기 판 루프에 연결돼 있지 않다(`run_real_round.py`·`round_runner.py`가 `vla_runner`를 쓰지 않음, 2026-12-12 코드 확인).

## 1. 설계 철학

- **고정 환경 + 규칙 다이어트 + AI(VLM/VLA)의 적재적소 결합**
- [`[PhysicalAI]_10.VLA1.pdf`](../../study/[PhysicalAI]_10.VLA1.pdf) (π0.5/π0.7 HL/LL 분리)와 교수님 수업 가이드("VLM에서 필요한 정보만 뽑아 사후처리/제어와 결합", "다물체 경로 충돌·Shortcut Learning 원인 분석")를 반영한다.
- **절대 원칙**: 충돌/안전/180초 예산 제어는 수학적 안전 게이트(`safety.py`)가 보증하고, 비전 일반화와 연속 동작 학습은 VLM / SmolVLA / ACT가 담당한다.

## 2. 전체 계층 구조 (초기 설계, 2026-12-07)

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

## 5. 현행 실기 파이프라인 (2026-12-12 기준)

한 판은 `scripts/run_real_round.py`에서 시작한다. 판 루프(`round_runner.OracleOrchestrator`)는 아래 순서를 물체마다 되풀이한다. 판 시간 한도는 물체당 60초 × 물체 수다(`configs/task_spec.json`). 단계 객체와 결정 기록 형식은 [OOP_PIPELINE_DESIGN_V2.md](OOP_PIPELINE_DESIGN_V2.md)에 있다.

```mermaid
flowchart LR
    CAM["리본 카메라 1장<br/>(5558)"] --> DET{"--test2?"}
    DET -->|아니오| T1["Task1: YOLO v14c<br/>+ Task1 물체 규격 보정"]
    DET -->|예| T2["Test2: YOLO 1차 → SAM3 잔여<br/>→ CLIP 재질 단독"]
    T1 --> SEL["대상 선택<br/>(색종이 막힘 사슬 우선)"]
    T2 --> SEL
    SEL --> PLAN["집기·놓기 계획<br/>(물체별 규칙 + IK 쌍 탐색 + 안전 게이트)"]
    PLAN --> EXE["실행(고속 /stream)<br/>+ 재파지 1회"]
    EXE --> VER["도착 검증<br/>(원래 자리 비움 + 색종이 위 재검출)"]
    VER --> SEL
```

### 5.1 인식: Task1과 Test2의 갈림

| 항목 | Task1(기본, `proposal_backend=yolo`) | Test2(`--test2`, `test2_proposal_backend=yolo_clip`) |
|---|---|---|
| 위치·분할 | YOLO v14c `models/yolo/seg26m_v14_kindpose_best.pt` (재질+종류·자세 11클래스) | 같은 YOLO가 1차로 찾고, YOLO가 놓친 나머지를 SAM3 `"object"` 분할(`perception/sam3_proposer.py`)로 찾음 |
| 재질 | YOLO 클래스 + Task1 사진첩 관문(`perception/task1_gate.py`, CLIP 이미지 유사도) | OpenAI CLIP `ViT-B-16-quickgelu` **단독**(`siglip2_judge.py`, 4뷰 회전 TTA, `softmax_sum`, OOD 합 ≥ 0.65면 `other`) |
| 자세 | YOLO 클래스, 컵은 3D 맞춤과 윗면 명암으로 세움·뒤집힘 판정(`cup_posture.py`) | YOLO 클래스를 최종으로 씀(`test2_single_judge.yolo_posture_final`) |
| 치수 | Task1 물체 규격표 | 치수 자유 3D 직육면체 맞춤(`perception/free_box_fit.py`), 종이팩은 크기 후보표로 고정 |
| 집기 규칙 | 물체 이름별 규칙(`task1_mujoco_policy.py`, `configs/task1_mujoco_proposed.json`) | 형상이 같은 Task1 규칙을 빌려 씀(`test2_shape_to_task1_rules`: 종이 상자→`paper_pack`, 과자봉지→`chocopie`, 병→`yakult`) |

Test2 한 판정자 원칙(`configs/vision.json` `test2_single_judge`, 2026-12-12 사용자 지시)에 따라 질문마다 판정자를 하나만 둔다. 위치는 YOLO(+SAM3), 재질은 CLIP, 자세는 YOLO, 치수는 기하가 맡는다. 보조 분류기(latent), 선택 단계의 VLM 재판정, 교정 기억(`clip_correction_memory`)은 Test2에서 꺼져 있다(`yolo_clip_detector_judgment_final`).

**Test2 CLIP 판정 보강(2026-12-12)**:
- **재질 문구**: 과제 PDF 6종의 특징을 일반 문구로 썼다(상표명 제외). 모델별 문구 교체는 `siglip2_judge.models.openai_clip.id_bucket_phrases_patch`에 둔다. **이 묶음 안의 키는 모두 실제 버킷 이름이어야 한다.** 근거 메모(`_..._basis`) 키를 넣으면 판정기 생성이 실패하므로, 메모는 한 단계 바깥에 둔다(`tests/test_snack_bag_size_guard.py`가 실제 설정 로드를 검사).
- **과자봉지 크기 검사**(`test2_snack_bag_size_guard`): 과제 PDF가 과자봉지를 "초코파이 이하"로 정의한다. 그래서 비닐 과자봉지로 본 물체의 긴 변이 17cm를 넘으면 종이 상자(누움)로 바꾼다. 17cm는 우리 초코파이 33회 실측 최대 13.2cm와 비닐 묶음 최대 16.1cm 위로 잡은 값이다. 근거는 `experiments/20261212_paperbox_clip/`에 있다.
- **SAM3 색종이 오검출 제외**: SAM3 제안 마스크가 어느 색종이든 50% 넘게 걸치면 버린다(`sam3_sheet_overlap_max`).

**SAM3 원격 서버**(`configs/vision.json` `yolo_clip_fastpath.sam3.endpoints`, 2026-12-13 사용자 지시 "L4 빌려서 사용하고 둘 다 선택지로"):
- 후보를 적힌 순서대로 `/health`에 물어 처음 응답한 서버를 쓴다(`probe_timeout_s` 1.5초).
  1. Colab L4: `scripts/sam3_colab_up.sh`가 세션·Drive·서버·SSH 터널을 올리고 `127.0.0.1:8767`로 연결한다. 2026-12-13 실측 왕복 중앙 0.87초(GPU 추론 0.26초). 가중치는 Google Drive `MyDrive/LKW_dofbot/sam3`에 있고, Drive 마운트는 세션마다 사람이 승인해야 한다.
  2. diglab-ub22 GPU(Tailscale) `tools/sam3_remote/sam3_server.py`. 2026-12-12 실측 왕복 0.66~0.85초.
- 쓰던 서버가 호출 중 실패하면 나머지 후보를 물어 살아 있는 쪽으로 한 번 더 보낸다. 그것도 안 되면 그 호출은 맥북 MPS로 가고, 원격은 60초(`reprobe_interval_s`) 건너뛴 뒤 다시 묻는다.
- 원격이 실패한 뒤 판 마감까지 4초(`min_deadline_s`)가 안 남았으면 MPS를 기다리지 않고 YOLOE로 넘어간다.
- 실행 순서: `scripts/sam3_colab_up.sh`를 실기보다 먼저 실행한다. 예열 결과의 `sam3_backend`가 `remote`인지 확인한다.
- 폴백: 후보가 모두 응답하지 않으면 원격을 건너뛰고 맥북 MPS(약 2.7초)로 간다. 그것도 실패하거나 마감 여유가 4초 미만이면 YOLOE로 넘어간다.
- 참고: Colab T4는 2026-12-12 실측 중앙값 1.13초였다(기록 파일 없음, 당시 세션 보고값). L4 측정 기록은 `experiments/20261213_sam3_l4_bench/`에 있다.

### 5.2 선택·계획·실행

- **대상 선택**(`stage_select.py`, `sheet_blocking.py`):
  - 목적지 색종이를 막고 있는 물체를 먼저 집는다(막힘 사슬).
  - 두 물체가 서로의 색종이를 막으면, 둘 다 50% 넘게 덮였을 때만 한쪽을 빈자리로 대피시킨다.
  - 세운 물체를 누운 물체보다 먼저 집는다.
- **집기 계획**(`stage_plan.py`, `ik_pair_solver.py`, `grasp_strategy.py`):
  - 물체별 규칙 후보를 연속 피치 IK로 풀고, 안전 게이트를 통과한 첫 후보를 쓴다. 안전 게이트는 바닥(몸체 1.0cm, 패드 0.2cm), 이웃 물체 원기둥, 베이스, J3·J4 여유 1.2°를 본다.
  - 막히면 다른 전략을 거쳐 `extended_verified` 프로필 순서로 폴백한다.
- **주요 집기 규칙(2026-12-12)**:
  - **제자리 닫기**(`close_in_place`): 플라스틱·비닐·종이 모두 닫는 동안 팔을 움직이지 않고 집게만 닫는다.
  - **세운 야쿠르트**: 비스듬히 감싸 쥐는 패드 높이를 병 높이에 비례시킨다(`ref_height_cm` 8.5cm 기준). 작은 병(5.65cm)이 빈손 닫힘으로 놓치는 것을 막는다.
  - **세운 종이팩**: 집게 축이 팩 세로 중심축을 지나게 감싼다(`pack_axis_grasp.py`).
  - **누운 물체 놓기**: 색종이 바로 위 높이에서 집게를 활짝 연다.
- **실행**(`stage_execute.py`):
  - Pi `/stream` 고속 경로로 접근→집기→들기→운반→놓기→후퇴를 이어서 보낸다.
  - 집기에 실패하면 물체당 60초 예산 안에서 1회 재파지한다.
  - 판 남은 시간이 20초 미만이면 새 집기를 시작하지 않는다(엔드게임 보호).
- **도착 검증**(`run_real_round.py`): 원래 자리가 비었고 목적지 색종이 위에서 같은 재질이 다시 검출되면 성공으로 기록한다.

### 5.3 알려진 한계 (2026-12-12)

| 항목 | 상태 |
|---|---|
| 과제 규격 밖 긴 상자(약 22cm) | 재질 판정은 맞는다. 끝을 잡고 높이서 놓으면 색종이 밖에 서 버린다(실기 1회, 사실). 규격 밖 물체라 집기는 조정하지 않음(사용자 결정) |
| 위에서 본 한 장의 상자 치수 | 넓고 납작한 상자와 좁고 높은 상자가 같은 윤곽이라 구분이 모호하다(치수 자유 맞춤 동률 해 여러 개) |
| 비닐 경로 거부 흔들림, 종이팩 넘어짐, 첫 계획 지연, 세운 피크닉 팩을 누움으로 봄 | 관찰됨, 미해결 |
| 붙어 있는 물체 | 서로 막는 경우 분리에 시간이 더 든다(6물체 실기 관찰) |

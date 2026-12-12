# 고속 데이터 수집 & Colab/H100 학습 & M4 Pro MPS 추론 가이드 (`DATA_AND_VLA.md`)

> **상태(2026-12-12)**: 이 문서의 SmolVLA/ACT 경로는 시험 본선에 연결돼 있지 않다. 실기 판은 규칙 기반 Oracle 실행기로 돌고([ARCHITECTURE.md 5절](ARCHITECTURE.md#5-현행-실기-파이프라인-2026-12-12-기준)), 실기 녹화(`datasets/real_raw/*/frames.pkl`, 10Hz 관절·명령·리본/손목 JPEG)는 아래 형식으로 계속 쌓인다. Colab은 2026-12-12에 SAM3 원격 추론 예비 서버(T4)로도 시험했다. 결과는 ARCHITECTURE 5.1에 있다.

## 1. 데이터셋 규격 (LeRobot v3.0 호환)

기존 `dofbot-team/data/lkw/lerobot/sim_small_v1` (`336` 에피소드, `115,946` 프레임, `10fps`)과 호환되도록 스키마를 통일한다:
- `observation.state`: `float32[6]` (서보 6축 각도 `deg`: `j1_base..j6_gripper`)
- `action`: `float32[6]` (목표 관절 각도 `deg`)
- `observation.images.top`: 리본 카메라 (학습용 리사이즈 `240×320` 또는 `480×640`)
- `observation.images.wrist`: 손목 카메라 (`240×320` 또는 `480×640`)
- `task`: 표준 자연어 지시문 (`configs/task_spec.json` 기준)
  - `"pick up the paper ball and put it in the blue sheet"`
  - `"pick up the vinyl bag and put it in the green sheet"`
  - `"pick up the yakult bottle and put it in the orange sheet"`

## 2. 고속 실기 데이터 수집 전략 (Shortcut Learning 방지)

| 수집 모드 | 장점 | Shortcut Learning 주의사항 |
|---|---|---|
| **Oracle 자동 수집** (`collector.py` + System 1-A) | 사람 손이 화면에 전혀 안 찍힘, 10Hz 일정 품질, 1~2시간에 100+ 에피소드 확보 가능 | 배치 다양성(반지름 10~23cm 전 영역, 야쿠르트 서/누움, 3물체 동시 공존)을 의도적으로 섞어야 위치 암기 방지 |
| **조이스틱/원격 텔레옵** | 비닐/종이 변형 등 사람 감각 반영 | 시작 시 팔/배경 조명 고정, 실패·회복 구간을 분리 저장 |
| **손 교시 (`LKW_hand_guide`)** | IK/도달 한계 탐색용으로 최상 | **사람 팔이 위 카메라에 찍히므로 그대로 VLA 학습 데이터로 쓰면 안 됨** (IK 참조값 도출 전용) |

## 3. SmolVLA 체크포인트 및 M4 Pro 48GB MPS 실측 참고

- **사전학습 베이스**: `lerobot/smolvla_base` → 외장 드라이브 `models/smolvla_base/`에 저장.
- **카메라 매핑 (`rename_map`)**: SmolVLA는 `observation.images.camera1`, `camera2`를 기대하므로 학습·추론 시 `top → camera1`, `wrist → camera2`로 매핑한다(`camera3`은 빈 카메라 마스크).
- **M4 Pro 48GB MPS 추론 지연** (`dofbot-team/members/LKW/colab/README.md` 2026-12-05 실측):
  - **ACT (52M)**: 100-step chunk `14.7ms` (중앙) / `15.8ms` (최대), `select_action` `0.8ms`
  - **SmolVLA (450M)**: 50-step chunk `252ms` (`empty_cameras=1` 시 `316ms`), `select_action` `1.9ms`
- **실행 환경 주의**: 현재 로컬 `.venv`에는 `lerobot 0.6.1`이 설치되어 있고, Colab 학습 스크립트는 `lerobot[smolvla,dataset]==0.7.0`을 기준으로 한다. M4 Pro에서 `SmolVLAPolicy` 추론을 돌릴 때는 `lerobot 0.7.0` 전용 venv(APFS 내부 권장)를 쓰거나, `vla_runner.py`의 버전 호환 어댑터를 사용한다.

## 4. Colab A100 / Vast.ai H100 학습 흐름

1. **로컬 패키징 (exFAT AppleDouble 방지 필수)**:
   ```bash
   find /Volumes/KAPR/Dofbot_LKW/datasets/lerobot/real_v1 -name '._*' -delete
   COPYFILE_DISABLE=1 tar -cf /Volumes/KAPR/Dofbot_LKW/datasets/real_v1.tar -C /Volumes/KAPR/Dofbot_LKW/datasets/lerobot real_v1
   ```
2. **A100/H100 학습 (`scripts/train_smolvla_colab.py`)**:
   - 연기 테스트: `--policy smolvla --data /content/real_v1.tar --smoke` (200 steps)
   - 본 학습 (SmolVLA, 흔들림 증강 기본): `--policy smolvla --data /content/real_v1.tar --aug-preset dofbot_shake --steps 20000 --batch 64` (A100 약 4시간 추정, H100 더 빠름)
   - 비교 학습 (ACT): `--policy act --data /content/real_v1.tar --aug-preset dofbot_shake --steps 30000 --batch 64`
3. **체크포인트 회수**: 학습 완료 체크포인트를 `/Volumes/KAPR/Dofbot_LKW/models/checkpoints/`로 내려받아 `vla_runner.py` + `safety.py` 게이트로 M4 Pro MPS 실기 테스트.

## 5. 카메라 흔들림 · 외란(Variation / Domain Randomization) 대응 설계 (`vla_augment.py`)

모터 가감속 시 리본 아치·손목 브라켓 진동과 조명 변화를 학습에 반영하기 위해 **온라인 + 오프라인 + 수집** 3계층으로 변형을 적용한다:

1. **온라인 학습 증강 (`train_smolvla_colab.py --aug-preset dofbot_shake`)**:
   - LeRobot 내장 `ImageTransformsConfig` 기반 `RandomAffine(±4°, ±4% shift)`, `RandomPerspective(0.06)`, `MotionBlur(3..9)`, `GaussianNoise`, `ColorJitter(brightness/contrast/saturation, hue ±0.02 제한)`, `GammaCorrection`, `RandomShadow`, `CoarseDropout`, `JPEGCompression` 조합.
   - **금지 규칙**: 좌우/상하 반전 금지(좌/우 색종이 기하 붕괴 방지), 과도한 `hue` 변경 금지(파랑·초록·주황 색종이 구분 보존).
2. **오프라인 물리 연동 에피소드 증강 (`build_option3_datasets.py --aug-copies 2 --aug-profile dofbot_shake`)**:
   - 각 프레임의 서보 명령 오차(`||action[t] - state[t]||`)와 관절 속도에 지수 감쇠(`decay=0.55`)를 적용해 모터가 움직이는 구간과 직후 잔진동 구간에 비례한 흔들림과 방향성 모션블러를 주입한다.
   - `top`(리본 아치, 약한 흔들림)과 `wrist`(손목 서보 직결, 더 큰 흔들림·투시·블러)를 차별화한다.
   - **DART 방식 상태 외란**: `observation.state`에만 J2 처짐 편향과 측정 노이즈를 넣고 `action`은 그대로 두어 복원 궤적을 학습하게 한다.
3. **실기 수집 시 물리적 다양화 병행**:
   - 물체 위치/자세(반지름 10~23cm 전 영역, 서/누움, 다물체 공존)와 속도 프로필(`slow`/`normal`), 실내 조명 변화를 섞어 원자료 자체의 분포를 넓힌다.

# 작업·폴더·코드 주석 규약 (`CONVENTIONS.md`)

## 1. 내부 폴더 규칙

| 경로 | 용도 | 수정·저장 원칙 |
|---|---|---|
| `configs/` | 단일 진실 출처 설정 (`task_spec.json`, `arm_limits.json`, `sheets_5cm.json`, `safety.json`, `calib/`) | 모든 물리 수치·임계값은 여기에 JSON으로 두고 근거(`_basis`)를 병기 |
| `src/dofbot_hybrid/` | 깔끔하게 모듈화된 파이썬 패키지 (`config`, `kinematics`, `safety`, `placement`, `vision_bridge`, `collector`, `vla_runner`, `hw_client`) | **사람 이름 접두사(`LKW_`) 금지**, 단일 책임 원칙, 순환 import 금지 |
| `scripts/` | 실행·다운로드·학습·자문 래퍼 스크립트 | CLI 인자로 경로/프로필 지정, 기본값은 외장 드라이브 내부 |
| `models/` | `yolo/`, `smolvla_base/`, `hf_cache/`, `checkpoints/` | 대용량 가중치와 캐시는 모두 여기에만 저장 |
| `datasets/` | `real_raw/`, `lerobot/` | `._*` AppleDouble 제거 후 패키징 |
| `tests/` | 오프라인 단위·계약 시험 (`test_*.py`) | 실제 Pi/로봇/카메라 없이 100% 재현 가능해야 함 |
| `experiments/` | 날짜·주제별 실험 보고서 (`YYYYMMDD_<topic>/README.md`) | 실행 명령·조건·실측 수치·판정·미확인 사항 필수 기록 |

## 2. 코드 주석 및 Docstring 규약

1. **모듈 최상단 Docstring**:
   - 모듈의 한 줄 목적, 입출력 단위(`cm`, `m`, `서보도`, `수직 기준 기울기`), 실행 환경(`Mac Python 3.12` / `Pi 3.8 호환`)을 명시한다.
2. **각도·좌표계 명시 (혼동 금지)**:
   - **좌표계**: 원점 = 베이스 회전축 아래 책상(아크릴판) 면, `+x` 오른쪽, `+y` 앞, `+z` 위 (함수 시그니처에 `_cm` 또는 `_m` 접미사로 단위 명시).
   - **기울기 각도**: `tilt_from_vertical_deg`는 **수직 아래 = `0°`, 수평 정면 = `90°`** (`arm_model2.py` 기준). 수평 아래 각도(`below_horizontal_deg = 90 - tilt_from_vertical_deg`)와 혼동하지 않는다.
   - **관절 각도**: `real_deg = servo_deg + servo_zero_offsets_deg`.
3. **물리 상수·임계값 주석**:
   - 모든 안전·기구학 상수 옆에 **`날짜 + 출처 + 상태(실측/추정/미확인)`**를 적는다.
   - 예: `# 2026-12-07 손 교시 실측 (토크 OFF, 토크 ON 처짐 미확인)`
4. **함수 Docstring**:
   - 인자 의미, 반환 구조, 실패 시 반환값(`None` 또는 `ValueError`)을 간결히 적는다.

## 3. 문서 작업 규약

- 보고서와 `experiments/*/README.md`는 항상 **결론 → 조건(커밋/프로필/설정) → 실측 표 → 한계/미확인 → 다음 행동** 순으로 작성한다.
- 기존 `wt/integ2`·`wt/real`의 수치를 인용할 때는 원본 파일 경로와 날짜를 함께 적는다.
- exFAT 위에서 생성된 `._*` 파일은 `find /Volumes/KAPR/Dofbot_LKW -name '._*' -delete` 또는 `dot_clean -m`으로 주기적으로 정리한다.

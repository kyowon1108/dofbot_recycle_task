# CLAUDE_OVERHAUL_SPEC — 파지·IK·운반·비전·TAMP·대시보드 OOP 전면 오버홀 명세서

작성일: 2026-12-10  
대상 브랜치: `feat/fast-yolo-clip-task12`  
기준 체크포인트: `8f7997b` (`astra6_grasp_ik_advice.md`, `astra6_vision_oop_advice.md`)

---

## 0. 절대 안전 및 호환성 제약 (위반 시 즉시 실패)

1. **실기·Pi·원본 저장소 접근 금지**
   - `169.254.10.10` (Pi), `:5560` (로봇 서버), `:5558` (카메라 서버)에 접속·실행·제어하지 말 것.
   - `/Users/kapr/Projects/University/dofbot` 읽기 전용 유지 (절대 수정 금지). 쓰기는 `/Volumes/KAPR/Dofbot_LKW/` 전용.
2. **exFAT (`/Volumes/KAPR`) 규칙**
   - 심볼릭 링크(`ln -s`) 생성 금지, `.venv` 생성 금지.
   - 기존 Python 3.12 가상환경 `/Users/kapr/Projects/University/dofbot/.venv/bin/python` 사용.
   - `pytest` 실행 전후 `find /Volumes/KAPR/Dofbot_LKW -name '._*' -delete` 로 AppleDouble 제거.
3. **Golden Equivalence & Dashboard CSS 호환성 필수 보존**
   - `tests/test_golden_equivalence.py` 가 `DetectedObject`, `PickPlan`, `DropPlan` 의 dataclass 필드를 직렬화하여 `compare(BASELINE, snapshot())` 로 비교한다.
   - **기존 dataclass (`DetectedObject`, `PickPlan`, `DropPlan` 등)의 직렬화 필드 목록을 추가/삭제/이름변경하지 말 것.** 새 메타데이터/확장 정보가 필요하면 `@property`, non-dataclass helper wrapper, 또는 별도 런타임 객체/클래스를 사용한다.
   - `tests/test_dashboard.py::TestDashboard::test_better_skills_static_rules` 준수: `src/dofbot_hybrid/dashboard/static/styles.css` 에 `#hex` 리터럴 **0개**, `index.html` 의 `<option value="conservative" selected>` 유지.
4. **코드 스타일 & 언어**
   - 사용자/문서/주석은 한국어 (식별자/공식 API/로그 원문은 원문 유지).
   - 하드코딩 금지, 기존 `configs/*.json` 및 `grasp_policies.py` OOP 구조와 일관성 유지.

---

## 1. 필독 설계 자문서

구현 전 아래 두 자문서를 반드시 정독하고 핵심 수식과 계약을 그대로 반영할 것:
- `experiments/20261210_oop_refactor/astra6_grasp_ik_advice.md`
- `experiments/20261210_oop_refactor/astra6_vision_oop_advice.md`

---

## 2. 6대 핵심 산출물 (Deliverables)

### Deliverable 1: 모터 경로 인지형 IK · 손가락 충돌 검사 · 물체별 파지 & 비전 동기화
1. **실제 FK 손가락 패드 길이(`grip_hull_m(open_deg)`) 기반 열림·닫힘 충돌 검사**
   - `astra6_grasp_ik_advice.md` 실측 FK 계수 반영 (`J6=40° -> 8.616cm / gap 5.824cm`, `119.74° -> 10.732cm / gap 3.300cm`, `125.37° -> 10.830cm / gap 3.000cm`).
   - `RigidCuboidBodyChecker.finger_path_clear` 등을 포함해 `pregrasp -> grasp_open` 하강 경로에서 벌어진 손가락(`open_deg`)이 서 있는 종이팩/딱딱한 모서리를 뚫고 내려가는지(`pregrasp -> grasp_open` 충돌) 검사하고 거부한다.
2. **종이팩 (`paper_pack`) 전용 `side_enclose` 정책 확장**
   - 누운 상태(`is_soft=False`) 및 직립 상태(`r >= 13cm` 또는 `shallow/high-tilt`) 처리.
   - `J5` 회전 확장으로 유효 폭 `eff_w <= open_gap - 0.35cm` 인 후보를 탐색·허용하여 `Attempt 13 (yaw=165°, eff_w=6.03 > 5.42)` 처럼 `side_enclose` 에서 탈락해 얕은 `tip_z=11.42cm` `empty_close` 로 빠지는 현상을 차단한다.
3. **초코파이 (`chocopie`) `edge_pinch` 우선 파지**
   - 중앙(`width=8.4cm > 5.82cm`)을 눌러 잡는 `center` 파지 대신 실링 날개(`z=0.5cm`, `max_chord <= 4.8cm`) + 비대칭 Z 스쿠프(`asym_z`) 기반 `edge_pinch` 를 우선 선택한다.
4. **비닐 (`vinyl`) 가파른 `J5` (`|J5 - 90°| > 45°`) 바닥 마진 보강**
   - `J5` 회전이 클 때 한쪽 손가락 팁 하강 + 서보 처짐(`3.1°` soft arrival)으로 Pi 에서 `0.20cm` `path_reject` 가 발생하지 않도록 손가락 끝 최저 Z 바닥 여유 마진을 반영한다.
5. **`live_detector.py` 컵 기하/마스크 비동기 불일치 수정 & 요플레(`yoplait`) 파지 정합성**
   - `astra6_vision_oop_advice.md` 에 따라 컵 평면/풋프린트 재사용 시점 동기화, `valid_depth=False` 인 `rim_hint` 누수 차단, 3개 마스크(raw/clean/occupancy) 분리, MoGe-2 `760x440` 깊이 게이트에서 얇은(`0.5cm`) 초코파이 실링 날개 누락 보완, 핀홀/어안 광선 투영 오차(`r=20cm, z=8.4cm` 에서 `4.19cm`) 보정 검토·반영.
   - 요플레(`yoplait`) 림 파지(`rim_pinch`) vs `taper_body_enclose` 우선순위 및 `cup_upright_inv`/`lying` 플리커를 안정화한다.

### Deliverable 2: 3D 파지 물체 스웹 볼륨(`T_J5_obj`) 및 다중 원기둥 장애물 · 동적 운반 높이
1. **장축 물체 다중 원기둥 장애물 분해 (`object_obstacles`)**
   - `aspect >= 1.5` 인 긴 물체는 단일 원기둥이 아니라 2~3개의 다중 원기둥 장애물로 분해해 `stage_select` / `safety` 장애물 검사 정확도를 높인다.
2. **파지 물체 스웹 볼륨 (`safety.check_segment(..., held_pts_j5=...)`)**
   - `AttachedObject` 계약($T_{\text{world\_obj}} = T_{\text{world\_J5}} \cdot T_{\text{J5\_obj}}$)을 구현하여 그리퍼 껍데기(`grip_hull`)뿐 아니라 **들고 있는 물체 본체**가 `lift`, `carry`, `drop_descend` 구간에서 바닥이나 주변 미배치 물체를 치고 가지 않는지 검사한다 (`paper#4` 타격 재발 방지).
3. **`placement.plan_center_drop` 동적 운반 높이 및 2단계 우회 경로**
   - 물체 하단 돌출(`below_tip_extent_cm`)을 반영한 동적 `carry` 높이(`16, 18, 20cm` 우선순위 탐색), 직선 운반 차단 시 2단계 우회(detour), 서 있는 종이팩의 안정적 내려놓기 높이 계산을 반영한다.

### Deliverable 3: 강체 `paper_pack` 허공 파지 즉시 감지
- `stage_execute._empty_check_applies` (또는 해당 파지 검증 로직)의 `COMPRESSIBLE_MATERIALS` 예외 대상에서 강체(`is_soft=False` / `paper_pack`)를 제외해, 허공에서 닫혔을 때(`empty_close`) `20s` 간 허공 운반(`carry`)을 수행하지 않고 즉시 실패/재시도로 전환한다.

### Deliverable 4: 색종이 시트 교착 해소 (`_footprint_overlaps_mat` & `TEMP_BUFFER`)
- `stage_select._footprint_overlaps_mat` 에 물체 풋프린트 세그먼트 vs 시트 사각형 교차 검사를 추가한다.
- `round_runner` / `placement.plan_buffer_drop` 에 크기 인지형 `TEMP_BUFFER` 임시 대피(eviction) TAMP 로직을 구현하여, 타겟 시트 위 다른 물체로 인한 교착(`chocopie`/`yoplait`/`vinyl` 등)을 해소한다 (`TEMP_BUFFER` 대피 이동은 최종 성공 카운트에 합산하지 않음).

### Deliverable 5: 대시보드 ↔ 실기 실행 100% 정합성 & 플리커 제거
- `BackgroundIKWorker.spot_key` (및 관련 캐시 키)에 `posture` 및 `cup_posture` 를 포함시켜 자세 플리커 시 옛날 IK 캐시가 재사용되지 않도록 한다.
- `round_runner` / `run_real_round.py` 실행 중 현재 확정된 활성 `PickPlan` 요약(파지 축/프리미티브 등)을 `experiments/live_run_state.json` 에 기록하고, `dashboard/server.py` / `app.js` 가 실기 실행 중에는 추측성 프리뷰 IK 대신 확정된 활성 파지 축/프리미티브를 표시하도록 동기화한다.

### Deliverable 6: 단위·통합 회귀 테스트 추가 및 전체 검증
- `tests/test_overhaul_grasp_tamp.py` 를 새로 작성해 위 Deliverable 1~5 (특히 `grip_hull_m`, `paper_pack` `side_enclose`/`empty_close`, `chocopie` `edge_pinch`, `vinyl` `J5` 바닥 마진, `held_pts_j5` swept volume, `TEMP_BUFFER` TAMP, `BackgroundIKWorker` `spot_key`, `live_run_state.json` 동기화) 를 철저히 검증한다.
- 아래 검증 명령으로 **전체 테스트 `0 failed`** 를 확인한 뒤 작업을 종료한다:
  ```bash
  find /Volumes/KAPR/Dofbot_LKW -name '._*' -delete && \
  env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
    HF_HOME=/Volumes/KAPR/Dofbot_LKW/models/hf_cache HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/Volumes/KAPR/Dofbot_LKW/src:/Volumes/KAPR/Dofbot_LKW \
    /Users/kapr/Projects/University/dofbot/.venv/bin/python -m pytest -q
  ```

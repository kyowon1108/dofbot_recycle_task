# 실기 파이프라인 경량 OOP 설계 (V2)

판 루프가 일곱 단계 객체를 실제로 사용한다. 검출·재질 정책·IK·배치·안전 계산과 명령열은 그대로 둔다. 결정 로그는 기존 결과와 사유만 관찰한다.

| 단계 | 실제 호출 | 핵심 정책 |
|---|---|---|
| 인식 | 기존 `vision()`과 `LiveVisionSession` | 검출 백엔드, 유효 latent 모드, 정지 프레임 재사용 |
| 재질 판정 | 기존 `select_candidates`의 결합 호출을 한 번 실행 | VLM 재판정, YOLO plastic 하향 차단, 명시적 other 보류 |
| 대상 선택 | 결합 호출의 순서를 유지해 판 기억과 기존 CLI 필터 적용 | 색종이 점유 우선순위, 최종 후보 순서 |
| 파지 계획 | 기존 `_plan_first_feasible`과 `plan_pick_with_fallback` | 전략, 프로필 폴백, 외곽 종이 위임, 비파지 허용 |
| 놓기 계획 | 파지 탐색 안에서 기존 `_choose_candidate` → `plan_center_drop` | 점유/충돌 시 인접 놓기, 편심 역보정 |
| 실행 | 기존 deadline 전달과 `execute`의 고속/순차 분기 | 판 마감, 손목 확인, 재파지, 이동 실패·복구 |
| 확인 | 실행기의 기존 성공 콜백과 판 결과 갱신 | 운반 확인, 도착 확인 |

놓기 불통이면 같은 탐색으로 되돌아간다. 재파지는 실행 안에서 기존 재계획 함수와 동일한 놓기 경계를 거친다. 재질/순위의 결합 호출을 분리 목적으로 다시 실행하지 않는다. 단계·정책 객체의 메타데이터는 실행과 설명 명령이 공유한다.

## 결정 로그

`logs/round_decisions/<round_id>.json`에는 `round_meta`(물체 수·한도·백엔드·유효 정책·기존 상태 파일과 오버레이 링크), `attempts[]`(인식·재질→선택→파지→놓기→실행→확인, 소요 시간과 `episode_dir`), `failures_and_fallbacks[]`를 기록한다. 시도별 실패·대안도 같이 저장한다. 시도에 이르지 않은 판정/종료는 판 요약에서 확인한다. 명령값은 실측과 구분한다. 실행 중 메모리만 사용하고 제어 시계를 더 읽지 않는다. 보고용 소요 시간은 별도 계측이며 실기 시간 제한으로 사용하지 않는다. 기본은 `NullSink`다. 실기 CLI 바깥 `finally`에서만 원자적으로 저장하고 실패 시 경고만 한다.

## 호환 계약

- 공개 진입점·형식과 `_RoundMemory`, `_plan_first_feasible`, 한국어 노트·로그 원문을 보존한다. 교체점 `round_runner.select_candidates`·`plan_pick_with_fallback`·`_ENDGAME_MIN_REMAINING_S`, `stage_plan.select_grasp_strategy`·`plan_pick`·`_later_tiers_cannot_rank`, `_execute_sequential`, `_StepRunner`, `_PhaseTicker.set_target`, CLI private 심볼 및 판정기 클래스 identity를 유지한다.
- 손목 영상 누락과 검사 예외는 기존대로 통과하며, 손목 거부는 기존 Park 직행이다. 고속만 쥠 J6 치환과 무반응 재전송을 사용한다. 열림 복구 실패의 치명 처리, 녹화 종료 위치 및 post-park drift 반환값 무시를 바꾸지 않는다. 판 시계 호출 수와 엔드게임–끌기 예산 결합도 그대로다.
- 기존 VLM force는 cache bypass가 아니다. `open_world_logit`의 별도 흐름, 카드의 명시적 other 구분, latent 모드별 OOD와 film 확인 계약을 유지한다. 분할 설정명은 `vision.json`의 `open_world_perception.splitter`이며, 놓기 J3·J4 기준은 현행 코드 1.2°다. 사용하지 않는 설정 키를 연결하지 않는다.
- 누운 컵·뒤집힌 컵·힌트 림과 폭 초과 림, 근거리 패들→밀기→끌기의 기존 분기를 합치지 않는다. 폭은 `plan_reposition`의 끌기 우선 조건이 아니다. `RepositionRequired`의 상속·Co-Solve 재탐색·문자열 폴백, 배치 후보의 상태 변경 순서, 동적 카메라 좌표와 안전 계산을 건드리지 않는다.
- B의 `judge_id`, `supports_wrist_views`, `supports_token_scores`를 사용한다. 속성 부재 시 레거시 구현 타입/동작으로 폴백한다. `source`의 YOLO/local 의미와 새 remote 호환을 보존하며, A에서 재질 알고리즘·팩토리는 수정하지 않는다.

## 설명 명령 출력 예시

### `--format mermaid`

```mermaid
flowchart TD
    perception["인식"]
    material["재질 판정"]
    selection["대상 선택"]
    grasp["파지 계획"]
    placement["놓기 계획"]
    execution["실행"]
    verification["확인"]
    perception --> material
    material --> selection
    selection --> grasp
    grasp --> placement
    placement --> execution
    execution --> verification
    placement -->|"놓기 불통 시 다음 후보"| grasp
    grasp -->|"비파지 전이"| execution
    execution -->|"같은 시도 안의 재파지"| grasp
    verification -->|"다음 시도"| perception
```

### `--format markdown`

````markdown
# 실기 파이프라인

```mermaid
flowchart TD
    perception["인식"]
    material["재질 판정"]
    selection["대상 선택"]
    grasp["파지 계획"]
    placement["놓기 계획"]
    execution["실행"]
    verification["확인"]
    perception --> material
    material --> selection
    selection --> grasp
    grasp --> placement
    placement --> execution
    execution --> verification
    placement -->|"놓기 불통 시 다음 후보"| grasp
    grasp -->|"비파지 전이"| execution
    execution -->|"같은 시도 안의 재파지"| grasp
    verification -->|"다음 시도"| perception
```

| 단계 | 정책 | 설명 | 설정·근거 |
|---|---|---|---|
| 인식 | 검출 백엔드 (`detect.backend`) | 실기에서 해석된 제안 백엔드를 사용한다. | `configs/vision.json`의 `proposal_backend` · `open_world_perception._basis` |
| 인식 | 잠재 증거 (`detect.latent`) | 유효 모드와 검출 시 이미 얻은 잠재 증거를 남긴다. | `configs/vision.json`의 `latent.mode` · `latent._basis` |
| 인식 | 정지 프레임 재사용 (`detect.stationary`) | 기존 캐시 결과로 재사용 또는 새 촬영을 결정한다. | `configs/sheets_5cm.json`의 `posture_history.decision_frames` · `posture_history._decision_frames_basis` |
| 재질 판정 | 재질 재판정 (`material.rejudge`) | 저신뢰 또는 latent 이견의 기존 판정·재사용 사유를 남긴다. | `configs/vision.json`의 `vlm_override` · `_vlm_override_basis` |
| 재질 판정 | 플라스틱 하향 차단 (`material.plastic_veto`) | YOLO plastic의 paper/vinyl 재라벨을 거부한다. | `configs/vision.json`의 `latent_vlm_escalation.enabled` · `latent_vlm_escalation._basis` |
| 재질 판정 | 명시적 other 보류 (`material.hold_other`) | 기존 정책에서 명시적 other면 집기 후보에서 보류한다. | `configs/vision.json`의 `latent_vlm_escalation.hold_demoted_other` · `latent_vlm_escalation._basis` |
| 대상 선택 | 색종이 점유와 우선 회수 (`select.sheet_priority`) | 자기 색종이 완료는 제외하고 다른 색종이 점유를 우선 회수한다. | `configs/orchestrator.json`의 `on_sheet_margin_cm` · `on_sheet_basis` |
| 대상 선택 | 최종 후보 순서 (`select.rank`) | 기존 정렬 결과에 판 기억과 실기 재질 필터를 적용한다. | `configs/orchestrator.json`의 `meridian_blocking.enabled` · `meridian_blocking.basis` |
| 파지 계획 | 파지 전략 (`grasp.strategy`) | 최초로 놓기와 안전 검사까지 통과한 파지 계획을 고른다. | `configs/orchestrator.json`의 `flat_pouch_edge_pinch.enabled` · `flat_pouch_edge_pinch._basis` |
| 파지 계획 | 프로필 폴백 (`grasp.profile`) | 기존 IK 실패/허공 파지 폴백과 서버 검사 결과를 따른다. | `configs/orchestrator.json`의 `profile_fallbacks` · `profile_fallbacks_basis` |
| 파지 계획 | 외곽 종이 위임 (`grasp.outer_paper`) | 불안정한 파지는 기존 예외의 사유에 따라 내향 끌기로 위임한다. | `configs/orchestrator.json`의 `pull_into_workspace.target_radius_cm` · `pull_into_workspace.basis` |
| 파지 계획 | 비파지 전이 (`grasp.reposition`) | 거리·재질·시간·횟수의 기존 허용 결과와 선택된 방법을 남긴다. | `configs/orchestrator.json`의 `pull_into_workspace.min_remaining_s` · `pull_into_workspace.basis` |
| 놓기 계획 | 점유 또는 충돌 시 인접 놓기 (`place.adjacent`) | 최종 놓기 방식이 점유 인접인지 충돌 대안인지 구분한다. | `configs/sheets_5cm.json`의 `bins` · `_mode_basis` |
| 놓기 계획 | 편심 역보정 (`place.compensate`) | 최종 놓기 결과의 TCP 목표와 예측 물체 중심을 구분한다. | `configs/arm_limits.json`의 `tip_corr_cm` · `_tip_corr_basis` |
| 실행 | 판 한도와 마감 (`exec.deadline`) | 물체 수 기반 한도와 기존 엔드게임·실행 전 가드를 보존한다. | `configs/task_spec.json`의 `time_limit_per_object_s` · `time_limit_basis` |
| 실행 | 손목 확인 (`exec.wrist`) | 누락·예외 통과와 명시 거부 시 Park 직행을 구분한다. | `configs/orchestrator.json`의 `cameras.wrist` · `cameras_basis` |
| 실행 | 빈손 재파지 (`exec.regrasp`) | 기존 변형 및 물체·판 예산을 통과한 계획만 채택한다. | `configs/orchestrator.json`의 `regrasp.variants` · `regrasp._basis` |
| 실행 | 이동 실패·복구 (`exec.recovery`) | 실행기 응답, 단계 복구, 치명·포기·경고를 관찰한다. | `configs/safety.json`의 `observed_contact_pad_floor_cm` · `observed_contact_basis_ko` |
| 확인 | 운반 중 원점 확인 (`verify.carry`) | 가림 생략과 빈손·밀림·원점 이탈을 기존 관측으로 구분한다. | `configs/sheets_5cm.json`의 `bins` · `_mode_basis` |
| 확인 | 놓은 뒤 도착 확인 (`verify.arrival`) | 기존 도착 및 원점 판정과 과제 성공 근거를 구분한다. | `configs/task_spec.json`의 `success_criterion` · `_source` |
````

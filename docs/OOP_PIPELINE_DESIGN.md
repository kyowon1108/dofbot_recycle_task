# 실기 분리수거 파이프라인 객체지향 설계 — 1단계 A

**결론 먼저.** 실기 한 판은 명시적 단계 객체로 진행하고, 각 단계가 실제로 평가하는 규칙을 순서대로 기록한다. 단, 기존 함수의 호출 순서와 부작용을 설계도에 맞춘다고 바꾸지 않는다. 특히 **놓기 가능성은 파지 후보를 확정하는 조건**이고, **재파지는 실행 도중 새 파지·놓기안을 만들며**, **안전 검사와 시간 가드는 여러 지점에서 다시 호출**된다. 이 세 교차점을 그대로 보존하는 것이 동작 동일성의 핵심이다.

- 기준은 `refactor/openworld-oop`의 `99c1b1a99bd7046ddeb0b1b3a205c3375f445c54`다. 아래 줄 번호는 이 기준의 코드이며 규칙 클래스·단계·trace 스키마는 제안이다.
- 지시서의 기준 결과는 **631 통과·5 스킵**이다. 이번 단계에서 pytest·골든·모델 추론·실기 실행은 하지 않았으므로 현재 검증 결과는 **미확인**이다.
- Mac Python 3.12 실기 경로만 다룬다. Pi·카메라 서버·팔·장치용 코드, 팀 원본, dashboard, VLA·데이터셋·학습·벤치, `llm_state_planner.py`, 별도 작업 중인 골든 산출물은 수정하지 않는다. 공용 하위 함수는 현재 동작을 호출하되 범위 밖 파일을 끌어오거나 수정하지 않는다.

## 1. 현재 호출 흐름

별칭 없는 경로는 저장소 루트 기준이다. 아래 표 및 이후 규칙표에서 파일명만 쓰인 경우 `src/dofbot_hybrid/` 기준이며, `CLI`는 `scripts/run_real_round.py`다.

| 순서 | 현재 호출 | 경계와 분기 |
|---|---|---|
| 0. 시작·조립 | `CLI:412-554,976-1007,1058-1167` `_parse_args → load_orchestrator_settings → _build_bridge/_build_latent → DetectorFactory.create → LiveVisionSession` | 승인 가드 뒤 모델 준비, 속도 정책 상태 보관. 실제 설정은 `configs/vision.json:2-6`의 **hybrid / legacy / qwen3_mlx_8b**. CLI 도움말의 open_world 표기는 기본값 근거가 아니다. |
| 1. 팔·카메라 준비 | `CLI:1169-1249` `_safe_return_to_park → check_park_camera → build_hardware_orchestrator → run_round`, `orchestrator.py:155-180` | 파사드의 초기 map 콜백을 실기 세션으로 교체하고, 관측·검증·캐시·signals·override를 연결한다. Park 실패와 카메라 드리프트 중단은 판 루프보다 앞이다. |
| 2. 판 시작·인식 | `round_runner.py:213-245` `run_round → _round_limit_reason → vision()`, `CLI:614-644,802-843` `_stable_detect → _detect_once → detector.detect → _apply_depth_fusion` | 기본 hybrid는 YOLO 앵커 + open-world 잔여 제안, 모델 호출 순서 및 프레임·캐시 경계 유지. 인식의 latent/깊이 판정은 장면 기하를 바꾸므로 이 위치에 남긴다. |
| 3. 재질 확정·선택 | `round_runner.py:302-324` `_round_candidates → stage_select.py:575-636 select_candidates → _resolve_materials → _rank_by_blocking → 혼잡·자오선 → sort` | 물체마다 VLM이 필요할 때만 호출. 후보와 원본 장면은 다른 컬렉션이다. VLM 보류와 이미 배치한 물체를 후보에서 빼더라도 원본 장면의 장애물은 유지한다. |
| 4. 시작 자세·파지 | `round_runner.py:249-265,326-416` `read_state → _plan_first_feasible → stage_plan.py:293-343 plan_pick_with_fallback → plan_pick → _plan_with_spec` | 후보 순으로 override/전략/J5/열림·닫힘 IK를 탐색. 필요하면 재배치로 분기. 정렬된 IK 후보마다 놓기와 경로 검사까지 통과해야 선택된다. |
| 5. 놓기·경로 | `ik_pair_solver.py:996-1091` `_evaluate_candidate → placement.py:119-끝 plan_center_drop → DropOrientationOptimizer → _check_pick_segments` | 후보마다 편심/점유·운반·후퇴를 검토한 뒤 `_assemble_steps`. 놓기 실패는 다음 파지 후보 또는 다음 전략을 유발한다. 비파지 `non_prehensile.py:539-끝`은 색종이 배치 대신 재관측으로 돌아온다. |
| 6. 실행·단계 내부 검사 | `round_runner.py:197-211,259-266` 실행 직전 판 가드 → `stage_execute.py:494-557 execute → _execute_fast_hw / _execute_sequential` | 이동 확인, 손목, 닫힘, 재파지, 시험 리프트/운반 검사 등은 물리 동작 사이에 남는다. 실기 배선은 시험 리프트 콜백이 없고 운반 콜백이 있다. |
| 7. 확인·재시도 | `stage_execute.py:533-557` `success_fn(실제 최종 계획)` → `CLI:925-964 after_pick_check → _evaluate_after_pick` → `round_runner.py:265-280,418-464 _record_outcome → park_check` | 성공/실패/재배치/치명의 구분으로 메모리를 갱신하며 다시 인식하거나 종료한다. 녹화 ticker 정리 뒤 성공 확인, 확인 뒤 recorder 마감이라는 순서를 보존한다. |
| 8. 마감 | `CLI:1250-1325` 외부 시그널/속도 정책 복원, 상태에 따른 post-park, 후처리, 요약 및 종료 코드 | 종료 뒤 Park 복귀·최종 오버레이는 기존 판 타이머에 포함되지 않는다. 준비 단계의 예열도 판 타이머 바깥이다. 주석과 달리 VLM close는 최종 오버레이 호출보다 앞이므로 주석을 근거로 순서를 바꾸지 않는다. |

## 2. 현재 결정 규칙과 새 객체의 1:1 대응

표의 각 행은 하나의 규칙 객체다. 붙어 있는 하위 조건은 해당 객체가 제어하는 하나의 정책이며, `case_id`로 분기별 평가·결과를 구분한다. 예를 들어 R0/R1/R2는 독립 객체이고, `CandidateOrderRule`의 정렬 키는 한 번에 계산되는 하나의 규칙이면서 키별 입력을 모두 남긴다. 이 목록은 기본 경로뿐 아니라 도달 가능한 선택 경로와 실패·폴백을 포함한다. 모델 행렬 연산, ndarray 형상 변환, 단순 DTO 조립, 디버그 이미지 그리기, 학습 모드 등은 독립적인 실기 규칙이 아니다. 다만 입력 검사가 결과·오류를 바꾸면 해당 규칙의 분기로 포함한다.

**설정 출처 표기.** `O` = `configs/orchestrator.json`, `V` = `configs/vision.json`, `S` = `configs/sheets_5cm.json`, `A` = `configs/arm_limits.json`, `T` = `configs/task_spec.json`, `G` = `configs/safety.json`, `D` = `configs/camera_drift.json`, `C` = `configs/object_card.json`. `X.key → basis`는 둘 다 X에 있는 실제 JSON 키를 뜻한다. `코드`는 독립 JSON 키가 없는 기존 동작으로, 왼쪽 위치의 상수·비교·기본값이 출처다. 확인되지 않은 근거를 만들어 넣거나 숫자를 설정으로 이관하지 않는다. 동일 키라 해도 명시값과 코드 폴백, 호출부 override를 따로 표시한다.

### 2.1 시작·세션·판 제어

| 기존 파일:줄 | 규칙 객체 | 조건과 결과 | 설정/근거 |
|---|---|---|---|
| `CLI:481-510`, `orch_settings.py:136-147` | `RoundArgumentRule` | 물체 수 명시값 우선, 정수 1 이상. 성공 목표 미지정이면 물체 수, 판 시간은 목표 수와 별개로 물체 수×객체당 시간(기본 3/180초, 6/360초). 무값 카드 옵션·Test2 조합·backend·latent 검증과 오류 유지. | T.`default_n_objects,time_limit_per_object_s → time_limit_basis`, C.`cli_default_policy → _policy_basis`, V.`proposal_backend,latent.mode` |
| `CLI:1062-1065`, `orchestrator.py:160-180` | `HardwareApprovalRule` | 실기 승인 플래그 누락 거부, 조립기 승인 가드와 포트 분리 유지. | 코드/인자 `--approved` |
| `CLI:513-540,1100-1107` | `EffectiveLatentModeRule` | hybrid/open_world + 암묵 기본 shadow + respect 해제일 때만 assist. off는 로드 안 함, 로드·예열 실패는 경고 후 미연결. 설정값·유효값 별개. | V.`latent.mode → latent._basis`, CLI 두 override |
| `CLI:543-554,976-1007,1067-1097` | `ClassifierWiringRule` | Test2 force만 양쪽 문턱 상향. 카드는 정책 오버라이드, 3B에서만 상태 판정기 공유 경로, MLX prompt/응답 포맷 선택. 상태 판정기는 옵션과 모델 존재 조건, 사용하는 VLM은 판 전에 사전 적재. | V.`vlm_yolo_conf_threshold,vlm_policy,vlm_backend,qwen3_mlx → _basis,_vlm_policy_basis,_vlm_backend_basis,qwen3_mlx._basis`, CLI |
| `CLI:1147-1164,1250-1257` | `StageSpeedPolicyRule` | 지원 상태를 읽어 두고 keep 아니면 기존 설정 요청, 읽기/설정 실패 경고 또는 기존 처리, 변경 성공 후 종료 시 원복 시도. Pi 코드 불변. | CLI `--stage-policy`, 서버 상태/코드 |
| `CLI:259-365,1172-1180,1258-1266` | `ParkReturnRule` | 상태 불능/read-only/정지/stall/각 누락 거부, 이미 Park 허용오차. 낮은 J2면 검사 통과 상승, 열기→J6 유지 Park→최종 J6 순으로 필요한 구간만 검증·실행, 실패 구조와 종료 코드 유지. | A.`park_pose_deg`, 코드 `SAFE_PARK_*`, `safety.py:316-490` |
| `CLI:600-612,1135-1145`, `round_runner.py:270-274` | `ParkCameraDriftRule` | drift 비활성/읽기 함수 없음이면 생략. 재보정 반영 시 캐시 삭제. auto의 busy/error 또는 미해결 건강 문제만 판 중단. 감시 구현은 외부 포트 유지. | D.`mode → _basis` 및 D 하위 설정/CLI |
| `round_runner.py:222-230,275-280` | `DeadlinePropagationRule` | 판 제어는 주입 시계, 비전/브리지/분류기 setter는 실제 monotonic 절대값. setter 존재할 때만 연결·finally에서 해제(객체가 공유돼도 호출 횟수 보존). | T.`time_limit_per_object_s,default_n_objects → time_limit_basis` |
| `round_runner.py:237-261,283-300` | `RoundStopRule` | 외부 정지 → 경과 ≥ 제한 → 성공 수 → 파지 시도 ≥ 목표×상한 또는 재배치 ≥ max(목표×2,4) → 남은 시간 < 하한. 루프 시작/실행 직전 두 번. 비전 오류·무후보·실측 불가·계획 없음은 각 위치에서 종료. | O.`endgame_min_remaining_s → endgame_min_remaining_basis`, T, `orch_settings.py:62` 상한은 코드 |
| `round_runner.py:58-64,302-333`, `CLI:1235-1247` | `RoundCandidateMemoryRule` | 재질+round 좌표 격자로 unplannable/놓침 배제. 신규 후보 우선, 모두 없으면 포기 후보 허용. CLI 재질 필터는 이 뒤에 적용하고 현재 목록이 비면 필터된 전체로 폴백. 자세 읽기 예외는 None. | `orch_settings.py:49` 격자 상수, CLI `--materials` |
| `round_runner.py:89-143,335-416` | `RepositionAllowanceRule` | paper/vinyl 한 그룹, 관측·이동 목표 반경 내 가장 가까운 기록(동률 포함) 선택. 같은 물체 상한과 위치 상한, 근거리 전도 1회, 끌기 잔여시간 및 컵 재질 1회 조건. 활성화하지 않으면 지정된 기존 무상한/비활성 의미 유지. | O.`reposition_same_object → _basis`, `pull_into_workspace,near_field_paddle_nudge → basis`, `endgame_min_remaining_s`, CLI |
| `round_runner.py:346-416` | `FirstFeasiblePlanRule` | 관측/override를 후보 순서대로 조회. 첫 계획 채택. `RepositionRequired` 또는 허용된 대상의 문자열 일치(집기/위 대기 IK, 폭)만 재배치, 실패한 위치는 unplannable. 신규 후보만 시도하다 전부 실패하면 바퀴를 다시 돌아 기존 포기 후보 기회를 준다. | O.`pull_into_workspace,near_field_paddle_nudge,reposition_same_object,profile_fallbacks`; 기존 예외·문자열 |
| `round_runner.py:418-464` | `RoundOutcomeMemoryRule` | 재배치는 성공이 아니며 결과 처리 초기에 재배치 기록 증가(시도 단계 보존). 전도/끌기 횟수와 놓침, 컵 재질 표시 분리. 성공은 배치 재질 표시·반경 기록 삭제. 치명 즉시 중단, 포기/동작 완료 시 unplannable 초기화, 미성공은 위치 재시도 제한, 폴백 서버 한계 거절만 그 판 폴백 금지. | O.`reposition_same_object,pull_into_workspace,profile_fallbacks`, 코드 MAX_OBJECT_ATTEMPTS |
| `CLI:1250-1325` | `RoundTeardownRule` | 시그널 복원, pre-park 성공한 경우만 post-park 시도, 성공 Park 뒤 drift 검사, 분류기·검출기 정리/반환값·기존 stdout JSON 보존. post-park 실패/드리프트 종료는 코드 2. | 코드, 기존 결과·리소스 상태 |

### 2.2 인식·장면 조립

| 기존 파일:줄 | 규칙 객체 | 조건과 결과 | 설정/근거 |
|---|---|---|---|
| `perception/detectors.py:557-끝` | `ProposalBackendRule` | 명시 CLI 우선, 설정 키 없을 때만 open_world 폴백. YOLO/open-world/hybrid를 각각 조립한다. hybrid 팩토리는 plastic 강등 키가 빠진 경우만 true, 직접 생성 기본과 구분. | V.`proposal_backend,vlm_yolo_conf_threshold,latent_vlm_escalation → latent_vlm_escalation._basis`, CLI |
| `CLI:183-248,802-825,925-951,1042-1055` | `StationaryFrameRule` | 촬영 캐시는 한 번만 꺼내고 TTL 음수/초과 및 점유 집합·상태 판정 조건을 구분. 결정 세션은 캐시가 준 프레임을 재검출(현재 batch 반환값은 사용하지 않음), 없으면 정착 후 촬영. drive 호출과 재보정 때 무효화. | 코드 `AFTER_PICK_VISION_CACHE_TTL_S`/고정 대기, D.`mode` |
| `CLI:614-644`, `live_detector.py:1216-1261`, `perception/detectors.py:217-225,335-349` | `StablePostureRule` | 결정마다 이력 초기화, 백엔드의 decision_frames 수만큼 재관측하고 중간 오류 시 직전 결과 사용. 같은 재질·반경 이력에서 새 자세 연속 확인 전엔 이전 자세/높이, 오래된 기록 제거. | S.`posture_history.{same_place_cm,confirm_frames,max_age_frames,decision_frames} → _basis,_decision_frames_basis` |
| `live_detector.py:864-893,1028-1035,1286-1368,1421-1432,1585-1619` | `YoloMaskWorkspaceRule` | JPEG 오류, 검출 없음, 마스크 없으면 박스, 일부 클래스는 other. 유효 투영/전방/작업 호, 마스크 형상과 z 재투영 검사를 통과시킨다. 검출 시점의 카메라 보정 기준 보존. | T.`workspace_arc → basis`, 코드: `live_detector.py:28-47,797-855` 검출 가중치 기본 경로·문턱과 별개 브리지 인자 `vision_bridge.py:128-134` |
| `live_detector.py:915-1026,1037-1083,1380-1387` | `SheetGeometryEvidenceRule` | 매트·색종이의 예상 위치/HSV·크기·윤곽 통과 후보와 fallback, 필요 시 바뀐 중심·회전·크기를 반영. 점유·색종이 교차 면적·보이는 비율을 프레임 단위로 사용. 관측이 신규 설정 덮어쓰기 권한을 만들지 않는다. | S.`bins,detector_min_side_cm,detector_max_side_cm,empty_visible_ratio → _source,_empty_visible_ratio_basis`, 코드 HSV·구역 |
| `live_detector.py:1085-1131` | `SheetAreaVetoRule` | 유효 크롭·색종이 구역에서만 검사, R0 구역 밖 면적 ≥ 한계면 오탐 제거에 거부권(keep). | S.`fp_outside_area_veto_cm2 → _fp_rule_basis` |
| `live_detector.py:1133-1144` | `PureSheetMaskRule` | R1 마스크 순색 기준에 도달하고 보호 조건이 없으면 제거. 점유된 같은 재질과 마스크 유무의 처리 유지. | S.`fp_mask_color_min_ratio → _fp_rule_basis`, 코드 색상/보호 |
| `live_detector.py:1146-1190` | `OcclusionAwareSheetRule` | R2 빈/점유 구역별 containment, 색/반사, 재질·신뢰 조건을 만족한 뒤에만 가림을 계산. 가림이 작으면 제거, 아니면 occluded. | S.`fp_occlusion_keep_min,empty_visible_ratio → _fp_rule_basis,_empty_visible_ratio_basis`, 코드 `SHEET_*` |
| `live_detector.py:1332-1418` | `YoloLatentAssistRule` | raw/masked/masked_wb 전처리, occluded+assist이면 latent bg로 추가 제거. OOD 아닌 잠재 답은 낮은 YOLO/other, 목표 재질 확률 기준 통과 시 재라벨. 기존 추론 오류는 기록·계속, shadow 기록 대상 및 호출 횟수 유지. | S.`latent_assist.{mask_crop_dilate_px,material_yolo_conf_max,material_min_prob} → _basis`, V.`latent` |
| `live_detector.py:1421-1449`, `CLI:1088-1097`, `qwen_state_judge.py:118-126,256-272` | `SheetStateJudgeRule` | 옵션 켜짐, 빈 색종이 근처, 작업권 안, 저신뢰일 때만 상태 조회. 실기 콜백은 background 상태 제거, 오류 후 해당 검출기 상태 판정 비활성. 상태 판정을 재질 재판정으로 오인하지 않는다. | CLI `--enable-qwen-filter`, 코드 `STILL_AT_SHEET_CONF_MIN_STATE`·상태 파서 |
| `live_detector.py:195-235,1453-1489`, `perception/open_world_engine.py:1033-1079` | `RuleHeightPostureRule` | 재질별 기본 높이·자세, 시선 정렬/가로세로에 따른 야쿠르트/컵, 빨간 바닥·테이퍼로 inverted/standing/lying 보정, 색종이 반사를 막는 별도 빨강 기준과 표식 투영. | 코드 `YAKULT_*,CUP_*`, 카메라 캘리브레이션; S.`latent_assist`는 이 뒤에 사용 |
| `live_detector.py:548-737` | `CupGeometryEvidenceRule` | 비플라스틱·비컵·세운 장형 제외, 뒤집힘 우선, 대칭/플랜지 upright, lying 테이퍼·빨간 표식으로 끝단 정정. 강한 테이퍼 반박, 신뢰·개구부 방향·가림을 별개 기록. | 코드 `CUP_*,YAKULT_*` 및 원 관측 |
| `live_detector.py:1490-1524`, `perception/open_world_engine.py:1080-1110` | `LatentCupPostureRule` | assist에서 cup_lying 또는 lying_cyl 확률 통과 시 자세 보정, inverted/가까운 세운 좁은 병 보호. 두 검출기의 기존 처리 순서를 유지. | S.`latent_assist.{cup_lying_min_prob,lying_cyl_min_prob,near_standing_guard_r_cm,near_standing_guard_max_aspect} → _basis` |
| `live_detector.py:1525-1582`, `latent_fusion.py:53-111` | `FlatPackageFusionRule` | paper/vinyl만, 설정이 허용하면 shadow에서도 작동. OOD는 강한 vinyl flat_pouch 예외만 허용. 확률 → 높이 헤드 → 헤드 없을 때 vinyl 확률 순, 높이 clamp와 유효 depth flat veto/일반 paper·other 폴백 분리. | S.`latent_flat_fusion.{enabled,apply_in_shadow,flat_pouch_min_prob,flat_height_min_cm,flat_height_max_cm,ood_flat_pouch_min_prob,vinyl_min_prob} → _basis` |
| `live_detector.py:1542-1599`, `perception/open_world_engine.py:1115-1158`, `CLI:672-800` | `DepthGeometryFusionRule` | 유효 깊이와 내부 깊이 지원/외부 `--use-depth` 경로를 구분. 장면 스폿 캐시, posture log-odds, 근거리 standing/inverted 보호, paper/other 높이 범위, 상단 재투영·옆면 보정·cup 관측 갱신의 기존 순서 유지. | CLI `--use-depth`, S.`latent_assist,latent_flat_fusion`, V.`open_world_perception`(해당 하위 처리), 코드 깊이 유효성 |
| `live_detector.py:275-346,1640-1705`, `perception/open_world_engine.py:1158-1278` | `ObjectFootprintTrustRule` | 종이/비닐 직사각형 중심이 비어 있으면 최대 내접원 중심 보정, cup의 색종이 노출 HSV 제거 후 유효 바닥폭·테이퍼 검사. 실패 시 불신 표기, 성공 시 geometry/footprint/axis/관측 묶음 갱신. open-world 유효 깊이에서만 림 힌트 조사. | S.`cup_mask_trust.{sheet_overlap_min_cm2,min_bottom_width_cm,max_taper_asym_cm} → _basis`, 코드 `GRASP_CENTER_MIC_*`·림 힌트 |
| `perception/detectors.py:241-285`, `perception/open_world_engine.py:326-414,900-925` | `OpenWorldFrameModeRule` | fast는 MoGe/SAM 경로를 끄고, full은 지면 오차 기준 유효 깊이만 사용. arm pose/busy 전달 여부를 보존. height 반환용 보조 P90은 유효 투영에 한정. | CLI `--open-world-fast`, V.`open_world_perception`, 코드 surface 유효성 |
| `perception/open_world_engine.py:265-294,343-352,388-415,669-675` | `ArmMaskProposalRule` | 기존 FK/HSV 팔 마스크 계산, 작업 마스크에서 제거, 팔 겹침 기준 초과하면 YOLOE/합성 제안 기각. arm 상태 결손과 busy 폴백을 구분. | V.`open_world_perception.arm_mask → _basis`, T.`workspace_arc` |
| `perception/open_world_engine.py:389-417,446-492` | `YoloeProposalGateRule` | 면적·작업권 비율, 비점유 색종이 overlap/IoU와 낮은 높이/신뢰, 저신뢰에 depth 또는 외관 증거, 중복 IoU 거부, 내부 제안이면 carve-out 조건 평가. | V.`open_world_perception.object_splitter → _basis`, 코드 면적·IoU·외관 문턱 |
| `perception/open_world_engine.py:419-441,497-578` | `ResidualProposalRule` | YOLOE/기하/외관 제외 마스크, depth 높이로 평면 색종이 제외, MoGe 연결요소·자기보정 DINO/Lab/에지 또는 ref-bank 경로별 크기/중복/색종이 거부. | V.`open_world_perception → _basis`, 코드 source별 문턱 |
| `perception/open_world_engine.py:586-625,725-790` | `ProposalRefinementRule` | SAM 후보·판 잔여 1.2초 초과 조건, refine 후 기존 제안 중복/평면 여부와 신뢰 기반 채택·기각. 경계와 연결된 엄격 색종이 색 영역만 제거 시도 후 잔여 면적·중심 이동·색상 검사. | S.`bins`와 코드 refine/trim 문턱 |
| `perception/open_world_engine.py:634-709` | `ProposalGhostAndSplitRule` | 최소 면적/유효 크롭/유효 깊이·색·에지로 ghost 거부. 기하 분할은 자식 마스크가 모두 성립하면 대안으로만 기록, 예외는 미분할. | V.`open_world_perception.{ghost_filter,object_splitter} → 각 _basis` |
| `perception/open_world_engine.py:822-885,937-941,1003-1005` | `VerifiedProposalMergeSplitRule` | 모드와 latent 가용성에 따라 분할 검증 및 접촉 vinyl 통합. 검증 전후 순서·예외·재부여 ID 및 각 보정의 호출 횟수 유지. | V.`open_world_perception.object_splitter → _basis`, V.`latent.mode`, 기존 하위 어댑터 |
| `perception/open_world_engine.py:928-1025` | `OpenWorldLatentLabelRule` | 제안의 원재질 및 0.35 이하 재질 점수에서 시작. assist에서 non-OOD 과제 재질을 채택해 confidence 보정. bg_fp는 강한 실물 깊이 특례가 있고, R1 drop은 깊이로 되살리지 않음. occluded+bg veto 별개. | V.`latent`, S.`latent_assist,_fp_rule_basis`, 코드 `_calibrate_id_mat_conf` 및 깊이 증거 |
| `perception/detectors.py:47-92,378-440` | `HybridResidualOwnershipRule` | busy면 YOLO를 건너뛰고 open-world에 fast 옵션 그대로 전달. 정상은 과제 재질·최소 신뢰의 YOLO 앵커만 보존, open-world는 최대 겹침이 문턱 미만일 때만 잔여 후보, 마스크 우선·박스 폴백. 겹친 OW는 유일 YOLO 대응일 때만 깊이 보정 후보로 남긴다. | 코드 `residual_overlap_max` 생성자/마스크 보호, V.`proposal_backend` |
| `perception/detectors.py:441-469,508-554` | `HybridGeometryReplacementRule` | 단일 OW 증거·깊이/높이 범위·폭·posture 통과 시 YOLO standing plastic의 자세/높이와 기하를 교정. batch 병합 시 번호와 모든 sidecar를 함께 remap, 림/컵 증거 갱신 또는 제거. | 코드 치수·깊이 경계, `DetectionBatch` 계약 |
| `perception/detectors.py:471-506`, `latent_fusion.py:21-50` | `LatentDisagreementDemotionRule` | 허용 재질에서 latent OOD 또는 충분한 상이 확률이면 고신뢰 YOLO를 문턱−margin으로 강등하되 원래 증거 보존. plastic 확률은 max(0.70, 설정), 설정 off/없는 latent/이미 저신뢰면 유지. | V.`latent_vlm_escalation.{enabled,yolo_materials,plastic_enabled,on_ood,on_material_disagree,min_latent_material_prob,demote_margin} → _basis`, V.`vlm_yolo_conf_threshold` |
| `CLI:395-409,845-888` | `PerObjectEvidenceRule` | 현재 batch의 해당 track만 조회. crop/마스크/치수 결손 처리, 손목은 지연 콜백. 재라벨·자세 변경 또는 높이 차 ≥0.4cm면 컵 증거 재계산; 림 힌트 우선순위 유지. | 코드, `DetectionBatch` 및 지연 포트 |

### 2.3 재질 판정과 대상 선택

| 기존 파일:줄 | 규칙 객체 | 조건과 결과 | 설정/근거 |
|---|---|---|---|
| `latent_classifier.py:387-449,452-568,575-668` | `LatentOutOfDistributionRule` | 모델별 전처리와 Mahalanobis 완전 이차형식 보존. energy/mahalanobis/hybrid/softmax_maha의 other·문턱 식 및 값이 없을 때 energy 폴백. bg_fp 식은 OOD와 별개(softmax_maha 별도), kNN은 정보용. | V.`latent.{ood_gate_mode,ood_energy_threshold,ood_maha_threshold,ood_softmax_threshold,model_dir} → _basis,_promoted_v3_basis`, 번들 `ood_stats.npz` |
| `latent_classifier.py:671-739` | `LatentCompatibilityRule` | CLI mode 우선, 모델 번들/로드 실패 None, 검출기가 인자를 지원하는지에 따라 애매한 shadow를 assist로 실행하지 않는 레거시 호환. 학습 전용 코드는 범위 밖. | V.`latent.{mode,model_dir} → _basis`, 코드 시그니처 |
| `vision_bridge.py:123-170`, `object_card.py:179-223` | `MaterialBackendRule` | injected 판정기 우선, legacy/card/consensus/logit 정책 조립, logit은 MLX 필수. 브리지 일반 정책은 고신뢰 known YOLO를 바로 반환하되 test2/logit은 제외. | V.`vlm_backend,vlm_policy,vlm_model_directory,vlm_yolo_conf_threshold → _vlm_backend_basis,_vlm_policy_basis,_basis` |
| `qwen_material_classifier.py:57-114,129-183,201-219` | `QwenResponseRule` | raw/masked/wrist 패널 조건과 original 폴백, 프로필별 label/shape/JSON 판독, vinyl verify 설정이면 한 번 더 형상 질의 및 유효 답만 채택. 개별 prompt 원문·형상 매핑을 유지. | V.`qwen3_mlx.{prompt,verify_film} → _basis`, 코드 3B 프로필 |
| `qwen3_mlx_classifier.py:70-116,117-209,214-296` | `MlxWorkerLifecycleRule` | 설정 검증·작업자 재사용/시작·ready·요청 ID 확인, EOF/비정상 응답/timeout·종료 구분. 실제 deadline 잔여가 ≤0.5초면 생략, 아니면 timeout 상한만 축소. | V.`qwen3_mlx.{python,model_directory,prompt,max_new_tokens,load_timeout_s,request_timeout_s} → qwen3_mlx._basis`, 코드 0.5초 |
| `object_card.py:96-108,130-177` | `ObjectCardConsensusRule` | 답 문자/이름 검증 후 재질 변환, 파싱/예외 other, consensus 양쪽 같은 값만 인정. 기타 명시적 보류 vs 파싱 실패는 별개 유지. | C.`choices,material_by_name → _basis_mapping`, C.`_policy_basis`, V.`vlm_policy` |
| `vlm_ood_router.py:166-180` | `CascadeFastGateRule` | latent bg_fp 또는 유효 소형 3D 치수면 즉시 보류, 아니면 고신뢰 YOLO와 non-OOD latent 재질 일치면 모델 토큰 점수 생략. | V.`qwen3_mlx.logit_ood → _basis`, V.`vlm_yolo_conf_threshold`, 코드 소형 치수 |
| `vlm_ood_router.py:106-117,181-210`, `object_card.py:212-222` | `CascadeLogitDecisionRule` | 위치 사전 보정 후 ID/OOD 마진 계산. reject/accept 경계, 약한 음수, hard maha veto·override와 Yes/No 검증, winner와 사유를 분리한다. 실제 팩토리의 설정 위치·실패 계약을 그대로 보존. | V.`qwen3_mlx.logit_ood.{calibrator,maha_hard_ood,override_margin} → _basis`. 중첩 우선·최상위 레거시 폴백, 둘 다 비면 현재 오류 계약 |
| `stage_select.py:121-209`, `CLI:821-822,1010-1055` | `VisualDecisionCacheRule` | 위치 격자+시각 서명, 강제 우회 때 위치 무효화, 보이는 물체·크롭만 보관. crop 없음/예외는 판정 미사용, YOLO 반환은 캐시 안 함. 실제 결과 뒤 원점·놓기점 무효화. | 코드 격자 및 시각 서명; `vlm_visual_prompt.py` 계산 어댑터 |
| `CLI:1010-1039,1229-1235`, `stage_select.py:193-203` | `ActivePeekRule` | 옵션·호환 판정기·scene/deadline/stop 조건, 왕복 안전 검사 및 max(8초, 엔드게임 하한) 가드. 유효하지 않은 손목은 탑뷰, 팔 이동 예외는 stop. 크롭 추가 확인이 기본 경로에서 일어나지 않게 한다. | CLI `--enable-active-peek`, 코드 guard 및 `perception/active_peek.py` 포트 |
| `stage_select.py:293-336` | `CascadeMaterialAcceptanceRule` | other skip이 먼저. logit 정책에서 crop/문맥/판정 실패·비과제 답 제외. 다른 재질은 공용 하향 거부 규칙을 거치며, 동종이면 source/conf 갱신, 다르면 재라벨. | V.`vlm_policy,vlm_yolo_conf_threshold`, CLI `--vlm-other-policy` |
| `stage_select.py:337-365` | `LegacyRejudgeGateRule` | other 소형 잡음 제외, high known은 유지하되 latent 이견이면 재판정(강제 cache 우회). 문맥 실패는 노트, 비가용 브리지는 known 유지/unknown 제외. | V.`vlm_yolo_conf_threshold,latent_vlm_escalation → _basis,latent_vlm_escalation._basis`, 코드 3.0×2.6 경계 |
| `stage_select.py:366-380` | `ExplicitOtherHoldRule` | 강등 또는 해당 force 조건에서 명시적 other 원문을 확인한 경우만 보류(장애물 유지). 예외·파싱 불능·기타 보류는 known YOLO 복원, unknown 제외. | V.`latent_vlm_escalation.hold_demoted_other → _basis`, 응답 파서 |
| `stage_select.py:325-334,381-388` | `PlasticDowngradeVetoRule` | 같은 답이면 source/conf 갱신. 다른 답이면 원래 source가 `yolo_v10`인 plastic은 신뢰도와 별개로 paper/vinyl 하향 차단. | V.`latent_vlm_escalation._basis`에 취지, 실제 술어는 코드 |
| `stage_select.py:387-396` | `MaterialOverridePolicyRule` | 알려진 YOLO와 불일치하면 `low_conf_only` 및 저신뢰일 때만 덮어씀, `never`면 유지. unknown은 유효 3재질로 바꿀 수 있다. logit 경로에 이 legacy 조건을 이식하지 않는다. | V.`vlm_override → _vlm_override_basis`, 신뢰도 기준 |
| `stage_select.py:212-271` | `RelabeledGeometryRule` | 새 재질 높이·자세 재산정, 기존 flat_pouch/높이 보호, other→paper 깊이 보존, OW 높이 융합, 테이퍼 plastic lying 교정, paper/vinyl footprint 중심 보정. 원래 장면과 relabeled 후보는 분리. | 코드 높이/테이퍼/유효 범위 및 S.`cup_mask_trust._basis`는 기하 불신 근거(이 분기 수치 자체는 코드) |
| `stage_select.py:65-119,398-440,606-618` | `SheetOwnershipRule` | 중심과 반변+진입 여유로 판별, 자기 색종이 제외, 완료 재질의 이탈 여유/외곽선 겹침 및 점유 종의 인접 반경은 재집기 차단. 다른 색종이 중심·걸침은 우선 회수. | S.`bins.{center_cm,size_cm}`, O.`on_sheet_margin_cm,on_sheet_exit_margin_cm → on_sheet_basis,on_sheet_exit_margin_basis`, 코드 인접 반경/외곽선 0.5 |
| `stage_select.py:442-459` | `TallPlacementDeferralRule` | 상대 색종이 점유 회수, 자기 색종이가 이미 점유됐거나 낮으면 제외, 빈 목적지에 놓으면 그 뒤 물체가 막힐 때 순위 내림. | S.`bins`, `orch_settings.py:54-55` 높이/반경 코드 |
| `stage_select.py:462-517` | `CrowdedCandidateRule` | footprint 둘 다 유효하면 외곽 최소 간격, 아니면 치수 대체, 열린 집게 바깥 너비와 내측 간격 대비 혼잡 판단. 이미 놓인 비후보를 혼잡 표본에 넣지 않는다. | O.`select_crowd_open_outer_width_cm → select_crowd_basis`, A.열림값·`gripper_geom.npz` |
| `stage_select.py:520-572` | `MeridianBlockerRule` | 설정 활성·높이 문턱으로 앞선 방사 회랑의 집기선 또는 목적지선 차단 계산, 막는 수·막힌 수 별개. | O.`meridian_blocking.{enabled,corridor_half_width_cm,min_blocker_height_cm,radial_margin_cm} → basis`, S.`bins` |
| `stage_select.py:75-85,625-636` | `CandidateOrderRule` | 우선 회수 → 배치로 뒤 막음 여부 → 자오선에서 막혔는지 → 막는 수 내림 → 혼잡 → 저신뢰 → 신뢰도 내림 → 반경 오름, 동률 입력 순서. 계획용 장애물 변환은 원본 장면에 기존 등가 반경과 높이를 적용한다. | V.`vlm_yolo_conf_threshold`, S.`obstacle_margin_cm`, O.`obstacle_basis` |

### 2.4 파지 전략·IK·비파지

| 기존 파일:줄 | 규칙 객체 | 조건과 결과 | 설정/근거 |
|---|---|---|---|
| `grasp_strategy.py:823-870,1304-1322`, `ik_pair_solver.py:175-212` | `ExternalGraspOverrideRule` | track별 수동 전략 우선, 지원 JSON 형태/정수 키, 유효 J5 없는 사양 실패, 명시 skip/재배치 구분. override도 뒤 IK·경로 검사를 건너뛰지 않는다. | CLI `--strategy-json`, A.관절 한계 |
| `grasp_strategy.py:88-145` | `JawAlignmentRule` | 물체 축–베이스 관계로 J5 real 후보를 만들어 servo offset/한계로 걸러 정렬 후보와 미세·default 순서를 분리. strict에서는 정렬된 묶음의 기존 정책 유지. | A.`servo_zero_offsets_deg,profiles`, O.`default_j5_deg → default_j5_basis`, 코드 |
| `grasp_strategy.py:879-949` | `InvertedCupGraspRule` | 컵형 inverted일 때 높은 쪽 좁은 단면, 플랜지·여유 검사, 조건부 중심/J5 선택; 불통 시 재배치 허용 여부 또는 다음 전략. | O.`materials.plastic`, 코드 `INVERTED_*,MIN_BODY_SIDE_CLEARANCE_CM,BODY_POSE_ERROR_CM` |
| `grasp_strategy.py:951-956` | `UntrustedCupShapeRule` | 림 허용 컵의 형상 불신 시 임의 림을 잡지 않고 재배치 요구/실패. | S.`cup_mask_trust → _basis`, CLI rim/reposition |
| `grasp_strategy.py:166-319,957-985,1256-1276` | `TaperBodyGraspRule` | 누운 컵의 테이퍼 축·끝 방향과 맞는 단면 띠 탐색, 너비/반경·정렬 J5 통과 시 몸통 감싸기. 끝 선택/동률과 재진입 조건을 보존. | 코드 `RADIUS_*`·국소 폭, A.관절 한계 |
| `grasp_strategy.py:543-604,988-1018,1249-1302` | `HintedRimGraspRule` | 확인된 개구부 방향/힌트이면 림 후보, 힌트 형상·거리 불량이면 기존 윤곽 또는 방사 대체. 실패 시 strict→완화 후보 순서, 허용 재질 외 폭 초과는 끌기/실패. | O.`rim_pinch_allowed_materials → rim_pinch_allowed_materials_basis`, CLI, 코드 `DEFAULT_MAX_RIM_CUP_WIDTH_CM` 등 |
| `grasp_strategy.py:322-365,1020-1045` | `UprightRimGraspRule` | upright일 때 유효 길이의 평평한 변과 도달 점수로 목표, 없으면 방사 위치로 대체. J5가 있어야 채택. | 코드 거리·높이·림 폭, A |
| `grasp_strategy.py:367-397,1047-1072` | `VerifiedLyingRimRule` | 누운 컵 개구부가 접근을 향하고 축·입구·작업 반경이 유효할 때 림 삽입 방향과 관측 검사 요구 플래그를 전달. | 코드 컵 포즈/림 반경, A |
| `grasp_strategy.py:634-662,705-813,1074-1117` | `LyingBottomEncloseRule` | 림 다음 후보. 발자국/축 없으면 허용된 대체 축, 끝 띠 폭·횡여유·방사 방향·적도 아래와 손바닥 여유 동시 통과. J5는 주 정렬만, 실패 사유 유지. | O.`materials.plastic.lying_bottom_enclose`의 `lateral_error_cm,axis_error_deg,min_axis_outward_cos,pad_span_along_axis_cm,end_margin_cm,palm_clear_cm,tip_below_equator_cm,close_gap_cm` 및 동 블록 근거 |
| `grasp_strategy.py:466-540,1120-1152` | `FlatPouchEdgePinchRule` | 허용 재질+flat_pouch+열린 간격보다 넓을 때 국소 현 길이로 모서리 후보, 작업 반경·strict 정렬·pad 상한·닫힘 폭. 실패하면 기존 다음 전략. | O.`flat_pouch_edge_pinch.{enabled,materials,edge_margin_cm,min_chord_cm,band_half_cm,max_pad_z_cm,close_width_cm} → _basis` |
| `grasp_strategy.py:399-463,815-820,1153-1183` | `CenterEncloseWidthRule` | 명시 닫힘 폭/중앙 한계/국소 paper 단면 중 하나 필요. 눌리는 넓은 종이는 유효 단면, 작거나 낮은 종이는 별도 압착 캡, pad는 재질별 abs/frac로 산출. | O.`materials.{paper,vinyl,plastic} → 각 basis`, 코드 종이 캡 및 간격 |
| `grasp_strategy.py:1184-1245` | `CylinderAndIsotropicJawRule` | 세운 비컵 plastic은 가능한 고정 J5, 다른 등방성은 default 우선, 세장 비닐/일반 strict 및 대안 순서 유지. | O.`standing_cylinder_fixed_j5_deg,default_j5_deg → standing_cylinder_fixed_j5_basis,default_j5_basis`, 코드 |
| `grasp_strategy.py:686-703,1213-1224`, `ik_pair_solver.py:611-636` | `StandingPalmClearanceRule` | 설정 있는 정립 물체 높이에 맞춰 pad 상향, 세운 원통 상단 폭 캡. 실제 열린/닫힌 후보의 손바닥이 상단 영역으로 침범하면 거부. | O.`materials.plastic.standing_top_clear.{height_margin_cm,palm_clear_cm} → basis`, 코드 FK |
| `stage_plan.py:125-189,277-291` | `PrimitiveFallbackRule` | 전략별 시도 이력에서 실패 primitive 제외 후 재선택. 단일 오류는 보존, 여러 오류/재배치 요구는 기존 순서로 문자열 합성. 이웃/대상 장애물 생성은 track 기준. | O.`materials`, S.`obstacle_margin_cm`, 코드 예외 |
| `orch_settings.py:224-끝`, `ik_pair_solver.py:215-226` | `ServoClosingGapRule` | 유효 J6/간격 표를 보간하여 폭×비율 목표, 잘못된 폭 오류 및 열림과 거의 같은 닫힘각 거부. | O.`close_width_ratio → close_width_ratio_basis`, 그리퍼 형상 모델 |
| `ik_pair_solver.py:229-291`, `stage_plan.py:192-242` | `GraspSearchTierRule` | strict·정렬/비정렬 J5 묶음과 재질별 pad 상향/근거리 J2·보정 범위. 탐욕 1차 평가 불통일 때만 co-solve 재탐색(음수 설정은 끔). | O.`grasp_z_raise_steps_cm,pad_mid_from_tip_cm,close_tilt_co_solve_max_delta_deg → grasp_z_raise_basis,pad_mid_basis,close_tilt_co_solve_basis`, A |
| `ik_pair_solver.py:313-522` | `AlignedVinylPairRule` | 세장 vinyl 정렬 J5에서 대칭/오픈·클로즈 offset 먼저, 없으면 활성 비대칭 높이 탐색. 닫힌 tip 상한/하단 pad·pitch·안전 통과, 첫 유효 순서를 유지. | O.`vinyl_aligned_max_closed_tip_z_cm → vinyl_aligned_max_closed_tip_z_basis`, `vinyl_aligned_asym_z → basis`, 코드 offset·순서 |
| `ik_pair_solver.py:638-821`, `stage_plan.py:88-122`, `plan_types.py:96-159` | `PairedClosePathRule` | 열림/닫힘 짝의 pad·tip·손바닥 거부. auto→조건부 vertical; co-solve는 각도차 창과 기존 정렬 후 검사. 처짐 J2/J234 보정 경로 및 바닥 실패·충분한 J6 변화에서만 중간점. | O.`close_tilt_co_solve_max_delta_deg,j2_gravity_droop_deg,gravity_droop_j234_deg,gravity_droop_j234_min_load → close_tilt_co_solve_basis,j2_gravity_droop_basis,gravity_droop_j234_basis`, 코드 중간점 조건 |
| `ik_pair_solver.py:524-608,824-860,1094-1140` | `PairRankingAndCapRule` | 외곽 등방 종이의 양 패드 높이차, 재파지 J5 차, soft tip 밴드, 정렬·tier·load 등 기존 비용 튜플. outer paper/길쭉 vinyl 일반 tier 조기종료 예외, 평가 개수 상한·stable order·마지막 오류 보존. | `orch_settings.py:61` 및 `ik_pair_solver.py:524-608` 코드 |
| `ik_pair_solver.py:863-941` | `PregraspReachRule` | 위 대기는 tip 높이와 물체 상단 여유. 실패하면 pad 기준 높이, 근거리이면 바깥 방사 대기 대안, 모두 실패 시 기존 오류. | O.`approach_above_tip_cm,approach_clear_above_top_cm → approach_above_basis,approach_clear_basis`, 코드 높이/반경 후보 |
| `ik_pair_solver.py:943-993` | `RimInsertionEntryRule` | 입구·바닥·방향 증거 있는 림만 진입 자세 시도, 반경/IK 없음은 삽입 전 경유점 없음, 삽입 검사 실패는 해당 계획 거부. | 코드/컵 증거, G.`pad_floor_cm`, A |
| `ik_pair_solver.py:996-1092,1143-끝`, `stage_plan.py:242-274` | `PickDropCouplingRule` | 파지 후보에 HeldObjectFootprint·운반 장애물을 전달, 놓기 성공 후 접근/재파지 상승/삽입/후퇴 구간 안전 검사. 배치된 물체의 OBB 중심을 후퇴 장애물에 사용. `MoveStep` 단계명과 중간점/J6/rest 조립 유지. | O.접근/그리퍼, S.배치, A/G, 기존 단위 및 MoveStep |
| `ik_pair_solver.py:1094-1140` | `OuterPaperPullDelegationRule` | 외곽 paper에서 signed tilt와 pad 상승 또는 양 손가락 높이차가 경계를 넘으면 해당 IK 불안정. 통과 계획이 없고 안쪽 이동 허용/목표 반경이 유효하면 `RepositionRequired`, 아니면 기존 계획 실패. | O.`pull_into_workspace.target_radius_cm → basis` 및 코드 `_INWARD_PULL_TILT_DEG,_UNSTABLE_PAD_RAISE_CM,_MAX_FINGER_DZ_CM,_MAX_INWARD_PULL_TARGET_CM` |
| `stage_plan.py:277-343` | `ProfileFallbackRule` | 설정 문구가 든 IK 실패 또는 soft 저높이인데 손끝이 떠 있는 경우만 폴백. 같은 프로필 생략, 필요 시 서버 등가 검사(이웃 없는 기존 검사), 떠 있는 안은 기존보다 0.3cm 초과 개선 시에만 채택. 첫 통과 반환·예외 우선 유지. | O.`profile_fallbacks,profile_fallback_on_reasons,profile_fallback_server_check_profile → profile_fallbacks_basis,profile_fallback_on_reasons_basis,profile_fallback_server_check_basis`, 코드 높이 한계 |
| `stage_plan.py:345-끝` | `RegraspVariantPlanRule` | 이전 spec 필수. next_j5의 동일 jaw line 제외, lower_pad/advance 재계산, 올리기 tier 억제, 쥔 위치에서 전체 재계획 및 서버 등가 검사. | O.`regrasp.variants → _basis`, A/O 폴백 설정 |
| `non_prehensile.py:539-끝` | `RepositionModeRule` | 근거리 높은 plastic은 패들 우선, 실패 시 기존 경로. 대상 반경/재질·폭에 따라 끌기 우선 또는 컵 밀기. 성공은 물체 집기가 아니라 재관측. | O.`near_field_paddle_nudge,pull_into_workspace → 각 basis`, O.재질, 코드 |
| `non_prehensile.py:51-192,573-끝` | `CupPushRouteRule` | 방사·측방·컵 축 기반 방향 점수(점유 구역·작업권), 시작/종점과 위 대기·상승 IK, pad/J3·J4 및 이동 구간 검사. 첫 안전한 안, 고정된 실패 사유. | S.`bins,obstacle_margin_cm`, A.`profiles`, 코드 `MIN_RELOCATE_SHIFT_CM,REPOS_PAD_MIN_LOW_CM` |
| `non_prehensile.py:193-418` | `HookPullOrRakeRule` | footprint 또는 사각 대체의 바깥 후크와 좌우 rake 후보, 반경·깊이·경유점 IK, 제한된 목표 접촉 제외와 안전 경로. 우선순위/실패 보고 유지. | O.`pull_into_workspace.{hook_max_radius_cm,target_radius_cm,tip_z_cm,above_z_extra_cm,lift_z_extra_cm,lateral_edge_clear_cm} → basis`, A/G |
| `non_prehensile.py:419-537` | `NearPaddleSweepRule` | az clamp와 방사 오프셋으로 열린 패들 진입→전도/밀기→후퇴, 구간별 의도된 대상 접촉/이웃 및 최소 pad 검사. | O.`near_field_paddle_nudge` 전체 사용 키(설정 109-126행)와 `basis`, A/G |

### 2.5 놓기와 안전

| 기존 파일:줄 | 규칙 객체 | 조건과 결과 | 설정/근거 |
|---|---|---|---|
| `placement.py:63-75,139-166` | `DropTargetAndReleaseRule` | 명시 중심/열림각/높이 여유 우선, 미지정은 bin과 Park J6 또는 코드 폴백, 설정 프로필 J6 범위 검증. 높이는 FK 집기 tip+여유의 바닥 하한. | S.`bins,drop_above_grasp_tip_cm → _source,_mode_basis`, A.`profiles`, 코드 |
| `drop_orientation.py:84-189`, `placement.py:168-213,266-274` | `EccentricDropCompensationRule` | 실측축(servo/real) 구분, 물체 중심–실제 파지 tip 편심을 jaw frame으로 변환 후 후보 J5에서 역보정. 문턱 이상에만 명령 XY 변경, strict는 실제 FK(TIP_CORR 적용)에서 OBB/작업권 재검사. | `placement.py:52` 편심 문턱, A.`tip_corr_cm,servo_zero_offsets_deg → _tip_corr_basis,_offsets_basis`, T.`workspace_arc` |
| `drop_orientation.py:250-374`, `placement.py:186-214` | `DropOrientationRankingRule` | 기존·색종이 축·장애물에 따른 J5 후보와 프로필 한계, OBB 충돌/끝단 작업 호/여유 및 stable 비용 순서. 통상 비엄격 중심은 acceptable 후보가 없을 때 충돌 없는 완화 후보를 쓰는 기존 예외, 보정/strict는 여유 필요. | S.`bins.<material>.yaw_deg,obstacle_margin_cm`, T.`workspace_arc`, A, 코드 optimizer 기본값 |
| `placement.py:225-254,279-280,311-363` | `OccupiedSheetAdjacentDropRule` | 동종 장애물이 중심 반경 내 점유하면 중앙 후보 생략. 빈 판이라도 중앙 OBB가 막히면 strict 내부 격자 우선 탐색 후 인접도 후보군에 편입. 인접은 반경·각도 순, 작업권·거리·OBB, 반경별 유효 후보만 상한에 집계. | S.`bins,edge_margin_cm,center_margin_cm`, T.`workspace_arc`, `placement.py:48-54` 거리/상한 |
| `placement.py:96-117,279-294` | `PolarDropRule` | 비점유·미보정·반경 근사 일치일 때만 J1 회전. 실제 중심/높이 오차, 닫힘/열림 pad와 OBB 확인 후 우선 후보로 추가. | S.`center_margin_cm`, A.보정, 코드 polar 허용오차 |
| `placement.py:216-223,255-277,295-310,355-366` | `DropIkAndHeightRule` | 목표 중심·오프셋/보정 먼저 그 뒤 미보정, z 올림 순서, pitch/관절 여유와 닫힌·열린 pad 하한, 처음 유효할 때 기존 break 범위. 후보 없으면 `놓기 IK 해 없음`. | S.`min_drop_joint_margin_deg,center_margin_cm`, 코드 `DROP_Z_RAISE_CANDIDATES_CM,DROP_MIN_PAD_LOW_CM`, A |
| `placement.py:367-끝` | `CarryAndReleasePathRule` | 높이 설정 순+18cm(중복 없을 때), z+2보다 높아야 함. 수직 lift 실패 시 방사 대체, 위 대기 후 내려 열고 후퇴까지 5구간 통과해야 채택, 불통이면 다음 높이/후보. | S.`carry_heights_cm`, 코드 `DEFAULT_EXTRA_CARRY_HEIGHT_CM`, A/G |
| `safety.py:296-355` | `CommandVersusObservedSafetyRule` | 6축/프로필 한계와 보간, observed 상태는 명령 목표와 구분하고 접촉 하한 선택. `check_pose`와 segment의 표본 차이 보존. | A.`profiles,servo_zero_offsets_deg`, G.`body_floor_cm,pad_floor_cm,observed_contact_pad_floor_cm → basis_ko,observed_contact_basis_ko` |
| `safety.py:130-154,355-381,452-465` | `WorkspaceLoadSafetyRule` | 후방/낮은 hull, 프로필 reach와 하중 한계, 같은 표본에서 가장 먼저 보고되는 범위 위반. | A.`profiles.<profile>.{reach_max_cm,max_shoulder_load} → profiles.<profile>.basis`, 코드 rear |
| `safety.py:39-56,199-294,398-419,464-465` | `BaseCollisionSafetyRule` | 베이스 기둥+앞 상자 간섭, 분기한정과 기존 허용오차·첫 위반, 탈출 예외는 기존 표본 순서에서만. | 코드 베이스 치수와 계산, G 하한 |
| `safety.py:137-154,363-375,466-476` | `FloorCeilingCameraSafetyRule` | 바닥 body/pad와 기존 탈출 방향·말단 엄격 기준, 상단과 리본 카메라 간격 검사. 같은 표본 우선순위는 작업권→베이스→바닥→상단→카메라. | G.하한, 기존 카메라 자세, `safety.py:29-56` 높은 한계/간격 |
| `safety.py:383-451,479-490` | `NeighborCollisionSafetyRule` | 링크/껍질 최소 여유, 앞선 표본 이웃 충돌을 우선 보고(같은 표본 A~E 우선), 이웃 반복 순·리포트 반올림 보존. | S.`obstacle_margin_cm`, 코드 껍질/기하·허용값 |
| `safety.py:493-539` | `RimDirectionSafetyRule` | 충분한 축이면 개구 방향 검사 후 컵 막힌 바닥 원기둥 포설, cup ends 유무별 좌표·반경 분리, 진입/닫힘 두 구간 검사. | 코드 21표본·축/거리/원기둥, A/G |
| `safety.py:542-끝` | `TopVisibilityRule` | 팔·손목 hull 카메라 투영으로 지점 가시비 계산, 문턱 미만이면 운반 검사에서 가림 예외. 좌표·가림 의미만 공급, 성공은 결정하지 않음. | 리본 자세 보정 및 코드 `min_visible`/표본 |

### 2.6 실행·확인

| 기존 파일:줄 | 규칙 객체 | 조건과 결과 | 설정/근거 |
|---|---|---|---|
| `stage_execute.py:494-535`, `recording.py:82-129,162-끝` | `ExecutionAndRecordingModeRule` | 녹화 준비 실패가 팔 경로를 바꾸지 않음. stream/gripper 지원+직접 파지만 고속, 그 외 순차. 예상 밖 예외는 상태 불명 치명(추가 이동 없음), ticker stop/join 후 최종 확인·마감. | O.`record_fps,record_max_consecutive_errors → record_fps_basis,record_max_consecutive_errors_basis`, 코드 join |
| `round_runner.py:197-211`, `stage_execute.py:146-170,349-364,678-685,820-825` | `ExecutionGateRule` | deadline kw 또는 2인자 실행 대역 호환 fallback/finally 복원. 순차 시작/고속 접근 시작에 deadline ≥ 비교, 명령 전 stop_event. 마감을 모든 하위 send에 넣는 변경은 이 단계에 포함하지 않음. | T.`time_limit_per_object_s`, 코드 `_guard_stop` |
| `stage_execute.py:90-101,171-200,342-364`, `plan_types.py:162-끝` | `MoveDispatchRule` | 큰 팔 보상은 6축, 아니면 전용 그리퍼, 정해진 서버 상태에서만 관절 폴백. load/phase에 따른 허용 잔차 및 duration, 서명 사전 검사, 보내고 난 TypeError 재전송 금지. | A.`ms_per_deg`, O.`move_min_ms,move_extra_ms → move_ms_basis`, S.`settle_s`, 코드 `*_MOVE_TOL_DEG` 등 |
| `stage_execute.py:202-247,950-952` | `StreamFallbackRule` | 동일 묶음 전송 성공은 카운트/실측 갱신, 비복구 실패는 해당 중단, soft/unknown 및 부분 도착은 잔차·재판독을 통해 미완료 점부터 기존 명령으로 이어감. | 코드 phase·잔차, 기존 ArmPort 계약 |
| `stage_execute.py:365-388,424-448`, `move_faults.py:122-194` | `MoveAcknowledgementRule` | 성공/접촉·완화 도착/경로 거부/피할 수 없는 서버 거부/치명/미상 분류를 보존. soft 도착의 관측 pose 불안전은 경로 거부로, 실측/재판독/stopped_deg 우선순위와 경고·정착 유지. | 코드 `move_faults` 분류, A/G, S.`settle_s` |
| `stage_execute.py:389-422,559-576` | `RecoverOrAbandonRule` | 재판독 실패 치명, 경로/미상별 상한, 클램프 상승 후 같은 단계 재시도. 열기는 상승 자세에서 실행, 열림 복구 실패는 치명(쥔 상태 가능). 비치명 포기만 복귀 시도, 복귀 재귀 금지. | 코드 `MAX_STEP_RECOVERIES,MAX_UNKNOWN_RECOVERIES`, A.프로필 한계 |
| `stage_execute.py:251-340` | `RetreatRouteRule` | phase와 현재 자세·J6에 따라 대상 장애물을 되살리고, 검증된 위 대기/상승·열기→Park/중간 경유 우선. 통과가 없을 때 끝점만 통과 상승이나 기존 open→park 폴백과 경고가 존재한다. 동작 동일성 범위에서 삭제하거나 안전 통과로 표시하지 않는다. | A.`park_pose_deg,profiles`, G, 코드 J2/경로 후보 |
| `stage_execute.py:456-463,578-584,695-715,820-840`, `CLI:890-896` | `WristVerificationRule` | 요구 계획+콜백에서만 하강 전 확인, 영상 누락/JPEG 실패/분산 하한이면 손목 실패. 검사 예외는 기존 guarded 실패, 안전 복귀 후 놓기 건너뜀. | O.`cameras.wrist → cameras_basis`, 코드 `WRIST_BLANK_STD_MIN` |
| `stage_execute.py:85-87,717-727,843-888` | `GripperStallRule` | 충분한 목표 닫힘 폭에서 J6가 열림 근처면 무반응. 고속에서만 전용 close 한 번 재시도·재판독, 치명 응답 중단 또는 재실패 복귀. 순차는 별도 재전송 없이 해당 기존 경로. | `orch_settings.py:46`, 코드 열림+10°/ACK 순위 |
| `stage_execute.py:76-83,587-605,728-741,889-899` | `EmptyCloseRule` | 특정 비압축 몸통 파지+높은 닫힘 명령에만 검사. 모호 구간만 정착 재판독, 유의 상승만 반영. 목표 근처까지 닫힘은 빈손으로 재파지 아니면 복귀, 순차는 최종 stopped_deg 조건 유지. | `orch_settings.py:43-48`, 코드 재판독 경계 |
| `stage_execute.py:607-676,898-906` | `RegraspExecutionBudgetRule` | 횟수·변형 순, 첫 안전 계획에서 추정 1.35×(재파지 구간+정착+나머지), 물체 예산과 판 잔여 모두 통과해야 현재 계획 교체. 새 lift/carry/drop과 검증에는 실제 마지막 계획 사용. | O.`regrasp.{max_attempts,variants,object_time_budget_s} → regrasp._basis,regrasp.object_time_budget_basis`, 코드 1.35 |
| `stage_execute.py:778-819,908-952` | `HeldGripperReleaseRule` | 실측 닫힘과 차가 클 때 실측+여유를 명령값으로 clip. 들어 운반/하강 때 쥠 유지, drop에서 열고 뒤로 빠짐. 열기 ACK/실패는 `motion_ok`와 별개 증거로 기록. | `orch_settings.py:46-47`, A.`park_pose_deg`, 기존 계획 |
| `stage_execute.py:742-776,908-941` | `LiftAndCarryCheckRule` | 옵션 시험 리프트/운반 검사 위치·경로 차이, 검사 실패는 drop 생략과 복귀. 실기 기본 시험 리프트 미연결, 고속/순차의 콜백 배제 조건을 일반화하지 않음. | 콜백 유무, `CLI:1221-1222` |
| `CLI:898-923` | `CarryOriginClearedRule` | 원점 가림이면 `occluded_skip`, 아니면 빠른 재검출. 같은 재질/other 원점 근접이면 빈손, 기존 동종 이웃 제외 후 이동 거리·목표 이격으로 밀림 판단. 사유 이름은 cup_pushed이나 코드의 검사 대상은 재질 조건이지 컵 한정이 아니다. | 코드 `CARRY_ORIGIN_STILL_RADIUS_CM,CARRY_CUP_PUSHED_*` 및 2.2/4.5cm, 현 자세 |
| `stage_execute.py:536-556`, `CLI:925-964` | `FinalVerificationDispatchRule` | 재배치와 명시 실패는 성공 제외, 성공 콜백이 없으면 motion_ok 계약 유지. 실기는 정착 후 목표 재질을 점유로 가정해 fast 재검출(상태판정 끔), 예외는 실패. verified만 실제 점유 추가, 캐시 보존 조건 유지. | 코드, S.`bins`, 실제 최종 `PickPlan` |
| `CLI:107-180` | `DropArrivalRule` | 신뢰 ≥0.35 또는 open_world인 도착 관측에서 동재질 5.2cm/임의 재질 4.2cm. 기존 도착 물체 제외(2.2cm). 원점에서 동재질/other(3.5cm)와 기존 동종 이웃을 구분. 도착 && (원점 이탈 또는 목표–원점 ≤4.5cm)라는 현재 판정을 유지. | 코드 `CLI:100-102,132,149-180`, T.`success_criterion`은 과제 문구로만 별도 표시 |

### 2.7 범위 밖 호출의 실기 계약

아래 하위 모듈에는 쓰지 않는다. 해당 판단은 위 규칙의 **기존 구현 위임**으로 표기하고, 새 규칙은 입력/결과/기존 사유만 받아 기록한다. 다른 경로가 쓰는 내부 구현을 복제하거나 trace용으로 다시 평가하지 않는다.

| 파일:줄 | 실기에서 보존할 하위 판단 |
|---|---|
| `perception/arm_masker.py:122-136,181-253` | 유효 관절이면 FK 마스크, 없거나 busy일 때의 기존 HSV/마스크 조합. V.`open_world_perception.arm_mask._basis`. |
| `perception/ghost_filter.py:85-95,169-198` | 약한 단서와 3D 보호, 작업권 띠/베이스 근접·면적·색/에지 조합, 통과/기각 사유. V.`open_world_perception.ghost_filter._basis`. 대시보드의 run-state trust는 범위 밖. |
| `perception/object_splitter.py:109-162,206-304,312-399` | 기하 분할과 carve-out의 mask/면적/응집도·색/깊이 조건, 외관 분할 후보별 latent 합의, 접촉 동일 vinyl 합병 allow/veto. V.`open_world_perception.object_splitter._basis`. |
| `perception/active_peek.py:52-끝` | 관절 준비/복귀 승인, 손목 캡처와 사용할 수 없는 프레임(블랭크/중복 등), 이동 예외. 기존 컨트롤러와 안전 콜백 거슬러 올라가는 호출 형태를 유지. |
| `plan_types.py:81-끝`, `move_faults.py:122-끝`, `recording.py:82-129,162-끝` | close 경로 및 처짐·duration, 이동 분류·복구 자세, 녹화 종료/오류 상한 알고리즘은 읽기 전용 위임. 새 입력·결과 객체 때문에 DTO 정의나 포트 명령이 이중화되지 않게 한다. |
| `qwen_state_judge.py:118-126,186-253,256-299` | 상태 문자 파싱, 공유 백엔드·프로세서 설정 복원, 실패의 상태판정 전파만 사용. `apply_state_to_object`는 `CLI`의 실기 background 콜백이 아니다. |
| `perception/camera_checkpoint.py`, `perception/camera_drift.py`, `depth_height.py`, `kinematics.py`, `qwen3_mlx_worker.py` | 명시한 drift/높이/IK/worker 포트를 그대로 호출한다. 같은 입력에 대해 같은 보정 버전·프로토콜·오류가 들어오게 하고 관측만 trace한다. |

## 3. 목표 구조와 실행 계약

### 3.1 실제 실행에 쓰는 클래스

| 객체 | 입력 → 출력 | 책임 |
|---|---|---|
| `PerceptionStage` | `PerceptionInput → SceneFrame` | 기존 detector/session 분기, 인식 단계 규칙. `SceneFrame`은 원본 장면과 동일 프레임의 `DetectionBatch` 조회 포트, 선택 증거를 함께 전달한다. |
| `MaterialStage` | `MaterialInput → MaterialOutput` | detector가 붙인 재질 증거·문맥과 주입된 판정기로 기존 선택 시점의 재질 정책 적용. 결과는 후보용 물체/보류와 원본 장면 포인터를 분리한다. |
| `SelectionStage` | `SelectionInput → OrderedTargets` | 색종이·차단·혼잡·정렬 키 처리. 판 메모리 제외는 이후 `RoundCandidateMemoryRule`이 처리한다. |
| `GraspPlanStage` | `GraspPlanInput → PickPlan` 또는 기존 `PlanError/RepositionRequired` | 후보/전략/프로필/IK 탐색과 예외 유지. 각 IK 후보 안에서 `PlacementPlanStage`를 호출한다. 재파지 입력 포트는 동일 알고리즘의 기존 진입점을 사용한다. |
| `PlacementPlanStage` | `PlacementInput → DropPlan` | 현재 파지 IK, 실세계 좌표/각, 쥔 footprint, 이웃, 설정을 받아 위치/J5/경유점/실패 반환. 비파지에는 호출하지 않는다. |
| `ExecutionStage` | `ExecuteInput → PickResult` | 현재 자세·기존 계획·포트로 빠른/순차 실행. 필요한 시점에 재파지/안전 규칙을 호출. 레거시 관측·녹화 순서를 유지하기 위해 내부에서 `VerificationStage`의 판정 부분을 호출한다. |
| `VerificationStage` | `VerifyInput → VerificationResult`, `OutcomeInput → RoundTransition` | `run`은 도착 판정과 기존 점유 갱신, `record_outcome`은 recorder 마감 및 반환 이후 판 메모리와 중단 사유 갱신. 결과 없는 동작을 확인했다고 표시하지 않는다. |
| `RoundPipeline` | `RoundInput → RoundResult` | 판 타이머/시그널·시작 자세·후보 진행·재관측 전이를 관리. 외부 연결과 pre/post-park는 별도 `LiveRoundSession`이 소유한다. |

`GraspPlanInput`은 대상·원본 장면·실측 시작 자세·기존 설정·footprint/rim/cup/override·재배치 허용으로 구성한다. `PlacementInput`은 기존 `plan_center_drop` 매개변수와 일치시킨다. `RoundInput`에는 `clock/sleep`, `ArmPort/FramePort`, observer/recorder, `RunTrace`와 `max_picks`를 주입한다. 기본 시간이 없는 실행과 다른 가짜 시계를 주입한 시나리오를 지원하되 안전·타이밍 규칙에서 시계 호출을 한 번 더 하지 않는다.

핵심 시그니처(Python 3.12 설계용, 런타임 import 제약은 §5).

```python
class Stage[InputT, OutputT](Protocol):
    stage_id: StageId
    def run(self, data: InputT, ctx: RunContext) -> OutputT: ...

class Rule[RuleContextT, DeltaT](Protocol):
    meta: RuleMeta
    def applies(self, ctx: RuleContextT) -> bool: ...
    def apply(self, ctx: RuleContextT) -> RuleResult[DeltaT]: ...

@dataclass(frozen=True)
class RuleResult[DeltaT]:
    delta: DeltaT
    case_id: str
    reason_code: str
    evidence: tuple[EvidenceField, ...]
    flow: RuleFlow  # 계속, 이 분기 종료, 후보/반복 종료, 기존 오류 전파

@dataclass(frozen=True)
class RuleMeta:
    rule_id: str
    ko_name: str
    ko_description: str
    sources: tuple[SourceRef, ...]
    case_ids: tuple[str, ...]
```

`RuleContextT`는 탐색·명령·관측 위치마다 별도의 좁은 상태 타입을 쓴다. `delta`는 라벨 업데이트/후보 제외/경로 묶음/결과 전이 등 각 규칙의 명시적 타입이다. 공통 실행기는 도메인 분기를 대신하지 않고 이벤트 순번과 예외 전달을 담당한다. 단순 규칙의 `applies`는 스냅샷에서 비교만 한다. 지금 조건식이 I/O/시계/모델 실행을 포함한다면 그 기존 위치에서 증거를 **한 번** 수집해 전달하거나 `apply`가 한 번 평가한다. `applies`와 trace가 동시에 같은 I/O를 호출하지 않는다. 거부/예외를 정상 반환으로 치환하지 않는다. 기존 `PlanError`·`PickAbort`·HTTP 분류는 원래 위치에서 그대로 발생·포착하고 해당 규칙의 사유를 기록한 후 전파한다.

단계 간 직접 호출이 필요한 경우 `PlacementPlanner`, `RegraspPlanner`, `VerificationPort`, `SafetyEvaluator` 타입 콜백으로 주입한다. 각 단계는 자신의 의사결정·대안 평가 객체를 실제로 호출하며 레거시 거대 함수 전체를 단일 규칙으로 감싸지 않는다. 변경 금지 하위 모듈의 함수만 구현 위임으로 남긴다.

```mermaid
flowchart TD
    Gate["판 가드"] --> Detect["인식"]
    Detect --> Material["재질 판정"]
    Material --> Select["대상 선택"]
    Select --> Grasp["파지 계획"]
    Grasp --> Drop["놓기·운반 계획"]
    Drop -->|불통 시 다음 후보| Grasp
    Drop -->|가능| ExecGate["실행 직전 판 가드"]
    Grasp -->|비파지 전이| ExecGate
    ExecGate --> Execute["실행"]
    Execute -->|빈손 후 허용된 재파지| Grasp
    Execute --> Verify["확인·판 기억 갱신"]
    Verify -->|잔여 후보 및 시간| Gate
    Gate -->|종료| End["종료"]
    ExecGate -->|종료| End
    Verify -->|치명 중단| End
```

그림의 실행→파지 화살표는 같은 시도 안의 하위 호출이다. 설명 생성기는 이 연결을 하위 호출/복귀로 표기하며 실제 실행 그래프에서는 재파지 문맥을 들고 들어간다. 재파지 계획은 실행 직전 **판 전체 가드로 돌아가지 않으며** 기존 재파지 예산과 grasp 단계에서 이어진다. 또한 상위 그림에서 생략된 가드/검사/짧은 종료는 규칙 표와 상세 다이어그램에 포함한다. `VerificationStage.run`은 `execute` 내부 콜백, `record_outcome`은 바깥 호출이라는 계약을 혼동하지 않는다.

### 3.2 재질 판정기와 정책의 분리

```python
class MaterialJudge(Protocol):
    judge_id: str
    def judge(self, request: MaterialRequest) -> MaterialEvidence: ...

class TokenScorer(Protocol):
    def score_first_token(self, image: RGBImage, prompt: str,
                          tokens: Sequence[str]) -> Mapping[str, float]: ...
```

- `MaterialRequest`는 per-target YOLO 원증거(이미 존재할 때), 현재 라벨/스코어/source, 크롭·마스크·치수·top/wrist 지연 포트, 선택적 latent 증거와 deadline 문맥을 가진다. `MaterialEvidence`는 label, source, nullable confidence와 OOD/bg_fp, 자세/높이, 응답 종류(`label`, `explicit_other`, `parse_failed`, `error` 등), 필요시 원본 `VLMResult` 또는 `LatentClassification`을 가진다. 관측값 없음과 0, unknown과 실패를 구분한다. 기존 confidence의 스케일을 통합·보정하지 않는다.
- `YoloEvidenceJudge`는 이미 검출된 라벨·점수만 제공하며 YOLO 재추론을 하지 않는다. `LatentMaterialJudge`는 각 기존 판정 지점에서 latent 결과를 공급한다. 같은 결과가 이미 있으면 소비 지점에서 재사용하되, 원래 코드가 실패 후 재호출하거나 서로 다른 크롭에 infer하는 계약은 유지한다. YOLO assist와 OW assist는 시점/효과가 다르므로 정책은 합치지 않는다.
- `Qwen25MaterialJudge`와 `Qwen3MLXMaterialJudge`가 기존 응답/상태와 로드·닫기·시간제한의 선택적 수명 관리 포트를 유지한다. card/consensus/logit은 `MaterialJudge` 바깥 채택 정책 또는 같은 계약을 만족하는 조합 어댑터로 노출한다. 로짓을 지원할 때만 별도 `TokenScorer`, 손목 지원 여부도 명시적 능력으로 전달한다. 미지원 기능 때문에 강제 새 모델 호출이 생기지 않는다.
- 상용 비전은 추후 같은 입력/증거 계약으로 추가할 수 있다. 이번에는 구현·API 호출·새 provider·credentials·패키지·정책 토글을 추가하지 않는다. 외부 JSON 전략과 `llm_state_planner.py`의 기존 input/output 호환은 지키되 planner는 수정하지 않는다.

### 3.3 레지스트리와 설명 명령

`RuleRegistry`는 **실행 인스턴스의 순서와 문서 메타데이터를 한 곳에서** 제공한다. 각 단계의 `RuleProgram`은 `(rule_id, handler, case edges, ordinal)`의 명시적 묶음이다. 불린 정책은 이 묶음을 순회하는 공통 실행기가 처리하고, IK 반복이나 이동 사이 검증처럼 입력이 바뀌는 규칙은 해당 코드 지점에서 같은 등록 핸들러를 호출한다. 한 규칙의 반복/재진입을 여러 개 등록하는 대신 `node_id`와 부모 호출을 구분한다. 정렬된 키/리스트 순서와 조건의 단축 평가를 보존한다.

`StageSpec`에는 `stage_id, ko_title, input_type, output_type, edges`, 규칙의 `RuleMeta`에는 2절의 현재 위치와 설정·근거 참조를 둔다. `SourceRef`는 `relative_file, key_path, basis_path, legacy_line, origin`으로, origin은 `config`, `cli`, `legacy_constant`, `asset`, `delegated`로 나눈다. `open_world_perception.*`처럼 실제 키 경로를 쓰고, `*_basis`가 아니어도 `basis`, `basis_ko`, `_source`가 실제 근거면 그 경로를 기록한다. 코드 상수는 `basis_path=null`과 위치/값을 남기며 안전 기준을 새로 하드코딩하지 않는다. `plastic_enabled` 같은 설정 키 부재를 항목 오타와 혼동하지 않게 `optional_legacy_default`와 코드 근거를 함께 명시한다.

`scripts/describe_pipeline.py --format mermaid|markdown`은 stdout에 정적 설명을 낸다. 기본은 단계 그래프와 순서, `--stage material` 등은 해당 단계의 분기와 규칙 표, `--trace <판.json>` 옵션은 실행된 경로와 실제 값을 겹쳐 표시한다. 기본 명령은 모델 로드·하드웨어 연결·파일 쓰기 없이 실행한다. 동적 설정 표시가 필요할 때도 별도 모델 import 없이 메타데이터와 설정 파일만 읽는다. 메타데이터 객체를 실기 조립과 설명 명령이 공유하되 rule 구현 factory는 실행 때만 해석한다. 설명만 위한 별도 규칙 배열과 정렬은 두지 않는다. 미등록 ID, 중복 ID, 없는 연결/설정 참조를 테스트로 실패시킨다.

## 4. 판 단위 결정 기록

정상·중단 판 모두 하나의 `logs/round_decisions/<round_id>.json`을 남기는 설계다. 실기 adapter가 소유하며 legacy stdout 요약·`experiments/live_run_state.json`·녹화 디렉터리/스키마는 그대로다. `RoundResult`에 직렬화 필드를 덧붙이는 대신 명시적 `TraceSink`를 주입한다. 순수 planner·기존 테스트 호출은 기본 `NullTraceSink`다. 실기 JSON은 파일 쓰기 전에 egress 없이 메모리에서 흘려 보낸 이벤트를 마감한다. 동작 중 디스크·네트워크 I/O, 모델 호출, 추가 시계/서보/프레임 조회를 하지 않는다. 종료 때 기존 반환·정리·최종 오버레이 순서를 존중한 바깥 finally에서 한 번 같은 디렉터리 임시 파일로 쓰고 원자적 교체한다. 기록/직렬화 오류는 한 번 경고하고 실기 결과·종료 코드·모션을 바꾸지 않는다. 강제 프로세스 종료·디스크 오류로 인한 JSON 미생성은 가능하며 자료 없음으로 표시한다.

| 묶음 | 기록할 값 |
|---|---|
| 식별·설정 | `schema_version,round_id,baseline_ref,program_id`, profile·backend·policy·설정된/effective latent, n/성공 목표·한도, 적용한 설정 키/근거 ID와 호출부에서 읽힌 실제 값. trace 정책과 기존 plan 값은 별개. |
| 사건 순서 | 순증가 `seq`, `stage_id,node_id,rule_id,case_id,parent_seq,attempt_index,frame_seq`, 프레임 내 track, 기존 기억 spot, 후보/IK/프로필 인덱스. 선택 이후 같은 시도에만 `target_ref` 연결. 서로 다른 frame의 track 번호를 영속 물체 ID로 단정하지 않는다. |
| 판단 점검 | `outcome=applied/not_applicable/rejected/fallback/error`, 입력 증거·문턱·연산자·단위, 결과 delta와 사유. 조기 반환 후 미평가 단계는 평가한 것으로 채우지 않는다. 반복은 동일 ID+별도 seq로 남기고 종료 이유를 요약한다. |
| 동작·확인 | 재질·posture·OOD 원증거/채택, 선택 정렬 키·장애물 유지, grasp tip·servo/real 각·경유점·drop 목표와 예측 중심, 검사 최소 여유/실패 표본, ACK/실측 J6(있는 경우만), 재파지·검증·점유/기억 변화. 숫자는 관측/예측/설정 출처를 구분한다. |
| 판 요약 | 기존 `stop_reason,elapsed_s,n_success`, 각 시도의 계획·동작·검증 결과 링크와 기록 완전성. 크롭/영상/토큰 전체/환경 경로/원문 stderr 대신 기존 이유 코드·필요 수치만 저장. |

정상 예시가 아닌 **스키마 예시**(정해진 수치의 실기 증거 아님).

```json
{
  "seq": 28,
  "stage_id": "material",
  "rule_id": "material.plastic_downgrade_veto",
  "case_id": "yolo_plastic_to_paper",
  "attempt_index": null,
  "frame_seq": 2,
  "frame_track_id": 7,
  "outcome": "rejected",
  "inputs": {"original_material": "plastic", "original_source": "yolo_v10", "proposed_material": "paper"},
  "effects": {"candidate_material": "plastic", "reason_code": "plastic_downgrade_blocked"}
}
```

발표용으로는 **성공 사례**에 선택 순서→실제 파지→그 계획의 놓기→열림 ACK/실측 유무→도착 관측을 한 묶음으로, **실패 사례**에 처음 거부된 정책·측정값·채택한 대안/중단을 함께 내보낸다. 같은 자리 허용이나 가림 예외처럼 관측의 한계가 있으면 별도 상태로 보인다. ACK를 실제 열림 관찰로, 시뮬레이션을 실기 성공으로 표시하지 않는다. 로깅 값은 엄격 JSON으로 직렬화하며 NaN/Inf는 명시 상태와 null로 표현한다. 출력 전 순서/출처 검증과 테스트용 독립 sink로 trace 활성/비활성에서 기존 결과·외부 호출열이 같은지 비교한다.

## 5. 호환·의존 방향

```text
호출자(CLI·기존 테스트·대시보드·맵/LLM 소비자)
  → 기존 공개 모듈(파사드/콜백 어댑터)
    → pipeline/stages + pipeline/rules(실제 결정)
      → pipeline/contracts + rule + trace + registry
      → 주입된 포트(기존 detector/kinematics/safety/arm/recorder)
```

- `scripts/run_real_round.py`의 인자/기본값/기존 stdout 구조/종료 코드를 보존한다. `LiveVisionSession`, `_parse_args`, `_effective_latent_mode`, `_orchestrator_settings`, `_evaluate_after_pick`, `_StationaryVisionCache` 등 기존 테스트가 부르는 이름은 그대로 전달한다.
- `orchestrator.py`의 재노출 상수/타입과 `build_hardware_orchestrator`, live map 진입점을 유지한다. `round_runner.OracleOrchestrator`는 `PickExecutor` 계승 및 생성자/속성·`run_round`/직접 `execute` 계약을 유지하고 실제 단계 객체를 호출한다. `self.vision`, `success_fn`, stop·clock·sleep, 2인자 테스트용 execute 교체, `_round_candidates` 교체 위치도 보존한다.
- `stage_select.select_candidates/on_sheet/object_obstacle`, `stage_plan.plan_pick/plan_pick_with_fallback/plan_regrasp/plan_reposition`, `grasp_strategy.select_grasp_strategy/aligned_j5_candidates/load_external_strategies`, `placement.plan_center_drop/gripper_open_deg`, `drop_orientation` 공개 타입/optimizer, `safety.check_pose/check_segment/check_rim_insertion_path/is_spot_visible`, `non_prehensile.plan_reposition`은 함수/타입 계약대로 남긴다.
- `stage_plan._check/_plan_close_path`, `_choose_candidate`, 현재 module-level planner/safety/selector/execute 테스트 교체점은 기존 모듈에서 **호출 시점에** resolve하고 포트로 주입한다. 함수 alias와 예외 클래스는 재정의·복사하지 않는다. `plan_types.py`의 `MoveStep/PickPlan/PlanError/RepositionRequired`와 `DetectionBatch/DetectedObject/DropPlan/PickResult/RoundResult`를 그대로 사용한다.
- `DetectorFactory.resolve_backend/create`, detector별 `detect/detect_batch`, `VisionBridge.classify_with_fallback/ensure_vlm_classifier`, 기존 Qwen·latent 클래스 및 `classify_crop`/로드/close 시그니처를 보존한다. 추론 단일 책임과 호출 순서를 어댑터가 유지한다.
- `pipeline/contracts.py`에는 중립 Protocol·단계 입력/출력만 둔다. `RuleMeta`의 실행 연결 ID는 실제 조립 점과 일치해야 한다. 무거운 모델 및 외부 DTO는 `TYPE_CHECKING`+지연 annotation, 런타임 생성이 필요한 기존 DTO와 함수는 바깥 조립부가 생성자/콜백으로 넘긴다. `contracts`가 `orchestrator`·CLI·stage 래퍼를 import하지 않고, stage끼리도 정적 import하지 않는다. `__init__.py`의 eager re-export를 피한다. `stage_plan → stage_select` 같은 기존 참고 호출은 한 방향 유지 또는 어댑터가 callback으로 넘기고, 역방향 신규 import는 금지한다.

## 6. 작업 분할·완료 게이트

**순서**는 `P0 → (P1 ∥ P2 ∥ P3) → P3 통합 검증`이다. P1~P3는 동일한 P0 기준과 고정 골든으로 각자 검증한다. P3는 병렬 구간에서 현행 선택·계획·실행 경계에 가짜 포트를 꽂아 독립 작업하며, 통합 구간에만 P1/P2의 실제 stage factory를 연결한다. 중간 계약 변경 필요 시 P0 소유자가 한 번 반영하고 나머지가 동기화한다. 다른 패키지 소유 파일을 직접 수정하지 않는다. 각 구현 분기는 동일한 읽기 전용 골든 기준선을 사용하고 P3가 P0→P1/P2→P3 통합 순서로 대조한다.

소유권 표의 `src/` 접두어는 **`src/dofbot_hybrid/`**로 펼친다. 아래는 미래 구현 시 배타적 허용 목록이며 이번 단계의 쓰기 허가는 아니다. 목록 밖 모든 파일은 읽기 전용이다. 공용 파일 `__init__.py`는 P0만 작성하고, stages/rules 하위는 Python 3.12 네임스페이스 디렉터리로 쓰므로 다른 패키지가 공용 초기화 파일을 만들지 않는다.

| 패키지 / 난이도 | 배타적 파일 소유권(각 경로 단독 소유) | 완료 조건 |
|---|---|---|
| **P0 공통 기반 / 중** | `src/pipeline/__init__.py`, `src/pipeline/contracts.py`, `src/pipeline/rule.py`, `src/pipeline/trace.py`, `src/pipeline/registry.py`, `scripts/describe_pipeline.py`, `tests/test_pipeline_core.py` | Stage/Rule/SourceRef/프로그램 팩토리/비활성 sink와 설명 CLI 계약을 동결. fixture 그래프의 정적 import, rule short-circuit, trace schema·결손·원자 쓰기 실패 테스트. 공통 기반만 있는 상태에서 기존 골든 변화 없음. |
| **P1 인식·재질·선택 / 상** | `src/vision_bridge.py`, `src/qwen_material_classifier.py`, `src/qwen3_mlx_classifier.py`, `src/latent_classifier.py`(실행 구간만), `src/perception/detectors.py`, `src/perception/open_world_engine.py`, `src/live_detector.py`, `src/stage_select.py`, `src/pipeline/stages/perception.py`, `src/pipeline/stages/material.py`, `src/pipeline/stages/selection.py`, `src/pipeline/rules/perception.py`, `src/pipeline/rules/material.py`, `src/pipeline/rules/selection.py`, `tests/test_pipeline_perception.py` | 기존 공개 래퍼와 batch/crop/근거 ID 유지. YOLO 플라스틱 veto, latent 강등·명시 other와 parse 실패 대조, shadow의 flat 융합, R0/R1/R2·캐시/기하 배선, fast/full·busy·fallback 모델 호출 카운트를 고정 입력으로 확인. 선택·계획/모의 및 인식 골든 비교. |
| **P2 파지·놓기·안전 계산 / 최상** | `src/orch_settings.py`, `src/stage_plan.py`, `src/grasp_strategy.py`, `src/ik_pair_solver.py`, `src/non_prehensile.py`, `src/placement.py`, `src/drop_orientation.py`, `src/safety.py`, `src/pipeline/stages/grasp.py`, `src/pipeline/stages/placement.py`, `src/pipeline/rules/grasp.py`, `src/pipeline/rules/placement.py`, `src/pipeline/rules/safety.py`, `tests/test_pipeline_planning.py` | 기존 함수/타입 identity와 monkeypatch 포트를 유지. 외곽 종이 안정성→재배치, 점유/충돌 인접, 편심/실제 FK, 재파지 변형, 후보마다 놓기 재평가와 안전 첫 위반이 동일. 반올림 전 기존 safety report/관절열 비교 및 공통 골든 비교. |
| **P3 실행·확인·CLI/판 조립 / 최상** | `scripts/run_real_round.py`, `src/orchestrator.py`, `src/round_runner.py`, `src/stage_execute.py`, `src/pipeline/session.py`, `src/pipeline/round.py`, `src/pipeline/stages/execution.py`, `src/pipeline/stages/verification.py`, `src/pipeline/rules/session.py`, `src/pipeline/rules/execution.py`, `tests/test_pipeline_round.py` | 병렬 구간은 기존/가짜 stage 포트로 CLI·round·execution 공통 회귀. 통합 뒤 교체 없이 실제 stage를 조립해 등록 규칙과 trace가 일치하는지 확인. fast/순차의 가짜 ACK·부정확 열림·치명·재파지, deadline 동률·경계, 센서·기록 장애에도 호출 결과 안정. 모의/인식 골든 포함 전체 회귀. |

P1은 `object_card.py`, `vlm_ood_router.py`, `latent_fusion.py`, `qwen_state_judge.py`를 편집하지 않는다. 어댑터가 반환된 증거와 사유에 연결하며, 변경할 필요가 생기면 범위를 확장하기 전에 분리한다. P2는 `plan_types.py`·`kinematics.py`와 그리퍼 에셋을 편집하지 않는다. P3가 소유한 CLI/session에는 §2의 프레임·외부 depth·검증/Active Peek **조립 규칙**만 두고, P1이 소유한 내부 detector·재질·선택 알고리즘을 복제하지 않는다. 기존 테스트와 설정, 골든 팀의 스크립트/테스트/입력/기준선은 어떤 패키지도 수정하지 않는다.

### 실행할 명령

아래는 **후속 구현 단계**에서 실행할 오프라인 게이트다. 지정 해석기와 접근 차단된 환경에서만 실행하며, 실기 CLI는 호출하지 않는다. macOS 네트워크 차단 도구가 있는 환경에서 아래처럼 실행한다. `--compare`만 사용하고 `--record`는 기준선 팀 전용이다. 설계 작성 중 별도 팀의 `experiments/20261210_oop_refactor/GOLDEN_REPORT.md`와 CLI 옵션을 읽기 전용으로 확인했다. 별도 팀 보고는 선택·계획 43장면, 모의 7판, 저장 탑뷰 인식 10장으로 구성된다. **이 설계에서 결과를 재실행하지 않았다.**

```zsh
cd /Volumes/KAPR/Dofbot_LKW
oop_py=/Users/kapr/Projects/University/dofbot/.venv/bin/python
oop_golden=experiments/20261210_oop_refactor/golden_baseline.json
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

oop_offline() {
  rtk proxy sandbox-exec -p '(version 1) (allow default) (deny network*)' "$oop_py" -B "$@"
}
oop_test() {
  oop_offline -m pytest -q -p no:cacheprovider --ignore-glob='tests/._*' "$@"
}
oop_compare() {
  PYTHONHASHSEED=11 oop_offline scripts/golden_snapshot.py --compare "$oop_golden" &&
    PYTHONHASHSEED=23 oop_offline scripts/golden_snapshot.py --compare "$oop_golden"
}
oop_recognition() {
  oop_offline -m experiments.20261210_oop_refactor.golden_recognition
}

# P0
oop_test tests/test_pipeline_core.py && oop_compare
oop_offline scripts/describe_pipeline.py --format markdown
oop_offline scripts/describe_pipeline.py --format mermaid

# P1
oop_test tests/test_pipeline_perception.py tests/test_stage_select.py tests/test_perception_oop.py \
  tests/test_step_b_vlm_hybrid.py tests/test_live_detector.py tests/test_sheet_filter_v3.py \
  tests/test_latent_classifier.py tests/test_qwen3_mlx_classifier.py tests/test_vlm_ood_router.py \
  tests/test_object_card.py tests/test_run_real_round_latent.py &&
  oop_compare && oop_recognition

# P2
oop_test tests/test_pipeline_planning.py tests/test_stage_plan.py tests/test_grasp_strategy.py \
  tests/test_step_c_grasp_drop.py tests/test_drop_orientation.py tests/test_placement_5cm.py \
  tests/test_paper_box_and_pull_rake.py tests/test_modular_ik_and_round5_fixes.py \
  tests/test_safety.py tests/test_safety_equivalence.py && oop_compare

# P3 병렬 작업 확인
oop_test tests/test_pipeline_round.py tests/test_round_runner.py tests/test_stage_execute.py \
  tests/test_move_faults.py tests/test_time_limit_n_objects.py tests/test_arm_ports.py && oop_compare

# P3 통합 확인
oop_test tests && oop_compare && oop_recognition
```

- 원래 631개 통과·5 스킵(지시서) 범위를 약화시키지 않는다. 통합 실행의 전체 수는 추가된 골든/패키지 테스트 때문에 달라지므로 기존 회귀·신규·스킵 사유를 나눠 보고한다. 인식 실행의 모델/자료 부재는 **미확인**으로 기록하고 통과로 세지 않는다. 비교 불일치 시 첫 JSON 경로에 원래·현재 값과 규칙 ID를 남겨 원인 확인 전 통합 승인을 보류한다.
- 골든 byte 비교는 **정규화된 소수 3자리 기록**에 한정된다. 그 아래 변동과 비교 순서는 P1/P2/P3의 경계 픽스처 및 가짜 포트 명령열(phase, 송신 수·순서·각·duration, 재판독 횟수)로 별도 확인한다. P0와 P3는 trace on/off 및 실패 sink에서 같은 입력의 호출열·결과가 동일해야 한다.
- P3 통합 시 `describe_pipeline.py` 기본 출력에 7개의 주요 단계와 중첩 전이가 나오는지, §2 표의 등록 ID에 누락이 없는지, 규칙 순서/정책 메타데이터의 각 변경이 실행과 두 형식에 같이 나타나는지 확인한다. 이 방법은 단순히 목록을 표시하는 것과 실제 규칙 실행을 구분한다.

## 7. 위험과 방지

| 위험 | 방지 및 확인 |
|---|---|
| 파지 1개를 일찍 확정하고 놓기를 1회만 계산 | 후보별 놓기를 주입하고 실패 시 같은 IK/전략/프로필 루프 위치로 복귀. 점유·편심·좁은 호 실패가 다음 파지 후보로 이어지는 픽스처를 비교. |
| 모델 판단 통합이 재질·기하/장애물까지 바꿈 | anchor/잔여 제안/강등/재라벨/명시적 보류 처리의 순서와 허용 근거 분리. 원본 장면/변환후 후보/footprint·cup sidecar를 같이 비교. 보류 뒤 이웃 안전 검사에서도 장애물이 남는지 확인. |
| 타이브레이크·부동소수와 좌표 변환 차이 | stable sort, 동일 입력 list/tuple과 비교 부호, 각 단위와 offset 적용 위치, 실패 선택과 기존 반올림 시점 유지. 같은 값과 ±epsilon, 회전 반대 방향·경계 장면 검증. |
| 실패 예외/문구를 정제하다 폴백 조건이 바뀜 | 현재 `PlanError` 문자열 부분 일치, 단계별 최종 예외 체인, ACK 상태/조기 반환/서명 감지를 유지. 시간이 지난 뒤 성공한 이동을 재전송하지 않는 mock 포함. |
| 마감/시간 추정 또는 디버그 비용이 바뀜 | 두 시계 비교, 계획/실행 직전 가드, MLX timeout 상한, 재파지 예산 계산의 읽기 횟수/샘플 위치를 보존. trace는 이미 읽은 값만 기록, 동작 중 flush 없음. 가짜 시계의 동일성과 실제 시간 비용은 다른 주장이다. trace 비용이 마감의 결정에 영향을 주지 않는지는 승인 없는 실기에서 **미확인**이다. |
| 현행 예외 경로를 안전 보장으로 오인 | per-send는 현재 외부 정지 가드이며 일괄 hard deadline 아님(`stage_execute.py:349-364`). 복귀 일부는 끝점만 검사/기존 직행, 오류 복구 상승은 별도 plan-neighbor 검사 없이 기존 포트로 보냄(`stage_execute.py:251-297,389-422`). 문서와 trace에서 `legacy_fallback`으로 명시한다. 수정·실기 승인 없이 안전 개선을 주장하지 않는다. |
| 코드상 배치 성공을 과제 성공으로 오인 | 코드 검증은 반경/동종 예외/가림이며 과제는 맞는 색종이 위 물체 중심과 실제 그리퍼 열림(`configs/task_spec.json:37`). 특히 same_place_drop은 원점 이탈 없이도 검증 성공 가능(`CLI:137-180`). ACK·영상·위치 검증을 분리하고 현 판정의 변경은 별도 안정화 작업으로 남긴다. |
| 출처가 없는 임계값을 설계 명목으로 바꿈 | 설정·asset·레거시 코드 출처를 태그로 추적하고 현재 불변. `vision.json`의 근거 설명과 코드가 다르면 실제 입력/분기와 설정 파일 위치를 기준으로 테스트 작성. |

### 완벽하게 하기에 아직 부족한 것

- **P0 구현 게이트** — 프로그램 레지스트리와 trace 계약을 코드로 동결하고, 병렬 패키지마다 기존 스냅샷·테스트와 실제 adapter 호출열을 비교한다. 기준선의 3자리 정규화와 미포함 경로를 별도 경계 테스트로 보완한다.
- **P0 실기 승인 필요** — 실제 마감 후 이동·안전 복귀·관절 잔차·색종이 중심 도착·그리퍼 열림·무개입 여부는 모두 **미확인**이다. 승인된 실제 3물체 시험에서만 180초 기준, 명령/시간·검사/영상 증거를 대조한다. 6물체 360초와는 별도로 보고한다.
- **P1 후속 결정** — 기존 복귀/근접 동일지점 성공 예외를 강화할지는 동작 동일성 구현과 분리한다. 현재 마감/모션·눈앞 장면/녹화 상호작용에서 보강 판단을 위한 소스와 픽스처를 확보하되 임계값 변경은 이번 산출물에 포함하지 않는다.

완료

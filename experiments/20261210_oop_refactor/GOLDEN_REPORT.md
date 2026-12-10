# OOP 재구성 1단계-B 골든 스냅샷

## 결론

기준 커밋 `99c1b1a99bd7046ddeb0b1b3a205c3375f445c54`에서 선택·계획 43장면과 모의 7판을 기록했다. 선택·계획은 계획 완료 33장면, 후보 없음 6장면, 후보는 있으나 계획 불가 4장면이다. 별도의 인식 골든은 실기 기본 `hybrid` 백엔드와 실기에서 적용되는 latent `assist` 모드로 서로 다른 저장 탑뷰 10장을 검출한 결과다.

## 조건과 기록 범위

- `golden_cases.json`이 고정 입력의 출처다. 기존 테스트 물체의 수치를 복사하고, 일부 합성 사례는 명시적으로 위치나 재질·신뢰도를 바꿨다. 색종이 중심, 안전 범위, 파지·놓기 설정, 시간 제한은 현재 `configs/*.json`에서 읽는다. 고정 입력은 비교 때 원자료 디렉터리를 다시 조회하지 않는다.
- 실기 기록에서 12월 7일 31개 메타에는 `target_obs`가 없었다. 12월 8일 46개 중 34개, 12월 9일 49개 중 49개에 해당 필드가 있었고, 두 날짜에서 재질별 한 건씩 총 6건을 사용했다. 저장 관측값 하나만 입력하므로 당시 이웃 배치나 과거 `plan_meta`를 재현한다는 뜻은 아니다.
- 선택·계획은 `scripts/golden_snapshot.py:104`에서 생산 `select_candidates`와 `OracleOrchestrator._plan_first_feasible`을 호출한다. 이 경로는 실제 프로필 폴백 검사, 후보 건너뛰기, 잔여 시간에 따른 비파지 계획을 포함한다. VLM은 장면별 ID를 담은 가짜 크롭으로 응답을 고정하고, 재라벨·보류·우회는 생산 브리지와 선택 코드가 결정한다. latent 이견 입력도 고정했다.
- 계획에는 후보 순서와 재질·신뢰도·출처·자세, 판정 메모, 선택된 대상, 전략·프로필, 실패 사유 또는 폴백 메모, 파지 tip·패드 높이·닫기 각, 실행 waypoint 전체, 놓기 방식·목표·J5와 놓기 waypoint를 담았다.
- 모의 판은 `scripts/golden_snapshot.py:165`에서 실제 `SimulatedArm`과 `OracleOrchestrator.run_round`를 호출한다. 가짜 시계에는 가상 명령 시간, 정착 대기 시간, 지정한 첫 시야 관측 시간만 더한다. 시도 순서, 개별 성공·포기·치명 여부와 실패 문자열, 명령·웨이포인트, 판 종료 사유를 기록했다. 모의 성공 확인은 해당 물체를 다음 관측에서 제거한다. 3/6개 시간은 실기 `--n-objects`와 같은 `load_orchestrator_settings(n_objects=...)`로 계산하며 실기 CLI 본문은 실행하지 않았다.
- 정규 JSON은 UTF-8, 키 정렬, LF 끝개행을 쓴다. 출력 수치에는 Python `round(값, 3)`을 적용한다(가장 가까운 값, 정확히 중간일 때 짝수, 부동소수점 표현 기준). 좌표·치수는 cm, 각도는 도, 명령 시간 정수는 ms다. `-0.0`은 `0.0`으로 통일하며, 문자열·정수·배열 순서는 바꾸지 않는다. 비교는 정규 JSON의 바이트로 하고, 불일치 시 종료 코드 1과 첫 차이 경로를 출력한다.
- 인식은 `golden_recognition.py:37`에서 실기 기본 인자 해석·latent 예열과 `DetectorFactory`를 사용한다. 에피소드별 고정 탑뷰 한 장과 당시 기록 관절각을 입력하고, 프레임마다 자세 이력을 초기화한다. 입력 JPEG 해시, 검출 순서·ID, 재질·신뢰도, xy·치수·자세·yaw를 기록한다. 인식용 테스트만 `slow`이며 데이터나 모델이 없으면 그 이유를 표시해 건너뛴다.

## 고정 선택·계획 장면 43개

| 범위 | 장면 ID |
| --- | --- |
| 기본·단독 | `empty`, `standard_three`, `paper_alone`, `vinyl_alone`, `standing_bottle` |
| 외곽 종이·끌어오기 | `edge_paper`, `edge_flat_paper`, `far_paper_full_budget`, `far_paper_low_budget`, `far_paper_no_reposition`, `interior_preferred_over_far_paper` |
| 초코파이 펼친 봉지 | `opened_choco_alone`, `opened_choco_with_neighbor` |
| 병·컵 자세 | `lying_bottle`, `inverted_cup`, `lying_cup`, `standing_wide_cup`, `near_standing_bottle`, `side_standing_bottle` |
| 작업 호 경계·후보 전환 | `workspace_arc_outside`, `workspace_behind_base`, `workspace_outside_then_feasible` |
| 색종이 점유·이탈 여유 | `own_sheets_only`, `wrong_sheet_priority`, `occupied_vinyl_adjacent_skip`, `occupied_plastic_destination`, `occupied_sheet_history`, `no_occupied_sheet_history` |
| VLM 판정 | `vlm_unknown_accepted`, `vlm_unknown_abstained`, `vlm_unknown_policy_skip`, `vlm_small_noise`, `vlm_low_relabel`, `vlm_low_abstain_keeps_yolo`, `vlm_plastic_demotion_veto` |
| latent 이견·보류 | `latent_material_dispute`, `latent_ood_vlm_abstains` |
| 12월 8일 메타 | `recorded_20261208_145802_paper`, `recorded_20261208_145340_vinyl`, `recorded_20261208_145510_plastic` |
| 12월 9일 메타 | `recorded_20261209_010546_paper`, `recorded_20261209_010506_vinyl`, `recorded_20261209_010726_plastic` |

대표 결과는 펼친 봉지의 `edge_pinch`, 넓은 컵의 `rim_pinch`, 뒤집힌 컵의 `inverted_body_enclose`, 자기 색종이 점유 시 `adjacent_occupied_sheet`다. 같은 외곽 종이에서 잔여 100초는 `lateral_rake`를 만들지만 30초는 계획하지 못했다. 색종이 가장자리의 같은 비닐은 판 내 배치 이력이 있을 때만 이탈 히스테리시스로 제외됐다.

## 모의 판 7개 실측

| 판 | 한도 / 가상 경과(s) | 시도 ID 순서 | 성공 / 종료 |
| --- | ---: | --- | --- |
| `three_default` | 180 / 50.996 | 1 → 2 → 3 | 3 / 목표 3개 완료 |
| `six_explicit` | 360 / 99.787 | 3 → 21 → 1 → 19 → 2 → 20 | 6 / 목표 6개 완료 |
| `three_deadline` | 180 / 180.000 | 없음 | 0 / 시간 제한 180초 |
| `six_deadline` | 360 / 360.000 | 없음 | 0 / 시간 제한 360초 |
| `six_endgame` | 360 / 355.000 | 없음 | 0 / 5초 남아 새 집기 차단 |
| `three_retry` | 180 / 68.310 | 1 → 2 → 3 → 1 | 3 / 첫 확인 실패 후 재시도 |
| `three_fatal` | 180 / 6.053 | 1 | 0 / 모의 서버 불통으로 치명 중단 |

## 재현과 결정성

지정 가상환경의 Python을 사용했다. 아래는 작업 디렉터리에서 쓰는 재현 명령이다. 측정 실행에서는 프록시 6종을 제거하고 macOS `sandbox-exec`로 네트워크와 지정 원본 저장소 및 허용 산출물 디렉터리 밖 작업 트리 쓰기를 차단했다. 전체 테스트에만 대시보드 시험용 루프백 통신을 허용했고, 루프백에서도 장비 포트 `:5558`·`:5560`는 차단했다. AppleDouble은 원자료의 정확한 파일명으로 읽고 전체 테스트 수집에서 `tests/._*`를 건너뛰었다.

```zsh
golden_dir=experiments/20261210_oop_refactor
golden_py=/Users/kapr/Projects/University/dofbot/.venv/bin/python
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=1 COPYFILE_DISABLE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
# 기준 커밋에서 최초 기록할 때만 --record를 사용한다.
"$golden_py" scripts/golden_snapshot.py --record "$golden_dir/golden_baseline.json"
PYTHONHASHSEED=11 "$golden_py" scripts/golden_snapshot.py --compare "$golden_dir/golden_baseline.json"
PYTHONHASHSEED=23 "$golden_py" scripts/golden_snapshot.py --compare "$golden_dir/golden_baseline.json"
"$golden_py" -m experiments.20261210_oop_refactor.golden_recognition
"$golden_py" -m pytest -q tests --ignore-glob='tests/._*'
```

| 실행 | 실제 경과(s) | 결과 |
| --- | ---: | --- |
| 핵심 기준선 기록 | 25.84 | 종료 0 |
| 핵심 비교 1회차, `PYTHONHASHSEED=11` | 25.42 | 일치, 종료 0 |
| 핵심 비교 2회차, `PYTHONHASHSEED=23` | 24.68 | 일치, 종료 0 |
| 선택 인식 별도 프로세스 비교 | 30.79 | 10장 일치, 종료 0 |
| 차이 경로·CLI 종료 코드 표적 테스트 | 0.47 | 6 통과 |
| 전체 `pytest -q tests` 재실행 | 167.97 | **639 통과, 5 건너뜀, 하위 시험 631 통과**, 종료 0 (pytest 166.97초) |

`golden_baseline.json` SHA-256은 `ec90f45d3378b63db469000848c6e78eaef7c991ba71a43a7d809ea1080439e6`이며, 인식 기준선 SHA-256은 `322e9a6ad98298d1dbaa082a50c89d3ef9f193fdf2a05b74a67435b8a69552ba`다. 인식 10장에는 총 37개 검출 결과가 있으며, 별도 프로세스 재생에서도 소수 3자리 정규 JSON이 정확히 일치해 별도 허용 오차는 적용하지 않았다. 상대 프레임 경로와 검출값은 `golden_recognition_baseline.json`에 기록했다.

초기 전체 실행에서는 모든 소켓을 막아 대시보드의 로컬 HTTP 시험 1건이 실패했고, LeRobot 임시 인코딩을 exFAT에 두어 `shutil.rmtree`의 `FileNotFoundError`로 데이터셋 관련 실패 1건과 설정 오류 8건이 발생했다. 대시보드용 루프백과 기본 APFS 임시 공간에서 표적 테스트 및 전체 재실행이 모두 통과했다. 최종 건너뜀 5건은 기존 옵트인 MPS·MLX 스모크이며, 신규 저장 영상 `slow` 시험은 통과했다. 새 Python 파일 3개의 정적 규칙 검사에서도 위반이 없었다. 기존 테스트 및 생산 코드는 수정하지 않았다.

## 미확인과 다음 행동

- **미확인** — 실제 Pi 연결과 팔 구동, 실기 파지·배치 성공률, 물리 접촉·관절 잔차, 180초/360초 실제 종료, 실기용 스트리밍 명령, 녹화 및 카메라 드리프트. 모의 검증은 물리적 성공 증거가 아니다.
- **미확인** — 실제 VLM 응답과 latency, 별도 `open_world_logit` 라우터, 손목 Active Peek, 라이브 카메라 연속 프레임 동작. 단일 저장 프레임 검출은 정답 라벨 대비 정확도 평가가 아니며 다른 하드웨어·모델 버전에서 같은 수치가 나오는지도 미확인이다.
- OOP 변경 후 이 기준선을 재기록하지 않고 `--compare` 및 전체 테스트를 실행한다. 차이가 나면 경로의 입력·판정 근거를 먼저 확인하고 의도된 변경인지 판단한다.

## 2026-12-10 오버홀 재기록 (백업 후)

- **백업**: `golden_backup_pre_overhaul/`에 재기록 전 `golden_baseline.json`·`golden_ext_baseline.json`과 전체 차이 목록(`golden_main_diff.txt` 20개 경로, `golden_ext_diff.txt`)을 남겼다. 차이 나열 도구: `golden_diff_all.py`.
- **필드 목록 변경 없음**: `DetectedObject`·`PickPlan`·`DropPlan`·`MoveStep`·`PickResult` 직렬화 필드는 그대로다. 값만 바뀌었다.
- **주 골든에서 바뀐 장면 2개**(`vlm_low_relabel`, `latent_material_dispute`):
  - 원인: 투명 비닐(규격 물체 아님) 규칙 높이를 사용자 실측 4.5cm로 바꿨다(`configs/task_spec.json height_rules.vinyl.measured_height_cm`). 종전 값은 1.53cm와 2.21cm다.
  - 결과: 위 대기 높이(윗면 + 3.0cm)와 경유점이 올라갔다. 집기 자세(`grasp_servo_deg`·`grasp_tip_cm`)와 닫힘각은 그대로다.
  - 나머지 장면은 일치한다. 초코파이 계열 `opened_choco_*`도 일치한다. 이 장면은 `known_object`가 없는 일반 비닐 `edge_pinch`라 새 초코파이 정책 대상이 아니고, D1.4 비닐 가파른 J5 여유가 기본 꺼짐이라 바뀌지 않는다.
- **확장 골든(`cli.main.ports`)**: 실행 직전 확정 계획을 기록하는 `run_state(phase=executing, active_plan)` 호출 1건이 19번째에 들어갔다(D5 대시보드 정합). 이 1건을 빼면 나머지 46건과 다른 모든 경로가 기준선과 같다.
- 새 SHA-256 `golden_baseline.json`: `7ce092996298011c89655b11fafed0981b9b760f83d33c839783b97eae6cfadf`
- 새 SHA-256 `golden_ext_baseline.json`: `16e3db902d52c63fe59b3a194f93f0da4e89f670dee9211abd484ddc96d3d7bb`
- **인식 골든(`golden_recognition_baseline.json`, 백업 후 재기록)**: 저장 프레임 10장 중 8장에서 바뀐 것은 비닐 물체 1개씩뿐이다.
  - 높이: 2.21cm → 4.5cm(사용자 실측). 1장은 깊이·납작 융합으로 2.55cm.
  - 좌표: 재투영 평면이 0.5·h를 따라 올라가 x·y·w·l이 0.05~0.4cm 이동했다.
  - 자세·재질·개수 변화와 플라스틱(요플레) 변화는 없다.

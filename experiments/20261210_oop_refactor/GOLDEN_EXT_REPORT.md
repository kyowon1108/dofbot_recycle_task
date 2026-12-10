# 경량 OOP 재구성 C — 실기 경로 확장 골든

## 결론

실기 실행기 14개 시나리오, 계획 3개, 360초 판 가드 2개, CLI 옵션 3세트와 실기 `main()` 배선을 고정했다. 기준선은 메인 폴더와 분리한 APFS 작업 트리의 `62eedf643b7d6c056f09988c0cd1025dc7e38d9a`에서만 기록했다.

## 조건과 기록 계약

- 격리 경로는 `/private/tmp/claude-501/s/760722291689/scratchpad/wt_62eedf6`다. 실행 CWD와 `PYTHONPATH`를 이 작업 트리 및 그 `src`로 지정했다. `scripts/run_real_round.py`와 `dofbot_hybrid.stage_execute`의 실제 로드 경로가 모두 이 트리 안임을 확인했다. 그 트리의 `src`·`configs`·기존 `scripts`는 커밋과 일치했다.
- Git에 포함되지 않은 필수 기구학 자산 `src/dofbot_hybrid/assets/gripper_geom.npz`는 메인에서 읽어 별도 작업 트리에만 복사했다. 원본·복사본의 SHA-256은 동일한 `14dd24b76d510c4016a3b7582f5bbb237f5cf8a765e2ab234caeaa9cd1581c93`이다. 팀 원본 저장소는 수정하지 않았다.
- `golden_ext_ports.py:50`의 서버 대역을 실제 `HardwareArm`·`HardwareFrames`에 연결했다. 명령 종류·순서, 목표 관절각/스트림 웨이포인트, duration(ms), 허용 오차·보정 옵션, 상태 조회와 카메라 호출을 순서대로 담았다. 단독 실행 시 상태 조회 수가 재판독 횟수이며, CLI에서는 초기·종료 상태 조회도 포함한다. 모의 경과 시간에 CPU 시간은 포함하지 않는다.
- `scripts/golden_ext.py:65`는 생산 실행을 호출하고 `PickResult`의 명령, 경고, 사유, 재파지 횟수, 결과 계획, 마지막 상태를 기록한다. 판 가드는 `RoundResult`에서 시도와 정지 사유를 기록한다. 기존 핵심 골든과 같은 UTF-8 정규 JSON을 쓰며, 실수는 Python `round(값, 3)`으로 반올림하고 음의 0은 통일했다. 불일치 시 종료 코드 1과 첫 차이 경로를 출력한다.
- `golden_ext_cli.py:65`에서 실기 `main()`과 설정 로더, 오케스트레이터 팩토리·실제 비전 세션을 실행했다. 팔·카메라·모델·녹화·오버레이·상태 파일 쓰기만 대역이다. 재구성본의 결정 로그도 메모리 판정은 실행하고 디스크 출력만 차단한다. CLI에 넘기는 승인 플래그는 가짜 서버 시험용이며 플래그 없이 호출했을 때의 거절도 기록했다.
- 모든 검증은 지정 Python과 오프라인 환경변수로 실행했다. macOS 프로세스 샌드박스가 네트워크 및 팀 원본과 작업 범위 밖 파일 쓰기를 차단했고, 하네스도 소켓 연결·연결 확인을 차단했다. Pi, 장비 포트, 실제 팔은 사용하지 않았다.

## 시나리오와 관측 결과

| 범위 | 장면 | 기준선 관측 결과 |
| --- | --- | --- |
| 정상 고속·순차 | `fast_ok`, `sequential_ok` | 둘 다 집고 놓음. 고속만 집게·스트림 요청, 순차는 관절 요청만 |
| 빈손 뒤 재파지 | `empty_regrasp_ok` | 지연 응답을 한 번 읽어 빈손으로 판정한 뒤 `next_j5` 재파지 성공 |
| 빈손 예산 소진 | `empty_regrasp_attempts_exhausted`, `empty_regrasp_time_exhausted` | 전자는 1회 다시 쥔 뒤에도 빈손, 후자는 물체당 0.5초 시험 예산으로 재파지 생략. 둘 다 `empty_close`와 안전 복귀 |
| 집게 정체 | `j6_stall_recovers`, `j6_stall_retreats` | 집게 재시도와 상태 재판독 각 1회. 복구 시 정상 완료, 계속 정체 시 `j6_stall` 복귀 |
| 손목 확인 | `wrist_blank_aborts`, `wrist_missing_continues` | 검은 JPEG는 `wrist_blank` 중단. 영상 없음은 현재 동작대로 통과 |
| 운반·놓기 확인 | `carry_check_fails`, `after_pick_fails` | 운반 중 원점에 남은 물체가 보이면 놓기 전에 복귀. 놓고 나서 원점 이탈과 도착점 확인이 모두 실패하면 `motion_ok=True`, `success=False`, 상태 `missed` |
| 이동 복구·포기 | `joints_recovery_succeeds`, `joints_recovery_exhausted` | HTTP 400 한 번은 상태 재판독·J2 상승·같은 이동 재시도로 복구. 반복 거부는 복구 2회 뒤 해당 물체를 포기하고 안전 복귀 |
| 연쇄 이동 대체 | `stream_rejected_to_joints` | 스트림 400 뒤 두 후퇴 웨이포인트를 관절 명령으로 실행 |
| 프로필 폴백 | `profile_fallback_allowed`, `profile_fallback_rejected` | 서버 등가 검사 프로필을 `extended_verified`로 둔 시험은 폴백 성공. 기본 `conservative` 검사는 같은 종이 계획을 거절 |
| 극좌표 놓기 | `polar_j1` | 기존 동일 반경·높이 픽스처에서 생산 `plan_center_drop`이 `polar_j1` 선택 |
| 360초 판 실행 직전 가드 | `six_endgame`, `six_deadline` | 비전이 시간을 써서 355초/360초에 도달하면 각각 엔드게임/절대 마감으로 새 팔 명령 없이 종료 |
| CLI 옵션 | `defaults`, `six_force`, `explicit_overrides` | 기본 3개·180초, 6개·360초, 성공 목표 별도 지정, 강제 VLM 문턱, latent와 파지·재배치 플래그 전달 |
| CLI 전체 배선 | `cli.main` | 승인 없음 거절. 6개 설정에서 플라스틱 필터로 모의 플라스틱 1개만 집고 놓기 확인, 판 종료, stage policy `off → risk` 복원, 최종 오버레이 요청과 검출기 종료 |

## 검증

별도 작업 트리에서 `scripts/golden_ext.py --record`를 실행한 뒤, 같은 커밋에서 `--compare`를 서로 다른 `PYTHONHASHSEED=37,53`의 두 프로세스로 실행했다. 메인에서는 `--compare` 및 `pytest -q tests/test_golden_ext.py`만 실행했다. 기준선 SHA-256은 `bf4dec56d5929afecc9acd7551c18886116da1052d22bc8e2786cbe90f758571`이다.

| 최종 실행 | 실제 경과(s) | 결과 |
| --- | ---: | --- |
| 별도 작업 트리 기준선 기록 | 5.72 | 종료 0 |
| 별도 작업 트리 비교 1회차 | 5.23 | 일치, 종료 0 |
| 별도 작업 트리 비교 2회차 | 4.63 | 일치, 종료 0 |
| 메인 작업 폴더 비교 | 5.75 | 일치, 종료 0 |
| 메인 신규 확장 테스트 | 5.96 | 18 통과, 종료 0 (pytest 5.10초) |

비교는 그 시점의 작업 트리를 평가했다. 기존 핵심 골든 스크립트·기준선은 수정하지 않았으며, 새 Python 파일 4개의 정적 규칙 검사도 위반 없이 끝났다. 검증 뒤 임시 자산과 하네스 복사본을 지우고 `git worktree remove`로 별도 작업 트리를 정리했다.

## 미확인과 다음 행동

- **미확인** — 실제 Pi·팔·녹화 스레드·카메라·서버 응답 지연 및 물리적인 파지·배치 성공, 서버와 맥 프로필의 실제 동등성, 실기 360초 완주. 360초 시험은 실제 경과나 실물 6개 완주가 아닌 6개 설정의 마감 가드 검증이다.
- **미확인** — 실제 VLM·latent 추론, 손목 Active Peek 이동·깊이·카메라 드리프트, 디스크 로그와 실시간 영상 IO. CLI 시험은 모델의 로드 요청과 설정 배선을 검증하고 이들 장치나 모델 자체를 시험하지 않는다.
- 이 작업에서는 신규 확장 테스트를 실행했고 전체 `pytest -q tests`는 실행하지 않았다. 이후 재구성 변경은 메인에서 확장 기준선을 읽어 비교하고, 별도 근거 없이 기준선을 재기록하지 않는다.

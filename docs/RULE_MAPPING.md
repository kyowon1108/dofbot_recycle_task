# 기존 규칙 매핑표 (`RULE_MAPPING.md`)

기존 `dofbot-team/`, `wt/integ2/` (`LKW/w-integ2`, `d3d17d1`, 2026-12-06), `wt/real/` (`review_20261207_grip`, 2026-12-07)의 규칙을 **`/Volumes/KAPR/Dofbot_LKW` 하이브리드 구조**로 어떻게 이식·완화·폐기하는지 1:1로 매핑한다.

## 1. 유지 (Keep — 실측·검증으로 증명된 핵심 자산)

| 기존 출처 | 규칙 / 자산 | 매핑 위치 | 비고 |
|---|---|---|---|
| `dofbot/services/camera_server.py` | 통일 카메라 서버(5558), 리본 `1296×972@30fps` (`1975cc84`), 손목 `640×480@20fps` (`3c1d169a`) | `configs/cameras.json`, `hw_client.py` | Pi에서 systemd `dofbot-camera`로 상시 실행 |
| `config/calib/*`, `meas/ribbon_pose_현재.json` | KDU 11-16 어안 렌즈 보정(0.30px) + 11-30 ArUco PnP 외부 보정(1.35px) | `configs/calib/` | `ribbon_pose_current.json`으로 복사 |
| `seg26m_v10_best.pt` (`w-vision`) | 리본 재질 분할 기본 모델 v10 (색종이 오검출 0/6) | `models/yolo/seg26m_v10_best.pt`, `vision_bridge.py` | SHA-256 `49cca241...` 검증 |
| `LKW_safety.py` (`wt/integ2`) | 바닥(`body 1.0cm`, `pad 0.2cm`), 상한 `33cm`, 베이스 기둥(`r=4.0, h=10.7`), 앞 상자(`x=3.2, y=5.3, z=3.6`), 카메라 보호(`7.0cm`), 이웃 원기둥 3D 분리축 | `configs/safety.json`, `src/dofbot_hybrid/safety.py` | 교수님 우려("이웃 물체 밀어 날리기") 방지 핵심 |
| `fable_재구성.md` 1·2·4 (`w-engine`) | ① 판 정지는 마감/정지/서버불통만, ② 집기 직전 지도 1장 고정(운반 중 재관측 금지), ④ J6 신호만으로 중단 금지(원래 자리 비움/색종이 도착 결과로 판정) | `docs/ARCHITECTURE.md`, `vla_runner.py` | 12/05 9판 연쇄 정지 해결책 |
| `LKW_place_motion` (`drop_above_grasp_tip_cm`) | 집은 손끝 높이 + `0.5cm`에서 놓기 | `configs/sheets_5cm.json`, `placement.py` | 12/05 9판 8cm 높이기 낙하 실패 방지 |
| `pi/LKW_robot_server.py` (`w-stream`, `w-srvfast`) | `/stream` 경유점 연쇄, `/gripper` 닫기 정체 `ok` 처리, `check_fast`, `arrive_fast`, 3단계 회수 사다리 | `configs/server_speed.json`, `hw_client.py` | **실기 배포 시 Pi RAM 서버를 `wt/integ2` 기준으로 올릴 때 적용** |

## 2. 통합·완화 (Simplify / Relax — 과잉 복잡도 제거 및 12/07 실측 반영)

| 기존 규칙 (문제점) | 새 하이브리드 매핑 | 근거 |
|---|---|---|
| `LKW_grasp_plan.py` + `LKW_skills.py`의 **6개 이산 집기 모드** (`vtop/top/side/low/flat/lying`) 및 모드별 예외 분기 | **`kinematics.solve_continuous_pitch()` 단일 연속-피치 IK** (거리·요청에 따라 수직 `0~25°`, 비스듬 `25~55°`, 정면 `50~78°` 자동/수동 선택) | 12/07 손 교시: 가까우면 수직(79° below horiz), 멀면 정면/비스듬(36°/22°)이 하나의 연속 스펙트럼임 |
| `LKW_robot.py` J3/J4 `0°` 하드 클램프 + `MAX_SHOULDER_LOAD=70` (IK는 `0.93 = 65.1`) → `z=1cm`에서 `23.5cm`까지만 도달 | `configs/arm_limits.json` **프로필 이중화**: `conservative`(기존 70) 기본 유지 + `extended_unverified`(J3/J4 `-25°`, load `78`) 준비 | 12/07 손 교시에서 근거리 J3 `-15°`, 원거리 `26.9cm`(load `73.4`), 최원거리 `29.1cm`(load `76.9`) 확인. 단 **토크 ON 처짐 미확인**이라 분리 |
| `LKW_place_sheets.json` **물체 전체 발자국 포함** + `0.5cm` 격자 전수 IK + 8초 `TIME_BUDGET` | `configs/sheets_5cm.json` + `placement.py`: **전 재질 5cm 색종이 중심 판정(`center_on_sheet`)** + **극좌표 J1 회전 우선** | 12/07 5cm 색종이 교체 후 기존 규칙 4건 실패(`FOOTPRINT_OUTSIDE/TOO_LARGE`). 과제 규정은 "맞는 색종이로 옮겨 놓으면 성공" |
| `LKW_sheet_geometry.py:101` 색종이 검출 크기 `7~24cm` 하한 | `sheets_5cm.json`에 `detector_min_side_cm: 3.5` 명시 (추후 검출기 연결 시 적용) | 12/07 실측 5cm 윤곽(`4.8~5.4cm`)이 기존 7cm 하한에 걸려 버려짐 |

## 3. 미결 하드웨어 이슈 (Open Issue — 12/07 실기 기록)

| 항목 | 12/07 실측 결과 (`wt/real/members/LKW/review_20261207_grip/README.md`) | 향후 조치 |
|---|---|---|
| **집게(J6) 닫기 무반응** | 1차(`12/6/0Hz`): `0Hz`에서도 무반응 발생(닫기 6/60, 열기 0/60).<br>2차(`0Hz`, 읽기→쓰기 `0ms` vs `50ms`): **`0ms` 6/20, `50ms` 6/20**으로 **간격 가설 기각**. 5회 연속 몰림 및 재전송 8/12 재무반응 → 통신 누락이 아닌 **집게 서보/MCU 상태(발열·과부하·30° 끝단)** 추정 | 열림 기본각 `30°→40°` 시험, `0x1D` 그룹 쓰기로 집게 전송 시험, 휴식 후 온도/전압 확인 |

## 4. 폐기 (Drop)

- `w-table` 미리 계산된 놓기 캐시 표(`place_table.npz`) — 4070 실측 이득 없음(`160.1s` vs `162.6s`, `work_integ2.md` 3절 16번).
- 운반 중 실시간 지도 재관측 — 팔 가림/유령 장애물 유발(`fable_재구성.md` 2번).
- 15cm 색종이 전제 발자국 포함 규칙 — 과제 5cm 색종이 규격과 양립 불가.

# Pi 로봇 서버 사본: 힘 빼기·넣기 `/torque` 추가 (2026-12-10)

대시보드 '힘 빼기/넣기'·'이동 재개' 버튼을 위해 Pi 로봇 서버(`5560`)에 힘을 다시 넣는 경로를 더한 사본이다.
**Pi에는 아직 배포하지 않았다.** 배포·서버 재시작은 사람이 승인한 뒤 직접 한다(AGENTS.md 1절).

## 1. 복사 출처와 해시

원본(읽기 전용): `/Users/kapr/Projects/University/dofbot/wt/integ2/members/LKW/pi/`
(저장소 `wt/integ2`, 브랜치 `LKW/w-integ2`, HEAD `39b787d`, 두 파일의 마지막 커밋 `7661aa7` 2026-12-06 17:26. 두 파일 모두 미커밋 변경 없음)

| 파일 | 원본 sha256 (바이트) | 이 사본 sha256 (바이트) | 바꾼 것 |
|---|---|---|---|
| `LKW_robot_server.py` | `1ecfddfcf3384c47a15003f1579f9bb0ebb2f2eeeefca1f841b5bed0fc250000` (120,952) | `673bf3c3ca33beb054b6d97c9fd1a0a898b43af1ddbc4dfbb0b2a06fa58b180c` (128,289) | `/torque`, `/state.torque_released`, `/resume` 거부 문구 |
| `LKW_armlib_i2c.py` | `e102a04bd42e8f59fe7805d7c8b298e961094980f6d9636a7b9de71fe874974b` (8,581) | `6430e1f169525db83862c6b6bd829b7712ad0b8ea628cd8177616465ca52fcd9` (8,945) | `torque_on()` 추가 |
| `__init__.py` | (원본에 없음) | — | 맥 시험에서 `pi.LKW_robot_server` 를 import 하려고 둔 빈 표시. **배포 대상 아님** |

원본 `pi/` 의 다른 파일(`LKW_pair_lab.py`, `LKW_stream_lab.py`, `LKW_variant_lab.py`, `LKW_cam_rescan.sh`)은 서버가 import 하지 않아 복사하지 않았다.

### 서버가 실행 중 읽는 나머지 파일(바꾸지 않아 복사하지 않음)

import 와 `members/LKW/LKW_pi_bundle.py` 묶음 목록을 따라 확인했다. 경로는 `wt/integ2` 기준.

| 파일 | sha256 (2026-12-10 디스크 내용) | 비고 |
|---|---|---|
| `members/LKW/LKW_robot.py` | `ff19a91440d22bfbd8bafdfe806cd33e69c1484f5328edad4efcc1c7536486e7` | **원본 작업 트리에 미커밋 변경 있음** |
| `members/LKW/LKW_safety.py` | `205e2a22eb3c7539094e292f413c299edef6847f13f2283ade549f747f4e5ee5` | |
| `config/lkw_safety.json` | `62e8fea5e155d692601611fc593602eddd215d9cd73a97a8c7d191f24e402472` | |
| `config/lkw_server_speed.json` | `3c77e55e12599633f7042c5f41759ad794a85ce77b559030ef3c4fac2864780d` | **원본 작업 트리에 미커밋 변경 있음** |
| `members/LKW/ref/jyh_gripper_20261116/j6_gap_table.csv` | `a3c188d6fe2cd3554018a3cc54a17e8e4ef0e4832002bf6910d7da058576e709` | |
| `dofbot/kin/arm_model.py` | `edbfdb162292f6d9b5edd05aeed1dc1ab1a6d15eb8bc0b19d0198fbb7fe886cd` | |
| `dofbot/kin/arm_model2.py` | `47f81c82ce7cb824c228d7777e20594a8d18002907d064b9b2262026edf7ec9f` | 묶음에서는 npz 경로만 바꿔 넣는다 |
| `dofbot/kin/gripper_geom.npz` | `14dd24b76d510c4016a3b7582f5bbb237f5cf8a765e2ab234caeaa9cd1581c93` | |

## 2. 바꾼 동작

- `POST /torque {"on": false}`: `/stop {"torque_off": true}` 와 같은 상태 변화(정지·읽기 전용·`torque_released=True`).
  다른 점 두 가지.
  - 이동 요청을 처리하는 중(명령 잠금)이면 409로 거부한다. 이 경로는 손 교시용이라 움직이는 팔에서 힘이 빠지지 않게 했다.
    비상 토크 해제는 지금처럼 `/stop` 이 맡는다(바꾸지 않음).
  - 토크 끄기를 `stop()` 안에서 한 번, 그 뒤 50ms 띄워 한 번 더 보낸다(근거는 3절).
- `POST /torque {"on": true, "confirm": "힘 넣기"}`: 힘이 빠졌을 때만 받는다. 순서:
  1. 6축을 새로 읽는다. 하나라도 못 읽었거나 명령 한계(`LIMITS` = `LKW_robot.LIMITS`) 밖이면 관절 이름과 값을 알려 주고 아무것도 쓰지 않는다.
  2. 50ms 띄우고 그 실측 자세를 목표로 쓴다(그룹 0x1E 시간 500ms · 0x1D 목표, `transmit(..., safety_hold=True)`).
  3. 50ms 간격으로 토크 켬(0x1A=1)을 두 번 보낸다.
  4. `torque_released=False`. 정지 사유를 `힘 넣음 · 이동 재개 확인 대기` 로 두고 **정지(읽기 전용) 상태를 그대로 둔다.**
  5. 1초 뒤 다시 읽어 응답에 `after_deg`, `drift_max_deg` 로 남긴다(기록용이고 판정에는 쓰지 않는다).
- `POST /resume {"confirm": "재개"}`: 예전에는 토크 해제 뒤 항상 거부했다("서버를 다시 켜야 합니다").
  이제는 `/torque` 로 힘을 넣어 `torque_released=False` 가 된 뒤에만 통과한다. 다른 조건은 그대로다.
- `GET /state` 에 `torque_released`(bool)를 더했다.
- 감독 모드·시작 승인(`motion_authorized`)·자동 세션·1회 승인(`--once`) 조건은 `/resume` 과 같게 막는다.
  I2C 쓰기 실패 잠금(`driver.fault`)이면 둘 다 거부한다.
- 힘 넣기 중 I2C 쓰기가 실패하면 `torque_released` 를 True 로 둔다. 응답은 503이고, 잠금이 걸려 재개도 거부된다.

## 3. 힘 넣기 순서의 근거

- **사실(기록)**: 12-07 LKW 손 교시 도구 `members/LKW/LKW_hand_guide.py`·`LKW_hand_resume.py` 가 같은 순서를 썼다.
  지금 실측 자세를 목표로 먼저 쓰고, 그다음 0x1A=1 을 50ms 간격으로 두 번 보냈다.
  `review_20261207_grip/README.md` 3절에 따르면 이 순서로 토크를 켠 뒤 이어진 이동은 오차 0.4°, 무반응 없이 끝났다.
- **사실(기록)**: 같은 README 1절. 읽기 직후(0.1ms) 보낸 토크 끄기는 무시됐고, 50ms 띄워 두 번 보내자 적용됐다.
  같은 날 집게 2차 시험에서는 간격의 효과가 기각됐다. 그래서 원인은 미확인이고, 50ms·두 번은 절차만 따른 것이다.
- **사실(기록)**: 토크가 꺼진 동안 관절 읽기가 됐다. `LKW_hand_guide.py` 가 0.2초마다 2010번(475초) 읽었다. 다만 서버의 12Hz 읽기 스레드로 읽은 적은 없다(미확인).
- **추정**: 힘이 빠진 동안 MCU·서보에는 힘을 뺀 순간의 옛 목표가 남는다. 먼저 켜면 그 목표로 튈 수 있어 목표를 지금 자세로 먼저 덮는다.
- **미확인**: 순서 없이 켜면 실제로 튀는지, 목표 쓰기만으로 토크가 다시 켜지는지는 모른다. 목표 쓰기로 토크가 켜지더라도 목표가 지금 자세라 결과는 같다고 본다(추정).
- 12-07 도구는 사람이 한계 밖으로 옮긴 경우를 받으려고 넓은 한계를 썼다. 이 서버는 지시대로 명령 한계 밖이면 거부한다.
  12-07 '앞 가까이' 자세(J3 −15°)는 거부되므로 J3 를 0° 이상으로 옮긴 뒤 넣어야 한다.

## 4. 배포 (사람이 승인한 뒤에만)

1. **배포 전에 Pi 의 지금 파일과 비교한다.** 예: `sha256sum ~/dofbot-team/LKW/members/LKW/pi/LKW_robot_server.py`.
   값이 1절 '원본 sha256' 과 같아야 이 사본으로 바꿔 끼울 수 있다.
   다르면 Pi 에 다른 판(다른 브랜치·RAM 묶음·수동 수정)이 돌고 있는 것이다. 그대로 덮으면 그 변경이 사라지므로 먼저 diff 를 본다.
   Pi 에서 실제로 도는 판이 이 원본과 같은지는 미확인이다.
2. 바꿔 끼울 파일은 `LKW_robot_server.py`·`LKW_armlib_i2c.py` 두 개다. 서버를 RAM 묶음(`LKW_pi_bundle.py`)으로 올린다면
   묶음의 같은 경로(`members/LKW/pi/…`)에 이 두 파일을 넣는다.
3. **로봇 서버 재시작이 필요하다**(파이썬 모듈은 시작할 때 한 번 읽는다). 지금처럼
   `pi.LKW_robot_server --hardware --scene-json [] --port 5560 --supervised` 로 띄운다.
   `--supervised` 가 없으면 `/torque` 가 감독 모드 조건으로 거부된다.
4. 재시작 전 옛 서버에서는 대시보드 '힘 빼기'가 `/stop {"torque_off": true}` 로 대신 동작한다.
   '힘 넣기'는 "지원하지 않음 · 서버 재시작 필요" 오류로 끝난다.

## 5. 시험 (맥, Pi 접속 없음)

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /Users/kapr/Projects/University/dofbot/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_pi_torque_server.py
```

- 모의(`driver=None`) 상태 기계, 가짜 I2C 버스를 꽂은 `ArmLibI2C` 프레임 순서(0x1E·0x1D 다음 0x1A=1 두 번), HTTP 경로, Python 3.8 문법을 본다.
- 서버 의존성(1절 표)은 읽기 전용 원본에서 import 한다. 위치가 다르면 `DOFBOT_INTEG2_ROOT` 로 지정한다.
- 두 파일은 Python 3.8.20(uv 설치본)으로 `py_compile` 했다. `LKW_armlib_i2c` 는 3.8 에서 import·`torque_on()` 까지 돌렸다.
  서버 전체 import 는 3.8 환경에 numpy 가 없어 3.12 에서만 했다.

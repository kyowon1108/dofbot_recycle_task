# Pi 로봇 서버 사본: 힘 빼기·넣기 `/torque` (2026-12-10, 같은 날 독립 검토 반영)

대시보드의 '힘 빼기/넣기'·'이동 재개' 버튼을 위해 Pi 로봇 서버(`5560`)에 힘을 다시 넣는 경로를 더한 사본이다.
여기에 실행기 사본 `pi_serve.py`도 둔다.

**아직 Pi에서 실행하지 않았다.** 서버를 시작·중지·재시작하는 일은 사람이 승인한 뒤 직접 한다(AGENTS.md 1절).

## 1. 복사 출처와 해시

원본은 읽기 전용이다: `/Users/kapr/Projects/University/dofbot/wt/integ2/members/LKW/`
- 저장소 `wt/integ2`, 브랜치 `LKW/w-integ2`, HEAD `39b787d`.
- 서버·드라이버 두 파일의 마지막 커밋은 `7661aa7`(2026-12-06 17:26)이다.
- 두 파일 모두 미커밋 변경이 없다.

| 파일 | 원본 sha256 (바이트) | 이 사본 sha256 (바이트, 2026-12-11 검토 반영 후) | 바꾼 것 |
|---|---|---|---|
| `LKW_robot_server.py` | `1ecfddfcf3384c47a15003f1579f9bb0ebb2f2eeeefca1f841b5bed0fc250000` (120,952) | `13792438957f35dcaa9e5ceaa2e2498e2cd1ddab944b2cc71856f9f63a57a603` (136,165) | `/torque` 추가<br>`/state`에 `torque_released`·`torque_state`·`i2c_fault`·`torque_on_pose`·`limits_deg` 추가<br>`/resume` 거부 조건 추가<br>`/stop torque_off` 실패 시 `torque_state=unknown` |
| `LKW_armlib_i2c.py` | `e102a04bd42e8f59fe7805d7c8b298e961094980f6d9636a7b9de71fe874974b` (8,581) | `6430e1f169525db83862c6b6bd829b7712ad0b8ea628cd8177616465ca52fcd9` (8,945) | `torque_on()` 추가 |
| `pi_serve.py` | 원본 `LKW_pi_serve.py`·`LKW_pi_bundle.py`의 사본 | — | 아래 4절 |
| `__init__.py` | 원본에 없음 | — | 맥 시험에서 `pi.*`를 import 하려고 둔 빈 표시. 묶음에는 들어가지 않는다 |

파일을 고칠 때마다 사본 해시가 바뀐다. 지금 값은 `pi_serve.py --dry-build`가 출력한다.

원본 `pi/`의 다른 파일(`LKW_pair_lab.py`, `LKW_stream_lab.py`, `LKW_variant_lab.py`, `LKW_cam_rescan.sh`)은 서버가 import 하지 않는다. 그래서 복사하지 않았다.

### 묶음에 원본 그대로 들어가는 파일

`LKW_pi_bundle.py`의 목록을 그대로 따른다. 경로는 `wt/integ2` 기준이고, 해시는 2026-12-10 디스크 내용이다.

| 파일 | sha256 | 비고 |
|---|---|---|
| `members/LKW/LKW_robot.py` | `ff19a91440d22bfbd8bafdfe806cd33e69c1484f5328edad4efcc1c7536486e7` | **원본 작업 트리에 미커밋 변경 있음** |
| `members/LKW/LKW_safety.py` | `205e2a22eb3c7539094e292f413c299edef6847f13f2283ade549f747f4e5ee5` | |
| `config/lkw_safety.json` | `62e8fea5e155d692601611fc593602eddd215d9cd73a97a8c7d191f24e402472` | |
| `config/lkw_server_speed.json` | `3c77e55e12599633f7042c5f41759ad794a85ce77b559030ef3c4fac2864780d` | **원본 작업 트리에 미커밋 변경 있음** |
| `members/LKW/ref/jyh_gripper_20261116/j6_gap_table.csv` | `a3c188d6fe2cd3554018a3cc54a17e8e4ef0e4832002bf6910d7da058576e709` | |
| `dofbot/kin/arm_model.py` | `edbfdb162292f6d9b5edd05aeed1dc1ab1a6d15eb8bc0b19d0198fbb7fe886cd` | |
| `dofbot/kin/arm_model2.py` | 원본 `47f81c82ce7cb824c228d7777e20594a8d18002907d064b9b2262026edf7ec9f` | 묶음에는 원본 규칙대로 npz 경로만 바꿔 넣는다 |
| `dofbot/kin/gripper_geom.npz` | `14dd24b76d510c4016a3b7582f5bbb237f5cf8a765e2ab234caeaa9cd1581c93` | |

## 2. 바꾼 동작

### `POST /torque {"on": false}` (힘 빼기)

`/stop {"torque_off": true}`와 같은 정지 상태가 된다: 정지, 읽기 전용, `torque_released=True`, `torque_state="off"`.

`/stop`과 다른 점:
- 이동 요청을 처리하는 중(명령 잠금)이면 409로 거부한다. 비상 토크 해제는 지금처럼 `/stop`이 맡는다.
- 토크 끄기(0x1A=0)는 `io_lock` 안에서 매번 50ms 띄워 두 번 보낸다. 첫 번째도 마지막 읽기에서 50ms 띄운다(검토 지적 7).
- 쥔 물체 감시(`held_deg`·`hold_watch`)가 있으면 해제하고, 해제한 값을 응답 `hold_released`에 남긴다(검토 지적 9).

### `POST /torque {"on": true, "confirm": "힘 넣기"}` (힘 넣기)

힘이 빠졌을 때만 받는다.
1. 6축을 새로 읽는다. 하나라도 못 읽었거나 명령 한계(`LIMITS`) 밖이면 관절 이름과 값을 알려 준다. 이때는 아무것도 쓰지 않는다.
2. 실측 자세를 목표로 두 번 쓴다. 그룹 0x1E(시간 500ms)와 0x1D(목표)를 보내고, 쓸 때마다 50ms 간격을 둔다.
3. 토크 켬(0x1A=1)을 50ms 간격으로 두 번 보낸다.
4. `torque_released=False`, `torque_state="on"`으로 바꾸고 그 자세를 `torque_on_pose`에 기록한다. **정지(읽기 전용) 상태는 그대로 둔다.**
5. 0.1초 뒤 다시 읽는다. 다음 경우에는 그 자리 유지 명령(읽혔고 한계 안일 때만)을 보낸다. 정지는 유지하고 `torque_state="unknown"`으로 둔 뒤 `ok:false`(HTTP 409)와 경고를 돌려준다.
   - 어느 관절이든 `TORQUE_ON_DRIFT_MAX_DEG`(3°)를 넘게 움직였다.
   - 관절을 못 읽었다.

응답의 `torque_released`는 고정값이 아니라 잠금 안에서 읽은 실제 값이다(검토 지적 8).

### `POST /resume {"confirm": "재개"}`

다음 조건 중 하나라도 해당하면 거부한다.
- `torque_released`가 True다.
- `torque_state`가 `"on"`이 아니다.
- 힘을 넣을 때 기록한 자세에서 지금 자세가 어느 관절이든 3°를 넘게 벗어났다. 처짐·튐을 잡으려는 것이다.

그 밖의 조건은 원본 그대로다.

### `GET /state`

다음 필드를 더했다.
- `torque_released`
- `torque_state`: `"on" | "off" | "unknown"`
- `i2c_fault`: I2C 쓰기 실패 잠금 여부(bool)
- `torque_on_pose`
- `limits_deg`

### 공통 거부 조건과 쓰기 실패

- 감독 모드, 시작 승인, 자동 세션, 1회 승인(`--once`) 조건은 `/resume`과 같게 막는다.
- I2C 쓰기 실패 잠금(`driver.fault`)이 걸려 있으면 거부한다.
- 토크·목표 쓰기가 실패하면 `torque_state="unknown"`, `i2c_fault=true`로 둔다. 응답은 503이다.
  예: 첫 토크 끄기 실패, 힘 넣기의 0x1D 실패, 두 번째 토크 켬 실패.
  이후에는 서버를 재시작할 때까지 `/stop`도 버스에 쓰지 않는다(원본 잠금 규칙).

### 확인 문구

- `TORQUE_ON_CONFIRM="힘 넣기"`, `TORQUE_ON_REASON`은 맥 `hw_client`의 상수와 같아야 한다. 시험이 대조한다.
- `/resume`의 확인 문구 `"재개"`는 원본 그대로다.

## 3. 힘 넣기 순서와 기준값의 근거

- **사실(기록):** 12-07 LKW 손 교시 도구 `members/LKW/LKW_hand_guide.py`·`LKW_hand_resume.py`가 같은 순서를 썼다.
  지금 실측 자세를 목표로 먼저 쓰고, 그다음 0x1A=1을 50ms 간격으로 두 번 보냈다.
  `review_20261207_grip/README.md` 3절에 따르면 이 순서로 켠 뒤 이어진 이동은 오차 0.4°였고 무반응이 없었다.
- **사실(기록):** 같은 README 1절. 읽기 직후 보낸 토크 끄기는 무시됐고, 50ms 띄워 두 번 보내자 적용됐다.
  같은 날 집게 2차 시험에서는 간격의 효과가 기각됐다. 원인은 미확인이고, 여기서는 절차만 따른다.
- **추정:** 힘이 빠진 동안 MCU에는 힘을 뺀 순간의 옛 목표가 남는다. 그래서 목표를 지금 자세로 먼저 덮는다.
  두 번 쓰는 것은 검토 지적 4에 따른 것이고, 토크 쓰기와 같은 이유(무시된 쓰기 대비)다.
- **미확인:**
  - 순서 없이 켜면 실제로 튀는지.
  - 목표를 쓰는 것만으로 토크가 다시 켜지는지.
- **기준값 `TORQUE_ON_CHECK_S=0.1`·`TORQUE_ON_DRIFT_MAX_DEG=3.0` (실측 필요):**
  - 둘 다 검토 지적 4의 초기값이다.
  - 3°는 이 서버의 도착 잔차 기준(`/path` 3°)과 같은 크기다.
  - 오탐 위험(추정): 11-22 기록(`over_residual` 주석)에 하중을 받는 J2·J3가 공중에서 3~4.5° 처진 사례가 있다. 그래서 이 기준이 정상 처짐을 '움직임'으로 볼 수 있다.
  - 실기에서 몇 번 넣어 보고 값을 정해야 한다.
- **명령 한계:** 12-07 도구는 넓은 한계를 썼지만, 이 서버는 명령 한계 밖이면 거부한다.
  - 12-07 '앞 가까이' 자세(J3 −15°)는 거부된다.
  - 대시보드는 힘이 빠진 동안 관절별로 한계 안/밖을 보여 준다. 밖이면 서보각을 몇 도 키울지 줄일지도 함께 보여 준다.

## 4. 실행기 사본 `pi_serve.py`

**사실:** 실제 서버는 Pi에 파일을 배포해서 돌지 않는다.
- 맥에서 `wt/integ2/members/LKW/LKW_pi_serve.py`가 `LKW_pi_bundle.build()`로 묶음(zip)을 만든다.
- 그 묶음을 ssh 표준입력으로 보내 Pi RAM(memfd)에서 실행한다.
- 같은 ssh가 `127.0.0.1:5560` 터널도 연다.

원본 폴더는 읽기 전용이므로 같은 일을 이 폴더에서 하는 `pi_serve.py`를 두었다. 맥 Python 3.12에서 실행한다.
- 묶음 파일 목록, RAM 실행 문자열(`RAM_BOOT`), `arm_model2`의 npz 경로 치환, 카메라 파일의 묶음 경로는 원본 두 파일을 ast로 읽어 그대로 따른다. 원본이 바뀌어 읽을 수 없으면 멈춘다.
- **(a)** `members/LKW/pi/LKW_robot_server.py`·`LKW_armlib_i2c.py`는 이 폴더의 수정본으로 바꿔 넣는다.
- **(b)** 서버 안전 검사가 읽는 `members/LKW/meas/ribbon_pose_현재.json`은 이 저장소의 `configs/calib/ribbon_pose_current.json`에서 만든다.
  - 2026-12-10 23:54:05에 위 카메라를 옮겨 재보정했다(sha256 `28ef99bb…2ae3`).
  - 새 값: C_cm (-10.609, 1.775) 높이 36.139cm, 기울기 33.32°.
  - 옛 값: -1.765 / 9.436 / 40.111.
- **사실(형식 대조):**
  - `LKW_safety._load_cam`은 `robot.C_cm`(cm)와 `measured`만 읽는다.
  - 두 형식은 이 키의 이름과 단위가 같다.
  - 다른 점:
    - 우리 파일에는 `markers`·`err_px`·`max_err_px`가 더 있다. 변환하면서 `_변환.extra`로 옮긴다.
    - `intrinsics` 경로 문자열이 `configs/calib/…`(원본은 `config/calib/…`)이다. 안전 검사는 이 값을 읽지 않는다.
  - 변환할 때 단위와 규약을 검사한다.
    - C = −Rᵀ·tvec_cm 이 0.06cm 안에서 맞아야 한다.
    - C_cm 높이가 `height_cm`와 같아야 한다.
    - R에서 구한 광축 기울기가 `tilt_deg`와 같아야 한다.
  - `LKW_safety`와 같은 범위(수평 30cm 안, 높이 20~60cm)를 검사한다. 어긋나면 멈춘다. Pi가 조용히 상수 카메라 위치로 돌아가지 않게 하려는 것이다.
  - 원본 파일(2026-11-30 보정)도 같은 검사를 통과한다. 시험이 대조한다.
- **(c)** `--dry-build`는 묶음만 만들고 끝낸다. ssh는 실행하지 않는다. 출력은 목록, 해시, 카메라 값, 서버 인자다.
  `--check-import`를 더하면 묶음 zip에서 서버를 모의 실행으로 import 한다. 하드웨어와 네트워크는 쓰지 않는다. 그리고 `/state`의 `safety_cam_cm`·`safety_cam_source`를 출력한다.

```
# 묶음만 확인(ssh 없음)
/Users/kapr/Projects/University/dofbot/.venv/bin/python /Volumes/KAPR/Dofbot_LKW/pi/pi_serve.py --supervised --dry-build --check-import

# 실제 실행(사람 승인 뒤에만)
/Users/kapr/Projects/University/dofbot/.venv/bin/python /Volumes/KAPR/Dofbot_LKW/pi/pi_serve.py --supervised
```

실제 실행 전에 확인할 것:
1. 지금 도는 서버를 먼저 끈다. 이 서버는 옛 판이고 `/torque`가 없다. 원본 `LKW_pi_serve.py`의 ssh 프로세스가 `127.0.0.1:5560`을 쥐고 있다.
   - ssh가 끊기면 Pi 쪽 서버도 끝난다.
   - 끄지 않으면 터널이 겹쳐 새 ssh가 실패한다(`ExitOnForwardFailure=yes`).
2. 그 밖의 옵션은 원본과 같다: `--read-only`, `--scene`, `--host`, `--bind-interface`, `--port`, `-- <서버 옵션>`.
   장면(`--scene` 생략 시)은 원본 `LKW_scene.json`의 `safety_objects`를 쓴다(지금은 없음 → `[]`).
3. `--supervised` 없이 띄우면 `/torque`가 감독 모드 조건으로 거부된다.
4. 새 서버가 뜨면 `/state`에서 다음 두 가지를 확인한다.
   - `safety_cam_source`가 `meas/ribbon_pose_현재.json robot.C_cm (measured 2026-12-10 23:54:05)`인지.
   - `torque_state` 필드가 있는지.

대시보드(8795)도 `server.py`·`robot_control.py`가 바뀌었으므로 다시 시작해야 새 API와 버튼이 생긴다.

옛 서버(`/torque` 404)에서 대시보드 '힘 빼기·넣기'는 둘 다 501로 거부된다. `/stop torque_off`로 대신 빼지 않는다. 그렇게 빼면 재시작 전에는 다시 넣을 수 없기 때문이다.

## 5. 시험 (맥, Pi 접속 없음)

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /Users/kapr/Projects/University/dofbot/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_pi_torque_server.py tests/test_pi_serve_bundle.py
```

- `test_pi_torque_server.py`는 가짜 I2C 버스를 꽂은 `ArmLibI2C`로 다음을 본다.
  - 쓰기 순서와 실제 시각 간격(50ms는 0으로 바꾸지 않음).
  - 읽기 스레드를 동시에 돌릴 때 쓰기 사이에 읽기가 끼지 않는지.
  - 힘 넣은 뒤 처짐 감지(409, `unknown`).
  - `/resume` 자세 대조.
  - 쓰기 실패 주입: 첫 토크 끄기, 0x1D, 두 번째 토크 켬.
  - 힘이 빠진 동안 `/stop`·읽기 실패·놓침 감시가 버스에 쓰지 않는지.
  - 맥과 확인 문구가 같은지, Python 3.8 문법인지.
- `test_pi_serve_bundle.py`는 다음을 본다.
  - 원본 규칙을 읽는지.
  - 카메라 변환이 원본 형식과 맞는지, 단위와 범위가 틀리면 거부하는지.
  - 묶음 내용이 맞는지.
  - 묶음 import 결과가 새 카메라 값인지.
  - `--dry-build`가 ssh를 부르지 않는지.
- 서버 의존성은 읽기 전용 원본에서 import 한다. 위치가 다르면 `DOFBOT_INTEG2_ROOT`로 지정한다.

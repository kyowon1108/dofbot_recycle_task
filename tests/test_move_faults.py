"""이동 실패 분류(`move_faults.py`) 시험: 서버 응답 모양별 분류 표(subTest 22개 + 보강 17개)와 복구 들기 자세.

원본 `tests/test_orchestrator.py`(2026-12-08 단계 모듈 분리 전)에서 시험 본문을 바꾸지 않고 옮겼다.
공용 장면·모의 세계·녹화기·기반 클래스는 `tests/_orch_helpers.py`. Pi·로봇팔·카메라 미접속(네트워크 시도 시 실패).
실행: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src $PY -m pytest -q -p no:cacheprovider tests/test_move_faults.py   (Mac Python 3.12)
"""

import socket
import sys
import unittest
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:  # pytest --import-mode=importlib처럼 tests 폴더를 경로에 넣지 않는 실행기 대비
    sys.path.insert(0, str(_TESTS))

from _orch_helpers import FLOOR_400  # noqa: E402  (src 경로도 여기서 추가)

from dofbot_hybrid.config import get_arm_profile  # noqa: E402
from dofbot_hybrid.kinematics import servo_to_real, tip_state  # noqa: E402
from dofbot_hybrid.move_faults import (  # noqa: E402
    FATAL,
    OBJECT_ABORT,
    OK,
    PATH_REJECT,
    RECOVERY_LIFT_J2_DEG,
    SOFT_ARRIVAL,
    UNKNOWN,
    classify_move,
    recovery_lift_pose,
)


class TestMoveFaultClassification(unittest.TestCase):
    """서버 응답 모양(원본 LKW_robot_server.py, 읽기 전용 확인)별 분류 표."""

    def test_classification_table(self):
        cases = [
            (dict(ok=True), {"ok": True, "status": "도착"}, None, None, OK),
            (dict(ok=False), {"ok": False, "status": "부정확 도착", "reason": "도착 잔차 1.5° 초과",
                              "residual_deg": [0.1, 1.4, -0.3, 0.2, 0.0, 0.0], "read_only": False}, None, None, SOFT_ARRIVAL),
            (dict(ok=False), {"ok": False, "status": "잔차 초과", "residual_max_deg": 6.2, "read_only": False}, None, None, SOFT_ARRIVAL),
            (dict(ok=False), {"ok": False, "status": "경유 중단", "reason": "경유 2 미도착"}, None, None, SOFT_ARRIVAL),
            (dict(ok=False), {"ok": False, "status": "잔차 초과", "residual_max_deg": 12.5, "read_only": False}, None, None, FATAL),
            (dict(ok=False), {"ok": False, "status": "실패", "reason": "도착 잔차 10° 초과(충돌·끼임 의심)", "read_only": True}, None, None, FATAL),
            (dict(ok=False), {"ok": False, "reason": FLOOR_400}, 400, None, PATH_REJECT),
            # LKW_safety.py 179·338행: 목표가 서버 LIMITS 밖 → 같은 목표는 다시 보내도 같은 거부(독립 검토 #8, 예전 기대값 PATH_REJECT)
            (dict(ok=False), {"ok": False, "reason": "관절 목표가 한계 밖입니다."}, 400, None, OBJECT_ABORT),
            (dict(ok=False), {"ok": False, "reason": "관절 변화 10°당 250 ms 이상이어야 합니다."}, 400, None, PATH_REJECT),
            (dict(ok=False), {"ok": False, "reason": "읽기 전용 또는 정지 상태입니다."}, 400, None, FATAL),
            (dict(ok=False), {"ok": False, "reason": "읽기 전용 서버입니다."}, 403, None, FATAL),
            (dict(ok=False), {"ok": False, "status": "I2C 쓰기 실패"}, 503, None, FATAL),
            (dict(ok=False), {"ok": False, "status": "모터 사용 중"}, 409, None, PATH_REJECT),
            # 서버 1546~1548행: '집게 부정확 도착'은 열림 실패(또는 닫으라는데 벌어짐)에서만 나온다 → 진행 아님, 복구 대상(독립 검토 #1)
            (dict(ok=False), {"ok": False, "status": "집게 부정확 도착", "stopped_deg": 95.0, "read_only": False}, 409, None, PATH_REJECT),
            (dict(ok=False), {"ok": False, "status": "관절 무반응", "stalled_axes": [3]}, None, None, PATH_REJECT),
            (dict(ok=False), {"ok": False, "status": "놓침", "reason": "옮기는 중 집게 놓침 감지"}, None, None, OBJECT_ABORT),
            (dict(ok=False), {"ok": False, "status": "중단", "reason": "단계 2 경로 거부: x"}, None, None, PATH_REJECT),
            (dict(ok=False), {"ok": False, "status": "중단", "reason": "정지 또는 장면 변경", "read_only": True}, None, None, FATAL),
            (dict(ok=False), None, None, ConnectionRefusedError("refused"), FATAL),
            (dict(ok=False), None, None, socket.timeout("timed out"), FATAL),
            (dict(ok=False), None, None, RuntimeError("dry_run=True 상태에서는 로봇 제어 POST를 실행하지 않습니다"), FATAL),
            (dict(ok=False), None, None, None, FATAL),  # 본문 없는 실패: 분류 불가 → 보수적으로 치명
        ]
        for kw, body, code, exc, want in cases:
            with self.subTest(body=body, code=code, exc=exc):
                self.assertEqual(classify_move(kw["ok"], body, http_status=code, exc=exc).kind, want)

    def test_full_server_status_table_and_unknown(self):
        """서버 소스 상태 표 보강(경유·접힘·정지·세션 종료·명령 한계 밖)과, 표에 없는 본문 있는 실패 = UNKNOWN(1회 복구 뒤 포기)."""
        cases = [
            ({"ok": False, "status": "접힘 부정확", "reason": "J3 잔차"}, None, SOFT_ARRIVAL),
            ({"ok": False, "status": "정지", "reason": "외부 정지"}, None, FATAL),
            ({"ok": False, "status": "중단", "reason": "세션 또는 시도 종료"}, None, FATAL),
            ({"ok": False, "reason": "세션 또는 시도 종료"}, 409, FATAL),
            ({"ok": False, "reason": "집기 연속 2회 실패로 자동 정지"}, 409, FATAL),
            ({"ok": False, "reason": "이동 중 놓침"}, 409, OBJECT_ABORT),
            # 서버 move() 1261행·stream() 862행 원문: 같은 목표는 다시 보내도 같은 거부 → 들어 올려 재시도하지 않고 물체 포기
            ({"ok": False, "reason": "관절 목표의 개수 또는 각도가 명령 한계 밖입니다."}, 400, OBJECT_ABORT),
            ({"ok": False, "reason": "경유점 관절 개수 또는 각도가 한계 밖입니다."}, 400, OBJECT_ABORT),
            ({"ok": False, "status": "처음 보는 상태", "reason": "?"}, None, UNKNOWN),
            ({"ok": False, "reason": "mock stream refused"}, None, UNKNOWN),
            ({"ok": False, "reason": "내부 오류"}, 500, FATAL),
            # 독립 검토 #8·#9: 서버 한계 거부는 헛복구 없이 물체 포기, 정지·장면 변경은 치명
            ({"ok": False, "reason": "경로 12/200에서 작업 범위·어깨 부하 한계 위반"}, 400, OBJECT_ABORT),
            ({"ok": False, "reason": "경로점 관절 개수 또는 각도가 한계 밖입니다."}, 400, OBJECT_ABORT),
            ({"ok": False, "reason": "쥠 유지 명령이 멈춤각 +3.0°를 넘습니다."}, 400, OBJECT_ABORT),
            ({"ok": False, "reason": "정지 또는 장면 변경", "read_only": False}, 409, FATAL),
            ({"ok": False, "status": "중단", "reason": "정지 또는 장면 변경", "read_only": False}, None, FATAL),
            ({"ok": False, "status": "집게 부정확 도착", "reason": "집게 열림 확인 실패"}, None, PATH_REJECT),
        ]
        for body, code, want in cases:
            with self.subTest(body=body, code=code):
                self.assertEqual(classify_move(False, body, http_status=code).kind, want)

    def test_recovery_lift_clamps_all_axes_to_limits(self):
        """독립 검토 #11: 실측 읽기 잡음으로 경계 밖인 축(J6 9.8°, J3 -0.2°)도 한계 안으로 잘라야 서버가 복구 상승을 받는다."""
        limits = get_arm_profile("conservative")["limits"]
        lifted = recovery_lift_pose((95.0, 60.0, -0.2, 70.0, 90.0, 9.8), 1, limits)
        for v, (lo, hi) in zip(lifted, limits):
            self.assertGreaterEqual(v, float(lo))
            self.assertLessEqual(v, float(hi))
        self.assertAlmostEqual(lifted[1], 60.0 + RECOVERY_LIFT_J2_DEG)

    def test_recovery_lift_raises_tip_and_respects_limits(self):
        limits = get_arm_profile("conservative")["limits"]
        q = (95.0, 60.0, 20.0, 70.0, 90.0, 40.0)
        lifted = recovery_lift_pose(q, 1, limits)
        self.assertAlmostEqual(lifted[1], 60.0 + RECOVERY_LIFT_J2_DEG)
        self.assertEqual(lifted[5], 40.0)
        z0 = tip_state(servo_to_real(q))[0][2]
        z1 = tip_state(servo_to_real(lifted))[0][2]
        self.assertGreater(z1, z0)  # J2를 올리면 손끝이 올라간다(복구 방향 확인)
        self.assertLessEqual(recovery_lift_pose((95.0, 151.5, 20, 70, 90, 40), 2, limits)[1], limits[1][1])


if __name__ == "__main__":
    unittest.main()

"""오케스트레이터 단계별 시험 공용 도우미(`tests/test_stage_*.py`·`test_round_runner.py`·`test_arm_ports.py`·`test_move_faults.py`).

원본 `tests/test_orchestrator.py` 1~136행·809~810행을 그대로 옮겼다(2026-12-08 단계 모듈 분리).
- `OrchestratorTestBase`: 모든 시험에서 `socket.socket.connect`와 `hw_client.urlopen`을 막아, 네트워크 접속 시도가 있으면 실패한다.
- 팔은 `SimulatedArm`(선형 보간 상태, 시간 배율 0.1), 녹화는 임시 폴더의 `EpisodeRecorder`(시험 속도 위해 50Hz).
pytest가 `test_*.py`만 모으므로 이 파일 자체는 시험으로 수집되지 않는다. 실행 환경: Mac Python 3.12.
"""

import shutil
import socket
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dofbot_hybrid.collector import EpisodeRecorder  # noqa: E402
from dofbot_hybrid.orchestrator import OracleOrchestrator, SimulatedArm, load_orchestrator_settings  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402


TIME_SCALE = 0.1
# 순차 계획이 모두 되는 배치(2026-12-07 오프라인 탐색). 신뢰도 순서 = 실행 순서(paper → vinyl → plastic)
SCENE = (
    DetectedObject(1, "paper", 0.95, 4.0, 13.0, 5.2, 4.8, 4.5, "yolo_v10"),
    DetectedObject(2, "vinyl", 0.90, 12.0, 19.0, 10.0, 7.0, 4.0, "yolo_v10"),
    DetectedObject(3, "plastic", 0.85, -12.0, 16.0, 4.2, 4.2, 8.4, "yolo_v10"),
)


def _no_network(*_a, **_k):
    raise AssertionError("오프라인 시험 중 네트워크 접속 시도(Pi 미접속 규약 위반)")


class SimWorld:
    """모의 장면: 성공한 물체는 놓기 목표(색종이 중심)로 옮겨진 것으로 본다."""

    def __init__(self, objects=SCENE):
        self.objects = {o.track_id: o for o in objects}
        self.vision_calls = 0

    def vision(self):
        self.vision_calls += 1
        return list(self.objects.values())

    def on_success(self, plan):
        o = self.objects[plan.target.track_id]
        self.objects[o.track_id] = replace(o, x_cm=plan.drop.target_xy_cm[0], y_cm=plan.drop.target_xy_cm[1])
        return True


class RaisingRecorder(EpisodeRecorder):
    """set_phase·record_step·finish가 항상 예외를 내는 녹화기."""

    def set_phase(self, phase):
        raise RuntimeError("set_phase 고장")

    def record_step(self, *a, **k):
        raise OSError("디스크 고장")

    def finish(self, **k):
        raise OSError("finish 고장")


class HangingRecorder(EpisodeRecorder):
    """record_step이 해제 신호까지 멈추는 녹화기(느린 디스크·락 흉내)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.release = threading.Event()

    def record_step(self, *a, **k):
        self.release.wait(10.0)
        return super().record_step(*a, **k)


class OrchestratorTestBase(unittest.TestCase):
    def setUp(self):
        p1 = mock.patch.object(socket.socket, "connect", side_effect=_no_network)
        p2 = mock.patch("dofbot_hybrid.hw_client.urlopen", side_effect=_no_network)
        p1.start()
        p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        self.tmp = Path(tempfile.mkdtemp(prefix="orch_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        base = load_orchestrator_settings()
        # 실행기 공용 시험은 6축 보상 닫기(/joints·중간 닫기·패드 고정) 규약을 검사한다. 2026-12-12 재질 단위 제자리 닫기
        # (플라스틱·비닐·종이)는 test_plastic_close_in_place·오프라인 재계획으로 따로 검증하므로 여기서는 재질 규칙을 뺀다.
        cip = {k: v for k, v in dict(base.close_in_place).items() if k != "materials"}
        self.settings = replace(base, settle_s=0.0, record_fps=50, record_join_timeout_s=0.3, close_in_place=cip)

    def make(self, recorder_cls=EpisodeRecorder, *, fail_at=None, world=None, recorder=True, faults=None,
             time_scale=TIME_SCALE):
        world = world or SimWorld()
        arm = SimulatedArm(self.settings.park_pose_deg, time_scale=time_scale, fail_at=fail_at, faults=faults)
        rec = recorder_cls(out_dir=self.tmp / "real_raw", fps=self.settings.record_fps) if recorder else None
        orch = OracleOrchestrator(arm, world.vision, recorder=rec, settings=self.settings, success_fn=world.on_success)
        return orch, arm, rec, world


FAST_SCALE = 0.01  # 이동 실패 처리 시험은 모의 이동 시간을 1/100로 줄인다
FLOOR_400 = "경로 10/200에서 바닥 여유 위반(몸체 2.8cm, 손끝 0.1cm)"  # 12-08 실기 서버 400 본문(meta.json note)


@contextmanager
def patch_round_loop(until_deadline: bool):
    """`grasp_tamp_overhaul.round_loop.until_deadline` 값만 시험 동안 덮어쓴다."""
    from dofbot_hybrid.grasp_policies import OverhaulConfig

    orig_section = OverhaulConfig.section

    def _section(name: str):
        if name == "round_loop":
            return {"until_deadline": bool(until_deadline)}
        return orig_section(name)

    with mock.patch.object(OverhaulConfig, "section", side_effect=_section):
        yield

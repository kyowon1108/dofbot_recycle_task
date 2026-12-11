"""둥근 종이공 J5 덧붙임 탐색(`ik_pair_solver._round_paper_j5_sweep`) 회귀.

2026-12-11 16:35 라운드 재현: 종이공 옆 이웃 때문에 기존 J5 후보(90·45·135·4·180°)가 모두 열린 집게 이웃 충돌,
15° 간격 덧붙임으로 재현 장면 10개 중 계획 4개 → 6개.
"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dofbot_hybrid.ik_pair_solver import _round_paper_j5_sweep  # noqa: E402
from dofbot_hybrid.grasp_strategy import select_grasp_strategy  # noqa: E402
from dofbot_hybrid.orchestrator import load_orchestrator_settings  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402


def _spec(obj, s):
    return select_grasp_strategy(
        obj, open_gap_cm=5.82, material_cfg=s.materials[obj.material], profile=s.profile,
        default_j5_deg=float(s.default_j5_deg),
    )


def test_round_ball_gets_extra_j5_after_original_candidates():
    s = load_orchestrator_settings()
    ball = DetectedObject(1, "paper", 0.97, 6.3, 19.1, 4.7, 5.5, 4.5, "yolo_v10", "mound", 0.0)
    spec = _spec(ball, s)
    out = _round_paper_j5_sweep(ball, spec, s.profile)
    n = len(spec.j5_candidates)
    assert out.j5_candidates[:n] == spec.j5_candidates  # 기존 순서 유지(앞쪽 우선)
    assert len(out.j5_candidates) > n
    assert any(abs(j - 165.0) <= 7.5 for j in out.j5_candidates[n:])  # 재현에서 통과한 160~170° 근처 포함


def test_elongated_paper_and_other_materials_untouched():
    s = load_orchestrator_settings()
    long_paper = DetectedObject(2, "paper", 0.97, 6.3, 19.1, 3.0, 8.0, 4.5, "yolo_v10", "mound", 0.0)
    spec = _spec(long_paper, s)
    if spec is not None:
        assert _round_paper_j5_sweep(long_paper, spec, s.profile) is spec
    pouch = DetectedObject(3, "vinyl", 0.97, 6.3, 19.1, 4.7, 5.5, 4.5, "yolo_v10", "mound", 0.0)
    spec_v = _spec(pouch, s)
    assert _round_paper_j5_sweep(pouch, spec_v, s.profile) is spec_v
    ball = DetectedObject(4, "paper", 0.97, 6.3, 19.1, 4.7, 5.5, 4.5, "yolo_v10", "mound", 0.0)
    strict = replace(_spec(ball, s), strict_j5=True)
    assert _round_paper_j5_sweep(ball, strict, s.profile) is strict

"""플라스틱은 재질 단위로 제자리 닫기(닫기 보상 없음), 모호한 뒤집힌 컵은 윗면 명암으로 확정, 컵·병 중복 마스크 병합."""
from types import SimpleNamespace

import numpy as np

from dofbot_hybrid.ik_pair_solver import _close_in_place
from dofbot_hybrid.live_detector import _pose_mask_containment
from dofbot_hybrid.orch_settings import load_orchestrator_settings


def _search(material: str, kind: str = "", known: str = ""):
    st = load_orchestrator_settings("conservative")
    target = SimpleNamespace(material=material, kind=kind, known_object=known)
    spec = SimpleNamespace(grasp_primitive="center_enclose")
    return SimpleNamespace(settings=st, target=target, spec=spec, tx=0.0, ty=12.0)


def test_plastic_closes_in_place_even_without_kind():
    assert _close_in_place(_search("plastic"))


def test_vinyl_and_paper_close_in_place():
    assert _close_in_place(_search("vinyl")) and _close_in_place(_search("paper"))


def test_small_mask_inside_large_is_duplicate():
    big = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    small = np.array([[10, 10], [60, 10], [60, 80], [10, 80]], float)
    assert _pose_mask_containment(small, big) > 0.95

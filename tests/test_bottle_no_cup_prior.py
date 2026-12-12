"""YOLO가 병이라 한 플라스틱에는 요플레 규격 원형을 쓰지 않는다(2026-12-12 Test2 야쿠르트형 병 첫 집기 어긋남)."""
from dofbot_hybrid.oblique_observer import FitContext, shape_priors


def test_bottle_has_no_cup_priors():
    assert shape_priors(FitContext("plastic", "standing", 8.0, yolo_kind="bottle")) == ()


def test_cup_and_unknown_keep_cup_priors():
    for kind in ("cup", ""):
        names = {p.label for p in shape_priors(FitContext("plastic", "standing", 6.0, yolo_kind=kind))}
        assert {"cup_upright", "cup_inverted", "cup_lying"} <= names

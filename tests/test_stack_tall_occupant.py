"""같은 재질 얹어 놓기(`placement._plan_stack_on_same_material`)가 높은 점유 물체 위로는 가지 않는지.

2026-12-11 실기 장면: 파랑 색종이 위 세운 종이팩(12cm) 위에 종이공을 얹는 경로가 열려 있었다(꼭대기 면이 좁아 굴러 떨어짐).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dofbot_hybrid import placement  # noqa: E402
from dofbot_hybrid.config import load_sheets_5cm  # noqa: E402
from dofbot_hybrid.safety import Obstacle  # noqa: E402

GRASP = (90.0, 60.0, 40.0, 40.0, 90.0, 140.0)


def _call(height_cm, monkeypatch):
    calls = []
    monkeypatch.setattr(placement, "plan_center_drop", lambda *a, **k: calls.append(k) or type("P", (), {"ok": False})())
    cx, cy = (float(v) for v in load_sheets_5cm()["bins"]["paper"]["center_cm"])
    occ = Obstacle(cx, cy, 2.5, height_cm, "paper#9")
    out = placement._plan_stack_on_same_material(
        "paper", GRASP, (occ,), cx, cy, 3.0, profile="conservative", open_deg=40.0,
        sheet_centers_cm=None, attached=None,
    )
    return out, calls


def test_tall_standing_pack_is_not_stacked_on(monkeypatch):
    out, calls = _call(12.0, monkeypatch)
    assert out is None and calls == []


def test_low_occupant_still_tries_stacking(monkeypatch):
    out, calls = _call(4.5, monkeypatch)
    assert out is None and len(calls) == 1

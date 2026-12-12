"""세운 물체의 참 키·중공 림이 충돌 판정에 반영되는지 검사한다."""
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

geometry = import_module("experiments.20261211_standing_grasp.geometry")
fixture = import_module("experiments.20261211_standing_grasp.replay")


@pytest.mark.parametrize("shape", ["box", "cylinder"])
def test_same_pose_penetrates_high_truth_only(shape: str) -> None:
    low = geometry.Solid(shape, (0.0, 0.0), (4.0, 4.0, 7.4), 0.0)
    high = replace(low, dims=(4.0, 4.0, 8.4))
    points = np.array([[0.0, 0.0, 8.0]])

    collisions = [s.penetrates(points, fixture.config(), finger=False) for s in (low, high)]

    assert collisions == [False, True]


def test_cup_interior_is_clear_except_floor_and_wall() -> None:
    cup = geometry.Solid("cup", (0.0, 0.0), (6.58, 6.58, 6.2), 0.0, 5.07)
    points = (np.array([[0.0, 0.0, z]]) for z in (3.5, 0.1))

    collisions = [cup.penetrates(p, fixture.config(), finger=False) for p in points]

    assert collisions == [False, True]


def test_trial_matrix_has_five_errors_and_six_unique_locations_per_method() -> None:
    cases = fixture.jobs()

    keys = {(t.fixture.id, t.mode, t.fixed_pad, t.error_cm, t.position.id) for t in cases}

    assert len(keys) == len(cases) == 900

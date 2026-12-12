"""종류·자세 파지표와 기존 집기 계획기 사이의 오프라인 계약."""

from dataclasses import replace

import pytest

from dofbot_hybrid import grasp_strategy
from dofbot_hybrid.config import load_safety_config
from dofbot_hybrid.grasp_policies import PaperPackPolicy, load_grasp_table, load_object_classes
from dofbot_hybrid.ik_pair_solver import _make_search
from dofbot_hybrid.live_detector import CupObservation
from dofbot_hybrid.orch_settings import load_orchestrator_settings
from dofbot_hybrid.stage_plan import plan_pick_with_fallback
from dofbot_hybrid.vision_bridge import DetectedObject


def _obj(kind: str, posture: str, material: str, dims: tuple[float, float, float]) -> DetectedObject:
    w, length, h = dims
    return DetectedObject(1, material, 0.97, 0.0, 16.0, w, length, h, "test", posture, 0.0, kind=kind)


def _spec(obj: DetectedObject, *, exclude: tuple[str, ...] = ()) -> grasp_strategy.GraspTargetSpec:
    result = grasp_strategy.select_grasp_strategy(
        obj, open_gap_cm=5.824, allow_rim_pinch=True, exclude_primitives=exclude,
    )
    assert result is not None
    return result


def test_training_id_order_and_unique_table_coverage() -> None:
    names = (
        "paper_ball", "carton_standing", "carton_lying", "snack_bag_front", "snack_bag_back",
        "vinyl_bundle", "bottle_standing", "bottle_lying", "cup_standing", "cup_lying", "cup_upside_down",
    )
    classes = load_object_classes()
    table = load_grasp_table()
    assert tuple((entry.id, entry.name) for entry in classes) == tuple(enumerate(names))
    keys = {(entry.kind, entry.posture, entry.material) for entry in classes}
    assert len(table.rows) == len(keys)
    assert {(row.kind, row.posture, row.material) for row in table.rows} == keys
    assert all(len(row.candidates) == len({rule.primitive for rule in row.candidates}) for row in table.rows)


def test_kind_empty_keeps_legacy_without_loading_table(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_load() -> None:
        pytest.fail("빈 종류에서 파지표를 조회함")

    monkeypatch.setattr(grasp_strategy, "load_grasp_table", unexpected_load)
    obj = replace(_obj("", "lying", "paper", (5.0, 12.0, 3.5)), known_object="paper_pack")
    spec = _spec(obj)
    assert (spec.grasp_primitive, spec.cuboid_dims_cm, spec.pad_z_cm, spec.close_width_cm) == (
        "center_enclose", (5.0, 12.0, 3.5), 1.5, 4.4,
    )


def test_kind_overrides_old_product_name_when_geometry_is_soft() -> None:
    obj = replace(_obj("paper_ball", "mound", "paper", (3.3, 3.6, 3.2)), known_object="paper_pack")
    spec = _spec(obj)
    assert (spec.grasp_primitive, spec.cuboid_dims_cm, spec.close_width_cm) == ("center_enclose", None, 1.25)
    assert not PaperPackPolicy.is_rigid_paper_pack(obj)


@pytest.mark.parametrize(
    ("radius_cm", "excluded", "primitive", "pad_z_cm"),
    [
        (12.99, (), "center_enclose", 6.3),
        (13.0, (), "side_enclose", 4.5),
        (13.0, ("side_enclose",), "center_enclose", 6.3),
        (12.99, ("center_enclose",), "side_enclose", 4.5),
    ],
)
def test_carton_orders_position_then_excludes_failed_primitive(
    radius_cm: float, excluded: tuple[str, ...], primitive: str, pad_z_cm: float,
) -> None:
    carton = replace(_obj("carton", "standing", "paper", (3.5, 5.0, 7.5)), y_cm=radius_cm)
    spec = _spec(carton, exclude=excluded)
    assert (spec.grasp_primitive, spec.pad_z_cm, spec.cuboid_dims_cm) == (primitive, pad_z_cm, (3.5, 5.0, 7.5))


def test_lying_carton_enables_rigid_solver_without_a_product_name() -> None:
    carton = _obj("carton", "lying", "paper", (4.2, 11.0, 3.2))
    spec = _spec(carton)
    settings = load_orchestrator_settings("conservative")
    search = _make_search(carton, settings, spec, (), spec.target_xy_cm, 120.0)
    assert not search.is_soft
    assert (spec.strict_j5, spec.close_width_cm, spec.pad_z_cm) == (True, 3.9, 1.44)


def test_wide_carton_does_not_fall_through_to_paper_compression() -> None:
    carton = _obj("carton", "lying", "paper", (6.1, 12.0, 3.5))
    assert _spec(carton).grasp_primitive == "skip"


def test_snack_bag_center_then_exact_edge_when_excluded() -> None:
    from _edge_pinch_on import edge_pinch_enabled

    ctx = edge_pinch_enabled()
    ctx.__enter__()  # 2026-12-12 실기 설정은 꺼짐 — 기능 시험에서만 켠다
    try:
        _test_snack_bag_center_then_exact_edge_when_excluded_body()
    finally:
        ctx.__exit__(None, None, None)


def _test_snack_bag_center_then_exact_edge_when_excluded_body() -> None:
    bag = _obj("snack_bag", "flat_pouch", "vinyl", (8.5, 12.0, 3.5))
    center = _spec(bag)
    edge = _spec(bag, exclude=("center_enclose",))
    assert (center.grasp_primitive, center.target_xy_cm, center.target_closed_tip_z_cm, center.prefer_vertical) == (
        "center_enclose", (0.0, 16.0), 0.55, True,
    )
    assert (edge.grasp_primitive, edge.pad_z_cm, edge.close_width_cm, edge.strict_j5) == (
        "edge_pinch", 1.2, 1.4, True,
    )
    assert len(edge.j5_candidates) == edge.n_aligned_j5


def test_narrow_cup_uses_class_posture_not_legacy_inverted_heuristic() -> None:
    cup = _obj("cup", "standing", "plastic", (5.1, 5.2, 6.2))
    spec = _spec(cup)
    assert (spec.grasp_primitive, spec.cup_posture, spec.pad_z_cm, spec.close_width_cm) == (
        "rim_pinch", "upright", 4.22, 0.25,
    )


def test_lying_cup_class_does_not_supply_missing_mouth_evidence() -> None:
    cup = _obj("cup", "lying", "plastic", (6.4, 7.8, 6.4))
    spec = _spec(cup, exclude=("taper_body_enclose", "lying_bottom_enclose"))
    assert spec.grasp_primitive == "skip"


def test_untrusted_cup_geometry_blocks_precise_grasp_even_with_rim_hint() -> None:
    cup = _obj("cup", "standing", "plastic", (6.5, 6.6, 6.2))
    obs = CupObservation(True, "upright", shape_untrusted=True)
    spec = grasp_strategy.select_grasp_strategy(
        cup, open_gap_cm=5.824, allow_rim_pinch=True, cup_obs=obs, rim_hint_xy_cm=(0.0, 13.0),
    )
    assert spec is not None and spec.grasp_primitive == "skip"


@pytest.mark.parametrize(
    ("kind", "posture", "material", "dims", "primitive", "pad_z"),
    [
        ("bottle", "standing", "plastic", (4.8, 4.8, 6.0), "center_enclose", 2.52),
        ("bottle", "lying", "plastic", (6.0, 9.0, 5.5), "skip", 0.0),
        ("vinyl_bundle", "flat", "vinyl", (6.8, 8.5, 2.4), "center_enclose", 1.5),
        ("cup", "inverted", "plastic", (6.1, 6.2, 6.0), "inverted_body_enclose", 3.9),
        ("carton", "standing", "plastic", (3.5, 5.0, 12.0), "skip", 0.0),
    ],
)
def test_type_rules_keep_material_and_posture_separate(
    kind: str, posture: str, material: str, dims: tuple[float, float, float], primitive: str, pad_z: float,
) -> None:
    spec = _spec(_obj(kind, posture, material, dims))
    assert (spec.grasp_primitive, spec.pad_z_cm) == (primitive, pad_z)


def test_carton_plan_uses_existing_stages_for_unseen_kind() -> None:
    carton = replace(_obj("carton", "standing", "paper", (3.5, 5.0, 12.0)), x_cm=4.0, grasp_yaw_deg=165.0)
    settings = load_orchestrator_settings("conservative")
    plan = plan_pick_with_fallback(carton, [carton], settings.park_pose_deg, settings)
    assert plan.strategy_primitive == "side_enclose"
    assert plan.drop.ok
    assert [float(load_safety_config()[key]) for key in ("body_floor_cm", "pad_floor_cm")] == [1.0, 0.2]


def test_standing_class_does_not_enable_rim_without_caller_permission() -> None:
    cup = _obj("cup", "standing", "plastic", (6.5, 6.6, 6.2))
    spec = grasp_strategy.select_grasp_strategy(cup, open_gap_cm=5.824)
    assert spec is not None and spec.grasp_primitive == "skip"

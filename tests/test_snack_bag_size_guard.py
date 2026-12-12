"""과자봉지 크기 검사(과제 '초코파이 이하'): 큰 납작 '봉지'는 종이 상자로 바꾸고, 초코파이 크기·묶은 비닐은 그대로 둔다."""
from types import SimpleNamespace
from dataclasses import dataclass

from dofbot_hybrid.perception.yolo_clip_backend import apply_snack_bag_size_guard

CFG = {"enabled": True, "max_long_side_cm": 17.0}


@dataclass(frozen=True)
class _Obj:
    track_id: int
    material: str
    kind: str
    posture: str
    width_cm: float
    length_cm: float
    known_object: str = ""


def test_oversize_snack_bag_becomes_lying_carton():
    objs = [_Obj(1, "vinyl", "snack_bag", "flat_pouch", 7.5, 22.1, "chocopie")]
    ids, notes = apply_snack_bag_size_guard(objs, CFG)
    assert ids == {1} and notes
    o = objs[0]
    assert (o.material, o.kind, o.posture, o.known_object) == ("paper", "carton", "lying", "")


def test_chocopie_size_and_bundle_untouched():
    objs = [_Obj(1, "vinyl", "snack_bag", "flat_pouch", 8.0, 13.2), _Obj(2, "vinyl", "vinyl_bundle", "mound", 9.0, 20.0)]
    before = list(objs)
    ids, _ = apply_snack_bag_size_guard(objs, CFG)
    assert ids == set() and objs == before


def test_disabled_does_nothing():
    objs = [_Obj(1, "vinyl", "snack_bag", "flat_pouch", 7.5, 22.1)]
    ids, _ = apply_snack_bag_size_guard(objs, {"enabled": False})
    assert ids == set() and objs[0].material == "vinyl"


def test_real_vision_config_loads_clip_judge_with_snackbox_phrases():
    # 2026-12-12: 문구 묶음 안에 근거 메모 키를 넣으면 판정기 생성이 실패해 CLIP 없이 돈다 → 실제 설정 로드를 고정한다.
    from dofbot_hybrid.siglip2_judge import load_siglip2_judge_config

    cfg = load_siglip2_judge_config()
    assert any("snack or cookie box" in p for p in cfg.id_bucket_phrases["cardboard"])
    from dofbot_hybrid.config import load_json_config

    assert load_json_config("vision.json")["test2_snack_bag_size_guard"]["enabled"] is True

"""옛 직하방 리본 보정을 시험 안에서만 고정하는 도우미(2026-12-11).

2026-12-10 23:54 위 카메라를 비스듬히 옮겨 다시 보정했다(configs/calib/ribbon_pose_current.json, 기울기 33.32°).
그 전(2026-12-07 17:35 ~ 2026-12-10 23:51)에 찍은 사진은 옛 보정(configs/calib/ribbon_pose_nadir_20261207.json)으로
풀어야 맞다. 전역 설정 파일은 건드리지 않고 시험 프로세스 안에서만 바꾼다.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Dict

from dofbot_hybrid import config

NADIR_20261207 = "calib/ribbon_pose_nadir_20261207.json"
CURRENT = "calib/ribbon_pose_current.json"


def old_nadir_pose() -> Dict[str, Any]:
    """2026-12-07 17:35 직하방 보정(카메라 x -1.765, y 9.436, 높이 40.111cm, 기울기 4.07°)."""
    return json.loads((config.CONFIG_DIR / NADIR_20261207).read_text(encoding="utf-8"))


@contextmanager
def pinned_ribbon_pose(relative: str = NADIR_20261207) -> Iterator[None]:
    """`config.load_ribbon_pose()`가 `relative` 보정을 돌려주게 한다(검출기를 안에서 만드는 코드용)."""
    original = config.load_json_config

    def loader(path: str) -> Dict[str, Any]:
        return original(relative if path == CURRENT else path)

    loader.cache_clear = original.cache_clear  # type: ignore[attr-defined]
    config.load_json_config = loader  # type: ignore[assignment]
    try:
        yield
    finally:
        config.load_json_config = original

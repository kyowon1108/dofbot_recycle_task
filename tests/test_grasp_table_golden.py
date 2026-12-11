"""추가된 빈 kind 필드만 빼고 기존 계획·모의 하드웨어 스냅샷을 대조한다."""

from collections.abc import Callable
from pathlib import Path
from typing import assert_never

import pytest
from pydantic import JsonValue

from scripts import golden_ext, golden_snapshot


_legacy_shape = golden_snapshot.legacy_shape


@pytest.mark.parametrize(
    ("baseline", "snapshot"),
    [(golden_snapshot.BASELINE, golden_snapshot.snapshot), (golden_ext.BASELINE, golden_ext.snapshot)],
    ids=["선택-집기-모의판", "모의하드웨어-인수-명령"],
)
def test_empty_kind_matches_legacy_golden_except_added_field(
    baseline: Path, snapshot: Callable[[], JsonValue],
) -> None:
    assert (diff := golden_snapshot.compare(baseline, _legacy_shape(snapshot()))) is None, diff

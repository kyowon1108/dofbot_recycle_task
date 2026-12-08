"""하위 호환 재내보내기 쉼(본체는 `dofbot_hybrid.perception.nadir_geometry`)."""

from __future__ import annotations

import sys

import dofbot_hybrid.perception.nadir_geometry as _impl

sys.modules[__name__] = _impl

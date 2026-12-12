"""호환 shim — 실구현은 `dofbot_hybrid.legacy.openworld.open_world_engine`로 이관됨."""
import sys as _sys
from ..legacy.openworld import open_world_engine as _impl

_sys.modules[__name__] = _impl

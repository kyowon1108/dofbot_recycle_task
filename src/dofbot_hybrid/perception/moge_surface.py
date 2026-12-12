"""호환 shim — 실구현은 `dofbot_hybrid.legacy.openworld.moge_surface`로 이관됨."""
import sys as _sys
from ..legacy.openworld import moge_surface as _impl

_sys.modules[__name__] = _impl

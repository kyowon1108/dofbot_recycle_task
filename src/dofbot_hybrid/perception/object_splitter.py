"""호환 shim — 실구현은 `dofbot_hybrid.legacy.openworld.object_splitter`로 이관됨."""
import sys as _sys
from ..legacy.openworld import object_splitter as _impl

_sys.modules[__name__] = _impl

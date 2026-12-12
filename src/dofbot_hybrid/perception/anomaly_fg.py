"""호환 shim — 실구현은 `dofbot_hybrid.legacy.openworld.anomaly_fg`로 이관됨."""
import sys as _sys
from ..legacy.openworld import anomaly_fg as _impl

_sys.modules[__name__] = _impl

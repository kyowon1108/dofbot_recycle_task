"""호환 shim — 실구현은 `dofbot_hybrid.legacy.vlm.vlm_ood_router`로 이관됨."""
import sys as _sys
from .legacy.vlm import vlm_ood_router as _impl

_sys.modules[__name__] = _impl

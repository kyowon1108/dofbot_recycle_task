"""호환 shim — 실구현은 `dofbot_hybrid.legacy.vlm.qwen_material_classifier`로 이관됨."""
import sys as _sys
from .legacy.vlm import qwen_material_classifier as _impl

_sys.modules[__name__] = _impl

"""모서리 집기(edge_pinch) 기능 자체를 시험할 때만 켜는 도우미.

2026-12-12 사용자 지적으로 실기 설정(configs/orchestrator.json flat_pouch_edge_pinch.enabled)은 꺼졌다.
기능 코드는 남아 있으므로 그 동작 시험은 캐시된 설정 사전을 잠시 켠 상태로 돌린다.
"""

import contextlib

from dofbot_hybrid.config import load_json_config


@contextlib.contextmanager
def edge_pinch_enabled():
    cfg = load_json_config("orchestrator.json")["flat_pouch_edge_pinch"]
    old = cfg.get("enabled")
    cfg["enabled"] = True
    try:
        yield cfg
    finally:
        cfg["enabled"] = old

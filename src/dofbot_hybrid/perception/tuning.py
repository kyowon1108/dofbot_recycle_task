"""`configs/vision.json`의 `open_world_perception` 절을 읽어 인식 모듈별 설정 객체로 만든다(하드코딩 금지 규약)."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any, Dict, Mapping, Optional, Type, TypeVar

T = TypeVar("T")


def load_open_world_tuning() -> Dict[str, Any]:
    """`open_world_perception` 절(없거나 읽기 실패 시 빈 dict)."""
    try:
        from dofbot_hybrid.config import load_json_config

        data = load_json_config("vision.json").get("open_world_perception") or {}
        return dict(data) if isinstance(data, Mapping) else {}
    except Exception:
        return {}


def dataclass_from_mapping(cls: Type[T], data: Optional[Mapping[str, Any]]) -> T:
    """알려진 필드만 골라 frozen dataclass를 만든다(`_basis` 같은 주석 키·미지 키는 무시, list→tuple)."""
    if not data or not is_dataclass(cls):
        return cls()
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    kw: Dict[str, Any] = {}
    for k, v in data.items():
        if k in known:
            kw[k] = tuple(v) if isinstance(v, list) else v
    return cls(**kw)


def section(name: str, tuning: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    src = tuning if tuning is not None else load_open_world_tuning()
    sec = src.get(name) if isinstance(src, Mapping) else None
    return dict(sec) if isinstance(sec, Mapping) else {}


__all__ = ["load_open_world_tuning", "dataclass_from_mapping", "section"]

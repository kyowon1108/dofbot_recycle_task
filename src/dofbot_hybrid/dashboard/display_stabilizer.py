"""대시보드 3D 지도 표시 전용 흔들림 억제(2026-12-11 사용자 지적: "3D map 물체들 가만히 안 있고 움직임").

실측(팔 정지, 1.2초 간격 8회): 물체 중심 0.2~0.7cm, 누운 종이팩 높이 5.0↔3.5cm, 방향 156↔162° 사이를 오갔다.
로봇 계획이 쓰는 인식 값(scripts/run_real_round.py)은 건드리지 않고, 화면에 내보내는 값만 붙잡는다.

- 위치: 직전 표시값에서 `hold_xy_cm` 안이면 직전 값 유지(발자국·크기·방향도 함께 유지).
- 방향: `hold_yaw_deg` 안이면 직전 값 유지(180° 대칭 고려).
- 높이·자세: 새 값이 `confirm_frames`회 연속 나올 때만 바꾼다.
설정: `configs/vision.json` dashboard_display_hold.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..config import load_json_config

_GEOM_KEYS = ("x_cm", "y_cm", "footprint_cm", "width_cm", "length_cm")
_YAW_KEYS = ("object_yaw_deg",)
_SLOW_KEYS = ("height_cm", "posture")


def _yaw_diff(a: float, b: float) -> float:
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


class DisplayStabilizer:
    """track_id(없으면 같은 재질 최근접)로 직전 표시값을 붙잡아 작은 흔들림을 화면에서 없앤다."""

    def __init__(self, cfg: Optional[Mapping[str, Any]] = None) -> None:
        raw = dict(cfg if cfg is not None else (load_json_config("vision.json").get("dashboard_display_hold") or {}))
        self.enabled = bool(raw.get("enabled", True))
        self.hold_xy_cm = float(raw.get("hold_xy_cm", 1.0))
        self.hold_yaw_deg = float(raw.get("hold_yaw_deg", 10.0))
        self.confirm_frames = int(raw.get("confirm_frames", 3))
        self.match_cm = float(raw.get("match_cm", 3.0))
        self._shown: Dict[int, Dict[str, Any]] = {}
        self._pending: Dict[Tuple[int, str], Tuple[Any, int]] = {}

    def reset(self) -> None:
        self._shown.clear()
        self._pending.clear()

    def _match(self, obj: Mapping[str, Any], used: set) -> Optional[int]:
        tid = obj.get("track_id")
        prev = self._shown.get(tid) if tid is not None else None
        if prev is not None and prev.get("material") == obj.get("material") and tid not in used:
            return tid
        best, best_d = None, self.match_cm
        for k, p in self._shown.items():
            if k in used or p.get("material") != obj.get("material"):
                continue
            d = math.hypot(float(p["x_cm"]) - float(obj["x_cm"]), float(p["y_cm"]) - float(obj["y_cm"]))
            if d <= best_d:
                best, best_d = k, d
        return best

    def apply(self, objects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.enabled:
            return objects
        out: List[Dict[str, Any]] = []
        used: set = set()
        new_shown: Dict[int, Dict[str, Any]] = {}
        for obj in objects:
            if obj.get("x_cm") is None or obj.get("y_cm") is None:
                out.append(obj)
                continue
            key = self._match(obj, used)
            prev = self._shown.get(key) if key is not None else None
            shown = dict(obj)
            if prev is not None:
                used.add(key)
                d = math.hypot(float(prev["x_cm"]) - float(obj["x_cm"]), float(prev["y_cm"]) - float(obj["y_cm"]))
                if d <= self.hold_xy_cm:
                    for k in _GEOM_KEYS:
                        if k in prev:
                            shown[k] = prev[k]
                ya, yb = prev.get("object_yaw_deg"), obj.get("object_yaw_deg")
                if ya is not None and yb is not None and _yaw_diff(ya, yb) <= self.hold_yaw_deg:
                    for k in _YAW_KEYS:
                        shown[k] = prev[k]
                tid = int(obj.get("track_id", key))
                for k in _SLOW_KEYS:
                    if k not in prev or prev[k] == obj.get(k):
                        self._pending.pop((tid, k), None)
                        continue
                    cand, n = self._pending.get((tid, k), (None, 0))
                    n = n + 1 if cand == obj.get(k) else 1
                    if n >= self.confirm_frames:
                        self._pending.pop((tid, k), None)
                    else:
                        self._pending[(tid, k)] = (obj.get(k), n)
                        shown[k] = prev[k]
            tid_out = shown.get("track_id")
            new_shown[int(tid_out) if tid_out is not None else -len(new_shown) - 1] = {
                k: shown.get(k) for k in ("material",) + _GEOM_KEYS + _YAW_KEYS + _SLOW_KEYS
            }
            out.append(shown)
        self._shown = new_shown
        return out

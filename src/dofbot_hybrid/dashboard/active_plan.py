"""실기 실행 중 '확정 계획' 표시(D5): 라운드가 고른 계획을 대시보드 미리보기 위에 덮어쓴다.

`scripts/run_real_round.py`가 실행 직전 `experiments/live_run_state.json`에 `phase="executing"`과 `active_plan`을 쓴다.
대시보드는 상태가 신선하고(`max_age_s`) 같은 재질·근접(`match_radius_cm`) 물체일 때만 미리보기 대신 확정 계획을 보인다.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

from ..grasp_policies import OverhaulConfig


class ActivePlanOverlay:
    """실행 중 확정 계획과 현재 검출 물체를 짝짓는다."""

    @staticmethod
    def _cfg() -> Dict[str, Any]:
        return OverhaulConfig.section("active_plan_overlay")

    @classmethod
    def match(cls, run_state: Optional[Mapping[str, Any]], obj: Any) -> Optional[Dict[str, Any]]:
        if not run_state or run_state.get("phase") != "executing":
            return None
        ap = run_state.get("active_plan")
        if not isinstance(ap, Mapping):
            return None
        cfg = cls._cfg()
        age = run_state.get("age_s")
        if age is None or float(age) > float(cfg.get("max_age_s", 60.0)):
            return None
        if str(ap.get("material")) != str(obj.material):
            return None
        txy = ap.get("target_xy_cm") or ap.get("grasp_xy_cm")
        if not txy or math.hypot(float(txy[0]) - float(obj.x_cm), float(txy[1]) - float(obj.y_cm)) > float(
            cfg.get("match_radius_cm", 4.0)
        ):
            return None
        return dict(ap)

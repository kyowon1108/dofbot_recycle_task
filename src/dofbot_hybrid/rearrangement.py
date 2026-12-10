"""색종이 교착 해소용 임시 대피(TEMP_BUFFER) 계획(2026-12-10 오버홀 D4, 기본 꺼짐).

다른 재질 색종이를 점유한 물체가 제 색종이로 놓기 계획에 실패하면(예: 놓기 IK 해 없음), 작업 호 안 빈자리(버퍼)로 먼저
옮겨 색종이를 비운다. 대피 이동은 최종 성공 개수에 넣지 않으며, 판당 대피 횟수 상한을 둔다.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable, Optional, Sequence, Tuple

from .config import load_task_spec
from .grasp_policies import OverhaulConfig
from .orch_settings import OrchestratorSettings
from .plan_types import PickPlan
from .vision_bridge import DetectedObject

TEMP_BUFFER_METHOD = "temp_buffer"


def _footprint_radius_cm(obj: DetectedObject) -> float:
    return 0.5 * math.hypot(float(obj.width_cm), float(obj.length_cm))


class TempBufferPlanner:
    """크기 인지형 버퍼 자리 탐색 + 버퍼 놓기 계획."""

    def __init__(self, settings: OrchestratorSettings) -> None:
        self.settings = settings
        self.cfg = OverhaulConfig.section("temp_buffer")

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled", False))

    def max_evictions(self) -> int:
        return int(self.cfg.get("max_evictions_per_round", 2))

    def occupied_foreign_sheet(
        self, obj: DetectedObject, footprint_cm: Optional[Sequence[Sequence[float]]]
    ) -> Optional[str]:
        """물체가 점유한 '다른 재질' 색종이(없으면 None). 발자국이 없으면 중심점만 본다."""
        from .stage_select import _footprint_overlaps_sheet  # 순환 임포트 회피

        pts = footprint_cm if footprint_cm else [[float(obj.x_cm), float(obj.y_cm)]]
        mat = _footprint_overlaps_sheet(pts, self.settings.sheet_centers_cm, self.settings.sheet_half_cm)
        return mat if mat is not None and mat != obj.material else None

    def find_buffer_xy(self, obj: DetectedObject, scene: Sequence[DetectedObject]) -> Optional[Tuple[float, float]]:
        """작업 호 안에서 이웃·색종이와 `min_clear_cm` 이상 떨어진 가장 가까운 격자점(cm)."""
        arc = load_task_spec()["workspace_arc"]
        ax, ay = (float(v) for v in arc["center_cm"])
        ar = float(arc["radius_cm"])
        step = float(self.cfg.get("grid_step_cm", 2.0))
        clear = float(self.cfg.get("min_clear_cm", 1.5))
        keep = float(self.cfg.get("sheet_keepout_cm", 1.0))
        r_obj = _footprint_radius_cm(obj)
        r_min = float(self.cfg.get("min_radius_cm", 11.0))
        r_max = float(self.cfg.get("max_radius_cm", 22.0))
        best: Optional[Tuple[float, Tuple[float, float]]] = None
        n = int(math.ceil(ar / step))
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                x, y = ax + i * step, ay + j * step
                if math.hypot(x - ax, y - ay) > ar - r_obj or y < ay:
                    continue
                r = math.hypot(x, y)
                if not (r_min <= r <= r_max):
                    continue
                if any(
                    abs(x - sx) <= hx + r_obj + keep and abs(y - sy) <= hy + r_obj + keep
                    for m, (sx, sy) in self.settings.sheet_centers_cm.items()
                    for hx, hy in (self.settings.sheet_half_cm[m],)
                ):
                    continue
                if any(
                    o.track_id != obj.track_id
                    and math.hypot(x - float(o.x_cm), y - float(o.y_cm)) < r_obj + _footprint_radius_cm(o) + clear
                    for o in scene
                ):
                    continue
                d = math.hypot(x - float(obj.x_cm), y - float(obj.y_cm))
                if best is None or d < best[0]:
                    best = (d, (round(x, 2), round(y, 2)))
        return None if best is None else best[1]

    def plan_eviction(
        self,
        obj: DetectedObject,
        scene: Sequence[DetectedObject],
        start: Sequence[float],
        plan_fn: Callable[..., PickPlan],
        **plan_kwargs: Any,
    ) -> Optional[PickPlan]:
        """버퍼 자리를 놓기 목표로 바꿔 계획한다(`sheet_centers_cm` 재질 항목만 덮어씀). 실패하면 None."""
        from .plan_types import PlanError

        buf = self.find_buffer_xy(obj, scene)
        if buf is None:
            return None
        st = replace(self.settings, sheet_centers_cm={**dict(self.settings.sheet_centers_cm), obj.material: buf})
        try:
            plan = plan_fn(obj, scene, start, st, **plan_kwargs)
        except PlanError:
            return None
        note = f"TEMP_BUFFER 대피 → ({buf[0]:.1f},{buf[1]:.1f}) (성공 개수 미합산)"
        return replace(
            plan,
            drop=replace(plan.drop, method=TEMP_BUFFER_METHOD),
            plan_note=f"{note}; {plan.plan_note}" if plan.plan_note else note,
        )


def is_buffer_plan(plan: PickPlan) -> bool:
    return str(plan.drop.method) == TEMP_BUFFER_METHOD


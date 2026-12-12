"""색종이 교착 해소용 임시 대피(TEMP_BUFFER) 계획(2026-12-10 오버홀 D4, 기본 꺼짐).

다른 재질 색종이를 점유한 물체가 제 색종이로 놓기 계획에 실패하면(예: 놓기 IK 해 없음), 작업 호 안 빈자리(버퍼)로 먼저
옮겨 색종이를 비운다. 대피 이동은 최종 성공 개수에 넣지 않으며, 판당 대피 횟수 상한을 둔다.
"""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np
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

    def find_buffer_xy(self, obj: DetectedObject, scene: Sequence[DetectedObject],
                       footprint_of: Optional[Callable[[DetectedObject], Any]] = None) -> Optional[Tuple[float, float]]:
        """작업 호 안에서 이웃·색종이와 `min_clear_cm` 이상 떨어진 가장 가까운 격자점(cm)."""
        spots = self.buffer_candidates(obj, scene, footprint_of)
        return spots[0] if spots else None

    def buffer_candidates(self, obj: DetectedObject, scene: Sequence[DetectedObject],
                          footprint_of: Optional[Callable[[DetectedObject], Any]] = None) -> list:
        """버퍼 후보 격자점을 대상과 가까운 순으로 돌려준다.

        이웃 간격: 이웃 바닥 윤곽(`footprint_of`)이 있으면 윤곽까지 거리로 잰다. 없으면 외접원(대각선 절반)으로 잰다.
        2026-12-12 6차 실기 장면: 비닐 뭉치(6.4×14.6cm) 외접원 반경이 8cm라서 그 옆 빈자리까지 막혀 후보 0개였다.
        """
        arc = load_task_spec()["workspace_arc"]
        ax, ay = (float(v) for v in arc["center_cm"])
        ar = float(arc["radius_cm"])
        step = float(self.cfg.get("grid_step_cm", 2.0))
        clear = float(self.cfg.get("min_clear_cm", 1.5))
        keep = float(self.cfg.get("sheet_keepout_cm", 1.0))
        r_obj = _footprint_radius_cm(obj)
        r_min = float(self.cfg.get("min_radius_cm", 11.0))
        r_max = float(self.cfg.get("max_radius_cm", 22.0))
        polys = {}
        if footprint_of is not None:
            for o in scene:
                if o.track_id == obj.track_id:
                    continue
                try:
                    fp = footprint_of(o)
                except Exception:
                    fp = None
                if fp is not None and len(fp) >= 3:
                    polys[o.track_id] = np.asarray(fp, dtype=np.float32).reshape(-1, 1, 2)

        def _gap(x: float, y: float, o: DetectedObject) -> float:
            poly = polys.get(o.track_id)
            if poly is not None:
                return -float(cv2.pointPolygonTest(poly, (float(x), float(y)), True))  # 바깥이면 양수
            return math.hypot(x - float(o.x_cm), y - float(o.y_cm)) - _footprint_radius_cm(o)

        # 2단계 기준: 엄격(외접원 반경·설정 여유) → 후보가 없으면 완화(긴 변 절반·완화 여유). 완화 자리도 실제 놓기 계획의
        # 이웃 충돌·안전 검사를 그대로 통과해야 쓴다. 2026-12-11 163257 장면: 누운 컵(6.3×6.7cm) 외접원 4.6cm + 색종이
        # 반폭 2.5 + 1cm로 색종이 주변 16cm 사각형이 막혀 후보 0개 → 교착 해소 불가였다.
        relax = self.cfg.get("relaxed", {}) or {}
        tiers = [
            (r_obj, clear, keep),
            (0.5 * max(float(obj.width_cm), float(obj.length_cm)),
             float(relax.get("min_clear_cm", 0.8)), float(relax.get("sheet_keepout_cm", 0.3))),
        ]
        n = int(math.ceil(ar / step))
        for r_o, clr, kp in tiers:
            found: list = []
            for i in range(-n, n + 1):
                for j in range(-n, n + 1):
                    x, y = ax + i * step, ay + j * step
                    if math.hypot(x - ax, y - ay) > ar - r_o or y < ay:
                        continue
                    r = math.hypot(x, y)
                    if not (r_min <= r <= r_max):
                        continue
                    if any(
                        abs(x - sx) <= hx + r_o + kp and abs(y - sy) <= hy + r_o + kp
                        for m, (sx, sy) in self.settings.sheet_centers_cm.items()
                        for hx, hy in (self.settings.sheet_half_cm[m],)
                    ):
                        continue
                    if any(o.track_id != obj.track_id and _gap(x, y, o) < r_o + clr for o in scene):
                        continue
                    d = math.hypot(x - float(obj.x_cm), y - float(obj.y_cm))
                    found.append((d, (round(x, 2), round(y, 2))))
            if found:
                found.sort()
                return [xy for _d, xy in found]
        return []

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

        footprint_of = plan_kwargs.pop("footprint_of", None)
        max_tries = int(self.cfg.get("max_spot_tries", 6))
        plan = None
        buf = None
        for buf in self.buffer_candidates(obj, scene, footprint_of)[:max_tries]:
            st = replace(self.settings, sheet_centers_cm={**dict(self.settings.sheet_centers_cm), obj.material: buf})
            try:
                plan = plan_fn(obj, scene, start, st, **plan_kwargs)
            except PlanError as exc:
                plan = None
                if "놓기" not in str(exc):
                    break  # 집기 단계에서 막힘: 버퍼 자리를 바꿔도 같으니 남은 자리를 계획하지 않는다
                continue
            if "adjacent" in str(plan.drop.method):
                plan = None  # 버퍼 옆 놓기는 색종이 금지 구역 검사를 벗어날 수 있어 쓰지 않는다
                continue
            break
        if plan is None or buf is None:
            return None
        note = f"TEMP_BUFFER 대피 → ({buf[0]:.1f},{buf[1]:.1f}) (성공 개수 미합산)"
        return replace(
            plan,
            drop=replace(plan.drop, method=TEMP_BUFFER_METHOD),
            plan_note=f"{note}; {plan.plan_note}" if plan.plan_note else note,
        )


def is_buffer_plan(plan: PickPlan) -> bool:
    return str(plan.drop.method) == TEMP_BUFFER_METHOD


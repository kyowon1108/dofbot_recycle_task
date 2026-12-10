"""대시보드 실시간 비전용 비동기 백그라운드 IK 워커(`ik_worker.py`).

HTTP `/api/twin/vision` 핸들러에서 무거운 `plan_pick_with_fallback` 동기 호출을 완전히 분리해
YOLO+Latent 추론 응답을 항상 `180~300ms`(4~5 FPS)로 유지하고, 연속 피치·Co-Solve IK와
3D 집게 패드 투영은 백그라운드 데몬 스레드가 최신 프레임 기준으로 논블로킹 갱신한다.

실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..kinematics import servo_to_real, tip_state
from ..orchestrator import PlanError, RepositionRequired, plan_pick_with_fallback
from ..vision_bridge import DetectedObject
from .twin_model import compute_robot_geometry
from .vision_projector import DashboardVisionProjector


class BackgroundIKWorker:
    """최신 장면 스냅샷을 코얼레싱(coalesce)해 백그라운드에서 IK를 계산·캐싱한다."""

    POS_QUANT_CM: float = 1.5
    DIM_QUANT_CM: float = 1.5
    YAW_QUANT_DEG: float = 15.0
    SPOT_QUANT_CM: float = 3.0
    MAX_CACHE_ENTRIES: int = 64

    def __init__(
        self,
        *,
        auto_start: bool = True,
        planner_fn: Callable[..., Any] = plan_pick_with_fallback,
        half_span_cm: float = DashboardVisionProjector.DEFAULT_JAW_HALF_SPAN_CM,
    ) -> None:
        self._planner_fn = planner_fn
        self._half_span_cm = float(half_span_cm)
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop = threading.Event()
        self._cache: Dict[Any, Dict[str, Any]] = {}
        self._fallback_by_spot: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        self._pending_job: Optional[Dict[str, Any]] = None
        self._generation: int = 0
        self._thread: Optional[threading.Thread] = None
        if auto_start:
            self._thread = threading.Thread(target=self._run, name="dashboard-ik-worker", daemon=True)
            self._thread.start()

    @classmethod
    def cache_key(cls, obj: DetectedObject, cup_obs: Any = None) -> Tuple[Any, ...]:
        """지터(0.3cm / 3°)에 흔들리지 않도록 1.5cm·15° 단위로 양자화된 IK 캐시 키."""
        pq = cls.POS_QUANT_CM
        dq = cls.DIM_QUANT_CM
        yq = cls.YAW_QUANT_DEG
        return (
            str(obj.material),
            round(float(obj.x_cm) / pq),
            round(float(obj.y_cm) / pq),
            str(getattr(obj, "posture", "")),
            str(getattr(obj, "known_object", "")),
            round(float(obj.width_cm) / dq),
            round(float(obj.length_cm) / dq),
            round(float(obj.height_cm) / dq),
            round(float(getattr(obj, "grasp_yaw_deg", 0.0)) / yq),
            getattr(cup_obs, "posture", None) if cup_obs is not None else None,
            bool(getattr(cup_obs, "shape_untrusted", False)) if cup_obs is not None else False,
        )

    @classmethod
    def spot_key(cls, obj: DetectedObject, cup_obs: Any = None) -> Tuple[Any, ...]:
        """같은 자리 직전 값 대체 키. 자세·컵 자세를 포함해 세움↔누움이 바뀐 컵에 이전 자세 미리보기를 쓰지 않는다(D5)."""
        sq = cls.SPOT_QUANT_CM
        return (
            str(obj.material),
            round(float(obj.x_cm) / sq),
            round(float(obj.y_cm) / sq),
            str(getattr(obj, "posture", "")),
            getattr(cup_obs, "posture", None) if cup_obs is not None else None,
        )

    def lookup(self, obj: DetectedObject, cup_obs: Any = None) -> Optional[Dict[str, Any]]:
        """HTTP 스레드에서 O(1) 논블로킹으로 최신 IK 캐시(또는 동일 자리 직전 값)를 읽는다."""
        ck = self.cache_key(obj, cup_obs)
        sk = self.spot_key(obj, cup_obs)
        with self._lock:
            hit = self._cache.get(ck)
            if hit is not None:
                return dict(hit)
            fb = self._fallback_by_spot.get(sk)
            return dict(fb) if fb is not None else None

    def solve_now(
        self,
        item: Dict[str, Any],
        scene_objs: Sequence[DetectedObject],
        start_q: Sequence[float],
        orch_settings: Any,
    ) -> Dict[str, Any]:
        """동기 계산(백그라운드 워커가 없는 서버·시험 경로용). 결과를 캐시에도 넣는다."""
        obj: DetectedObject = item["obj"]
        cup_obs = item.get("cup_obs")
        entry = self._solve_entry(item, scene_objs, start_q, orch_settings)
        with self._lock:
            self._cache[self.cache_key(obj, cup_obs)] = entry
            self._fallback_by_spot[self.spot_key(obj, cup_obs)] = entry
        return dict(entry)

    def submit(
        self,
        ordered_items: Sequence[Dict[str, Any]],
        scene_objs: Sequence[DetectedObject],
        start_q: Sequence[float],
        orch_settings: Any,
    ) -> None:
        """최신 장면 작업만 덮어써서 백그라운드 스레드에 넘긴다(큐 적체 없음)."""
        with self._lock:
            self._pending_job = {
                "generation": self._generation,
                "items": list(ordered_items),
                "scene_objs": list(scene_objs),
                "start_q": [float(v) for v in start_q],
                "orch_settings": orch_settings,
            }
        self._wakeup.set()

    def clear(self) -> None:
        """모드 전환(Task 1 ↔ Task 2) 시 이전 캐시를 비우고 세대를 올린다."""
        with self._lock:
            self._generation += 1
            self._cache.clear()
            self._fallback_by_spot.clear()
            self._pending_job = None

    def stop(self, timeout_s: float = 2.0) -> None:
        """워커 스레드를 안전하게 종료한다."""
        self._stop.set()
        self._wakeup.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wakeup.wait(timeout=0.5)
            self._wakeup.clear()
            if self._stop.is_set():
                break
            with self._lock:
                job = self._pending_job
                self._pending_job = None
            if job is None:
                continue
            self._process_job(job)

    def _process_job(self, job: Dict[str, Any]) -> None:
        gen = int(job["generation"])
        items = job["items"]
        scene_objs = job["scene_objs"]
        start_q = job["start_q"]
        orch_settings = job["orch_settings"]

        for item in items:
            if self._stop.is_set():
                return
            with self._lock:
                # 새 장면 작업이나 모드 초기화가 들어오면 낡은 프레임 계산을 즉시 중단한다.
                if gen != self._generation or self._pending_job is not None:
                    return
            obj: DetectedObject = item["obj"]
            if obj.material not in orch_settings.materials or item.get("spec") is None:
                continue
            cup_obs = item.get("cup_obs")
            ck = self.cache_key(obj, cup_obs)
            with self._lock:
                if ck in self._cache:
                    continue
            entry = self._solve_entry(item, scene_objs, start_q, orch_settings)
            sk = self.spot_key(obj, cup_obs)
            with self._lock:
                if gen != self._generation:
                    return
                if len(self._cache) >= self.MAX_CACHE_ENTRIES:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[ck] = entry
                self._fallback_by_spot[sk] = entry

    def _solve_entry(
        self,
        item: Dict[str, Any],
        scene_objs: Sequence[DetectedObject],
        start_q: Sequence[float],
        orch_settings: Any,
    ) -> Dict[str, Any]:
        obj: DetectedObject = item["obj"]
        spec = item["spec"]
        cup_obs = item.get("cup_obs")
        footprint_cm = item.get("footprint_cm")
        rim_hint = item.get("rim_hint")

        grasp_primitive = spec.grasp_primitive
        gx, gy = float(spec.target_xy_cm[0]), float(spec.target_xy_cm[1])
        rec_j5 = float(spec.recommended_j5_deg)
        pick_z_cm = round(float(spec.pad_z_cm), 2)
        proj_z = round(float(spec.pad_z_cm), 2)
        ik_ok = False
        ik_mode: Optional[str] = None
        shoulder_load: Optional[float] = None
        ik_reason: Optional[str] = None
        ik_preview_obj: Optional[Dict[str, Any]] = None
        jaw_pts_list: Optional[List[List[float]]] = None

        try:
            plan = self._planner_fn(
                obj,
                scene_objs,
                start_q,
                orch_settings,
                allow_rim_pinch=True,
                allow_reposition=True,
                footprint_cm=footprint_cm,
                rim_hint_xy_cm=rim_hint,
                cup_obs=cup_obs,
            )
            grasp_sol = plan.grasp
            grasp_primitive = plan.strategy_primitive
            gx, gy = float(plan.grasp_tip_cm[0]), float(plan.grasp_tip_cm[1])
            rec_j5 = float(grasp_sol.real_deg[4])
            pick_z_cm = round(float(grasp_sol.tip_cm[2]), 2)
            proj_z = round(float(plan.grasp_pad_z_cm), 2)
            ik_ok = True
            ik_mode = grasp_sol.approach_class
            shoulder_load = grasp_sol.shoulder_load
            goal_q = list(grasp_sol.servo_deg)
            jaw_world = DashboardVisionProjector.jaw_axis_world_cm(
                grasp_sol,
                (gx, gy, DashboardVisionProjector.jaw_yaw_deg(gx, gy, rec_j5), proj_z),
                open_deg=orch_settings.open_deg,
                half_span_cm=self._half_span_cm,
            )
            jaw_pts_list = [[round(float(v), 3) for v in row] for row in jaw_world]
            path_cm: List[List[float]] = []
            for alpha in np.linspace(0.0, 1.0, 25):
                q_interp = [s_v + float(alpha) * (g_v - s_v) for s_v, g_v in zip(start_q, goal_q)]
                tip_m, _, _ = tip_state(servo_to_real(q_interp))
                path_cm.append([round(float(v) * 100.0, 2) for v in tip_m])
            ik_preview_obj = {
                "path_ok": True,
                "profile": plan.profile or grasp_sol.profile,
                "approach_class": grasp_sol.approach_class,
                "tilt_from_vertical_deg": grasp_sol.tilt_from_vertical_deg,
                "shoulder_load": grasp_sol.shoulder_load,
                "body_low_cm": grasp_sol.body_low_cm,
                "pad_low_cm": grasp_sol.pad_low_cm,
                "tip_cm": list(grasp_sol.tip_cm),
                "servo_deg": goal_q,
                "geometry": compute_robot_geometry(goal_q),
                "path_cm": path_cm,
            }
        except (PlanError, RepositionRequired) as plan_exc:
            ik_ok = False
            ik_reason = str(plan_exc)
            ik_preview_obj = {"path_ok": False, "reason": ik_reason}

        return {
            "grasp_primitive": grasp_primitive,
            "gx": gx,
            "gy": gy,
            "rec_j5": rec_j5,
            "pick_z_cm": pick_z_cm,
            "proj_z": proj_z,
            "ik_ok": ik_ok,
            "ik_mode": ik_mode,
            "shoulder_load": shoulder_load,
            "ik_reason": ik_reason,
            "ik_preview": ik_preview_obj,
            "jaw_pts_cm": jaw_pts_list,
            "solved_ts": time.monotonic(),
        }

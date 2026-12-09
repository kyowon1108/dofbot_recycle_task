"""색종이 위에 정렬된 물체들을 다음 실기 라운드 시험을 위해 빈 작업 공간으로 안전하게 재배치(분산)한다.

사용자 실기 승인(`--approved`) 후에만 실행하며, `OrchestratorSettings.sheet_centers_cm`를
목표 분산 좌표로 바꿔 `OracleOrchestrator` 안전 경로 계획/실행/복귀를 그대로 사용한다.
실행 예:
  env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Volumes/KAPR/Dofbot_LKW/src \
    /Users/kapr/Projects/University/dofbot/.venv/bin/python scripts/scatter_scene.py --approved
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sys
import time
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.request import ProxyHandler, build_opener

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)
urllib.request.install_opener(build_opener(ProxyHandler({})))

from dofbot_hybrid.config import load_json_config  # noqa: E402
from dofbot_hybrid.hw_client import HardwareClient  # noqa: E402
from dofbot_hybrid.latent_classifier import build_latent_classifier  # noqa: E402
from dofbot_hybrid.live_detector import DetectionBatch  # noqa: E402
from dofbot_hybrid.orchestrator import (  # noqa: E402
    OracleOrchestrator,
    OrchestratorSettings,
    PickPlan,
    build_hardware_orchestrator,
    finger_gap_cm,
    load_orchestrator_settings,
    object_obstacle,
)
from dofbot_hybrid.perception import DetectorFactory, PROPOSAL_BACKENDS, SceneDetector  # noqa: E402
from dofbot_hybrid.stage_select import on_sheet  # noqa: E402
from dofbot_hybrid.vision_bridge import DetectedObject  # noqa: E402

SCATTER_TARGETS_CM: Dict[str, Tuple[float, float]] = {
    "vinyl": (-11.5, 17.5),
    "paper": (7.5, 18.5),
    "plastic": (-1.5, 14.5),
}
ALL_SHEETS_OCCUPIED: Set[str] = {"paper", "vinyl", "plastic"}


class SceneScatterer:
    """객체지향 장면 분산 조율기: 색종이 위 물체를 빈 매트 영역으로 재배치한다."""

    def __init__(
        self,
        detector: SceneDetector,
        settings: OrchestratorSettings,
        *,
        cam_url: str,
        robot_url: str,
        only_material: Optional[str] = None,
        allow_reposition: bool = False,
        vinyl_xy: Optional[Tuple[float, float]] = None,
        plastic_xy: Optional[Tuple[float, float]] = None,
        paper_xy: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.detector = detector
        self.orig_sheet_centers: Dict[str, Tuple[float, float]] = dict(settings.sheet_centers_cm)
        targets = dict(SCATTER_TARGETS_CM)
        if vinyl_xy is not None:
            targets["vinyl"] = (float(vinyl_xy[0]), float(vinyl_xy[1]))
        if plastic_xy is not None:
            targets["plastic"] = (float(plastic_xy[0]), float(plastic_xy[1]))
        if paper_xy is not None:
            targets["paper"] = (float(paper_xy[0]), float(paper_xy[1]))
        self.only_material = only_material
        self.allow_reposition = bool(allow_reposition)
        self.cam_url = cam_url
        self.robot_url = robot_url
        self.base_settings = settings
        self.scatter_settings = replace(
            settings,
            sheet_centers_cm=targets,
            on_sheet_margin_cm=2.0,
            on_sheet_exit_margin_cm=2.5,
        )
        self.latest_batch: Optional[DetectionBatch] = None
        self.pre_pick_objects: List[DetectedObject] = []
        self.collateral_loss: Optional[Dict[str, Any]] = None
        self.last_park_status: Dict[str, Any] = {}

    @staticmethod
    def relabel_sheet_others(
        batch: DetectionBatch,
        sheet_centers_cm: Dict[str, Tuple[float, float]],
        radius_cm: float = 5.5,
    ) -> DetectionBatch:
        """색종이 중심 반경 내 `other` 물체를 해당 색종이 재질로 보정한다(분산 대상 식별용)."""
        new_objs: List[DetectedObject] = []
        for o in batch.objects:
            if o.material == "other":
                best_mat: Optional[str] = None
                best_d = radius_cm
                for mat, (sx, sy) in sheet_centers_cm.items():
                    d = math.hypot(float(o.x_cm) - float(sx), float(o.y_cm) - float(sy))
                    if d <= best_d:
                        best_d = d
                        best_mat = mat
                if best_mat is not None:
                    o = replace(o, material=best_mat, confidence=max(0.75, float(o.confidence)))
            new_objs.append(o)
        return replace(batch, objects=new_objs)

    def _detect(
        self,
        frame_bgr: Any,
        *,
        occupied_set: Set[str],
        fast_only: bool = False,
        relabel: bool = False,
    ) -> DetectionBatch:
        batch = self.detector.detect(
            frame_bgr,
            occupied_sheets=occupied_set,
            use_state_judge=False,
            fast_only=fast_only,
        )
        return self.relabel_sheet_others(batch, self.orig_sheet_centers) if relabel else batch

    def set_deadline(self, deadline_monotonic: Optional[float]) -> None:
        self.detector.set_deadline(deadline_monotonic)

    def __call__(self) -> List[DetectedObject]:
        return self.vision()

    def vision(self) -> List[DetectedObject]:
        time.sleep(0.35)
        self.detector.reset_history()
        batch: Optional[DetectionBatch] = None
        for _ in range(self.detector.decision_frames):
            frame = self.detector.grab_frame(self.cam_url)
            batch = self._detect(frame, occupied_set=ALL_SHEETS_OCCUPIED, fast_only=False, relabel=True)
        assert batch is not None
        self.latest_batch = batch
        self.pre_pick_objects = list(batch.objects)
        return list(batch.objects)

    def after_scatter_check(self, plan: PickPlan) -> bool:
        self.collateral_loss = None
        time.sleep(float(self.base_settings.settle_s))
        tx, ty = float(plan.drop.target_xy_cm[0]), float(plan.drop.target_xy_cm[1])
        gx, gy = float(plan.target.x_cm), float(plan.target.y_cm)
        same_place = math.hypot(tx - gx, ty - gy) <= 4.5
        pre_objs = list(self.pre_pick_objects)
        preexisting_at_drop = [
            (float(o.x_cm), float(o.y_cm))
            for o in pre_objs
            if o.track_id != plan.target.track_id and math.hypot(o.x_cm - tx, o.y_cm - ty) <= 6.5
        ]
        neighbors = [
            o
            for o in pre_objs
            if o.track_id != plan.target.track_id
            and math.hypot(o.x_cm - gx, o.y_cm - gy) > 3.0
            and (o.material in ("paper", "vinyl", "plastic") or float(o.confidence) >= 0.35)
        ]

        last_loss: Optional[Dict[str, Any]] = None
        for attempt in range(2):
            if attempt > 0:
                time.sleep(0.35)
            self.detector.reset_history()
            frame = self.detector.grab_frame(self.cam_url)
            # 1차는 fast_only=True로 빠르게 검사하고, 이웃 누락이 의심되면 2차에서 풀 깊이(MoGe-2)로 재확인해 허위 유실 방지
            v_batch = self._detect(
                frame,
                occupied_set=ALL_SHEETS_OCCUPIED,
                fast_only=(attempt == 0),
                relabel=False,
            )

            at_target = any(
                (o.material == plan.target.material or o.material == "other")
                and math.hypot(o.x_cm - tx, o.y_cm - ty) <= 6.5
                and (
                    same_place
                    or not any(math.hypot(o.x_cm - px, o.y_cm - py) <= 2.2 for px, py in preexisting_at_drop)
                )
                for o in v_batch.objects
            )
            left_origin = same_place or (
                not any(math.hypot(o.x_cm - gx, o.y_cm - gy) <= 2.5 for o in v_batch.objects)
            )
            moved_ok = bool(at_target and left_origin)

            missing_nb: Optional[Dict[str, Any]] = None
            for nb in neighbors:
                present = any(
                    math.hypot(float(v.x_cm) - float(nb.x_cm), float(v.y_cm) - float(nb.y_cm)) <= 4.8
                    for v in v_batch.objects
                )
                if not present:
                    missing_nb = {
                        "material": nb.material,
                        "expected_xy": [round(float(nb.x_cm), 2), round(float(nb.y_cm), 2)],
                        "remaining_count": len(v_batch.objects),
                    }
                    break

            if moved_ok and missing_nb is None:
                return True
            last_loss = missing_nb

        if last_loss is not None:
            self.collateral_loss = last_loss
        return False

    def run(self, *, snapshot_out: Path) -> Dict[str, Any]:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from run_real_round import _safe_return_to_park  # noqa: E402

        speed_cli = HardwareClient(robot_base_url=self.robot_url, dry_run=False, timeout_s=5.0)
        prev_pol = "risk"
        try:
            prev_pol = str((speed_cli.get_robot_state().get("speed_config") or {}).get("stage_policy") or "risk")
            speed_cli.set_speed_config(stage_policy="off", note="scatter_scene")
        except Exception:
            pass

        res = None
        pre_park_res: Dict[str, Any] = {"ok": False, "status": "park_failed", "reason": "not_checked"}
        post_park_res: Dict[str, Any] = {"ok": True, "status": "skipped"}
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        try:
            try:
                pre_park_res = _safe_return_to_park(self.robot_url, self.base_settings)
                self.last_park_status = pre_park_res
                if not pre_park_res.get("ok"):
                    return {
                        "stop_reason": "park_failed",
                        "elapsed_s": 0.0,
                        "n_success": 0,
                        "picks": [],
                        "collateral_loss": None,
                        "park_status": pre_park_res,
                        "post_scatter_objects": [],
                        "snapshot": str(snapshot_out),
                    }
                orch: OracleOrchestrator = build_hardware_orchestrator(
                    Path("/dev/null"),
                    approved=True,
                    robot_base_url=self.robot_url,
                    cam_base_url=self.cam_url,
                    recorder=None,
                    settings=self.scatter_settings,
                )

                def _on_stop_sig(_signum: int, _frame: Any) -> None:
                    orch.stop_event.set()

                signal.signal(signal.SIGINT, _on_stop_sig)
                signal.signal(signal.SIGTERM, _on_stop_sig)

                orch.vision = self
                orch.footprint_fn = lambda o: (self.latest_batch.footprints_cm.get(o.track_id) if self.latest_batch else None)
                orch.rim_hint_fn = lambda o: (
                    (getattr(self.latest_batch, "rim_hints_cm", {}) or {}).get(o.track_id)
                    if self.latest_batch
                    else None
                )
                orch.cup_obs_fn = lambda o: (self.latest_batch.cup_observations.get(o.track_id) if self.latest_batch else None)
                orch.allow_rim_pinch = True
                orch.allow_reposition = self.allow_reposition
                orch.success_fn = self.after_scatter_check
                if self.only_material is not None:
                    orig_rc = orch._round_candidates

                    def _only_rc(scene_seq: Sequence[DetectedObject], mem_obj: Any) -> Tuple[List[DetectedObject], List[DetectedObject]]:
                        all_c, cur_c = orig_rc(scene_seq, mem_obj)
                        f_all = [c for c in all_c if c.material == self.only_material]
                        f_cur = [c for c in cur_c if c.material == self.only_material] or f_all
                        return f_all, f_cur

                    orch._round_candidates = _only_rc  # type: ignore[method-assign]
                res = orch.run_round(max_picks=1 if self.only_material is not None else 3)
            finally:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
                try:
                    speed_cli.set_speed_config(stage_policy=prev_pol, note="restore_after_scatter")
                except Exception:
                    pass
                if pre_park_res.get("ok"):
                    cur_obs = (
                        tuple(object_obstacle(o, self.base_settings) for o in self.latest_batch.objects)
                        if self.latest_batch is not None
                        else ()
                    )
                    post_park_res = _safe_return_to_park(self.robot_url, self.base_settings, obstacles=cur_obs)
                    self.last_park_status = post_park_res

            time.sleep(0.4)
            snap_frame = self.detector.grab_frame(self.cam_url)
            self.detector.reset_history()
            snap_batch = self._detect(snap_frame, occupied_set=set(), fast_only=False, relabel=False)
            self.detector.save_debug_overlay(snap_frame, snap_batch, snapshot_out)
        finally:
            try:
                self.detector.close()
            except Exception:
                pass

        open_gap_cm = round(float(finger_gap_cm(40.0)), 2)
        already_at_target = False
        if self.only_material is not None and res is not None and res.n_success == 0 and res.stop_reason == "남은 대상 없음":
            chk_objs = list(snap_batch.objects) or (list(self.latest_batch.objects) if self.latest_batch else [])
            for o in chk_objs:
                if (
                    o.material == self.only_material
                    and on_sheet(o, self.scatter_settings) == self.only_material
                    and on_sheet(o, self.base_settings) != self.only_material
                ):
                    already_at_target = True
                    break

        stop_reason_out = "이미 분산 목표 구역에 있음" if already_at_target else (res.stop_reason if res else "aborted")
        diagnostics: Optional[Dict[str, Any]] = None
        if (res is None or res.n_success == 0) and not already_at_target:
            diagnostics = {
                "open_gap_cm": open_gap_cm,
                "latest_objects": [
                    {
                        "id": o.track_id,
                        "material": o.material,
                        "width_cm": o.width_cm,
                        "length_cm": o.length_cm,
                        "height_cm": o.height_cm,
                        "xy": [o.x_cm, o.y_cm],
                        "exceeds_open_gap": float(min(o.width_cm, o.length_cm)) > open_gap_cm,
                    }
                    for o in (self.latest_batch.objects if self.latest_batch else [])
                ],
            }

        return {
            "stop_reason": stop_reason_out,
            "already_at_target": already_at_target,
            "elapsed_s": res.elapsed_s if res else 0.0,
            "n_success": res.n_success if res else 0,
            "picks": [
                {
                    "material": p.material,
                    "from_xy": [p.plan.target.x_cm, p.plan.target.y_cm] if p.plan else None,
                    "to_xy": list(p.plan.drop.target_xy_cm) if p.plan else None,
                    "motion_ok": p.motion_ok,
                    "success": p.success,
                    "reason": p.reason,
                }
                for p in (res.picks if res else [])
            ],
            "collateral_loss": self.collateral_loss,
            "park_status": self.last_park_status,
            "diagnostics": diagnostics,
            "post_scatter_objects": [
                {"id": o.track_id, "material": o.material, "posture": o.posture, "xy": [o.x_cm, o.y_cm], "h": o.height_cm}
                for o in snap_batch.objects
            ],
            "snapshot": str(snapshot_out),
        }


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="색종이 위 정렬 물체를 빈 작업 공간으로 안전 분산")
    ap.add_argument("--approved", action="store_true", help="사용자 실기 실행 승인 플래그")
    ap.add_argument("--profile", default="conservative", choices=("conservative", "extended_verified"))
    ap.add_argument("--cam-url", default="http://169.254.10.10:5558")
    ap.add_argument("--robot-url", default="http://127.0.0.1:5560")
    ap.add_argument("--only", choices=("paper", "vinyl", "plastic"), default=None, help="특정 재질 1개만 분산 이동")
    ap.add_argument("--allow-reposition", action="store_true", help="지정 대상 직접 파지 불가 시 1회 사전 재배치 허용(기본 끔)")
    ap.add_argument("--vinyl-xy", type=float, nargs=2, default=None, metavar=("X", "Y"), help="비닐 목표 분산 좌표(cm)")
    ap.add_argument("--plastic-xy", type=float, nargs=2, default=None, metavar=("X", "Y"), help="플라스틱 목표 분산 좌표(cm)")
    ap.add_argument("--paper-xy", type=float, nargs=2, default=None, metavar=("X", "Y"), help="종이 목표 분산 좌표(cm)")
    ap.add_argument(
        "--proposal-backend",
        choices=PROPOSAL_BACKENDS,
        default=None,
        help="물체 인식 백엔드 (미지정 시 configs/vision.json 설정 사용, 기본 open_world)",
    )
    ap.add_argument(
        "--snapshot-out",
        type=Path,
        default=Path("/Volumes/KAPR/Dofbot_LKW/experiments/20261208_postfix_run/before_round7.jpg"),
    )
    return ap


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = _build_parser()
    args = ap.parse_args(argv)
    try:
        args.proposal_backend = DetectorFactory.resolve_backend(args.proposal_backend)
    except ValueError as exc:
        ap.error(str(exc))
    return args


def main() -> int:
    args = _parse_args()
    if not args.approved:
        raise SystemExit("오류: 실기 팔 구동을 위해서는 --approved 플래그가 필요합니다.")

    logging.basicConfig(level=logging.WARNING, stream=sys.stdout, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("dofbot_hybrid").setLevel(logging.INFO)

    st = load_orchestrator_settings(profile=args.profile)
    latent_clf = build_latent_classifier(load_json_config("vision.json"), mode="assist") if args.proposal_backend in ("open_world", "hybrid") else None
    if latent_clf is not None:
        latent_clf.warmup()
    detector = DetectorFactory.create(args.proposal_backend, latent_classifier=latent_clf, latent_mode="assist")
    scatterer = SceneScatterer(
        detector,
        st,
        cam_url=args.cam_url,
        robot_url=args.robot_url,
        only_material=args.only,
        allow_reposition=bool(args.allow_reposition),
        vinyl_xy=tuple(args.vinyl_xy) if args.vinyl_xy is not None else None,
        plastic_xy=tuple(args.plastic_xy) if args.plastic_xy is not None else None,
        paper_xy=tuple(args.paper_xy) if args.paper_xy is not None else None,
    )
    summary = scatterer.run(snapshot_out=args.snapshot_out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    park_ok = bool((summary.get("park_status") or {}).get("ok", True))
    return 2 if (summary.get("stop_reason") == "park_failed" or not park_ok) else 0


if __name__ == "__main__":
    raise SystemExit(main())

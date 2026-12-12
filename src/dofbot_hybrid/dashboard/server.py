"""Toss 스타일 3D 디지털 트윈·모니터링 대시보드 HTTP 서버 (로컬 + Tailscale 동시 지원).

엔드포인트 (로봇 교시 제어 POST 3개만 로봇에 명령을 보내고, 나머지는 읽기 전용):
  - /                              정적 웹 UI (index.html)
  - /favicon.ico                   204 No Content (콘솔 404 방지)
  - /static/<file>                 CSS / JS / vendor Three.js 정적 자산
  - /assets/body/<file>            DOFBOT 3D 몸통 OBJ 메시
  - /assets/gripper/<file>         JYH 그리퍼 STL 메시
  - /api/status                    카메라·보정·로봇·현황Task·모델·실험 통합 JSON
  - /api/twin/scene                3D 씬 구성 + 12-07 리본 SVG 오버레이 투영 JSON
  - /api/twin/pose                 실시간(또는 대기 자세 폴백) 3D 로봇 링크/그리퍼 기하 JSON
  - /api/twin/vision               실시간 YOLO/CLIP 검출 · 3D 좌표 · 모델 판단 미리보기 JSON
  - /api/twin/vision_mode          GET/POST 무구동 Task 1(yolo) ↔ Task 2(yolo_clip+CLIP) 전환 JSON
  - /api/twin/preview              무구동 연속-피치 IK 경로 미리보기 JSON
  - /api/experiment/<name>         실험 README.md 원문 JSON
  - /api/calib/overlay.jpg         리본 카메라 재보정 검증 오버레이 JPEG
  - /api/cam/<name>/stream.mjpg    Pi 5558 MJPEG 스트림 프록시
  - /api/cam/<name>/frame.jpg      Pi 5558 단건 JPEG 프록시
  - POST /api/robot/torque         힘 빼기/넣기 토글(2026-12-10, 규칙은 robot_control.py)
  - POST /api/robot/resume         힘을 넣은 뒤 이동 재개
  - POST /api/robot/pose_label     정답 자세 저장(관절·FK·탑뷰 1장·직전 비전 물체)
"""

from __future__ import annotations

import json
import math
import mimetypes
import re
import threading
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from ..config import PACKAGE_ROOT, load_arm_limits, load_json_config, load_sheets_5cm
from ..grasp_strategy import select_grasp_strategy
from ..kinematics import base_angle as _base_angle, servo_to_real, tip_state
from ..latent_classifier import build_latent_classifier, resolve_latent_mode
from ..live_detector import estimate_height_and_posture
from ..orchestrator import (
    PlanError,
    RepositionRequired,
    finger_gap_cm,
    load_orchestrator_settings,
    plan_pick_with_fallback,
    select_candidates as _select_candidates,
)
from ..perception import DetectorFactory, SceneDetector
from ..perception.arm_masker import OcclusionMap, RobotArmMasker
from ..perception.camera_checkpoint import DetectorDriftSession
from ..perception.ghost_filter import RunStateTrustPolicy
from ..perception.nadir_geometry import VirtualNadirProjector
from ..perception.tuning import dataclass_from_mapping, section as _tuning_section
from ..siglip2_judge import build_siglip2_material_judge
from ..vision_bridge import DetectedObject
from .camera_proxy import ALLOWED_CAMERAS, fetch_frame_jpeg, stream_mjpeg
from .active_plan import ActivePlanOverlay
from .ik_worker import BackgroundIKWorker
from .display_stabilizer import DisplayStabilizer
from .robot_control import ROBOT_POST_PATHS, dispatch as robot_dispatch, pick_status, load_pose_label_config, request_block_reason
from .state_provider import collect_dashboard_status, fetch_robot_state, joint_sample_matches_frame, read_experiment_markdown
from .twin_model import BODY_DIR, GRIPPER_DIR, build_scene_config, compute_ik_preview, compute_robot_geometry
from .vision_projector import DashboardVisionProjector

STATIC_DIR = Path(__file__).resolve().parent / "static"
_BODY_RE = re.compile(r"^body_(base_link|link[1-5])_(black|brass|dark|green|silver|white)\.obj$")
_GRIPPER_RE = re.compile(r"^(arm_link5|[lr]link[1-3])\.STL$")

# 대시보드 비전 오버레이·전략 미리보기 전역 상수
DASHBOARD_VISION_TTL_S: float = 0.15  # 비전 추론 결과 캐시 유지 시간(s)
JAW_HALF_SPAN_PREVIEW_CM: float = 2.2  # 오버레이 파지 축 양끝 점 표시 반경(cm)
VISION_MODES = ("task1_yolo", "task2_yolo_clip")
CLIP_MODELS = ("siglip2", "openai_clip")
KNOWN_OBJECT_KO: Dict[str, str] = {
    "paper_pack": "보라 종이팩",
    "chocopie": "초코파이",
}
PRIMITIVE_KO_LABELS: Dict[str, str] = {
    "rim_pinch": "림 집기",
    "taper_body_enclose": "몸통 집기",
    "inverted_body_enclose": "뒤집힌 몸통",
    "lying_bottom_enclose": "바닥 감싸기",
    "side_enclose": "옆 감싸기",  # 2026-12-12: 세운 팩 축 관통(기울여 좌우 감싸기) 포함 — "측면 수평"은 옛 수평 옆잡기 이름이라 오해를 부름
    "edge_pinch": "모서리 집기",
    "reposition": "사전 재배치",
    "center_enclose": "중앙",
}  # 파지 전략 한글 표시 매핑


class DashboardHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address,
        *,
        cam_base_url: str = "http://169.254.10.10:5558",
        robot_base_url: str = "http://127.0.0.1:5560",
        listen_port: int = 8795,
        enable_vision: bool = True,
        proposal_backend: Optional[str] = None,
        vision_fast_only: bool = True,
    ):
        self.cam_base_url = cam_base_url
        self.robot_base_url = robot_base_url
        self.listen_port = listen_port
        self.enable_vision = enable_vision
        self.proposal_backend = proposal_backend
        self.vision_fast_only = bool(vision_fast_only)
        self._vision_lock = threading.Lock()
        self._vision_waiters_lock = threading.Lock()
        self._vision_waiters = 0
        self._max_vision_waiters = 4
        self._vision_cache: Optional[Dict[str, Any]] = None
        self._vision_ts: float = 0.0
        self._detector: Optional[SceneDetector] = None
        self._detectors: Dict[str, SceneDetector] = {}
        self._latent_clf: Any = None
        self._clip_judges: Dict[str, Any] = {}
        self._ik_worker = BackgroundIKWorker(
            auto_start=bool(enable_vision),
            half_span_cm=JAW_HALF_SPAN_PREVIEW_CM,
        )
        vision_cfg = load_json_config("vision.json")
        default_backend = DetectorFactory.resolve_backend(proposal_backend, vision_cfg)
        self.vision_mode: str = "task2_yolo_clip" if default_backend == "yolo_clip" else "task1_yolo"
        default_clip = str((vision_cfg.get("siglip2_judge") or {}).get("model", "siglip2"))
        self.clip_model: str = default_clip if default_clip in CLIP_MODELS else "siglip2"
        self._camera_drift: Optional[DetectorDriftSession] = None
        self._drift_last_ts: float = 0.0
        self._drift_last_status: Optional[Dict[str, Any]] = None
        self._drift_interval_s: float = 30.0
        self.vision_ttl_s: float = DASHBOARD_VISION_TTL_S
        self.pose_label_root: Optional[Path] = None  # None = configs/pose_label.json storage.root (시험은 임시 폴더로 바꾼다)
        super().__init__(server_address, DashboardHandler)

    def server_close(self) -> None:
        ik_worker = getattr(self, "_ik_worker", None)
        if ik_worker is not None:
            try:
                ik_worker.stop()
            except Exception:
                pass
        super().server_close()
        closed: set[int] = set()
        for det in [getattr(self, "_detector", None), *getattr(self, "_detectors", {}).values()]:
            if det is not None and id(det) not in closed:
                closed.add(id(det))
                try:
                    det.close()
                except Exception:
                    pass
        for judge in getattr(self, "_clip_judges", {}).values():
            try:
                judge.close()
            except Exception:
                pass


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # 고빈도 폴링 로그 억제
        return

    def _send_json(self, payload: object, status: int = 200) -> None:
        # Task2(yolo_clip) 재맞춤 결과에 numpy 배열·수가 섞여 온다 → 목록·파이썬 수로 바꿔 보낸다.
        raw = json.dumps(payload, ensure_ascii=False,
                         default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_file(self, base_dir: Path, rel_path: str, *, content_type: Optional[str] = None, cache: str = "no-cache") -> None:
        safe = rel_path.lstrip("/")
        if ".." in safe or safe.startswith("._"):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        target = (base_dir / safe).resolve()
        if not target.is_relative_to(base_dir.resolve()) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype = content_type
        if ctype is None:
            ctype, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif target.suffix in (".js", ".mjs"):
                ctype = "application/javascript; charset=utf-8"
            elif target.suffix == ".html":
                ctype = "text/html; charset=utf-8"
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _current_pose_payload(self, srv: DashboardHTTPServer) -> Dict[str, Any]:
        robot = fetch_robot_state(srv.robot_base_url)
        actual = robot.get("actual_deg")
        live = bool(
            robot.get("online")
            and isinstance(actual, list)
            and len(actual) >= 6
            and all(v is not None for v in actual[:6])
        )
        if live:
            q = [float(v) for v in actual[:6]]
        else:
            q = [float(v) for v in load_arm_limits()["park_pose_deg"]]
        geo = compute_robot_geometry(q)
        return {
            "ok": True,
            "live": live,
            "busy": bool(robot.get("busy", False)),
            "stop_reason": robot.get("stop_reason"),
            "geometry": geo,
        }

    @staticmethod
    def _read_live_run_state() -> Optional[Dict[str, Any]]:
        run_path = PACKAGE_ROOT / "experiments" / "live_run_state.json"
        if not run_path.is_file():
            return None
        try:
            data = json.loads(run_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if isinstance(data, dict):
            updated = data.get("updated_at_epoch")
            if isinstance(updated, (int, float)):
                data["age_s"] = round(max(0.0, time.time() - float(updated)), 1)
            return data
        return None

    @staticmethod
    def _live_run_snapshot(run_state: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """실기가 진행 중이면 실기가 판정한 프레임·배치(`experiments/live_vision_snapshot.pkl`)를 돌려준다.

        2026-12-12 사용자 지시('브라우저는 판정하는 거를 렌더만'): 실기 중 대시보드는 카메라를 다시 받거나 YOLO·CLIP을
        돌리지 않고 실기 판정을 그린다. 조건은 `vision.json dashboard_render_live_run`(진행 단계·상태 갱신 나이).
        """
        cfg = dict(load_json_config("vision.json").get("dashboard_render_live_run") or {})
        if not cfg.get("enabled", False) or not isinstance(run_state, dict):
            return None
        if str(run_state.get("phase", "")) in ("done", "aborted", ""):
            return None
        if float(run_state.get("age_s", 1e9)) > float(cfg.get("max_state_age_s", 120.0)):
            return None
        snap_path = PACKAGE_ROOT / "experiments" / "live_vision_snapshot.pkl"
        try:
            import pickle

            data = pickle.loads(snap_path.read_bytes())
        except Exception:
            return None
        if not isinstance(data, dict) or time.time() - float(data.get("epoch", 0.0)) > float(cfg.get("max_snapshot_age_s", 600.0)):
            return None
        frame = cv2.imdecode(np.frombuffer(data["frame_jpeg"], np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        return {"epoch": data["epoch"], "backend": data.get("backend", ""), "frame": frame, "batch": data["batch"]}

    @staticmethod
    def _run_state_policy(srv: DashboardHTTPServer) -> RunStateTrustPolicy:
        policy = getattr(srv, "_run_state_policy", None)
        if policy is None:
            policy = dataclass_from_mapping(RunStateTrustPolicy, _tuning_section("run_state_trust"))
            try:
                srv._run_state_policy = policy  # type: ignore[attr-defined]
            except Exception:
                pass
        return policy

    @staticmethod
    def _arm_state_for_vision(srv: DashboardHTTPServer) -> Dict[str, Any]:
        """비전 추론용 실측 관절각과 손 교시 여부를 읽는다."""
        requested_at = time.monotonic()
        try:
            robot = fetch_robot_state(srv.robot_base_url)
        except Exception as exc:  # 상태 조회 실패가 비전 추론을 막으면 안 된다.
            return {"online": False, "arm_joints_deg": None, "arm_busy": False,
                    "hand_teaching": False, "error": str(exc),
                    "requested_at": requested_at, "arm_mask_reason": "joint_state_unavailable"}
        actual = robot.get("actual_deg")
        teaching = robot.get("hand_teaching", robot.get("torque_released") is True or robot.get("torque_state") == "off")
        joints: Optional[List[float]] = None
        if teaching:
            reason = "hand_teaching"
        elif not robot.get("online"):
            reason = "joint_state_unavailable"
        elif robot.get("dry_run"):
            reason = "joint_state_simulated"
        elif (
            isinstance(actual, list)
            and len(actual) >= 6
            and all(type(v) in (int, float) and math.isfinite(v) for v in actual[:6])
        ):
            joints = [float(v) for v in actual[:6]]
            reason = "fk_ready"
        else:
            reason = "joint_sample_missing_or_expired"
        return {"online": bool(robot.get("online")), "arm_joints_deg": joints,
                "arm_busy": bool(robot.get("busy", False)),
                "hand_teaching": teaching, "requested_at": requested_at, "arm_mask_reason": reason}

    @staticmethod
    def _apply_occlusion_map(
        srv: DashboardHTTPServer, objects: List[Dict[str, Any]], arm_state: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """비전 잠금 안에서만 마지막 비가림 프레임의 표시 지도를 갱신한다."""
        occlusion_map = getattr(srv, "_occlusion_map", None)
        joints = arm_state["arm_joints_deg"]
        if arm_state["hand_teaching"] or joints is None:
            if occlusion_map is not None:
                occlusion_map.clear()
            return [dict(o, map_frozen=False, map_frozen_reason=None) for o in objects]
        detector = srv._detector
        drift = getattr(srv, "_camera_drift", None)
        key = (detector, drift)
        if getattr(srv, "_occlusion_source", None) != key:
            get_projector = getattr(detector, "drift_projector", None)
            projector = drift.checkpoint.projector if drift is not None else get_projector() if callable(get_projector) else None
            srv._occlusion_source = key
            srv._occlusion_masker = RobotArmMasker(projector) if isinstance(projector, VirtualNadirProjector) else None
            srv._occlusion_map = occlusion_map = OcclusionMap()
            srv._occlusion_snapshot = None
        masker = getattr(srv, "_occlusion_masker", None)
        if masker is None or occlusion_map is None:
            return [dict(o, map_frozen=False, map_frozen_reason=None) for o in objects]
        with masker.projector.using_snapshot() as state:
            if srv._occlusion_snapshot is not state:
                occlusion_map.clear()
                srv._occlusion_snapshot = state
            return occlusion_map.update(objects, masker.projector, masker.fk_silhouette(joints))

    def _vision_payload(self, srv: DashboardHTTPServer, *, force: bool = False) -> Dict[str, Any]:
        run_state = self._read_live_run_state()
        live_snap = self._live_run_snapshot(run_state)
        if live_snap is not None and srv._vision_cache is not None and (
                srv._vision_cache.get("live_snapshot_epoch") == live_snap["epoch"]):
            # 실기 판정이 그대로면 다시 그릴 것이 없다(모델·카메라 호출 0회).
            cached = dict(srv._vision_cache)
            cached.update(run_state=run_state, cached=True)
            return cached
        waiters_lock = getattr(srv, "_vision_waiters_lock", None)
        if waiters_lock is not None:
            with waiters_lock:
                if srv._vision_waiters >= srv._max_vision_waiters:
                    if srv._vision_cache is not None:
                        cached = dict(srv._vision_cache)
                        cached["run_state"] = run_state
                        cached["cached"] = True
                        return cached
                    return {
                        "ok": False,
                        "live": False,
                        "cached": False,
                        "updated_at": time.strftime("%H:%M:%S"),
                        "objects": [],
                        "decision": None,
                        "run_state": run_state,
                        "reason": "vision_busy",
                    }
                srv._vision_waiters += 1

        enter_mono = time.monotonic()
        fast_only_flag = bool(getattr(srv, "vision_fast_only", True))
        try:
            with srv._vision_lock:
                now_mono = time.monotonic()
                recent_coalesced = force and srv._vision_cache is not None and (
                    srv._vision_ts >= enter_mono or (now_mono - srv._vision_ts) < 0.25
                )
                if (
                    recent_coalesced
                    or (
                        not force
                        and srv._vision_cache is not None
                        and (now_mono - srv._vision_ts) < srv.vision_ttl_s
                    )
                ):
                    cached = dict(srv._vision_cache)
                    cached["run_state"] = run_state
                    cached["cached"] = True
                    return cached

                if not srv.enable_vision:
                    return {
                        "ok": False,
                        "live": False,
                        "cached": False,
                        "updated_at": time.strftime("%H:%M:%S"),
                        "objects": [],
                        "decision": None,
                        "run_state": run_state,
                        "reason": "vision_disabled",
                    }

                try:
                    vision_mode = str(getattr(srv, "vision_mode", "task1_yolo"))
                    clip_model = str(getattr(srv, "clip_model", "siglip2"))
                    detectors_map = getattr(srv, "_detectors", None)
                    if live_snap is not None and srv._detector is not None:
                        pass  # 실기 중: 기존 검출기는 화면 투영(보정)에만 쓴다. 새 모델 로드·추론 없음.
                    elif isinstance(detectors_map, dict):
                        target_backend = (
                            "yolo_clip"
                            if vision_mode == "task2_yolo_clip"
                            else DetectorFactory.resolve_backend(getattr(srv, "proposal_backend", None))
                        )
                        det_key = f"{target_backend}:{clip_model}" if target_backend == "yolo_clip" else target_backend
                        if det_key not in detectors_map:
                            latent_mode = resolve_latent_mode()
                            eff_latent_mode = (
                                "assist"
                                if (target_backend in ("open_world", "hybrid", "yolo_clip") and latent_mode == "shadow")
                                else latent_mode
                            )
                            latent_clf = getattr(srv, "_latent_clf", None)
                            if latent_clf is None and eff_latent_mode != "off":
                                latent_clf = build_latent_classifier(mode=eff_latent_mode)
                                if latent_clf is not None:
                                    latent_clf.warmup()
                                srv._latent_clf = latent_clf
                            # 실기(run_real_round)와 같은 팩토리·인자: Task2는 CLIP 모델까지 같게 넘긴다(대시보드 선택 = --clip-model).
                            detectors_map[det_key] = DetectorFactory.create(
                                target_backend,
                                latent_classifier=latent_clf,
                                latent_mode=eff_latent_mode,
                                fast_only=fast_only_flag,
                                clip_model=clip_model if target_backend == "yolo_clip" else None,
                            )
                        srv._detector = detectors_map[det_key]
                    elif srv._detector is None:
                        # 호환 폴백: 실기와 같은 팩토리·설정(configs/vision.json)으로 통합 검출기 생성
                        latent_mode = resolve_latent_mode()
                        backend_name = DetectorFactory.resolve_backend(getattr(srv, "proposal_backend", None))
                        eff_latent_mode = (
                            "assist"
                            if (backend_name in ("open_world", "hybrid", "yolo_clip") and latent_mode == "shadow")
                            else latent_mode
                        )
                        latent_clf = build_latent_classifier(mode=eff_latent_mode)
                        if latent_clf is not None:
                            latent_clf.warmup()
                        srv._detector = DetectorFactory.create(
                            backend_name,
                            latent_classifier=latent_clf,
                            latent_mode=eff_latent_mode,
                            fast_only=fast_only_flag,
                        )
                    arm_state = self._arm_state_for_vision(srv)
                    # 원인 A 차단: 활성 단계 + 신선한 실행 상태에서만 occupied_sheets를 신뢰한다(끝난 판·산포 중·오래된 상태 무시).
                    policy = self._run_state_policy(srv)
                    occ_trusted, occ_reason = policy.trust_reason(run_state)
                    occ_sheets = policy.occupied_sheets(run_state) if occ_trusted else None
                    frame = (live_snap["frame"] if live_snap is not None
                             else srv._detector.grab_frame(srv.cam_base_url, timeout_s=2.5))
                    if arm_state["arm_joints_deg"] is not None and not joint_sample_matches_frame(
                        arm_state["requested_at"], time.monotonic(),
                    ):
                        arm_state.update(arm_joints_deg=None, arm_mask_reason="joint_frame_window_expired")
                    drift_status = getattr(srv, "_drift_last_status", None)
                    drift = getattr(srv, "_camera_drift", None)
                    if (drift is not None and drift.detector is not srv._detector):
                        drift = srv._camera_drift = None
                        drift_status = None
                    if (drift is None and callable(getattr(srv._detector, "drift_projector", None))
                            and load_json_config("camera_drift.json")["mode"] != "off"):
                        # HTTP 요청은 팔 소유권이 없으므로 검증 후보만 계산하고 파일은 라운드 소유자만 교체한다.
                        drift = srv._camera_drift = DetectorDriftSession(srv._detector, srv.cam_base_url, mode="shadow")
                    if drift is not None and live_snap is None:
                        drift_now = time.monotonic()
                        drift_interval = float(getattr(srv, "_drift_interval_s", 30.0))
                        drift_last_ts = float(getattr(srv, "_drift_last_ts", 0.0))
                        if drift_status is None or (drift_now - drift_last_ts) >= drift_interval:
                            def _read_drift_arm():
                                state = self._arm_state_for_vision(srv)
                                return state["arm_joints_deg"], state["arm_busy"] or not state["online"]

                            observe_flag = (not occ_trusted and arm_state["online"] and not arm_state["arm_busy"]
                                            and not arm_state["hand_teaching"])
                            drift_res = drift.run(_read_drift_arm, observe=observe_flag, first_frame=frame)
                            drift_status = asdict(drift_res)
                            try:
                                srv._drift_last_status = drift_status
                                srv._drift_last_ts = drift_now
                            except Exception:
                                pass
                    t_det0 = time.perf_counter()
                    if live_snap is not None:
                        batch = live_snap["batch"]  # 실기가 판정한 그대로(재질·자세·Task1 이름 규칙 포함)
                    elif isinstance(srv._detector, SceneDetector):
                        det_kwargs: Dict[str, Any] = dict(occupied_sheets=occ_sheets, fast_only=fast_only_flag)
                        if getattr(srv._detector, "supports_arm_mask", False):
                            det_kwargs["arm_joints_deg"] = arm_state["arm_joints_deg"]
                            det_kwargs["arm_busy"] = arm_state["arm_busy"]
                        batch = srv._detector.detect(frame, **det_kwargs)
                    else:
                        batch = srv._detector.detect_frame(frame)
                    detect_ms = round((time.perf_counter() - t_det0) * 1000.0, 1)
                    bins = load_sheets_5cm().get("bins", {})
                    orch_settings = load_orchestrator_settings("conservative")
                    orch_materials = orch_settings.materials
                    open_gap_cm = round(float(finger_gap_cm(40.0)), 2)
                    start_q = list(orch_settings.park_pose_deg)

                    # Task 2(yolo_clip)일 때 other 또는 latent 이견 강등 물체에 순수 CLIP 판정기 실행
                    clip_judge = None
                    clip_total_ms = 0.0
                    demoted_ids = set(getattr(batch, "latent_demoted_ids", ()) or ())
                    detector_final = bool((load_json_config("vision.json").get("yolo_clip_detector_judgment_final") or {})
                                          .get("enabled", False))
                    # 실기와 같게: Test2는 검출기 안 CLIP 판정 1회가 최종이면 대시보드도 두 번째 CLIP을 돌리지 않는다.
                    if vision_mode == "task2_yolo_clip" and live_snap is None and not detector_final:
                        judges_map = getattr(srv, "_clip_judges", None)
                        if isinstance(judges_map, dict):
                            if clip_model not in judges_map:
                                judges_map[clip_model] = build_siglip2_material_judge(PACKAGE_ROOT / "models", model=clip_model)
                            clip_judge = judges_map[clip_model]

                    resolved_preview_objs: List[DetectedObject] = []
                    pre_items: List[Dict[str, Any]] = []
                    for obj in batch.objects:
                        clip_info: Optional[Dict[str, Any]] = None
                        eff_obj = obj
                        if clip_judge is not None and (obj.material == "other" or obj.track_id in demoted_ids):
                            crop_bgr = (getattr(batch, "crops_bgr", {}) or {}).get(obj.track_id)
                            if crop_bgr is not None:
                                try:
                                    c_res, c_score = clip_judge.classify_with_score(crop_bgr)
                                    clip_total_ms += float(c_res.latency_ms)
                                    clip_info = {
                                        "model": clip_model,
                                        "label": c_res.label,
                                        "raw_response": c_res.raw_response,
                                        "lse_score": round(float(c_score.lse_score), 4) if c_score is not None else None,
                                        "material_margin": round(float(c_score.material_margin), 4) if c_score is not None else None,
                                        "top_id_bucket": c_score.top_id_bucket if c_score is not None else None,
                                        "top_ood_bucket": c_score.top_ood_bucket if c_score is not None else None,
                                        "latency_ms": round(float(c_res.latency_ms), 1),
                                        "reason": c_res.reason,
                                    }
                                    if c_res.label in ("paper", "vinyl", "plastic") and c_res.label != obj.material:
                                        if not (obj.material == "plastic" and c_res.label in ("paper", "vinyl")):
                                            eff_obj = DashboardVisionProjector.relabel_detected_object(obj, c_res.label)
                                    elif c_res.label == "other":
                                        eff_obj = DetectedObject(
                                            track_id=obj.track_id,
                                            material="other",
                                            confidence=obj.confidence,
                                            x_cm=obj.x_cm,
                                            y_cm=obj.y_cm,
                                            width_cm=obj.width_cm,
                                            length_cm=obj.length_cm,
                                            height_cm=obj.height_cm,
                                            source="local_vlm",
                                            posture=obj.posture,
                                            grasp_yaw_deg=obj.grasp_yaw_deg,
                                            known_object=getattr(obj, "known_object", ""),
                                        )
                                except Exception as clip_exc:
                                    clip_info = {"model": clip_model, "error": str(clip_exc)}
                        resolved_preview_objs.append(eff_obj)
                        obj = eff_obj
                        box = batch.boxes_px.get(obj.track_id)
                        box_list = [int(v) for v in box] if box is not None else []
                        # Task2(yolo_clip) 재맞춤 물체는 마스크가 numpy 배열로 온다 → 목록으로 통일(배열 진리값 오류 방지).
                        raw_poly = batch.masks_px.get(obj.track_id)
                        poly_px = [] if raw_poly is None else [[float(p[0]), float(p[1])] for p in raw_poly]
                        footprint_cm = batch.footprints_cm.get(obj.track_id, [])
                        grasp_axis_px = batch.grasp_axes_px.get(obj.track_id, [])
                        obj_overlaps = batch.overlaps.get(obj.track_id, [])
                        if poly_px:
                            center_px = [
                                round(sum(p[0] for p in poly_px) / len(poly_px), 1),
                                round(sum(p[1] for p in poly_px) / len(poly_px), 1),
                            ]
                        elif len(box_list) == 4:
                            center_px = [
                                round((box_list[0] + box_list[2]) / 2.0, 1),
                                round((box_list[1] + box_list[3]) / 2.0, 1),
                            ]
                        else:
                            center_px = []

                        sheet_info = bins.get(obj.material)
                        sheet_center = (
                            [round(float(sheet_info["center_cm"][0]), 2), round(float(sheet_info["center_cm"][1]), 2)]
                            if sheet_info
                            else None
                        )
                        dist_sheet = (
                            round(math.hypot(obj.x_cm - sheet_center[0], obj.y_cm - sheet_center[1]), 2)
                            if sheet_center is not None
                            else None
                        )

                        occupied_mat: Optional[str] = None
                        for mat_k, s_info in bins.items():
                            bx, by = float(s_info["center_cm"][0]), float(s_info["center_cm"][1])
                            sw, sh = [float(v) for v in (s_info.get("size_cm") or [5.0, 5.0])]
                            if abs(obj.x_cm - bx) <= sw * 0.5 + 1.0 and abs(obj.y_cm - by) <= sh * 0.5 + 1.0:
                                occupied_mat = mat_k
                                break

                        on_target_sheet = occupied_mat == obj.material
                        on_wrong_sheet = occupied_mat if (occupied_mat is not None and occupied_mat != obj.material) else None
                        cup_obs = batch.cup_observations.get(obj.track_id)
                        rim_hint = (getattr(batch, "rim_hints_cm", None) or {}).get(obj.track_id)
                        spec = select_grasp_strategy(
                            obj,
                            open_gap_cm=open_gap_cm,
                            material_cfg=orch_materials.get(obj.material),
                            profile="conservative",
                            footprint_cm=footprint_cm,
                            allow_rim_pinch=True,
                            cup_obs=cup_obs,
                        )
                        pre_items.append(
                            {
                                "obj": obj,
                                "clip_info": clip_info,
                                "box_list": box_list,
                                "poly_px": poly_px,
                                "footprint_cm": footprint_cm,
                                "grasp_axis_px": grasp_axis_px,
                                "obj_overlaps": obj_overlaps,
                                "center_px": center_px,
                                "sheet_center": sheet_center,
                                "dist_sheet": dist_sheet,
                                "on_target_sheet": on_target_sheet,
                                "on_wrong_sheet": on_wrong_sheet,
                                "cup_obs": cup_obs,
                                "rim_hint": rim_hint,
                                "spec": spec,
                            }
                        )

                    ordered_objs = _select_candidates(
                        resolved_preview_objs,
                        orch_settings,
                        footprint_fn=lambda o: batch.footprints_cm.get(o.track_id),
                    )
                    ordered_ids = {o.track_id: idx for idx, o in enumerate(ordered_objs)}
                    ik_worker: Optional[BackgroundIKWorker] = getattr(srv, "_ik_worker", None)
                    # 백그라운드 워커가 없는 서버(시험용 가짜 서버 등)는 같은 계획기로 동기 계산한다(미리보기 None 방지).
                    sync_ik: Optional[BackgroundIKWorker] = (
                        BackgroundIKWorker(auto_start=False) if ik_worker is None else None
                    )
                    if ik_worker is not None and live_snap is None:  # 실기 중엔 계획도 실기 것(active_plan)만 보인다.
                        pre_by_tid = {it["obj"].track_id: it for it in pre_items}
                        ordered_items = [pre_by_tid[o.track_id] for o in ordered_objs if o.track_id in pre_by_tid]
                        for it in pre_items:
                            if it["obj"].track_id not in ordered_ids:
                                ordered_items.append(it)
                        ik_worker.submit(ordered_items, resolved_preview_objs, start_q, orch_settings)

                    objects_out: List[Dict[str, Any]] = []
                    for item in pre_items:
                        obj = item["obj"]
                        clip_info = item["clip_info"]
                        box_list = item["box_list"]
                        poly_px = item["poly_px"]
                        footprint_cm = item["footprint_cm"]
                        grasp_axis_px = item["grasp_axis_px"]
                        obj_overlaps = item["obj_overlaps"]
                        center_px = item["center_px"]
                        sheet_center = item["sheet_center"]
                        dist_sheet = item["dist_sheet"]
                        on_target_sheet = item["on_target_sheet"]
                        on_wrong_sheet = item["on_wrong_sheet"]
                        cup_obs = item["cup_obs"]
                        spec = item["spec"]

                        width_ok = spec is not None
                        grasp_primitive = spec.grasp_primitive if spec is not None else "too_wide"
                        gx, gy = spec.target_xy_cm if spec is not None else (obj.x_cm, obj.y_cm)
                        rec_j5 = spec.recommended_j5_deg if spec is not None else float(orch_settings.default_j5_deg)
                        proj_z = float(spec.pad_z_cm) if spec is not None else round(float(obj.height_cm) * 0.5, 2)

                        ik_preview_obj: Optional[Dict[str, Any]] = None
                        ik_ok = False
                        ik_reason: Optional[str] = None
                        ik_mode: Optional[str] = None
                        shoulder_load: Optional[float] = None
                        pick_z_cm = round(float(spec.pad_z_cm), 2) if spec is not None else round(max(1.2, float(obj.height_cm) * 0.42), 2)

                        ik_cache_jaw_pts: Optional[List[List[float]]] = None
                        if not width_ok:
                            ik_reason = f"폭 {obj.width_cm:.1f}cm > 열린 집게 {open_gap_cm:.1f}cm"
                        elif obj.material in orch_settings.materials:
                            cached_ik = (
                                ik_worker.lookup(obj, cup_obs)
                                if ik_worker is not None
                                else sync_ik.solve_now(item, resolved_preview_objs, start_q, orch_settings)
                                if sync_ik is not None
                                else None
                            )
                            if cached_ik is not None:
                                grasp_primitive = cached_ik["grasp_primitive"]
                                gx, gy = cached_ik["gx"], cached_ik["gy"]
                                rec_j5 = cached_ik["rec_j5"]
                                pick_z_cm = cached_ik["pick_z_cm"]
                                proj_z = cached_ik["proj_z"]
                                ik_ok = cached_ik["ik_ok"]
                                ik_mode = cached_ik["ik_mode"]
                                shoulder_load = cached_ik["shoulder_load"]
                                ik_reason = cached_ik["ik_reason"]
                                ik_preview_obj = cached_ik["ik_preview"]
                                ik_cache_jaw_pts = cached_ik.get("jaw_pts_cm")
                            elif live_snap is not None:
                                ik_ok = False
                                ik_mode = "live_run"
                                ik_reason = "실기가 계획함(대시보드 계산 안 함, 실행 중 계획은 노란 확정 경로)"
                                ik_preview_obj = None
                            else:
                                ik_ok = False
                                ik_mode = "fast_preview"
                                ik_reason = "IK 백그라운드 계산 중"
                                ik_preview_obj = None

                        confirmed = ActivePlanOverlay.match(run_state, obj)
                        if confirmed is not None:
                            # 실행 중 확정 계획(라운드가 실제로 보낸 파지)을 미리보기 대신 보인다(D5).
                            grasp_primitive = str(confirmed["strategy"])
                            gx, gy = (float(v) for v in confirmed["grasp_xy_cm"])
                            rec_j5 = float(confirmed["j5_real_deg"])
                            pick_z_cm = float(confirmed["grasp_pad_z_cm"])
                            proj_z = pick_z_cm
                            ik_cache_jaw_pts = None
                        grasp_pt_px = srv._detector.robot_to_pixel_3d(
                            np.array([[float(gx), float(gy), proj_z]], dtype=float)
                        )[0]
                        grasp_px = [round(float(grasp_pt_px[0]), 1), round(float(grasp_pt_px[1]), 1)]
                        eff_yaw_deg = DashboardVisionProjector.jaw_yaw_deg(gx, gy, rec_j5)
                        jaw_pts_cm = (
                            np.asarray(ik_cache_jaw_pts, dtype=float)
                            if ik_cache_jaw_pts is not None
                            else DashboardVisionProjector.jaw_axis_world_cm(
                                None,
                                (gx, gy, eff_yaw_deg, proj_z),
                                open_deg=orch_settings.open_deg,
                                half_span_cm=JAW_HALF_SPAN_PREVIEW_CM,
                            )
                        )
                        jaw_axis_px = DashboardVisionProjector.project_jaw_axis_px(srv._detector, jaw_pts_cm)

                        min_clearance = min((float(x["clearance_cm"]) for x in obj_overlaps), default=None)
                        eff_posture = cup_obs.posture if (cup_obs is not None and cup_obs.is_cup_like) else obj.posture
                        latent_res = getattr(batch, "latent_results", {}).get(obj.track_id)
                        latent_out = (
                            {
                                "material": latent_res.material,
                                "posture": latent_res.posture,
                                "energy_target": latent_res.energy_target,
                                "knn_sim": latent_res.knn_sim,
                                "is_ood": latent_res.is_ood,
                                "is_bg_fp": latent_res.is_bg_fp,
                                "ood_reason": latent_res.ood_reason,
                                "latency_ms": latent_res.latency_ms,
                            }
                            if latent_res is not None
                            else None
                        )
                        known_obj = str(getattr(obj, "known_object", "") or "")
                        objects_out.append(
                            {
                                "track_id": obj.track_id,
                                "material": obj.material,
                                "known_object": known_obj,
                                "known_object_ko": KNOWN_OBJECT_KO.get(known_obj, ""),
                                "posture": eff_posture,
                                "object_yaw_deg": obj.grasp_yaw_deg,
                                "grasp_yaw_deg": eff_yaw_deg,
                                "grasp_primitive": grasp_primitive,
                                "grasp_xy_cm": [round(float(gx), 2), round(float(gy), 2)],
                                "grasp_px": grasp_px,
                                "jaw_axis_px": jaw_axis_px,
                                "recommended_j5_deg": round(float(rec_j5), 1),
                                "strategy_reason": spec.reason if spec is not None else None,
                                "confidence": round(float(obj.confidence), 4),
                                "x_cm": obj.x_cm,
                                "y_cm": obj.y_cm,
                                "pick_z_cm": pick_z_cm,
                                "width_cm": obj.width_cm,
                                "length_cm": obj.length_cm,
                                "height_cm": obj.height_cm,
                                "width_ok": width_ok,
                                "source": obj.source,
                                "box_px": box_list,
                                "mask_px": poly_px,
                                "arm_mask_subtracted": obj.track_id in getattr(batch, "arm_occluded_ids", ()),
                                "footprint_cm": footprint_cm,
                                "grasp_axis_px": grasp_axis_px,
                                "center_px": center_px,
                                "overlaps": obj_overlaps,
                                "min_clearance_cm": min_clearance,
                                "sheet_center_cm": sheet_center,
                                "dist_to_sheet_cm": dist_sheet,
                                "on_target_sheet": on_target_sheet,
                                "on_wrong_sheet": on_wrong_sheet,
                                "ik_ok": ik_ok,
                                "ik_mode": ik_mode,
                                "shoulder_load": shoulder_load,
                                "ik_reason": ik_reason,
                                "ik_preview": ik_preview_obj,
                                "latent": latent_out,
                                "clip_decision": clip_info,
                                "confirmed_plan": confirmed,
                            }
                        )

                    objects_out = self._apply_occlusion_map(srv, objects_out, arm_state)
                    # 화면 표시 전용 흔들림 억제(2026-12-11 사용자 지적). 로봇 계획 값은 그대로.
                    if getattr(srv, "_display_stabilizer", None) is None:
                        srv._display_stabilizer = DisplayStabilizer()
                    objects_out = srv._display_stabilizer.apply(objects_out)
                    frozen_count = sum(o["map_frozen"] for o in objects_out)
                    ordered_ids = {o.track_id: idx for idx, o in enumerate(ordered_objs)}

                    candidates = [
                        o
                        for o in objects_out
                        if (not o["map_frozen"]) and (o["track_id"] in ordered_ids)
                        and (not o["on_target_sheet"]) and o["material"] in ("paper", "vinyl", "plastic")
                    ]
                    decision: Optional[Dict[str, Any]] = None
                    if candidates:
                        candidates.sort(
                            key=lambda o: (
                                0 if (o["ik_ok"] or o["ik_mode"] == "fast_preview") else 1,
                                ordered_ids.get(o["track_id"], 999),
                            )
                        )
                        chosen = candidates[0]
                        note_prefix = f"[{chosen['on_wrong_sheet']} 색종이 점유] " if chosen["on_wrong_sheet"] else ""
                        prim_ko = PRIMITIVE_KO_LABELS.get(chosen["grasp_primitive"], "중앙")
                        gxy = chosen["grasp_xy_cm"]
                        decision = {
                            "next_track_id": chosen["track_id"],
                            "material": chosen["material"],
                            "posture": chosen["posture"],
                            "grasp_primitive": chosen["grasp_primitive"],
                            "recommended_j5_deg": chosen["recommended_j5_deg"],
                            "height_cm": chosen["height_cm"],
                            "confidence": chosen["confidence"],
                            "target_xy_cm": [gxy[0], gxy[1]],
                            "pick_z_cm": chosen["pick_z_cm"],
                            "sheet_center_cm": chosen["sheet_center_cm"],
                            "ik_ok": chosen["ik_ok"],
                            "ik_mode": chosen["ik_mode"],
                            "shoulder_load": chosen["shoulder_load"],
                            "reason": (
                                f"{note_prefix}#{chosen['track_id']} {chosen['material']}({chosen['posture']} h={chosen['height_cm']:.1f}cm, {chosen['confidence'] * 100:.1f}%) "
                                f"[{prim_ko} J5={chosen['recommended_j5_deg']:.0f}°] → ({gxy[0]:.1f}, {gxy[1]:.1f})cm "
                                + (
                                    f"IK {chosen['ik_mode']} 통과 (부하 {chosen['shoulder_load']})"
                                    if chosen["ik_ok"]
                                    else f"제외 ({chosen['ik_reason']})"
                                )
                            ),
                        }
                    elif objects_out:
                        decision = {
                            "next_track_id": None,
                            "material": None,
                            "ik_ok": False,
                            "reason": ("팔에 가린 물체는 다음 집기 후보에서 제외했습니다." if frozen_count else
                                       "분류 대상(paper/vinyl/plastic) 미분류 물체가 없거나 모두 해당 색종이 위에 있습니다."),
                        }
                    else:
                        decision = {
                            "next_track_id": None,
                            "material": None,
                            "ik_ok": False,
                            "reason": "작업판 위에서 검출된 물체가 없습니다.",
                        }

                    mask_capable = getattr(srv._detector, "supports_arm_mask", False)
                    backend = getattr(srv._detector, "name", "yolo")
                    mask_reason = arm_state["arm_mask_reason"]
                    if not mask_capable:
                        mask_mode, mask_reason = "off", "backend_unsupported"
                    elif backend == "yolo":
                        if mask_reason == "fk_ready":
                            mask_reason = getattr(batch, "arm_mask_reason", None) or mask_reason
                        mask_mode = "fk" if mask_reason == "fk_ready" else "off"
                    else:
                        mask_mode = "fk+visual" if arm_state["arm_joints_deg"] is not None else "visual"

                    payload: Dict[str, Any] = {
                        "ok": True,
                        "live": True,
                        "cached": False,
                        # render_source: live_run = 실기 판정을 그대로 그림(대시보드 추론 0회), dashboard = 대시보드 자체 판정(실기 아님).
                        "render_source": "live_run" if live_snap is not None else "dashboard",
                        "live_snapshot_epoch": live_snap["epoch"] if live_snap is not None else None,
                        "live_backend": live_snap["backend"] if live_snap is not None else None,
                        "updated_at": time.strftime("%H:%M:%S"),
                        "count": len(objects_out),
                        "vision_mode": vision_mode,
                        "proposal_backend": backend,
                        "clip_model": clip_model,
                        "detect_ms": detect_ms,
                        "clip_ms": round(clip_total_ms, 1),
                        "vision_fast_only": fast_only_flag,
                        "latent_enabled": bool(
                            getattr(srv._detector, "latent_classifier", None) is not None
                            or getattr(getattr(srv._detector, "detector", None), "latent_classifier", None) is not None
                        ),
                        "latent_notes": list(getattr(batch, "latent_notes", ()) or ()),
                        "sheet_filter_notes": list(getattr(batch, "sheet_filter_notes", ()) or ()),
                        "objects": objects_out,
                        "decision": decision,
                        "run_state": run_state,
                        "arm_busy": bool(arm_state["arm_busy"]),
                        "hand_teaching": arm_state["hand_teaching"],
                        "map_frozen": bool(frozen_count),
                        "map_frozen_count": frozen_count,
                        "camera_drift": drift_status,
                        "arm_mask_mode": mask_mode,
                        "arm_mask_reason": mask_reason,
                        "occupied_sheets_used": sorted(occ_sheets) if occ_sheets else [],
                        "occupied_sheets_trust": occ_reason,
                    }
                    srv._vision_cache = dict(payload)
                    srv._vision_ts = time.monotonic()
                    return payload
                except Exception as exc:
                    import traceback

                    traceback.print_exc()  # 대시보드 로그에 원인 위치를 남긴다(응답에는 메시지만).
                    return {
                        "ok": False,
                        "live": False,
                        "cached": False,
                        "updated_at": time.strftime("%H:%M:%S"),
                        "count": 0,
                        "objects": [],
                        "decision": None,
                        "run_state": run_state,
                        "reason": str(exc),
                    }
        finally:
            if waiters_lock is not None:
                with waiters_lock:
                    srv._vision_waiters = max(0, srv._vision_waiters - 1)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        srv: DashboardHTTPServer = self.server  # type: ignore[assignment]

        if path == "/" or path == "/index.html":
            self._send_file(STATIC_DIR, "index.html")
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path.startswith("/static/"):
            self._send_file(STATIC_DIR, path[len("/static/") :])
            return
        if path.startswith("/assets/body/"):
            fname = path[len("/assets/body/") :]
            if not _BODY_RE.match(fname):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._send_file(BODY_DIR, fname, content_type="text/plain; charset=utf-8", cache="public, max-age=3600")
            return
        if path.startswith("/assets/gripper/"):
            fname = path[len("/assets/gripper/") :]
            if not _GRIPPER_RE.match(fname):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._send_file(GRIPPER_DIR, fname, content_type="application/octet-stream", cache="public, max-age=3600")
            return
        if path == "/api/twin/scene":
            self._send_json(build_scene_config())
            return
        if path == "/api/twin/pose":
            self._send_json(self._current_pose_payload(srv))
            return
        if path == "/api/twin/vision_mode":
            self._send_json(
                {
                    "ok": True,
                    "vision_mode": getattr(srv, "vision_mode", "task1_yolo"),
                    "proposal_backend": (
                        "yolo_clip"
                        if getattr(srv, "vision_mode", "task1_yolo") == "task2_yolo_clip"
                        else DetectorFactory.resolve_backend(getattr(srv, "proposal_backend", None))
                    ),
                    "clip_model": getattr(srv, "clip_model", "siglip2"),
                    "available_modes": list(VISION_MODES),
                    "available_clip_models": list(CLIP_MODELS),
                }
            )
            return
        if path == "/api/twin/vision":
            qs = parse_qs(parsed.query)
            force = qs.get("force", ["0"])[0] in ("1", "true", "yes")
            self._send_json(self._vision_payload(srv, force=force))
            return
        if path == "/api/twin/preview":
            qs = parse_qs(parsed.query)
            try:
                x = float(qs.get("x", ["0"])[0])
                y = float(qs.get("y", ["18"])[0])
                z = float(qs.get("z", ["5"])[0])
                j5 = float(qs.get("j5", ["90"])[0])
                j6 = float(qs.get("j6", ["40"])[0])
            except (TypeError, ValueError):
                self._send_json({"path_ok": False, "reason": "좌표 파라미터가 올바르지 않습니다."}, status=400)
                return
            profile = qs.get("profile", ["extended_verified"])[0]
            mode = qs.get("mode", ["auto"])[0]
            pose_now = self._current_pose_payload(srv)
            cur_q: List[float] = pose_now["geometry"]["servo_deg"]
            self._send_json(
                compute_ik_preview(
                    x,
                    y,
                    z,
                    profile=profile,
                    mode=mode,
                    j5_deg=j5,
                    j6_deg=j6,
                    current_servo_deg=cur_q,
                )
            )
            return
        if path == "/api/calib/overlay.jpg":
            ov_path = PACKAGE_ROOT / "experiments" / "20261207_cam_recal" / "verify_overlay.jpg"
            if not ov_path.is_file():
                self._send_json({"error": "보정 오버레이 이미지가 아직 없습니다"}, status=404)
                return
            data = ov_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        if path == "/api/status":
            payload = collect_dashboard_status(
                cam_base_url=srv.cam_base_url,
                robot_base_url=srv.robot_base_url,
                port=srv.listen_port,
            )
            payload["pick"] = pick_status()  # '이 물체 집기' 실행 여부(화면 버튼 비활성화·정지 버튼용)
            self._send_json(payload)
            return
        if path.startswith("/api/experiment/"):
            name = path[len("/api/experiment/") :].strip("/")
            md = read_experiment_markdown(name)
            if md is None:
                self._send_json({"error": "실험 보고서를 찾을 수 없습니다"}, status=404)
                return
            self._send_json({"name": name, "markdown": md})
            return
        if path.startswith("/api/cam/"):
            parts = path[len("/api/cam/") :].split("/")
            if len(parts) == 2 and parts[0] in ALLOWED_CAMERAS:
                cam_name, action = parts
                if action == "frame.jpg":
                    try:
                        jpg, meta = fetch_frame_jpeg(srv.cam_base_url, cam_name)
                    except Exception as exc:
                        self._send_json({"error": f"카메라 프레임 오류: {exc}"}, status=502)
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    for k, v in meta.items():
                        if v:
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return
                if action == "stream.mjpg":
                    try:
                        ctype, chunks = stream_mjpeg(srv.cam_base_url, cam_name)
                    except Exception as exc:
                        self._send_json({"error": f"카메라 스트림 오류: {exc}"}, status=502)
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        for chunk in chunks:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return
        self.send_error(HTTPStatus.NOT_FOUND)

    def _robot_post(self, srv: DashboardHTTPServer, path: str) -> None:
        """손 교시 제어 POST(힘 빼기/넣기·이동 재개·정답 자세 저장). 규칙은 robot_control 모듈 docstring."""
        blocked = request_block_reason(
            self.client_address[0], self.headers, load_pose_label_config()["robot_control"], int(srv.server_address[1])
        )
        if blocked:
            self.close_connection = True  # 본문을 읽지 않고 끝내므로 연결을 재사용하지 않는다
            self._send_json({"ok": False, "reason": blocked[1]}, status=blocked[0])
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = -1
        if not 0 < length <= 8192:
            self.close_connection = True
            self._send_json({"ok": False, "reason": "요청 본문 크기가 올바르지 않습니다."}, status=400)
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json({"ok": False, "reason": "JSON 파싱 실패"}, status=400)
            return
        if not isinstance(body, dict):
            self._send_json({"ok": False, "reason": "JSON 객체가 필요합니다."}, status=400)
            return
        cache = srv._vision_cache
        status, payload = robot_dispatch(
            path,
            body,
            robot_base_url=srv.robot_base_url,
            cam_base_url=srv.cam_base_url,
            run_state=self._read_live_run_state(),
            vision_cache=cache,
            vision_age_s=(time.monotonic() - srv._vision_ts) if cache is not None else None,
            label_root=srv.pose_label_root,
        )
        if path == "/api/robot/torque":
            with srv._vision_lock:
                srv._vision_cache = None
                if (occlusion_map := getattr(srv, "_occlusion_map", None)) is not None:
                    occlusion_map.clear()
        self._send_json(payload, status=status)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        srv: DashboardHTTPServer = self.server  # type: ignore[assignment]
        if parsed.path in ROBOT_POST_PATHS:
            self._robot_post(srv, parsed.path)
            return
        if parsed.path != "/api/twin/vision_mode":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            self._send_json({"ok": False, "error": "Content-Length 오류"}, status=400)
            return
        if length <= 0 or length > 8192:
            self._send_json({"ok": False, "error": "요청 본문 크기가 올바르지 않습니다."}, status=400)
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json({"ok": False, "error": "JSON 파싱 실패"}, status=400)
            return
        if not isinstance(body, dict):
            self._send_json({"ok": False, "error": "JSON 객체가 필요합니다."}, status=400)
            return

        new_mode = body.get("vision_mode", getattr(srv, "vision_mode", "task1_yolo"))
        new_clip = body.get("clip_model", getattr(srv, "clip_model", "siglip2"))
        if new_mode not in VISION_MODES:
            self._send_json({"ok": False, "error": f"지원하지 않는 vision_mode: {new_mode!r}"}, status=400)
            return
        if new_clip not in CLIP_MODELS:
            self._send_json({"ok": False, "error": f"지원하지 않는 clip_model: {new_clip!r}"}, status=400)
            return

        with srv._vision_lock:
            srv.vision_mode = str(new_mode)
            srv.clip_model = str(new_clip)
            srv.proposal_backend = "yolo_clip" if srv.vision_mode == "task2_yolo_clip" else "yolo"
            srv._vision_cache = None
            srv._vision_ts = 0.0
            if getattr(srv, "_ik_worker", None) is not None:
                srv._ik_worker.clear()
        self._send_json(
            {
                "ok": True,
                "vision_mode": srv.vision_mode,
                "proposal_backend": srv.proposal_backend,
                "clip_model": srv.clip_model,
            }
        )


def create_server(
    host: str = "0.0.0.0",
    port: int = 8795,
    *,
    cam_base_url: str = "http://169.254.10.10:5558",
    robot_base_url: str = "http://127.0.0.1:5560",
    enable_vision: bool = True,
    proposal_backend: Optional[str] = None,
    vision_fast_only: bool = True,
) -> DashboardHTTPServer:
    return DashboardHTTPServer(
        (host, int(port)),
        cam_base_url=cam_base_url,
        robot_base_url=robot_base_url,
        listen_port=int(port),
        enable_vision=enable_vision,
        proposal_backend=proposal_backend,
        vision_fast_only=vision_fast_only,
    )


def run_server(
    host: str = "0.0.0.0",
    port: int = 8795,
    *,
    cam_base_url: str = "http://169.254.10.10:5558",
    robot_base_url: str = "http://127.0.0.1:5560",
    proposal_backend: Optional[str] = None,
    vision_fast_only: bool = True,
) -> None:
    srv = create_server(
        host,
        port,
        cam_base_url=cam_base_url,
        robot_base_url=robot_base_url,
        proposal_backend=proposal_backend,
        vision_fast_only=vision_fast_only,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()

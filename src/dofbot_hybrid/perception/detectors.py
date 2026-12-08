"""YOLO / OpenWorld 장면 검출기 구현체 및 팩토리."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Set, Union, cast

import numpy as np

from ..config import load_json_config
from ..latent_classifier import latent_detector_kwargs
from ..live_detector import DetectionBatch, LiveRibbonDetector
from .nadir_geometry import VirtualNadirProjector
from .base import PROPOSAL_BACKENDS, ProposalBackendType, SceneDetector
from .moge_surface import close_surface_worker
from .open_world_engine import OpenWorldTabletopBackend


def _calib_dict_from(detector: LiveRibbonDetector) -> Dict[str, Any]:
    return {
        "k_mat": detector.k_mat.tolist(),
        "d_vec": detector.d_vec.tolist(),
        "r_mat": detector.r_mat.tolist(),
        "c_rob": detector.c_rob.tolist(),
        "arc_center": list(detector.arc_center),
        "arc_radius_cm": float(detector.arc_radius_cm),
    }


class YoloSceneDetector(SceneDetector):
    """기존 `LiveRibbonDetector`(YOLO26m-seg + 빈 색종이 3단 필터) 어댑터."""

    def __init__(self, detector: Optional[LiveRibbonDetector] = None) -> None:
        self.detector = detector or LiveRibbonDetector()

    def drift_projector(self) -> VirtualNadirProjector:
        return VirtualNadirProjector()

    def refresh_pose_dependents(self, payload: Dict[str, Any]) -> None:
        self.detector.reload_pose(payload)
        self.reset_history()

    @property
    def name(self) -> str:
        return "yolo"

    @property
    def decision_frames(self) -> int:
        return max(1, int(self.detector.posture_history_cfg.get("decision_frames", 1)))

    @property
    def state_judge_enabled(self) -> bool:
        return self.detector.state_judge is not None

    @property
    def calib_dict(self) -> Dict[str, Any]:
        return _calib_dict_from(self.detector)

    @property
    def latent_assist_cfg(self) -> Dict[str, Any]:
        return dict(self.detector.latent_assist_cfg)

    def pixel_to_robot_plane(self, pts_px: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        return self.detector.pixel_to_robot_plane(pts_px, z_cm=z_cm)

    def robot_to_pixel_3d(self, pts_xyz_cm: np.ndarray) -> np.ndarray:
        return self.detector.robot_to_pixel_3d(pts_xyz_cm)

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        occupied_sheets: Optional[Set[str]] = None,
        use_state_judge: bool = True,
        fast_only: Optional[bool] = None,
        arm_joints_deg: Optional[Sequence[Optional[float]]] = None,
        arm_busy: bool = False,
    ) -> DetectionBatch:
        del fast_only  # YOLO 경로는 단일 추론 경로만 사용한다.
        del arm_joints_deg, arm_busy  # YOLO 경로는 팔 마스킹 미지원(기존 동작 유지).
        return self.detector.detect_frame(
            frame_bgr,
            occupied_sheets=occupied_sheets,
            use_state_judge=use_state_judge,
        )

    def reset_history(self) -> None:
        self.detector.reset_posture_history()

    def close(self) -> None:
        from ..depth_height import close_moge2_worker

        close_moge2_worker()

    def save_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        batch: DetectionBatch,
        out_path: Union[str, Path],
    ) -> None:
        self.detector.save_debug_overlay(frame_bgr, batch, out_path)


class OpenWorldSceneDetector(SceneDetector):
    """OpenWorld(YOLOE-26m-pf + MoGe-2 + SelfCalDINO + SAM 2.1) 어댑터."""

    supports_arm_mask: bool = True

    def __init__(
        self,
        backend: Optional[OpenWorldTabletopBackend] = None,
        *,
        latent_classifier: Optional[Any] = None,
        latent_mode: str = "assist",
        fast_only: bool = False,
        helper_detector: Optional[LiveRibbonDetector] = None,
    ) -> None:
        self.backend = backend or OpenWorldTabletopBackend(
            use_yoloe=True,
            use_sam_refine=True,
            use_self_cal_anomaly=True,
        )
        self.latent_classifier = latent_classifier
        self.latent_mode = str(latent_mode or "assist")
        self.default_fast_only = bool(fast_only)
        # 보정 파라미터·디버그 오버레이만 재사용한다(YOLO 가중치는 지연 로드라 적재하지 않음).
        self.helper_detector = helper_detector or LiveRibbonDetector(latent_mode="off")

    def drift_projector(self) -> VirtualNadirProjector:
        return self.backend.projector

    def refresh_pose_dependents(self, payload: Dict[str, Any]) -> None:
        self.helper_detector.reload_pose(payload)
        self.backend.refresh_pose_dependents(payload)

    @property
    def name(self) -> str:
        return "open_world"

    @property
    def supports_internal_depth(self) -> bool:
        return not self.default_fast_only

    @property
    def decision_frames(self) -> int:
        return 1

    @property
    def calib_dict(self) -> Dict[str, Any]:
        return _calib_dict_from(self.helper_detector)

    @property
    def latent_assist_cfg(self) -> Dict[str, Any]:
        return dict(self.helper_detector.latent_assist_cfg)

    def pixel_to_robot_plane(self, pts_px: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        return self.helper_detector.pixel_to_robot_plane(pts_px, z_cm=z_cm)

    def robot_to_pixel_3d(self, pts_xyz_cm: np.ndarray) -> np.ndarray:
        return self.helper_detector.robot_to_pixel_3d(pts_xyz_cm)

    def set_deadline(self, deadline_monotonic: Optional[float]) -> None:
        self.backend.set_deadline(deadline_monotonic)

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        occupied_sheets: Optional[Set[str]] = None,
        use_state_judge: bool = True,
        fast_only: Optional[bool] = None,
        arm_joints_deg: Optional[Sequence[Optional[float]]] = None,
        arm_busy: bool = False,
    ) -> DetectionBatch:
        del use_state_judge  # OpenWorld 경로에서는 YOLOE+MoGe+SelfCalDINO로 대체되며 state_judge는 미사용.
        effective_fast = self.default_fast_only if fast_only is None else bool(fast_only)
        kwargs: Dict[str, Any] = dict(
            latent_classifier=self.latent_classifier,
            latent_mode=self.latent_mode,
            fast_only=effective_fast,
            occupied_sheets=occupied_sheets,
        )
        # 팔 인자는 주어졌을 때만 전달한다(구형 백엔드·테스트 대역의 기존 시그니처 호환).
        if arm_joints_deg is not None or arm_busy:
            kwargs["arm_joints_deg"] = arm_joints_deg
            kwargs["arm_busy"] = bool(arm_busy)
        return self.backend.detect_batch(frame_bgr, **kwargs)

    def close(self) -> None:
        close_surface_worker()

    def save_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        batch: DetectionBatch,
        out_path: Union[str, Path],
    ) -> None:
        self.helper_detector.save_debug_overlay(frame_bgr, batch, out_path)


class DetectorFactory:
    """`configs/vision.json` 및 CLI 옵션에 따라 표준 `SceneDetector`를 생성한다."""

    @staticmethod
    def resolve_backend(
        cli_backend: Optional[str] = None,
        vision_cfg: Optional[Mapping[str, Any]] = None,
    ) -> ProposalBackendType:
        cfg = vision_cfg if vision_cfg is not None else load_json_config("vision.json")
        raw = cli_backend if cli_backend is not None else cfg.get("proposal_backend", "open_world")
        val = str(raw).strip()
        if val not in PROPOSAL_BACKENDS:
            raise ValueError(f"알 수 없는 제안 백엔드: {val!r} (가능: {PROPOSAL_BACKENDS})")
        return cast(ProposalBackendType, val)

    @staticmethod
    def create(
        backend: str,
        *,
        latent_classifier: Optional[Any] = None,
        latent_mode: str = "shadow",
        state_judge: Optional[Callable[[np.ndarray, str], Optional[str]]] = None,
        fast_only: bool = False,
    ) -> SceneDetector:
        resolved = DetectorFactory.resolve_backend(backend)
        if resolved == "yolo":
            l_kwargs = latent_detector_kwargs(LiveRibbonDetector, latent_classifier, latent_mode)
            yolo_det = LiveRibbonDetector(state_judge=state_judge, **l_kwargs)
            return YoloSceneDetector(yolo_det)

        ow_backend = OpenWorldTabletopBackend(
            use_yoloe=True,
            use_sam_refine=True,
            use_self_cal_anomaly=True,
        )
        helper_det = LiveRibbonDetector(latent_mode="off")
        return OpenWorldSceneDetector(
            ow_backend,
            latent_classifier=latent_classifier,
            latent_mode=latent_mode,
            fast_only=fast_only,
            helper_detector=helper_det,
        )

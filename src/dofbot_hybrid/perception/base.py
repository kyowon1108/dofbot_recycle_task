"""통합 장면 검출기 추상 인터페이스 및 제안 백엔드 계약."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Final, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ..live_detector import DetectionBatch, LiveRibbonDetector

ProposalBackendType = Literal["open_world", "yolo", "hybrid", "yolo_clip"]
PROPOSAL_BACKENDS: Final[Tuple[str, ...]] = ("open_world", "yolo", "hybrid", "yolo_clip")


class SceneDetector(ABC):
    """탑뷰 장면에서 물체 후보와 마스크/치수/자세를 추출하는 공통 추상 인터페이스."""

    #: 로봇팔 관절각 기반 팔 마스킹(`detect(..., arm_joints_deg=..., arm_busy=...)`) 지원 여부
    supports_arm_mask: bool = False

    @property
    @abstractmethod
    def name(self) -> str:
        """백엔드 식별자 (`open_world` | `yolo` | `hybrid`)."""

    @property
    def supports_internal_depth(self) -> bool:
        """백엔드 내부에서 이미 3D 깊이 높이를 추정하는지 여부."""
        return False

    @property
    def decision_frames(self) -> int:
        """결정용 인식 시 연속 획득할 프레임 수."""
        return 1

    @property
    def state_judge_enabled(self) -> bool:
        """상태 판정기(빈 색종이 필터 보조) 활성 여부."""
        return False

    @property
    @abstractmethod
    def calib_dict(self) -> Dict[str, Any]:
        """리본 카메라 보정 행렬 및 작업 반경 설정 사전."""

    @property
    def c_rob(self) -> np.ndarray:
        """로봇 좌표계 기준 카메라 원점 3D 벡터."""
        return np.asarray(self.calib_dict["c_rob"], dtype=float)

    @property
    def latent_assist_cfg(self) -> Dict[str, Any]:
        """잠재 자세 보정 임계 설정."""
        return {}

    def pixel_to_robot_plane(self, pts_px: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        """어안 픽셀 좌표 (N, 2) -> 로봇 수평면 z=z_cm 좌표 (N, 2) cm."""
        raise NotImplementedError(f"{type(self).__name__} does not implement pixel_to_robot_plane")

    def robot_to_pixel_3d(self, pts_xyz_cm: np.ndarray) -> np.ndarray:
        """로봇 좌표 3D 포인트 (N, 3) cm -> 어안 이미지 픽셀 (N, 2)."""
        raise NotImplementedError(f"{type(self).__name__} does not implement robot_to_pixel_3d")

    @abstractmethod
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
        """단일 BGR 프레임을 분석해 `DetectionBatch` 계약을 반환한다.

        `arm_joints_deg`(서보각 6개, 도)·`arm_busy`는 로봇팔 마스킹을 지원하는 구현(`supports_arm_mask=True`)만 사용한다.
        기존 구현은 두 인자를 생략한 호출과 100% 동일하게 동작해야 한다.
        """

    def set_deadline(self, deadline_monotonic: Optional[float]) -> None:
        """판 전역 마감 시각(`time.monotonic()`)을 설정한다(미지원 백엔드는 무시)."""

    def close(self) -> None:
        """검출기가 보유한 상주 워커·리소스를 명시적으로 정리한다."""

    def reset_history(self) -> None:
        """다중 프레임 자세 이력을 초기화한다."""

    def grab_frame(self, cam_url: str, timeout_s: float = 5.0) -> np.ndarray:
        """리본 카메라에서 최신 BGR 프레임 1장을 가져온다."""
        return LiveRibbonDetector.grab_frame(cam_url, timeout_s=timeout_s)

    @abstractmethod
    def save_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        batch: DetectionBatch,
        out_path: Union[str, Path],
    ) -> None:
        """검출 결과를 시각화해 디버그 이미지로 저장한다."""

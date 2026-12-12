"""DOFBOT-Hybrid 객체지향 장면 인식 패키지 (`OpenWorld` 기본 / `YOLO` 선택)."""

from __future__ import annotations

from .arm_masker import ArmMaskConfig, ArmMaskResult, RobotArmMasker
from .base import PROPOSAL_BACKENDS, ProposalBackendType, SceneDetector
from .detectors import DetectorFactory, HybridSceneDetector, OpenWorldSceneDetector, YoloSceneDetector
from .ghost_filter import GhostFilterConfig, ProposalGhostFilter, RunStateTrustPolicy
from .nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector
from .object_splitter import LatentSplitVerifier, SplitterConfig, TouchingObjectSplitter, VinylProposalMerger
from .open_world_engine import OpenWorldTabletopBackend, Proposal, YoloV10Backend
from .yolo_clip_backend import YoloClipConfig, YoloClipSceneDetector, load_yolo_clip_config

__all__ = [
    "PROPOSAL_BACKENDS",
    "ProposalBackendType",
    "SceneDetector",
    "YoloSceneDetector",
    "OpenWorldSceneDetector",
    "HybridSceneDetector",
    "YoloClipSceneDetector",
    "YoloClipConfig",
    "load_yolo_clip_config",
    "DetectorFactory",
    "OpenWorldTabletopBackend",
    "YoloV10Backend",
    "Proposal",
    "VirtualNadirProjector",
    "NADIR_H",
    "NADIR_W",
    "RobotArmMasker",
    "ArmMaskConfig",
    "ArmMaskResult",
    "ProposalGhostFilter",
    "GhostFilterConfig",
    "RunStateTrustPolicy",
    "TouchingObjectSplitter",
    "LatentSplitVerifier",
    "VinylProposalMerger",
    "SplitterConfig",
]

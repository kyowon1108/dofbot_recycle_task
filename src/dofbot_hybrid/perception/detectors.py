"""YOLO / OpenWorld 장면 검출기 구현체 및 팩토리."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union, cast

import cv2
import numpy as np

from .geometry import RayPlaneReprojector, RimPatchGate
from ..config import PACKAGE_ROOT, load_json_config
from ..latent_classifier import latent_detector_kwargs
from ..latent_fusion import latent_dispute_reason
from ..live_detector import (
    DetectionBatch, LiveRibbonDetector, _compute_footprint_overlaps, _lying_plastic_height_cm, analyze_cup_observation,
)
from ..vision_bridge import DetectedObject
from .nadir_geometry import VirtualNadirProjector
from .base import PROPOSAL_BACKENDS, ProposalBackendType, SceneDetector
from .moge_surface import close_surface_worker
from .open_world_engine import OpenWorldTabletopBackend

_KNOWN_MATERIALS: Tuple[str, ...] = ("paper", "vinyl", "plastic")
_BATCH_ITEM_FIELDS: Tuple[str, ...] = (
    "boxes_px",
    "crops_bgr",
    "masks_px",
    "footprints_cm",
    "grasp_axes_px",
    "cup_observations",
    "grasp_center_shifts",
    "latent_results",
    "sheet_overlap_cm2",
    "rim_hints_cm",
    "raw_material_evidence",
)


@dataclass(frozen=True)
class HybridDetectionBatch(DetectionBatch):
    """현재 배치의 ID로 기록한 latent 강등 이력."""

    latent_demoted_ids: frozenset[int] = frozenset()


def _pair_overlap_ratio(
    poly_a: Optional[Sequence[Sequence[float]]],
    box_a: Optional[Tuple[int, int, int, int]],
    poly_b: Optional[Sequence[Sequence[float]]],
    box_b: Optional[Tuple[int, int, int, int]],
) -> float:
    """두 물체 마스크(또는 바운딩 박스)의 `max(IoU, 교집합/작은면적)` 겹침 비율을 반환한다."""
    pa = np.asarray(poly_a, dtype=np.float64).reshape(-1, 2) if poly_a is not None else np.empty((0, 2))
    pb = np.asarray(poly_b, dtype=np.float64).reshape(-1, 2) if poly_b is not None else np.empty((0, 2))
    if len(pa) >= 3 and len(pb) >= 3 and np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)):
        pts_all = np.vstack([pa, pb])
        x0 = int(np.floor(pts_all[:, 0].min()))
        y0 = int(np.floor(pts_all[:, 1].min()))
        x1 = int(np.ceil(pts_all[:, 0].max()))
        y1 = int(np.ceil(pts_all[:, 1].max()))
        w = x1 - x0 + 1
        h = y1 - y0 + 1
        if 1 <= w <= 2400 and 1 <= h <= 2400:
            ma = np.zeros((h, w), dtype=np.uint8)
            mb = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(ma, [np.round(pa - np.array([x0, y0])).astype(np.int32)], 1)
            cv2.fillPoly(mb, [np.round(pb - np.array([x0, y0])).astype(np.int32)], 1)
            area_a = int(ma.sum())
            area_b = int(mb.sum())
            if area_a > 0 and area_b > 0:
                inter = int(np.logical_and(ma > 0, mb > 0).sum())
                if inter <= 0:
                    return 0.0
                union = area_a + area_b - inter
                return float(max(inter / max(1, union), inter / min(area_a, area_b)))

    if box_a is None or box_b is None:
        return 0.0
    ax0, ay0, ax1, ay1 = (int(box_a[0]), int(box_a[1]), int(box_a[2]), int(box_a[3]))
    bx0, by0, bx1, by1 = (int(box_b[0]), int(box_b[1]), int(box_b[2]), int(box_b[3]))
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    ix = max(0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = area_a + area_b - inter
    return float(max(inter / max(1, union), inter / min(area_a, area_b)))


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

    supports_arm_mask: bool = True

    def __init__(self, detector: Optional[LiveRibbonDetector] = None, *, task1_router: Optional[Callable[[Any], Any]] = None) -> None:
        """`task1_router`: 검출 결과를 받아 물체별 Task1 관문을 적용하고 Task2로 다시 분류한 track_id를 돌려주는 함수
        (perception.task1_gate.route_non_task1)."""
        self.detector = detector or LiveRibbonDetector()
        self.task1_router = task1_router
        self.free_box_cfg: Dict[str, Any] = dict(load_json_config("vision.json").get("free_box_refit") or {})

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
        del fast_only, arm_busy  # 단일 추론 경로. 호출자가 해당 프레임의 관절각을 검증한다.
        batch = self.detector.detect_frame(
            frame_bgr,
            occupied_sheets=occupied_sheets,
            use_state_judge=use_state_judge,
            **({"arm_joints_deg": arm_joints_deg} if arm_joints_deg is not None else {}),
        )
        rerouted = self.task1_router(batch) if self.task1_router is not None else None
        if self.free_box_cfg.get("enabled", False):
            from .free_box_fit import refit_boxes

            refit_boxes(batch, self.pixel_to_robot_plane, self.robot_to_pixel_3d, self.free_box_cfg,
                        track_ids=list(rerouted or ()))
        return batch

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
        depth_heights: dict[int, float] | None = None,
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
        if depth_heights is None or effective_fast:
            return self.backend.detect_batch(frame_bgr, **kwargs)
        # DetectionBatch의 높이에는 규칙값도 들어간다. 실제 유효한 깊이 맵에서 잰 값만 별도로 공유한다.
        projector = self.backend.projector
        with projector.using_snapshot():
            batch, debug = self.backend._evaluate_scene(frame_bgr, **kwargs)
            height_map = debug.get("height_map_cm")
            if height_map is None or debug.get("mat_mae_cm") is None:
                return batch
            erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            for obj in batch.objects:
                poly = batch.masks_px.get(obj.track_id)
                if poly is None or len(poly) < 3:
                    continue
                nadir = projector.fisheye_pts_to_nadir(np.asarray(poly, dtype=float))
                if not np.isfinite(nadir).all():
                    continue
                mask = np.zeros(height_map.shape, dtype=np.uint8)
                cv2.fillPoly(mask, [np.rint(nadir).astype(np.int32)], 1)
                p90, _, valid = self.backend._mask_height_p90_p50(mask.astype(bool), height_map, erode)
                if valid and p90 is not None:
                    depth_heights[obj.track_id] = p90
            return batch

    def close(self) -> None:
        close_surface_worker()

    def save_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        batch: DetectionBatch,
        out_path: Union[str, Path],
    ) -> None:
        self.helper_detector.save_debug_overlay(frame_bgr, batch, out_path)


class HybridSceneDetector(SceneDetector):
    """YOLO v10(1차 정밀 검출) + OpenWorld(2차 잔여 미학습 물체·OOD 보완) 혼합 검출기."""

    supports_arm_mask: bool = True

    def __init__(
        self,
        yolo: YoloSceneDetector,
        open_world: OpenWorldSceneDetector,
        *,
        primary_conf_min: float = 0.55,
        residual_overlap_max: float = 0.30,
        vlm_conf_threshold: Optional[float] = None,
        latent_escalation: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.yolo = yolo
        self.open_world = open_world
        self.primary_conf_min = float(primary_conf_min)
        self.residual_overlap_max = float(residual_overlap_max)
        # YOLO 고신뢰여도 latent 이견(OOD·재질 불일치)이면 신뢰도를 VLM 문턱 미만으로 강등(configs/vision.json latent_vlm_escalation)
        self.vlm_conf_threshold = None if vlm_conf_threshold is None else float(vlm_conf_threshold)
        self.latent_escalation: Dict[str, Any] = dict(latent_escalation or {})

    def drift_projector(self) -> VirtualNadirProjector:
        return self.open_world.drift_projector()

    def refresh_pose_dependents(self, payload: Dict[str, Any]) -> None:
        self.yolo.refresh_pose_dependents(payload)
        self.open_world.refresh_pose_dependents(payload)

    @property
    def name(self) -> str:
        return "hybrid"

    @property
    def supports_internal_depth(self) -> bool:
        return self.open_world.supports_internal_depth

    @property
    def decision_frames(self) -> int:
        return 1

    @property
    def state_judge_enabled(self) -> bool:
        return self.yolo.state_judge_enabled

    @property
    def calib_dict(self) -> Dict[str, Any]:
        return self.yolo.calib_dict

    @property
    def latent_assist_cfg(self) -> Dict[str, Any]:
        return self.yolo.latent_assist_cfg

    def pixel_to_robot_plane(self, pts_px: np.ndarray, *, z_cm: float = 0.0) -> np.ndarray:
        return self.yolo.pixel_to_robot_plane(pts_px, z_cm=z_cm)

    def robot_to_pixel_3d(self, pts_xyz_cm: np.ndarray) -> np.ndarray:
        return self.yolo.robot_to_pixel_3d(pts_xyz_cm)

    def set_deadline(self, deadline_monotonic: Optional[float]) -> None:
        self.open_world.set_deadline(deadline_monotonic)

    def reset_history(self) -> None:
        self.yolo.reset_history()

    def close(self) -> None:
        self.open_world.close()
        self.yolo.close()

    def save_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        batch: DetectionBatch,
        out_path: Union[str, Path],
    ) -> None:
        self.yolo.save_debug_overlay(frame_bgr, batch, out_path)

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
        if arm_busy:
            return self.open_world.detect(
                frame_bgr,
                occupied_sheets=occupied_sheets,
                use_state_judge=use_state_judge,
                fast_only=fast_only,
                arm_joints_deg=arm_joints_deg,
                arm_busy=True,
            )

        yolo_batch = self.yolo.detect(
            frame_bgr,
            occupied_sheets=occupied_sheets,
            use_state_judge=use_state_judge,
            arm_joints_deg=arm_joints_deg,
        )
        kept_yolo = [
            obj
            for obj in yolo_batch.objects
            if obj.material in _KNOWN_MATERIALS and float(obj.confidence) >= self.primary_conf_min
        ]
        depth_heights: dict[int, float] = {}
        need_depth = any(o.material == "plastic" and o.posture == "standing" for o in kept_yolo)
        depth_kwargs = ({"depth_heights": depth_heights}
                        if need_depth and isinstance(self.open_world, OpenWorldSceneDetector) else {})
        ow_batch = self.open_world.detect(
            frame_bgr,
            occupied_sheets=occupied_sheets,
            use_state_judge=use_state_judge,
            fast_only=fast_only,
            arm_joints_deg=arm_joints_deg,
            arm_busy=False,
            **depth_kwargs,
        )

        # 잔여 판정(겹침)은 원래 YOLO 검출로 하고, 강등은 신뢰도만 바꾼다(물체는 YOLO 쪽에 남는다)
        escalated, esc_notes = self._escalate_latent_disputes(yolo_batch, kept_yolo)
        kept_ow = []
        matches: dict[int, list[DetectedObject]] = {}
        for ow_obj in ow_batch.objects:
            ow_tid = int(ow_obj.track_id)
            ow_poly = ow_batch.masks_px.get(ow_tid)
            ow_box = ow_batch.boxes_px.get(ow_tid)
            overlaps = [(_pair_overlap_ratio(ow_poly, ow_box, yolo_batch.masks_px.get(yo.track_id),
                                             yolo_batch.boxes_px.get(yo.track_id)), yo) for yo in kept_yolo]
            max_ov = max((ratio for ratio, _ in overlaps), default=0.0)
            if max_ov < self.residual_overlap_max:
                kept_ow.append(ow_obj)
            overlapping_yolo = [yo for ratio, yo in overlaps if ratio >= 0.30]
            if len(overlapping_yolo) == 1:
                matches.setdefault(overlapping_yolo[0].track_id, []).append(ow_obj)

        demoted_ids = frozenset(i for i, (old, new) in enumerate(zip(kept_yolo, escalated), start=1)
                                if new.confidence < old.confidence)
        merged = self._merge_batches(yolo_batch, ow_batch, escalated, kept_ow, latent_demoted_ids=demoted_ids)
        merged.latent_notes.extend(esc_notes)
        for index, obj in enumerate(escalated):
            sources = matches.get(obj.track_id, [])
            if (obj.material != "plastic" or obj.posture != "standing" or len(sources) != 1):
                continue
            (ow_obj,) = sources
            depth = depth_heights.get(ow_obj.track_id)
            if (depth is None or not 0.7 <= depth <= 5.5 or not 0.7 <= ow_obj.height_cm <= 5.5
                    or not 3.5 <= ow_obj.width_cm < float("inf") or ow_obj.posture in ("standing", "inverted")):
                continue
            old = merged.objects[index]
            corrected = replace(old, posture="lying", height_cm=max(depth, ow_obj.height_cm,
                                                                   _lying_plastic_height_cm(old.width_cm)))
            tid = corrected.track_id
            fp_used = merged.footprints_cm.get(tid)
            if RayPlaneReprojector.enabled() and fp_used:
                # 세움 평면(정립 컵 0.85·h, 그 외 0.5·h)에 투영된 발자국·중심을 누움 평면(0.5·h)으로 같은 광선 위에서 옮긴다.
                z_old = round(float(old.height_cm) * (0.85 if old.width_cm >= 5.4 else 0.5), 2)
                z_new = round(float(corrected.height_cm) * 0.5, 2)
                rp = RayPlaneReprojector()
                fp_used = [[round(float(x), 2), round(float(y), 2)] for x, y in rp.reproject(fp_used, z_old, z_new)]
                cxy = rp.reproject([(old.x_cm, old.y_cm)], z_old, z_new)[0]
                corrected = replace(corrected, x_cm=round(float(cxy[0]), 2), y_cm=round(float(cxy[1]), 2))
                merged.footprints_cm[tid] = fp_used
            merged.objects[index] = corrected
            ow_detail = (getattr(ow_batch, "depth_details", None) or {}).get(ow_obj.track_id)
            rim = ow_batch.rim_hints_cm.get(ow_obj.track_id)
            if rim is not None and (ow_detail is None or RimPatchGate.hint(ow_detail) is not None):
                merged.rim_hints_cm[tid] = rim
            else:
                merged.rim_hints_cm.pop(tid, None)
            cup = analyze_cup_observation(corrected, fp_used,
                                          crop_bgr=merged.crops_bgr.get(tid))
            if cup is None:
                merged.cup_observations.pop(tid, None)
            else:
                merged.cup_observations[tid] = cup
            merged.latent_notes.append(f"hybrid 깊이 공유 #{tid}: standing {old.height_cm:.2f}cm → "
                                       f"lying {corrected.height_cm:.2f}cm (MoGe-2 p90 {depth:.2f}cm)")
        return merged

    def _escalate_latent_disputes(
        self, yolo_batch: DetectionBatch, kept_yolo: Sequence[Any]
    ) -> Tuple[List[Any], List[str]]:
        """latent가 OOD이거나 재질이 다른 고신뢰 YOLO 물체의 신뢰도를 `vlm_conf_threshold - demote_margin`으로 낮춘다.

        선택 단계(`stage_select._resolve_materials`)가 저신뢰로 보고 VLM(Qwen3-VL-8B)에 반드시 다시 묻게 하려는 것이다.
        원래 (재질, 신뢰도)는 `raw_material_evidence`에 남긴다(이미 있으면 유지). 설정이 비었거나 문턱이 없으면 그대로.
        """
        cfg = self.latent_escalation
        if not cfg or not bool(cfg.get("enabled", False)) or self.vlm_conf_threshold is None:
            return list(kept_yolo), []
        demoted_conf = round(self.vlm_conf_threshold - float(cfg.get("demote_margin", 0.01)), 4)
        out: List[Any] = []
        notes: List[str] = []
        for obj in kept_yolo:
            if getattr(obj, "kind", "") or getattr(obj, "known_object", ""):
                out.append(obj)
                continue
            tid = int(obj.track_id)
            conf = float(obj.confidence)
            # 플라스틱은 기존 종이·비닐 문턱보다 높은 확률에서만 재질 이견으로 취급한다.
            dispute_cfg = cfg
            if obj.material == "plastic":
                allowed = cfg.get("yolo_materials")
                plastic_default = allowed is None or "plastic" in allowed
                if not bool(cfg.get("plastic_enabled", plastic_default)):
                    out.append(obj)
                    continue
                dispute_cfg = {**cfg, "yolo_materials": ("plastic",),
                               "min_latent_material_prob": max(0.70, float(cfg.get("min_latent_material_prob", 0.5)))}
            why = latent_dispute_reason(obj.material, yolo_batch.latent_results.get(tid), dispute_cfg)
            if why is None or conf < self.vlm_conf_threshold:
                out.append(obj)
                continue
            yolo_batch.raw_material_evidence.setdefault(tid, (str(obj.material), conf))
            out.append(replace(obj, confidence=demoted_conf))
            notes.append(f"latent 이견 강등 #{tid} {obj.material} {conf:.2f}→{demoted_conf:.2f}: {why} → VLM 재검증 대상")
        return out, notes

    @staticmethod
    def _merge_batches(
        yolo_batch: DetectionBatch,
        ow_batch: DetectionBatch,
        kept_yolo: Sequence[Any],
        kept_ow: Sequence[Any],
        *,
        latent_demoted_ids: frozenset[int] = frozenset(),
    ) -> HybridDetectionBatch:
        merged_objects: List[Any] = []
        merged_fields: Dict[str, Dict[int, Any]] = {name: {} for name in _BATCH_ITEM_FIELDS}
        arm_occluded_ids: set[int] = set()
        sources = [(yolo_batch, obj) for obj in kept_yolo] + [(ow_batch, obj) for obj in kept_ow]
        for new_id, (src_batch, obj) in enumerate(sources, start=1):
            old_id = int(obj.track_id)
            merged_objects.append(replace(obj, track_id=new_id))
            if old_id in src_batch.arm_occluded_ids:
                arm_occluded_ids.add(new_id)
            for field_name in _BATCH_ITEM_FIELDS:
                src_map = getattr(src_batch, field_name)
                if old_id in src_map:
                    merged_fields[field_name][new_id] = src_map[old_id]

        overlaps = _compute_footprint_overlaps(merged_fields["footprints_cm"])
        for obj in merged_objects:
            overlaps.setdefault(int(obj.track_id), [])

        latent_notes = (
            list(yolo_batch.latent_notes)
            + list(ow_batch.latent_notes)
            + [f"hybrid 융합: yolo={len(kept_yolo)}, ow_residual={len(kept_ow)}"]
        )
        sheet_filter_notes = list(yolo_batch.sheet_filter_notes) + list(ow_batch.sheet_filter_notes)
        return HybridDetectionBatch(
            objects=merged_objects,
            boxes_px=merged_fields["boxes_px"],
            crops_bgr=merged_fields["crops_bgr"],
            masks_px=merged_fields["masks_px"],
            footprints_cm=merged_fields["footprints_cm"],
            grasp_axes_px=merged_fields["grasp_axes_px"],
            overlaps=overlaps,
            cup_observations=merged_fields["cup_observations"],
            grasp_center_shifts=merged_fields["grasp_center_shifts"],
            latent_results=merged_fields["latent_results"],
            latent_notes=latent_notes,
            sheet_overlap_cm2=merged_fields["sheet_overlap_cm2"],
            sheet_filter_notes=sheet_filter_notes,
            rim_hints_cm=merged_fields["rim_hints_cm"],
            raw_material_evidence=merged_fields["raw_material_evidence"],
            arm_mask_reason=yolo_batch.arm_mask_reason,
            arm_occluded_ids=frozenset(arm_occluded_ids),
            latent_demoted_ids=latent_demoted_ids,
        )


def _build_task1_router(clip_model: Optional[str] = None) -> Optional[Callable[[Any], None]]:
    """Task1 단독 경로용 물체별 관문(configs/vision.json task1_gate.apply_in_task1). 판정기·사진첩이 없으면 None(기존 동작)."""
    vision_cfg = load_json_config("vision.json")
    gate_cfg = dict(vision_cfg.get("task1_gate") or {})
    if not (gate_cfg.get("enabled", False) and gate_cfg.get("apply_in_task1", False)):
        return None
    from .task1_gate import Task1ExemplarGate, route_non_task1
    from .yolo_clip_backend import load_yolo_clip_config

    judge_cfg = load_yolo_clip_config(vision_cfg).material_judge
    judge = _build_yolo_clip_material_judge(judge_cfg, clip_model)
    gate = Task1ExemplarGate.from_config(judge, vision_cfg)
    if gate is None:
        return None
    acc, low = float(judge_cfg.accept_confidence_min), float(judge_cfg.low_confidence)
    return lambda batch: route_non_task1(batch, gate, judge, accept_conf=acc, low_conf=low)


def _build_yolo_clip_material_judge(judge_cfg: Any, clip_model: Optional[str] = None) -> Optional[Any]:
    """yolo_clip 재질 판정용 CLIP 판정기를 만들고 회차 타이머 전에 가중치를 미리 올린다(Test2 전용).

    판정기는 첫 호출에서 지연 로드하므로 회색 더미 조각 하나로 한 번 불러 로드를 끝낸다. 생성·로드에 실패하면
    None을 돌려 검출기가 판정 단계 없이(YOLO 재질 + 잔여 other) 동작하게 한다.
    """
    import logging

    LOGGER = logging.getLogger(__name__)
    try:
        from ..siglip2_judge import SigLIP2MaterialJudge, load_siglip2_judge_config

        judge_conf = load_siglip2_judge_config(model=clip_model or judge_cfg.model)
        if not judge_conf.enabled:
            LOGGER.info("siglip2_judge.enabled=false → yolo_clip CLIP 재질 판정 단계를 끕니다.")
            return None
        judge = SigLIP2MaterialJudge(config=judge_conf)
        _res, score = judge.classify_with_score(np.full((64, 64, 3), 114, dtype=np.uint8))
        if score is None:
            LOGGER.warning("yolo_clip CLIP 재질 판정기 예열 실패(점수 없음) → 판정 단계 없이 동작합니다.")
            return None
        return judge
    except Exception as exc:
        LOGGER.warning("yolo_clip CLIP 재질 판정기 생성 실패 → 판정 단계 없이 동작합니다: %s", exc)
        return None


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
        clip_model: Optional[str] = None,
    ) -> SceneDetector:
        """`clip_model`: yolo_clip 재질 판정 모델 키(예: `--clip-model`). None이면 material_judge.model → siglip2_judge.model."""
        resolved = DetectorFactory.resolve_backend(backend)
        if resolved == "yolo":
            l_kwargs = latent_detector_kwargs(LiveRibbonDetector, latent_classifier, latent_mode)
            yolo_det = LiveRibbonDetector(state_judge=state_judge, **l_kwargs)
            return YoloSceneDetector(yolo_det, task1_router=_build_task1_router(clip_model))

        if resolved == "yolo_clip":
            from .yolo_clip_backend import YoloClipSceneDetector, load_yolo_clip_config

            single = dict(load_json_config("vision.json").get("test2_single_judge") or {})
            single_on = bool(single.get("enabled", False))
            if single_on and single.get("latent_off", True):
                # Test2 단일 판정: latent(Task1 물체 감시용 보조 분류기)는 처음 보는 물체를 거의 다 OOD로 보고 신뢰도만 깎는다.
                latent_classifier, latent_mode = None, "off"
            l_kwargs = latent_detector_kwargs(LiveRibbonDetector, latent_classifier, latent_mode)
            yolo_det = LiveRibbonDetector(state_judge=state_judge, **l_kwargs)
            yolo_scene = YoloSceneDetector(yolo_det)
            vision_cfg = load_json_config("vision.json")
            yc_cfg = load_yolo_clip_config(vision_cfg)
            judge_cfg = yc_cfg.material_judge
            judge = _build_yolo_clip_material_judge(judge_cfg, clip_model) if judge_cfg.enabled else None
            from .task1_gate import Task1ExemplarGate

            # 2026-12-12 Task2 3물체 실기 사용자 지시: "task1 규칙 task2에서 꺼". 관문을 켜면 다른 조 종이팩이 사진첩(우리 팩·초코파이)과
            # 0.82~0.92로 닮아 Task1 이름 규칙(초코파이 4.5cm 봉지·팩 규격)을 그대로 받고 CLIP 재질 판정도 건너뛰었다.
            gate_cfg = dict(vision_cfg.get("task1_gate") or {})
            task1_gate = (Task1ExemplarGate.from_config(judge, vision_cfg)
                          if bool(gate_cfg.get("use_in_test2", True)) else None)
            if task1_gate is None and not judge_cfg.task1_known_objects_enabled:
                # Task1 규격 덮어쓰기(종이팩·초코파이 색 규칙)는 Test2에서 끈다. keep 목록의 이름만 남긴다(live_detector 무수정).
                keep = set(judge_cfg.task1_known_objects_keep)
                kept_known = {k: v for k, v in dict(getattr(yolo_det, "task1_known_cfg", {}) or {}).items() if k in keep}
                yolo_det.task1_known_cfg = kept_known
            # Test2: 납작 봉지(snack_bag)로 나왔지만 형상이 맞지 않는 처음 보는 물체는 종류·이름 없이 other로 넘겨 CLIP이 재질을 정한다
            # (configs/vision.json standing_box_pouch_guard.test2_defer_to_material_judge).
            # 관문이 있으면 Task1 물체(통과)는 YOLO 종류를 그대로 믿으므로 납작 봉지 보류를 하지 않는다(Task1 단독 경로와 같게).
            yolo_det.pouch_guard_defer_to_judge = task1_gate is None
            correction_memory = None
            if single_on:
                task1_gate = None
                # 무엇인지(재질)는 CLIP 하나가 정한다: Task1 이름 규격(색 규칙)·납작 봉지 형상 관문을 끈다.
                yolo_det.task1_known_cfg = {}
                yolo_det._pouch_box_guard = None
                if single.get("yolo_posture_final", True):
                    # 자세는 YOLO 클래스가 최종: 기하 맞춤은 치수만 잰다(자세를 뒤집지 않는다).
                    yolo_det._kindpose_geometry = None
                mem_cfg = dict(vision_cfg.get("clip_correction_memory") or {})
                if judge is not None and mem_cfg.get("enabled", False):
                    from .clip_correction import ClipCorrectionMemory

                    correction_memory = ClipCorrectionMemory(
                        PACKAGE_ROOT / str(mem_cfg["dir"]), mem_cfg["labels"],
                        min_cos=float(mem_cfg["min_cos"]), min_margin=float(mem_cfg["min_margin"]),
                        embed_fn=judge.embed_crops,
                    )
            escalation = dict(vision_cfg.get("latent_vlm_escalation") or {})
            escalation.setdefault("plastic_enabled", True)
            return YoloClipSceneDetector(
                yolo_scene,
                config=yc_cfg,
                latent_classifier=latent_classifier,
                latent_mode=latent_mode,
                vlm_conf_threshold=float(vision_cfg.get("vlm_yolo_conf_threshold", 0.55)),
                latent_escalation=escalation,
                material_judge=judge,
                task1_gate=task1_gate,
                single_judge=single_on,
                correction_memory=correction_memory,
                carton_min_height_cm=float(dict(vision_cfg.get("task1_gate") or {}).get("carton_min_height_cm", 3.0)),
            )

        if resolved == "hybrid":
            l_kwargs = latent_detector_kwargs(LiveRibbonDetector, latent_classifier, latent_mode)
            yolo_det = LiveRibbonDetector(state_judge=state_judge, **l_kwargs)
            yolo_scene = YoloSceneDetector(yolo_det)
            ow_backend = OpenWorldTabletopBackend(
                use_yoloe=True,
                use_sam_refine=True,
                use_self_cal_anomaly=True,
            )
            ow_scene = OpenWorldSceneDetector(
                ow_backend,
                latent_classifier=latent_classifier,
                latent_mode=latent_mode,
                fast_only=fast_only,
                helper_detector=yolo_det,
            )
            vision_cfg = load_json_config("vision.json")
            escalation = dict(vision_cfg.get("latent_vlm_escalation") or {})
            # 실기 Hybrid 기본에서 plastic을 추가하되, 설정에서 명시적으로 끌 수 있다.
            escalation.setdefault("plastic_enabled", True)
            return HybridSceneDetector(
                yolo_scene,
                ow_scene,
                vlm_conf_threshold=float(vision_cfg.get("vlm_yolo_conf_threshold", 0.55)),
                latent_escalation=escalation,
            )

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

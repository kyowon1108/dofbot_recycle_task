"""Test2 경량 빠른 경로 장면 검출기 (`yolo_clip`: YOLO 1차 + YOLOE-26m-pf 잔여 제안, MoGe-2·SAM2·SelfCalDINO 생략).

설계 근거 (`experiments/20261210_test2_fastpath/REPORT.md`):
- 현행 `hybrid`(YOLO + Full OpenWorld[YOLOE + MoGe-2 + SAM2.1 + SelfCalDINO])는 프레임당 4.1~5.0초가 걸린다.
- 반면 `yolo` 단독은 ~0.28~0.43초로 빠르지만 Test2 처음 보는 물체(`ood11` 2/11, `novel30` 9/30)의 70~82%를 놓친다.
- `yolo_clip`은 MoGe-2·SAM2.1·SelfCalDINO를 아예 로드·실행하지 않고 YOLOE-26m-pf만 잔여 미지 물체 제안에 사용하며,
  1차 고신뢰 YOLO 물체와 겹치는 제안은 `latent` 추론 전에 사전 제거(pre-dedup)해 중복 지연을 없앤다.
- 잔여 미지 물체는 `material="other"`(또는 latent 이견 강등)로 넘겨 2단계 `siglip2_cascade` (`SigLIP2` / `OpenAI CLIP`)가
  ~19ms에 재질 확정 또는 공구 명시적 `other` 차단을 수행한다.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from ..config import load_json_config
from ..latent_fusion import latent_dispute_reason
from ..live_detector import (
    DetectionBatch,
    LiveRibbonDetector,
    _choose_grasp_center,
    _compute_footprint_overlaps,
    _rect_geometry,
    analyze_cup_observation,
    estimate_height_and_posture,
)
from ..vision_bridge import DetectedObject
from .arm_masker import ArmMaskConfig, RobotArmMasker
from .base import SceneDetector
from .detectors import HybridDetectionBatch, YoloSceneDetector, _BATCH_ITEM_FIELDS, _KNOWN_MATERIALS, _pair_overlap_ratio
from .ghost_filter import GhostFilterConfig, ProposalGhostFilter
from .nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector
from .tuning import load_open_world_tuning, section
from .yoloe_sam_backend import RawYoloeMask, YoloePromptFreeProposer

LOGGER = logging.getLogger(__name__)

_MIN_WORKSPACE_Y_CM: float = 5.5
_WORKSPACE_ARC_MARGIN_CM: float = 2.0


@dataclass(frozen=True, slots=True)
class YoloClipConfig:
    """`configs/vision.json`의 `yolo_clip_fastpath` 블록 검증 설정."""

    enabled: bool = False
    primary_conf_min: float = 0.55
    residual_overlap_max: float = 0.30
    yoloe_conf: float = 0.08
    yoloe_iou: float = 0.55
    yoloe_imgsz: int = 640
    min_area_nadir_px: int = 200
    max_area_nadir_px: int = 26000
    unocc_sheet_iou_max: float = 0.62
    dedup_iou_max: float = 0.50
    sam3_fallback_min_giant_area_px: int = 12000


def load_yolo_clip_config(vision_cfg: Optional[Mapping[str, Any]] = None) -> YoloClipConfig:
    """`configs/vision.json`에서 `yolo_clip_fastpath` 설정을 읽는다."""
    root = load_json_config("vision.json") if vision_cfg is None else vision_cfg
    raw = root.get("yolo_clip_fastpath") if isinstance(root, Mapping) else None
    if not isinstance(raw, Mapping):
        return YoloClipConfig()
    cfg = YoloClipConfig(
        enabled=bool(raw.get("enabled", False)),
        primary_conf_min=float(raw.get("primary_conf_min", 0.55)),
        residual_overlap_max=float(raw.get("residual_overlap_max", 0.30)),
        yoloe_conf=float(raw.get("yoloe_conf", 0.08)),
        yoloe_iou=float(raw.get("yoloe_iou", 0.55)),
        yoloe_imgsz=int(raw.get("yoloe_imgsz", 640)),
        min_area_nadir_px=int(raw.get("min_area_nadir_px", 200)),
        max_area_nadir_px=int(raw.get("max_area_nadir_px", 26000)),
        unocc_sheet_iou_max=float(raw.get("unocc_sheet_iou_max", 0.62)),
        dedup_iou_max=float(raw.get("dedup_iou_max", 0.50)),
        sam3_fallback_min_giant_area_px=int(raw.get("sam3_fallback_min_giant_area_px", 12000)),
    )
    if not (0.0 < cfg.yoloe_conf <= 1.0):
        raise ValueError(f"yolo_clip_fastpath.yoloe_conf 범위 오류: {cfg.yoloe_conf}")
    if not (0.0 < cfg.residual_overlap_max <= 1.0):
        raise ValueError(f"yolo_clip_fastpath.residual_overlap_max 범위 오류: {cfg.residual_overlap_max}")
    return cfg


class YoloClipSceneDetector(SceneDetector):
    """YOLO 1차 검출 + YOLOE-26m-pf 잔여 미지 물체 제안(MoGe-2·SAM2·SelfCalDINO 미사용) 경량 검출기."""

    supports_arm_mask: bool = True

    def __init__(
        self,
        yolo: YoloSceneDetector,
        *,
        config: Optional[YoloClipConfig] = None,
        projector: Optional[VirtualNadirProjector] = None,
        yoloe_proposer: Optional[Any] = None,
        latent_classifier: Optional[Any] = None,
        latent_mode: str = "assist",
        vlm_conf_threshold: Optional[float] = None,
        latent_escalation: Optional[Mapping[str, Any]] = None,
        fallback_proposer: Optional[Any] = None,
    ) -> None:
        self.yolo = yolo
        self.config = config if config is not None else load_yolo_clip_config()
        self.projector = projector or VirtualNadirProjector()
        self._yoloe_injected = yoloe_proposer is not None
        self._yoloe: Optional[Any] = yoloe_proposer
        self._yoloe_load_failed = False
        self.fallback_proposer: Optional[Any] = fallback_proposer
        self.latent_classifier = latent_classifier
        self.latent_mode = str(latent_mode or "assist")
        self.vlm_conf_threshold = None if vlm_conf_threshold is None else float(vlm_conf_threshold)
        self.latent_escalation: Dict[str, Any] = dict(latent_escalation or {})
        self._deadline_monotonic: Optional[float] = None

        tuning = load_open_world_tuning()
        self._arm_masker = RobotArmMasker(self.projector, ArmMaskConfig.from_mapping(section("arm_mask", tuning)))
        self._ghost_filter = ProposalGhostFilter(self.projector, GhostFilterConfig.from_mapping(section("ghost_filter", tuning)))

    def _get_yoloe(self) -> Optional[Any]:
        """YOLOE-26m-pf 제안기를 지연 로드한다. 실패 시 경고 후 YOLO 단독으로 무중단 동작한다."""
        if self._yoloe is not None:
            return self._yoloe
        if self._yoloe_load_failed:
            return None
        try:
            self._yoloe = YoloePromptFreeProposer(
                imgsz=self.config.yoloe_imgsz,
                conf=self.config.yoloe_conf,
                iou=self.config.yoloe_iou,
                min_area_px=self.config.min_area_nadir_px,
                max_area_px=self.config.max_area_nadir_px,
            )
            return self._yoloe
        except Exception as exc:
            self._yoloe_load_failed = True
            LOGGER.warning("yolo_clip YOLOE-26m-pf 로드 실패 → YOLO 단독으로 폴백합니다: %s", exc)
            return None

    def drift_projector(self) -> VirtualNadirProjector:
        return self.projector

    def refresh_pose_dependents(self, payload: Dict[str, Any]) -> None:
        self.yolo.refresh_pose_dependents(payload)
        self.projector.reload_pose(payload)

    @property
    def name(self) -> str:
        return "yolo_clip"

    @property
    def supports_internal_depth(self) -> bool:
        return False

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
        self._deadline_monotonic = None if deadline_monotonic is None else float(deadline_monotonic)

    def reset_history(self) -> None:
        self.yolo.reset_history()

    def close(self) -> None:
        self.yolo.close()

    def save_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        batch: DetectionBatch,
        out_path: Union[str, Path],
    ) -> None:
        self.yolo.save_debug_overlay(frame_bgr, batch, out_path)

    def _in_workspace_xy(self, x_cm: float, y_cm: float) -> bool:
        ax, ay = self.projector.arc_center
        return (
            float(y_cm) >= _MIN_WORKSPACE_Y_CM
            and float(np.hypot(float(x_cm) - float(ax), float(y_cm) - float(ay)))
            <= (float(self.projector.arc_radius_cm) + _WORKSPACE_ARC_MARGIN_CM)
        )

    def _max_unoccupied_sheet_iou_and_overlap(
        self,
        mask: np.ndarray,
        occupied_sheets: Optional[Set[str]],
    ) -> Tuple[float, float]:
        occ = set(occupied_sheets or ())
        area = max(1, int(mask.sum()))
        best_iou = 0.0
        best_ov = 0.0
        for mat, smask in self.projector.sheet_masks.items():
            if mat in occ:
                continue
            inter = int((mask & smask).sum())
            if inter <= 0:
                continue
            union = int((mask | smask).sum())
            best_iou = max(best_iou, float(inter) / float(max(1, union)))
            best_ov = max(best_ov, float(inter) / float(area))
        return best_iou, best_ov

    def _build_yolo_nadir_masks(
        self,
        yolo_batch: DetectionBatch,
        kept_yolo: Sequence[DetectedObject],
    ) -> List[Tuple[np.ndarray, Optional[Sequence[Sequence[float]]], Optional[Tuple[int, int, int, int]]]]:
        out = []
        for obj in kept_yolo:
            tid = int(obj.track_id)
            poly = yolo_batch.masks_px.get(tid)
            box = yolo_batch.boxes_px.get(tid)
            nmask = np.zeros((NADIR_H, NADIR_W), dtype=bool)
            if poly is not None and len(poly) >= 3:
                npts = self.projector.fisheye_pts_to_nadir(np.asarray(poly, dtype=float))
                if np.isfinite(npts).all():
                    buf = np.zeros((NADIR_H, NADIR_W), dtype=np.uint8)
                    cv2.fillPoly(buf, [np.rint(npts).astype(np.int32)], 1)
                    nmask = buf > 0
            out.append((nmask, poly, box))
        return out

    def _extract_residual_objects(
        self,
        frame_bgr: np.ndarray,
        yolo_batch: DetectionBatch,
        kept_yolo: Sequence[DetectedObject],
        *,
        occupied_sheets: Optional[Set[str]],
        arm_joints_deg: Optional[Sequence[Optional[float]]],
        arm_busy: bool,
    ) -> Tuple[List[DetectedObject], Dict[str, Dict[int, Any]], List[str], List[str]]:
        """YOLOE-26m-pf로 1차 YOLO가 놓친 잔여 미지 물체만 빠르게 추출한다(중복 pre-dedup)."""
        yoloe = self._get_yoloe()
        extra_fields: Dict[str, Dict[int, Any]] = {name: {} for name in _BATCH_ITEM_FIELDS}
        lat_notes: List[str] = []
        sheet_notes: List[str] = []
        if yoloe is None:
            return [], extra_fields, lat_notes, sheet_notes

        nadir_bgr = self.projector.warp_to_nadir(frame_bgr)
        try:
            arm_res = self._arm_masker.build(nadir_bgr, arm_joints_deg=arm_joints_deg, arm_busy=arm_busy)
            arm_mask = arm_res.mask
        except Exception as exc:
            LOGGER.warning("yolo_clip 팔 마스크 생략: %s", exc)
            arm_mask = np.zeros((NADIR_H, NADIR_W), dtype=bool)

        work = self.projector.work_mask.copy()
        clip_mask = work & (~arm_mask)
        try:
            raw_masks: List[RawYoloeMask]
            raw_masks, yoloe_ms = yoloe.propose(
                nadir_bgr,
                work,
                clip_mask=clip_mask,
                deadline_monotonic=self._deadline_monotonic,
            )
        except Exception as exc:
            LOGGER.warning("yolo_clip YOLOE 제안 실패 → YOLO 단독 유지: %s", exc)
            return [], extra_fields, [f"yolo_clip YOLOE 오류: {exc}"], sheet_notes

        if not raw_masks and self.fallback_proposer is None:
            return [], extra_fields, [f"yolo_clip YOLOE 0건 ({yoloe_ms:.1f}ms)"], sheet_notes

        yolo_nadir_refs = self._build_yolo_nadir_masks(yolo_batch, kept_yolo)
        raw_sorted = sorted(raw_masks, key=lambda r: float(r.confidence), reverse=True)
        accepted_nadir: List[np.ndarray] = []
        pre_candidates: List[Tuple[RawYoloeMask, np.ndarray]] = []
        cue_sources: List[str] = []

        def _accept_raw_masks(items: Sequence[RawYoloeMask], cue_name: str) -> None:
            for ry in items:
                m = ry.mask_nadir.astype(bool) & clip_mask
                area = int(m.sum())
                if area < self.config.min_area_nadir_px or area > self.config.max_area_nadir_px:
                    continue

                # 1) 빈 색종이 차단 (비점유 색종이 IoU > 0.62 또는 겹침 비율 > 0.65)
                unocc_iou, unocc_ov = self._max_unoccupied_sheet_iou_and_overlap(m, occupied_sheets)
                if unocc_iou > self.config.unocc_sheet_iou_max or unocc_ov > 0.65:
                    sheet_notes.append(f"yolo_clip 빈 색종이 제외({ry.cls_name}, iou={unocc_iou:.2f}, ov={unocc_ov:.2f})")
                    continue

                # 2) Pre-dedup: 1차 고신뢰 YOLO 물체와 겹치는 제안은 latent 추론 전에 즉시 폐기!
                overlaps_yolo = False
                for ynmask, _, _ in yolo_nadir_refs:
                    inter = int((m & ynmask).sum())
                    if inter <= 0:
                        continue
                    union = int((m | ynmask).sum())
                    ratio = max(float(inter) / float(max(1, union)), float(inter) / float(max(1, min(area, int(ynmask.sum())))))
                    if ratio >= self.config.residual_overlap_max:
                        overlaps_yolo = True
                        break
                if overlaps_yolo:
                    continue

                # 3) 내부 중복 제거
                dup = False
                for prev_m in accepted_nadir:
                    inter = int((m & prev_m).sum())
                    if inter <= 0:
                        continue
                    union = int((m | prev_m).sum())
                    small = min(area, int(prev_m.sum()))
                    if (float(inter) / float(max(1, union))) > self.config.dedup_iou_max or (float(inter) / float(max(1, small))) > 0.65:
                        dup = True
                        break
                if dup:
                    continue

                accepted_nadir.append(m)
                pre_candidates.append((ry, m))
                cue_sources.append(cue_name)

        _accept_raw_masks(raw_sorted, "yoloe_pf")

        # 3-b) 조건부 SAM 3 보강 훅: YOLOE 잔여가 없거나 거대 맞닿음 마스크가 있을 때만 선택적으로 호출
        has_giant = any(int(m.sum()) >= self.config.sam3_fallback_min_giant_area_px for _, m in pre_candidates)
        if self.fallback_proposer is not None and ((len(kept_yolo) == 0 and not pre_candidates) or not raw_masks or has_giant):
            try:
                fb_masks, fb_ms = self.fallback_proposer.propose(
                    nadir_bgr,
                    work,
                    clip_mask=clip_mask,
                    deadline_monotonic=self._deadline_monotonic,
                )
                fb_sorted = sorted(fb_masks, key=lambda r: float(r.confidence), reverse=True)
                _accept_raw_masks(fb_sorted, "sam3_fallback")
                lat_notes.append(f"yolo_clip SAM3 보강 {len(fb_masks)}건 ({fb_ms:.1f}ms)")
            except Exception as exc:
                LOGGER.warning("yolo_clip fallback_proposer 실패(무시): %s", exc)

        if not pre_candidates:
            lat_notes.append(f"yolo_clip YOLOE 잔여=0/{len(raw_masks)} ({yoloe_ms:.1f}ms)")
            return [], extra_fields, lat_notes, sheet_notes

        # 4) 고스트 필터 (G1 베이스·G2 저대비·G3 작업원 밖·G4 빈 색종이) 일괄 적용
        ghost_proxies = [
            SimpleNamespace(
                track_id=idx,
                mask_nadir=m,
                cue_source=cue_name,
                confidence=float(ry.confidence),
                valid_depth=False,
                height_p90_cm=None,
                ry=ry,
            )
            for idx, ((ry, m), cue_name) in enumerate(zip(pre_candidates, cue_sources), start=1)
        ]
        kept_proxies, gh_notes = self._ghost_filter.filter(nadir_bgr, ghost_proxies)
        sheet_notes.extend(gh_notes)

        fh, fw = frame_bgr.shape[:2]
        residual_objs: List[DetectedObject] = []
        next_tid = 1
        for proxy in kept_proxies:
            ry = proxy.ry
            m = proxy.mask_nadir
            # 5) 어안 폴리곤·크롭·로봇 좌표 변환
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            largest = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(largest) < float(self.config.min_area_nadir_px):
                continue
            nadir_poly = largest.reshape(-1, 2).astype(float)
            rob_pts = self.projector.nadir_pts_to_robot_xy(nadir_poly, z_cm=0.0)
            cx, cy, w_cm, l_cm, major_vec, _minor_vec, yaw_deg = _rect_geometry(rob_pts)
            if not self._in_workspace_xy(cx, cy):
                continue

            fish_poly = self.projector.nadir_poly_to_fisheye_px(nadir_poly)
            if len(fish_poly) < 3 or not np.isfinite(fish_poly).all():
                continue
            x1 = max(0, int(np.floor(fish_poly[:, 0].min())) - 6)
            y1 = max(0, int(np.floor(fish_poly[:, 1].min())) - 6)
            x2 = min(fw, int(np.ceil(fish_poly[:, 0].max())) + 6)
            y2 = min(fh, int(np.ceil(fish_poly[:, 1].max())) + 6)
            if (x2 - x1) < 12 or (y2 - y1) < 12:
                continue
            crop = frame_bgr[y1:y2, x1:x2].copy()
            if crop.size == 0:
                continue

            # 1차 YOLO 어안 마스크 기준 2차 정밀 겹침 재확인
            if any(
                _pair_overlap_ratio(fish_poly, (x1, y1, x2, y2), ypoly, ybox) >= self.config.residual_overlap_max
                for _, ypoly, ybox in yolo_nadir_refs
            ):
                continue

            # 6) 잔여 미지 물체에만 latent v3.1 추론(bg_fp 즉시 차단)
            lat_res = None
            if self.latent_classifier is not None and self.latent_mode != "off":
                try:
                    lat_res = self.latent_classifier.classify(crop)
                except Exception as exc:
                    LOGGER.warning("yolo_clip latent 추론 실패: %s", exc)
            if lat_res is not None and self.latent_mode == "assist" and getattr(lat_res, "is_bg_fp", False):
                sheet_notes.append(f"yolo_clip latent bg_fp 제외({ry.cls_name})")
                continue

            # 잔여 물체는 항상 material="other"로 넘겨 2단계 siglip2_cascade가 재질 확정·공구 차단하게 한다.
            # (높이·자세는 latent 보조 높이 또는 기하 추정으로 채움)
            posture, height_cm = estimate_height_and_posture("other", cx, cy, w_cm, l_cm, major_vec)
            if lat_res is not None:
                l_pos = str(getattr(lat_res, "posture", ""))
                l_h = getattr(lat_res, "height_cm", None)
                if l_pos == "flat_pouch":
                    posture = "flat_pouch"
                elif l_pos == "cup_lying":
                    posture = "lying"
                if l_h is not None and np.isfinite(float(l_h)):
                    height_cm = round(float(np.clip(float(l_h), 0.5, 16.0)), 2)

            (gx, gy), shift_cm = _choose_grasp_center("other", rob_pts, (cx, cy))
            tid = next_tid
            next_tid += 1
            obj = DetectedObject(
                track_id=tid,
                material="other",
                confidence=round(min(float(ry.confidence), 0.50), 4),
                x_cm=round(float(gx), 2),
                y_cm=round(float(gy), 2),
                width_cm=round(float(w_cm), 2),
                length_cm=round(float(l_cm), 2),
                height_cm=round(float(height_cm), 2),
                source="open_world",
                posture=posture,
                grasp_yaw_deg=round(float(yaw_deg), 1),
            )
            residual_objs.append(obj)
            extra_fields["boxes_px"][tid] = (x1, y1, x2, y2)
            extra_fields["crops_bgr"][tid] = crop
            extra_fields["masks_px"][tid] = fish_poly
            extra_fields["footprints_cm"][tid] = rob_pts
            if shift_cm is not None:
                extra_fields["grasp_center_shifts"][tid] = shift_cm
            extra_fields["raw_material_evidence"][tid] = ("other", float(ry.confidence))
            if lat_res is not None:
                extra_fields["latent_results"][tid] = lat_res
            cup = analyze_cup_observation(obj, rob_pts, crop_bgr=crop)
            if cup is not None:
                extra_fields["cup_observations"][tid] = cup

        lat_notes.append(f"yolo_clip YOLOE 잔여={len(residual_objs)}/{len(raw_masks)} ({yoloe_ms:.1f}ms)")
        return residual_objs, extra_fields, lat_notes, sheet_notes

    def _escalate_latent_disputes(
        self,
        yolo_batch: DetectionBatch,
        kept_yolo: Sequence[DetectedObject],
    ) -> Tuple[List[DetectedObject], List[str]]:
        """HybridSceneDetector와 동일한 latent 이견 강등 규칙(고신뢰 YOLO → 2단계 판정 승격)."""
        cfg = self.latent_escalation
        if not cfg or not bool(cfg.get("enabled", False)) or self.vlm_conf_threshold is None:
            return list(kept_yolo), []
        demoted_conf = round(self.vlm_conf_threshold - float(cfg.get("demote_margin", 0.01)), 4)
        out: List[DetectedObject] = []
        notes: List[str] = []
        for obj in kept_yolo:
            if getattr(obj, "known_object", ""):
                out.append(obj)
                continue
            tid = int(obj.track_id)
            conf = float(obj.confidence)
            dispute_cfg = cfg
            if obj.material == "plastic":
                allowed = cfg.get("yolo_materials")
                plastic_default = allowed is None or "plastic" in allowed
                if not bool(cfg.get("plastic_enabled", plastic_default)):
                    out.append(obj)
                    continue
                dispute_cfg = {
                    **cfg,
                    "yolo_materials": ("plastic",),
                    "min_latent_material_prob": max(0.70, float(cfg.get("min_latent_material_prob", 0.5))),
                }
            why = latent_dispute_reason(obj.material, yolo_batch.latent_results.get(tid), dispute_cfg)
            if why is None or conf < self.vlm_conf_threshold:
                out.append(obj)
                continue
            yolo_batch.raw_material_evidence.setdefault(tid, (str(obj.material), conf))
            out.append(replace(obj, confidence=demoted_conf))
            notes.append(f"latent 이견 강등 #{tid} {obj.material} {conf:.2f}→{demoted_conf:.2f}: {why} → VLM 재검증 대상")
        return out, notes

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
        del fast_only  # yolo_clip은 항상 MoGe-2/SAM2/SelfCalDINO 없는 경량 경로만 사용한다.
        yolo_batch = self.yolo.detect(
            frame_bgr,
            occupied_sheets=occupied_sheets,
            use_state_judge=use_state_judge,
        )
        kept_yolo = [
            obj
            for obj in yolo_batch.objects
            if obj.material in _KNOWN_MATERIALS and float(obj.confidence) >= self.config.primary_conf_min
        ]
        escalated, esc_notes = self._escalate_latent_disputes(yolo_batch, kept_yolo)

        residual_objs, res_fields, res_lat_notes, res_sheet_notes = self._extract_residual_objects(
            frame_bgr,
            yolo_batch,
            kept_yolo,
            occupied_sheets=occupied_sheets,
            arm_joints_deg=arm_joints_deg,
            arm_busy=arm_busy,
        )

        merged_objects: List[DetectedObject] = []
        merged_fields: Dict[str, Dict[int, Any]] = {name: {} for name in _BATCH_ITEM_FIELDS}
        demoted_ids = frozenset(
            i for i, (old, new) in enumerate(zip(kept_yolo, escalated), start=1) if new.confidence < old.confidence
        )

        next_id = 1
        for obj in escalated:
            old_id = int(obj.track_id)
            merged_objects.append(replace(obj, track_id=next_id))
            for fname in _BATCH_ITEM_FIELDS:
                src_map = getattr(yolo_batch, fname)
                if old_id in src_map:
                    merged_fields[fname][next_id] = src_map[old_id]
            next_id += 1

        for obj in residual_objs:
            old_id = int(obj.track_id)
            merged_objects.append(replace(obj, track_id=next_id))
            for fname in _BATCH_ITEM_FIELDS:
                if old_id in res_fields[fname]:
                    merged_fields[fname][next_id] = res_fields[fname][old_id]
            next_id += 1

        overlaps = _compute_footprint_overlaps(merged_fields["footprints_cm"])
        for obj in merged_objects:
            overlaps.setdefault(int(obj.track_id), [])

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
            latent_notes=(
                list(yolo_batch.latent_notes)
                + esc_notes
                + res_lat_notes
                + [f"yolo_clip 융합: yolo={len(escalated)}, yoloe_residual={len(residual_objs)}"]
            ),
            sheet_overlap_cm2=merged_fields["sheet_overlap_cm2"],
            sheet_filter_notes=list(yolo_batch.sheet_filter_notes) + res_sheet_notes,
            rim_hints_cm=merged_fields["rim_hints_cm"],
            raw_material_evidence=merged_fields["raw_material_evidence"],
            latent_demoted_ids=demoted_ids,
        )

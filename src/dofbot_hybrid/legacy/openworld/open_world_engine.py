"""DOFBOT-Native Open-World YOLO 대체 전단 엔진 (`Virtual Nadir` + `MoGe-2` + `AnomalyDINO` + `Watershed`)."""

from __future__ import annotations

import math
from contextlib import nullcontext
import time
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Set, Tuple

import cv2
import numpy as np

from dofbot_hybrid.depth_height import (
    correct_box_sidewall_geometry,
    find_rim_point_from_height_map,
    fuse_cylinder_posture_log_odds,
    fuse_height_cm,
    project_z0_xy_to_height_xy,
)
from dofbot_hybrid.grasp_strategy import analyze_cup_observation
from dofbot_hybrid.live_detector import (
    CUP_INVERTED_TOP_Z_CM,
    CUP_LYING_DEMOTE_MIN_ASYM_CM,
    CUP_MASK_CLEAN_DILATE_PX,
    CUP_RED_INVERTED_MIN_RATIO,
    CUP_RED_ON_PLASTIC_SHEET_INVERTED_MIN_RATIO,
    CUP_SYMMETRIC_UPRIGHT_MAX_ASPECT,
    CUP_SYMMETRIC_UPRIGHT_MAX_ASYM_CM,
    CUP_UPRIGHT_HEIGHT_CM,
    CUP_UPRIGHT_MIN_WIDTH_CM,
    CUP_UPRIGHT_PROJ_PLANE_RATIO,
    MIN_WORKSPACE_Y_CM,
    WORKSPACE_ARC_MARGIN_CM,
    YAKULT_MAX_WIDTH_CM,
    YAKULT_STANDING_HEIGHT_CM,
    _SHEET_STRICT_HSV_RANGES,
    DetectionBatch,
    LiveRibbonDetector,
    _analyze_footprint_taper,
    _choose_grasp_center,
    _compute_footprint_overlaps,
    _detect_red_bottom_marker,
    _lying_plastic_height_cm,
    _rect_geometry,
    _simplify_polygon_px,
    estimate_height_and_posture,
    mask_crop_with_polygon,
)
from dofbot_hybrid.vision_bridge import DetectedObject

from .anomaly_fg import (
    NominalMatReferenceBank,
    compute_anomaly_maps,
    compute_self_calibrated_anomaly_maps,
    load_dinov2_vits14_patch_extractor,
)
from ...perception.arm_masker import ArmMaskConfig, ArmMaskResult, RobotArmMasker
from ...perception.ghost_filter import GhostFilterConfig, ProposalGhostFilter
from .moge_surface import infer_nadir_surface
from ...perception.nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector
from .object_splitter import (
    LatentSplitVerifier,
    SplitterConfig,
    TouchingObjectSplitter,
    VinylProposalMerger,
    cm_per_nadir_px,
    split_touching_component,
)
from ...perception.tuning import load_open_world_tuning, section
from ...perception.yoloe_sam_backend import Sam2Refiner, YoloePromptFreeProposer


@dataclass
class Proposal:
    """전단 물체 제안 (어안 마스크 + 기하/이상 단서 메타)."""

    track_id: int
    box_xyxy: Tuple[int, int, int, int]
    mask_px: List[List[float]]
    mask_nadir: np.ndarray
    cue_source: str
    confidence: float
    raw_material: str = "other"
    height_p90_cm: Optional[float] = None
    height_p50_cm: Optional[float] = None
    mat_mae_cm: Optional[float] = None
    valid_depth: bool = False
    dino_peak: float = 0.0
    nadir_area_px: int = 0
    # 거대 마스크 외관 분할 후보(잠재 분류 검증 전). `_evaluate_scene`에서 재질이 다르면 이 조각들로 교체한다.
    split_alternatives: Optional[List["Proposal"]] = None
    # 로봇팔 마스크와 겹친 비율(원 마스크 기준, 팔 마스크 미사용 시 0.0)
    arm_overlap: float = 0.0


class ProposalBackend(Protocol):
    def propose(self, frame_bgr: np.ndarray, *, fast_only: bool = False) -> Tuple[List[Proposal], Dict[str, Any]]:
        ...


class YoloV10Backend:
    """기존 `seg26m_v10_best.pt`를 A/B 비교용 `ProposalBackend` 인터페이스로 감싸는 읽기 전용 어댑터."""

    def __init__(self, detector: Optional[LiveRibbonDetector] = None) -> None:
        self.detector = detector or LiveRibbonDetector(latent_mode="off")

    def propose(self, frame_bgr: np.ndarray, *, fast_only: bool = False) -> Tuple[List[Proposal], Dict[str, Any]]:
        t0 = time.perf_counter()
        batch = self.detector.detect_frame(frame_bgr, use_state_judge=False)
        proposals: List[Proposal] = []
        for o in batch.objects:
            box = batch.boxes_px.get(o.track_id, (0, 0, 1, 1))
            poly = batch.masks_px.get(o.track_id, [])
            proposals.append(
                Proposal(
                    track_id=o.track_id,
                    box_xyxy=box,
                    mask_px=poly,
                    mask_nadir=np.empty((0, 0), dtype=bool),
                    cue_source="yolo_v10",
                    confidence=o.confidence,
                    raw_material=o.material,
                )
            )
        return proposals, {"latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "batch": batch}


# 하위 호환: Watershed 분할은 `object_splitter.split_touching_component`로 이동했다.
_split_touching_component = split_touching_component


_MAT_KEYS: Tuple[str, ...] = ("paper", "vinyl", "plastic", "other")


def _calibrate_id_mat_conf(
    probs_mat: Mapping[str, float],
    mat: str,
    fallback: float,
    temp: float = 0.35,
) -> float:
    """ID로 승인된 4클래스 softmax 분포에 온도 스케일링(T=0.35)을 적용해 직관적 신뢰도를 산출한다."""
    if not probs_mat or mat not in probs_mat:
        return round(min(0.99, max(0.0, float(fallback))), 4)
    inv_t = 1.0 / max(float(temp), 1e-3)
    scaled: Dict[str, float] = {}
    total = 0.0
    for key in _MAT_KEYS:
        val = max(0.0, float(probs_mat.get(key, 0.0)))
        if val > 0.0:
            s_val = val ** inv_t
            scaled[key] = s_val
            total += s_val
    if total <= 0.0 or mat not in scaled:
        return round(min(0.99, max(0.0, float(fallback))), 4)
    p_cal = scaled[mat] / total
    return round(min(0.99, max(0.0, p_cal)), 4)


class OpenWorldTabletopBackend:
    """Virtual Nadir + YOLOE-26m-pf + MoGe-2 + 자가보정 AnomalyDINO + 조건부 SAM 2.1 Tiny 오픈월드 전단 엔진."""

    def __init__(
        self,
        ref_bank: Optional[NominalMatReferenceBank] = None,
        *,
        projector: Optional[VirtualNadirProjector] = None,
        use_yoloe: bool = True,
        use_sam_refine: bool = True,
        use_self_cal_anomaly: bool = True,
        yoloe_proposer: Optional[YoloePromptFreeProposer] = None,
        sam_refiner: Optional[Sam2Refiner] = None,
        tau_dino_fg: float = 0.165,
        tau_dino_tight: float = 0.135,
        tau_lab: float = 16.0,
        tau_edge: float = 18.0,
        min_geo_height_cm: float = 0.70,
        tau_sheet_occ: float = 0.24,
        min_area_nadir_px: int = 200,
    ) -> None:
        self.projector = projector or VirtualNadirProjector()
        self.ref_bank = ref_bank
        self.vit, self.device = load_dinov2_vits14_patch_extractor()
        self.use_yoloe = bool(use_yoloe)
        self.use_sam_refine = bool(use_sam_refine)
        self.use_self_cal_anomaly = bool(use_self_cal_anomaly)
        self.yoloe = yoloe_proposer if yoloe_proposer is not None else (YoloePromptFreeProposer() if self.use_yoloe else None)
        self.sam = sam_refiner if sam_refiner is not None else (Sam2Refiner() if self.use_sam_refine else None)
        self.tau_dino_fg = float(tau_dino_fg)
        self.tau_dino_tight = float(tau_dino_tight)
        self.tau_lab = float(tau_lab)
        self.tau_edge = float(tau_edge)
        self.min_geo_height_cm = float(min_geo_height_cm)
        self.tau_sheet_occ = float(tau_sheet_occ)
        self.min_area_nadir_px = int(min_area_nadir_px)
        self._deadline_monotonic: Optional[float] = None

    def set_deadline(self, deadline_monotonic: Optional[float]) -> None:
        """판 전역 마감 시각(`time.monotonic()` 기준)을 설정한다."""
        self._deadline_monotonic = None if deadline_monotonic is None else float(deadline_monotonic)

    def _get_sheet_helper(self) -> LiveRibbonDetector:
        helper = getattr(self, "_sheet_helper", None)
        if helper is None:
            helper = LiveRibbonDetector(latent_mode="off")
            self._sheet_helper = helper
        return helper

    # ------------------------------------------------------------------ 단일 책임 구성요소(지연 생성)
    # `__new__`로 만든 테스트용 백엔드에서도 동작하도록 getattr 지연 생성 패턴을 쓴다.
    def _tuning(self) -> Dict[str, Any]:
        tun = getattr(self, "_tuning_cache", None)
        if tun is None:
            tun = load_open_world_tuning()
            self._tuning_cache = tun
        return tun

    def _get_arm_masker(self) -> RobotArmMasker:
        masker = getattr(self, "_arm_masker", None)
        if masker is None:
            masker = RobotArmMasker(self.projector, ArmMaskConfig.from_mapping(section("arm_mask", self._tuning())))
            self._arm_masker = masker
        return masker

    def _get_ghost_filter(self) -> ProposalGhostFilter:
        gf = getattr(self, "_ghost_filter", None)
        if gf is None:
            gf = ProposalGhostFilter(self.projector, GhostFilterConfig.from_mapping(section("ghost_filter", self._tuning())))
            self._ghost_filter = gf
        return gf

    def _splitter_config(self) -> SplitterConfig:
        cfg = getattr(self, "_splitter_cfg", None)
        if cfg is None:
            cfg = SplitterConfig.from_mapping(section("splitter", self._tuning()))
            self._splitter_cfg = cfg
        return cfg

    def _get_splitter(self) -> TouchingObjectSplitter:
        sp = getattr(self, "_splitter", None)
        if sp is None:
            sp = TouchingObjectSplitter(
                self._splitter_config(),
                vit=getattr(self, "vit", None),
                device=getattr(self, "device", None),
                cm_per_px=cm_per_nadir_px(self.projector),
            )
            self._splitter = sp
        return sp

    def _get_split_verifier(self) -> LatentSplitVerifier:
        ver = getattr(self, "_split_verifier", None)
        if ver is None:
            ver = LatentSplitVerifier(self._splitter_config())
            self._split_verifier = ver
        return ver

    def _get_vinyl_merger(self) -> VinylProposalMerger:
        mg = getattr(self, "_vinyl_merger", None)
        if mg is None:
            mg = VinylProposalMerger(self._splitter_config())
            self._vinyl_merger = mg
        return mg

    def _build_arm_mask(
        self,
        nadir_bgr: np.ndarray,
        arm_joints_deg: Optional[Sequence[Optional[float]]],
        arm_busy: bool,
    ) -> ArmMaskResult:
        """FK(관절각이 있으면) ∪ 베이스 연결 시각 보조 팔 마스크. 실패해도 검출은 계속한다."""
        masker = self._get_arm_masker()
        try:
            return masker.build(nadir_bgr, arm_joints_deg=arm_joints_deg, arm_busy=arm_busy)
        except Exception as exc:  # 팔 마스크 실패가 전체 인식을 멈추면 안 된다.
            res = masker.empty_result()
            res.notes = (f"팔 마스크 예외: {exc}",)
            return res

    def _in_workspace_xy(self, x_cm: float, y_cm: float) -> bool:
        ax, ay = self.projector.arc_center
        return (
            float(y_cm) >= MIN_WORKSPACE_Y_CM
            and math.hypot(float(x_cm) - float(ax), float(y_cm) - float(ay))
            <= (float(self.projector.arc_radius_cm) + WORKSPACE_ARC_MARGIN_CM)
        )

    def _project_points_3d_to_fisheye(self, pts_xyz_cm: np.ndarray) -> np.ndarray:
        pts3 = np.asarray(pts_xyz_cm, dtype=np.float64).reshape(-1, 1, 3)
        proj, _ = cv2.fisheye.projectPoints(
            pts3, self.projector.r_vec, self.projector.t_vec, self.projector.k_mat, self.projector.d_vec
        )
        return proj.reshape(-1, 2)

    def _mask_height_p90_p50(
        self, mask: np.ndarray, height_map: Optional[np.ndarray], k_erode: np.ndarray
    ) -> Tuple[Optional[float], Optional[float], bool]:
        if height_map is None:
            return None, None, False
        er = cv2.erode(mask.astype(np.uint8), k_erode) > 0
        if int(er.sum()) < 25:
            er = mask
        vals = height_map[er]
        finite = vals[np.isfinite(vals)]
        if len(finite) == 0:
            return None, None, False
        h_p90 = round(max(0.0, float(np.percentile(finite, 90.0))), 2)
        h_p50 = round(max(0.0, float(np.percentile(finite, 50.0))), 2)
        return h_p90, h_p50, h_p90 >= 0.7

    def _max_individual_sheet_iou(self, mask: np.ndarray) -> float:
        return self._max_unoccupied_sheet_iou(mask, None)

    def _max_unoccupied_sheet_iou(self, mask: np.ndarray, occupied_sheets: Optional[Set[str]]) -> float:
        best = 0.0
        for mat_name, sm in self.projector.sheet_masks.items():
            if occupied_sheets and mat_name in occupied_sheets:
                continue
            inter = int((mask & sm).sum())
            if inter == 0:
                continue
            union = int((mask | sm).sum())
            best = max(best, float(inter) / float(max(1, union)))
        return best

    def propose(
        self,
        frame_bgr: np.ndarray,
        *,
        fast_only: bool = False,
        occupied_sheets: Optional[Set[str]] = None,
        arm_joints_deg: Optional[Sequence[Optional[float]]] = None,
        arm_busy: bool = False,
    ) -> Tuple[List[Proposal], Dict[str, Any]]:
        t0 = time.perf_counter()
        nadir_bgr = self.projector.warp_to_nadir(frame_bgr)
        remap_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 로봇팔 마스크(FK 투영 ∪ 베이스 연결 시각 보조) → 작업 마스크·이상 기준·제안에서 제외
        t_arm = time.perf_counter()
        arm_res = self._build_arm_mask(nadir_bgr, arm_joints_deg, arm_busy)
        arm_mask = arm_res.mask
        arm_any = bool(arm_mask.any())
        arm_reject = float(self._get_arm_masker().cfg.reject_overlap)
        arm_notes: List[str] = list(arm_res.notes)
        arm_ms = round((time.perf_counter() - t_arm) * 1000.0, 2)

        base_work = self.projector.work_mask
        work = (base_work & ~arm_mask) if arm_any else base_work
        # 경계 반원(in_arc)·하단선 걸침 물체가 일자로 잘리지 않도록 클리핑만 valid_fov_mask ∩ (~arm) 으로 완화한다.
        prop_clip = self.projector.valid_fov_mask & (~self.projector.arm_zone_mask)
        if arm_any:
            prop_clip = prop_clip & ~arm_mask
        splitter = self._get_splitter()
        sheet_union = self.projector.sheet_union_mask
        occ_set = set(occupied_sheets or ())
        unocc_sheet_union = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        for m_name, sm in self.projector.sheet_masks.items():
            if m_name not in occ_set:
                unocc_sheet_union |= sm
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Cue A: YOLOE-26m Prompt-Free (조명·색온도 불변 전경 제안)
        raw_yoloe, yoloe_ms = (
            self.yoloe.propose(
                nadir_bgr,
                base_work,
                clip_mask=prop_clip,
                deadline_monotonic=self._deadline_monotonic,
            )
            if (self.use_yoloe and self.yoloe is not None)
            else ([], 0.0)
        )

        # Cue B: MoGe-2 마스크프리 2-Pass RANSAC+IRLS 표면 높이 (fast_only=True면 생략)
        surf = None if fast_only else infer_nadir_surface(
            nadir_bgr, self.projector.calib_payload(), deadline_monotonic=self._deadline_monotonic
        )
        height_map = surf["height_map_cm"] if surf is not None else None
        mat_mae = float(surf["mat_mae_cm"]) if surf is not None else 9.9
        moge_ms = float(surf["latency_ms"]) if surf is not None else 0.0
        scene_depth_valid = (height_map is not None) and (mat_mae <= 0.65)
        m_geo = (work & (height_map >= self.min_geo_height_cm)) if scene_depth_valid else np.zeros((NADIR_H, NADIR_W), dtype=bool)
        flat_sheet = (unocc_sheet_union & (height_map < 0.65)) if scene_depth_valid else np.zeros((NADIR_H, NADIR_W), dtype=bool)

        # 1차 색종이 필터 통과 Cue A 추출 (고신뢰 >= 0.35 마스크를 자가보정 exclude 기준으로 사용)
        yoloe_stage1: List[Tuple[np.ndarray, float, Optional[float], bool]] = []
        high_conf_union = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        for ry in sorted(raw_yoloe, key=lambda r: r.confidence, reverse=True):
            if arm_any:
                arm_ov = arm_res.overlap_ratio(ry.mask_nadir & base_work)
                if arm_ov >= arm_reject:
                    arm_notes.append(f"팔 겹침 기각(yoloe conf={float(ry.confidence):.2f}, 겹침 {arm_ov:.2f})")
                    continue
            m = ry.mask_nadir & prop_clip
            area = int(m.sum())
            if area < self.min_area_nadir_px or area > 26000:
                continue
            if float((m & base_work).sum()) / float(max(1, area)) < 0.35:
                continue
            unocc_ov = float((m & unocc_sheet_union).sum()) / float(max(1, area))
            unocc_iou = self._max_unoccupied_sheet_iou(m, occupied_sheets)
            h90, _, h_valid = self._mask_height_p90_p50(m, height_map if scene_depth_valid else None, k_erode)
            if scene_depth_valid and h90 is not None:
                if (
                    (unocc_ov > 0.65 and h90 < 0.65)
                    or (unocc_ov > 0.35 and h90 < 0.40 and area > 7500)
                    or (float(ry.confidence) < 0.35 and unocc_ov >= 0.25 and h90 < 0.45)
                ):
                    continue
            else:
                if unocc_iou > 0.62:
                    continue
            yoloe_stage1.append((m, float(ry.confidence), h90, h_valid))
            if float(ry.confidence) >= 0.35:
                high_conf_union |= m

        # 자가보정 AnomalyDINO 사전 계산 (고신뢰 YOLOE + MoGe 3D 전경만 제외해 저신뢰 유령 마스크가 매트 기준을 가리지 않도록 방지)
        if self.use_self_cal_anomaly:
            pre_exclude = cv2.dilate((high_conf_union | m_geo | arm_mask).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            ano = compute_self_calibrated_anomaly_maps(
                nadir_bgr, self.vit, self.device, self.projector, exclude_mask=pre_exclude
            )
            dino_d = ano["self_dino_dist_map"]
            dino_b = ano["dino_boundary_map"]
            lab_d = ano["self_lab_delta_map"]
            edge_r = ano["local_edge_map"]
            lab_l_map = ano["lab_l_map"]
            mat_l_med = float(ano["mat_l_median"])
        elif self.ref_bank is not None:
            ano = compute_anomaly_maps(nadir_bgr, self.ref_bank, self.vit, self.device, self.projector)
            dino_d = ano["dino_dist_map"]
            dino_b = ano["dino_boundary_map"]
            lab_d = ano["lab_delta_map"]
            edge_r = ano["edge_res_map"]
            lab_l_map = None
            mat_l_med = 0.0
        else:
            ano = {"dino_ms": 0.0, "lab_ms": 0.0}
            dino_d = np.zeros((NADIR_H, NADIR_W), dtype=np.float32)
            dino_b = np.zeros((NADIR_H, NADIR_W), dtype=np.float32)
            lab_d = np.zeros((NADIR_H, NADIR_W), dtype=np.float32)
            edge_r = np.zeros((NADIR_H, NADIR_W), dtype=np.float32)
            lab_l_map = None
            mat_l_med = 0.0

        t_seg = time.perf_counter()
        lab_nadir = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        cand_items: List[Tuple[np.ndarray, str, float]] = []
        accepted_union = np.zeros((NADIR_H, NADIR_W), dtype=bool)

        # 1) 검증된 Cue A + Container Carve-Out Splitting (큰 덩어리 마스크가 맞닿은 작은 종이 물체를 삼키지 않도록 분리)
        for m, raw_conf, h90, h_valid in yoloe_stage1:
            if raw_conf < 0.35:
                d_peak = float(dino_d[m].max()) if dino_d.size else 0.0
                if (not h_valid) and d_peak < 0.21:
                    continue  # 평평하고 DINO 이상도 없는 저신뢰 매트/이음새 유령 기각

            area = int(m.sum())
            skip_dup = False
            for k_idx, (km, ksrc, kconf) in enumerate(list(cand_items)):
                karea = int(km.sum())
                inter = int((m & km).sum())
                if inter == 0:
                    continue
                iou = float(inter) / float(max(1, int((m | km).sum())))
                small_contain = float(inter) / float(max(1, min(area, karea)))
                if iou > 0.50:
                    skip_dup = True
                    break
                if small_contain > 0.65:
                    # 거대 덩어리(km) 안에 또렷한 독립 물체(m)가 포함된 경우 km에서 m을 도려낸다(`TouchingObjectSplitter.carve_out`).
                    rem_clean = splitter.carve_out(
                        km,
                        m,
                        inner_conf=raw_conf,
                        inner_h90=h90,
                        lab_nadir=lab_nadir,
                        height_of=lambda mm: self._mask_height_p90_p50(
                            mm, height_map if scene_depth_valid else None, k_erode
                        )[0],
                    )
                    if rem_clean is not None:
                        cand_items[k_idx] = (rem_clean, ksrc, kconf)
                        break
                    skip_dup = True
                    break
            if skip_dup:
                continue
            cand_items.append((m, "yoloe_pf", raw_conf))
            accepted_union |= m

        # accepted_union 재정규화 (carve-out 반영)
        accepted_union = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        for km, _, _ in cand_items:
            accepted_union |= km

        # 2) Cue B (MoGe-2) 3D 높이 미탐 보완
        if scene_depth_valid and height_map is not None:
            geo_fg = (work & m_geo & (~flat_sheet)).astype(np.uint8)
            geo_fg = cv2.morphologyEx(geo_fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            geo_fg = cv2.morphologyEx(geo_fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            n_cc, cc_lbls, stats, _ = cv2.connectedComponentsWithStats(geo_fg)
            for cid in range(1, n_cc):
                if int(stats[cid, cv2.CC_STAT_AREA]) < self.min_area_nadir_px:
                    continue
                comp = cc_lbls == cid
                for part in splitter.watershed_split(comp, height_map, None):
                    p_area = int(part.sum())
                    if p_area < self.min_area_nadir_px or p_area > 24000:
                        continue
                    ov = float((part & accepted_union).sum()) / float(max(1, p_area))
                    if ov < 0.25:
                        cand_items.append((part, "moge_geo", 0.72))
                        accepted_union |= part

        # 3) Cue C 미탐 보완 (자가보정 AnomalyDINO 또는 레거시 ref_bank)
        exclude_dil = cv2.dilate(accepted_union.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        if self.use_self_cal_anomaly and lab_l_map is not None:
            m_app = (
                work
                & (~exclude_dil)
                & (~flat_sheet)
                & (dino_d >= 0.20)
                & ((dino_d >= 0.27) | (lab_d >= 14.0) | ((dino_d >= 0.22) & (edge_r >= 16.0)))
            )
            fg_u8 = m_app.astype(np.uint8)
            fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            n_cc, cc_lbls, stats, _ = cv2.connectedComponentsWithStats(fg_u8)
            for cid in range(1, n_cc):
                if int(stats[cid, cv2.CC_STAT_AREA]) < self.min_area_nadir_px:
                    continue
                comp = cc_lbls == cid
                for part in splitter.watershed_split(comp, height_map if scene_depth_valid else None, dino_b):
                    p_area = int(part.sum())
                    if p_area < self.min_area_nadir_px or p_area > 18000:
                        continue
                    if float(lab_l_map[part].mean()) < (mat_l_med - 4.0) and float(edge_r[part].mean()) < 10.0:
                        continue
                    unocc_ov = float((part & unocc_sheet_union).sum()) / float(max(1, p_area))
                    unocc_iou = self._max_unoccupied_sheet_iou(part, occupied_sheets)
                    h90, _, _ = self._mask_height_p90_p50(part, height_map if scene_depth_valid else None, k_erode)
                    if scene_depth_valid and h90 is not None:
                        if unocc_ov > 0.55 and h90 < 0.65:
                            continue
                    elif unocc_iou > 0.55 or unocc_ov > 0.65:
                        continue
                    ov = float((part & accepted_union).sum()) / float(max(1, p_area))
                    if ov < 0.25:
                        cand_items.append((part, "self_dino", 0.62))
                        accepted_union |= part
        elif (not self.use_self_cal_anomaly) and self.ref_bank is not None:
            dino_seed = dino_d >= self.tau_dino_fg
            dino_dil = cv2.dilate(dino_seed.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            m_app = dino_dil & (
                (dino_d >= 0.25) | (lab_d >= self.tau_lab) | ((dino_d >= self.tau_dino_tight) & (edge_r >= self.tau_edge))
            )
            fg = work & (m_geo | m_app)
            if scene_depth_valid:
                flat_legacy = sheet_union & (height_map < 0.65) & (dino_d < self.tau_sheet_occ)
            else:
                flat_legacy = sheet_union & (dino_d < self.tau_sheet_occ) & (lab_d < self.tau_lab * 1.4)
            fg = fg & (~flat_legacy)
            fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            n_cc, cc_lbls, stats, _ = cv2.connectedComponentsWithStats(fg_u8)
            for cid in range(1, n_cc):
                if int(stats[cid, cv2.CC_STAT_AREA]) < self.min_area_nadir_px:
                    continue
                comp = cc_lbls == cid
                for part in splitter.watershed_split(comp, height_map if scene_depth_valid else None, dino_b):
                    p_area = int(part.sum())
                    if p_area >= self.min_area_nadir_px:
                        ov = float((part & accepted_union).sum()) / float(max(1, p_area))
                        if ov < 0.25:
                            cand_items.append((part, "dino_app", 0.60))
                            accepted_union |= part

        # 4) 조건부 SAM 2.1 Tiny 마스크 정제 (moge_geo / self_dino / 저신뢰 YOLOE만 정밀 정제)
        sam_ms = 0.0
        final_items: List[Tuple[np.ndarray, str, float]] = []
        for inst, src, raw_conf in cand_items:
            sam_deadline_ok = (
                self._deadline_monotonic is None or (float(self._deadline_monotonic) - time.monotonic()) > 1.2
            )
            needs_sam = (
                (not fast_only)
                and sam_deadline_ok
                and self.use_sam_refine
                and (self.sam is not None)
                and (src in ("moge_geo", "self_dino") or (src == "yoloe_pf" and raw_conf < 0.35))
            )
            if needs_sam and self.sam is not None:
                refined, applied, s_dt = self.sam.refine_mask(
                    nadir_bgr,
                    inst,
                    work,
                    sheet_union,
                    deadline_monotonic=self._deadline_monotonic,
                )
                sam_ms += s_dt
                if applied:
                    # 정제 결과가 빈 색종이로 확장되거나 기존 다른 인스턴스와 IoU>0.50으로 겹치면 원본 유지
                    r_area = int(refined.sum())
                    s_ov = float((refined & sheet_union).sum()) / float(max(1, r_area))
                    h90, _, _ = self._mask_height_p90_p50(refined, height_map if scene_depth_valid else None, k_erode)
                    dup_sam = False
                    for fm, _, _ in final_items:
                        inter = int((refined & fm).sum())
                        if inter > 0 and (float(inter) / float(max(1, int((refined | fm).sum())))) > 0.50:
                            dup_sam = True
                            break
                    flat_sheet_sam = bool(
                        scene_depth_valid
                        and h90 is not None
                        and ((s_ov > 0.65 and h90 < 0.65) or (raw_conf < 0.35 and s_ov >= 0.25 and h90 < 0.45))
                    )
                    if flat_sheet_sam and raw_conf < 0.35:
                        continue
                    if (not dup_sam) and (not flat_sheet_sam):
                        inst = refined
                        src = f"{src}+sam"
            final_items.append((inst, src, raw_conf))

        # 5) 팔 겹침 기각·색종이 노출 경계 혼입 제거 + 어안 역투영 및 Proposal 구성
        nadir_hsv = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2HSV)
        proposals: List[Proposal] = []
        tid = 1
        h_img, w_img = frame_bgr.shape[:2]
        fg_total = np.zeros((NADIR_H, NADIR_W), dtype=bool)
        hm_valid = height_map if scene_depth_valid else None

        def _build(inst_mask: np.ndarray, src_name: str, conf_raw: float, track_id: int, arm_ov: float) -> Optional[Proposal]:
            area_b = int(inst_mask.sum())
            if area_b < self.min_area_nadir_px:
                return None
            dino_peak_b = float(dino_d[inst_mask].max()) if dino_d.size else 0.0
            geo_frac_b = float(m_geo[inst_mask].mean()) if scene_depth_valid else 0.0
            h_p90_b, h_p50_b, vd_b = self._mask_height_p90_p50(inst_mask, hm_valid, k_erode)
            pb = self._mask_to_fisheye_poly_and_box(inst_mask, h_img, w_img)
            if pb is None:
                return None
            if src_name.startswith("yoloe_pf"):
                conf_b = round(min(0.99, max(conf_raw, 0.35)), 4)
            else:
                conf_b = round(
                    min(0.99, max(0.35, 0.45 * min(1.0, dino_peak_b / 0.4) + 0.55 * max(geo_frac_b, 0.35))), 4
                )
            return Proposal(
                track_id=track_id,
                box_xyxy=pb[0],
                mask_px=pb[1],
                mask_nadir=inst_mask,
                cue_source=src_name,
                confidence=conf_b,
                raw_material="other",
                height_p90_cm=h_p90_b,
                height_p50_cm=h_p50_b,
                mat_mae_cm=round(mat_mae, 3) if scene_depth_valid else None,
                valid_depth=vd_b,
                dino_peak=round(dino_peak_b, 3),
                nadir_area_px=area_b,
                arm_overlap=round(arm_ov, 3),
            )

        split_ms = 0.0
        for inst, src, raw_conf in final_items:
            arm_ov = arm_res.overlap_ratio(inst) if arm_any else 0.0
            if arm_ov >= arm_reject:
                arm_notes.append(f"팔 겹침 기각({src}, 겹침 {arm_ov:.2f})")
                continue
            if arm_any:
                inst = inst & ~arm_mask
            inst = self._trim_exposed_sheet_border(inst, nadir_hsv, height_map, scene_depth_valid)
            prop = _build(inst, src, raw_conf, tid, arm_ov)
            if prop is None:
                continue
            # 거대 단일 마스크 → DINOv2 외관 2-군집 분할 후보(재질 검증은 `_evaluate_scene`)
            t_sp = time.perf_counter()
            try:
                cand = splitter.appearance_split(nadir_bgr, inst)
            except Exception as exc:
                cand = None
                arm_notes.append(f"외관 분할 예외: {exc}")
            split_ms += (time.perf_counter() - t_sp) * 1000.0
            if cand is not None:
                alts = [_build(part, f"{src}+split", raw_conf, tid, arm_ov) for part in cand.parts]
                if all(a is not None for a in alts):
                    prop.split_alternatives = [a for a in alts if a is not None]
            fg_total |= inst
            proposals.append(prop)
            tid += 1

        # 6) 약한 단서 평면 유령 기각(베이스 투명판·테이프·작업원 바깥 띠·빈 색종이)
        proposals, ghost_notes = self._get_ghost_filter().filter(nadir_bgr, proposals)

        seg_ms = round((time.perf_counter() - t_seg) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return proposals, {
            "nadir_bgr": nadir_bgr,
            "height_map_cm": height_map,
            "dino_dist_map": dino_d,
            "fg_mask": fg_total,
            "mat_mae_cm": round(mat_mae, 3) if scene_depth_valid else None,
            "arm_mask": arm_mask,
            "arm_mask_source": arm_res.source,
            "arm_busy": bool(arm_busy),
            "arm_notes": arm_notes,
            "ghost_filter_notes": ghost_notes,
            "timings_ms": {
                "remap": remap_ms,
                "arm_mask": arm_ms,
                "appearance_split": round(split_ms, 2),
                "yoloe": yoloe_ms,
                "dino_patch": ano["dino_ms"],
                "lab_edge": ano["lab_ms"],
                "moge_surface": moge_ms,
                "sam_refine": round(sam_ms, 2),
                "split_unproject": seg_ms,
                "total": total_ms,
            },
        }

    def _trim_exposed_sheet_border(
        self,
        mask: np.ndarray,
        nadir_hsv: np.ndarray,
        height_map: Optional[np.ndarray],
        scene_depth_valid: bool,
    ) -> np.ndarray:
        """색종이 ROI 안에서 마스크 경계에 연결된 노출 색종이(바닥) 화소만 잘라내고 물체 핵심은 보존한다."""
        if int((mask & self.projector.sheet_union_mask).sum()) < 25:
            return mask

        cur = mask.astype(bool)
        erode_k = np.ones((5, 5), dtype=np.uint8)
        dil_edge_k = np.ones((max(1, int(CUP_MASK_CLEAN_DILATE_PX)), max(1, int(CUP_MASK_CLEAN_DILATE_PX))), dtype=np.uint8)
        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        min_area = int(getattr(self, "min_area_nadir_px", 200))

        for mat_name, sm in self.projector.sheet_masks.items():
            if int((cur & sm).sum()) < 25:
                continue
            hsv_rng = _SHEET_STRICT_HSV_RANGES.get(mat_name)
            if hsv_rng is None:
                continue
            lo, hi = hsv_rng
            strict_color = (cv2.inRange(nadir_hsv, np.asarray(lo, dtype=np.uint8), np.asarray(hi, dtype=np.uint8)) > 0) & sm & cur
            if scene_depth_valid and height_map is not None:
                # 반투명 비닐 가장자리는 더 낮은 바닥 높이(<0.75cm)만 노출 색종이로 보고, 종이/컵은 1.2cm 이하를 자른다.
                h_thr = 0.75 if mat_name == "vinyl" else 1.2
                strict_color &= (height_map < h_thr) | (~np.isfinite(height_map))
            if int(strict_color.sum()) < 15:
                continue

            cur_u8 = cur.astype(np.uint8)
            border = cur & (cv2.erode(cur_u8, erode_k) == 0)
            n_sc, sc_lbls = cv2.connectedComponents(strict_color.astype(np.uint8))
            remove_mask = np.zeros_like(cur, dtype=bool)
            for sc_id in range(1, n_sc):
                comp = sc_lbls == sc_id
                if bool((comp & border).any()):
                    remove_mask |= comp
            if not remove_mask.any():
                continue

            # 선형 보간으로 생긴 1px 색 번짐 경계까지 정리(ROI & 현재 마스크 내부 한정)
            remove_mask = (cv2.dilate(remove_mask.astype(np.uint8), dil_edge_k) > 0) & sm & cur
            rem = cur & (~remove_mask)
            rem_open = cv2.morphologyEx(rem.astype(np.uint8), cv2.MORPH_OPEN, open_k)
            n_r, r_lbls, r_stats, _ = cv2.connectedComponentsWithStats(rem_open)
            if n_r <= 1:
                continue
            best_id = 1 + int(np.argmax(r_stats[1:, cv2.CC_STAT_AREA]))
            cleaned = r_lbls == best_id
            clean_area = int(cleaned.sum())
            orig_area = int(cur.sum())
            if clean_area < min_area or float(clean_area) / float(max(1, orig_area)) < 0.14:
                continue
            oy, ox = np.where(cur)
            cy, cx = np.where(cleaned)
            shift_px = math.hypot(float(cx.mean()) - float(ox.mean()), float(cy.mean()) - float(oy.mean()))
            if shift_px > 45.0:
                continue
            rem_strict_ratio = float((cleaned & strict_color).sum()) / float(max(1, clean_area))
            if rem_strict_ratio >= 0.30:
                continue
            cur = cleaned
        return cur

    def _mask_to_fisheye_poly_and_box(
        self,
        inst: np.ndarray,
        h_img: int,
        w_img: int,
    ) -> Optional[Tuple[Tuple[int, int, int, int], List[List[float]]]]:
        """Virtual Nadir 이진 마스크를 어안 윤곽선 다각형과 bbox로 역투영한다."""
        cnts, _ = cv2.findContours(inst.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        if len(cnt) < 3:
            return None
        perim = float(cv2.arcLength(cnt.reshape(-1, 1, 2).astype(np.float32), True))
        approx = cv2.approxPolyDP(
            cnt.reshape(-1, 1, 2).astype(np.float32), max(1.5, 0.008 * perim), True
        ).reshape(-1, 2)
        if len(approx) < 3:
            approx = cnt

        fish_poly = self.projector.nadir_poly_to_fisheye_px(approx, z_cm=0.0)
        x1 = max(0, int(math.floor(float(fish_poly[:, 0].min()))) - 4)
        y1 = max(0, int(math.floor(float(fish_poly[:, 1].min()))) - 4)
        x2 = min(w_img, int(math.ceil(float(fish_poly[:, 0].max()))) + 4)
        y2 = min(h_img, int(math.ceil(float(fish_poly[:, 1].max()))) + 4)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        mask_px = [[round(float(px), 1), round(float(py), 1)] for px, py in fish_poly]
        return (x1, y1, x2, y2), mask_px

    def _merge_touching_vinyl_proposals(
        self,
        classified: List[Tuple[Proposal, str, float, Any]],
        frame_shape: Tuple[int, int],
        *,
        max_combined_area_px: int = 22000,
    ) -> List[Tuple[Proposal, str, float, Any]]:
        """인접·맞닿은 비닐 조각을 단일 비닐 제안으로 병합한다(`VinylProposalMerger` 위임, 하위 호환 진입점)."""
        return self._get_vinyl_merger().merge(
            classified,
            frame_shape,
            mask_to_poly=self._mask_to_fisheye_poly_and_box,
            proposal_factory=Proposal,
            work_mask=getattr(self.projector, "work_mask", None),
            max_combined_area_px=max_combined_area_px,
        )

    @staticmethod
    def _latent_crop(frame_bgr: np.ndarray, p: Proposal, use_masked_crop: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """잠재 분류용 크롭(마스크 적용 여부 포함), 원 크롭, 크롭 내 마스크."""
        x1, y1, x2, y2 = p.box_xyxy
        crop_bgr = frame_bgr[y1:y2, x1:x2].copy()
        poly_arr = np.asarray(p.mask_px, dtype=float)
        mask_in_crop = np.zeros(crop_bgr.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_in_crop, [(poly_arr - np.array([float(x1), float(y1)])).astype(np.int32).reshape(-1, 1, 2)], 1)
        lcrop = mask_crop_with_polygon(crop_bgr, mask_in_crop, dilate_px=2, pad_val=114) if use_masked_crop else crop_bgr
        return lcrop, crop_bgr, mask_in_crop

    def _apply_verified_splits(
        self,
        frame_bgr: np.ndarray,
        proposals: List[Proposal],
        latent_classifier: Optional[Any],
        use_masked_crop: bool,
    ) -> Tuple[List[Proposal], List[str]]:
        """외관 분할 후보를 조각별 잠재 분류로 검증해 재질이 다르면 조각으로 교체, 같으면 원 제안 유지."""
        notes: List[str] = []
        if latent_classifier is None or not any(p.split_alternatives for p in proposals):
            return proposals, notes
        verifier = self._get_split_verifier()
        next_id = max((p.track_id for p in proposals), default=0) + 1
        out: List[Proposal] = []
        for p in proposals:
            alts = p.split_alternatives
            if not alts:
                out.append(p)
                continue
            try:
                lats = [latent_classifier.classify(self._latent_crop(frame_bgr, a, use_masked_crop)[0]) for a in alts]
            except Exception as exc:
                notes.append(f"분할 검증 예외 #{p.track_id}: {exc}")
                out.append(replace(p, split_alternatives=None))
                continue
            ok, why = verifier.accept(lats)
            notes.append(f"분할 {'채택' if ok else '기각'} #{p.track_id}: {why}")
            if not ok:
                out.append(replace(p, split_alternatives=None))
                continue
            for k, a in enumerate(alts):
                tid_k = p.track_id if k == 0 else next_id
                if k > 0:
                    next_id += 1
                out.append(replace(a, track_id=tid_k, split_alternatives=None))
        return out, notes

    def refresh_pose_dependents(self, payload: Dict[str, Any]) -> None:
        """프레임 경계에서 갱신 전 기하에 의존하는 파생 객체를 버린다."""
        for name in ("_arm_masker", "_ghost_filter", "_splitter"):
            setattr(self, name, None)
        helper = getattr(self, "_sheet_helper", None)
        if helper is not None:
            helper.reload_pose(payload)

    def _evaluate_scene(self, frame_bgr: np.ndarray, **kwargs: Any) -> Tuple[DetectionBatch, Dict[str, Any]]:
        pin = getattr(self.projector, "using_snapshot", nullcontext)
        with pin():
            return self._evaluate_scene_pinned(frame_bgr, **kwargs)

    def _evaluate_scene_pinned(
        self,
        frame_bgr: np.ndarray,
        *,
        latent_classifier: Optional[Any] = None,
        latent_mode: str = "assist",
        fast_only: bool = False,
        mask_latent_crop: Optional[bool] = None,
        occupied_sheets: Optional[Set[str]] = None,
        arm_joints_deg: Optional[Sequence[Optional[float]]] = None,
        arm_busy: bool = False,
    ) -> Tuple[DetectionBatch, Dict[str, Any]]:
        """전단 Proposal -> 외관 분할 검증 -> P0/P1 재질·OOD·색종이 필터·맞닿은 비닐 병합·컵 마커·자세·시차 보정 -> DetectionBatch."""
        if arm_joints_deg is None and not arm_busy:
            proposals, debug = self.propose(frame_bgr, fast_only=fast_only, occupied_sheets=occupied_sheets)
        else:
            proposals, debug = self.propose(
                frame_bgr,
                fast_only=fast_only,
                occupied_sheets=occupied_sheets,
                arm_joints_deg=arm_joints_deg,
                arm_busy=arm_busy,
            )
        eff_latent_mode = str(latent_mode or "assist")
        assist_latent = eff_latent_mode == "assist"
        helper = self._get_sheet_helper()
        hsv_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        sheet_visible = helper.sheet_visible_ratios(hsv_full)
        if mask_latent_crop is None:
            prep_mode = str(getattr(latent_classifier, "preprocess_mode", "raw") or "raw")
            use_masked_crop = prep_mode != "raw"
        else:
            use_masked_crop = bool(mask_latent_crop)

        latent_notes: List[str] = []
        sheet_filter_notes: List[str] = list(debug.get("ghost_filter_notes") or [])
        latent_notes.extend(str(n) for n in (debug.get("arm_notes") or []))
        # 외관 분할 후보 검증은 잠재 분류를 재질 결정에 쓰는 assist 모드에서만 적용한다(shadow 오염 금지).
        split_clf = latent_classifier if (assist_latent and eff_latent_mode != "off") else None
        proposals, split_notes = self._apply_verified_splits(frame_bgr, proposals, split_clf, use_masked_crop)
        latent_notes.extend(split_notes)
        classified: List[Tuple[Proposal, str, float, Any]] = []
        for p in proposals:
            lcrop, crop_bgr, mask_in_crop = self._latent_crop(frame_bgr, p, use_masked_crop)
            poly_arr = np.asarray(p.mask_px, dtype=float)

            mat = p.raw_material
            mat_conf = round(min(0.35, float(p.confidence)), 4)
            depth_3d_real = bool(p.valid_depth and p.height_p90_cm is not None and float(p.height_p90_cm) >= 1.0)
            lat_res = None
            if latent_classifier is not None and eff_latent_mode != "off":
                try:
                    lat_res = latent_classifier.classify(lcrop)
                except Exception as exc:
                    latent_notes.append(f"latent 예외 #{p.track_id}: {exc}")
                    lat_res = None
                if lat_res is not None and assist_latent:
                    p_targets = [float(lat_res.probs_mat.get(k, 0.0)) for k in ("paper", "vinyl", "plastic")]
                    max_target_prob = max(p_targets) if p_targets else 0.0
                    if bool(getattr(lat_res, "is_bg_fp", False)):
                        if not depth_3d_real:
                            note = f"기각 #{p.track_id}: latent is_bg_fp=True"
                            latent_notes.append(note)
                            sheet_filter_notes.append(note)
                            continue
                        note = (
                            f"보류 #{p.track_id}: latent is_bg_fp=True이나 3D 실물"
                            f"(h={float(p.height_p90_cm or 0.0):.2f}cm) → other/VLM·장애물 유지"
                        )
                        latent_notes.append(note)
                        sheet_filter_notes.append(note)
                        mat = "other"
                        mat_conf = round(min(0.35, max_target_prob), 4)
                    elif not lat_res.is_ood and lat_res.material in ("paper", "vinyl", "plastic"):
                        mat = lat_res.material
                        mat_conf = _calibrate_id_mat_conf(lat_res.probs_mat, mat, float(p.confidence))
                    else:
                        # 존재 신뢰도 vs 재질 신뢰도 분리: OOD/other는 항상 낮은 재질 신뢰도로 내려 VLM 에스컬레이션 보장
                        mat = "other"
                        mat_conf = round(min(0.35, max_target_prob), 4)

            # 색종이+테이프 광택 3단 필터 (실제 깊이>=1.0cm가 입증된 3D 실물은 R2 평면 오검출 규칙으로 지우지 않는다)
            pts_z0_chk = self.projector.nadir_pts_to_robot_xy(self.projector.fisheye_pts_to_nadir(poly_arr), z_cm=0.0)
            if len(pts_z0_chk) >= 3 and np.all(np.isfinite(pts_z0_chk)) and crop_bgr.size > 0:
                hsv_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
                fp_score = max(float(p.confidence), float(mat_conf))
                verdict, v_reason = helper._sheet_fp_verdict(
                    hsv_crop,
                    pts_z0_chk,
                    occupied_sheets,
                    detected_mat=mat,
                    score=fp_score,
                    mask_in_crop=mask_in_crop,
                    sheet_visible=sheet_visible,
                )
                depth_3d_real = bool(p.valid_depth and p.height_p90_cm is not None and float(p.height_p90_cm) >= 1.0)
                if verdict == "drop" and (not depth_3d_real or v_reason.startswith("R1 ")):
                    sheet_filter_notes.append(f"기각 #{p.track_id}({mat}): {v_reason}")
                    continue
                if verdict == "occluded" and assist_latent and lat_res is not None and bool(getattr(lat_res, "is_bg_fp", False)):
                    sheet_filter_notes.append(f"기각 #{p.track_id}({mat}): {v_reason}+bg_fp")
                    continue

            classified.append((p, mat, mat_conf, lat_res))

        classified = self._merge_touching_vinyl_proposals(classified, frame_bgr.shape[:2])

        objects: List[DetectedObject] = []
        boxes_px: Dict[int, Tuple[int, int, int, int]] = {}
        crops_bgr: Dict[int, np.ndarray] = {}
        masks_px: Dict[int, List[List[float]]] = {}
        footprints_cm: Dict[int, List[List[float]]] = {}
        grasp_axes_px: Dict[int, List[List[float]]] = {}
        cup_observations: Dict[int, Any] = {}
        grasp_center_shifts: Dict[int, Dict[str, Any]] = {}
        latent_results: Dict[int, Any] = {}
        raw_material_evidence: Dict[int, Tuple[str, float]] = {}
        sheet_overlap_cm2: Dict[int, float] = {}
        rim_hints_cm: Dict[int, List[float]] = {}
        height_map_cm = debug.get("height_map_cm")
        assist_cfg = helper.latent_assist_cfg

        for p, mat, mat_conf, lat_res in classified:
            if lat_res is not None:
                latent_results[p.track_id] = lat_res
            x1, y1, x2, y2 = p.box_xyxy
            crop_bgr = frame_bgr[y1:y2, x1:x2].copy()
            poly_arr = np.asarray(p.mask_px, dtype=float)
            nadir_poly_arr = self.projector.fisheye_pts_to_nadir(poly_arr)
            pts_z0 = self.projector.nadir_pts_to_robot_xy(nadir_poly_arr, z_cm=0.0)
            if len(pts_z0) < 3 or not np.all(np.isfinite(pts_z0)):
                continue

            init_z = 2.0 if mat in ("paper", "other") else (1.2 if mat == "vinyl" else 2.25)
            rob_init = self.projector.nadir_pts_to_robot_xy(nadir_poly_arr, z_cm=init_z)
            if len(rob_init) < 3 or not np.all(np.isfinite(rob_init)):
                continue
            cx0, cy0, w0, l0, u_maj0, _, _ = _rect_geometry(rob_init)
            posture, height_cm = estimate_height_and_posture(mat, cx0, cy0, w0, l0, u_maj0, self.projector.c_rob)
            overlap_mat, overlap_cm2 = helper._sheet_overlap(pts_z0)
            sheet_overlap_cm2[p.track_id] = overlap_cm2

            # 플라스틱 바닥 빨간 원 마커·대칭 정립/사다리꼴 누움 보정 (`live_detector.py` 단일 규칙 공유)
            red_ratio_val = 0.0
            red_xy_cm: Optional[Tuple[float, float]] = None
            local_poly = poly_arr - np.array([float(x1), float(y1)], dtype=float)
            if mat == "plastic":
                red_ratio_val, _, red_px_c = _detect_red_bottom_marker(crop_bgr, (x1, y1, x2, y2), local_poly)
                aspect0 = l0 / max(w0, 0.1)
                inv_red_thr = (
                    CUP_RED_ON_PLASTIC_SHEET_INVERTED_MIN_RATIO
                    if overlap_mat == "plastic"
                    else CUP_RED_INVERTED_MIN_RATIO
                )
                if red_ratio_val >= inv_red_thr and aspect0 <= 1.32:
                    posture, height_cm = "inverted", CUP_UPRIGHT_HEIGHT_CM
                elif (
                    posture == "lying"
                    and red_ratio_val < inv_red_thr
                    and red_px_c is None
                    and w0 >= CUP_UPRIGHT_MIN_WIDTH_CM
                    and aspect0 <= CUP_SYMMETRIC_UPRIGHT_MAX_ASPECT
                ):
                    taper0 = _analyze_footprint_taper(pts_z0)
                    if taper0 is not None and taper0[4] < CUP_SYMMETRIC_UPRIGHT_MAX_ASYM_CM:
                        posture, height_cm = "standing", CUP_UPRIGHT_HEIGHT_CM
                elif (
                    posture == "standing"
                    and red_ratio_val < inv_red_thr
                    and w0 >= CUP_UPRIGHT_MIN_WIDTH_CM
                ):
                    taper0 = _analyze_footprint_taper(pts_z0)
                    if taper0 is not None and taper0[4] >= CUP_LYING_DEMOTE_MIN_ASYM_CM:
                        posture, height_cm = "lying", _lying_plastic_height_cm(w0)
                if red_px_c is not None:
                    red_proj_z = CUP_INVERTED_TOP_Z_CM if posture == "inverted" else round(height_cm * 0.5, 2)
                    rz = self.projector.nadir_pts_to_robot_xy(
                        self.projector.fisheye_pts_to_nadir(np.array([red_px_c], dtype=float)), z_cm=red_proj_z
                    )[0]
                    if np.all(np.isfinite(rz)):
                        red_xy_cm = (round(float(rz[0]), 2), round(float(rz[1]), 2))

            # 잠재 자세 보정 (`assist`일 때만 적용 — `shadow` 모드 오염 금지)
            latent_cup_lying = bool(
                assist_latent
                and lat_res is not None
                and getattr(lat_res, "posture", None) == "cup_lying"
                and float((getattr(lat_res, "probs_pos", {}) or {}).get("cup_lying", 0.0))
                >= float(assist_cfg.get("cup_lying_min_prob", 0.70))
            )
            narrow_standing = posture == "standing" and float(w0) < CUP_UPRIGHT_MIN_WIDTH_CM
            if latent_cup_lying and mat == "plastic" and posture != "inverted" and not narrow_standing:
                posture, height_cm = "lying", _lying_plastic_height_cm(w0)
                latent_notes.append(f"latent 자세 보정 #{p.track_id}: plastic→lying(cup_lying, h={height_cm}cm)")

            r0_cam = math.hypot(cx0 - float(self.projector.c_rob[0]), cy0 - float(self.projector.c_rob[1]))
            near_upright_guard = r0_cam < float(assist_cfg.get("near_standing_guard_r_cm", 11.0)) and (
                l0 / max(w0, 0.1)
            ) <= float(assist_cfg.get("near_standing_guard_max_aspect", 1.25))
            lying_cyl_prob = (
                float((getattr(lat_res, "probs_pos", {}) or {}).get("lying_cyl", 0.0))
                if lat_res is not None
                else 0.0
            )
            if (
                assist_latent
                and lat_res is not None
                and mat == "plastic"
                and posture == "standing"
                and not near_upright_guard
                and lying_cyl_prob >= float(assist_cfg.get("lying_cyl_min_prob", 0.70))
            ):
                posture, height_cm = "lying", _lying_plastic_height_cm(w0)
                latent_notes.append(f"latent 자세 보정 #{p.track_id}: plastic→lying(lying_cyl p={lying_cyl_prob:.2f}, h={height_cm}cm)")

            if p.valid_depth and p.height_p90_cm is not None:
                d_h = float(p.height_p90_cm)
                if mat == "plastic" and posture != "inverted":
                    probs_pos = getattr(lat_res, "probs_pos", None) if (assist_latent and lat_res is not None) else None
                    _, fused_pos = fuse_cylinder_posture_log_odds(
                        w0, r0_cam, l0 / max(w0, 0.1), depth_height_cm=d_h, depth_valid=True, probs_pos=probs_pos
                    )
                    if fused_pos == "lying" and posture == "standing" and not near_upright_guard:
                        posture = "lying"
                        height_cm = fuse_height_cm(
                            _lying_plastic_height_cm(w0), d_h, material=mat, posture="lying", mask_area_px=p.nadir_area_px
                        )
                    elif fused_pos == "standing" and posture == "lying":
                        posture = "standing"
                        height_cm = YAKULT_STANDING_HEIGHT_CM if w0 <= YAKULT_MAX_WIDTH_CM else CUP_UPRIGHT_HEIGHT_CM
                    else:
                        height_cm = fuse_height_cm(
                            height_cm, d_h, material=mat, posture=posture, mask_area_px=p.nadir_area_px
                        )
                elif mat == "paper":
                    height_cm = round(min(16.0, max(d_h, 0.85 * float(height_cm), 0.8)), 2)
                elif mat == "other":
                    height_cm = round(min(16.0, max(0.8, d_h)), 2)
                else:
                    height_cm = fuse_height_cm(
                        height_cm, d_h, material=mat, posture=posture, mask_area_px=p.nadir_area_px
                    )

            if mat == "plastic" and posture == "inverted":
                plane_z = CUP_INVERTED_TOP_Z_CM
            else:
                is_up_cup = mat == "plastic" and posture in ("standing", "upright") and w0 >= CUP_UPRIGHT_MIN_WIDTH_CM
                plane_z = round(height_cm * (CUP_UPRIGHT_PROJ_PLANE_RATIO if is_up_cup else 0.5), 2)
            rob_pts = self.projector.nadir_pts_to_robot_xy(nadir_poly_arr, z_cm=plane_z)
            if len(rob_pts) < 3 or not np.all(np.isfinite(rob_pts)):
                continue
            cx, cy, width_cm, length_cm, u_maj, u_min, grasp_yaw = _rect_geometry(rob_pts)
            # 측벽 보정 먼저 -> 그 결과 위에서 내접원 파지 중심 보정(_choose_grasp_center)
            if p.valid_depth and (mat == "paper" or (mat == "other" and height_cm >= 3.5)):
                cx, cy, width_cm, length_cm = correct_box_sidewall_geometry(
                    cx, cy, width_cm, length_cm, u_min, u_maj, height_cm, self.projector.c_rob
                )
            (cx, cy), shift_info = _choose_grasp_center(mat, rob_pts, (cx, cy))
            if not self._in_workspace_xy(cx, cy):
                continue
            if shift_info is not None:
                grasp_center_shifts[p.track_id] = shift_info

            p_a = [cx - 0.5 * width_cm * u_min[0], cy - 0.5 * width_cm * u_min[1], plane_z]
            p_b = [cx + 0.5 * width_cm * u_min[0], cy + 0.5 * width_cm * u_min[1], plane_z]
            axis_px = self._project_points_3d_to_fisheye(np.array([p_a, p_b], dtype=float))

            obj = DetectedObject(
                track_id=p.track_id,
                material=mat,
                confidence=mat_conf,
                x_cm=round(cx, 2),
                y_cm=round(cy, 2),
                width_cm=round(width_cm, 2),
                length_cm=round(length_cm, 2),
                height_cm=round(height_cm, 2),
                source="open_world",
                posture=posture,
                grasp_yaw_deg=grasp_yaw,
            )
            objects.append(obj)
            raw_material_evidence[p.track_id] = (p.raw_material, p.confidence)
            boxes_px[p.track_id] = (int(x1), int(y1), int(x2), int(y2))
            crops_bgr[p.track_id] = crop_bgr
            masks_px[p.track_id] = p.mask_px
            fp_cm = [[round(float(rx), 2), round(float(ry), 2)] for rx, ry in rob_pts]
            footprints_cm[p.track_id] = fp_cm
            grasp_axes_px[p.track_id] = [[round(float(ax), 1), round(float(ay), 1)] for ax, ay in axis_px]

            cup_kwargs: Dict[str, Any] = dict(
                crop_bgr=crop_bgr,
                red_marker_xy_cm=red_xy_cm,
                red_ratio=red_ratio_val,
                latent_posture="cup_lying" if latent_cup_lying else None,
            )
            cup_obs = analyze_cup_observation(obj, fp_cm, **cup_kwargs)
            raw_cup_posture = cup_obs.posture if cup_obs is not None else posture
            # 색종이에 걸친 컵 정제 + 형상 신뢰 검증 (`cup_mask_trust`)
            if (
                cup_obs is not None
                and mat == "plastic"
                and overlap_mat is not None
                and overlap_cm2 >= float(helper.cup_mask_trust["sheet_overlap_min_cm2"])
                and cup_obs.is_cup_like
            ):
                mask_in_crop_u8 = np.zeros(crop_bgr.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask_in_crop_u8, [local_poly.astype(np.int32).reshape(-1, 1, 2)], 1)
                hsv_crop_cup = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
                clean_px = helper._clean_cup_mask_px(hsv_crop_cup, mask_in_crop_u8, overlap_mat, (x1, y1))
                clean_note = "정리 실패(원래 마스크 사용)"
                obj_clean = None
                fp_clean = None
                axis_px_clean = None
                simp_clean_px = None
                shift_clean = None
                if clean_px is not None:
                    simp_clean_px = _simplify_polygon_px(clean_px)
                    clean_rob = self.projector.nadir_pts_to_robot_xy(
                        self.projector.fisheye_pts_to_nadir(np.asarray(simp_clean_px, dtype=float)), z_cm=plane_z
                    )
                    if len(clean_rob) >= 3 and np.all(np.isfinite(clean_rob)):
                        fp_clean = [[round(float(rx), 2), round(float(ry), 2)] for rx, ry in clean_rob]
                        cx_c, cy_c, w_c, l_c, _, u_min_c, yaw_c = _rect_geometry(clean_rob)
                        (cx_c, cy_c), shift_clean = _choose_grasp_center(mat, clean_rob, (cx_c, cy_c))
                        p_a_c = [cx_c - 0.5 * w_c * u_min_c[0], cy_c - 0.5 * w_c * u_min_c[1], plane_z]
                        p_b_c = [cx_c + 0.5 * w_c * u_min_c[0], cy_c + 0.5 * w_c * u_min_c[1], plane_z]
                        axis_px_clean = self._project_points_3d_to_fisheye(np.array([p_a_c, p_b_c], dtype=float))
                        obj_clean = replace(
                            obj,
                            x_cm=round(cx_c, 2),
                            y_cm=round(cy_c, 2),
                            width_cm=round(w_c, 2),
                            length_cm=round(l_c, 2),
                            grasp_yaw_deg=yaw_c,
                        )
                        cup_obs = analyze_cup_observation(obj_clean, fp_clean, **cup_kwargs)
                        clean_note = f"엄격 색 제거 마스크 {len(fp_clean)}점"
                bad_shape = (cup_obs.posture != raw_cup_posture) or (
                    cup_obs.posture == "lying"
                    and (
                        float(cup_obs.bottom_width_cm) < float(helper.cup_mask_trust["min_bottom_width_cm"])
                        or float(cup_obs.taper_asym_cm) > float(helper.cup_mask_trust["max_taper_asym_cm"])
                    )
                )
                if bad_shape:
                    cup_obs = replace(
                        cup_obs,
                        shape_untrusted=True,
                        reason=(
                            f"{cup_obs.reason} | 형상 불신: {overlap_mat} 색종이 겹침 {overlap_cm2:.1f}cm², {clean_note}, "
                            f"바닥 폭 {cup_obs.bottom_width_cm:.2f}cm 비대칭 {cup_obs.taper_asym_cm:.2f}cm"
                        ),
                    )
                elif obj_clean is not None and fp_clean is not None and simp_clean_px is not None:
                    objects[-1] = obj_clean
                    footprints_cm[p.track_id] = fp_clean
                    masks_px[p.track_id] = simp_clean_px
                    if axis_px_clean is not None:
                        grasp_axes_px[p.track_id] = [[round(float(ax), 1), round(float(ay), 1)] for ax, ay in axis_px_clean]
                    if shift_clean is not None:
                        grasp_center_shifts[p.track_id] = shift_clean
                latent_notes.append(
                    f"#{p.track_id} 색종이 겹침 컵 {overlap_mat} {overlap_cm2:.1f}cm²: {clean_note} → {cup_obs.posture} "
                    f"바닥 {cup_obs.bottom_xy_cm} 입구 {cup_obs.mouth_xy_cm} 불신={cup_obs.shape_untrusted}"
                )
            if cup_obs is not None:
                cup_observations[p.track_id] = cup_obs

            if p.valid_depth and mat == "plastic" and height_map_cm is not None and p.mask_nadir.size > 0:
                rim_info = find_rim_point_from_height_map(
                    height_map_cm,
                    p.mask_nadir,
                    world_xy_grid=(self.projector.x_z0_cm, self.projector.y_z0_cm),
                )
                if rim_info is not None and "world_xy_cm" in rim_info:
                    rx0, ry0 = rim_info["world_xy_cm"]
                    rh = float(rim_info.get("rim_height_cm", height_cm))
                    rx_corr, ry_corr = project_z0_xy_to_height_xy(rx0, ry0, rh, self.projector.c_rob)
                    rim_hints_cm[p.track_id] = [rx_corr, ry_corr]

        overlaps = _compute_footprint_overlaps(footprints_cm)
        batch = DetectionBatch(
            objects=objects,
            boxes_px=boxes_px,
            crops_bgr=crops_bgr,
            masks_px=masks_px,
            footprints_cm=footprints_cm,
            grasp_axes_px=grasp_axes_px,
            overlaps=overlaps,
            cup_observations=cup_observations,
            grasp_center_shifts=grasp_center_shifts,
            latent_results=latent_results,
            raw_material_evidence=raw_material_evidence,
            latent_notes=latent_notes,
            sheet_overlap_cm2=sheet_overlap_cm2,
            sheet_filter_notes=sheet_filter_notes,
            rim_hints_cm=rim_hints_cm,
        )
        debug["latent_results"] = latent_results
        return batch, debug

    def detect_batch(
        self,
        frame_bgr: np.ndarray,
        *,
        latent_classifier: Optional[Any] = None,
        latent_mode: str = "assist",
        fast_only: bool = False,
        mask_latent_crop: Optional[bool] = None,
        occupied_sheets: Optional[Set[str]] = None,
        arm_joints_deg: Optional[Sequence[Optional[float]]] = None,
        arm_busy: bool = False,
    ) -> DetectionBatch:
        """기존 LiveRibbonDetector.detect_frame()과 동일한 DetectionBatch 계약으로 검출 결과를 반환한다."""
        batch, _ = self._evaluate_scene(
            frame_bgr,
            latent_classifier=latent_classifier,
            latent_mode=latent_mode,
            fast_only=fast_only,
            mask_latent_crop=mask_latent_crop,
            occupied_sheets=occupied_sheets,
            arm_joints_deg=arm_joints_deg,
            arm_busy=arm_busy,
        )
        return batch

    def detect_objects(
        self,
        frame_bgr: np.ndarray,
        *,
        latent_classifier: Optional[Any] = None,
        latent_mode: str = "assist",
        fast_only: bool = False,
        mask_latent_crop: Optional[bool] = None,
    ) -> Tuple[List[DetectedObject], Dict[str, Any]]:
        """전단 Proposal -> P0/P1 재질·OOD·자세·시차 보정 -> DetectedObject 리스트 생성."""
        batch, debug = self._evaluate_scene(
            frame_bgr,
            latent_classifier=latent_classifier,
            latent_mode=latent_mode,
            fast_only=fast_only,
            mask_latent_crop=mask_latent_crop,
        )
        return batch.objects, debug

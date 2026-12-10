"""맞닿은 이종 물체 분할(`TouchingObjectSplitter`)·분할 검증(`LatentSplitVerifier`)·비닐 조각 병합(`VinylProposalMerger`).

`open_world_engine.py`에 절차형으로 붙어 있던 세 가지 책임을 단일 책임 클래스로 분리한다.

1. `TouchingObjectSplitter`
   - `watershed_split`: 거리 변환 + 높이/DINO 경계 마커 Watershed(기존 `_split_touching_component` 이동).
   - `carve_out`: 거대 YOLOE 덩어리 안에 포함된 독립 물체를 도려내는 Container Carve-Out(현실 임계로 완화).
   - `appearance_split`: 거대 단일 마스크(면적·장변 기준)를 고해상도 DINOv2 패치 토큰 2-군집으로
     외관이 다른 두 조각 후보로 나눈다(예: 맞닿은 종이 공 + 비닐 봉지).
2. `LatentSplitVerifier`: 조각별 잠재 분류 결과로 분할 유지/재병합을 결정한다(재질이 다르면 유지, 둘 다 비닐이면 재병합).
3. `VinylProposalMerger`: 인접·맞닿은 비닐 조각을 하나의 비닐 제안으로 병합한다(기존 `_merge_touching_vinyl_proposals` 이동).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

# 엔진 Proposal은 순환 import를 피하려고 타입 힌트로만 사용한다.
ClassifiedItem = Tuple[Any, str, float, Any]


@dataclass(frozen=True)
class SplitterConfig:
    """분할·병합 임계값(근거: `experiments/20261209_perception_drop_fix/` 실측, nadir 1px ≈ 0.0743cm)."""

    # Watershed(기존 값 유지: 2026-12-08 회귀 프레임에서 검증된 기본값)
    ws_min_peak_dist_px: int = 44
    ws_min_split_area_px: int = 2600
    # Container Carve-Out — 단일 컵(≈8892px)+내부 빨간 바닥(≈4339px)의 C자·도넛 오분할을 막기 위해
    # 컨테이너 최소 면적을 9500px(맞닿은 종이+비닐 ≈16345px)로 두고, 잔여 조각 볼록도(solidity) 하한을 강제한다.
    carve_min_container_px: int = 9500  # ≈52cm²
    carve_max_inner_ratio: float = 0.75
    carve_min_inner_conf: float = 0.18
    carve_min_remainder_px: int = 1500  # ≈8.3cm²
    carve_min_rem_solidity: float = 0.72
    carve_min_lab_diff: float = 18.0
    carve_min_height_diff_cm: float = 1.2
    # 거대 마스크 외관 분할 후보 조건(핸드오프 기준: 면적>=5500px 또는 장변>=13.5cm)
    giant_min_area_px: int = 5500
    giant_min_long_cm: float = 13.5
    dino_crop_long_px: int = 448  # 크롭 장변 448px → 32패치(14px) 해상도
    dino_fit_min_cov: float = 0.70  # 군집 학습에 쓰는 패치의 마스크 피복률 하한
    dino_assign_min_cov: float = 0.20
    max_center_cos: float = 0.975  # 두 군집 중심 코사인 유사도 상한(실측 단일 비닐 0.92~0.97, 종이+비닐 0.88~0.93)
    min_part_cm2: float = 10.0  # 조각 최소 면적(종이 공 최소 실측 ≈21cm²의 절반)
    min_part_coherence: float = 0.85  # 조각 최대 연결성분 비율(단일 봉지 테두리 군집 실측 0.65~0.86)
    # 잠재 분할 검증
    verify_min_part_prob: float = 0.30  # 조각별 최댓값 목표 재질 확률 하한(4클래스 균등 0.25 초과)
    # 비닐 병합
    merge_dilate_px: int = 9
    merge_close_px: int = 13
    merge_max_combined_area_px: int = 22000

    @classmethod
    def from_mapping(cls, data: Optional[Mapping[str, Any]]) -> "SplitterConfig":
        from ...perception.tuning import dataclass_from_mapping

        return dataclass_from_mapping(cls, data)


@dataclass
class SplitCandidate:
    """외관 분할 후보(잠재 분류 검증 전)."""

    parts: List[np.ndarray]
    method: str
    center_cos: float = 1.0
    coherence: Tuple[float, ...] = ()
    lab_delta: float = 0.0
    notes: Dict[str, Any] = field(default_factory=dict)


def _largest_cc(mask: np.ndarray) -> np.ndarray:
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return lbl == best


def _cc_coherence(mask: np.ndarray) -> float:
    total = int(mask.sum())
    if total == 0:
        return 0.0
    return float(_largest_cc(mask).sum()) / float(total)


class TouchingObjectSplitter:
    """맞닿은 물체 분할 후보 생성기(Watershed·Carve-Out·DINOv2 외관 2-군집)."""

    def __init__(
        self,
        config: Optional[SplitterConfig] = None,
        *,
        vit: Any = None,
        device: Any = None,
        cm_per_px: float = 0.0743,
    ) -> None:
        self.config = config or SplitterConfig()
        self.vit = vit
        self.device = device
        self.cm_per_px = float(cm_per_px)

    # ------------------------------------------------------------------ Watershed
    def watershed_split(
        self,
        comp_mask: np.ndarray,
        height_map: Optional[np.ndarray],
        dino_boundary: Optional[np.ndarray],
        *,
        min_peak_dist_px: Optional[int] = None,
        min_split_area_px: Optional[int] = None,
    ) -> List[np.ndarray]:
        return split_touching_component(
            comp_mask,
            height_map,
            dino_boundary,
            min_peak_dist_px=int(min_peak_dist_px if min_peak_dist_px is not None else self.config.ws_min_peak_dist_px),
            min_split_area_px=int(min_split_area_px if min_split_area_px is not None else self.config.ws_min_split_area_px),
        )

    # ------------------------------------------------------------------ Carve-Out
    def carve_out(
        self,
        container: np.ndarray,
        inner: np.ndarray,
        *,
        inner_conf: float,
        inner_h90: Optional[float],
        lab_nadir: np.ndarray,
        height_of: Callable[[np.ndarray], Optional[float]],
    ) -> Optional[np.ndarray]:
        """거대 덩어리(container) 안의 독립 물체(inner)를 도려낸 잔여 최대 연결성분을 반환(조건 불충족 시 None)."""
        cfg = self.config
        karea = int(container.sum())
        area = int(inner.sum())
        if karea < cfg.carve_min_container_px or area > cfg.carve_max_inner_ratio * karea:
            return None
        if float(inner_conf) < cfg.carve_min_inner_conf:
            return None
        rem_raw = container & (cv2.dilate(inner.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0)
        rem_clean = _largest_cc(rem_raw)
        rem_area = int(rem_clean.sum())
        if rem_area < cfg.carve_min_remainder_px:
            return None
        cnts, _ = cv2.findContours(rem_clean.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            hull_area = float(cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea))))
            if hull_area > 0.0 and (float(rem_area) / hull_area) < float(cfg.carve_min_rem_solidity):
                return None
        lab_diff = float(np.linalg.norm(np.median(lab_nadir[inner], axis=0) - np.median(lab_nadir[rem_clean], axis=0)))
        h_rem = height_of(rem_clean)
        h_diff = abs(float(inner_h90) - float(h_rem)) if (inner_h90 is not None and h_rem is not None) else 0.0
        if lab_diff >= cfg.carve_min_lab_diff or h_diff >= cfg.carve_min_height_diff_cm:
            return rem_clean
        return None

    # ------------------------------------------------------------------ 외관 분할
    def is_giant(self, mask: np.ndarray) -> bool:
        cfg = self.config
        area = int(mask.sum())
        if area < 2 * int(cfg.min_part_cm2 / max(self.cm_per_px ** 2, 1e-9)):
            return False
        if area >= cfg.giant_min_area_px:
            return True
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return False
        (_, _), (rw, rh), _ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
        return max(rw, rh) * self.cm_per_px >= cfg.giant_min_long_cm

    def _crop_tokens(
        self, nadir_bgr: np.ndarray, mask: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]]:
        if self.vit is None or self.device is None:
            return None
        import torch
        import torch.nn.functional as F

        from .anomaly_fg import IMAGENET_MEAN, IMAGENET_STD

        ps = 14
        ys, xs = np.where(mask)
        h, w = mask.shape
        x0, x1 = max(0, int(xs.min()) - 12), min(w, int(xs.max()) + 13)
        y0, y1 = max(0, int(ys.min()) - 12), min(h, int(ys.max()) + 13)
        crop = nadir_bgr[y0:y1, x0:x1]
        scale = float(self.config.dino_crop_long_px) / float(max(crop.shape[:2]))
        cw = max(ps * 2, int(round(crop.shape[1] * scale / ps)) * ps)
        ch = max(ps * 2, int(round(crop.shape[0] * scale / ps)) * ps)
        rs = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(np.ascontiguousarray(rs[:, :, ::-1]).astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        x = x.to(self.device)
        mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        with torch.inference_mode():
            toks = self.vit.forward_features((x - mean) / std)[0, 1:, :]
            toks = F.normalize(toks, dim=-1).float().cpu().numpy().reshape(ch // ps, cw // ps, -1)
        cov = cv2.resize(mask[y0:y1, x0:x1].astype(np.float32), (cw // ps, ch // ps), interpolation=cv2.INTER_AREA)
        return toks, cov, (x0, y0, x1, y1)

    def appearance_split(self, nadir_bgr: np.ndarray, mask: np.ndarray) -> Optional[SplitCandidate]:
        """DINOv2 패치 2-군집으로 외관이 다른 두 조각 후보를 만든다(검증은 `LatentSplitVerifier`)."""
        cfg = self.config
        if not self.is_giant(mask):
            return None
        got = self._crop_tokens(nadir_bgr, mask)
        if got is None:
            return None
        toks, cov, (x0, y0, x1, y1) = got
        fit_sel = cov >= cfg.dino_fit_min_cov
        if int(fit_sel.sum()) < 12:
            return None
        feats = toks[fit_sel].astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
        cv2.setRNGSeed(12345)
        _, _, centers = cv2.kmeans(feats, 2, None, crit, 6, cv2.KMEANS_PP_CENTERS)
        cen = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-6)
        center_cos = float(cen[0] @ cen[1])
        if center_cos > cfg.max_center_cos:
            return None
        # 패치별 소프트 점수(중심0 유사도 - 중심1 유사도)를 선형 보간해 경계를 매끄럽게 만든다.
        # macOS Accelerate BLAS matmul이 정상 입력에서도 허위 FP 경고를 내므로 국소 억제 + 비유한 값 방어
        with np.errstate(all="ignore"):
            score = toks.reshape(-1, toks.shape[-1]).astype(np.float64) @ cen.T.astype(np.float64)
        score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
        diff = (score[:, 0] - score[:, 1]).reshape(cov.shape).astype(np.float32)
        diff[cov < cfg.dino_assign_min_cov] = 0.0
        diff_up = cv2.resize(diff, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        sub = mask[y0:y1, x0:x1]
        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        raw_parts = []
        for sel in (diff_up > 0.0, diff_up <= 0.0):
            p = cv2.morphologyEx((sub & sel).astype(np.uint8), cv2.MORPH_OPEN, open_k) > 0
            raw_parts.append(p)
        coherence = tuple(round(_cc_coherence(p), 3) for p in raw_parts)
        cores = [_largest_cc(p) for p in raw_parts]
        if any(int(c.sum()) == 0 for c in cores):
            return None
        # 남는 화소(파편·경계)는 가장 가까운 핵심 조각에 배정해 원 마스크를 빠짐없이 분할한다.
        d0 = cv2.distanceTransform((~cores[0]).astype(np.uint8), cv2.DIST_L2, 5)
        d1 = cv2.distanceTransform((~cores[1]).astype(np.uint8), cv2.DIST_L2, 5)
        lab0 = sub & (d0 <= d1)
        lab1 = sub & (d0 > d1)
        parts_sub = [_largest_cc(lab0), _largest_cc(lab1)]
        min_px = cfg.min_part_cm2 / max(self.cm_per_px ** 2, 1e-9)
        if any(int(p.sum()) < min_px for p in parts_sub):
            return None
        if min(coherence) < cfg.min_part_coherence:
            return None
        parts: List[np.ndarray] = []
        for p in parts_sub:
            full = np.zeros_like(mask, dtype=bool)
            full[y0:y1, x0:x1] = p
            parts.append(full)
        lab = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_delta = float(np.linalg.norm(np.median(lab[parts[0]], axis=0) - np.median(lab[parts[1]], axis=0)))
        return SplitCandidate(
            parts=parts,
            method="dino_cluster",
            center_cos=round(center_cos, 4),
            coherence=coherence,
            lab_delta=round(lab_delta, 2),
        )


class LatentSplitVerifier:
    """조각별 잠재 분류 결과로 분할 유지 여부를 판정한다(재질이 다르면 유지, 같으면 재병합)."""

    TARGETS: Tuple[str, ...] = ("paper", "vinyl", "plastic")

    def __init__(self, config: Optional[SplitterConfig] = None) -> None:
        self.config = config or SplitterConfig()

    @classmethod
    def part_material(cls, lat: Any) -> Tuple[Optional[str], float]:
        """잠재 결과의 목표 재질 최댓값(OOD여도 확률 분포 기준)을 돌려준다."""
        if lat is None:
            return None, 0.0
        probs = getattr(lat, "probs_mat", None) or {}
        best, best_p = None, -1.0
        for k in cls.TARGETS:
            v = float(probs.get(k, 0.0))
            if v > best_p:
                best, best_p = k, v
        return best, max(0.0, best_p)

    def accept(self, part_latents: Sequence[Any]) -> Tuple[bool, str]:
        if len(part_latents) < 2 or any(l is None for l in part_latents):
            return False, "잠재 결과 없음"
        mats = [self.part_material(l) for l in part_latents]
        names = [m for m, _ in mats]
        probs = [p for _, p in mats]
        desc = ", ".join(f"{m}:{p:.2f}" for m, p in mats)
        if any(p < self.config.verify_min_part_prob for p in probs):
            return False, f"조각 확신 부족({desc})"
        if len(set(names)) < len(names):
            return False, f"동일 재질 재병합({desc})"
        return True, f"이종 재질 분할 유지({desc})"


class VinylProposalMerger:
    """인접·맞닿은 비닐 조각(`vinyl` & `not is_ood`)을 단일 비닐 제안으로 병합한다."""

    def __init__(self, config: Optional[SplitterConfig] = None) -> None:
        self.config = config or SplitterConfig()

    def merge(
        self,
        classified: List[ClassifiedItem],
        frame_shape: Tuple[int, int],
        *,
        mask_to_poly: Callable[[np.ndarray, int, int], Optional[Tuple[Tuple[int, int, int, int], List[List[float]]]]],
        proposal_factory: Callable[..., Any],
        work_mask: Optional[np.ndarray] = None,
        max_combined_area_px: Optional[int] = None,
    ) -> List[ClassifiedItem]:
        n = len(classified)
        if n <= 1:
            return classified
        max_area = int(max_combined_area_px if max_combined_area_px is not None else self.config.merge_max_combined_area_px)
        h_img, w_img = int(frame_shape[0]), int(frame_shape[1])
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.config.merge_dilate_px, self.config.merge_dilate_px))
        is_vinyl = [
            (mat == "vinyl" and lat is not None and not bool(getattr(lat, "is_ood", False)))
            for _p, mat, _mc, lat in classified
        ]
        dilated: List[Optional[np.ndarray]] = [
            cv2.dilate(p.mask_nadir.astype(np.uint8), dil_k) > 0 if (is_vinyl[i] and p.mask_nadir.size > 0) else None
            for i, (p, _m, _mc, _l) in enumerate(classified)
        ]
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            if not is_vinyl[i] or dilated[i] is None:
                continue
            for j in range(i + 1, n):
                if not is_vinyl[j] or dilated[j] is None:
                    continue
                ri, rj = _find(i), _find(j)
                if ri == rj:
                    continue
                if bool((dilated[i] & dilated[j]).any()):
                    area_sum = sum(classified[k][0].nadir_area_px for k in range(n) if _find(k) in (ri, rj))
                    if area_sum <= max_area:
                        parent[rj] = ri

        groups: Dict[int, List[int]] = {}
        for idx in range(n):
            groups.setdefault(_find(idx), []).append(idx)

        merged_out: List[ClassifiedItem] = []
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.config.merge_close_px, self.config.merge_close_px))
        for _root, idxs in groups.items():
            if len(idxs) == 1:
                merged_out.append(classified[idxs[0]])
                continue
            items = [classified[k] for k in idxs]
            merged_nadir = np.zeros_like(items[0][0].mask_nadir, dtype=bool)
            for p_k, _m, _mc, _l in items:
                merged_nadir |= p_k.mask_nadir
            bridged = cv2.morphologyEx(merged_nadir.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
            if work_mask is not None and work_mask.shape == bridged.shape:
                bridged &= work_mask
            poly_box = mask_to_poly(bridged, h_img, w_img)
            if poly_box is None:
                poly_box = (items[0][0].box_xyxy, items[0][0].mask_px)
            box_xyxy, mask_px_list = poly_box
            hs90 = [float(p_k.height_p90_cm) for p_k, _m, _mc, _l in items if p_k.height_p90_cm is not None]
            hs50 = [float(p_k.height_p50_cm) for p_k, _m, _mc, _l in items if p_k.height_p50_cm is not None]
            best_item = max(items, key=lambda it: it[2])
            base_p = items[0][0]
            merged_p = proposal_factory(
                track_id=base_p.track_id,
                box_xyxy=box_xyxy,
                mask_px=mask_px_list,
                mask_nadir=bridged,
                cue_source=base_p.cue_source,
                confidence=round(max(float(p_k.confidence) for p_k, _m, _mc, _l in items), 4),
                raw_material=base_p.raw_material,
                height_p90_cm=round(max(hs90), 2) if hs90 else None,
                height_p50_cm=round(max(hs50), 2) if hs50 else None,
                mat_mae_cm=base_p.mat_mae_cm,
                valid_depth=any(bool(p_k.valid_depth) for p_k, _m, _mc, _l in items),
                dino_peak=max(float(p_k.dino_peak) for p_k, _m, _mc, _l in items),
                nadir_area_px=int(merged_nadir.sum()),
            )
            merged_out.append((merged_p, "vinyl", round(max(it[2] for it in items), 4), best_item[3]))
        return merged_out


def split_touching_component(
    comp_mask: np.ndarray,
    height_map: Optional[np.ndarray],
    dino_boundary: Optional[np.ndarray],
    *,
    min_peak_dist_px: int = 44,
    min_split_area_px: int = 2600,
) -> List[np.ndarray]:
    """거리 변환 + 높이 피크 마커 Watershed로 맞닿은 두 물체를 분리한다(기존 엔진 함수 이동)."""
    area = int(comp_mask.sum())
    if area < min_split_area_px:
        return [comp_mask]

    comp_u8 = comp_mask.astype(np.uint8)
    dist = cv2.distanceTransform(comp_u8, cv2.DIST_L2, 5)
    score_map = dist / max(1.0, float(dist.max()))
    if height_map is not None:
        h_pos = np.clip(height_map, 0.0, 12.0) / 8.0
        score_map = 0.65 * score_map + 0.35 * h_pos
    if dino_boundary is not None:
        # DINOv2 패치 경계에서는 피크 점수를 눌러 다중 봉우리 분리를 강화한다.
        score_map = score_map * np.clip(1.0 - 0.55 * dino_boundary, 0.3, 1.0)
    score_smooth = cv2.GaussianBlur(score_map.astype(np.float32), (9, 9), 0.0)

    k_nms = 2 * int(min_peak_dist_px // 2) + 1
    local_max = score_smooth >= cv2.dilate(score_smooth, np.ones((k_nms, k_nms), np.float32)) - 1e-6
    peaks = local_max & comp_mask & (dist >= 10.0) & (score_smooth >= 0.40)
    # 1px 동률 고원이 생기지 않도록 작은 원으로 팽창해 인접 피크를 하나의 시드로 합친다.
    peaks_u8 = cv2.dilate(peaks.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n_peaks, peak_lbls = cv2.connectedComponents(peaks_u8)
    if n_peaks <= 2:  # 배경 + 1개 피크 -> 분할 불필요
        return [comp_mask]

    ys, xs = np.where(comp_mask)
    y0, y1 = max(0, int(ys.min()) - 4), min(comp_u8.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(comp_u8.shape[1], int(xs.max()) + 5)
    sub_mask = comp_u8[y0:y1, x0:x1]
    sub_dist = dist[y0:y1, x0:x1]
    norm_u8 = np.clip(255.0 * (1.0 - sub_dist / max(1.0, float(sub_dist.max()))), 0, 255).astype(np.uint8)
    ws_img = cv2.cvtColor(norm_u8, cv2.COLOR_GRAY2BGR)

    markers = np.zeros_like(sub_mask, dtype=np.int32)
    markers[sub_mask == 0] = 1  # 확정 배경
    for pid in range(1, n_peaks):
        pm = peak_lbls[y0:y1, x0:x1] == pid
        if pm.any():
            markers[pm] = pid + 1
    cv2.watershed(ws_img, markers)

    out_masks: List[np.ndarray] = []
    for pid in range(1, n_peaks):
        part_sub = (markers == (pid + 1)) & (sub_mask > 0)
        if int(part_sub.sum()) >= 160:
            full = np.zeros_like(comp_mask, dtype=bool)
            full[y0:y1, x0:x1] = part_sub
            out_masks.append(full)
    return out_masks if len(out_masks) >= 2 else [comp_mask]


def cm_per_nadir_px(projector: Any) -> float:
    """z=0 평면에서 nadir 1px의 실거리(cm). 가상 핀홀 fx=540 기준."""
    try:
        from ...perception.nadir_geometry import NADIR_FX

        return float(projector.c_rob[2]) / float(NADIR_FX)
    except Exception:
        return 0.0743


__all__ = [
    "SplitterConfig",
    "SplitCandidate",
    "TouchingObjectSplitter",
    "LatentSplitVerifier",
    "VinylProposalMerger",
    "split_touching_component",
    "cm_per_nadir_px",
]


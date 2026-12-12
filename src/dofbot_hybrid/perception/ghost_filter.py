"""평면 유령 제안 필터(`ProposalGhostFilter`)와 실행 상태 신뢰 정책(`RunStateTrustPolicy`).

유령 `other` 박스의 두 원인을 각각 단일 책임 클래스로 다룬다.

- 원인 A: 대시보드가 오래되었거나 끝난 `live_run_state.json`의 `occupied_sheets`를 그대로 넘겨
  빈 색종이를 '점유됨'으로 오인 → 빈 색종이/테이프 경계 마스크가 1차 필터를 통과.
  → `RunStateTrustPolicy`: 활성 단계 + 신선한 상태에서만 `occupied_sheets`를 신뢰한다.
- 원인 B: 약한 단서(`self_dino`·`dino_app`·저신뢰 `yoloe_pf`)가 만든 평평한 조각(베이스 투명판·흰 테이프·
  작업원 바깥 가장자리·빈 색종이)이 실물로 승격.
  → `ProposalGhostFilter`: 실측 특징(면적·로봇 베이스 거리·매트 대비 dE·에지·작업원 이탈 비율)으로 기각한다.

임계 근거: `experiments/20261209_perception_drop_fix/feat_rest/features.json`(실측 rest 31장, fast/full 264행)
및 `feat/features.json`(live 프레임). 실물 최솟값 대비 여유를 두었다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class GhostFilterConfig:
    """유령 판정 임계값(실측 근거는 모듈 docstring 참고)."""

    # 약한 단서 판정: yoloe 신뢰도는 엔진에서 max(raw, 0.35)로 올림되므로 0.35 이하 = 원 신뢰도 < 0.35
    weak_yoloe_max_conf: float = 0.35
    weak_cue_prefixes: Tuple[str, ...] = ("self_dino", "dino_app")
    # 실제 3D 물체 보호: 유효 깊이 + p90 높이 >= 1.0cm(색종이 FP 3단 필터의 `depth_3d_real`과 동일 기준)
    protect_min_height_cm: float = 1.0
    # G1 베이스 투명판/테이프 주변 조각: 유령 면적 1.5~5.7cm², 베이스 최소거리 7.2~8.6cm / 실물 최소 9.2cm, 8cm²
    base_fringe_max_area_cm2: float = 6.0
    base_fringe_max_rbase_cm: float = 9.0
    # G2 약한 대비: 유령 dE 3.7~19.2·에지 16~85 / 실물 dE 최소 58.9
    weak_contrast_max_de: float = 24.0
    weak_contrast_max_edge: float = 60.0
    # G3 작업원 바깥 가장자리 띠: 유령 이탈 비율 1.0 / 실물 0.0
    rim_outside_margin_cm: float = 2.5
    rim_outside_min_frac: float = 0.5
    rim_arc_min_frac: float = 0.6
    rim_thin_max_width_cm: float = 2.6
    # G4 빈 색종이: 색종이 겹침 >= 0.5 이고 색종이 자체 색과의 dE < 20
    blank_sheet_min_overlap: float = 0.5
    blank_sheet_max_de: float = 20.0
    mat_clean_dilate_px: int = 15

    @classmethod
    def from_mapping(cls, data: Optional[Mapping[str, Any]]) -> "GhostFilterConfig":
        from .tuning import dataclass_from_mapping

        return dataclass_from_mapping(cls, data)


@dataclass(frozen=True)
class GhostFeatures:
    area_cm2: float
    rbase_min_cm: float
    de_med: float
    edge_mean: float
    arc_out_frac: float
    rim_out_frac: float
    width_cm: float
    sheet_overlap: float
    sheet_de: float


class ProposalGhostFilter:
    """약한 단서가 만든 평면 유령 제안을 실측 특징으로 기각한다(실물 3D·고신뢰 YOLOE는 건드리지 않음)."""

    def __init__(self, projector: Any, config: Optional[GhostFilterConfig] = None) -> None:
        self.projector = projector
        self.config = config or GhostFilterConfig()
        from .object_splitter import cm_per_nadir_px

        self.cm_per_px = cm_per_nadir_px(projector)
        ax, ay = projector.arc_center
        self._arc_r = np.hypot(projector.x_z0_cm - float(ax), projector.y_z0_cm - float(ay)).astype(np.float32)
        self._r_base = np.hypot(projector.x_z0_cm, projector.y_z0_cm).astype(np.float32)

    # ------------------------------------------------------------------ 판정 대상
    def is_weak_cue(self, p: Any) -> bool:
        cue = str(getattr(p, "cue_source", "") or "")
        if any(cue.startswith(pref) for pref in self.config.weak_cue_prefixes):
            return True
        return cue.startswith("yoloe_pf") and float(getattr(p, "confidence", 1.0)) <= self.config.weak_yoloe_max_conf + 1e-6

    def is_protected_3d(self, p: Any) -> bool:
        h = getattr(p, "height_p90_cm", None)
        return bool(getattr(p, "valid_depth", False) and h is not None and float(h) >= self.config.protect_min_height_cm)

    # ------------------------------------------------------------------ 특징
    def _reference_colors(
        self, lab: np.ndarray, edge: np.ndarray, all_fg: np.ndarray
    ) -> Tuple[np.ndarray, float, Dict[str, np.ndarray]]:
        k = int(self.config.mat_clean_dilate_px)
        fg_dil = cv2.dilate(all_fg.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        clean = self.projector.work_mask & ~fg_dil & ~self.projector.sheet_union_mask
        if int(clean.sum()) < 50:
            clean = self.projector.work_mask & ~self.projector.sheet_union_mask
        mat_lab = np.median(lab[clean], axis=0)
        mat_edge = float(np.median(edge[clean]))
        sheet_lab: Dict[str, np.ndarray] = {}
        for name, sm in self.projector.sheet_masks.items():
            exposed = sm & ~fg_dil
            if int(exposed.sum()) >= 30:
                sheet_lab[name] = np.median(lab[exposed], axis=0)
        return mat_lab, mat_edge, sheet_lab

    @staticmethod
    def _de(lab_px: np.ndarray, ref: np.ndarray) -> float:
        d = lab_px - ref
        return float(np.median(np.sqrt((0.5 * d[:, 0]) ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)))

    def features(self, nadir_bgr: np.ndarray, proposals: Sequence[Any]) -> List[Optional[GhostFeatures]]:
        lab = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        edge = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        all_fg = np.zeros(self.projector.work_mask.shape, dtype=bool)
        for p in proposals:
            m = getattr(p, "mask_nadir", None)
            if m is not None and m.shape == all_fg.shape:
                all_fg |= m
        mat_lab, mat_edge, sheet_lab = self._reference_colors(lab, edge, all_fg)
        cm2 = self.cm_per_px ** 2
        out: List[Optional[GhostFeatures]] = []
        for p in proposals:
            m = getattr(p, "mask_nadir", None)
            if m is None or m.shape != all_fg.shape or int(m.sum()) == 0:
                out.append(None)
                continue
            lab_px = lab[m]
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            width_cm = 0.0
            if cnts:
                (_, _), (rw, rh), _ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
                width_cm = min(rw, rh) * self.cm_per_px
            area = int(m.sum())
            best_sheet, best_ov = None, 0.0
            for name, sm in self.projector.sheet_masks.items():
                ov = float((m & sm).sum()) / float(area)
                if ov > best_ov:
                    best_sheet, best_ov = name, ov
            sheet_de = self._de(lab_px, sheet_lab[best_sheet]) if (best_sheet in sheet_lab) else 999.0
            out.append(
                GhostFeatures(
                    area_cm2=round(area * cm2, 2),
                    rbase_min_cm=round(float(self._r_base[m].min()), 2),
                    de_med=round(self._de(lab_px, mat_lab), 1),
                    edge_mean=round(float(edge[m].mean()) - mat_edge, 1),
                    arc_out_frac=round(float((self._arc_r[m] > float(self.projector.arc_radius_cm)).mean()), 3),
                    rim_out_frac=round(
                        float(
                            (self._arc_r[m] > float(self.projector.arc_radius_cm) + self.config.rim_outside_margin_cm).mean()
                        ),
                        3,
                    ),
                    width_cm=round(width_cm, 2),
                    sheet_overlap=round(best_ov, 3),
                    sheet_de=round(sheet_de, 1),
                )
            )
        return out

    # ------------------------------------------------------------------ 판정
    def verdict(self, p: Any, f: Optional[GhostFeatures]) -> Optional[str]:
        """유령이면 기각 사유 문자열, 아니면 None."""
        if f is None or not self.is_weak_cue(p) or self.is_protected_3d(p):
            return None
        c = self.config
        if f.area_cm2 < c.base_fringe_max_area_cm2 and f.rbase_min_cm <= c.base_fringe_max_rbase_cm:
            return f"G1 베이스 주변 소형 조각(A={f.area_cm2}cm², r_base={f.rbase_min_cm}cm)"
        if f.de_med < c.weak_contrast_max_de and f.edge_mean < c.weak_contrast_max_edge:
            return f"G2 매트 대비 약함(dE={f.de_med}, edge={f.edge_mean})"
        if f.rim_out_frac >= c.rim_outside_min_frac or (
            f.arc_out_frac >= c.rim_arc_min_frac and f.width_cm < c.rim_thin_max_width_cm
        ):
            return f"G3 작업원 바깥 띠(out={f.arc_out_frac}, out+{c.rim_outside_margin_cm}={f.rim_out_frac}, w={f.width_cm}cm)"
        if f.sheet_overlap >= c.blank_sheet_min_overlap and f.sheet_de < c.blank_sheet_max_de:
            return f"G4 빈 색종이(겹침={f.sheet_overlap}, 색종이 dE={f.sheet_de})"
        return None

    def filter(self, nadir_bgr: np.ndarray, proposals: Sequence[Any]) -> Tuple[List[Any], List[str]]:
        feats = self.features(nadir_bgr, proposals)
        kept: List[Any] = []
        notes: List[str] = []
        for p, f in zip(proposals, feats):
            why = self.verdict(p, f)
            if why is None:
                kept.append(p)
            else:
                notes.append(f"유령 기각 #{getattr(p, 'track_id', '?')}({getattr(p, 'cue_source', '?')}): {why}")
        return kept, notes


@dataclass(frozen=True)
class RunStateTrustPolicy:
    """`live_run_state.json`의 `occupied_sheets`를 신뢰할지 결정한다.

    - 활성 단계(`scripts/run_real_round.py`가 쓰는 starting/detect/placed/missed)에서만 신뢰한다.
      `done`/`aborted`는 이미 끝난 판이므로, 그 사이 산포(scatter)·수동 정리로 색종이가 비었을 수 있다.
    - `max_age_s`: 1판 실측 소요 36.8s(2026-12-09 live_run_state.json `elapsed_s`) 대비 여유 있게 120s.
      그보다 오래된 상태는 실행기가 죽었거나 멈춘 것으로 보고 신뢰하지 않는다.
    - 연속 루프 상태(`continuous_loop_status.json`)가 산포 단계면 신뢰하지 않는다.
    """

    active_phases: Tuple[str, ...] = ("starting", "detect", "placed", "missed")
    max_age_s: float = 120.0

    def age_s(self, run_state: Mapping[str, Any], now_epoch: Optional[float] = None) -> Optional[float]:
        if run_state.get("age_s") is not None:
            try:
                return float(run_state["age_s"])
            except (TypeError, ValueError):
                return None
        ts = run_state.get("updated_at_epoch")
        if ts is None:
            return None
        try:
            return max(0.0, float(now_epoch if now_epoch is not None else time.time()) - float(ts))
        except (TypeError, ValueError):
            return None

    def trust_reason(
        self,
        run_state: Optional[Mapping[str, Any]],
        *,
        loop_status: Optional[Mapping[str, Any]] = None,
        now_epoch: Optional[float] = None,
    ) -> Tuple[bool, str]:
        if not run_state:
            return False, "실행 상태 없음"
        phase = str(run_state.get("phase") or "")
        if phase not in self.active_phases:
            return False, f"비활성 단계({phase or '없음'})"
        age = self.age_s(run_state, now_epoch)
        if age is None:
            return False, "갱신 시각 없음"
        if age > self.max_age_s:
            return False, f"오래된 상태({age:.0f}s>{self.max_age_s:.0f}s)"
        if loop_status:
            lphase = str(loop_status.get("phase") or loop_status.get("stage") or "")
            if "scatter" in lphase.lower():
                return False, f"산포 진행 중({lphase})"
        return True, f"활성 {phase}, {age:.0f}s 전 갱신"

    def occupied_sheets(
        self,
        run_state: Optional[Mapping[str, Any]],
        *,
        loop_status: Optional[Mapping[str, Any]] = None,
        now_epoch: Optional[float] = None,
    ) -> Optional[Set[str]]:
        ok, _ = self.trust_reason(run_state, loop_status=loop_status, now_epoch=now_epoch)
        if not ok or run_state is None:
            return None
        occ = set(str(s) for s in (run_state.get("occupied_sheets") or ()))
        return occ or None


__all__ = ["GhostFilterConfig", "GhostFeatures", "ProposalGhostFilter", "RunStateTrustPolicy"]

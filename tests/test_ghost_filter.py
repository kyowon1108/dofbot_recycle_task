"""`ProposalGhostFilter`·`RunStateTrustPolicy` 단위 테스트."""

import time
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from dofbot_hybrid.perception.ghost_filter import GhostFilterConfig, ProposalGhostFilter, RunStateTrustPolicy
from dofbot_hybrid.perception.nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector

_PJ = None


def _pj() -> VirtualNadirProjector:
    global _PJ
    if _PJ is None:
        _PJ = VirtualNadirProjector()
    return _PJ


def _uv(pj, x_cm, y_cm):
    # 투영식을 복제하지 않고 projector를 쓴다(2026-12-11 가상 직하방 창이 작업판 고정으로 바뀜, 보정과 무관).
    u, v = pj.robot_xy_to_nadir_px(np.array([[x_cm, y_cm]], dtype=float))[0]
    return int(round(u)), int(round(v))


def _disk_mask(pj, x_cm, y_cm, r_px):
    m = np.zeros((NADIR_H, NADIR_W), dtype=np.uint8)
    cv2.circle(m, _uv(pj, x_cm, y_cm), int(r_px), 1, -1)
    return m > 0


def _prop(mask, cue="self_dino", conf=0.5, valid_depth=False, h90=None, tid=1):
    return SimpleNamespace(
        track_id=tid,
        mask_nadir=mask,
        cue_source=cue,
        confidence=conf,
        valid_depth=valid_depth,
        height_p90_cm=h90,
    )


class TestRunStateTrustPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.p = RunStateTrustPolicy()
        self.now = 1_000_000.0

    def test_done_phase_is_not_trusted(self) -> None:
        st = {"phase": "done", "occupied_sheets": ["vinyl"], "updated_at_epoch": self.now - 2}
        self.assertIsNone(self.p.occupied_sheets(st, now_epoch=self.now))
        ok, why = self.p.trust_reason(st, now_epoch=self.now)
        self.assertFalse(ok)
        self.assertIn("비활성", why)

    def test_stale_active_state_is_not_trusted(self) -> None:
        st = {"phase": "detect", "occupied_sheets": ["vinyl"], "updated_at_epoch": self.now - 3600}
        self.assertIsNone(self.p.occupied_sheets(st, now_epoch=self.now))

    def test_fresh_active_state_is_trusted(self) -> None:
        st = {"phase": "placed", "occupied_sheets": ["vinyl", "paper"], "updated_at_epoch": self.now - 5}
        self.assertEqual(self.p.occupied_sheets(st, now_epoch=self.now), {"vinyl", "paper"})
        # 대시보드가 붙인 age_s를 우선 사용
        st2 = {"phase": "detect", "occupied_sheets": ["paper"], "age_s": 3.0}
        self.assertEqual(self.p.occupied_sheets(st2), {"paper"})

    def test_scatter_loop_and_empty_cases(self) -> None:
        st = {"phase": "detect", "occupied_sheets": ["vinyl"], "updated_at_epoch": self.now - 1}
        self.assertIsNone(self.p.occupied_sheets(st, loop_status={"phase": "scatter_1"}, now_epoch=self.now))
        self.assertIsNone(self.p.occupied_sheets(None))
        st_empty = {"phase": "detect", "occupied_sheets": [], "updated_at_epoch": self.now}
        self.assertIsNone(self.p.occupied_sheets(st_empty, now_epoch=self.now))
        st_no_ts = {"phase": "detect", "occupied_sheets": ["vinyl"]}
        self.assertIsNone(self.p.occupied_sheets(st_no_ts, now_epoch=time.time()))


class TestProposalGhostFilter(unittest.TestCase):
    def setUp(self) -> None:
        self.pj = _pj()
        self.gf = ProposalGhostFilter(self.pj)
        self.img = np.full((NADIR_H, NADIR_W, 3), (40, 45, 35), dtype=np.uint8)

    def _paint(self, mask, color):
        self.img[mask] = color

    def test_small_weak_fragment_near_base_is_rejected_g1(self) -> None:
        m = _disk_mask(self.pj, -3.4, 8.3, 10)  # ≈1.7cm², 베이스 거리 ≈8cm (실측 유령 위치)
        self._paint(m, (230, 230, 230))
        kept, notes = self.gf.filter(self.img, [_prop(m)])
        self.assertEqual(kept, [])
        self.assertIn("G1", notes[0])

    def test_high_confidence_yoloe_near_base_is_kept(self) -> None:
        m = _disk_mask(self.pj, -3.4, 8.3, 10)
        self._paint(m, (230, 230, 230))
        kept, _ = self.gf.filter(self.img, [_prop(m, cue="yoloe_pf", conf=0.82)])
        self.assertEqual(len(kept), 1)

    def test_low_contrast_weak_blob_is_rejected_g2(self) -> None:
        m = _disk_mask(self.pj, 6.0, 16.0, 30)  # 매트와 같은 색 → dE≈0
        kept, notes = self.gf.filter(self.img, [_prop(m, cue="yoloe_pf", conf=0.35)])
        self.assertEqual(kept, [])
        self.assertIn("G2", notes[0])

    def test_real_3d_object_is_protected_even_if_weak(self) -> None:
        m = _disk_mask(self.pj, -3.4, 8.3, 10)
        kept, _ = self.gf.filter(self.img, [_prop(m, valid_depth=True, h90=2.1)])
        self.assertEqual(len(kept), 1)

    def test_contrasting_weak_object_in_workspace_is_kept(self) -> None:
        m = _disk_mask(self.pj, -6.0, 17.0, 28)  # ≈13.5cm² 흰 종이 크기, 베이스에서 충분히 멂
        self._paint(m, (235, 235, 235))
        kept, notes = self.gf.filter(self.img, [_prop(m)])
        self.assertEqual(len(kept), 1, notes)

    def test_outside_arc_strip_is_rejected_g3(self) -> None:
        m = np.zeros((NADIR_H, NADIR_W), dtype=np.uint8)
        cv2.line(m, _uv(self.pj, 26.5, 5.0), _uv(self.pj, 26.5, 15.0), 1, 18)
        m = (m > 0) & self.pj.valid_fov_mask
        self.assertTrue(m.any())
        self._paint(m, (200, 200, 200))
        kept, notes = self.gf.filter(self.img, [_prop(m, cue="yoloe_pf", conf=0.35)])
        self.assertEqual(kept, [])
        self.assertIn("G3", notes[0])

    def test_config_mapping(self) -> None:
        cfg = GhostFilterConfig.from_mapping({"_basis": "x", "weak_cue_prefixes": ["self_dino"], "base_fringe_max_area_cm2": 5})
        self.assertEqual(cfg.weak_cue_prefixes, ("self_dino",))
        self.assertEqual(cfg.base_fringe_max_area_cm2, 5)


if __name__ == "__main__":
    unittest.main()

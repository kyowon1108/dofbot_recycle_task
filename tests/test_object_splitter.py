"""`TouchingObjectSplitter`·`LatentSplitVerifier`·`VinylProposalMerger` 및 엔진 분할 검증 통합 단위 테스트."""

import unittest
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dofbot_hybrid.perception import open_world_engine as owe
from dofbot_hybrid.perception.object_splitter import (
    LatentSplitVerifier,
    SplitterConfig,
    TouchingObjectSplitter,
    split_touching_component,
)


class _ColorPatchVit:
    """DINOv2 대역: 14px 패치 평균색을 토큰(3차원+상수)으로 돌려준다(외관이 다르면 토큰도 다름)."""

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.avg_pool2d(x, 14)  # (1, 3, h, w)
        toks = pooled.flatten(2).transpose(1, 2)  # (1, h*w, 3)
        toks = torch.cat([toks, torch.full_like(toks[..., :1], 0.5)], dim=-1)
        cls = torch.zeros_like(toks[:, :1, :])
        return torch.cat([cls, toks], dim=1)


def _lat(probs, ood=False):
    best = max(probs, key=probs.get)
    return SimpleNamespace(material=best, probs_mat=dict(probs), is_ood=ood, is_bg_fp=False)


class TestSplitterPrimitives(unittest.TestCase):
    def test_engine_alias_points_to_moved_function(self) -> None:
        self.assertIs(owe._split_touching_component, split_touching_component)

    def test_watershed_splits_two_touching_disks(self) -> None:
        m = np.zeros((300, 400), dtype=np.uint8)
        cv2.circle(m, (140, 150), 70, 1, -1)
        cv2.circle(m, (265, 150), 70, 1, -1)
        parts = TouchingObjectSplitter().watershed_split(m > 0, None, None)
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(int(p.sum()) > 9000 for p in parts))

    def test_carve_out_requires_appearance_or_height_difference(self) -> None:
        sp = TouchingObjectSplitter()
        container = np.zeros((300, 400), dtype=bool)
        container[60:240, 60:340] = True  # 50400px
        inner = np.zeros_like(container)
        inner[80:160, 80:170] = True  # 7200px
        lab = np.zeros((300, 400, 3), dtype=np.float32)
        lab[..., 0] = 60.0
        same = sp.carve_out(container, inner, inner_conf=0.5, inner_h90=None, lab_nadir=lab, height_of=lambda _m: None)
        self.assertIsNone(same)
        lab[inner, 0] = 200.0  # 밝은 종이 vs 어두운 덩어리
        rem = sp.carve_out(container, inner, inner_conf=0.5, inner_h90=None, lab_nadir=lab, height_of=lambda _m: None)
        self.assertIsNotNone(rem)
        self.assertFalse(bool((rem & inner).any()))
        # 신뢰도 하한 미만은 도려내지 않는다.
        self.assertIsNone(sp.carve_out(container, inner, inner_conf=0.1, inner_h90=None, lab_nadir=lab, height_of=lambda _m: None))

    def test_carve_out_blocks_single_cup_and_donut_c_shape(self) -> None:
        sp = TouchingObjectSplitter()
        lab = np.zeros((300, 400, 3), dtype=np.float32)
        lab[..., 0] = 220.0
        # 1) 단일 요플레 컵(면적 ~8800px < 9500) + 빨간 바닥(~4300px) -> 분할 금지
        cup = np.zeros((300, 400), dtype=bool)
        cup[100:195, 150:242] = True  # 8740px
        red_bottom = np.zeros_like(cup)
        red_bottom[112:178, 162:228] = True  # 4356px
        lab[red_bottom, 1] = 80.0
        self.assertIsNone(
            sp.carve_out(cup, red_bottom, inner_conf=0.55, inner_h90=None, lab_nadir=lab, height_of=lambda _m: None)
        )
        # 2) 컨테이너가 >= 9500px여도 중심 동심원으로 파먹어 도넛/C자(solidity < 0.72)가 되면 분할 금지
        big_cup = np.zeros((300, 400), dtype=np.uint8)
        cv2.circle(big_cup, (200, 150), 62, 1, -1)  # ~12070px
        inner_disc = np.zeros((300, 400), dtype=np.uint8)
        cv2.circle(inner_disc, (200, 150), 42, 1, -1)  # 정중앙 동심원 -> 링/C-자 잔여
        lab[inner_disc > 0, 1] = 85.0
        self.assertIsNone(
            sp.carve_out(big_cup > 0, inner_disc > 0, inner_conf=0.60, inner_h90=None, lab_nadir=lab, height_of=lambda _m: None)
        )

    def test_appearance_split_two_materials_vs_uniform(self) -> None:
        sp = TouchingObjectSplitter(vit=_ColorPatchVit(), device=torch.device("cpu"), cm_per_px=0.0743)
        img = np.full((440, 760, 3), (40, 45, 35), dtype=np.uint8)
        mask = np.zeros((440, 760), dtype=bool)
        mask[150:290, 200:520] = True  # 44800px ≈ 247cm² (거대)
        img[150:290, 200:360] = (235, 235, 235)  # 흰 종이
        img[150:290, 360:520] = (120, 160, 110)  # 비닐(탁한 초록)
        cand = sp.appearance_split(img, mask)
        self.assertIsNotNone(cand)
        self.assertEqual(len(cand.parts), 2)
        self.assertEqual(int(sum(int(p.sum()) for p in cand.parts)), int(mask.sum()))
        self.assertFalse(bool((cand.parts[0] & cand.parts[1]).any()))
        self.assertGreater(cand.lab_delta, 20.0)
        # 균일 외관이면 두 군집 중심이 같아 후보 없음
        img2 = np.full((440, 760, 3), (120, 160, 110), dtype=np.uint8)
        self.assertIsNone(sp.appearance_split(img2, mask))
        # 작은 마스크는 대상 아님
        small = np.zeros_like(mask)
        small[200:240, 300:340] = True
        self.assertIsNone(sp.appearance_split(img, small))

    def test_appearance_split_without_vit_returns_none(self) -> None:
        mask = np.zeros((440, 760), dtype=bool)
        mask[150:290, 200:520] = True
        self.assertIsNone(TouchingObjectSplitter().appearance_split(np.zeros((440, 760, 3), np.uint8), mask))


class TestLatentSplitVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.v = LatentSplitVerifier(SplitterConfig())

    def test_different_materials_kept_split(self) -> None:
        ok, why = self.v.accept([_lat({"vinyl": 0.58, "paper": 0.2, "plastic": 0.1, "other": 0.12}),
                                 _lat({"paper": 0.35, "vinyl": 0.3, "plastic": 0.15, "other": 0.2})])
        self.assertTrue(ok, why)

    def test_both_vinyl_rejoined(self) -> None:
        ok, why = self.v.accept([_lat({"vinyl": 0.6, "paper": 0.2, "plastic": 0.1, "other": 0.1}),
                                 _lat({"vinyl": 0.45, "paper": 0.3, "plastic": 0.1, "other": 0.15})])
        self.assertFalse(ok)
        self.assertIn("재병합", why)

    def test_low_confidence_part_rejected(self) -> None:
        ok, _ = self.v.accept([_lat({"vinyl": 0.6, "paper": 0.2, "plastic": 0.1, "other": 0.1}),
                               _lat({"paper": 0.22, "vinyl": 0.2, "plastic": 0.18, "other": 0.4}, ood=True)])
        self.assertFalse(ok)
        self.assertFalse(self.v.accept([None, None])[0])


class TestEngineVerifiedSplit(unittest.TestCase):
    def _backend(self):
        be = owe.OpenWorldTabletopBackend.__new__(owe.OpenWorldTabletopBackend)
        be.projector = SimpleNamespace(work_mask=np.ones((440, 760), dtype=bool))
        return be

    def _proposal(self, tid, box, mask=None):
        x1, y1, x2, y2 = box
        return owe.Proposal(
            track_id=tid,
            box_xyxy=box,
            mask_px=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            mask_nadir=mask if mask is not None else np.zeros((440, 760), dtype=bool),
            cue_source="yoloe_pf",
            confidence=0.7,
            nadir_area_px=1000,
        )

    def test_split_replaced_only_when_materials_differ(self) -> None:
        be = self._backend()
        frame = np.zeros((972, 1296, 3), dtype=np.uint8)
        frame[100:200, 100:200] = 255  # 왼쪽 조각 = 밝음(종이)
        whole = self._proposal(1, (100, 100, 300, 200))
        a = self._proposal(1, (100, 100, 200, 200))
        b = self._proposal(1, (200, 100, 300, 200))
        whole.split_alternatives = [a, b]
        other = self._proposal(2, (500, 500, 560, 560))

        class _Clf:
            preprocess_mode = "raw"

            def classify(self, crop):
                if float(crop.mean()) > 100:
                    return _lat({"paper": 0.5, "vinyl": 0.2, "plastic": 0.1, "other": 0.2})
                return _lat({"vinyl": 0.55, "paper": 0.2, "plastic": 0.1, "other": 0.15})

        out, notes = be._apply_verified_splits(frame, [whole, other], _Clf(), False)
        self.assertEqual(sorted(p.track_id for p in out), [1, 2, 3])
        self.assertTrue(all(p.split_alternatives is None for p in out))
        self.assertTrue(any("채택" in n for n in notes))

        class _SameClf(_Clf):
            def classify(self, crop):
                return _lat({"vinyl": 0.55, "paper": 0.2, "plastic": 0.1, "other": 0.15})

        whole.split_alternatives = [a, b]
        out2, notes2 = be._apply_verified_splits(frame, [whole, other], _SameClf(), False)
        self.assertEqual([p.track_id for p in out2], [1, 2])
        self.assertEqual(out2[0].box_xyxy, (100, 100, 300, 200))
        self.assertTrue(any("기각" in n for n in notes2))

    def test_no_classifier_keeps_proposals_untouched(self) -> None:
        be = self._backend()
        p = self._proposal(1, (0, 0, 10, 10))
        out, notes = be._apply_verified_splits(np.zeros((20, 20, 3), np.uint8), [p], None, False)
        self.assertIs(out[0], p)
        self.assertEqual(notes, [])


if __name__ == "__main__":
    unittest.main()

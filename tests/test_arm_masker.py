"""`RobotArmMasker`(FK 투영 + 베이스 연결 시각 보조) 단위 테스트."""

import unittest

import cv2
import numpy as np

from dofbot_hybrid.config import load_arm_limits
from dofbot_hybrid.perception.arm_masker import ArmMaskConfig, RobotArmMasker
from dofbot_hybrid.perception.nadir_geometry import NADIR_H, NADIR_W, VirtualNadirProjector


class _Shared:
    projector = None

    @classmethod
    def get(cls) -> VirtualNadirProjector:
        if cls.projector is None:
            cls.projector = VirtualNadirProjector()
        return cls.projector


def _world_to_nadir(pj: VirtualNadirProjector, x_cm: float, y_cm: float) -> tuple:
    # 투영식을 복제하지 않고 projector를 쓴다(2026-12-11 가상 직하방 창이 작업판 고정으로 바뀜, 보정과 무관).
    u, v = pj.robot_xy_to_nadir_px(np.array([[x_cm, y_cm]], dtype=float))[0]
    return int(round(u)), int(round(v))


class TestRobotArmMasker(unittest.TestCase):
    def setUp(self) -> None:
        self.pj = _Shared.get()
        self.masker = RobotArmMasker(self.pj)
        self.mat = np.full((NADIR_H, NADIR_W, 3), (40, 45, 35), dtype=np.uint8)  # 어두운 매트

    def test_fk_mask_reaching_pose_covers_tip_and_respects_fov(self) -> None:
        # 앞쪽(0, 18cm) 바닥 근처로 뻗은 자세 → 마스크가 손끝 근처를 덮고 유효 시야 밖으로 나가지 않는다.
        from dofbot_hybrid.kinematics import solve_continuous_pitch

        sol = solve_continuous_pitch(0.0, 18.0, 3.0, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(sol)
        fk = self.masker.fk_mask(sol.servo_deg)
        self.assertTrue(fk.any())
        self.assertFalse(bool((fk & ~self.pj.valid_fov_mask).any()))
        u, v = _world_to_nadir(self.pj, 0.0, 18.0)
        self.assertTrue(bool(fk[v, u]), "손끝 바로 아래가 팔 마스크에 포함되어야 함")
        # 손끝에서 10cm 이상 떨어진 왼쪽 앞 매트는 포함되지 않는다.
        u2, v2 = _world_to_nadir(self.pj, -14.0, 20.0)
        self.assertFalse(bool(fk[v2, u2]))

    def test_fisheye_gripper_projection_changes_with_finger_angle(self) -> None:
        from dofbot_hybrid.kinematics import solve_continuous_pitch

        sol = solve_continuous_pitch(0.0, 18.0, 3.0, profile="conservative", gripper_deg=120.0)
        self.assertIsNotNone(sol)
        q = list(sol.servo_deg)
        pinched = self.masker.gripper_silhouette(q, fisheye=True)
        q[-1] = load_arm_limits()["park_pose_deg"][-1]
        opened = self.masker.gripper_silhouette(q, fisheye=True)
        self.assertEqual(opened.core.shape, (self.pj.img_h, self.pj.img_w))
        self.assertTrue(opened.core.any())
        self.assertTrue(np.any(opened.core ^ pinched.core))
        self.assertFalse(np.any(opened.core & ~opened.padded))

    def test_build_with_joints_reports_fk_source_and_overlap(self) -> None:
        park = [float(v) for v in load_arm_limits()["park_pose_deg"]]
        res = self.masker.build(self.mat, arm_joints_deg=park, arm_busy=True)
        self.assertTrue(res.arm_busy)
        self.assertIn("fk", res.source)
        self.assertAlmostEqual(res.overlap_ratio(res.mask), 1.0, places=6)
        self.assertEqual(res.overlap_ratio(np.zeros_like(res.mask)), 0.0)

    def test_invalid_joints_fall_back_to_visual_with_note(self) -> None:
        res = self.masker.build(self.mat, arm_joints_deg=[None, 90, 90, 90, 90, 40], arm_busy=False)
        self.assertFalse(res.fk_mask.any())
        self.assertTrue(any("무효" in n for n in res.notes))

    def test_visual_mask_ignores_green_blob_not_connected_to_base(self) -> None:
        img = self.mat.copy()
        # 베이스에서 멀리 떨어진 초록 물체(초록 라벨 병·비닐 가정) → 시작점이 없어 절대 지우지 않는다.
        u, v = _world_to_nadir(self.pj, -12.0, 20.0)
        cv2.circle(img, (u, v), 25, (130, 200, 20), -1)
        vis = self.masker.visual_mask(img)
        self.assertFalse(vis.any())

    def test_visual_mask_follows_green_chain_from_base(self) -> None:
        img = self.mat.copy()
        # 베이스 구역에서 앞으로 뻗은 초록 브래킷 띠(약 3×14cm) → 베이스 연결 사슬로 마스킹
        p0 = _world_to_nadir(self.pj, 0.0, 5.0)
        p1 = _world_to_nadir(self.pj, 0.0, 19.0)
        cv2.line(img, p0, p1, (130, 200, 20), 40)
        vis = self.masker.visual_mask(img)
        self.assertTrue(vis.any())
        u, v = _world_to_nadir(self.pj, 0.0, 16.0)
        self.assertTrue(bool(vis[v, u]))
        # 띠에서 멀리 떨어진 곳은 포함하지 않는다.
        u2, v2 = _world_to_nadir(self.pj, 14.0, 18.0)
        self.assertFalse(bool(vis[v2, u2]))

    def test_config_from_mapping_ignores_basis_keys(self) -> None:
        cfg = ArmMaskConfig.from_mapping({"_basis": "x", "latency_margin_cm": 2.0, "unknown": 1})
        self.assertEqual(cfg.latency_margin_cm, 2.0)
        self.assertEqual(cfg.link_half_width_cm, ArmMaskConfig().link_half_width_cm)


if __name__ == "__main__":
    unittest.main()

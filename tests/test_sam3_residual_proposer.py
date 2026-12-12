"""SAM3 잔여 제안기: 설정 검증과 원격 윤곽 → Nadir 마스크 변환(모델·네트워크 없이)."""
import numpy as np
import pytest

from dofbot_hybrid.perception.sam3_proposer import Sam3TextProposer
from dofbot_hybrid.perception.yolo_clip_backend import load_yolo_clip_config


class _IdentityProjector:
    def fisheye_pts_to_nadir(self, pts):
        return np.asarray(pts, dtype=float)


def _proposer(polys):
    p = Sam3TextProposer.__new__(Sam3TextProposer)
    p.prompt, p.min_area_px, p.max_area_px, p.min_work_frac, p.min_deadline_s = "object", 50, 5000, 0.45, 4.0
    p.segment_polys = lambda frame: (polys, 12.0)
    return p


def test_remote_polys_become_clipped_nadir_masks_and_filter_area():
    work = np.zeros((200, 200), dtype=bool)
    work[:, :150] = True
    big = np.array([[10, 10], [60, 10], [60, 60], [10, 60]], float)       # 50x50 → 통과
    tiny = np.array([[100, 100], [103, 100], [103, 103], [100, 103]], float)  # 면적 부족 → 제외
    outside = np.array([[160, 10], [195, 10], [195, 60], [160, 60]], float)  # 작업창 밖 → 제외
    out, ms = _proposer([(0.9, big), (0.8, tiny), (0.7, outside)]).propose_frame(
        np.zeros((200, 200, 3), np.uint8), _IdentityProjector(), work)
    assert ms == 12.0 and len(out) == 1
    assert out[0].cls_name == "sam3:object" and out[0].confidence == pytest.approx(0.9)
    assert out[0].mask_nadir.shape == work.shape and out[0].area_px > 2000


def test_deadline_shortage_raises_so_caller_falls_back_to_yoloe():
    import time
    with pytest.raises(TimeoutError):
        _proposer([]).propose_frame(np.zeros((10, 10, 3), np.uint8), _IdentityProjector(), np.ones((10, 10), bool),
                                    deadline_monotonic=time.monotonic() + 1.0)


def test_config_reads_residual_proposer_and_rejects_unknown():
    cfg = load_yolo_clip_config()
    assert cfg.residual_proposer in ("yoloe", "sam3")
    assert "_basis" not in cfg.sam3
    with pytest.raises(ValueError):
        load_yolo_clip_config({"yolo_clip_fastpath": {"enabled": True, "residual_proposer": "grounding_dino"}})

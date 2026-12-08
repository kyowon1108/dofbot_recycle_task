"""DINOv2 16x16 밀집 패치 토큰 기반 물체 구조·자세·접촉 어포던스 헤드."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MATERIALS: Tuple[str, ...] = ("paper", "vinyl", "plastic", "other")
STRUCTURES: Tuple[str, ...] = ("hollow_rimmed", "solid_rigid", "deformable")
POSTURES: Tuple[str, ...] = ("mound_flat", "standing_cyl", "lying_cyl", "cup_upright_inv", "cup_lying")


@dataclass(frozen=True)
class DenseAffordanceOutput:
    """밀집 패치 헤드 추론 결과."""

    material: str
    structure: str
    posture: str
    probs_mat: Dict[str, float]
    probs_struct: Dict[str, float]
    probs_pos: Dict[str, float]
    grasp_point_px: Optional[Tuple[float, float]]
    pull_point_px: Optional[Tuple[float, float]]
    grasp_heatmap: np.ndarray
    pull_heatmap: np.ndarray


class DensePatchAffordanceHead(nn.Module):
    """DINOv2 ViT-S/14의 16x16 패치 토큰(`[B, 256, 384]` 또는 `[B, H_p, W_p, 384]`)을 받아
    재질(4)·물리 구조(3)·자세(5) 및 16x16 파지/당김 접촉 히트맵(2채널)을 동시에 예측하는 경량 헤드."""

    def __init__(self, embed_dim: int = 384, hidden_dim: int = 192, dropout: float = 0.15) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)

        self.spatial_conv = nn.Sequential(
            nn.Conv2d(self.embed_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.GroupNorm(8, self.hidden_dim),
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.affordance_head = nn.Conv2d(self.hidden_dim, 2, kernel_size=1)

        fused_dim = self.embed_dim * 2 + self.hidden_dim
        self.cls_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.material_head = nn.Linear(self.hidden_dim, len(MATERIALS))
        self.structure_head = nn.Linear(self.hidden_dim, len(STRUCTURES))
        self.posture_head = nn.Linear(self.hidden_dim, len(POSTURES))

    def _to_grid(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim == 4:
            if patch_tokens.shape[-1] == self.embed_dim:
                return patch_tokens.permute(0, 3, 1, 2).contiguous()
            return patch_tokens.contiguous()
        if patch_tokens.ndim != 3:
            raise ValueError(f"patch_tokens 차원 오류: shape={tuple(patch_tokens.shape)}")
        bsz, n_tok, dim = patch_tokens.shape
        if dim != self.embed_dim:
            raise ValueError(f"embed_dim 불일치: 기대 {self.embed_dim}, 입력 {dim}")
        side = int(round(math.sqrt(n_tok)))
        if side * side != n_tok:
            raise ValueError(f"정사각 패치 개수가 아님: n_tok={n_tok}")
        return patch_tokens.transpose(1, 2).reshape(bsz, dim, side, side).contiguous()

    def forward(
        self,
        patch_tokens: torch.Tensor,
        cls_token: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        grid = self._to_grid(patch_tokens)
        spatial_feat = self.spatial_conv(grid)
        affordance_maps = self.affordance_head(spatial_feat)

        mean_patch = grid.mean(dim=(2, 3))
        mean_spatial = spatial_feat.mean(dim=(2, 3))
        if cls_token is None:
            cls_token = mean_patch
        fused = torch.cat([cls_token, mean_patch, mean_spatial], dim=-1)
        hidden = self.cls_proj(fused)
        return {
            "material_logits": self.material_head(hidden),
            "structure_logits": self.structure_head(hidden),
            "posture_logits": self.posture_head(hidden),
            "affordance_maps": affordance_maps,
        }


def extract_top_point(
    heatmap_2d: Sequence[Sequence[float]] | np.ndarray | torch.Tensor,
    bbox_xyxy: Sequence[float],
) -> Optional[Tuple[float, float]]:
    """패치 그리드(예: 16x16) 최고 응답 패치 중심을 원본/크롭 `bbox_xyxy` 좌표계 `(u, v)`로 변환한다."""
    arr = heatmap_2d.detach().float().cpu().numpy() if isinstance(heatmap_2d, torch.Tensor) else np.asarray(heatmap_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0 or len(bbox_xyxy) != 4:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    if x2 <= x1 or y2 <= y1:
        return None
    gy, gx = arr.shape
    flat_idx = int(np.argmax(arr))
    py, px = divmod(flat_idx, gx)
    u = x1 + ((px + 0.5) / float(gx)) * (x2 - x1)
    v = y1 + ((py + 0.5) / float(gy)) * (y2 - y1)
    return (round(float(u), 2), round(float(v), 2))


def decode_dense_outputs(
    outputs: Dict[str, torch.Tensor],
    bbox_xyxy: Sequence[float],
    index: int = 0,
) -> DenseAffordanceOutput:
    """단일 배치 원소에 대한 `DensePatchAffordanceHead` 로짓을 해석해 구조화된 예측으로 바꾼다."""
    mat_probs = F.softmax(outputs["material_logits"][index], dim=-1).detach().cpu().numpy()
    str_probs = F.softmax(outputs["structure_logits"][index], dim=-1).detach().cpu().numpy()
    pos_probs = F.softmax(outputs["posture_logits"][index], dim=-1).detach().cpu().numpy()
    aff = torch.sigmoid(outputs["affordance_maps"][index]).detach().cpu().numpy()

    mat_idx = int(np.argmax(mat_probs))
    str_idx = int(np.argmax(str_probs))
    pos_idx = int(np.argmax(pos_probs))
    grasp_hm = aff[0]
    pull_hm = aff[1]
    return DenseAffordanceOutput(
        material=MATERIALS[mat_idx],
        structure=STRUCTURES[str_idx],
        posture=POSTURES[pos_idx],
        probs_mat={m: round(float(mat_probs[i]), 5) for i, m in enumerate(MATERIALS)},
        probs_struct={s: round(float(str_probs[i]), 5) for i, s in enumerate(STRUCTURES)},
        probs_pos={p: round(float(pos_probs[i]), 5) for i, p in enumerate(POSTURES)},
        grasp_point_px=extract_top_point(grasp_hm, bbox_xyxy),
        pull_point_px=extract_top_point(pull_hm, bbox_xyxy),
        grasp_heatmap=grasp_hm,
        pull_heatmap=pull_hm,
    )

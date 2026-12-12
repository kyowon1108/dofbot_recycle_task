"""CLIP 교정 기억: CLIP이 틀린 물체 크롭을 정답 라벨 폴더에 넣어 두면, 다음부터 닮은 크롭은 그 라벨을 쓴다.

2026-12-12 사용자 지시: "task2 물체를 다양하게 가져올테니 CLIP이 틀리는거마다 고치게". 학습 없이 CLIP 이미지 임베딩의
최근접 예시(코사인 유사도)로 판정을 덮는다. 폴더 구조: `<root>/<label>/*.jpg` (label = paper·vinyl·plastic·not_object).
파일을 추가하면 다음 판정부터 바로 반영된다(파일 경로·수정 시각으로 캐시).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class CorrectionMatch:
    """교정 기억 조회 결과."""

    label: str
    cos: float
    runner_up_cos: float
    example: str


class ClipCorrectionMemory:
    """`<root>/<label>/` 크롭 예시의 CLIP 임베딩과 새 크롭 임베딩을 비교한다."""

    def __init__(
        self,
        root: Path,
        labels: Sequence[str],
        *,
        min_cos: float,
        min_margin: float,
        embed_fn: Callable[[List[np.ndarray]], Optional[np.ndarray]],
    ) -> None:
        self.root = Path(root)
        self.labels = tuple(str(x) for x in labels)
        self.min_cos = float(min_cos)
        self.min_margin = float(min_margin)
        self._embed_fn = embed_fn
        self._cache: Dict[Tuple[str, float], Tuple[str, np.ndarray]] = {}

    def _scan(self) -> List[Tuple[str, Path, float]]:
        out: List[Tuple[str, Path, float]] = []
        for label in self.labels:
            d = self.root / label
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                # macOS가 exFAT에 만드는 AppleDouble(._*)은 이미지가 아니다.
                if p.name.startswith("._") or p.suffix.lower() not in _IMAGE_SUFFIXES:
                    continue
                out.append((label, p, p.stat().st_mtime))
        return out

    def refresh(self) -> int:
        """새로 추가·수정된 예시만 임베딩한다. 반환: 기억 중인 예시 수."""
        files = self._scan()
        live = {(str(p), mt) for _, p, mt in files}
        self._cache = {k: v for k, v in self._cache.items() if k in live}
        todo = [(label, p, mt) for label, p, mt in files if (str(p), mt) not in self._cache]
        if todo:
            imgs, keep = [], []
            for label, p, mt in todo:
                img = cv2.imread(str(p))
                if img is None or not img.size:
                    LOGGER.warning("CLIP 교정 기억: 읽지 못한 예시 %s", p)
                    continue
                imgs.append(img)
                keep.append((label, p, mt))
            emb = self._embed_fn(imgs) if imgs else None
            if emb is not None:
                for (label, p, mt), e in zip(keep, np.asarray(emb, dtype=np.float32)):
                    self._cache[(str(p), mt)] = (label, e / max(float(np.linalg.norm(e)), 1e-8))
        return len(self._cache)

    def lookup(self, emb: Optional[np.ndarray]) -> Optional[CorrectionMatch]:
        """가장 닮은 예시가 `min_cos` 이상이고 다른 라벨 최고값보다 `min_margin` 이상 높으면 그 라벨을 준다."""
        if emb is None or not self._cache:
            return None
        q = np.asarray(emb, dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        best: Dict[str, Tuple[float, str]] = {}
        for path, (label, e) in ((k[0], v) for k, v in self._cache.items()):
            c = float(np.dot(q, e))
            if label not in best or c > best[label][0]:
                best[label] = (c, path)
        ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)
        label, (cos, path) = ranked[0]
        runner = ranked[1][1][0] if len(ranked) > 1 else -1.0
        if cos < self.min_cos or cos - runner < self.min_margin:
            return None
        return CorrectionMatch(label=label, cos=cos, runner_up_cos=runner, example=Path(path).name)

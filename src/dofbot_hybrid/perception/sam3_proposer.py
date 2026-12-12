"""SAM3 텍스트 프롬프트 잔여 물체 제안기 (Test2 `yolo_clip` 보조 검출).

YOLO 1차가 놓친 물체를 SAM3("object" 한 단어)로 찾아 Virtual Nadir 마스크(`RawYoloeMask`)로 돌려준다.
YOLOE 제안기와 같은 출력 형식이라 뒤 단계(빈 색종이 차단·YOLO 중복 제거·CLIP 재질·3D 맞춤)는 그대로 쓴다.

근거(2026-12-12 실기 사진 2장, 팔 이동 없음):
- YOLOE는 세운 피크닉 종이팩을 윗면·옆면 두 조각으로 나눴고, 투명 비닐·구긴 종이는 YOLO가 놓쳤다.
- SAM3는 원본 어안 프레임에서 매트 위 물체 5/5, 5/5를 한 덩어리로 분할했다(세운 팩 포함).
- 맥북 MPS 추론: fp32 3.1~3.2초, fp16 2.5~2.9초(결과 동일), 입력 1008 고정(작게 하면 위치 임베딩 오류).
SAM3가 붙인 이름("crumpled paper" 등)은 재질 판정에 쓰지 않는다(실측 오답 다수). 재질은 CLIP이 정한다.

원격 모드(`endpoint`): diglab-ub22(RTX 4070 Ti, Tailscale)의 `tools/sam3_remote/sam3_server.py`에 JPEG를 보내 윤곽만 받는다.
2026-12-12 실측 왕복 0.66초(GPU 추론 0.2초) vs 맥북 MPS 2.7초. 원격 실패 시 로컬 MPS SAM3(지연 로드)로, 그것도 실패하면
호출자가 YOLOE로 폴백한다.

원격 후보 여러 개(`endpoints`, 2026-12-13 사용자 지시 "L4 빌려서 사용하고 둘 다 선택지로"):
- 생성할 때 후보를 적힌 순서대로 `/health`에 물어 처음 응답한 서버를 쓴다(`probe_timeout_s`).
- 아무도 응답하지 않으면 원격을 쓰지 않고 바로 로컬로 간다. 꺼진 서버가 접속을 거절하지 않고 매달리면
  호출마다 `remote_timeout_s`(3초)를 기다리게 되기 때문이다(2026-12-13 실측: 꺼진 diglab 주소 3회 모두 제한 시간까지 무응답).
- 쓰던 서버가 호출 중 실패하면 나머지 후보를 물어 살아 있는 쪽으로 한 번 더 보낸다. 그것도 안 되면 그 호출은 로컬로 가고,
  원격은 `reprobe_interval_s` 동안 건너뛴 뒤 다음 호출에서 후보를 다시 묻는다(터널을 늦게 열어도 이때 붙는다).
- 원격이 실패한 뒤 판 마감까지 `min_deadline_s`가 안 남았으면 더 기다리지 않고 TimeoutError를 낸다(호출자가 YOLOE로 폴백).
`endpoints`를 주지 않으면 `endpoint` 하나만 쓰는 기존 동작 그대로다(상태 확인·재확인·마감 검사 없음).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .yoloe_sam_backend import RawYoloeMask

LOGGER = logging.getLogger(__name__)


class Sam3TextProposer:
    """원본 어안 프레임에 SAM3를 돌리고 윤곽을 Virtual Nadir 마스크로 옮긴다."""

    def __init__(
        self,
        model_dir: str,
        *,
        endpoint: Optional[str] = None,
        endpoints: Optional[Sequence[str]] = None,
        probe_timeout_s: float = 1.5,
        reprobe_interval_s: float = 60.0,
        remote_timeout_s: float = 3.0,
        local_fallback: bool = True,
        prompt: str = "object",
        score_threshold: float = 0.4,
        mask_threshold: float = 0.5,
        dtype: str = "float16",
        device: Optional[str] = None,
        min_area_px: int = 200,
        max_area_px: int = 26000,
        min_work_frac: float = 0.45,
        min_deadline_s: float = 4.0,
    ) -> None:
        self.model_dir = str(model_dir)
        self.endpoint = (str(endpoint).rstrip("/") if endpoint else None)
        if isinstance(endpoints, str):  # 설정에 목록 대신 문자열 하나를 적은 경우
            endpoints = [endpoints]
        self.endpoint_candidates: List[str] = [str(e).rstrip("/") for e in (endpoints or []) if e]
        self.probe_timeout_s = float(probe_timeout_s)
        self.reprobe_interval_s = float(reprobe_interval_s)
        self._reprobe_at = 0.0  # 이 시각(monotonic) 전에는 원격 후보를 다시 묻지 않는다
        self._call_deadline: Optional[float] = None  # propose_frame이 넘긴 판 마감(monotonic)
        self.remote_timeout_s = float(remote_timeout_s)
        self.local_fallback = bool(local_fallback)
        if self.endpoint_candidates:
            self.endpoint = self._first_alive(self.endpoint_candidates)
            if self.endpoint is None:
                if not self.local_fallback:
                    raise ConnectionError(f"SAM3 원격 후보가 모두 응답하지 않음: {self.endpoint_candidates}")
                LOGGER.warning("SAM3 원격 후보가 모두 응답하지 않음 → 로컬 MPS 사용: %s", self.endpoint_candidates)
                self._reprobe_at = time.monotonic() + self.reprobe_interval_s
            else:
                LOGGER.info("SAM3 원격 서버 선택: %s", self.endpoint)
        self._dtype_name = str(dtype)
        self._device_pref = device
        self.model = None
        self.processor = None
        self.last_backend = ""
        if self.endpoint is None:
            self._load_local()
        self.prompt = str(prompt)
        self.score_threshold = float(score_threshold)
        self.mask_threshold = float(mask_threshold)
        self.min_area_px = int(min_area_px)
        self.max_area_px = int(max_area_px)
        self.min_work_frac = float(min_work_frac)
        self.min_deadline_s = float(min_deadline_s)

    def _load_local(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import Sam3Model, Sam3Processor

        path = Path(self.model_dir)
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"SAM3 가중치 없음: {path}")
        self._torch = torch
        self.device = self._device_pref or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = getattr(torch, self._dtype_name) if self.device != "cpu" else torch.float32
        self.processor = Sam3Processor.from_pretrained(str(path))
        self.model = Sam3Model.from_pretrained(str(path), torch_dtype=self.dtype).to(self.device).eval()

    def _is_alive(self, endpoint: str) -> bool:
        """`/health`가 `probe_timeout_s` 안에 200으로 답하면 살아 있다고 본다."""
        import urllib.request

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"{endpoint}/health", timeout=self.probe_timeout_s) as resp:
                return int(resp.status) == 200
        except Exception:
            return False

    def _first_alive(self, candidates: Sequence[str]) -> Optional[str]:
        for cand in candidates:
            if self._is_alive(cand):
                return cand
        return None

    def _segment_remote(self, frame_bgr: np.ndarray) -> List[Tuple[float, np.ndarray]]:
        import json
        import urllib.parse
        import urllib.request

        ok, jpg = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError("JPEG 인코딩 실패")
        q = urllib.parse.urlencode(
            {"prompt": self.prompt, "threshold": self.score_threshold, "mask_threshold": self.mask_threshold}
        )
        req = urllib.request.Request(
            f"{self.endpoint}/segment?{q}", data=jpg.tobytes(), headers={"Content-Type": "image/jpeg"}, method="POST"
        )
        # Tailscale 주소는 프록시를 거치지 않는다.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.remote_timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [(float(it["score"]), np.asarray(it["poly"], dtype=np.float64)) for it in data.get("items", [])]

    def _too_late(self) -> bool:
        """판 마감까지 `min_deadline_s`가 안 남았는가(마감을 모르면 False)."""
        return self._call_deadline is not None and (float(self._call_deadline) - time.monotonic()) <= self.min_deadline_s

    def _done_remote(self, polys: List[Tuple[float, np.ndarray]], t0: float):
        self.last_backend = "remote"
        return polys, round((time.perf_counter() - t0) * 1000.0, 1)

    def segment_polys(self, frame_bgr: np.ndarray) -> Tuple[List[Tuple[float, np.ndarray]], float]:
        """원본 프레임 → [(점수, 원본 픽셀 윤곽 (N,2))], 소요 ms. 원격 우선, 실패 시 로컬."""
        t0 = time.perf_counter()
        multi = bool(self.endpoint_candidates)
        if multi and self.endpoint is None and time.monotonic() >= self._reprobe_at:
            self.endpoint = self._first_alive(self.endpoint_candidates)
            if self.endpoint is None:
                self._reprobe_at = time.monotonic() + self.reprobe_interval_s
            else:
                LOGGER.info("SAM3 원격 서버 다시 연결: %s", self.endpoint)
        if self.endpoint is not None:
            try:
                return self._done_remote(self._segment_remote(frame_bgr), t0)
            except Exception as exc:
                failure: Exception = exc
            if multi:
                # 실패한 서버는 reprobe_interval_s 동안 다시 부르지 않는다(매달리는 서버에 호출마다 3초씩 쓰지 않게).
                failed, self.endpoint = self.endpoint, None
                self._reprobe_at = time.monotonic() + self.reprobe_interval_s
                if self._too_late():
                    raise TimeoutError(f"SAM3 마감 여유 부족(원격 실패 뒤): {failure}")
                other = self._first_alive([c for c in self.endpoint_candidates if c != failed])
                if other is not None:
                    LOGGER.warning("SAM3 원격 실패(%s) → 다른 후보 %s로 바꿈: %s", failed, other, failure)
                    self.endpoint = other
                    try:
                        return self._done_remote(self._segment_remote(frame_bgr), t0)
                    except Exception as exc2:
                        failure, self.endpoint = exc2, None
                if self.local_fallback and self._too_late():
                    raise TimeoutError(f"SAM3 마감 여유 부족(원격 실패 뒤): {failure}")
            if not self.local_fallback:
                raise failure
            LOGGER.warning("SAM3 원격 실패 → 로컬 MPS로: %s", failure)
        if self.model is None:
            if not self.local_fallback:
                raise ConnectionError("SAM3 원격 서버가 없고 로컬 폴백이 꺼져 있음")
            self._load_local()
        masks, _ = self.segment(frame_bgr)
        polys = []
        for score, m in masks:
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cs:
                polys.append((score, max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)))
        self.last_backend = "local"
        return polys, round((time.perf_counter() - t0) * 1000.0, 1)

    def _sync(self) -> None:
        if self.device == "mps":
            self._torch.mps.synchronize()

    def segment(self, frame_bgr: np.ndarray) -> Tuple[List[Tuple[float, np.ndarray]], float]:
        """원본 프레임 → [(점수, bool 마스크)], 소요 ms."""
        from PIL import Image

        t0 = time.perf_counter()
        rgb = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inp = self.processor(images=rgb, text=self.prompt, return_tensors="pt").to(self.device)
        inp["pixel_values"] = inp["pixel_values"].to(self.dtype)
        with self._torch.no_grad():
            out = self.model(**inp)
        self._sync()
        res = self.processor.post_process_instance_segmentation(
            out,
            threshold=self.score_threshold,
            mask_threshold=self.mask_threshold,
            target_sizes=inp.get("original_sizes").tolist(),
        )[0]
        masks = [(float(s), m.cpu().numpy().astype(bool)) for m, s in zip(res["masks"], res["scores"])]
        return masks, round((time.perf_counter() - t0) * 1000.0, 1)

    def warmup(self, shape: Tuple[int, int] = (972, 1296)) -> float:
        """시험 시작 전 1회 예열(첫 추론은 약 1.5초 더 걸린다). 원격이면 연결·서버 상태를 확인한다."""
        dummy = np.full((int(shape[0]), int(shape[1]), 3), 114, dtype=np.uint8)
        _, ms = self.segment_polys(dummy)
        return ms

    def propose_frame(
        self,
        frame_bgr: np.ndarray,
        projector: Any,
        work_mask: np.ndarray,
        *,
        clip_mask: Optional[np.ndarray] = None,
        deadline_monotonic: Optional[float] = None,
    ) -> Tuple[List[RawYoloeMask], float]:
        """원본 프레임에서 분할하고 윤곽을 Nadir로 옮겨 YOLOE와 같은 형식으로 돌려준다."""
        if deadline_monotonic is not None and (float(deadline_monotonic) - time.monotonic()) <= self.min_deadline_s:
            raise TimeoutError("SAM3 마감 여유 부족")
        self._call_deadline = deadline_monotonic
        try:
            polys, ms = self.segment_polys(frame_bgr)
        finally:
            self._call_deadline = None
        nh, nw = work_mask.shape[:2]
        effective_clip = work_mask if clip_mask is None else clip_mask
        out: List[RawYoloeMask] = []
        for score, poly in polys:
            if len(poly) < 3:
                continue
            npts = projector.fisheye_pts_to_nadir(poly)
            if not np.isfinite(npts).all():
                continue
            buf = np.zeros((nh, nw), dtype=np.uint8)
            cv2.fillPoly(buf, [np.rint(npts).astype(np.int32)], 1)
            mask = buf > 0
            area = int(mask.sum())
            if area < self.min_area_px or area > self.max_area_px:
                continue
            if float((mask & work_mask).sum()) / float(max(1, area)) < self.min_work_frac:
                continue
            clipped = mask & effective_clip
            c_area = int(clipped.sum())
            if c_area < self.min_area_px:
                continue
            ys, xs = np.nonzero(clipped)
            out.append(
                RawYoloeMask(
                    mask_nadir=clipped,
                    confidence=float(score),
                    cls_name=f"sam3:{self.prompt}",
                    box_xyxy=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                    area_px=c_area,
                )
            )
        return out, ms

"""SAM3 텍스트 분할 원격 서버 (diglab-ub22, CUDA). Python 3.10+ / transformers 5.x.

POST /segment?prompt=object&threshold=0.4&mask_threshold=0.5  (본문: JPEG 바이트)
→ {"ms_infer": .., "ms_total": .., "items": [{"score": .., "poly": [[x, y], ...]}]}  (원본 픽셀 좌표 윤곽)
GET /health → {"ok": true, "device": ..}
Tailscale 주소에만 묶는다(기본 100.97.215.87:8766). 다른 폴더는 건드리지 않는다.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

AP = argparse.ArgumentParser()
AP.add_argument("--weights", default="/home/diglab/LKW_dofbot/weights/sam3")
AP.add_argument("--host", default="100.97.215.87")
AP.add_argument("--port", type=int, default=8766)
AP.add_argument("--dtype", default="float16")
ARGS = AP.parse_args()

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = getattr(torch, ARGS.dtype) if DEV == "cuda" else torch.float32
PROC = Sam3Processor.from_pretrained(ARGS.weights)
MODEL = Sam3Model.from_pretrained(ARGS.weights, torch_dtype=DT).to(DEV).eval()
LOCK = threading.Lock()


def segment(bgr, prompt, thr, mthr):
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    with LOCK:
        t0 = time.perf_counter()
        inp = PROC(images=rgb, text=prompt, return_tensors="pt").to(DEV)
        inp["pixel_values"] = inp["pixel_values"].to(DT)
        with torch.no_grad():
            out = MODEL(**inp)
        if DEV == "cuda":
            torch.cuda.synchronize()
        res = PROC.post_process_instance_segmentation(
            out, threshold=thr, mask_threshold=mthr, target_sizes=inp.get("original_sizes").tolist()
        )[0]
        ms = (time.perf_counter() - t0) * 1000.0
        masks = res["masks"].cpu().numpy().astype(np.uint8)
        scores = [float(s) for s in res["scores"]]
    items = []
    for m, s in zip(masks, scores):
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        poly = max(cs, key=cv2.contourArea).reshape(-1, 2)
        if len(poly) >= 3:
            items.append({"score": round(s, 4), "poly": poly.tolist()})
    return items, ms


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"ok": True, "device": DEV, "dtype": str(DT)})

    def do_POST(self):
        t0 = time.perf_counter()
        q = parse_qs(urlparse(self.path).query)
        n = int(self.headers.get("Content-Length", "0"))
        buf = np.frombuffer(self.rfile.read(n), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return self._send(400, {"error": "JPEG 해석 실패"})
        try:
            items, ms = segment(
                bgr, q.get("prompt", ["object"])[0], float(q.get("threshold", ["0.4"])[0]),
                float(q.get("mask_threshold", ["0.5"])[0]),
            )
        except Exception as exc:  # 서버는 계속 살아 있어야 한다
            return self._send(500, {"error": str(exc)})
        self._send(200, {"ms_infer": round(ms, 1), "ms_total": round((time.perf_counter() - t0) * 1000.0, 1), "items": items})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    segment(np.full((972, 1296, 3), 114, np.uint8), "object", 0.4, 0.5)  # 예열
    print(f"SAM3 서버 {ARGS.host}:{ARGS.port} {DEV} {DT}", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), H).serve_forever()

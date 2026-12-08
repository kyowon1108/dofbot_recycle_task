"""Qwen3-VL(MLX) 상주 작업자. 별도 가상환경 파이썬으로 실행한다(프로젝트 `.venv`에는 mlx-vlm이 없다).

실행: `<configs/vision.json qwen3_mlx.python> qwen3_mlx_worker.py --model <MLX 모델 폴더>`
- 모델을 한 번만 로드하고 표준 입출력 JSON 줄 프로토콜로 요청을 처리한다. 네트워크 포트를 열지 않는다.
- 이 파일은 dofbot_hybrid 패키지를 import하지 않는다(작업자 가상환경에는 프로젝트 의존성이 없다).

프로토콜(한 줄에 JSON 하나, UTF-8):
  시작 성공  -> {"event": "ready", "load_ms": float, "model": str, "pid": int, "mlx_vlm": str}
  시작 실패  -> {"event": "load_failed", "error": str} 후 종료 코드 2
  요청 generate {"id": int, "op": "generate", "image_png_b64": str, "prompt": str, "max_tokens": int}
        응답 {"id": int, "ok": true, "text": str, "latency_ms": float} 또는 {"id": int, "ok": false, "error": str}
  요청 score_tokens {"id": int, "op": "score_tokens", "image_png_b64": str, "prompt": str, "candidates": [str | int]}
        응답 {"id": int, "ok": true, "logprobs": dict, "token_ids": dict, "top_tokens": list, "latency_ms": float}
  요청 stats    {"id": int, "op": "stats"} -> {"id", "ok": true, "max_rss_bytes", "mlx_peak_bytes", "mlx_active_bytes"}
  요청 shutdown {"id": int, "op": "shutdown"} -> {"id", "ok": true} 후 종료 코드 0
표준 출력은 프로토콜 전용이다. 라이브러리 출력은 모두 표준 오류로 돌린다. 지연 단위 ms.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import math
import os
import resource
import sys
import time

for _key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[_key] = "1"


def _emit(stream, payload: dict) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()


def _max_rss_bytes() -> int:
    # macOS의 ru_maxrss 단위는 바이트, Linux는 KiB.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def score_tokens(stream, tokenizer, candidates: list[str | int]) -> dict:
    """첫 디코딩 스텝의 전체 어휘 벡터에서 후보와 상위 토큰을 읽는다."""
    with contextlib.closing(stream):
        first = next(stream, None)
        if first is None or first.logprobs is None:
            raise ValueError("첫 단계의 로그확률 벡터가 없습니다.")
        values = first.logprobs.tolist()
    ids: dict[str, int] = {}
    for item in candidates:
        encoded = tokenizer.encode(item, add_special_tokens=False) if isinstance(item, str) else [item]
        if not encoded or type(encoded[0]) is not int or not 0 <= encoded[0] < len(values):
            raise ValueError(f"후보 토큰을 해석할 수 없습니다: {item!r}")
        ids[str(item)] = encoded[0]
    if not ids or len(set(ids.values())) != len(candidates):
        raise ValueError("후보의 첫 토큰이 비어 있거나 서로 충돌합니다.")
    scores = {key: float(values[index]) for key, index in ids.items()}
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("후보 로그확률에 유한하지 않은 값이 있습니다.")
    top = sorted((i for i, value in enumerate(values) if math.isfinite(value)), key=values.__getitem__, reverse=True)[:5]
    return {"logprobs": scores, "token_ids": ids, "top_tokens": [
        {"id": i, "text": tokenizer.decode([i]), "logprob": values[i]} for i in top
    ]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="MLX 변환 모델 폴더(로컬, 다운로드하지 않음)")
    args = ap.parse_args()

    proto = sys.stdout
    sys.stdout = sys.stderr  # 라이브러리 print가 프로토콜 줄을 깨지 않게 한다.

    start = time.perf_counter()
    try:
        import mlx.core as mx
        from PIL import Image
        from mlx_vlm import __version__ as mlx_vlm_version
        from mlx_vlm import generate, load
        from mlx_vlm.generate import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        if not os.path.isdir(args.model):
            raise FileNotFoundError(f"Qwen3-VL MLX 모델 폴더 없음: {args.model}")
        model, processor = load(args.model)
    except Exception as exc:  # 시작 실패는 원인과 함께 알리고 종료한다.
        _emit(proto, {"event": "load_failed", "error": f"{type(exc).__name__}: {exc}"})
        return 2
    _emit(proto, {"event": "ready", "load_ms": round((time.perf_counter() - start) * 1000, 1),
                  "model": args.model, "pid": os.getpid(), "mlx_vlm": mlx_vlm_version})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            op = req.get("op")
            if op == "shutdown":
                _emit(proto, {"id": req_id, "ok": True})
                return 0
            if op == "stats":
                _emit(proto, {"id": req_id, "ok": True, "max_rss_bytes": _max_rss_bytes(),
                              "mlx_peak_bytes": int(mx.get_peak_memory()),
                              "mlx_active_bytes": int(mx.get_active_memory())})
                continue
            if op not in ("generate", "classify", "score_tokens"):
                raise ValueError(f"알 수 없는 op: {op!r}")
            image = Image.open(io.BytesIO(base64.b64decode(req["image_png_b64"]))).convert("RGB")
            text = apply_chat_template(processor, model.config, req["prompt"], num_images=1)
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                if op == "score_tokens":
                    payload = score_tokens(stream_generate(model, processor, text, image=[image], max_tokens=1,
                                                           temperature=0.0, verbose=False),
                                           getattr(processor, "tokenizer", processor), req["candidates"])
                else:
                    result = generate(model, processor, text, image=[image], max_tokens=int(req.get("max_tokens", 12)),
                                      temperature=0.0, verbose=False)
                    payload = {"text": getattr(result, "text", str(result))}
            _emit(proto, {"id": req_id, "ok": True, **payload,
                          "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
        except Exception as exc:  # 요청 단위 오류는 응답으로 알리고 작업자는 계속 산다.
            _emit(proto, {"id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

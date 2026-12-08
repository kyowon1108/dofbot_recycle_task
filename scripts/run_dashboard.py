"""Toss 스타일 Dofbot_LKW 실시간 대시보드 런처 (로컬 + Tailscale 동시 접속)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dofbot_hybrid.dashboard.server import run_server  # noqa: E402
from dofbot_hybrid.dashboard.state_provider import detect_tailscale_ip  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8795)
    ap.add_argument("--cam-url", default="http://169.254.10.10:5558")
    ap.add_argument("--robot-url", default="http://127.0.0.1:5560")
    args = ap.parse_args()

    ts_ip = detect_tailscale_ip()
    print(f"[dashboard] 로컬 접속:     http://127.0.0.1:{args.port}/", flush=True)
    if ts_ip:
        print(f"[dashboard] Tailscale 접속: http://{ts_ip}:{args.port}/", flush=True)
    else:
        print("[dashboard] Tailscale IP 감지 안 됨 (로컬 접속만 활성)", flush=True)
    print(f"[dashboard] 카메라 프록시: {args.cam_url}", flush=True)
    print(f"[dashboard] 로봇 상태:     {args.robot_url}", flush=True)

    run_server(args.host, args.port, cam_base_url=args.cam_url, robot_base_url=args.robot_url)


if __name__ == "__main__":
    main()

"""Pi 통일 카메라 서버(5558) MJPEG/JPEG 읽기 전용 프록시.

Tailscale 원격 기기에서도 맥북 랜선(169.254.10.10:5558) 카메라 영상을 볼 수 있도록
대시보드 서버가 /api/cam/<name>/stream.mjpg 와 /api/cam/<name>/frame.jpg 를 중계한다.
실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import http.client
from typing import Iterable, Tuple
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))

ALLOWED_CAMERAS = ("ribbon", "wrist")


def fetch_frame_jpeg(
    cam_base_url: str,
    camera_name: str,
    *,
    timeout_s: float = 2.0,
) -> Tuple[bytes, dict]:
    """단일 JPEG 프레임과 메타 헤더를 가져온다."""
    if camera_name not in ALLOWED_CAMERAS:
        raise ValueError(f"허용되지 않은 카메라 이름: {camera_name}")
    url = f"{cam_base_url.rstrip('/')}/cam/{camera_name}/frame.jpg"
    with _NO_PROXY_OPENER.open(url, timeout=timeout_s) as resp:
        data = resp.read()
        meta = {
            "X-Seq": resp.headers.get("X-Seq", ""),
            "X-Config-Id": resp.headers.get("X-Config-Id", ""),
            "X-Capture-Mono": resp.headers.get("X-Capture-Mono", ""),
        }
        return data, meta


def stream_mjpeg(
    cam_base_url: str,
    camera_name: str,
    *,
    timeout_s: float = 4.0,
    chunk_size: int = 32768,
) -> Tuple[str, Iterable[bytes]]:
    """Pi 카메라 MJPEG 스트림에 연결해 Content-Type과 바이트 청크 이터레이터를 반환한다."""
    if camera_name not in ALLOWED_CAMERAS:
        raise ValueError(f"허용되지 않은 카메라 이름: {camera_name}")
    parsed = urlparse(cam_base_url.rstrip("/"))
    host = parsed.hostname or "169.254.10.10"
    port = parsed.port or 5558
    path = f"/cam/{camera_name}/stream.mjpg"

    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    conn.request("GET", path)
    resp = conn.getresponse()
    if resp.status != 200:
        conn.close()
        raise RuntimeError(f"카메라 스트림 HTTP {resp.status}: {path}")
    content_type = resp.getheader("Content-Type") or "multipart/x-mixed-replace; boundary=frame"

    def _chunks() -> Iterable[bytes]:
        try:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                yield buf
        finally:
            conn.close()

    return content_type, _chunks()

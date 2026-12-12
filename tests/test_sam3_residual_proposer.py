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


# --- 원격 후보 여러 개(endpoints): 살아 있는 서버 고르기 (2026-12-13) ---
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _FakeSam3Server:
    """`/health`와 `/segment`만 답하는 가짜 SAM3 서버(모델 없음)."""

    def __init__(self, score):
        outer = self
        self.health_hits = 0
        self.segment_hits = 0
        self.fail_segment = False

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                outer.health_hits += 1
                self._send(200, {"ok": True})

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                outer.segment_hits += 1
                if outer.fail_segment:
                    return self._send(500, {"error": "고장"})
                self._send(200, {"items": [{"score": score, "poly": [[1, 1], [9, 1], [9, 9]]}]})

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _dead_url():
    """아무도 듣지 않는 로컬 포트(접속 즉시 거절)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def fake_servers():
    made = []

    def make(score):
        made.append(_FakeSam3Server(score))
        return made[-1]

    yield make
    for srv in made:
        srv.close()


_FRAME = np.zeros((20, 20, 3), np.uint8)


def test_endpoints_pick_first_alive_candidate_in_listed_order(fake_servers):
    live = fake_servers(0.7)
    p = Sam3TextProposer("/없는/경로", endpoints=[_dead_url(), live.url + "/"], probe_timeout_s=1.0)
    assert p.endpoint == live.url
    polys, _ = p.segment_polys(_FRAME)
    assert p.last_backend == "remote" and polys[0][0] == pytest.approx(0.7)


def test_endpoints_all_dead_skip_remote_and_use_local_only(monkeypatch):
    loaded = []
    monkeypatch.setattr(Sam3TextProposer, "_load_local", lambda self: loaded.append(True))
    monkeypatch.setattr(Sam3TextProposer, "segment", lambda self, frame: ([(0.5, np.ones((20, 20), bool))], 1.0))
    monkeypatch.setattr(Sam3TextProposer, "_segment_remote",
                        lambda self, frame: pytest.fail("응답 없는 원격을 다시 불러서는 안 된다"))
    p = Sam3TextProposer("/없는/경로", endpoints=[_dead_url(), _dead_url()], probe_timeout_s=1.0)
    assert p.endpoint is None and loaded == [True]
    polys, _ = p.segment_polys(_FRAME)
    assert p.last_backend == "local" and len(polys) == 1


def test_endpoints_all_dead_without_local_fallback_raises():
    with pytest.raises(ConnectionError):
        Sam3TextProposer("/없는/경로", endpoints=[_dead_url()], probe_timeout_s=1.0, local_fallback=False)


def test_failed_endpoint_switches_to_other_alive_candidate(fake_servers):
    first, second = fake_servers(0.9), fake_servers(0.6)
    p = Sam3TextProposer("/없는/경로", endpoints=[first.url, second.url], probe_timeout_s=1.0)
    assert p.endpoint == first.url
    first.fail_segment = True
    polys, _ = p.segment_polys(_FRAME)
    assert p.endpoint == second.url and p.last_backend == "remote"
    assert polys[0][0] == pytest.approx(0.6) and second.segment_hits == 1


def test_single_endpoint_keeps_old_behavior_without_health_probe(fake_servers):
    live = fake_servers(0.8)
    p = Sam3TextProposer("/없는/경로", endpoint=live.url)
    assert p.endpoint == live.url and p.endpoint_candidates == [] and live.health_hits == 0
    polys, _ = p.segment_polys(_FRAME)
    assert p.last_backend == "remote" and polys[0][0] == pytest.approx(0.8)


def test_config_sam3_endpoint_candidates_put_local_tunnel_first():
    from urllib.parse import urlparse

    sam3 = load_yolo_clip_config().sam3
    candidates = sam3.get("endpoints") or []
    assert isinstance(candidates, list) and candidates, "SAM3 원격 후보가 비어 있다"
    assert all(str(c).startswith("http://") for c in candidates)
    # scripts/sam3_colab_up.sh가 여는 터널(127.0.0.1)이 1순위여야 한다(2026-12-13 사용자 지시: L4 먼저).
    assert urlparse(candidates[0]).hostname == "127.0.0.1" and urlparse(candidates[0]).port
    assert "_endpoints_basis" not in sam3 and "_reprobe_basis" not in sam3


@pytest.fixture
def hanging_url():
    """접속은 받지만 아무 답도 하지 않는 서버(꺼진 diglab 주소의 실측 증상: 거절 없이 무응답)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(8)
    yield f"http://127.0.0.1:{s.getsockname()[1]}"
    s.close()


def _local_stub(monkeypatch):
    """로컬 MPS 모델 대신 가짜 마스크를 돌려주고 호출 횟수를 센다."""
    calls = []
    monkeypatch.setattr(Sam3TextProposer, "_load_local", lambda self: None)
    monkeypatch.setattr(Sam3TextProposer, "segment",
                        lambda self, frame: (calls.append(1) or [(0.5, np.ones((20, 20), bool))], 1.0))
    return calls


def test_hanging_candidate_is_skipped_after_probe_timeout(fake_servers, hanging_url):
    import time

    live = fake_servers(0.7)
    t0 = time.monotonic()
    p = Sam3TextProposer("/없는/경로", endpoints=[hanging_url, live.url], probe_timeout_s=0.3)
    assert p.endpoint == live.url and time.monotonic() - t0 < 2.0


def test_endpoints_given_as_single_string_is_one_candidate(fake_servers):
    live = fake_servers(0.7)
    p = Sam3TextProposer("/없는/경로", endpoints=live.url, probe_timeout_s=1.0)
    assert p.endpoint_candidates == [live.url] and p.endpoint == live.url


def test_midrun_failure_without_alternative_goes_local_then_reprobes_after_interval(fake_servers, monkeypatch):
    local_calls = _local_stub(monkeypatch)
    srv = fake_servers(0.9)
    p = Sam3TextProposer("/없는/경로", endpoints=[srv.url, _dead_url()], probe_timeout_s=0.5, reprobe_interval_s=60.0)
    srv.fail_segment = True
    p.segment_polys(_FRAME)
    assert p.last_backend == "local" and p.endpoint is None and srv.segment_hits == 1
    health_before = srv.health_hits
    p.segment_polys(_FRAME)  # 재확인 간격 안: 원격을 부르지도 묻지도 않는다
    assert srv.segment_hits == 1 and srv.health_hits == health_before and len(local_calls) == 2
    srv.fail_segment = False
    p._reprobe_at = 0.0  # 재확인 간격이 지난 것으로 만든다
    polys, _ = p.segment_polys(_FRAME)
    assert p.last_backend == "remote" and p.endpoint == srv.url and polys[0][0] == pytest.approx(0.9)


def test_late_started_server_is_picked_up_after_interval(fake_servers, monkeypatch):
    _local_stub(monkeypatch)
    p = Sam3TextProposer("/없는/경로", endpoints=[_dead_url()], probe_timeout_s=0.5)
    assert p.endpoint is None
    late = fake_servers(0.6)
    p.endpoint_candidates = [late.url]
    p.segment_polys(_FRAME)
    assert p.last_backend == "local"  # 아직 재확인 간격 안
    p._reprobe_at = 0.0
    p.segment_polys(_FRAME)
    assert p.last_backend == "remote" and p.endpoint == late.url


def test_resend_failure_on_other_candidate_falls_back_to_local(fake_servers, monkeypatch):
    local_calls = _local_stub(monkeypatch)
    first, second = fake_servers(0.9), fake_servers(0.6)
    p = Sam3TextProposer("/없는/경로", endpoints=[first.url, second.url], probe_timeout_s=0.5)
    first.fail_segment = second.fail_segment = True
    p.segment_polys(_FRAME)
    assert p.last_backend == "local" and p.endpoint is None and len(local_calls) == 1
    assert first.segment_hits == 1 and second.segment_hits == 1


def test_midrun_failure_without_local_fallback_raises(fake_servers):
    srv = fake_servers(0.9)
    p = Sam3TextProposer("/없는/경로", endpoints=[srv.url], probe_timeout_s=0.5, local_fallback=False)
    srv.fail_segment = True
    with pytest.raises(Exception):
        p.segment_polys(_FRAME)
    with pytest.raises(ConnectionError):  # 재확인 간격 안: 원격도 로컬도 없다
        p.segment_polys(_FRAME)


def test_remote_failure_near_deadline_raises_timeout_instead_of_local(fake_servers, monkeypatch):
    import time

    local_calls = _local_stub(monkeypatch)
    srv = fake_servers(0.9)
    p = Sam3TextProposer("/없는/경로", endpoints=[srv.url], probe_timeout_s=0.5, min_deadline_s=4.0)
    srv.fail_segment = True
    work = np.ones((20, 20), bool)
    # 들어갈 때는 여유가 4초를 넘지만, 원격이 실패한 뒤에는 4초 이하가 되도록 서버 실패를 늦춘다.
    slow = Sam3TextProposer._segment_remote

    def slow_fail(self, frame):
        time.sleep(0.3)
        return slow(self, frame)

    monkeypatch.setattr(Sam3TextProposer, "_segment_remote", slow_fail)
    with pytest.raises(TimeoutError):
        p.propose_frame(_FRAME, _IdentityProjector(), work, deadline_monotonic=time.monotonic() + 4.2)
    assert local_calls == [] and p._call_deadline is None


def test_remote_failure_with_enough_deadline_still_uses_local(fake_servers, monkeypatch):
    import time

    local_calls = _local_stub(monkeypatch)
    srv = fake_servers(0.9)
    p = Sam3TextProposer("/없는/경로", endpoints=[srv.url], probe_timeout_s=0.5, min_deadline_s=4.0,
                         min_area_px=1, max_area_px=10000)
    srv.fail_segment = True
    out, _ = p.propose_frame(_FRAME, _IdentityProjector(), np.ones((20, 20), bool),
                             deadline_monotonic=time.monotonic() + 60.0)
    assert p.last_backend == "local" and len(local_calls) == 1 and len(out) == 1

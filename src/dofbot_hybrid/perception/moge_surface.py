"""마스크프리 2-Pass RANSAC+IRLS MoGe-2 표면/높이 맵 상주 워커 (Virtual Nadir 전용, 격리 실험용)."""

from __future__ import annotations

import atexit
import collections
import json
import os
import queue
import subprocess
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from dofbot_hybrid.depth_height import DEFAULT_MOGE_PYTHON, DEFAULT_MOGE_REPO

_SURFACE_WORKER_SCRIPT = r"""
import json, math, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np, torch

repo_arg = sys.argv[1] if len(sys.argv) > 1 else ""
if repo_arg and Path(repo_arg).exists():
    sys.path.insert(0, str(Path(repo_arg)))
from moge.model.v2 import MoGeModel

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitb-normal").to(device).eval()

_CW, _CH = 760, 440
_FX_V, _FY_V = 540.0, 540.0
_CX_V, _CY_V = 380.0, 330.0
_FOV_X = math.degrees(2.0 * math.atan(_CW / (2.0 * _FX_V)))
_K_DIL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
_GEOM_CACHE = {}


def _get_grid(calib):
    key = json.dumps(calib, sort_keys=True)
    if key in _GEOM_CACHE:
        return _GEOM_CACHE[key]
    c_rob = np.asarray(calib["c_rob"], dtype=np.float64).ravel()
    arc_cx, arc_cy = float(calib["arc_center"][0]), float(calib["arc_center"][1])
    arc_r = float(calib["arc_radius_cm"])
    u_grid, v_grid = np.meshgrid(np.arange(_CW, dtype=np.float64), np.arange(_CH, dtype=np.float64))
    x_z0 = float(c_rob[0]) + float(c_rob[2]) * ((u_grid - _CX_V) / _FX_V)
    y_z0 = float(c_rob[1]) + float(c_rob[2]) * (-(v_grid - _CY_V) / _FY_V)
    in_arc = (np.hypot(x_z0 - arc_cx, y_z0 - arc_cy) <= arc_r) & (y_z0 >= 4.5)
    arm_zone = (np.hypot(x_z0, y_z0) <= 7.2) | ((np.abs(x_z0) <= 5.5) & (y_z0 <= 7.8))
    g = {"c_rob_z": float(c_rob[2]), "x_z0": x_z0, "y_z0": y_z0, "work_zone": in_arc & (~arm_zone)}
    _GEOM_CACHE[key] = g
    return g


def _ransac_plane(xs, ys, zs, n_iters=120, thresh=0.55):
    rng = np.random.default_rng(42)
    n = len(xs)
    best_cnt = -1
    best_coef = None
    for _ in range(n_iters):
        idx = rng.choice(n, size=3, replace=False)
        A3 = np.column_stack([np.ones(3), xs[idx], ys[idx]])
        if abs(np.linalg.det(A3)) < 1e-6:
            continue
        c = np.linalg.solve(A3, zs[idx])
        res = np.abs(zs - (c[0] + c[1] * xs + c[2] * ys))
        cnt = int((res <= thresh).sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_coef = c
    if best_coef is None:
        A = np.column_stack([np.ones_like(xs), xs, ys])
        best_coef, *_ = np.linalg.lstsq(A, zs, rcond=None)
    return best_coef


def _infer_surface(req):
    t0 = time.perf_counter()
    nadir_bgr = cv2.imread(str(req["nadir_image_path"]))
    if nadir_bgr is None or nadir_bgr.shape[:2] != (_CH, _CW):
        return {"ok": False, "error": "invalid nadir image"}
    g = _get_grid(req["calib"])
    c_rob_z = g["c_rob_z"]
    x_z0, y_z0 = g["x_z0"], g["y_z0"]

    rgb = cv2.cvtColor(nadir_bgr, cv2.COLOR_BGR2RGB)
    inp = torch.tensor(rgb / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
    with torch.no_grad():
        out = model.infer(inp, resolution_level=int(req.get("resolution_level", 5)), fov_x=_FOV_X, use_fp16=False)
    if device.type == "mps":
        torch.mps.synchronize()
    depth_cm = out["depth"].detach().float().cpu().numpy() * 100.0

    valid = np.any(nadir_bgr > 0, axis=2) & np.isfinite(depth_cm) & (depth_cm > 1.0)
    work = valid & g["work_zone"]
    if int(work.sum()) < 400:
        work = valid
    if int(work.sum()) < 50:
        return {"ok": False, "error": "insufficient valid pixels"}

    # Pass 1: YOLO 마스크 없이도 작업판 >65%가 평면이므로 3-점 RANSAC으로 1차 평면 추정
    scale1 = float(np.median(c_rob_z / depth_cm[work]))
    z_rob1 = c_rob_z - scale1 * depth_cm
    xw, yw, zw = x_z0[work], y_z0[work], z_rob1[work]
    step = max(1, len(xw) // 6000)
    xs1, ys1, zs1 = xw[::step], yw[::step], zw[::step]
    c1 = _ransac_plane(xs1, ys1, zs1, n_iters=120, thresh=0.55)
    h1 = z_rob1 - (float(c1[0]) + float(c1[1]) * x_z0 + float(c1[2]) * y_z0)

    # Pass 2: 돌출 물체(h1 > 0.65cm) 팽창 제외 후 정밀 scale + 8회 Huber IRLS 적합
    protrusions = cv2.dilate((h1 > 0.65).astype(np.uint8), _K_DIL) > 0
    m_mat = work & (~protrusions)
    if int(m_mat.sum()) < 300:
        m_mat = work & (np.abs(h1) <= 0.8)
    if int(m_mat.sum()) < 100:
        m_mat = work

    scale2 = float(np.median(c_rob_z / depth_cm[m_mat]))
    z_rob2 = c_rob_z - scale2 * depth_cm
    xm, ym, zm = x_z0[m_mat], y_z0[m_mat], z_rob2[m_mat]
    step2 = max(1, len(xm) // 8000)
    xs2, ys2, zs2 = xm[::step2], ym[::step2], zm[::step2]
    A = np.column_stack([np.ones_like(xs2), xs2, ys2])
    coef, *_ = np.linalg.lstsq(A, zs2, rcond=None)
    for _ in range(8):
        res = zs2 - np.sum(A * coef[None, :], axis=1)
        abs_r = np.abs(res)
        wt = np.where(abs_r <= 0.4, 1.0, 0.4 / np.maximum(abs_r, 1e-6))
        sw = np.sqrt(wt)[:, None]
        coef, *_ = np.linalg.lstsq(A * sw, zs2 * sw[:, 0], rcond=None)

    plane_z = float(coef[0]) + float(coef[1]) * x_z0 + float(coef[2]) * y_z0
    height_map = (z_rob2 - plane_z).astype(np.float16)
    mat_mae = float(np.mean(np.abs(height_map[m_mat].astype(np.float32))))

    out_path = str(req["out_npy_path"])
    np.save(out_path, height_map)
    return {
        "ok": True,
        "height_map_path": out_path,
        "mat_mae_cm": round(mat_mae, 4),
        "mat_inlier_ratio": round(float(m_mat.sum()) / max(1, int(work.sum())), 3),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


print(json.dumps({"event": "ready", "device": str(device)}), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("op") == "shutdown":
        print(json.dumps({"id": req.get("id", -1), "ok": True}), flush=True)
        break
    try:
        res = _infer_surface(req)
        res["id"] = req.get("id")
        print(json.dumps(res), flush=True)
    except Exception as exc:
        print(json.dumps({"id": req.get("id"), "ok": False, "error": str(exc)}), flush=True)
"""


def _stop_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps({"id": -1, "op": "shutdown"}) + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    for s in (proc.stdin, proc.stdout, proc.stderr):
        try:
            if s is not None:
                s.close()
        except (OSError, ValueError):
            pass


class _SurfaceWorker:
    def __init__(self, python_bin: Path, moge_repo: Path, timeout_s: float = 45.0) -> None:
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
        self.proc = subprocess.Popen(
            [str(python_bin), "-c", _SURFACE_WORKER_SCRIPT, str(moge_repo)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        self._fin = weakref.finalize(self, _stop_proc, self.proc)
        self._lines: queue.Queue[Optional[str]] = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self._lock = threading.Lock()
        self._next_id = 0
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._pump_stderr, daemon=True).start()
        ready = self._read(timeout_s)
        if ready.get("event") != "ready":
            self.close()
            raise RuntimeError(f"Surface MoGe-2 워커 준비 실패: {ready}")

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _pump_stderr(self) -> None:
        if self.proc.stderr is None:
            return
        try:
            for line in self.proc.stderr:
                s = line.rstrip()
                if s:
                    self._stderr_tail.append(s)
        except (OSError, ValueError):
            pass

    def _read(self, timeout_s: float) -> Dict[str, Any]:
        deadline = time.perf_counter() + timeout_s
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                self.proc.kill()
                self.close()
                raise TimeoutError("Surface MoGe-2 응답 시간 초과")
            try:
                line = self._lines.get(timeout=min(rem, 0.5))
            except queue.Empty:
                continue
            if line is None:
                tail = " | ".join(list(self._stderr_tail)[-5:])
                raise RuntimeError(f"Surface MoGe-2 종료됨(code={self.proc.poll()}, stderr={tail})")
            try:
                msg = json.loads(line)
                if isinstance(msg, dict):
                    return msg
            except json.JSONDecodeError:
                continue

    def infer(self, nadir_bgr: np.ndarray, calib: Dict[str, Any], resolution_level: int = 5, timeout_s: float = 30.0) -> Dict[str, Any]:
        import cv2

        with self._lock:
            self._next_id += 1
            req_id = self._next_id
            with tempfile.TemporaryDirectory(prefix="ow_moge_") as tmpd:
                img_p = Path(tmpd) / "nadir.png"
                npy_p = Path(tmpd) / "hmap.npy"
                cv2.imwrite(str(img_p), nadir_bgr)
                assert self.proc.stdin is not None
                self.proc.stdin.write(
                    json.dumps(
                        {
                            "id": req_id,
                            "op": "infer_surface",
                            "nadir_image_path": str(img_p),
                            "out_npy_path": str(npy_p),
                            "resolution_level": int(resolution_level),
                            "calib": calib,
                        }
                    )
                    + "\n"
                )
                self.proc.stdin.flush()
                while True:
                    msg = self._read(timeout_s)
                    if msg.get("id") != req_id:
                        continue
                    if not msg.get("ok"):
                        raise RuntimeError(str(msg.get("error", "MoGe-2 surface 오류")))
                    hmap = np.load(npy_p).astype(np.float32)
                    return {
                        "height_map_cm": hmap,
                        "mat_mae_cm": float(msg["mat_mae_cm"]),
                        "mat_inlier_ratio": float(msg.get("mat_inlier_ratio", 1.0)),
                        "latency_ms": float(msg["latency_ms"]),
                    }

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    def close(self) -> None:
        self._fin()


_WORKERS: Dict[str, _SurfaceWorker] = {}
_LOCK = threading.Lock()


def close_surface_worker() -> None:
    with _LOCK:
        ws = list(_WORKERS.values())
        _WORKERS.clear()
    for w in ws:
        w.close()


atexit.register(close_surface_worker)


def infer_nadir_surface(
    nadir_bgr: np.ndarray,
    calib: Dict[str, Any],
    *,
    python_bin: Path = DEFAULT_MOGE_PYTHON,
    moge_repo: Path = DEFAULT_MOGE_REPO,
    resolution_level: int = 5,
    timeout_s: float = 45.0,
    deadline_monotonic: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """마스크 없이 Virtual Nadir 이미지에서 매트 기준 높이 맵을 추정한다."""
    if not Path(python_bin).exists():
        return None
    if deadline_monotonic is not None and (float(deadline_monotonic) - time.monotonic()) <= 1.5:
        return None
    key = f"{python_bin}|{moge_repo}"
    for attempt in range(2):
        rem = (float(deadline_monotonic) - time.monotonic()) if deadline_monotonic is not None else float(timeout_s)
        if deadline_monotonic is not None and rem <= (1.5 if attempt == 0 else 2.5):
            return None
        eff_timeout = min(float(timeout_s), max(0.5, rem)) if deadline_monotonic is not None else float(timeout_s)
        wk: Optional[_SurfaceWorker] = None
        try:
            with _LOCK:
                wk = _WORKERS.get(key)
                if wk is None or not wk.alive:
                    wk = _SurfaceWorker(Path(python_bin), Path(moge_repo), timeout_s=eff_timeout)
                    _WORKERS[key] = wk
            rem_infer = (float(deadline_monotonic) - time.monotonic()) if deadline_monotonic is not None else float(timeout_s)
            if deadline_monotonic is not None and rem_infer <= 0.5:
                return None
            eff_infer_timeout = min(float(timeout_s), max(0.5, rem_infer)) if deadline_monotonic is not None else float(timeout_s)
            return wk.infer(nadir_bgr, calib, resolution_level=resolution_level, timeout_s=eff_infer_timeout)
        except Exception:
            if wk is not None:
                with _LOCK:
                    if _WORKERS.get(key) is wk:
                        _WORKERS.pop(key, None)
                wk.close()
            if attempt == 1:
                return None
    return None

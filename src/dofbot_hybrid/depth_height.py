"""매트 크롭 깊이 높이 융합 및 컵 림 피크 보조 계산 (경량 NumPy/OpenCV 코어 + 선택적 MoGe-2 서브프로세스)."""

from __future__ import annotations

import atexit
import json
import math
import queue
import subprocess
import threading
import weakref
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


DEFAULT_MOGE_PYTHON = Path("/tmp/moge_bench_venv/bin/python")
DEFAULT_MOGE_REPO = Path("/tmp/MoGe")


def fuse_height_cm(
    geom_height_cm: float,
    depth_height_cm: Optional[float],
    *,
    material: str = "",
    posture: str = "unknown",
    mask_area_px: int = 0,
) -> float:
    """기하 투영 높이와 메트릭 깊이(MoGe-2 매트 크롭) 높이를 재질 특성에 맞게 융합한다."""
    geom_h = float(geom_height_cm)
    if depth_height_cm is None or not math.isfinite(float(depth_height_cm)):
        return round(geom_h, 2)
    depth_h = float(depth_height_cm)
    if depth_h < 0.4 or depth_h > 18.0:
        return round(geom_h, 2)

    if material == "vinyl":
        # 반투명 비닐은 깊이 모델이 과소 추정하기 쉬우므로 기하·깊이 가중 보정 중 안전한 상한을 취함
        blended = max(geom_h, 0.45 * geom_h + 0.55 * depth_h)
    elif posture == "upright" or mask_area_px >= 900:
        blended = 0.25 * geom_h + 0.75 * depth_h
    else:
        blended = 0.35 * geom_h + 0.65 * depth_h

    return round(min(max(blended, 0.5), 16.0), 2)


def project_z0_xy_to_height_xy(
    x0_cm: float,
    y0_cm: float,
    z_cm: float,
    cam_pos_cm: Sequence[float] = (-1.765, 9.436, 40.111),
) -> Tuple[float, float]:
    """z=0 평면 투영점을 카메라 중심 광선을 따라 실제 높이 `z_cm` 평면 좌표로 시차 보정한다."""
    cz = float(cam_pos_cm[2])
    z_eff = max(0.0, min(cz - 5.0, float(z_cm)))
    t = 1.0 - (z_eff / max(cz, 1.0))
    rx = float(cam_pos_cm[0]) + t * (float(x0_cm) - float(cam_pos_cm[0]))
    ry = float(cam_pos_cm[1]) + t * (float(y0_cm) - float(cam_pos_cm[1]))
    return round(rx, 2), round(ry, 2)


def correct_box_sidewall_width_cm(
    raw_width_cm: float,
    x_cm: float,
    y_cm: float,
    height_cm: float,
    cam_pos_cm: Sequence[float] = (-1.765, 9.436, 40.111),
) -> float:
    """단안 상단 카메라에서 직육면체 옆면 시차(Δ_wall = d_near * H / (H_cam - H))로 부푼 폭을 기하 보정한다."""
    w = float(raw_width_cm)
    h = float(height_cm)
    h_cam = float(cam_pos_cm[2])
    if w <= 0.5 or h <= 0.5 or h_cam <= h + 5.0:
        return round(max(w, 0.5), 2)
    d_cam = math.hypot(float(x_cm) - float(cam_pos_cm[0]), float(y_cm) - float(cam_pos_cm[1]))
    d_near = max(0.0, d_cam - 0.5 * w)
    wall_infl = d_near * (h / (h_cam - h))
    # 과도한 축소를 막기 위해 원래 폭의 50% 하한을 둔다
    corrected = max(0.5 * w, w - wall_infl)
    return round(corrected, 2)


def correct_box_sidewall_geometry(
    cx_cm: float,
    cy_cm: float,
    width_cm: float,
    length_cm: float,
    u_min_xy: Sequence[float],
    u_maj_xy: Sequence[float],
    height_cm: float,
    cam_pos_cm: Sequence[float] = (-1.765, 9.436, 40.111),
) -> Tuple[float, float, float, float]:
    """방사 시선 방향 성분에만 옆면 시차(Δ_wall)를 투영해 중심·폭·길이를 방향성 보정한다."""
    cx = float(cx_cm)
    cy = float(cy_cm)
    w = max(0.5, float(width_cm))
    l = max(w, float(length_cm))
    h = float(height_cm)
    h_cam = float(cam_pos_cm[2])
    if h <= 0.5 or h_cam <= h + 5.0:
        return round(cx, 2), round(cy, 2), round(w, 2), round(l, 2)

    dx = cx - float(cam_pos_cm[0])
    dy = cy - float(cam_pos_cm[1])
    d_cam = math.hypot(dx, dy)
    if d_cam <= 1e-6:
        return round(cx, 2), round(cy, 2), round(w, 2), round(l, 2)

    urx, ury = dx / d_cam, dy / d_cam
    umx, umy = float(u_min_xy[0]), float(u_min_xy[1])
    ulx, uly = float(u_maj_xy[0]), float(u_maj_xy[1])
    proj_min = abs(umx * urx + umy * ury)
    proj_maj = abs(ulx * urx + uly * ury)

    # 방사 방향 반폭을 기준으로 옆면 시작 거리 d_near를 추정한다.
    half_rad = 0.5 * (w * proj_min + l * proj_maj)
    d_near = max(0.0, d_cam - half_rad)
    wall_infl = d_near * (h / (h_cam - h))

    w_corr = max(0.5 * w, w - wall_infl * proj_min)
    l_corr = max(w_corr, l - wall_infl * proj_maj)
    cx_corr = cx - 0.5 * wall_infl * urx
    cy_corr = cy - 0.5 * wall_infl * ury
    return round(cx_corr, 2), round(cy_corr, 2), round(w_corr, 2), round(l_corr, 2)


def fuse_cylinder_posture_log_odds(
    w0_cm: float,
    r0_cm: float,
    aspect0: float,
    *,
    depth_height_cm: Optional[float] = None,
    depth_valid: bool = False,
    probs_pos: Optional[Mapping[str, float]] = None,
    alpha_d: float = 1.5,
    alpha_v: float = 1.0,
    alpha_g: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[float, Optional[str]]:
    """MoGe-2 깊이-폭 비율 + DINOv2 자세 사후비 + 근거리 기하를 로그-오즈 융합해 standing/lying 판정."""
    has_depth = depth_valid and depth_height_cm is not None and math.isfinite(float(depth_height_cm))
    has_visual = bool(probs_pos)
    if not has_depth and not has_visual:
        return 0.0, None

    score = 0.0
    if has_depth:
        assert depth_height_cm is not None
        # 정립 요플레 컵(넓은 플랜지 w0>=5.7cm, 등방 aspect<=1.25, h>=5.2cm)은 야쿠르트용 1.25*w0 비율식에
        # 넣으면 h/w≈0.91<1.25로 음수가 되어 lying으로 오판하므로 깊이 항을 중립(0.0)으로 둔다.
        is_wide_upright_cup = float(w0_cm) >= 5.7 and float(aspect0) <= 1.25 and float(depth_height_cm) >= 5.2
        if not is_wide_upright_cup:
            ratio_term = (float(depth_height_cm) - 1.25 * max(0.5, float(w0_cm))) / 1.5
            score += float(alpha_d) * max(-2.0, min(2.0, ratio_term))
    if has_visual and probs_pos is not None:
        p_stand = float(probs_pos.get("standing_cyl", 0.0)) + float(probs_pos.get("cup_upright_inv", 0.0)) + float(eps)
        p_lying = float(probs_pos.get("lying_cyl", 0.0)) + float(probs_pos.get("cup_lying", 0.0)) + float(eps)
        score += float(alpha_v) * math.log(p_stand / p_lying)
    if float(r0_cm) < 12.0 and float(aspect0) <= 1.25:
        score += float(alpha_g)

    if score >= 0.6:
        return round(score, 4), "standing"
    if score <= -0.6:
        return round(score, 4), "lying"
    return round(score, 4), None


def find_rim_point_from_height_map(
    height_map_cm: np.ndarray,
    mask: np.ndarray,
    *,
    world_xy_grid: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Optional[Dict[str, Any]]:
    """마스크 외곽 림(가장자리 3~12px 고리)에서 파지 가능한 최상위 림 피크 지점을 찾는다."""
    h_map = np.asarray(height_map_cm, dtype=np.float32)
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if h_map.shape != mask_u8.shape or int(mask_u8.sum()) < 25:
        return None

    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    rim_band = (mask_u8 > 0) & (dist >= 1.5) & (dist <= 12.0)
    if int(rim_band.sum()) < 8:
        rim_band = (mask_u8 > 0) & (dist >= 0.5)
    if int(rim_band.sum()) == 0:
        return None

    vals = h_map[rim_band]
    finite = np.isfinite(vals)
    if not np.any(finite):
        return None
    thresh = float(np.nanpercentile(vals[finite], 85.0))
    cand_ys, cand_xs = np.where(rim_band & np.isfinite(h_map) & (h_map >= thresh))
    if len(cand_xs) == 0:
        return None

    best_idx = int(np.argmax(h_map[cand_ys, cand_xs]))
    py = int(cand_ys[best_idx])
    px = int(cand_xs[best_idx])
    out: Dict[str, Any] = {
        "pixel_xy": [px, py],
        "rim_height_cm": round(float(h_map[py, px]), 2),
    }
    if world_xy_grid is not None:
        gx, gy = world_xy_grid
        out["world_xy_cm"] = [round(float(gx[py, px]), 2), round(float(gy[py, px]), 2)]
    return out


_SUBPROC_MOGE_SCRIPT = r"""
import json, math, os, sys
from pathlib import Path
import cv2, numpy as np, torch

repo_arg = sys.argv[1] if len(sys.argv) > 1 else ""
if repo_arg and Path(repo_arg).exists():
    sys.path.insert(0, str(Path(repo_arg)))
from moge.model.v2 import MoGeModel

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitb-normal").to(device).eval()

_GEOM_CACHE = {}
_K_ERODE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_K_DIL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
_R_ROB_TO_VIRT = np.diag([1.0, -1.0, -1.0])
_CW, _CH = 760, 440
_FX_V, _FY_V = 540.0, 540.0
_CX_V, _CY_V = 380.0, 330.0
_K_VIRT = np.array([[_FX_V, 0.0, _CX_V], [0.0, _FY_V, _CY_V], [0.0, 0.0, 1.0]], dtype=np.float64)
_FOV_X = math.degrees(2.0 * math.atan(_CW / (2.0 * _FX_V)))


def _get_geom(w, h, calib):
    key = (int(w), int(h), json.dumps(calib, sort_keys=True))
    if key in _GEOM_CACHE:
        return _GEOM_CACHE[key]
    k_mat = np.asarray(calib["k_mat"], dtype=np.float64)
    d_vec = np.asarray(calib["d_vec"], dtype=np.float64).reshape(-1, 1)
    r_mat = np.asarray(calib["r_mat"], dtype=np.float64)
    c_rob = np.asarray(calib["c_rob"], dtype=np.float64).ravel()
    arc_cx, arc_cy = float(calib["arc_center"][0]), float(calib["arc_center"][1])
    arc_r = float(calib["arc_radius_cm"])

    r_rect = _R_ROB_TO_VIRT @ r_mat.T
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(k_mat, d_vec, r_rect, _K_VIRT, (_CW, _CH), cv2.CV_32FC1)
    u_grid, v_grid = np.meshgrid(np.arange(_CW, dtype=np.float64), np.arange(_CH, dtype=np.float64))
    r_virt = np.stack([(u_grid - _CX_V) / _FX_V, (v_grid - _CY_V) / _FY_V, np.ones_like(u_grid)], axis=-1)
    d_rob = np.einsum("ij,hwj->hwi", _R_ROB_TO_VIRT.T, r_virt)
    d_rob_z = d_rob[..., 2]  # virtual nadir plane: constant -1.0
    z_gt_cm = np.full((_CH, _CW), float(c_rob[2]), dtype=np.float64)
    x_rob_z0 = float(c_rob[0]) + z_gt_cm * d_rob[..., 0]
    y_rob_z0 = float(c_rob[1]) + z_gt_cm * d_rob[..., 1]
    in_arc_base = (np.hypot(x_rob_z0 - arc_cx, y_rob_z0 - arc_cy) <= arc_r) & (y_rob_z0 >= 5.0)
    arm_zone = (np.abs(x_rob_z0) <= 10.5) & (y_rob_z0 <= 12.2)
    geom = {
        "k_mat": k_mat, "d_vec": d_vec, "r_rect": r_rect, "c_rob": c_rob,
        "map1": map1, "map2": map2, "d_rob_z": d_rob_z, "z_gt_cm": z_gt_cm,
        "x_rob_z0": x_rob_z0, "y_rob_z0": y_rob_z0, "in_arc_base": in_arc_base, "arm_zone": arm_zone,
    }
    _GEOM_CACHE[key] = geom
    return geom


def _infer_one(req):
    img = cv2.imread(str(req["image_path"]))
    if img is None:
        return {}
    h, w = img.shape[:2]
    g = _get_geom(w, h, req["calib"])
    rect_bgr = cv2.remap(img, g["map1"], g["map2"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rgb_crop = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB)

    inp = torch.tensor(rgb_crop / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
    with torch.no_grad():
        out = model.infer(inp, resolution_level=int(req.get("resolution_level", 5)), fov_x=_FOV_X, use_fp16=False)
    if device.type == "mps":
        torch.mps.synchronize()
    depth_cm = out["depth"].detach().float().cpu().numpy() * 100.0

    k_mat, d_vec, r_rect = g["k_mat"], g["d_vec"], g["r_rect"]
    c_rob, d_rob_z, z_gt_cm = g["c_rob"], g["d_rob_z"], g["z_gt_cm"]
    x_rob_z0, y_rob_z0 = g["x_rob_z0"], g["y_rob_z0"]

    obj_union = np.zeros((_CH, _CW), dtype=np.uint8)
    obj_masks = {}
    objs_json = req["objects"]
    for o in objs_json:
        tid = int(o["track_id"])
        poly = o.get("mask_px") or []
        if len(poly) < 3:
            continue
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 1, 2)
        und = cv2.fisheye.undistortPoints(pts, k_mat, d_vec, R=r_rect, P=_K_VIRT).reshape(-1, 2)
        m = np.zeros((_CH, _CW), dtype=np.uint8)
        cv2.fillPoly(m, [np.round(und).astype(np.int32)], 1)
        if int(m.sum()) > 0:
            obj_masks[tid] = m > 0
            obj_union = np.maximum(obj_union, m)

    obj_dilated = cv2.dilate(obj_union, _K_DIL) > 0
    valid = np.any(rect_bgr > 0, axis=2) & np.isfinite(depth_cm) & (depth_cm > 1.0)
    m_mat_clean = valid & g["in_arc_base"] & (~obj_dilated) & (~g["arm_zone"])
    if int(m_mat_clean.sum()) < 200:
        m_mat_clean = valid & (~obj_dilated)
    if int(m_mat_clean.sum()) < 20:
        return {}

    scale = float(np.median(z_gt_cm[m_mat_clean] / depth_cm[m_mat_clean]))
    z_rob_scale = float(c_rob[2]) + (scale * depth_cm) * d_rob_z

    xv, yv, zv = x_rob_z0[m_mat_clean], y_rob_z0[m_mat_clean], z_rob_scale[m_mat_clean]
    step = max(1, len(xv) // 8000)
    xs, ys, zs = xv[::step], yv[::step], zv[::step]
    A = np.column_stack([np.ones_like(xs), xs, ys])
    coef, *_ = np.linalg.lstsq(A, zs, rcond=None)
    for _ in range(8):
        res_p = zs - np.sum(A * coef[None, :], axis=1)
        abs_r = np.abs(res_p)
        wt = np.where(abs_r <= 0.4, 1.0, 0.4 / np.maximum(abs_r, 1e-6))
        sw = np.sqrt(wt)[:, None]
        coef, *_ = np.linalg.lstsq(A * sw, zs * sw[:, 0], rcond=None)

    plane_z = float(coef[0]) + float(coef[1]) * x_rob_z0 + float(coef[2]) * y_rob_z0
    height_map = z_rob_scale - plane_z
    mat_mae = float(np.mean(np.abs(height_map[m_mat_clean])))

    details = {}
    for o in objs_json:
        tid = int(o["track_id"])
        raw_mask = obj_masks.get(tid)
        if raw_mask is None:
            continue
        eroded = (cv2.erode(raw_mask.astype(np.uint8), _K_ERODE) > 0) & np.isfinite(height_map)
        if int(eroded.sum()) < 20:
            eroded = raw_mask & np.isfinite(height_map)
        if int(eroded.sum()) == 0:
            continue
        vals = height_map[eroded]
        h_p90 = round(max(0.0, float(np.nanpercentile(vals, 90.0))), 2)
        h_p50 = round(max(0.0, float(np.nanpercentile(vals, 50.0))), 2)
        valid_depth = bool(h_p90 >= 0.7 and mat_mae <= 0.6)
        entry = {
            "height_cm": h_p90,
            "h_p50_cm": h_p50,
            "mat_mae_cm": round(mat_mae, 3),
            "valid_depth": valid_depth,
        }

        dist_t = cv2.distanceTransform(raw_mask.astype(np.uint8), cv2.DIST_L2, 5)
        rim_band = raw_mask & (dist_t >= 1.5) & (dist_t <= 12.0) & np.isfinite(height_map)
        if int(rim_band.sum()) < 8:
            rim_band = raw_mask & (dist_t >= 0.5) & np.isfinite(height_map)
        # 무효 깊이(valid_depth=False)의 높이 피크는 림 근거가 아니다(D1.5 림 힌트 누수 차단).
        if valid_depth and int(rim_band.sum()) > 0:
            rvals = height_map[rim_band]
            rth = float(np.nanpercentile(rvals, 85.0))
            rys, rxs = np.where(rim_band & (height_map >= rth))
            if len(rxs) > 0:
                bi = int(np.argmax(height_map[rys, rxs]))
                py, px = int(rys[bi]), int(rxs[bi])
                if np.isfinite(x_rob_z0[py, px]) and np.isfinite(y_rob_z0[py, px]):
                    cz = float(c_rob[2])
                    z_rim = max(0.0, min(cz - 5.0, float(height_map[py, px])))
                    t_rim = 1.0 - (z_rim / max(cz, 1.0))
                    rx_rim = float(c_rob[0]) + t_rim * (float(x_rob_z0[py, px]) - float(c_rob[0]))
                    ry_rim = float(c_rob[1]) + t_rim * (float(y_rob_z0[py, px]) - float(c_rob[1]))
                    entry["rim_world_xy_cm"] = [round(rx_rim, 2), round(ry_rim, 2)]
                    entry["rim_height_cm"] = round(float(height_map[py, px]), 2)
        details[str(tid)] = entry
    return details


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
        res = _infer_one(req)
        print(json.dumps({"id": req.get("id"), "ok": True, "details": res}), flush=True)
    except Exception as exc:
        print(json.dumps({"id": req.get("id"), "ok": False, "error": str(exc)}), flush=True)
"""


def _stop_moge_proc(proc: subprocess.Popen[str]) -> None:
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


class _MoGePersistentWorker:
    """MoGe-2 상주 stdin/stdout JSON 워커 (모델 콜드 로드 제거)."""

    def __init__(self, python_bin: Path, moge_repo: Path, load_timeout_s: float = 45.0) -> None:
        import collections
        import os

        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
        self.proc = subprocess.Popen(
            [str(python_bin), "-c", _SUBPROC_MOGE_SCRIPT, str(moge_repo)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        self._finalizer = weakref.finalize(self, _stop_moge_proc, self.proc)
        self._lines: queue.Queue[Optional[str]] = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self._lock = threading.Lock()
        self._next_id = 0
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._pump_stderr, daemon=True).start()
        ready = self._read_reply(load_timeout_s)
        if ready.get("event") != "ready":
            self.close()
            raise RuntimeError(f"MoGe-2 워커 준비 실패: {ready}")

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

    def _read_reply(self, timeout_s: float) -> Dict[str, Any]:
        import time

        deadline = time.perf_counter() + float(timeout_s)
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                self.proc.kill()
                self.close()
                raise TimeoutError(f"MoGe-2 워커 응답 시간 초과({timeout_s}s)")
            try:
                line = self._lines.get(timeout=min(rem, 0.5))
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError(f"MoGe-2 워커 종료됨(code={self.proc.poll()})")
            try:
                msg = json.loads(line)
                if isinstance(msg, dict):
                    return msg
            except json.JSONDecodeError:
                continue

    def infer(self, payload: Dict[str, Any], timeout_s: float = 30.0) -> Dict[int, Dict[str, Any]]:
        with self._lock:
            if self.proc.poll() is not None:
                raise RuntimeError("MoGe-2 워커가 종료된 상태입니다.")
            self._next_id += 1
            req_id = self._next_id
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps({**payload, "id": req_id}, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            while True:
                msg = self._read_reply(timeout_s)
                if msg.get("id") != req_id:
                    continue
                if not msg.get("ok"):
                    raise RuntimeError(str(msg.get("error", "MoGe-2 오류")))
                raw = msg.get("details") or {}
                return {int(k): dict(v) for k, v in raw.items()}

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    def close(self) -> None:
        self._finalizer()


_MOGE_WORKERS: Dict[Tuple[str, str], _MoGePersistentWorker] = {}
_MOGE_WORKERS_LOCK = threading.Lock()


def close_moge2_worker() -> None:
    """실행 중인 모든 MoGe-2 상주 워커를 정리한다."""
    with _MOGE_WORKERS_LOCK:
        workers = list(_MOGE_WORKERS.values())
        _MOGE_WORKERS.clear()
    for wk in workers:
        wk.close()


atexit.register(close_moge2_worker)


def _default_calib_payload() -> Dict[str, Any]:
    from .config import PACKAGE_ROOT, load_ribbon_pose, load_task_spec

    intr = json.loads((PACKAGE_ROOT / "configs" / "calib" / "ribbon_1296x972_fisheye_kdu_20261116.json").read_text(encoding="utf-8"))
    pose = load_ribbon_pose()["robot"]
    r_mat = np.asarray(pose["R_robot_to_cam"], dtype=float)
    t_vec = np.asarray(pose["tvec_cm"], dtype=float).reshape(3, 1)
    c_rob = (-r_mat.T @ t_vec).ravel()
    spec = load_task_spec()
    return {
        "k_mat": intr["K"],
        "d_vec": intr["dist"],
        "r_mat": pose["R_robot_to_cam"],
        "c_rob": [float(v) for v in c_rob],
        "arc_center": [float(v) for v in spec["workspace_arc"]["center_cm"]],
        "arc_radius_cm": float(spec["workspace_arc"]["radius_cm"]),
    }


def estimate_moge2_scene_details(
    image_path: Path,
    objects: Sequence[Mapping[str, Any]],
    *,
    calib_dict: Optional[Mapping[str, Any]] = None,
    python_bin: Path = DEFAULT_MOGE_PYTHON,
    moge_repo: Path = DEFAULT_MOGE_REPO,
    resolution_level: int = 5,
    timeout_s: float = 45.0,
    deadline_monotonic: Optional[float] = None,
) -> Dict[int, Dict[str, Any]]:
    """Virtual Nadir 정규화 + 상주 MoGe-2-ViTB 워커로 물체별 깊이 높이 및 림 피크 좌표를 추정한다."""
    import time

    if not Path(python_bin).exists() or not objects:
        return {}
    if deadline_monotonic is not None and (float(deadline_monotonic) - time.monotonic()) <= 1.5:
        return {}
    calib = dict(calib_dict) if calib_dict is not None else _default_calib_payload()
    key = (str(python_bin), str(moge_repo))
    payload = {
        "image_path": str(image_path),
        "objects": list(objects),
        "resolution_level": int(resolution_level),
        "calib": calib,
    }
    for attempt in range(2):
        rem = (float(deadline_monotonic) - time.monotonic()) if deadline_monotonic is not None else float(timeout_s)
        if deadline_monotonic is not None and rem <= (1.5 if attempt == 0 else 2.5):
            return {}
        eff_timeout = min(float(timeout_s), max(0.5, rem)) if deadline_monotonic is not None else float(timeout_s)
        try:
            with _MOGE_WORKERS_LOCK:
                wk = _MOGE_WORKERS.get(key)
                if wk is None or not wk.alive:
                    wk = _MoGePersistentWorker(Path(python_bin), Path(moge_repo), load_timeout_s=eff_timeout)
                    _MOGE_WORKERS[key] = wk
            rem_infer = (float(deadline_monotonic) - time.monotonic()) if deadline_monotonic is not None else float(timeout_s)
            if deadline_monotonic is not None and rem_infer <= 0.5:
                return {}
            eff_infer_timeout = min(float(timeout_s), max(0.5, rem_infer)) if deadline_monotonic is not None else float(timeout_s)
            return wk.infer(payload, timeout_s=eff_infer_timeout)
        except Exception:
            with _MOGE_WORKERS_LOCK:
                dead = _MOGE_WORKERS.pop(key, None)
            if dead is not None:
                dead.close()
            if attempt == 1:
                return {}
    return {}


def estimate_moge2_crop_heights(
    image_path: Path,
    objects: Sequence[Mapping[str, Any]],
    *,
    calib_dict: Optional[Mapping[str, Any]] = None,
    python_bin: Path = DEFAULT_MOGE_PYTHON,
    moge_repo: Path = DEFAULT_MOGE_REPO,
    resolution_level: int = 5,
    timeout_s: float = 45.0,
) -> Dict[int, float]:
    """별도 MoGe-2 venv가 있을 때만 매트 크롭 높이를 서브프로세스로 추정한다(미설치 시 `{}`)."""
    details = estimate_moge2_scene_details(
        image_path,
        objects,
        calib_dict=calib_dict,
        python_bin=python_bin,
        moge_repo=moge_repo,
        resolution_level=resolution_level,
        timeout_s=timeout_s,
    )
    return {tid: float(d["height_cm"]) for tid, d in details.items() if "height_cm" in d}

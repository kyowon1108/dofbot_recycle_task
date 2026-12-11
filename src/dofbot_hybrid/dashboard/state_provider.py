"""대시보드용 읽기 전용 상태 집계 모듈.

카메라 메타(Pi 5558), 로봇 서버(/state), Herdr 워커(hc ls), 실험 보고서(experiments/),
모듈 구성(src/dofbot_hybrid/), 모델/데이터셋 자산, 5cm 색종이 설정, 카메라 보정,
현황 Task·사용 모델, Tailscale 주소를 집계한다.
어떤 외부 호출이 실패하거나 타임아웃이 나더라도 전체 응답은 깨지지 않고 오프라인 상태를 반환한다.
실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import ProxyHandler, build_opener

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))

from ..config import PACKAGE_ROOT, default_yolo_weights, get_arm_profile, load_sheets_5cm, load_task_spec
from ..hw_client import TORQUE_ON_STOP_REASON
from ..kinematics import arm_points, servo_to_real, shoulder_load, tip_state

_KNOWN_DOFBOT_SESSIONS = frozenset(
    {"vlm-test2", "option3-data", "vlm-upgrade", "hybrid-orch", "dofbot-web"}
)
_STATIC_TTL_S: float = 15.0  # 정적/준정적 상태 항목(Tailscale IP·모듈·실험·자산) 디스크/프로세스 캐시 TTL(s)
_TTL_CACHE: Dict[str, tuple[float, Any]] = {}
# 상태 프로토콜 기준을 로컬 요청에도 적용한다. Pi는 200ms가 지난 실측을 비운다(pi/LKW_robot_server.py의 state).
_JOINT_FRAME_WINDOW_S = 0.2


def joint_sample_matches_frame(requested_at: float, frame_received_at: float) -> bool:
    """맥의 단조 시계만 사용해 상태 요청과 프레임 수신 사이의 지연을 제한한다."""
    return 0.0 <= frame_received_at - requested_at <= _JOINT_FRAME_WINDOW_S


def _cached(key: str, loader: Any) -> Any:
    now = time.monotonic()
    hit = _TTL_CACHE.get(key)
    if hit is not None and (now - hit[0]) < _STATIC_TTL_S:
        return hit[1]
    val = loader()
    _TTL_CACHE[key] = (now, val)
    return val


def detect_tailscale_ip() -> Optional[str]:
    """로컬 맥북의 Tailscale IPv4 주소를 감지한다."""
    try:
        out = subprocess.check_output(["ifconfig", "utun4"], stderr=subprocess.DEVNULL, text=True, timeout=1.5)
        m = re.search(r"\binet\s+(100\.\d+\.\d+\.\d+)\b", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["ifconfig"], stderr=subprocess.DEVNULL, text=True, timeout=1.5)
        m = re.search(r"\binet\s+(100\.\d+\.\d+\.\d+)\b", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    return None


def fetch_cameras_meta(cam_base_url: str, timeout_s: float = 1.5) -> Dict[str, Any]:
    """Pi 카메라 서버(5558)에서 `/cameras` 목록과 실측 fps/config_id를 읽는다."""
    url = f"{cam_base_url.rstrip('/')}/cameras"
    try:
        with _NO_PROXY_OPENER.open(url, timeout=timeout_s) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        cams = {}
        for item in items:
            name = str(item.get("name", ""))
            cfg = item.get("config") or {}
            last = item.get("last") or {}
            cams[name] = {
                "name": name,
                "online": item.get("error") is None,
                "error": item.get("error"),
                "driver": (item.get("info") or {}).get("driver", ""),
                "width": cfg.get("width"),
                "height": cfg.get("height"),
                "fps_target": cfg.get("fps"),
                "fps_measured": item.get("fps_measured"),
                "config_id": item.get("config_id"),
                "seq": last.get("seq"),
                "bytes": last.get("bytes"),
            }
        return {"online": True, "url": url, "cameras": cams, "error": None}
    except Exception as exc:
        return {"online": False, "url": url, "cameras": {}, "error": f"{type(exc).__name__}: {exc}"}


def joint_limit_check(actual: Any, limits: Any) -> Optional[List[Dict[str, Any]]]:
    """관절별 명령 한계 안/밖(2026-12-10 검토 지적 10). limits 는 Pi /state limits_deg(서버 LIMITS, 힘 넣기 검사와 같은 값).
    status: in | below(서보각을 need_deg 이상 키워야 함) | above(need_deg 이상 줄여야 함) | unread. 형식이 다르면 None."""
    if not isinstance(actual, list) or not isinstance(limits, list) or len(actual) < 6 or len(limits) < 6:
        return None
    rows: List[Dict[str, Any]] = []
    for i, (value, bounds) in enumerate(zip(actual[:6], limits[:6])):
        try:
            lo, hi = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError, IndexError):
            return None
        row: Dict[str, Any] = {"joint": f"J{i + 1}", "deg": value, "lo": lo, "hi": hi}
        if not isinstance(value, (int, float)):
            row.update(status="unread", need_deg=None)
        elif value < lo:
            row.update(status="below", need_deg=round(lo - float(value), 1))
        elif value > hi:
            row.update(status="above", need_deg=round(float(value) - hi, 1))
        else:
            row.update(status="in", need_deg=0.0)
        rows.append(row)
    return rows


def fetch_robot_state(robot_base_url: str, timeout_s: float = 0.8) -> Dict[str, Any]:
    """로봇 제어 서버(/state)의 현재 자세·상태를 읽고 FK·어깨 부하를 계산한다."""
    url = f"{robot_base_url.rstrip('/')}/state"
    try:
        with _NO_PROXY_OPENER.open(url, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        actual = raw.get("actual_deg")
        fk_info: Dict[str, Any] = {}
        if isinstance(actual, list) and len(actual) >= 6 and all(v is not None for v in actual[:6]):
            real = servo_to_real(actual[:6])
            pts, _ = arm_points(real)
            tip_m, _, tilt = tip_state(real)
            load = shoulder_load(pts)
            fk_info = {
                "tip_cm": [
                    round(float(tip_m[0]) * 100.0, 2),
                    round(float(tip_m[1]) * 100.0, 2),
                    round(float(tip_m[2]) * 100.0, 2),
                ],
                "radius_cm": round(math.hypot(float(tip_m[0]) * 100.0, float(tip_m[1]) * 100.0), 2),
                "tilt_from_vertical_deg": round(tilt, 1),
                "shoulder_load": round(load, 2),
            }
        # 힘 빠짐 여부(2026-12-10 Pi 서버 /state 추가). 옛 서버는 필드가 없어 None = 알 수 없음(대시보드는 토글을 끈다).
        torque = raw.get("torque_released")
        torque_released = torque if isinstance(torque, bool) else None
        # 힘 상태 "on"|"off"|"unknown"(쓰기 실패·힘 넣은 뒤 움직임)과 I2C 쓰기 실패 잠금(12-10 검토 지적 3)
        torque_state = raw.get("torque_state") if raw.get("torque_state") in ("on", "off", "unknown") else None
        i2c_fault = raw.get("i2c_fault") if isinstance(raw.get("i2c_fault"), bool) else None
        return {
            "online": True,
            "url": url,
            "actual_deg": actual,
            "dry_run": raw.get("dry_run") is True,
            "busy": bool(raw.get("busy", False)),
            "stop_reason": raw.get("stop_reason"),
            "held_deg": raw.get("held_deg"),
            "hold_watch": raw.get("hold_watch"),
            "supervised": raw.get("supervised"),
            "safety_cam_source": raw.get("safety_cam_source"),
            "torque_released": torque_released,
            "torque_state": torque_state,
            "hand_teaching": torque_released is True or torque_state == "off",
            "i2c_fault": i2c_fault,
            # 힘을 넣은 뒤 정지 상태(대시보드 '이동 재개' 버튼 활성 조건). 힘 상태가 확실히 on 일 때만
            "resume_needed": torque_released is False
            and torque_state == "on"
            and raw.get("stop_reason") == TORQUE_ON_STOP_REASON,
            # 관절별 명령 한계 안/밖(Pi /state limits_deg 기준). 힘이 빠진 동안 어느 관절을 옮겨야 하는지 보여 준다
            "joint_limits": joint_limit_check(actual, raw.get("limits_deg")),
            "fk": fk_info,
            "error": None,
        }
    except Exception as exc:
        return {
            "online": False,
            "url": url,
            "actual_deg": None,
            "busy": False,
            "stop_reason": None,
            "held_deg": None,
            "hold_watch": None,
            "torque_released": None,
            "torque_state": None,
            "hand_teaching": False,
            "i2c_fault": None,
            "resume_needed": False,
            "joint_limits": None,
            "fk": {},
            "error": f"미연결 ({type(exc).__name__})",
        }


def fetch_herdr_workers(timeout_s: float = 1.5) -> Dict[str, Any]:
    """Herdr (`hc ls --json`)에서 Dofbot_LKW 관련 실행/완료 에이전트만 읽는다."""
    hc_bin = os.path.expanduser("~/.local/bin/hc")
    if not os.path.isfile(hc_bin):
        return {"available": False, "terminals": [], "error": "hc CLI 없음"}
    try:
        out = subprocess.check_output([hc_bin, "ls", "--json"], stderr=subprocess.DEVNULL, text=True, timeout=timeout_s)
        data = json.loads(out)
        terms = []
        for t in data.get("terminals", []):
            cwd = str(t.get("cwd", ""))
            name = str(t.get("name", ""))
            labels = t.get("labels") or {}
            where = str(t.get("where") or labels.get("where") or "")
            is_dofbot = (
                "dofbot" in cwd.lower()
                or "dofbot_lkw" in cwd.lower()
                or "dofbot" in where.lower()
                or name in _KNOWN_DOFBOT_SESSIONS
            )
            if is_dofbot:
                terms.append(
                    {
                        "address": t.get("address", ""),
                        "name": name or t.get("address", ""),
                        "agent": t.get("agent", ""),
                        "state": t.get("state", ""),
                        "status": t.get("status") or t.get("state", ""),
                        "cwd": cwd,
                        "turn": t.get("turn", 0),
                    }
                )
        return {"available": True, "terminals": terms, "error": None}
    except Exception as exc:
        return {"available": False, "terminals": [], "error": str(exc)}


def load_camera_calibration() -> Dict[str, Any]:
    """`configs/calib/ribbon_pose_current.json` 및 검증 오버레이 유무를 읽는다."""
    pose_path = PACKAGE_ROOT / "configs" / "calib" / "ribbon_pose_current.json"
    overlay_path = PACKAGE_ROOT / "experiments" / "20261207_cam_recal" / "verify_overlay.jpg"
    if not pose_path.is_file():
        return {"ready": False, "overlay_ready": overlay_path.is_file()}
    try:
        data = json.loads(pose_path.read_text(encoding="utf-8"))
        rob = data.get("robot") or {}
        per_m = data.get("per_marker_px") or {}
        errs = [float(v) for v in per_m.values()] if per_m else []
        mean_err = data.get("err_px")
        if mean_err is None and errs:
            mean_err = round(sum(errs) / len(errs), 2)
        max_err = data.get("max_err_px")
        if max_err is None and errs:
            max_err = round(max(errs), 2)
        return {
            "ready": True,
            "measured": data.get("measured"),
            "height_cm": rob.get("height_cm"),
            "tilt_deg": rob.get("tilt_deg"),
            "C_cm": rob.get("C_cm"),
            "marker_count": len(per_m),
            "err_px": mean_err,
            "max_err_px": max_err,
            "overlay_ready": overlay_path.is_file(),
        }
    except Exception:
        return {"ready": False, "overlay_ready": overlay_path.is_file()}


def load_tasks_and_models() -> Dict[str, Any]:
    """`configs/tasks_status.json`에서 현재 작업 현황과 사용 모델 목록을 읽는다."""
    path = PACKAGE_ROOT / "configs" / "tasks_status.json"
    if not path.is_file():
        return {"updated_at": None, "tasks": [], "models": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "updated_at": data.get("updated_at"),
            "tasks": list(data.get("tasks") or []),
            "models": list(data.get("models") or []),
        }
    except Exception:
        return {"updated_at": None, "tasks": [], "models": []}


def scan_experiments() -> List[Dict[str, Any]]:
    """`experiments/*/README.md` 목록을 최신순으로 반환한다."""
    exp_root = PACKAGE_ROOT / "experiments"
    if not exp_root.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for d in sorted(exp_root.iterdir(), reverse=True):
        if not d.is_dir() or d.name.startswith("._"):
            continue
        readme = d / "README.md"
        if not readme.is_file():
            continue
        lines = [ln.strip() for ln in readme.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        title = lines[0].lstrip("# ") if lines else d.name
        summary = next((ln for ln in lines[1:] if not ln.startswith("#")), "")
        items.append(
            {
                "name": d.name,
                "title": title,
                "summary": summary[:160],
                "updated_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(readme.stat().st_mtime)),
            }
        )
    return items


def read_experiment_markdown(name: str) -> Optional[str]:
    """실험 보고서 README.md 원문을 읽는다(경로 순회 차단)."""
    if name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        return None
    exp_root = (PACKAGE_ROOT / "experiments").resolve()
    target = (exp_root / name / "README.md").resolve()
    if not target.is_relative_to(exp_root) or not target.is_file():
        return None
    return target.read_text(encoding="utf-8", errors="replace")


def scan_modules() -> List[Dict[str, Any]]:
    """`src/dofbot_hybrid/` 모듈 구조와 첫 줄 docstring·줄 수를 자동 추출한다."""
    src_root = PACKAGE_ROOT / "src" / "dofbot_hybrid"
    if not src_root.is_dir():
        return []
    modules: List[Dict[str, Any]] = []
    for p in sorted(src_root.rglob("*.py")):
        if p.name.startswith("._") or "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(src_root))
        try:
            text = p.read_text(encoding="utf-8")
            tree = ast.parse(text)
            doc = ast.get_docstring(tree) or ""
            first_line = doc.splitlines()[0].strip() if doc else "설명 없음"
            loc = len(text.splitlines())
        except Exception:
            first_line = "파싱 오류"
            loc = 0
        modules.append({"path": rel, "summary": first_line, "lines": loc})
    return modules


def scan_assets() -> Dict[str, Any]:
    """모델 및 데이터셋 자산 현황을 집계한다."""
    models_root = PACKAGE_ROOT / "models"
    datasets_root = PACKAGE_ROOT / "datasets"

    yolo_path = default_yolo_weights()  # configs/vision.json yolo_weights(실기 기본 가중치)
    smolvla_weights = models_root / "smolvla_base" / "model.safetensors"
    ckpt_dir = models_root / "checkpoints"
    ckpts = [d.name for d in sorted(ckpt_dir.iterdir()) if d.is_dir() and not d.name.startswith("._")] if ckpt_dir.is_dir() else []

    raw_dir = datasets_root / "real_raw"
    raw_eps = [d.name for d in sorted(raw_dir.iterdir()) if d.is_dir() and not d.name.startswith("._")] if raw_dir.is_dir() else []

    lerobot_dir = datasets_root / "lerobot"
    lerobot_sets = (
        [p.name for p in sorted(lerobot_dir.iterdir()) if not p.name.startswith("._")]
        if lerobot_dir.is_dir()
        else []
    )

    return {
        "yolo_weights": yolo_path.name,
        "yolo_v10_ready": yolo_path.is_file(),
        "yolo_v10_mb": round(yolo_path.stat().st_size / (1024 ** 2), 1) if yolo_path.is_file() else 0.0,
        "smolvla_base_ready": smolvla_weights.is_file(),
        "smolvla_base_mb": round(smolvla_weights.stat().st_size / (1024 ** 2), 1) if smolvla_weights.is_file() else 0.0,
        "checkpoints": ckpts,
        "real_raw_episodes": len(raw_eps),
        "lerobot_datasets": lerobot_sets,
    }


def collect_dashboard_status(
    *,
    cam_base_url: str = "http://169.254.10.10:5558",
    robot_base_url: str = "http://127.0.0.1:5560",
    port: int = 8795,
) -> Dict[str, Any]:
    """대시보드 `/api/status` 전체 페이로드를 조립한다."""
    sheets = load_sheets_5cm()
    task_spec = load_task_spec()
    arm_prof = get_arm_profile("conservative")
    ts_ip = _cached("tailscale_ip", detect_tailscale_ip)
    tm = load_tasks_and_models()

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "network": {
            "local_url": f"http://127.0.0.1:{port}/",
            "tailscale_ip": ts_ip,
            "tailscale_url": f"http://{ts_ip}:{port}/" if ts_ip else None,
        },
        "cameras": fetch_cameras_meta(cam_base_url),
        "calibration": load_camera_calibration(),
        "robot": fetch_robot_state(robot_base_url),
        "workspace": {
            "arc_center_cm": task_spec["workspace_arc"]["center_cm"],
            "arc_radius_cm": task_spec["workspace_arc"]["radius_cm"],
            "placement_mode": sheets["placement_mode"],
            "sheet_size_cm": sheets["sheet_size_cm"],
            "bins": sheets["bins"],
            "max_shoulder_load_conservative": arm_prof["max_shoulder_load"],
        },
        "tasks": tm["tasks"],
        "models": tm["models"],
        "tasks_updated_at": tm["updated_at"],
        "workers": fetch_herdr_workers(),
        "experiments": _cached("experiments", scan_experiments),
        "modules": _cached("modules", scan_modules),
        "assets": _cached("assets", scan_assets),
    }

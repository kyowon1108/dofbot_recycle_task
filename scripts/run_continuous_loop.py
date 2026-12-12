"""무한 반복(분산 ↔ 정렬) 실기 내구·검증 루프 실행기.

서브프로세스 격리(`scatter_scene.py` -> `run_real_round.py --approved`)로 매 사이클
메모리 누적을 방지하며, 정지 파일(`logs/STOP_LOOP`)·디스크 여유·Pi 로봇 안전 상태
(`read_only`, `stop_reason`, `stalled_axes`)와 연속 실패 횟수를 매 단계 감시한다.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import ProxyHandler, build_opener

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)

from dofbot_hybrid.config import PACKAGE_ROOT  # noqa: E402

_NO_PROXY = build_opener(ProxyHandler({}))
DEFAULT_OUT_DIR = PACKAGE_ROOT / "experiments" / "20261208_open_world_engine"
DEFAULT_LOG_JSONL = DEFAULT_OUT_DIR / "continuous_loop_log.jsonl"
DEFAULT_STATUS_JSON = DEFAULT_OUT_DIR / "continuous_loop_status.json"


@dataclass(frozen=True, slots=True)
class ScatterStep:
    material: str
    target_xy: Tuple[float, float]


@dataclass(frozen=True, slots=True)
class ScatterPreset:
    name: str
    steps: Tuple[ScatterStep, ...]


@dataclass(frozen=True, slots=True)
class LoopSafetyPolicy:
    cooldown_s: float = 8.0
    max_consecutive_failures: int = 2
    min_free_gb: float = 10.0
    terminate_grace_s: float = 35.0
    stop_file: Path = PACKAGE_ROOT / "logs" / "STOP_LOOP"
    lock_file: Path = PACKAGE_ROOT / "logs" / "robot_control.lock"


# 안전 분산 원칙: 컵(plastic)은 항상 마지막 3단계(중앙 자오선도 마지막 단계만 사용),
# 우측 배치 전에 비닐(vinyl)을 먼저 비우고, 모든 좌표는 매트·작업 원호 여유(<=17.0cm)와 상호 거리 >=8.0cm 유지.
SCATTER_PRESETS: Tuple[ScatterPreset, ...] = (
    ScatterPreset(
        name="preset_a",
        steps=(
            ScatterStep("vinyl", (-9.5, 17.5)),
            ScatterStep("paper", (8.0, 17.0)),
            ScatterStep("plastic", (0.0, 14.5)),
        ),
    ),
    ScatterPreset(
        name="preset_b",
        steps=(
            ScatterStep("vinyl", (-9.5, 16.0)),
            ScatterStep("paper", (8.0, 18.0)),
            ScatterStep("plastic", (0.0, 14.5)),
        ),
    ),
    ScatterPreset(
        name="preset_c",
        steps=(
            ScatterStep("paper", (-9.5, 17.5)),
            ScatterStep("vinyl", (8.0, 17.0)),
            ScatterStep("plastic", (-1.0, 14.5)),
        ),
    ),
)

VALID_MATERIALS: Tuple[str, ...] = ("paper", "vinyl", "plastic")


def _extract_last_json(stdout_text: str) -> Optional[Dict[str, Any]]:
    idx = stdout_text.rfind("\n{")
    if idx != -1:
        try:
            obj = json.loads(stdout_text[idx + 1 :])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    first = stdout_text.find("{")
    last = stdout_text.rfind("}")
    if first != -1 and last > first:
        try:
            obj = json.loads(stdout_text[first : last + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


class ContinuousLoopRunner:
    """서브프로세스 기반 분산↔정렬 무한 루프 실행·안전 감시 클래스."""

    def __init__(
        self,
        *,
        policy: Optional[LoopSafetyPolicy] = None,
        presets: Tuple[ScatterPreset, ...] = SCATTER_PRESETS,
        materials: Tuple[str, ...] = VALID_MATERIALS,
        robot_url: str = "http://127.0.0.1:5560",
        cam_url: str = "http://169.254.10.10:5558",
        log_jsonl: Path = DEFAULT_LOG_JSONL,
        status_json: Path = DEFAULT_STATUS_JSON,
        python_exe: Optional[str] = None,
        camera_drift: Optional[str] = None,
    ) -> None:
        self.policy = policy or LoopSafetyPolicy()
        self.presets = presets
        mat_tuple = tuple(dict.fromkeys(str(m).strip() for m in materials if str(m).strip() in VALID_MATERIALS))
        self.materials: Tuple[str, ...] = mat_tuple or VALID_MATERIALS
        self.robot_url = robot_url.rstrip("/")
        self.cam_url = cam_url.rstrip("/")
        self.log_jsonl = log_jsonl
        self.status_json = status_json
        self.python_exe = python_exe or sys.executable
        self.camera_drift = camera_drift
        self._stop_requested = False
        self._consecutive_failures = 0
        self._lock_fh: Optional[Any] = None

    def request_stop(self) -> None:
        self._stop_requested = True

    def _clean_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(k, None)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["YOLO_OFFLINE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(PACKAGE_ROOT / "src")
        return env

    def _fetch_robot_state(self) -> Dict[str, Any]:
        with _NO_PROXY.open(f"{self.robot_url}/state", timeout=4.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _acquire_lock(self) -> bool:
        self.policy.lock_file.parent.mkdir(parents=True, exist_ok=True)
        fh = self.policy.lock_file.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()} started={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.flush()
        self._lock_fh = fh
        return True

    def _release_lock(self) -> None:
        if self._lock_fh is not None:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._lock_fh.close()
            except OSError:
                pass
            self._lock_fh = None

    def check_safety(self) -> Tuple[bool, str]:
        """정지 신호·디스크 여유 공간·로봇 안전/유휴 플래그를 점검한다."""
        if self._stop_requested:
            return False, "signal_stop"
        if self.policy.stop_file.exists():
            return False, f"stop_file_present:{self.policy.stop_file}"
        try:
            usage = shutil.disk_usage(str(PACKAGE_ROOT))
            free_gb = float(usage.free) / (1024.0 ** 3)
            if free_gb < self.policy.min_free_gb:
                return False, f"low_disk_space:{free_gb:.2f}GB<{self.policy.min_free_gb:.1f}GB"
        except Exception as exc:
            return False, f"disk_check_error:{exc}"
        try:
            st = self._fetch_robot_state()
        except Exception as exc:
            return False, f"robot_unreachable:{exc}"
        if st.get("read_only"):
            return False, "robot_read_only"
        if st.get("stop_reason"):
            return False, f"robot_stop_reason:{st.get('stop_reason')}"
        if st.get("busy"):
            return False, "robot_busy"
        stalled = st.get("stalled_axes") or []
        if stalled:
            return False, f"robot_stalled_axes:{stalled}"
        return True, "ok"

    def _run_subprocess(
        self,
        argv: List[str],
        timeout_s: float,
    ) -> Tuple[int, Optional[Dict[str, Any]], str, Optional[str]]:
        proc = subprocess.Popen(
            argv,
            cwd=str(PACKAGE_ROOT),
            env=self._clean_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        out_chunks: List[str] = []
        err_chunks: List[str] = []

        def _drain(stream: Any, dst: List[str]) -> None:
            if stream is None:
                return
            try:
                for line in stream:
                    dst.append(line)
            except (OSError, ValueError):
                pass

        t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
        t_out.start()
        t_err.start()

        deadline = time.monotonic() + float(timeout_s)
        interrupt_reason: Optional[str] = None
        while proc.poll() is None:
            if self._stop_requested:
                interrupt_reason = "signal_stop"
                break
            if self.policy.stop_file.exists():
                interrupt_reason = f"stop_file_present:{self.policy.stop_file}"
                break
            if time.monotonic() >= deadline:
                interrupt_reason = f"subprocess_timeout({timeout_s:.0f}s)"
                break
            time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))

        if interrupt_reason is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=float(self.policy.terminate_grace_s))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        else:
            proc.wait()

        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        stdout_text = "".join(out_chunks)
        stderr_text = "".join(err_chunks)
        summary = _extract_last_json(stdout_text)
        tail = (stdout_text + "\n" + stderr_text).strip()[-800:]
        return int(proc.returncode if proc.returncode is not None else -1), summary, tail, interrupt_reason

    def _write_status(self, payload: Dict[str, Any]) -> None:
        self.status_json.parent.mkdir(parents=True, exist_ok=True)
        self.status_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _append_log(self, payload: Dict[str, Any]) -> None:
        self.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with self.log_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _cooldown(self) -> None:
        deadline = time.monotonic() + float(self.policy.cooldown_s)
        while time.monotonic() < deadline:
            if self._stop_requested or self.policy.stop_file.exists():
                break
            time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))

    def run_cycle(self, cycle_idx: int) -> Tuple[bool, Dict[str, Any]]:
        preset = self.presets[(cycle_idx - 1) % len(self.presets)]
        active_steps = tuple(step for step in preset.steps if step.material in self.materials)
        expected_mats = {step.material for step in active_steps}
        expected_count = len(active_steps)
        t0 = time.monotonic()
        scatter_results: List[Dict[str, Any]] = []
        scatter_ok = True

        for step_idx, step in enumerate(active_steps, start=1):
            ok_safe, safe_reason = self.check_safety()
            if not ok_safe:
                return False, {"cycle": cycle_idx, "preset": preset.name, "halted_reason": safe_reason}

            snap = DEFAULT_OUT_DIR / f"loop_c{cycle_idx:04d}_scatter_{step_idx}_{step.material}.jpg"
            cmd = [
                self.python_exe,
                str(PACKAGE_ROOT / "scripts" / "scatter_scene.py"),
                "--approved",
                "--cam-url",
                self.cam_url,
                "--robot-url",
                self.robot_url,
                "--only",
                step.material,
                f"--{step.material}-xy",
                str(step.target_xy[0]),
                str(step.target_xy[1]),
                "--snapshot-out",
                str(snap),
            ]
            rc, summary, tail, intr = self._run_subprocess(cmd, timeout_s=120.0)
            col_loss = summary.get("collateral_loss") if summary else None
            stop_reason_s = summary.get("stop_reason") if summary else None
            park_ok_s = ((summary or {}).get("park_status") or {}).get("ok", True)
            already_ok = bool(summary and summary.get("already_at_target"))
            step_ok = (
                (rc == 0)
                and (intr is None)
                and (col_loss is None)
                and bool(park_ok_s)
                and bool(summary and (int(summary.get("n_success", 0)) >= 1 or already_ok))
            )
            scatter_results.append(
                {
                    "material": step.material,
                    "target_xy": list(step.target_xy),
                    "rc": rc,
                    "n_success": summary.get("n_success") if summary else None,
                    "already_at_target": already_ok,
                    "stop_reason": stop_reason_s,
                    "collateral_loss": col_loss,
                    "interrupt_reason": intr,
                    "ok": step_ok,
                }
            )
            if intr is not None or col_loss is not None or stop_reason_s == "park_failed" or not park_ok_s or rc == 2:
                halt_why = intr or (f"collateral_loss:{col_loss}" if col_loss is not None else "scatter_park_failed")
                return False, {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "cycle": cycle_idx,
                    "preset": preset.name,
                    "cycle_ok": False,
                    "scatter": scatter_results,
                    "round": {},
                    "halted_reason": halt_why,
                }
            if not step_ok:
                scatter_ok = False
                print(f"[loop #{cycle_idx}] scatter {step.material} 실패(rc={rc}): {tail[-200:]}", flush=True)
                break

        round_rec: Dict[str, Any] = {}
        round_ok = False
        if scatter_ok:
            ok_safe, safe_reason = self.check_safety()
            if not ok_safe:
                return False, {
                    "cycle": cycle_idx,
                    "preset": preset.name,
                    "scatter": scatter_results,
                    "halted_reason": safe_reason,
                }
            after_img = DEFAULT_OUT_DIR / "loop_latest_after.jpg"
            round_cmd = [
                self.python_exe,
                str(PACKAGE_ROOT / "scripts" / "run_real_round.py"),
                "--approved",
                "--max-picks",
                str(expected_count),
                "--cam-url",
                self.cam_url,
                "--robot-url",
                self.robot_url,
                "--after-image",
                str(after_img),
            ]
            if set(self.materials) != set(VALID_MATERIALS):
                round_cmd.extend(["--materials", ",".join(self.materials)])
            if self.camera_drift is not None:
                # 실제 Park 검사·보정은 팔을 소유한 라운드 자식 프로세스에서만 실행한다.
                round_cmd.extend(["--camera-drift", self.camera_drift])
            rc, summary, tail, intr = self._run_subprocess(
                round_cmd,
                timeout_s=260.0,
            )
            picks = list((summary or {}).get("picks") or [])
            succeeded_mats = {
                str(p.get("material")) for p in picks if p.get("success") and p.get("material")
            }
            post_park_ok_r = ((summary or {}).get("post_park_status") or {}).get("ok", True)
            round_ok = (
                (rc == 0)
                and (intr is None)
                and bool(post_park_ok_r)
                and bool(summary and int(summary.get("n_success", 0)) >= expected_count)
                and (succeeded_mats >= expected_mats)
            )
            round_rec = {
                "rc": rc,
                "expected_count": expected_count,
                "expected_materials": sorted(expected_mats),
                "n_success": summary.get("n_success") if summary else None,
                "succeeded_materials": sorted(succeeded_mats),
                "stop_reason": summary.get("stop_reason") if summary else None,
                "elapsed_s": summary.get("elapsed_s") if summary else None,
                "interrupt_reason": intr,
                "camera_drift": (summary or {}).get("camera_drift", []),
                "picks": [
                    {
                        "material": p.get("material"),
                        "strategy_primitive": p.get("strategy_primitive"),
                        "motion_ok": p.get("motion_ok"),
                        "success": p.get("success"),
                        "episode_dir": p.get("episode_dir"),
                    }
                    for p in picks
                ],
                "ok": round_ok,
            }
            if intr is not None or (summary and summary.get("stop_reason") == "park_failed") or not post_park_ok_r or rc == 2:
                halt_why = intr or f"round_non_retryable(rc={rc},stop={round_rec.get('stop_reason')},post_park_ok={post_park_ok_r})"
                return False, {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "cycle": cycle_idx,
                    "preset": preset.name,
                    "cycle_ok": False,
                    "scatter": scatter_results,
                    "round": round_rec,
                    "halted_reason": halt_why,
                }
            if not round_ok:
                print(f"[loop #{cycle_idx}] round 미완/오류(rc={rc}): {tail[-250:]}", flush=True)

        cycle_ok = scatter_ok and round_ok
        self._consecutive_failures = 0 if cycle_ok else (self._consecutive_failures + 1)
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cycle": cycle_idx,
            "preset": preset.name,
            "expected_materials": sorted(expected_mats),
            "cycle_ok": cycle_ok,
            "consecutive_failures": self._consecutive_failures,
            "duration_s": round(time.monotonic() - t0, 2),
            "scatter": scatter_results,
            "round": round_rec,
        }
        return True, record

    def run(self, *, max_cycles: int = 0) -> int:
        cycle = 0
        passed_cycles = 0
        halt_reason = "completed"
        if not self._acquire_lock():
            halt_reason = "robot_lock_busy"
            final_status = {
                "state": "stopped",
                "halt_reason": halt_reason,
                "cycles_started": 0,
                "passed_cycles": 0,
                "consecutive_failures": self._consecutive_failures,
                "materials": list(self.materials),
                "policy": {
                    **asdict(self.policy),
                    "stop_file": str(self.policy.stop_file),
                    "lock_file": str(self.policy.lock_file),
                },
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            self._write_status(final_status)
            print(json.dumps(final_status, ensure_ascii=False, indent=2), flush=True)
            return 1

        try:
            while max_cycles <= 0 or cycle < max_cycles:
                ok_safe, safe_reason = self.check_safety()
                if not ok_safe:
                    halt_reason = safe_reason
                    break
                cycle += 1
                print(
                    f"[loop #{cycle}] 시작 (preset={self.presets[(cycle - 1) % len(self.presets)].name}, materials={','.join(self.materials)}, max={max_cycles or '∞'})",
                    flush=True,
                )
                self._write_status(
                    {
                        "state": "running",
                        "cycle": cycle,
                        "passed_cycles": passed_cycles,
                        "consecutive_failures": self._consecutive_failures,
                        "materials": list(self.materials),
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                cont, rec = self.run_cycle(cycle)
                self._append_log(rec)
                if rec.get("cycle_ok"):
                    passed_cycles += 1
                if not cont:
                    halt_reason = str(rec.get("halted_reason", "safety_halt"))
                    break
                print(
                    f"[loop #{cycle}] 완료 ok={rec['cycle_ok']} ({rec['duration_s']}s) "
                    f"| 누적성공={passed_cycles}/{cycle} | 연속실패={self._consecutive_failures}",
                    flush=True,
                )
                self._write_status(
                    {
                        "state": "cooldown",
                        "last_cycle": rec,
                        "cycle": cycle,
                        "passed_cycles": passed_cycles,
                        "consecutive_failures": self._consecutive_failures,
                        "materials": list(self.materials),
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                if self._consecutive_failures >= self.policy.max_consecutive_failures:
                    halt_reason = f"max_consecutive_failures({self._consecutive_failures})"
                    break
                if max_cycles <= 0 or cycle < max_cycles:
                    self._cooldown()
        except Exception as exc:
            halt_reason = f"unhandled_error:{exc}"
        finally:
            self._release_lock()
            final_status = {
                "state": "stopped",
                "halt_reason": halt_reason,
                "cycles_started": cycle,
                "passed_cycles": passed_cycles,
                "consecutive_failures": self._consecutive_failures,
                "materials": list(self.materials),
                "policy": {
                    **asdict(self.policy),
                    "stop_file": str(self.policy.stop_file),
                    "lock_file": str(self.policy.lock_file),
                },
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            self._write_status(final_status)
            print(json.dumps(final_status, ensure_ascii=False, indent=2), flush=True)
        return 0 if (halt_reason == "completed" and passed_cycles == cycle and self._consecutive_failures < self.policy.max_consecutive_failures) else 1


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Dofbot_LKW 분산↔정렬 무한 반복 내구 테스트")
    ap.add_argument("--approved", action="store_true", help="실기 팔 구동 승인 플래그")
    ap.add_argument("--max-cycles", type=int, default=0, help="최대 사이클 수(0=무한 반복)")
    ap.add_argument("--materials", default="paper,vinyl,plastic", help="대상 재질 목록 쉼표 구분(예: vinyl,paper)")
    ap.add_argument("--cooldown-s", type=float, default=8.0, help="사이클 사이 냉각 대기(s)")
    ap.add_argument("--max-consecutive-failures", type=int, default=2, help="연속 실패 시 안전 중단 한계")
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="최소 디스크 여유 공간(GB)")
    ap.add_argument("--robot-url", default="http://127.0.0.1:5560")
    ap.add_argument("--cam-url", default="http://169.254.10.10:5558")
    ap.add_argument("--camera-drift", choices=("off", "shadow", "auto"), default=None)
    return ap


def _parse_materials(raw: str) -> Tuple[str, ...]:
    mats = tuple(dict.fromkeys(m.strip().lower() for m in str(raw).split(",") if m.strip()))
    if not mats or any(m not in VALID_MATERIALS for m in mats):
        raise ValueError(f"알 수 없는 재질 포함: {raw!r} (가능: {VALID_MATERIALS})")
    return mats


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = _build_parser()
    args = ap.parse_args(argv)
    try:
        args.materials_tuple = _parse_materials(args.materials)
    except ValueError as exc:
        ap.error(str(exc))
    return args


def main() -> int:
    args = _parse_args()
    if not args.approved:
        raise SystemExit("오류: 실기 무한 루프 실행을 위해서는 --approved 플래그가 필요합니다.")

    runner = ContinuousLoopRunner(
        policy=LoopSafetyPolicy(
            cooldown_s=float(args.cooldown_s),
            max_consecutive_failures=int(args.max_consecutive_failures),
            min_free_gb=float(args.min_free_gb),
        ),
        materials=args.materials_tuple,
        robot_url=args.robot_url,
        cam_url=args.cam_url,
        camera_drift=args.camera_drift,
    )

    def _on_signal(_signum: int, _frame: Any) -> None:
        runner.request_stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    return runner.run(max_cycles=int(args.max_cycles))


if __name__ == "__main__":
    raise SystemExit(main())

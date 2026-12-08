"""무한 반복(분산 ↔ 정렬) 실기 내구·검증 루프 실행기.

서브프로세스 격리(`scatter_scene.py` -> `run_real_round.py --approved`)로 매 사이클
메모리 누적을 방지하며, 정지 파일(`logs/STOP_LOOP`)·디스크 여유·Pi 로봇 안전 상태
(`read_only`, `stop_reason`, `stalled_axes`)와 연속 실패 횟수를 매 단계 감시한다.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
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
    stop_file: Path = PACKAGE_ROOT / "logs" / "STOP_LOOP"


# 중앙 (|x|<=2.0, y<=15.5) 좌표는 항상 마지막 3번째에 배치해 앞선 단계에서 파란 색종이 경로를 막지 않는다.
SCATTER_PRESETS: Tuple[ScatterPreset, ...] = (
    ScatterPreset(
        name="preset_a",
        steps=(
            ScatterStep("paper", (7.5, 18.5)),
            ScatterStep("vinyl", (-12.0, 17.5)),
            ScatterStep("plastic", (-0.5, 14.5)),
        ),
    ),
    ScatterPreset(
        name="preset_b",
        steps=(
            ScatterStep("plastic", (7.5, 18.0)),
            ScatterStep("vinyl", (-12.5, 17.5)),
            ScatterStep("paper", (0.0, 14.5)),
        ),
    ),
    ScatterPreset(
        name="preset_c",
        steps=(
            ScatterStep("paper", (-11.5, 17.5)),
            ScatterStep("plastic", (7.0, 17.5)),
            ScatterStep("vinyl", (0.0, 14.5)),
        ),
    ),
)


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
        robot_url: str = "http://127.0.0.1:5560",
        cam_url: str = "http://169.254.10.10:5558",
        log_jsonl: Path = DEFAULT_LOG_JSONL,
        status_json: Path = DEFAULT_STATUS_JSON,
        python_exe: Optional[str] = None,
    ) -> None:
        self.policy = policy or LoopSafetyPolicy()
        self.presets = presets
        self.robot_url = robot_url.rstrip("/")
        self.cam_url = cam_url.rstrip("/")
        self.log_jsonl = log_jsonl
        self.status_json = status_json
        self.python_exe = python_exe or sys.executable
        self._stop_requested = False
        self._consecutive_failures = 0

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

    def check_safety(self) -> Tuple[bool, str]:
        """정지 신호·디스크 여유 공간·로봇 안전 플래그를 점검한다."""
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
        stalled = st.get("stalled_axes") or []
        if stalled:
            return False, f"robot_stalled_axes:{stalled}"
        return True, "ok"

    def _run_subprocess(self, argv: List[str], timeout_s: float) -> Tuple[int, Optional[Dict[str, Any]], str]:
        proc = subprocess.run(
            argv,
            cwd=str(PACKAGE_ROOT),
            env=self._clean_env(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        summary = _extract_last_json(proc.stdout)
        tail = (proc.stdout + "\n" + proc.stderr).strip()[-800:]
        return proc.returncode, summary, tail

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
        t0 = time.monotonic()
        scatter_results: List[Dict[str, Any]] = []
        scatter_ok = True

        for step_idx, step in enumerate(preset.steps, start=1):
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
            rc, summary, tail = self._run_subprocess(cmd, timeout_s=120.0)
            step_ok = (rc == 0) and bool(summary and int(summary.get("n_success", 0)) >= 1)
            scatter_results.append(
                {
                    "material": step.material,
                    "target_xy": list(step.target_xy),
                    "rc": rc,
                    "n_success": summary.get("n_success") if summary else None,
                    "stop_reason": summary.get("stop_reason") if summary else None,
                    "ok": step_ok,
                }
            )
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
            rc, summary, tail = self._run_subprocess(
                [
                    self.python_exe,
                    str(PACKAGE_ROOT / "scripts" / "run_real_round.py"),
                    "--approved",
                    "--cam-url",
                    self.cam_url,
                    "--robot-url",
                    self.robot_url,
                    "--after-image",
                    str(after_img),
                ],
                timeout_s=260.0,
            )
            round_ok = (rc == 0) and bool(summary and int(summary.get("n_success", 0)) >= 3)
            round_rec = {
                "rc": rc,
                "n_success": summary.get("n_success") if summary else None,
                "stop_reason": summary.get("stop_reason") if summary else None,
                "elapsed_s": summary.get("elapsed_s") if summary else None,
                "picks": [
                    {
                        "material": p.get("material"),
                        "strategy_primitive": p.get("strategy_primitive"),
                        "motion_ok": p.get("motion_ok"),
                        "success": p.get("success"),
                        "episode_dir": p.get("episode_dir"),
                    }
                    for p in ((summary or {}).get("picks") or [])
                ],
                "ok": round_ok,
            }
            if not round_ok:
                print(f"[loop #{cycle_idx}] round 미완/오류(rc={rc}): {tail[-250:]}", flush=True)

        cycle_ok = scatter_ok and round_ok
        self._consecutive_failures = 0 if cycle_ok else (self._consecutive_failures + 1)
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cycle": cycle_idx,
            "preset": preset.name,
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
        while max_cycles <= 0 or cycle < max_cycles:
            ok_safe, safe_reason = self.check_safety()
            if not ok_safe:
                halt_reason = safe_reason
                break
            cycle += 1
            print(
                f"[loop #{cycle}] 시작 (preset={self.presets[(cycle - 1) % len(self.presets)].name}, max={max_cycles or '∞'})",
                flush=True,
            )
            self._write_status(
                {
                    "state": "running",
                    "cycle": cycle,
                    "passed_cycles": passed_cycles,
                    "consecutive_failures": self._consecutive_failures,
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
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            if self._consecutive_failures >= self.policy.max_consecutive_failures:
                halt_reason = f"max_consecutive_failures({self._consecutive_failures})"
                break
            if max_cycles <= 0 or cycle < max_cycles:
                self._cooldown()

        final_status = {
            "state": "stopped",
            "halt_reason": halt_reason,
            "cycles_started": cycle,
            "passed_cycles": passed_cycles,
            "consecutive_failures": self._consecutive_failures,
            "policy": {
                **asdict(self.policy),
                "stop_file": str(self.policy.stop_file),
            },
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._write_status(final_status)
        print(json.dumps(final_status, ensure_ascii=False, indent=2), flush=True)
        return 0 if self._consecutive_failures < self.policy.max_consecutive_failures else 1


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Dofbot_LKW 분산↔정렬 무한 반복 내구 테스트")
    ap.add_argument("--approved", action="store_true", help="실기 팔 구동 승인 플래그")
    ap.add_argument("--max-cycles", type=int, default=0, help="최대 사이클 수(0=무한 반복)")
    ap.add_argument("--cooldown-s", type=float, default=8.0, help="사이클 사이 냉각 대기(s)")
    ap.add_argument("--max-consecutive-failures", type=int, default=2, help="연속 실패 시 안전 중단 한계")
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="최소 디스크 여유 공간(GB)")
    ap.add_argument("--robot-url", default="http://127.0.0.1:5560")
    ap.add_argument("--cam-url", default="http://169.254.10.10:5558")
    return ap


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    return _build_parser().parse_args(argv)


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
        robot_url=args.robot_url,
        cam_url=args.cam_url,
    )

    def _on_signal(_signum: int, _frame: Any) -> None:
        runner.request_stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    return runner.run(max_cycles=int(args.max_cycles))


if __name__ == "__main__":
    raise SystemExit(main())

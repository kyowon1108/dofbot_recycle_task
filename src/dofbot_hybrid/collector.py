"""고속 실기 데이터 수집기 및 LeRobot/exFAT 패키징 도우미.

Oracle(단순 통합 규칙) 실행 또는 텔레옵 동안 10Hz로 (state, action, top, wrist, task, phase)를
기록하고, exFAT에서 생기는 AppleDouble(`._*`)을 제거한 뒤 `COPYFILE_DISABLE=1` tar로 묶는다.

- 단위: `state_deg`/`action_deg`는 서보 6축 각도(도, `j1_base..j6_gripper`).
- 이미지: `top_jpeg`/`wrist_jpeg`는 인코딩된 바이트(JPEG 또는 PNG). 이름은 호환을 위해 유지한다.
- 단계(phase) 태그: `STANDARD_PHASES` 6종만 허용한다(옵션 3 국소 파지 데이터셋 슬라이싱 기준).
- 원자료 형식(`RAW_SCHEMA`): `<episode>/meta.json` + `<episode>/frames.pkl`(StepFrame dict 목록).
실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import threading
import time
import zlib
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import DATASETS_DIR, load_task_spec

# 2026-12-07 옵션 3 설계: Oracle 전구간을 이 순서로 태깅한다(정해진 순서, 각 단계는 연속 구간 1개가 정상).
STANDARD_PHASES: Tuple[str, ...] = ("approach", "grasp", "lift", "carry", "drop", "retreat")
RAW_SCHEMA = "dofbot_real_raw_v2"  # v1: phase="run" 단일 태그, StepFrame 객체 pickle


def validate_phase(phase: str) -> str:
    """표준 단계 이름이면 소문자 정규화 값을, 아니면 `ValueError`를 낸다."""
    name = str(phase).strip().lower()
    if name not in STANDARD_PHASES:
        raise ValueError(f"알 수 없는 단계 태그: {phase!r} (가능: {list(STANDARD_PHASES)})")
    return name


def phase_segments(phases: Sequence[str]) -> List[Dict[str, Any]]:
    """단계 열을 연속 구간(run-length)으로 묶는다. `end`는 끝 미포함 인덱스."""
    segs: List[Dict[str, Any]] = []
    for i, p in enumerate(phases):
        if segs and segs[-1]["phase"] == p:
            segs[-1]["end"] = i + 1
            segs[-1]["n"] += 1
        else:
            segs.append({"phase": p, "start": i, "end": i + 1, "n": 1})
    return segs


def summarize_phases(phases: Sequence[str], fps: int) -> Dict[str, Any]:
    """meta.json에 넣을 단계별 프레임 수 통계.

    반환 키:
      phase_counts      표준 6단계 각각의 프레임 수(없으면 0) + 비표준 태그가 있으면 그 수
      phase_seconds     phase_counts / fps
      phase_segments    연속 구간 목록 [{phase, start, end, n}]
      phase_order_ok    모든 태그가 표준이고, 각 단계가 연속 구간 1개이며, 표준 순서를 지키면 True
      missing_phases    한 프레임도 없는 표준 단계
    """
    counts: Dict[str, int] = {p: 0 for p in STANDARD_PHASES}
    for p in phases:
        counts[p] = counts.get(p, 0) + 1
    segs = phase_segments(phases)
    seg_names = [s["phase"] for s in segs]
    all_standard = all(p in STANDARD_PHASES for p in seg_names)
    order_ok = (
        all_standard
        and len(seg_names) == len(set(seg_names))
        and seg_names == sorted(seg_names, key=STANDARD_PHASES.index)
    )
    fps = max(int(fps), 1)
    return {
        "phase_counts": counts,
        "phase_seconds": {p: round(n / fps, 3) for p, n in counts.items()},
        "phase_segments": segs,
        "phase_order_ok": bool(order_ok),
        "missing_phases": [p for p in STANDARD_PHASES if counts[p] == 0],
    }


@dataclass
class StepFrame:
    t_mono: float
    state_deg: List[float]
    action_deg: List[float]
    top_jpeg: Optional[bytes] = None  # 리본(위) 카메라 인코딩 바이트(JPEG/PNG)
    wrist_jpeg: Optional[bytes] = None  # 손목 카메라 인코딩 바이트(JPEG/PNG)
    phase: str = "approach"  # STANDARD_PHASES 중 하나 (v1 원자료는 "run")
    frame_index: int = -1  # 에피소드 내 0부터의 순번 (v1 원자료는 -1)
    attempt_index: int = 0  # 재파지 시도 번호(0부터 시작, v1/v2 호환 기본값 0)
    step_label: str = ""  # 세부 동작 라벨(v1/v2 호환 기본값 "")
    wrist_is_fresh: bool = True  # 직전 프레임 대비 손목 카메라 바이트 변경 여부

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_any(cls, obj: Any) -> "StepFrame":
        """dict(v2) 또는 StepFrame 객체(v1 pickle)를 StepFrame으로 변환한다."""
        if isinstance(obj, StepFrame):
            for f in fields(cls):
                if f.name not in obj.__dict__ and f.default is not MISSING:
                    setattr(obj, f.name, f.default)
            return obj
        names = {f.name for f in fields(cls)}
        data = {k: v for k, v in dict(obj).items() if k in names}
        data.setdefault("phase", "unknown")  # 태그 없는 원자료를 approach로 오인하지 않게 표시
        return cls(**data)


@dataclass
class EpisodeBuffer:
    episode_id: str
    material: str
    task_prompt: str
    source_mode: str = "oracle_real"  # "oracle_real" | "teleop_real"
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    steps: List[StepFrame] = field(default_factory=list)
    success: bool = False
    note: str = ""
    episode_meta: Dict[str, Any] = field(default_factory=dict)
    prev_top_crc: Optional[int] = None
    prev_wrist_crc: Optional[int] = None
    unique_frames: Dict[str, int] = field(default_factory=lambda: {"top": 0, "wrist": 0})
    cur_stale_run: Dict[str, int] = field(default_factory=lambda: {"top": 0, "wrist": 0})
    max_stale_run: Dict[str, int] = field(default_factory=lambda: {"top": 0, "wrist": 0})


def _track_camera_crc(buf: EpisodeBuffer, key: str, data: Optional[bytes]) -> bool:
    """직전 프레임과 CRC32를 비교해 신선 여부(is_fresh)와 정체 통계를 갱신한다."""
    if data is None:
        buf.cur_stale_run[key] = 0
        return True
    crc = zlib.crc32(data)
    prev_attr = "prev_top_crc" if key == "top" else "prev_wrist_crc"
    prev_crc = getattr(buf, prev_attr)
    is_fresh = crc != prev_crc
    if is_fresh:
        buf.unique_frames[key] += 1
        buf.cur_stale_run[key] = 0
    else:
        buf.cur_stale_run[key] += 1
        if buf.cur_stale_run[key] > buf.max_stale_run[key]:
            buf.max_stale_run[key] = buf.cur_stale_run[key]
    setattr(buf, prev_attr, crc)
    return is_fresh


def _write_episode_files(ep_dir: Path, buf_snapshot: EpisodeBuffer, meta_dict: Dict[str, Any]) -> None:
    """임시 파일(.tmp)에 쓴 뒤 `os.replace`로 교체한다. `meta.json`을 마지막에 둔다."""
    ep_dir.mkdir(parents=True, exist_ok=True)
    tmp_frames = ep_dir / "frames.pkl.tmp"
    with tmp_frames.open("wb") as fh:
        pickle.dump([s.to_dict() for s in buf_snapshot.steps], fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_frames, ep_dir / "frames.pkl")
    # meta.json을 마지막에 써서 "meta.json 있음 = 완전한 에피소드"가 되게 한다
    tmp_meta = ep_dir / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_meta, ep_dir / "meta.json")


class EpisodeRecorder:
    """실기 에피소드를 `datasets/real_raw/<episode_id>/`에 빠르게 기록한다.

    사용 예 (Oracle 루프):
        rec.start("paper")
        rec.set_phase("approach");  rec.record_step(state, action, top_jpeg=t, wrist_jpeg=w)  # 반복
        rec.set_phase("grasp");     ...
        rec.finish(success=True)
    """

    def __init__(self, out_dir: Optional[Path] = None, fps: int = 10):
        self.out_dir = Path(out_dir or (DATASETS_DIR / "real_raw"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self._task_spec = load_task_spec()
        self._buf: Optional[EpisodeBuffer] = None
        self._phase: Optional[str] = None
        self._attempt_index: int = 0
        self._step_label: str = ""
        self._pending_lock = threading.Lock()
        self._pending_threads: List[threading.Thread] = []
        self._pending_dirs: Set[Path] = set()
        self._async_errors: List[Tuple[Path, BaseException]] = []

    @property
    def current_phase(self) -> Optional[str]:
        return self._phase

    def start(self, material: str, *, source_mode: str = "oracle_real", episode_id: str = "") -> str:
        objs = self._task_spec["small_set_objects"]
        if material not in objs:
            raise ValueError(f"알 수 없는 재질: {material}")
        eid = episode_id or f"{time.strftime('%Y%m%d_%H%M%S')}_{material}"
        self._buf = EpisodeBuffer(
            episode_id=eid,
            material=material,
            task_prompt=str(objs[material]["prompt_en"]),
            source_mode=source_mode,
        )
        self._phase = None
        self._attempt_index = 0
        self._step_label = ""
        return eid

    def set_phase(self, phase: str) -> str:
        """이후 `record_step()`에 붙일 현재 단계를 바꾼다. 표준 단계가 아니면 `ValueError`."""
        self._phase = validate_phase(phase)
        return self._phase

    def set_attempt(self, attempt_index: int, step_label: str = "") -> None:
        """이후 `record_step()`에 붙일 재파지 시도 번호와 동작 라벨을 설정한다."""
        self._attempt_index = int(attempt_index)
        self._step_label = str(step_label)

    def set_episode_meta(self, **kwargs: Any) -> None:
        """에피소드 종료 시 `meta.json`에 기록할 구조화 메타데이터를 저장/갱신한다."""
        if self._buf is None:
            raise RuntimeError("start()를 먼저 호출해야 합니다.")
        self._buf.episode_meta.update(kwargs)

    update_episode_meta = set_episode_meta

    def camera_health(self) -> Dict[str, Dict[str, int]]:
        """현재 버퍼의 카메라별 고유 프레임 수와 최대 연속 정체 길이를 반환한다."""
        if self._buf is None:
            return {
                "unique_frames": {"top": 0, "wrist": 0},
                "max_stale_run": {"top": 0, "wrist": 0},
            }
        return {
            "unique_frames": dict(self._buf.unique_frames),
            "max_stale_run": dict(self._buf.max_stale_run),
        }

    def record_step(
        self,
        state_deg: Sequence[float],
        action_deg: Sequence[float],
        *,
        top_jpeg: Optional[bytes] = None,
        wrist_jpeg: Optional[bytes] = None,
        phase: Optional[str] = None,
    ) -> None:
        """한 프레임을 버퍼에 추가한다. `phase`를 주면 그 값, 아니면 `set_phase()`로 정한 현재 단계를 쓴다."""
        if self._buf is None:
            raise RuntimeError("start()를 먼저 호출해야 합니다.")
        if phase is not None:
            tag = validate_phase(phase)
        elif self._phase is not None:
            tag = self._phase
        else:
            raise RuntimeError("단계 태그가 없습니다. set_phase() 또는 phase= 인자를 지정하세요.")
        if len(state_deg) < 6 or len(action_deg) < 6:
            raise ValueError("state_deg/action_deg는 6축 이상이어야 합니다.")
        _track_camera_crc(self._buf, "top", top_jpeg)
        wrist_is_fresh = _track_camera_crc(self._buf, "wrist", wrist_jpeg)
        self._buf.steps.append(
            StepFrame(
                t_mono=time.monotonic(),
                state_deg=[float(v) for v in state_deg[:6]],
                action_deg=[float(v) for v in action_deg[:6]],
                top_jpeg=top_jpeg,
                wrist_jpeg=wrist_jpeg,
                phase=tag,
                frame_index=len(self._buf.steps),
                attempt_index=self._attempt_index,
                step_label=self._step_label,
                wrist_is_fresh=wrist_is_fresh,
            )
        )

    def rename_episode(self, episode_id: str) -> None:
        """기록 중인 에피소드의 id(=저장 폴더 이름)를 바꾼다. `finish()`가 FileExistsError일 때 사용."""
        if self._buf is None:
            raise RuntimeError("기록 중인 에피소드가 없습니다.")
        self._buf.episode_id = str(episode_id)

    def discard(self) -> None:
        """기록 중인 에피소드를 저장하지 않고 버린다(비상 정지·중단 시)."""
        self._buf = None
        self._phase = None
        self._attempt_index = 0
        self._step_label = ""

    def _prepare_finish(self, *, success: bool, note: str = "") -> Tuple[Path, EpisodeBuffer, Dict[str, Any]]:
        if self._buf is None:
            raise RuntimeError("기록 중인 에피소드가 없습니다.")
        ep_dir = self.out_dir / self._buf.episode_id
        with self._pending_lock:
            pending_conflict = ep_dir in self._pending_dirs
        if pending_conflict or (ep_dir / "meta.json").exists() or (ep_dir / "frames.pkl").exists():
            raise FileExistsError(f"원자료가 이미 있습니다(덮어쓰기 금지): {ep_dir}")
        self._buf.success = bool(success)
        self._buf.note = note
        steps = self._buf.steps
        t = [s.t_mono for s in steps]
        # 원자료는 빠른 pickle(dict 목록) + 메타 JSON으로 저장 후 배치로 LeRobot v3.0 변환
        meta: Dict[str, Any] = {
            "schema": RAW_SCHEMA,
            "episode_id": self._buf.episode_id,
            "material": self._buf.material,
            "task": self._buf.task_prompt,
            "source_mode": self._buf.source_mode,
            "created_at": self._buf.created_at,
            "fps": self.fps,
            "n_steps": len(steps),
            "duration_s": round(t[-1] - t[0], 3) if len(t) > 1 else 0.0,
            "success": self._buf.success,
            "note": self._buf.note,
            "standard_phases": list(STANDARD_PHASES),
            "camera_frames": {
                "top": sum(1 for s in steps if s.top_jpeg),
                "wrist": sum(1 for s in steps if s.wrist_jpeg),
            },
            "camera_health": {
                "unique_frames": dict(self._buf.unique_frames),
                "max_stale_run": dict(self._buf.max_stale_run),
            },
        }
        meta.update(summarize_phases([s.phase for s in steps], self.fps))
        for k, v in self._buf.episode_meta.items():
            if k not in meta:
                meta[k] = v
        return ep_dir, self._buf, meta

    def finish(self, *, success: bool, note: str = "") -> Path:
        """버퍼를 `<out_dir>/<episode_id>/`에 저장한다.

        같은 폴더에 이미 에피소드가 있으면 원자료 보호를 위해 `FileExistsError`(버퍼는 유지되므로
        `rename_episode()` 후 다시 `finish()` 가능).
        두 파일 모두 임시 파일에 쓴 뒤 `os.replace`로 바꾸고, meta.json을 마지막에 둔다.
        """
        ep_dir, buf_snapshot, meta = self._prepare_finish(success=success, note=note)
        _write_episode_files(ep_dir, buf_snapshot, meta)
        self._buf = None
        self._phase = None
        self._attempt_index = 0
        self._step_label = ""
        return ep_dir

    def finish_async(self, *, success: bool, note: str = "") -> Path:
        """충돌 검사 후 버퍼를 즉시 비우고 백그라운드 데몬 스레드에서 원자적으로 저장한다."""
        ep_dir, buf_snapshot, meta = self._prepare_finish(success=success, note=note)
        self._buf = None
        self._phase = None
        self._attempt_index = 0
        self._step_label = ""

        def _worker() -> None:
            try:
                _write_episode_files(ep_dir, buf_snapshot, meta)
            except BaseException as exc:
                with self._pending_lock:
                    self._async_errors.append((ep_dir, exc))
            finally:
                with self._pending_lock:
                    self._pending_dirs.discard(ep_dir)
                    me = threading.current_thread()
                    self._pending_threads = [t for t in self._pending_threads if t.is_alive() and t is not me]

        th = threading.Thread(target=_worker, name=f"rec-save-{buf_snapshot.episode_id}", daemon=True)
        with self._pending_lock:
            self._pending_dirs.add(ep_dir)
            self._pending_threads.append(th)
        th.start()
        return ep_dir

    def flush_pending(self, timeout: float = 10.0) -> None:
        """`finish_async()`로 시작한 백그라운드 저장 스레드가 모두 끝날 때까지 대기한다."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            with self._pending_lock:
                threads = [t for t in self._pending_threads if t.is_alive()]
            if not threads:
                return
            for th in threads:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return
                th.join(timeout=rem)


def load_episode(ep_dir: Path) -> Tuple[Dict[str, Any], List[StepFrame]]:
    """`meta.json` + `frames.pkl`을 읽는다(v1 StepFrame pickle과 v2 dict pickle 모두 지원)."""
    ep_dir = Path(ep_dir)
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    with (ep_dir / "frames.pkl").open("rb") as fh:
        raw = pickle.load(fh)
    return meta, [StepFrame.from_any(o) for o in raw]


def strip_apple_double(root_dir: Path) -> int:
    """exFAT에서 macOS가 생성한 `._*` AppleDouble 파일을 모두 삭제한다."""
    removed = 0
    for p in Path(root_dir).rglob("._*"):
        if p.is_file():
            p.unlink()
            removed += 1
    return removed


def package_dataset_tar(dataset_dir: Path, tar_path: Path) -> Path:
    """`._*`를 제거하고 `COPYFILE_DISABLE=1`로 Colab 업로드용 tar를 생성한다."""
    dataset_dir = Path(dataset_dir)
    tar_path = Path(tar_path)
    strip_apple_double(dataset_dir)
    env = dict(os.environ, COPYFILE_DISABLE="1")
    subprocess.run(
        ["tar", "-cf", str(tar_path), "-C", str(dataset_dir.parent), dataset_dir.name],
        check=True,
        env=env,
    )
    return tar_path

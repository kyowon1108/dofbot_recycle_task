"""옵션 3: 전구간 10Hz Oracle 원자료 → LeRobot v3.0 데이터셋 이중 빌드 (full + grasp_only).

입력: `datasets/real_raw/<episode>/{meta.json, frames.pkl}` (`dofbot_hybrid.collector.EpisodeRecorder`가 기록)
출력:
  (a) `datasets/lerobot/<name>_full/`   전구간 (SmolVLA 전구간 학습용)
  (b) `datasets/lerobot/<name>_grasp/`  에피소드마다 approach 마지막 N프레임 + grasp 전체 + lift 처음 M프레임
                                         (기본 N=M=10 = 10fps 기준 1초, 국소 파지 전용)
  각 데이터셋 루트에 `option3_index.json`(원본 에피소드·원본 프레임 구간·단계 통계·빌드 옵션)을 남긴다.

exFAT 주의(2026-12-07 실측): LeRobot 0.6.1은 영상 인코딩 뒤 `images/` 임시 PNG 폴더를 `shutil.rmtree`로 지우는데,
exFAT(`/Volumes/KAPR`)에서는 `frame-*.png`를 지울 때 macOS가 짝 `._frame-*.png`도 함께 지워 rmtree가
`FileNotFoundError`로 죽는다. 그래서 데이터셋은 항상 APFS 임시 폴더(`--staging-dir`, 기본 시스템 임시 폴더)에서
만들고 검증한 뒤, 출력 폴더 옆 `<out>.incoming`으로 복사하고 이름 바꾸기로 교체한다(기존 데이터셋은 교체 직전까지 유지).

메모리: 계획 단계에서는 단계 열·길이만 들고, 이미지 바이트는 쓰기 단계에서 에피소드 하나씩 읽고 버린다.

특징(feature)은 `dofbot-team/data/lkw/lerobot/sim_small_v1`과 같다(이름·dtype·모양 일치, 병합 가능):
  observation.state         (6,) float32  서보 6축(도) j1_base..j6_gripper
  action                    (6,) float32  목표 서보 6축(도)
  observation.images.top    (240,320,3) video  리본(위) 카메라 (--image-size 로 변경 가능)
  observation.images.wrist  (240,320,3) video  손목 카메라
  task 문자열: meta.json "task" (configs/task_spec.json prompt_en)
단계 태그는 데이터셋 feature 로 넣지 않는다(sim_small_v1 스키마 유지). 필요하면 option3_index.json 을 쓴다.

참고 원본(읽기 전용): dofbot-team/members/LKW/LKW_to_lerobot.py (2026-11-22),
                      wt/*/members/LKW/colab/build_dataset.py (2026-12-05, sim_small_v1 생성기)

사용법 (lerobot 0.6.1, 맥북 venv):
  PY=/Users/kapr/Projects/University/dofbot/.venv/bin/python
  $PY scripts/build_option3_datasets.py --name real_o3_v1 --dry-run        # 거르기·슬라이스 통계만
  $PY scripts/build_option3_datasets.py --name real_o3_v1 --overwrite --tar
  $PY scripts/build_option3_datasets.py --name real_o3_v1 --only grasp --pre 10 --post 10
실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dofbot_hybrid.collector import (  # noqa: E402
    STANDARD_PHASES,
    load_episode,
    package_dataset_tar,
    phase_segments,
    strip_apple_double,
)
from dofbot_hybrid.vla_augment import OFFLINE_AUG_PROFILES, augment_episode_slice  # noqa: E402

FPS = 10  # 2026-12-05 sim_small_v1 info.json fps=10 (실측 파일)
IMAGE_SIZE = (240, 320)  # (H, W) sim_small_v1 info.json observation.images.* shape (실측 파일)
JOINTS = ["j1_base", "j2_shoulder", "j3_elbow", "j4_wrist_pitch", "j5_wrist_roll", "j6_gripper"]
CAMS = {"observation.images.top": "top_jpeg", "observation.images.wrist": "wrist_jpeg"}
KINDS = ("full", "grasp")
DEFAULT_SRC = ROOT / "datasets" / "real_raw"
DEFAULT_OUT = ROOT / "datasets" / "lerobot"
MAX_FILL_GAP = 3  # 연속 빈/손상 사진 허용 길이(프레임). 10fps에서 0.3초. 추정값(실기 미측정)
DT_BAD_FACTOR = 2.0  # 프레임 간격 > 2/fps(=0.2s)면 지연 경고. LKW_to_lerobot.py DT_BAD=0.2 준용


class DatasetVerifyError(RuntimeError):
    """재로드 검증 불일치 (`python -O`에서도 사라지지 않도록 assert 대신 사용)."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise DatasetVerifyError(msg)


# ---------------------------------------------------------------- 스키마 · 슬라이스


def build_features(image_size: Tuple[int, int] = IMAGE_SIZE) -> Dict[str, Any]:
    """sim_small_v1과 같은 feature 정의(LeRobot v3.0)."""
    img = {"dtype": "video", "shape": (int(image_size[0]), int(image_size[1]), 3), "names": ["height", "width", "channels"]}
    return {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(JOINTS)},
        "action": {"dtype": "float32", "shape": (6,), "names": list(JOINTS)},
        "observation.images.top": dict(img),
        "observation.images.wrist": dict(img),
    }


def grasp_window(phases: Sequence[str], pre: int = 10, post: int = 10) -> Optional[Dict[str, Any]]:
    """국소 파지 구간 [start, end)을 찾는다. grasp 단계가 없으면 None.

    grasp 구간이 여러 개(재시도)면 바로 뒤가 lift인 구간 중 **마지막**(=성공한 시도)을, 그런 구간이 없으면
    마지막 grasp 구간을 쓴다. 그 앞의 연속 approach 프레임 중 마지막 `pre`개, 뒤의 연속 lift 프레임 중
    처음 `post`개를 붙인다. 모자라면 있는 만큼만 붙이고 short_* 플래그로 알린다.
    """
    if pre < 0 or post < 0:
        raise ValueError("pre/post는 0 이상이어야 합니다: %s/%s" % (pre, post))
    phases = list(phases)
    segs = phase_segments(phases)
    gidx = [i for i, s in enumerate(segs) if s["phase"] == "grasp"]
    if not gidx:
        return None
    pick = next((i for i in reversed(gidx) if i + 1 < len(segs) and segs[i + 1]["phase"] == "lift"), gidx[-1])
    g = segs[pick]
    start = g["start"]
    while start > 0 and g["start"] - start < pre and phases[start - 1] == "approach":
        start -= 1
    end = g["end"]
    while end < len(phases) and end - g["end"] < post and phases[end] == "lift":
        end += 1
    return {
        "start": start,
        "end": end,
        "n": end - start,
        "approach_tail": g["start"] - start,
        "grasp": g["n"],
        "lift_head": end - g["end"],
        "grasp_segments": len(gidx),
        "short_approach": g["start"] - start < pre,
        "short_lift": end - g["end"] < post,
    }


# ---------------------------------------------------------------- 이미지


def decode_image(buf: bytes, size: Tuple[int, int]) -> np.ndarray:
    """JPEG/PNG 바이트 → (H,W,3) uint8 RGB. 크기가 다르면 BOX 리샘플로 맞춘다(비율은 호출자 책임: 두 카메라 모두 4:3)."""
    im = Image.open(io.BytesIO(buf)).convert("RGB")
    h, w = size
    if im.size != (w, h):
        im = im.resize((w, h), Image.Resampling.BOX)
    return np.asarray(im, dtype=np.uint8)


def fill_missing(values: List[Any]) -> Tuple[List[Any], int, int]:
    """None 칸을 가장 가까운 앞(없으면 뒤) 값으로 채운다. (LKW_to_lerobot.clean_steps 규칙)

    반환: (채운 목록, 채운 개수, 가장 긴 연속 None 길이). 전부 None이면 값은 None 그대로.
    """
    out = list(values)
    filled = longest = run = 0
    last = None
    for i, v in enumerate(values):
        if v is not None:
            last, run = v, 0
            continue
        run += 1
        longest = max(longest, run)
        nxt = next((values[j] for j in range(i + 1, len(values)) if values[j] is not None), None)
        out[i] = last if last is not None else nxt
        filled += 1
    return out, filled, longest


def load_slice(
    d: Path, start: int, end: int, image_size: Tuple[int, int] = IMAGE_SIZE, max_fill_gap: int = MAX_FILL_GAP
) -> Tuple[Dict[str, Any], List[Any], Dict[str, List[np.ndarray]], Dict[str, Any]]:
    """에피소드 하나의 [start, end) 구간을 읽어 이미지를 디코딩한다.

    빈 사진(None)·디코딩 실패 사진은 같은 구간 안의 가장 가까운 사진으로 채운다. 연속 결손이 `max_fill_gap`을
    넘거나 구간 안에 사진이 하나도 없으면 ValueError(이 에피소드만 건너뜀).
    반환: (meta, steps, {카메라: [이미지]}, 보고 dict)
    """
    meta, steps = load_episode(d)
    steps = steps[start:end]
    if not steps:
        raise ValueError("빈 구간 [%d, %d)" % (start, end))
    images: Dict[str, List[np.ndarray]] = {}
    rep: Dict[str, Any] = {"filled_images": {}, "corrupt_images": {}}
    for key, attr in CAMS.items():
        arrs: List[Optional[np.ndarray]] = []
        corrupt = 0
        for s in steps:
            buf = getattr(s, attr)
            arr = None
            if buf:
                try:
                    arr = decode_image(buf, image_size)
                except Exception:  # PIL.UnidentifiedImageError, 잘린 JPEG(OSError) 등
                    corrupt += 1
            arrs.append(arr)
        arrs, filled, longest = fill_missing(arrs)
        if arrs[0] is None:
            raise ValueError("%s 구간 안에 읽을 수 있는 사진이 없음" % key)
        if longest > max_fill_gap:
            raise ValueError("%s 연속 결손 %d프레임 > 허용 %d" % (key, longest, max_fill_gap))
        images[key] = arrs
        rep["filled_images"][key] = filled
        rep["corrupt_images"][key] = corrupt
    return meta, steps, images, rep


# ---------------------------------------------------------------- 원자료 읽기 · 거르기


@dataclass
class EpisodePlan:
    """계획 단계 정보(이미지 바이트 없음)."""

    dir: Path
    meta: Dict[str, Any]
    phases: List[str]
    rep: Dict[str, Any]


def scan_episodes(
    src: Path, *, include_failed: bool = False, materials: Optional[Sequence[str]] = None, fps: int = FPS
) -> Tuple[List[Path], List[Tuple[str, str]]]:
    """변환 대상 에피소드 폴더와 (이름, 뺀 이유) 목록을 돌려준다."""
    keep: List[Path] = []
    skipped: List[Tuple[str, str]] = []
    for d in sorted(p for p in Path(src).iterdir() if p.is_dir()):
        if d.name.startswith(("_", ".")):
            skipped.append((d.name, "모의·숨김 폴더"))
            continue
        if not (d / "meta.json").exists() or not (d / "frames.pkl").exists():
            skipped.append((d.name, "meta.json/frames.pkl 없음(불완전)"))
            continue
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except Exception as ex:
            skipped.append((d.name, "meta.json 읽기 실패: %s" % ex))
            continue
        if not meta.get("success") and not include_failed:
            skipped.append((d.name, "실패 에피소드: %s" % (meta.get("note") or "-")))
            continue
        if materials and meta.get("material") not in materials:
            skipped.append((d.name, "재질 제외: %s" % meta.get("material")))
            continue
        if int(meta.get("fps", -1)) != int(fps):
            skipped.append((d.name, "fps 불일치: %s != %s" % (meta.get("fps"), fps)))
            continue
        keep.append(d)
    return keep, skipped


def plan_episode(d: Path, fps: int = FPS) -> EpisodePlan:
    """에피소드를 한 번 읽어 검사·통계만 남기고 이미지 바이트는 버린다. 쓸 수 없으면 ValueError."""
    meta, steps = load_episode(d)
    if not steps:
        raise ValueError("프레임 0개")
    if not meta.get("task"):
        raise ValueError("task 문자열 없음")
    for s in steps:
        if len(s.state_deg) != 6 or len(s.action_deg) != 6:
            raise ValueError("state/action 6축 아님 (frame %d)" % s.frame_index)
    rep: Dict[str, Any] = {"dir": d.name, "material": meta.get("material"), "task": meta.get("task"), "n_raw": len(steps)}
    rep["camera_frames"] = {k: sum(1 for s in steps if getattr(s, a)) for k, a in CAMS.items()}
    for k, n in rep["camera_frames"].items():
        if n == 0:
            raise ValueError("%s 사진이 하나도 없음" % k)
    phases = [s.phase for s in steps]
    rep["unknown_phases"] = sorted({p for p in phases if p not in STANDARD_PHASES})
    rep["phase_segments"] = phase_segments(phases)
    rep["phase_counts"] = {p: phases.count(p) for p in STANDARD_PHASES}
    stored = meta.get("phase_counts")
    rep["meta_phase_counts_match"] = None if stored is None else all(
        stored.get(p, 0) == n for p, n in rep["phase_counts"].items())
    # 실제 기록 주기 (LeRobot timestamp는 frame_index/fps로 다시 매겨지므로 지연은 여기서만 보인다)
    t = np.array([s.t_mono for s in steps], dtype=float)
    dt = np.diff(t) if len(t) > 1 else np.zeros(0)
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    rep["timing"] = {
        "duration_s": round(dur, 3),
        "effective_hz": round((len(t) - 1) / dur, 2) if dur > 0 else None,
        "dt_max_s": round(float(dt.max()), 3) if len(dt) else None,
        "dt_slow_count": int((dt > DT_BAD_FACTOR / fps).sum()),
    }
    return EpisodePlan(dir=d, meta=meta, phases=phases, rep=rep)


# ---------------------------------------------------------------- 쓰기 · 검증 · 교체


def write_dataset(
    out: Path,
    repo_id: str,
    items: List[Tuple[EpisodePlan, int, int, Dict[str, Any]]],
    *,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    max_fill_gap: int = MAX_FILL_GAP,
    fps: int = FPS,
    robot_type: str = "dofbot",
    aug_copies: int = 0,
    aug_profile: str = "dofbot_shake",
    aug_seed: int = 42,
    parallel_encoding: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    """(계획, 시작, 끝, 색인 dict) 목록으로 LeRobot v3.0 데이터셋 하나를 만든다. 에피소드 하나씩 읽고 버린다.

    `aug_copies > 0` 이면 각 원본 에피소드 뒤에 물리 연동 카메라 흔들림 변형본을 `aug_copies`개 추가한다.
    `parallel_encoding`은 LeRobot `save_episode(parallel_encoding=...)`로 그대로 넘긴다. 기본 True(카메라별 spawn
    프로세스에서 인코딩)는 에피소드마다 프로세스 2개를 새로 띄워 torch·lerobot을 다시 import 하므로 에피소드당 약 4초가
    든다(2026-12-08 맥북 실측). False면 같은 `_encode_video_worker`를 같은 인자로 현재 프로세스에서 차례로 부른다
    (lerobot 0.6.1 `dataset_writer.py` 확인). 시험의 작은 데이터셋 빌드용이며, 기본 경로와 산출물이 같은지는
    `tests/test_option3_pipeline.py`가 바이트 단위로 비교한다.
    반환: (쓴 에피소드 색인 목록, 쓰기 단계에서 건너뛴 (폴더, 이유) 목록). 하나도 못 쓰면 ValueError.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if aug_copies < 0:
        raise ValueError(f"aug_copies는 0 이상이어야 합니다: {aug_copies}")
    if aug_copies > 0 and aug_profile not in OFFLINE_AUG_PROFILES:
        raise ValueError(f"알 수 없는 aug_profile: {aug_profile!r}")

    ds = LeRobotDataset.create(
        repo_id=repo_id, fps=fps, features=build_features(image_size), root=out,
        robot_type=robot_type, use_videos=True, image_writer_threads=4,
    )
    index: List[Dict[str, Any]] = []
    skipped: List[Tuple[str, str]] = []
    for src_idx, (plan, start, end, entry) in enumerate(items):
        try:
            meta, steps, images, rep = load_slice(plan.dir, start, end, image_size, max_fill_gap)
        except Exception as ex:  # 손상 pickle·사진 결손 등은 이 에피소드만 건너뜀
            skipped.append((plan.dir.name, "쓰기 단계 제외: %s" % ex))
            continue

        raw_states = np.asarray([s.state_deg for s in steps], dtype=np.float32)
        raw_actions = np.asarray([s.action_deg for s in steps], dtype=np.float32)
        raw_top = images["observation.images.top"]
        raw_wrist = images["observation.images.wrist"]
        task_text = str(meta["task"])

        for i in range(len(steps)):
            ds.add_frame({
                "observation.state": raw_states[i],
                "action": raw_actions[i],
                "observation.images.top": raw_top[i],
                "observation.images.wrist": raw_wrist[i],
                "task": task_text,
            })
        ds.save_episode(parallel_encoding=parallel_encoding)
        index.append(dict(
            entry, **rep, episode_index=len(index), n=len(steps),
            aug_copy=0, aug_profile=None,
            first_state=raw_states[0].tolist(), last_state=raw_states[-1].tolist(),
        ))

        for copy_idx in range(1, aug_copies + 1):
            ep_seed = int(aug_seed) + src_idx * 1009 + copy_idx * 97
            aug_states, aug_actions, aug_top, aug_wrist, aug_meta = augment_episode_slice(
                raw_states, raw_actions, raw_top, raw_wrist,
                profile=aug_profile, seed=ep_seed,
            )
            for i in range(len(steps)):
                ds.add_frame({
                    "observation.state": aug_states[i],
                    "action": aug_actions[i],
                    "observation.images.top": aug_top[i],
                    "observation.images.wrist": aug_wrist[i],
                    "task": task_text,
                })
            ds.save_episode(parallel_encoding=parallel_encoding)
            index.append(dict(
                entry, **rep, episode_index=len(index), n=len(steps),
                aug_copy=copy_idx, aug_profile=aug_profile, aug_seed=ep_seed, aug_meta=aug_meta,
                first_state=aug_states[0].tolist(), last_state=aug_states[-1].tolist(),
            ))

        del steps, images, raw_top, raw_wrist  # 다음 에피소드 전에 메모리 반환
    if not index:
        raise ValueError("쓸 수 있는 에피소드가 없음")
    ds.finalize()
    return index, skipped


def verify_dataset(out: Path, repo_id: str, index: Sequence[Dict[str, Any]],
                   image_size: Tuple[int, int] = IMAGE_SIZE) -> Dict[str, Any]:
    """LeRobotDataset으로 다시 읽어 에피소드 수·길이·shape·task·첫/끝 state를 확인한다. 불일치면 DatasetVerifyError."""
    import pandas as pd
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = Path(out)
    expected_lengths = [int(e["n"]) for e in index]
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    _require(info["codebase_version"] == "v3.0", "codebase_version=%s" % info["codebase_version"])
    _require(int(info["fps"]) == FPS, "fps=%s" % info["fps"])
    ds = LeRobotDataset(repo_id, root=out)
    _require(ds.num_episodes == len(index), "에피소드 수 %d != %d" % (ds.num_episodes, len(index)))
    _require(ds.num_frames == len(ds) == sum(expected_lengths),
             "프레임 수 %d/%d != %d" % (ds.num_frames, len(ds), sum(expected_lengths)))
    epi = pd.concat([pd.read_parquet(p) for p in sorted((out / "meta" / "episodes").rglob("*.parquet"))])
    lengths = [int(x) for x in epi.sort_values("episode_index")["length"]]
    _require(lengths == expected_lengths, "에피소드 길이 %s != %s" % (lengths, expected_lengths))
    h, w = image_size
    start = 0
    for ep, e in enumerate(index):
        n = int(e["n"])
        for idx, want_state in ((start, e["first_state"]), (start + n - 1, e["last_state"])):
            fr = ds[idx]
            _require(int(fr["episode_index"]) == ep, "index %d episode %d != %d" % (idx, int(fr["episode_index"]), ep))
            _require(tuple(fr["observation.state"].shape) == (6,), "state shape")
            _require(tuple(fr["action"].shape) == (6,), "action shape")
            _require(np.allclose(fr["observation.state"].numpy(), np.asarray(want_state, np.float32), atol=1e-4),
                     "episode %d state 불일치" % ep)
            for cam in CAMS:
                _require(tuple(fr[cam].shape) == (3, h, w), "%s shape %s" % (cam, tuple(fr[cam].shape)))
            _require(fr["task"] == e["task"], "task %r != %r" % (fr["task"], e["task"]))
        start += n
    return {"root": str(out), "episodes": ds.num_episodes, "frames": ds.num_frames,
            "lengths": lengths, "tasks": sorted({e["task"] for e in index})}


def rmtree_exfat(path: Path) -> None:
    """exFAT에서도 안전한 rmtree: `._*`를 먼저 지우고, 이미 사라진 항목(FileNotFoundError)은 무시한다."""
    path = Path(path)
    if not path.exists():
        return
    strip_apple_double(path)

    def _onexc(func, p, exc):
        if not isinstance(exc, FileNotFoundError):
            raise exc

    shutil.rmtree(path, onexc=_onexc)


def _tree_stats(root: Path) -> Tuple[int, int]:
    files = [p for p in Path(root).rglob("*") if p.is_file() and not p.name.startswith("._")]
    return len(files), sum(p.stat().st_size for p in files)


def install_dataset(stage: Path, out: Path) -> int:
    """스테이징 데이터셋을 `<out>.incoming`으로 복사·대조한 뒤 이름 바꾸기로 교체한다. 지운 `._*` 수를 반환.

    복사가 실패하면 기존 `out`은 그대로 남는다. 교체는 out→`.old`, incoming→out, `.old` 삭제 순서.
    """
    incoming = out.with_name(out.name + ".incoming")
    old = out.with_name(out.name + ".old")
    rmtree_exfat(incoming)
    rmtree_exfat(old)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(stage, incoming, copy_function=shutil.copyfile)  # 메타데이터(xattr) 복사 안 함
    removed = strip_apple_double(incoming)
    if _tree_stats(incoming) != _tree_stats(stage):
        rmtree_exfat(incoming)
        raise OSError("복사본 파일 수·크기 불일치: %s" % incoming)
    if out.exists():
        out.rename(old)
    incoming.rename(out)
    rmtree_exfat(old)
    for d in (out, incoming, old):  # exFAT에서 폴더 옆에 생기는 `._<폴더>` 사이드카(2026-12-07 실측)
        sidecar = d.with_name("._" + d.name)
        if sidecar.is_file():
            sidecar.unlink()
            removed += 1
    return removed + strip_apple_double(out)


def make_tar(ds_dir: Path, tar_dir: Path) -> Dict[str, Any]:
    """`._*` 제거 + COPYFILE_DISABLE=1 tar. tar 안에 `._*`가 없는지 확인한다."""
    tar_dir.mkdir(parents=True, exist_ok=True)
    tar_path = package_dataset_tar(ds_dir, tar_dir / (ds_dir.name + ".tar"))
    with tarfile.open(tar_path) as tf:
        names = tf.getnames()
    junk = [n for n in names if Path(n).name.startswith("._")]
    if junk:
        raise DatasetVerifyError("tar 안에 AppleDouble: %s" % junk[:5])
    sidecar = tar_path.with_name("._" + tar_path.name)  # exFAT에서 tar 옆에 생기는 사이드카(2026-12-07 실측)
    if sidecar.is_file():
        sidecar.unlink()
    return {"tar": str(tar_path), "members": len(names), "bytes": tar_path.stat().st_size}


# ---------------------------------------------------------------- 진입점


def build(
    *,
    src: Path = DEFAULT_SRC,
    out_root: Path = DEFAULT_OUT,
    name: str,
    only: str = "both",
    include_failed: bool = False,
    materials: Optional[Sequence[str]] = None,
    pre: int = 10,
    post: int = 10,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    max_fill_gap: int = MAX_FILL_GAP,
    repo_prefix: str = "local",
    overwrite: bool = False,
    tar: bool = False,
    tar_dir: Optional[Path] = None,
    dry_run: bool = False,
    verify: bool = True,
    staging_dir: Optional[Path] = None,
    aug_copies: int = 0,
    aug_profile: str = "dofbot_shake",
    aug_seed: int = 42,
    parallel_encoding: bool = True,
    log=print,
) -> Dict[str, Any]:
    """full / grasp 데이터셋을 만들고 요약 dict를 돌려준다(테스트·CLI 공용).

    순서: 출력 경로 사전 검사 → 계획(이미지 없음) → 스테이징(APFS)에서 모든 종류 빌드·검증 → 한꺼번에 교체 → tar.
    `parallel_encoding`은 영상 인코딩 실행 위치만 바꾼다(`write_dataset` 설명). 산출물에 영향이 없으므로
    `option3_index.json`·요약에 기록하지 않는다(기본 호출의 출력 형식 유지).
    """
    src, out_root = Path(src), Path(out_root)
    kinds = KINDS if only == "both" else (only,)
    if pre < 0 or post < 0 or max_fill_gap < 0:
        raise SystemExit("--pre/--post/--max-fill-gap 은 0 이상이어야 합니다.")
    if staging_dir and str(Path(staging_dir).resolve()).startswith("/Volumes/"):
        raise SystemExit("--staging-dir 은 APFS 내부 디스크여야 합니다(exFAT 금지): %s" % staging_dir)
    outs = {k: out_root / ("%s_%s" % (name, k)) for k in kinds}
    if not dry_run and not overwrite:
        exists = [str(p) for p in outs.values() if p.exists()]
        if exists:
            raise SystemExit("이미 있습니다: %s. --overwrite 로 교체하세요." % ", ".join(exists))

    removed = 0 if dry_run else strip_apple_double(src)
    log("[option3] 원자료 %s (._* 삭제 %d개)" % (src, removed))
    dirs, skipped = scan_episodes(src, include_failed=include_failed, materials=materials)
    plans: List[EpisodePlan] = []
    for d in dirs:
        try:
            plans.append(plan_episode(d))
        except Exception as ex:  # 잘린 pickle(EOFError)·필수 키 누락(TypeError) 등도 이 에피소드만 제외
            skipped.append((d.name, "읽기 불가: %s: %s" % (type(ex).__name__, ex)))
    for n, why in skipped:
        log("  뺌 %s (%s)" % (n, why))
    if not plans:
        raise SystemExit("변환할 에피소드가 없습니다: %s" % src)

    items: Dict[str, List[Tuple[EpisodePlan, int, int, Dict[str, Any]]]] = {k: [] for k in kinds}
    grasp_skipped: List[Tuple[str, str]] = []
    bad_phase_order_cnt = 0
    zero_lift_cnt = 0
    for p in plans:
        r = p.rep
        log("  %s %-7s 프레임 %4d 단계 %s" % (r["dir"], r["material"], r["n_raw"],
                                          " ".join("%s:%d" % (k, n) for k, n in r["phase_counts"].items())))
        if r["unknown_phases"]:
            log("    주의: 비표준 단계 태그 %s" % r["unknown_phases"])
        if r.get("phase_order_ok") is False:
            bad_phase_order_cnt += 1
            log("    주의: 비정상 단계 순서(%s)" % " -> ".join(s["phase"] for s in r.get("phase_segments", [])))
        if r["meta_phase_counts_match"] is False:
            log("    주의: meta.json phase_counts 와 frames.pkl 재계산 값이 다름")
        tm = r["timing"]
        if tm["dt_slow_count"] or (tm["effective_hz"] is not None and tm["effective_hz"] < 0.8 * FPS):
            log("    주의: 기록 주기 %s Hz, 간격>%.1fs %d회(최대 %ss)"
                % (tm["effective_hz"], DT_BAD_FACTOR / FPS, tm["dt_slow_count"], tm["dt_max_s"]))
        if "full" in items:
            items["full"].append((p, 0, r["n_raw"], dict(r, src_start=0, src_end=r["n_raw"])))
        if "grasp" in items:
            win = grasp_window(p.phases, pre=pre, post=post)
            if win is None:
                grasp_skipped.append((r["dir"], "grasp 단계 없음"))
                continue
            if int(win["lift_head"]) == 0:
                zero_lift_cnt += 1
            if win["short_approach"] or win["short_lift"]:
                log("    주의: 파지 창 부족 approach %d/%d lift %d/%d" % (win["approach_tail"], pre, win["lift_head"], post))
            if win["grasp_segments"] > 1:
                log("    주의: grasp 구간 %d개(재시도) → 마지막 grasp→lift 구간 사용" % win["grasp_segments"])
            items["grasp"].append((p, win["start"], win["end"], dict(r, src_start=win["start"], src_end=win["end"], window=win)))
    if bad_phase_order_cnt or zero_lift_cnt:
        log("[option3] 경고 요약: phase_order_ok=False %d개, lift_head=0 %d개" % (bad_phase_order_cnt, zero_lift_cnt))
    for n, why in grasp_skipped:
        log("  grasp 데이터셋에서 뺌 %s (%s)" % (n, why))

    options = {"src": str(src), "fps": FPS, "image_size": list(image_size), "pre": pre, "post": post,
               "max_fill_gap": max_fill_gap, "include_failed": include_failed,
               "materials": list(materials) if materials else None,
               "aug_copies": int(aug_copies), "aug_profile": aug_profile if aug_copies > 0 else None,
               "aug_seed": int(aug_seed)}
    summary: Dict[str, Any] = dict(options, name=name, skipped=dict(skipped), grasp_skipped=dict(grasp_skipped), datasets={})
    mult = 1 + int(aug_copies)
    for kind in kinds:
        summary["datasets"][kind] = {
            "root": str(outs[kind]), "repo_id": "%s/%s" % (repo_prefix, outs[kind].name),
            "episodes": len(items[kind]) * mult, "frames": sum(e - s for _, s, e, _ in items[kind]) * mult}
        log("[option3] %s 계획 → %s (에피소드 %d, 프레임 %d)" % (
            kind, outs[kind], summary["datasets"][kind]["episodes"], summary["datasets"][kind]["frames"]))
    if dry_run:
        return summary

    stage_root = Path(tempfile.mkdtemp(prefix="option3_stage_", dir=str(staging_dir) if staging_dir else None))
    try:
        built: Dict[str, Path] = {}
        for kind in kinds:
            entry = summary["datasets"][kind]
            if not items[kind]:
                log("  주의: %s 에피소드 0개 → 빌드 생략" % kind)
                continue
            stage = stage_root / outs[kind].name
            t0 = time.time()
            try:
                index, write_skipped = write_dataset(stage, entry["repo_id"], items[kind],
                                                     image_size=image_size, max_fill_gap=max_fill_gap,
                                                     aug_copies=aug_copies, aug_profile=aug_profile, aug_seed=aug_seed,
                                                     parallel_encoding=parallel_encoding)
            except ValueError as ex:
                log("  주의: %s 빌드 생략 (%s)" % (kind, ex))
                continue
            entry.update(build_s=round(time.time() - t0, 2), episodes=len(index), frames=sum(e["n"] for e in index),
                         write_skipped=dict(write_skipped))
            for n, why in write_skipped:
                log("  %s 에서 뺌 %s (%s)" % (kind, n, why))
            (stage / "option3_index.json").write_text(json.dumps(
                dict(options, kind=kind, built_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                     standard_phases=list(STANDARD_PHASES), skipped=dict(skipped), grasp_skipped=dict(grasp_skipped),
                     write_skipped=dict(write_skipped), episodes=index),
                ensure_ascii=False, indent=1), encoding="utf-8")
            if verify:  # 기존 데이터셋을 건드리기 전에 스테이징에서 검증
                entry["verify"] = verify_dataset(stage, entry["repo_id"], index, image_size)
                log("  %s 검증 통과: 에피소드 %d 프레임 %d" % (kind, entry["verify"]["episodes"], entry["verify"]["frames"]))
            built[kind] = stage
        # 모든 종류가 빌드·검증된 뒤에만 교체 (full만 바뀌고 grasp는 옛것인 상태 방지)
        for kind in kinds:
            out = outs[kind]
            if kind in built:
                summary["datasets"][kind]["apple_double_removed"] = install_dataset(built[kind], out)
                log("[option3] %s 설치 → %s" % (kind, out))
            elif out.exists() and overwrite:
                rmtree_exfat(out)  # 새로 만들 것이 없으면 옛 데이터셋이 남아 혼동되지 않게 지움
                log("  주의: %s 새 데이터셋이 없어 기존 %s 삭제" % (kind, out))
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)

    if tar:
        for kind in built:
            t = make_tar(outs[kind], Path(tar_dir) if tar_dir else out_root.parent)
            summary["datasets"][kind]["tar"] = t
            log("  tar %s (%d entries, %.1f MB)" % (t["tar"], t["members"], t["bytes"] / 1e6))
    return summary


def _parse_size(text: str) -> Tuple[int, int]:
    h, w = (int(v) for v in text.lower().split("x"))
    return h, w


def _nonneg_int(text: str) -> int:
    v = int(text)
    if v < 0:
        raise argparse.ArgumentTypeError("0 이상이어야 합니다: %s" % text)
    return v


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description="옵션 3: real_raw → LeRobot v3.0 full + grasp_only 이중 빌드")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="원자료 폴더 (기본 datasets/real_raw)")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT), help="출력 상위 폴더 (기본 datasets/lerobot)")
    ap.add_argument("--name", required=True, help="데이터셋 이름 접두사 → <name>_full, <name>_grasp")
    ap.add_argument("--only", choices=("both",) + KINDS, default="both")
    ap.add_argument("--include-failed", action="store_true", help="실패 에피소드도 넣는다(기본: 성공만)")
    ap.add_argument("--materials", default="", help="쉼표 구분 재질 필터 (예: paper,vinyl). 비우면 전부")
    ap.add_argument("--pre", type=_nonneg_int, default=10, help="grasp 앞 approach 프레임 수 (기본 10 = 1초)")
    ap.add_argument("--post", type=_nonneg_int, default=10, help="grasp 뒤 lift 프레임 수 (기본 10 = 1초)")
    ap.add_argument("--max-fill-gap", type=_nonneg_int, default=MAX_FILL_GAP,
                    help="연속 빈/손상 사진 허용 프레임 수, 넘으면 그 에피소드 제외 (기본 3)")
    ap.add_argument("--image-size", default="%dx%d" % IMAGE_SIZE, help="HxW (기본 240x320 = sim_small_v1)")
    ap.add_argument("--repo-prefix", default="local")
    ap.add_argument("--overwrite", action="store_true", help="기존 데이터셋을 검증 통과 후 교체")
    ap.add_argument("--tar", action="store_true", help="COPYFILE_DISABLE=1 tar 생성")
    ap.add_argument("--tar-dir", default="", help="tar 저장 폴더 (기본 <out-root>/..)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--staging-dir", default="", help="LeRobot 쓰기용 APFS 임시 폴더 (기본 시스템 임시 폴더, exFAT 금지)")
    ap.add_argument("--aug-copies", type=_nonneg_int, default=0,
                    help="에피소드당 카메라 흔들림·외란 증강 복사본 수 (기본 0 = 원본만)")
    ap.add_argument("--aug-profile", choices=tuple(OFFLINE_AUG_PROFILES.keys()), default="dofbot_shake",
                    help="오프라인 증강 프로필 (mild / dofbot_shake / strong)")
    ap.add_argument("--aug-seed", type=int, default=42, help="오프라인 증강 난수 시드")
    a = ap.parse_args(argv)
    summary = build(
        src=Path(a.src), out_root=Path(a.out_root), name=a.name, only=a.only, include_failed=a.include_failed,
        materials=[m for m in a.materials.split(",") if m] or None, pre=a.pre, post=a.post,
        image_size=_parse_size(a.image_size), max_fill_gap=a.max_fill_gap, repo_prefix=a.repo_prefix,
        overwrite=a.overwrite, tar=a.tar, tar_dir=Path(a.tar_dir) if a.tar_dir else None, dry_run=a.dry_run,
        verify=not a.no_verify, staging_dir=Path(a.staging_dir) if a.staging_dir else None,
        aug_copies=a.aug_copies, aug_profile=a.aug_profile, aug_seed=a.aug_seed,
    )
    print(json.dumps(summary["datasets"], ensure_ascii=False, indent=1))
    return summary


if __name__ == "__main__":
    main()

"""옵션 3 파이프라인 오프라인 계약 시험 (Pi·로봇·카메라 없이 재현).

임시 폴더에 `EpisodeRecorder`로 더미 에피소드(paper·vinyl·plastic 성공 3개 + vinyl 실패 1개)를 기록하고,
`scripts/build_option3_datasets.py`로 full / grasp_only LeRobot v3.0 데이터셋을 실제로 만든 뒤
`LeRobotDataset`으로 다시 읽어 프레임 수·shape·task·슬라이스 경계가 맞는지 확인한다.
실행: PYTHONPATH=src $PY -m unittest discover -s tests -p 'test_option3_pipeline.py' -v   (lerobot 0.6.1, Mac Python 3.12)
exFAT 실경로 시험: OPTION3_TEST_DIR=/Volumes/KAPR/Dofbot_LKW/.tmp_option3 를 주면 원자료·출력을 그 아래에 만든다
(LeRobot 쓰기 스테이징은 여전히 시스템 임시 폴더 = APFS).

속도(2026-12-08 맥북 실측): 빌드 시간의 대부분은 영상 인코딩이 아니라 LeRobot 기본 `save_episode`가 에피소드마다
spawn 프로세스 2개를 새로 띄워 torch·lerobot을 다시 import 하는 비용이었다(save_episode 6회 25.3초 → 차례 인코딩 2.2초).
그래서 빌드는 `parallel_encoding=False`(같은 인코더·같은 인자를 현재 프로세스에서 호출)로 하고,
기본 경로는 `test_serial_encoding_matches_default_build`에서 에피소드 1개로 실제로 돌려 산출물이 바이트 단위로 같은지 본다.
"""

import hashlib
import importlib.util
import io
import json
import os
import pickle
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 허브 접속 없이 로컬 root만 사용

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from dofbot_hybrid.collector import (  # noqa: E402
    STANDARD_PHASES,
    EpisodeRecorder,
    StepFrame,
    load_episode,
    summarize_phases,
    validate_phase,
)
from dofbot_hybrid.config import load_task_spec  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_option3_datasets", ROOT / "scripts" / "build_option3_datasets.py")
builder = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = builder  # dataclass(EpisodePlan) 처리에 필요
_spec.loader.exec_module(builder)

SRC_HW = (96, 128)  # 더미 원본 크기 → 빌더가 240x320으로 리사이즈
# 재질, 성공, 단계별 프레임 수, (top 형식, wrist 형식). vinyl은 approach 7(<10), plastic은 lift 6(<10) 경계 시험.
EPISODES = [
    ("paper", True, {"approach": 14, "grasp": 5, "lift": 13, "carry": 10, "drop": 4, "retreat": 6}, ("PNG", "JPEG")),
    ("vinyl", True, {"approach": 7, "grasp": 8, "lift": 12, "carry": 9, "drop": 5, "retreat": 5}, ("JPEG", "PNG")),
    ("plastic", True, {"approach": 18, "grasp": 6, "lift": 6, "carry": 11, "drop": 4, "retreat": 7}, ("JPEG", "JPEG")),
    ("vinyl", False, {"approach": 12, "grasp": 4, "lift": 3}, ("JPEG", "JPEG")),
]
PRE = POST = 10
CORRUPT_AT = ("paper", 20)  # paper 손목 20번 프레임(파지 창 안)에 깨진 바이트 → 앞 프레임으로 채워져야 함


def _img_bytes(seed: int, fmt: str) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(SRC_HW[0], SRC_HW[1], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def _expected_window(counts):
    return min(PRE, counts["approach"]) + counts["grasp"] + min(POST, counts["lift"])


def _make_tmp() -> Path:
    base = os.environ.get("OPTION3_TEST_DIR") or None
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="option3_", dir=base))


def _tree_digest(root: Path) -> dict:
    """데이터셋 폴더의 파일별 sha256. option3_index.json은 빌드 시각(built_at)만 빼고 비교한다."""
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith("._"):
            continue
        data = p.read_bytes()
        if p.name == "option3_index.json":
            doc = json.loads(data)
            doc.pop("built_at")
            data = json.dumps(doc, sort_keys=True).encode()
        out[str(p.relative_to(root))] = hashlib.sha256(data).hexdigest()
    return out


class TestOption3Units(unittest.TestCase):
    """데이터셋 빌드 없이 도는 수집기·빌더 단위 시험(fast 모드 포함)."""

    def setUp(self):
        self.tmp = _make_tmp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_phase_validation(self):
        self.assertEqual(validate_phase(" Grasp "), "grasp")
        with self.assertRaises(ValueError):
            validate_phase("run")
        rec = EpisodeRecorder(out_dir=self.tmp / "scratch")
        rec.start("paper")
        with self.assertRaises(RuntimeError):  # 단계 미지정 기록 금지
            rec.record_step([0] * 6, [0] * 6)
        rec.discard()

    def test_recorder_refuses_overwrite_and_v1_pickle(self):
        scratch = self.tmp / "scratch_raw"
        rec = EpisodeRecorder(out_dir=scratch)
        rec.start("vinyl", episode_id="dup")
        rec.set_phase("approach")
        rec.record_step([0] * 6, [0] * 6)
        rec.finish(success=True)
        rec.start("vinyl", episode_id="dup")
        rec.record_step([1] * 6, [1] * 6, phase="grasp")
        with self.assertRaises(FileExistsError):
            rec.finish(success=True)
        rec.rename_episode("dup2")
        rec.finish(success=True)
        meta, steps = load_episode(scratch / "dup")
        self.assertEqual(steps[0].state_deg, [0.0] * 6)  # 원본 보존
        # v1 원자료: StepFrame 객체 pickle (phase="run"), phase 키 없는 dict → "unknown"
        v1 = scratch / "v1"
        shutil.copytree(scratch / "dup", v1)
        with (v1 / "frames.pkl").open("wb") as fh:
            pickle.dump([StepFrame(t_mono=0.0, state_deg=[2.0] * 6, action_deg=[2.0] * 6, phase="run")], fh)
        _, v1_steps = load_episode(v1)
        self.assertEqual((v1_steps[0].phase, v1_steps[0].state_deg[0]), ("run", 2.0))
        self.assertEqual(StepFrame.from_any({"t_mono": 0, "state_deg": [0] * 6, "action_deg": [0] * 6}).phase, "unknown")

    def test_fill_gap_limit_skips_episode(self):
        scratch = self.tmp / "gap_raw"
        rec = EpisodeRecorder(out_dir=scratch)
        rec.start("paper", episode_id="gap")
        rec.set_phase("grasp")
        for k in range(10):
            rec.record_step([k] * 6, [k] * 6, top_jpeg=_img_bytes(k, "JPEG"),
                            wrist_jpeg=None if 2 <= k < 7 else _img_bytes(k, "PNG"))
        d = rec.finish(success=True)
        with self.assertRaises(ValueError):  # 연속 5프레임 결손 > 3
            builder.load_slice(d, 0, 10, (24, 32), max_fill_gap=3)
        _, steps, images, rep = builder.load_slice(d, 0, 10, (24, 32), max_fill_gap=5)
        self.assertEqual(rep["filled_images"]["observation.images.wrist"], 5)
        self.assertTrue(np.array_equal(images["observation.images.wrist"][6], images["observation.images.wrist"][1]))
        _, _, longest = builder.fill_missing([None, 1, None, None, 2])
        self.assertEqual(longest, 2)

    def test_grasp_window_unit(self):
        phases = ["approach"] * 3 + ["grasp"] * 2 + ["approach"] * 12 + ["grasp"] * 4 + ["lift"] * 15 + ["carry"]
        win = builder.grasp_window(phases, pre=10, post=10)  # 재시도: lift가 뒤따르는 두 번째 grasp 선택
        self.assertEqual((win["start"], win["end"]), (7, 31))
        self.assertEqual(win["grasp_segments"], 2)
        self.assertIsNone(builder.grasp_window(["approach", "lift"]))
        # 두 grasp 모두 lift로 이어짐(첫 시도 미끄러짐) → 마지막 시도를 골라야 함
        retry = (["approach"] * 12 + ["grasp"] * 4 + ["lift"] * 5 + ["approach"] * 8 + ["grasp"] * 6
                 + ["lift"] * 15 + ["carry"])
        win = builder.grasp_window(retry, pre=10, post=10)
        self.assertEqual((win["start"], win["end"], win["approach_tail"], win["grasp"]), (21, 45, 8, 6))
        self.assertFalse(summarize_phases(retry, 10)["phase_order_ok"])
        with self.assertRaises(ValueError):
            builder.grasp_window(retry, pre=-1)


@pytest.mark.slow  # LeRobot 데이터셋 실제 빌드(setUpClass 약 3초 + 기본 경로 대조 약 5초, lerobot import 별도)
class TestOption3Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = _make_tmp()
        cls.raw = cls.tmp / "real_raw"
        cls.out_root = cls.tmp / "lerobot"
        cls.prompts = {k: v["prompt_en"] for k, v in load_task_spec()["small_set_objects"].items()}
        rec = EpisodeRecorder(out_dir=cls.raw, fps=10)
        cls.ep_dirs = []
        for e, (material, ok, counts, (top_fmt, wrist_fmt)) in enumerate(EPISODES):
            rec.start(material, episode_id="ep%02d_%s" % (e, material))
            k = 0
            for phase, n in counts.items():
                rec.set_phase(phase)
                for _ in range(n):
                    base = 100.0 * e + k  # state[0]으로 원본 프레임 위치를 역추적
                    rec.record_step(
                        [base, 90, 90, 90, 90, 30 if phase in ("approach", "retreat") else 120],
                        [base + 0.5, 90, 90, 90, 90, 120],
                        top_jpeg=_img_bytes(1000 * e + k, top_fmt),
                        wrist_jpeg=(None if (material == "plastic" and k < 2)
                                    else b"\xff\xd8garbage" if (material, k) == CORRUPT_AT
                                    else _img_bytes(5000 + 1000 * e + k, wrist_fmt)),
                    )
                    k += 1
            cls.ep_dirs.append(rec.finish(success=ok, note="" if ok else "더미 실패"))
        # exFAT AppleDouble 흉내: 빌더가 지워야 한다
        (cls.ep_dirs[0] / "._frames.pkl").write_bytes(b"\x00\x05\x16\x07junk")
        (cls.raw / "._ep00_paper").write_bytes(b"junk")
        # 에피소드·프레임 수는 그대로 둔다(경계 시험이 걸린 숫자). 빠른 쪽은 인코딩 실행 위치뿐이다(모듈 설명).
        cls.summary = builder.build(
            src=cls.raw, out_root=cls.out_root, name="dummy_o3", pre=PRE, post=POST,
            tar=True, tar_dir=cls.tmp / "tars", parallel_encoding=False, log=lambda *_: None,
        )
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        cls.full = LeRobotDataset("local/dummy_o3_full", root=cls.out_root / "dummy_o3_full")
        cls.grasp = LeRobotDataset("local/dummy_o3_grasp", root=cls.out_root / "dummy_o3_grasp")
        cls.success = [x for x in EPISODES if x[1]]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---------------- collector

    def test_meta_phase_stats(self):
        for d, (material, ok, counts, _) in zip(self.ep_dirs, EPISODES):
            meta, steps = load_episode(d)
            self.assertEqual(meta["schema"], "dofbot_real_raw_v2")
            self.assertEqual(meta["n_steps"], sum(counts.values()))
            self.assertEqual(meta["success"], ok)
            self.assertEqual(meta["task"], self.prompts[material])
            expected = {p: counts.get(p, 0) for p in STANDARD_PHASES}
            self.assertEqual(meta["phase_counts"], expected)
            self.assertEqual(meta["missing_phases"], [p for p in STANDARD_PHASES if p not in counts])
            self.assertTrue(meta["phase_order_ok"])
            self.assertEqual([s["phase"] for s in meta["phase_segments"]], list(counts))
            self.assertEqual([s.frame_index for s in steps], list(range(len(steps))))
        plastic_meta, _ = load_episode(self.ep_dirs[2])
        self.assertEqual(plastic_meta["camera_frames"]["wrist"], sum(EPISODES[2][2].values()) - 2)

    # ---------------- builder

    def test_filtering_and_apple_double(self):
        self.assertIn("ep03_vinyl", self.summary["skipped"])  # 실패 에피소드는 기본 제외
        self.assertEqual(list(self.raw.rglob("._*")), [])
        for kind in ("full", "grasp"):
            self.assertEqual(list((self.out_root / ("dummy_o3_" + kind)).rglob("._*")), [])

    def test_full_dataset(self):
        lengths = [sum(c.values()) for _, _, c, _ in self.success]
        self.assertEqual(self.full.num_episodes, 3)
        self.assertEqual(len(self.full), sum(lengths))
        info = json.loads((self.out_root / "dummy_o3_full" / "meta" / "info.json").read_text())
        self.assertEqual(info["codebase_version"], "v3.0")
        self.assertEqual(info["fps"], 10)
        self.assertEqual(info["total_tasks"], 3)
        for key in ("observation.state", "action"):
            self.assertEqual(info["features"][key]["names"], builder.JOINTS)
            self.assertEqual(tuple(info["features"][key]["shape"]), (6,))
        for key in ("observation.images.top", "observation.images.wrist"):
            self.assertEqual(info["features"][key]["dtype"], "video")
            self.assertEqual(tuple(info["features"][key]["shape"]), (240, 320, 3))
        start = 0
        for ep, ((material, _, _, _), n) in enumerate(zip(self.success, lengths)):
            fr = self.full[start]
            self.assertEqual(int(fr["episode_index"]), ep)
            self.assertEqual(fr["task"], self.prompts[material])
            self.assertEqual(tuple(fr["observation.images.top"].shape), (3, 240, 320))
            self.assertEqual(tuple(fr["observation.images.wrist"].shape), (3, 240, 320))
            self.assertAlmostEqual(float(fr["observation.state"][0]), 100.0 * EPISODES.index(self.success[ep]), places=4)
            last = self.full[start + n - 1]
            self.assertEqual(int(last["frame_index"]), n - 1)
            start += n

    def test_grasp_dataset_slices(self):
        windows = [_expected_window(c) for _, _, c, _ in self.success]
        self.assertEqual(windows, [25, 25, 22])
        self.assertEqual(self.grasp.num_episodes, 3)
        self.assertEqual(len(self.grasp), sum(windows))
        index = json.loads((self.out_root / "dummy_o3_grasp" / "option3_index.json").read_text())
        start = 0
        for ep, ((material, _, counts, _), n) in enumerate(zip(self.success, windows)):
            raw_ep = EPISODES.index(self.success[ep])
            src_start = counts["approach"] - min(PRE, counts["approach"])
            entry = index["episodes"][ep]
            self.assertEqual((entry["src_start"], entry["src_end"]), (src_start, src_start + n))
            self.assertEqual(entry["window"]["grasp"], counts["grasp"])
            first, last = self.grasp[start], self.grasp[start + n - 1]
            self.assertEqual(first["task"], self.prompts[material])
            self.assertEqual(tuple(first["observation.images.top"].shape), (3, 240, 320))
            self.assertEqual(tuple(first["observation.state"].shape), (6,))
            self.assertEqual(tuple(first["action"].shape), (6,))
            # state[0] = 100*에피소드 + 원본 프레임 번호 → 슬라이스 경계 확인
            self.assertAlmostEqual(float(first["observation.state"][0]), 100.0 * raw_ep + src_start, places=4)
            self.assertAlmostEqual(float(last["observation.state"][0]), 100.0 * raw_ep + src_start + n - 1, places=4)
            self.assertEqual(int(first["frame_index"]), 0)
            self.assertAlmostEqual(float(last["timestamp"]), (n - 1) / 10.0, places=4)
            start += n

    def test_tar_has_no_apple_double(self):
        for kind in ("full", "grasp"):
            t = self.summary["datasets"][kind]["tar"]
            with tarfile.open(t["tar"]) as tf:
                names = tf.getnames()
            self.assertTrue(any(n.endswith("meta/info.json") for n in names))
            self.assertFalse(any(Path(n).name.startswith("._") for n in names))
        self.assertEqual(list((self.tmp / "tars").glob("._*")), [])  # exFAT tar 사이드카도 제거

    def test_corrupt_image_filled(self):
        index = json.loads((self.out_root / "dummy_o3_grasp" / "option3_index.json").read_text())
        paper = index["episodes"][0]
        self.assertEqual(paper["corrupt_images"]["observation.images.wrist"], 1)
        self.assertEqual(paper["filled_images"]["observation.images.wrist"], 1)
        plastic_full = json.loads((self.out_root / "dummy_o3_full" / "option3_index.json").read_text())["episodes"][2]
        self.assertEqual(plastic_full["filled_images"]["observation.images.wrist"], 2)  # 앞 2프레임 None → 뒤에서 채움

    def test_rebuild_with_overwrite(self):
        with self.assertRaises(SystemExit):  # 기존 폴더가 있으면 빌드 시작 전에 거부
            builder.build(src=self.raw, out_root=self.out_root, name="dummy_o3", only="grasp", log=lambda *_: None)
        # 공유 데이터셋을 건드리지 않도록 복사본에서 교체 시험(테스트 순서 의존 제거)
        root2 = self.tmp / "rebuild_root"
        shutil.copytree(self.out_root / "dummy_o3_grasp", root2 / "dummy_o3_grasp")
        (root2 / "dummy_o3_grasp" / "stale_marker.txt").write_text("old")
        s = builder.build(src=self.raw, out_root=root2, name="dummy_o3", only="grasp", overwrite=True,
                          parallel_encoding=False, log=lambda *_: None)
        self.assertEqual(s["datasets"]["grasp"]["verify"]["frames"], 72)
        self.assertFalse((root2 / "dummy_o3_grasp" / "stale_marker.txt").exists())  # 교체됨
        self.assertEqual(sorted(p.name for p in root2.iterdir()), ["dummy_o3_grasp"])  # .incoming/.old 잔여 없음
        self.assertEqual(list(root2.rglob("._*")), [])

    def test_serial_encoding_matches_default_build(self):
        # 다른 빌드는 빠른 경로(parallel_encoding=False)를 쓰므로, 인자 없는 기본 경로(LeRobot spawn 병렬 인코딩)를 여기서
        # 실제로 한 번 돌려 두 산출물(parquet·mp4·meta·option3_index)이 바이트 단위로 같은지 확인한다.
        # spawn 비용이 에피소드당 약 4초라 원본은 paper 1개로 줄인다: 파지 창 25프레임에 손상 손목 프레임(20번) 채움이 들어 있다.
        trees = {}
        for tag, kw in (("default", {}), ("serial", {"parallel_encoding": False})):
            root = self.tmp / ("parity_" + tag)
            s = builder.build(src=self.raw, out_root=root, name="par", only="grasp", materials=["paper"],
                              pre=PRE, post=POST, log=lambda *_: None, **kw)
            self.assertEqual((s["datasets"]["grasp"]["verify"]["episodes"], s["datasets"]["grasp"]["verify"]["frames"]), (1, 25))
            trees[tag] = _tree_digest(root / "par_grasp")
        self.assertEqual(sorted(Path(k).suffix for k in trees["default"]),
                         [".json", ".json", ".json", ".mp4", ".mp4", ".parquet", ".parquet", ".parquet"])
        self.assertEqual(trees["serial"], trees["default"])


if __name__ == "__main__":
    unittest.main()

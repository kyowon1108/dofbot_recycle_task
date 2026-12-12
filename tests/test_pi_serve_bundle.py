"""pi/pi_serve.py(원본 LKW_pi_serve·LKW_pi_bundle 사본) 묶음 시험(2026-12-10).

- ssh 는 절대 실행하지 않는다: subprocess.call·run 을 막은 채 --dry-build 만 부른다.
- 원본(wt/integ2, 읽기 전용)은 읽기만 한다. 묶음은 임시 폴더에 만든다.
- 카메라 보정 변환 결과를 원본 형식(wt/integ2/members/LKW/meas/ribbon_pose_현재.json)과 대조한다.
"""

import copy
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
INTEG2_ROOT = Path(os.environ.get("DOFBOT_INTEG2_ROOT", "/Users/kapr/Projects/University/dofbot/wt/integ2"))
ORIGINAL_CAM = INTEG2_ROOT / "members/LKW/meas/ribbon_pose_현재.json"
OUR_CAM = REPO / "configs/calib/ribbon_pose_current.json"


def _load():
    saved_path, saved_flag = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REPO))
    try:
        return importlib.import_module("pi.pi_serve")
    finally:
        sys.path[:] = saved_path
        sys.dont_write_bytecode = saved_flag


P = _load()


class TestOriginalSpec(unittest.TestCase):
    def test_follows_original_bundle_rules(self):
        spec = P.original_spec(INTEG2_ROOT)
        for arc in P.OUR_FILES:
            self.assertIn(arc, spec["files"])
        self.assertEqual(spec["cam_arc"], "members/LKW/meas/ribbon_pose_현재.json")
        self.assertIn('runpy.run_module("pi.LKW_robot_server",run_name="__main__")', spec["ram_boot"])
        self.assertIn("members/LKW/pi", spec["init_dirs"])
        self.assertEqual(spec["arm_path"], "dofbot/kin/arm_model2.py")
        self.assertIn("gripper_geom.npz", spec["arm_replacement"])


class TestCamConversion(unittest.TestCase):
    def test_converted_matches_original_format(self):
        original = json.loads(ORIGINAL_CAM.read_text(encoding="utf-8"))
        ours = json.loads(OUR_CAM.read_text(encoding="utf-8"))
        data, summary = P.convert_cam_pose(OUR_CAM)
        conv = json.loads(data.decode("utf-8"))
        self.assertEqual(set(conv) - {"_변환"}, set(original))   # 원본 형식의 최상위 키
        self.assertEqual(set(conv["robot"]), set(original["robot"]))
        for key in ("C_cm", "tvec_cm", "rvec"):
            self.assertEqual(len(conv["robot"][key]), len(original["robot"][key]))
            self.assertTrue(all(isinstance(v, float) for v in conv["robot"][key]))
        self.assertEqual([len(r) for r in conv["robot"]["R_robot_to_cam"]], [3, 3, 3])
        self.assertEqual(conv["robot"]["C_cm"], ours["robot"]["C_cm"])   # 값은 그대로(단위 cm 같음)
        self.assertEqual(conv["measured"], ours["measured"])
        self.assertEqual(summary["C_cm"], [float(v) for v in ours["robot"]["C_cm"]])
        # 같은 단위·규약 검사를 원본 파일도 통과한다(두 형식의 C_cm·tvec_cm·R 규약이 같다는 근거)
        P.check_cam_pose(original)
        # 원본에 없는 키는 버리지 않고 _변환 에 남긴다
        for key in set(ours) - set(original):
            self.assertIn(key, conv["_변환"]["extra"])

    def test_unit_or_range_errors_are_refused(self):
        ours = json.loads(OUR_CAM.read_text(encoding="utf-8"))
        mm = copy.deepcopy(ours)
        mm["robot"]["C_cm"] = [v * 10 for v in mm["robot"]["C_cm"]]   # mm 로 잘못 적힌 경우
        with self.assertRaisesRegex(ValueError, "단위"):
            P.check_cam_pose(mm)
        far = copy.deepcopy(ours)
        far["robot"]["tvec_cm"] = [v * 3 for v in far["robot"]["tvec_cm"]]
        far["robot"]["C_cm"] = [v * 3 for v in far["robot"]["C_cm"]]
        far["robot"]["height_cm"] = far["robot"]["C_cm"][2]
        with self.assertRaisesRegex(ValueError, "범위"):
            P.check_cam_pose(far)
        tilt = copy.deepcopy(ours)
        tilt["robot"]["tilt_deg"] = 4.18
        with self.assertRaisesRegex(ValueError, "기울기"):
            P.check_cam_pose(tilt)


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bundle = Path(self.tmp.name) / "lkw.zip"

    def test_bundle_contents(self):
        manifest, cam, spec = P.build(self.bundle, INTEG2_ROOT, OUR_CAM)
        with ZipFile(self.bundle) as z:
            names = z.namelist()
            expected = list(spec["files"]) + [d + "/__init__.py" for d in spec["init_dirs"]] \
                + [spec["arm_path"], spec["cam_arc"]]
            self.assertEqual(names, expected)
            for arc in spec["files"]:
                src = P.OUR_FILES.get(arc, INTEG2_ROOT / arc)
                want = src.read_bytes()
                if arc == P.ARM_MODEL_ARC:
                    # 2026-12-11: 어깨 부하 상한을 configs/arm_limits.json 값으로 바꿔 묶는다(그 줄만 다름).
                    want = P.patch_shoulder_load(want)
                    self.assertNotIn(P.ARM_MODEL_LOAD_LINE.encode("utf-8"), z.read(arc))
                self.assertEqual(z.read(arc), want, arc)
            self.assertEqual(z.read("members/LKW/pi/LKW_robot_server.py"), (REPO / "pi/LKW_robot_server.py").read_bytes())
            arm = z.read(spec["arm_path"]).decode("utf-8")
            self.assertTrue(arm.startswith("from io import BytesIO\n"))
            self.assertIn(spec["arm_replacement"], arm)
            conv = json.loads(z.read(spec["cam_arc"]).decode("utf-8"))
        self.assertEqual(conv["robot"]["C_cm"], cam["C_cm"])
        self.assertEqual([m["arc"] for m in manifest], names)

    def test_bundle_imports_with_new_camera_and_torque(self):
        _, cam, _ = P.build(self.bundle, INTEG2_ROOT, OUR_CAM)
        info = P.check_import(self.bundle)
        self.assertEqual(info["safety_cam_cm"], cam["C_cm"])
        self.assertIn("measured %s" % cam["measured"], info["safety_cam_source"])
        self.assertTrue(info["server_file"].endswith("lkw.zip/members/LKW/pi/LKW_robot_server.py"))
        self.assertEqual(info["torque_on_confirm"], "힘 넣기")
        self.assertEqual(info["torque_state"], "on")

    def test_dry_build_never_runs_ssh(self):
        out = io.StringIO()
        with mock.patch.object(P.subprocess, "call", side_effect=AssertionError("ssh 실행 금지")), \
                mock.patch.object(P.subprocess, "run", side_effect=AssertionError("하위 프로세스 금지")), \
                redirect_stdout(out):
            rc = P.main(["--supervised", "--dry-build", "--bundle-out", str(self.bundle)])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("ssh 실행 안 함", text)
        self.assertIn("ribbon_pose_현재.json", text)
        self.assertIn("--supervised", text)
        self.assertTrue(self.bundle.is_file())
        with mock.patch.object(P.subprocess, "call", side_effect=AssertionError("ssh 실행 금지")), \
                redirect_stdout(io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):   # --bundle-out 은 --dry-build 없이 받지 않는다(ssh 전에 멈춤)
                P.main(["--supervised", "--bundle-out", str(self.bundle)])


if __name__ == "__main__":
    unittest.main()

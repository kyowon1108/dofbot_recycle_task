"""Dofbot_LKW 판 Pi 로봇 서버 실행기(맥에서 실행, Python 3.12). 2026-12-10.

원본: wt/integ2/members/LKW/LKW_pi_serve.py(실행·ssh 터널)와 LKW_pi_bundle.py(묶음). 원본 폴더는 읽기 전용이라 이 사본을 둔다.
실제 서버는 Pi 에 파일을 배포하지 않는다. 맥이 묶음(zip)을 만들어 ssh 표준입력으로 보내고 Pi RAM(memfd)에서 실행한다.

원본과 다른 점(그 밖에는 원본 그대로):
  (a) 묶음 안 members/LKW/pi/LKW_robot_server.py·LKW_armlib_i2c.py 를 이 폴더의 수정본(/torque 힘 토글)으로 바꾼다.
  (b) 서버 안전 검사(LKW_safety._load_cam)가 읽는 members/LKW/meas/ribbon_pose_현재.json 을
      이 저장소 configs/calib/ribbon_pose_current.json 에서 만든다(원본 형식으로 옮기고 단위·범위를 검사).
  (c) --dry-build: 묶음만 만들어 목록·해시·카메라 값을 출력하고 끝낸다(ssh 없음). --check-import 를 더하면
      묶음 zip 에서 서버 모듈을 import 해(모의 실행, 하드웨어·네트워크 없음) 안전 검사가 읽은 카메라 위치를 확인한다.
묶음 파일 목록·RAM 실행 문자열·arm_model2 경로 치환은 원본 LKW_pi_bundle.py 를 ast 로 읽어 그대로 따른다
(원본이 바뀌어 읽을 수 없으면 멈춘다). 나머지 서버 의존 파일은 원본 작업 트리에서 그대로 읽는다.

  # 묶음만 만들어 확인(ssh 없음)
  /Users/kapr/Projects/University/dofbot/.venv/bin/python /Volumes/KAPR/Dofbot_LKW/pi/pi_serve.py --supervised --dry-build --check-import
  # 실제 실행(사람 승인 뒤에만. 지금 도는 서버·터널(127.0.0.1:5560)을 먼저 끈다. 끄려면 이 프로세스를 끈다)
  /Users/kapr/Projects/University/dofbot/.venv/bin/python /Volumes/KAPR/Dofbot_LKW/pi/pi_serve.py --supervised
"""

import argparse
import ast
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
INTEG2_DEFAULT = Path(os.environ.get("DOFBOT_INTEG2_ROOT", "/Users/kapr/Projects/University/dofbot/wt/integ2"))
BUNDLE_SRC = "members/LKW/LKW_pi_bundle.py"
SERVE_SRC = "members/LKW/LKW_pi_serve.py"
SCENE_SRC = "members/LKW/LKW_scene.json"
# (a) 묶음 안 경로 → 이 폴더의 수정본
OUR_FILES = {
    "members/LKW/pi/LKW_robot_server.py": HERE / "LKW_robot_server.py",
    "members/LKW/pi/LKW_armlib_i2c.py": HERE / "LKW_armlib_i2c.py",
}
# (b) 카메라 위치: 이 저장소 보정 파일 → 원본이 묶음에 넣는 경로(LKW_pi_serve.py, LKW_safety._CAM_FILE)
CAM_SRC_DEFAULT = REPO / "configs" / "calib" / "ribbon_pose_current.json"
# 원본 형식(wt/integ2/members/LKW/meas/ribbon_pose_현재.json, LKW_ribbon_recal 2026-11-30)의 키. LKW_safety 는 robot.C_cm(cm)·measured 만 읽는다.
CAM_TOP_KEYS = ("_설명", "measured", "intrinsics", "robot", "per_marker_px", "rotation_board_to_cam", "center_board_mm")
CAM_ROBOT_KEYS = ("R_robot_to_cam", "C_cm", "rvec", "tvec_cm", "height_cm", "tilt_deg")
# 단위 검사 허용치(cm·°): 보정 파일이 C_cm·height_cm 을 소수 셋째·둘째 자리, tilt_deg 를 둘째 자리로 반올림해 적는다
CAM_CM_TOL = 0.06
CAM_TILT_TOL_DEG = 0.06


# (c) Pi 안전 검사 어깨 부하 상한: 원본 dofbot/kin/arm_model.py 의 70(2026-10-28 팀 경험값, 공식 사양 아님)을
#     configs/arm_limits.json profiles.conservative.max_shoulder_load 로 바꿔 묶는다(원본 파일은 그대로).
#     2026-12-11 사용자 지시("실측 근거로 80"): 12-07 토크 ON 원거리 실측 부하 65.4~76.4, |ΔJ2|<=0.94°.
ARM_MODEL_ARC = "dofbot/kin/arm_model.py"
ARM_MODEL_LOAD_LINE = "MAX_SHOULDER_LOAD = 70  "


def patch_shoulder_load(data):
    """arm_model.py 바이트의 MAX_SHOULDER_LOAD 상수만 설정값으로 바꾼다. 원본 줄이 정확히 한 번 없으면 중단."""
    text = data.decode("utf-8")
    if text.count(ARM_MODEL_LOAD_LINE) != 1:
        raise ValueError("원본 arm_model.py 의 MAX_SHOULDER_LOAD = 70 줄이 바뀌었습니다.")
    limits = json.loads((REPO / "configs" / "arm_limits.json").read_text(encoding="utf-8"))
    load = float(limits["profiles"]["conservative"]["max_shoulder_load"])
    if not 60.0 <= load <= 85.0:
        raise ValueError("max_shoulder_load %.1f 가 허용 범위(60~85) 밖입니다." % load)
    return text.replace(ARM_MODEL_LOAD_LINE, "MAX_SHOULDER_LOAD = %s  " % repr(load), 1).encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def original_spec(integ2):
    """원본 LKW_pi_bundle.py·LKW_pi_serve.py 에서 묶음 규칙을 읽는다(실행하지 않고 ast 로)."""
    bundle_src = (integ2 / BUNDLE_SRC).read_text(encoding="utf-8")
    serve_src = (integ2 / SERVE_SRC).read_text(encoding="utf-8")
    tree = ast.parse(bundle_src)
    spec = {"bundle_sha256": sha256(bundle_src.encode("utf-8")), "serve_sha256": sha256(serve_src.encode("utf-8"))}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "RAM_BOOT" for t in node.targets):
            spec["ram_boot"] = ast.literal_eval(node.value)
    build = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build"), None)
    if build is None:
        raise ValueError("원본 LKW_pi_bundle.build 를 찾지 못했습니다.")
    for node in ast.walk(build):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "files":
                spec["files"] = tuple(ast.literal_eval(node.value))
            elif name == "original":
                spec["arm_original"] = ast.literal_eval(node.value)
            elif name == "path" and isinstance(node.value, ast.Constant):
                spec["arm_path"] = node.value.value
        elif isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple):
            if "__init__.py" in (ast.get_source_segment(bundle_src, node) or ""):
                spec["init_dirs"] = tuple(ast.literal_eval(node.iter))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "replace" \
                and len(node.args) == 2 and isinstance(node.args[1], ast.Constant):
            spec["arm_replacement"] = node.args[1].value
    if '"from io import BytesIO\\n"' not in bundle_src:
        raise ValueError("원본 arm_model2 머리말(from io import BytesIO)이 바뀌었습니다.")
    cams = [n.value for n in ast.walk(ast.parse(serve_src))
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("members/LKW/meas/")]
    if len(cams) != 1:
        raise ValueError("원본 LKW_pi_serve.py 의 카메라 보정 묶음 경로를 찾지 못했습니다: %s" % cams)
    spec["cam_arc"] = cams[0]
    missing = [k for k in ("ram_boot", "files", "init_dirs", "arm_path", "arm_original", "arm_replacement")
               if k not in spec]
    if missing:
        raise ValueError("원본 LKW_pi_bundle.py 에서 읽지 못한 항목: %s" % missing)
    absent = [arc for arc in OUR_FILES if arc not in spec["files"]]
    if absent:
        raise ValueError("원본 묶음 목록에 바꿔 넣을 파일이 없습니다: %s" % absent)
    return spec


def check_cam_pose(data):
    """원본 형식 카메라 보정의 단위·범위 검사. LKW_safety._load_cam 이 C_cm 을 cm 로 읽고 범위 밖이면 상수로 돌아가므로
    여기서 먼저 멈춘다. 반환: 요약(dict)."""
    robot = data["robot"]
    c = [float(v) for v in robot["C_cm"]]
    rot = [[float(v) for v in row] for row in robot["R_robot_to_cam"]]
    t = [float(v) for v in robot["tvec_cm"]]
    if len(c) != 3 or len(t) != 3 or len(rot) != 3 or not all(len(r) == 3 for r in rot):
        raise ValueError("C_cm·tvec_cm·R_robot_to_cam 크기가 다릅니다.")
    if not all(math.isfinite(v) for v in c + t + [v for r in rot for v in r]):
        raise ValueError("카메라 보정에 유한하지 않은 값이 있습니다.")
    # 단위: 카메라 중심 C = -Rᵀ t(로봇→카메라 회전 R, tvec_cm). C_cm 이 cm 이면 같아야 한다.
    c_from_t = [-sum(rot[k][i] * t[k] for k in range(3)) for i in range(3)]
    if max(abs(a - b) for a, b in zip(c, c_from_t)) > CAM_CM_TOL:
        raise ValueError("C_cm 이 -Rᵀ·tvec_cm 과 다릅니다(단위·규약 불일치): %s vs %s" % (c, c_from_t))
    if abs(c[2] - float(robot["height_cm"])) > CAM_CM_TOL:
        raise ValueError("C_cm 높이 %.3f 가 height_cm %.3f 와 다릅니다." % (c[2], float(robot["height_cm"])))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -rot[2][2]))))   # 광축(R 셋째 행)과 아래(-Z) 사이 각
    if abs(tilt - float(robot["tilt_deg"])) > CAM_TILT_TOL_DEG:
        raise ValueError("기울기 %.2f° 가 tilt_deg %.2f° 와 다릅니다." % (tilt, float(robot["tilt_deg"])))
    # LKW_safety._load_cam 과 같은 범위(판 위 카메라 받침: 수평 30cm 안, 높이 20~60cm)
    if math.hypot(c[0], c[1]) > 30 or not 20 <= c[2] <= 60:
        raise ValueError("C_cm %s 이 LKW_safety 허용 범위(수평 30cm 안, 높이 20~60cm) 밖입니다." % c)
    return dict(C_cm=c, height_cm=float(robot["height_cm"]), tilt_deg=float(robot["tilt_deg"]),
                tilt_from_R_deg=round(tilt, 3), measured=data.get("measured"))


def convert_cam_pose(src_path):
    """이 저장소 보정 파일(recal_ribbon) → 원본 형식(LKW_ribbon_recal) json 바이트. 키 이름·단위는 두 형식이 같다
    (robot.C_cm cm). 원본에 없는 키(markers·err_px·max_err_px)는 _변환 에 옮겨 두고, 출처·해시를 남긴다."""
    raw = Path(src_path).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    out = {}
    for key in CAM_TOP_KEYS:
        if key not in data:
            raise ValueError("카메라 보정 파일에 %s 가 없습니다: %s" % (key, src_path))
        out[key] = data[key]
    out["robot"] = {}
    for key in CAM_ROBOT_KEYS:
        if key not in data["robot"]:
            raise ValueError("카메라 보정 파일 robot 에 %s 가 없습니다: %s" % (key, src_path))
        out["robot"][key] = data["robot"][key]
    summary = check_cam_pose(out)
    extra = {k: v for k, v in data.items() if k not in CAM_TOP_KEYS}
    extra.update({"robot." + k: v for k, v in data["robot"].items() if k not in CAM_ROBOT_KEYS})
    out["_변환"] = {
        "tool": "Dofbot_LKW/pi/pi_serve.py convert_cam_pose",
        "source": str(src_path),
        "source_sha256": sha256(raw),
        "note": "키 이름·단위(robot.C_cm, cm)는 원본 형식과 같다. 원본 형식에 없는 키는 extra 로 옮겼다.",
        "extra": extra,
    }
    summary["source_sha256"] = out["_변환"]["source_sha256"]
    return json.dumps(out, ensure_ascii=False, indent=1).encode("utf-8"), summary


def build(output, integ2=INTEG2_DEFAULT, cam_src=CAM_SRC_DEFAULT):
    """원본 LKW_pi_bundle.build + LKW_pi_serve 의 카메라 덧붙이기와 같은 묶음을 만든다. 반환: (목록, 카메라 요약, spec)."""
    integ2 = Path(integ2)
    spec = original_spec(integ2)
    manifest = []
    with ZipFile(output, "w", ZIP_DEFLATED) as z:
        for arc in spec["files"]:
            src = OUR_FILES.get(arc, integ2 / arc)
            data = src.read_bytes()
            if arc == ARM_MODEL_ARC:
                data = patch_shoulder_load(data)
                z.writestr(arc, data)
                manifest.append(dict(arc=arc, source=str(src), bytes=len(data), sha256=sha256(data),
                                     origin="원본 작업 트리 + MAX_SHOULDER_LOAD 치환(configs/arm_limits.json)"))
                continue
            z.write(src, arc)
            manifest.append(dict(arc=arc, source=str(src), bytes=len(data), sha256=sha256(data),
                                 origin="Dofbot_LKW 수정본" if arc in OUR_FILES else "원본 작업 트리"))
        for path in spec["init_dirs"]:
            z.writestr(path + "/__init__.py", "")
            manifest.append(dict(arc=path + "/__init__.py", source="(빈 파일)", bytes=0, sha256=sha256(b""),
                                 origin="원본 규칙"))
        source = (integ2 / spec["arm_path"]).read_text(encoding="utf-8")
        if source.count(spec["arm_original"]) != 1:
            raise ValueError("기구학 데이터 경로가 바뀌었습니다.")
        patched = ("from io import BytesIO\n" + source.replace(spec["arm_original"], spec["arm_replacement"])).encode("utf-8")
        z.writestr(spec["arm_path"], patched)
        manifest.append(dict(arc=spec["arm_path"], source=str(integ2 / spec["arm_path"]), bytes=len(patched),
                             sha256=sha256(patched), source_sha256=sha256(source.encode("utf-8")),
                             origin="원본 작업 트리 + 원본 규칙의 npz 경로 치환"))
        cam_bytes, cam = convert_cam_pose(cam_src)
        z.writestr(spec["cam_arc"], cam_bytes)
        manifest.append(dict(arc=spec["cam_arc"], source=str(cam_src), bytes=len(cam_bytes), sha256=sha256(cam_bytes),
                             source_sha256=cam["source_sha256"], origin="Dofbot_LKW 보정 → 원본 형식 변환"))
    return manifest, cam, spec


# 묶음 zip 에서 서버를 모의(dry-run)로 import 해 안전 검사 카메라 값과 힘 토글 상수를 읽는다. 하드웨어·네트워크 없음.
_CHECK_IMPORT = r"""
import json, sys
sys.dont_write_bytecode = True
z = sys.argv[1]
sys.path[:0] = [z, z + "/members/LKW"]
import pi.LKW_robot_server as S
st = S.Servos().state()
print(json.dumps(dict(server_file=S.__file__, safety_cam_cm=st["safety_cam_cm"], safety_cam_source=st["safety_cam_source"],
                      torque_state=st["torque_state"], torque_on_confirm=S.TORQUE_ON_CONFIRM,
                      limits_deg=st["limits_deg"]), ensure_ascii=False))
"""


def check_import(bundle):
    out = subprocess.run([sys.executable, "-I", "-B", "-c", _CHECK_IMPORT, str(bundle)], capture_output=True,
                         text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError("묶음 import 확인 실패:\n" + out.stderr[-2000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


def server_args(a, integ2):
    scene = a.scene
    if scene is None:
        data = json.loads((integ2 / SCENE_SRC).read_text(encoding="utf-8"))
        scene = json.dumps(data.get("safety_objects", []), ensure_ascii=False)
    args = ["--hardware", "--scene-json", scene, "--port", str(a.port)]
    if a.supervised:
        args.append("--supervised")
    if a.read_only:
        args.append("--read-only")
    args += [x for x in a.rest if x != "--"]
    return args


def dry_build(a, integ2, args):
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(a.bundle_out) if a.bundle_out else Path(tmp) / "lkw.zip"
        manifest, cam, spec = build(bundle, integ2, a.cam_json)
        data = bundle.read_bytes()
        print("묶음(dry-build, ssh 실행 안 함): %s  %d bytes  sha256 %s" % (bundle, len(data), sha256(data)))
        print("원본 규칙: %s sha256 %s · %s sha256 %s" % (BUNDLE_SRC, spec["bundle_sha256"], SERVE_SRC, spec["serve_sha256"]))
        for m in manifest:
            print("  %-52s %8d  %s  %s  ← %s" % (m["arc"], m["bytes"], m["sha256"], m["origin"], m["source"]))
        print("카메라(서버 안전 검사): C_cm %s · 높이 %.3fcm · 기울기 %.2f° · measured %s · 원본 sha256 %s"
              % (cam["C_cm"], cam["height_cm"], cam["tilt_deg"], cam["measured"], cam["source_sha256"]))
        print("서버 인자:", " ".join(shlex.quote(x) for x in args))
        print("ssh 대상(실행 안 함): %s, 터널 127.0.0.1:%d" % (a.host, a.port))
        if a.check_import:
            info = check_import(bundle)
            print("묶음 import 확인(모의):", json.dumps(info, ensure_ascii=False))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="pi@169.254.10.10")
    ap.add_argument("--bind-interface", help="SSH 송신 인터페이스. 기본 랜선 주소에서는 en10")
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--supervised", action="store_true")
    ap.add_argument("--read-only", action="store_true")
    ap.add_argument("--scene", help="장애물 JSON 목록(로봇 cm). 생략하면 원본 LKW_scene.json 의 safety_objects")
    ap.add_argument("--integ2-root", type=Path, default=INTEG2_DEFAULT, help="원본 작업 트리(읽기 전용)")
    ap.add_argument("--cam-json", type=Path, default=CAM_SRC_DEFAULT, help="리본 카메라 보정(이 저장소 형식)")
    ap.add_argument("--dry-build", action="store_true", help="묶음만 만들어 목록·해시 출력(ssh 없음)")
    ap.add_argument("--bundle-out", help="--dry-build 묶음을 남길 경로(생략하면 임시 폴더에 만들고 지운다)")
    ap.add_argument("--check-import", action="store_true", help="--dry-build 묶음에서 서버를 모의 import 해 확인")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    integ2 = Path(a.integ2_root)
    args = server_args(a, integ2)
    if a.dry_build:
        return dry_build(a, integ2, args)
    if a.bundle_out or a.check_import:
        ap.error("--bundle-out·--check-import 는 --dry-build 와 함께만 씁니다.")
    interface = a.bind_interface or ("en10" if a.host == "pi@169.254.10.10" else None)
    spec = original_spec(integ2)
    remote = "python3 -c " + shlex.quote(spec["ram_boot"]) + " " + " ".join(shlex.quote(x) for x in args)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "lkw.zip"
        build(bundle, integ2, a.cam_json)
        with bundle.open("rb") as f:
            cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
                   "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
                   *(["-B", interface] if interface else []),
                   "-L", "127.0.0.1:%d:127.0.0.1:%d" % (a.port, a.port), a.host, remote]
            print("파이 서버 시작(Dofbot_LKW 묶음):", a.host, " ".join(args[:1] + args[3:]), flush=True)
            return subprocess.call(cmd, stdin=f)


if __name__ == "__main__":
    sys.exit(main())

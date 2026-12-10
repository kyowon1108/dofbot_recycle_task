"""대시보드 손 교시 제어: 힘 빼기/넣기 토글 · 이동 재개 · 정답 자세 저장(2026-12-10).

사용자 요청(12-10): 누운 종이팩 자동 파지가 두 번 놓쳐, 힘을 뺀 팔을 사람이 손으로 잡아 정답 파지 자세를 보여 주고
그 자세를 라벨로 남긴다. 대시보드에서 로봇에 명령을 보내는 경로는 이 모듈뿐이다(나머지는 읽기 전용).

엔드포인트(POST, JSON):
  - /api/robot/torque      {"on": bool}          힘 빼기/넣기. 넣어도 이동 재개는 하지 않는다(resume_needed 로 알림)
  - /api/robot/resume      {"confirm": "재개"}    힘을 넣은 뒤 정지 잠김 풀기(Pi /resume)
  - /api/robot/pose_label  {"note": str, "target": str?}  관절·FK·집게 간격·탑뷰 1장·직전 비전 물체를 한 묶음으로 저장

안전 규칙:
  - 실기 판 진행 중(live_run_state 활성 단계, 신선) 또는 로봇 서버 busy 면 힘·재개 요청을 409로 거부한다.
  - 기본으로 이 맥(127.0.0.1·::1)에서 온 요청만 받는다(configs/pose_label.json robot_control.allow_remote_clients).
    다른 출처(Origin)의 브라우저 요청과 JSON 이 아닌 요청은 받지 않는다.
  - 관절 각도가 하나라도 None 이면 저장하지 않는다. 카메라(5558)는 GET 한 장만 읽는다(HEAD 금지).
실행 환경: Mac Python 3.12.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple
from urllib.parse import urlparse

from ..config import PACKAGE_ROOT, load_json_config
from ..hw_client import RESUME_CONFIRM, HardwareClient, RobotHTTPError
from ..kinematics import arm_points, pad_center_cm, servo_to_real, shoulder_load, tip_state
from ..orch_settings import finger_gap_cm
from .camera_proxy import fetch_frame_jpeg
from .state_provider import fetch_robot_state

ROBOT_POST_PATHS = ("/api/robot/torque", "/api/robot/resume", "/api/robot/pose_label")
LABEL_SCHEMA = "dofbot_grasp_label_v1"
_LOOPBACK = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
Result = Tuple[int, Dict[str, Any]]


def load_pose_label_config() -> Dict[str, Any]:
    return load_json_config("pose_label.json")


def request_block_reason(client_ip: str, headers: Mapping[str, str], cfg: Mapping[str, Any]) -> Optional[Tuple[int, str]]:
    """요청 출처 검사. 막아야 하면 (HTTP 코드, 한국어 사유), 받으면 None."""
    if not cfg["allow_remote_clients"] and client_ip not in _LOOPBACK:
        return 403, (
            f"이 맥(127.0.0.1)에서 연 대시보드에서만 로봇을 제어합니다(요청 주소 {client_ip}). "
            "다른 기기에서 쓰려면 configs/pose_label.json robot_control.allow_remote_clients 를 true 로 바꾸고 대시보드를 다시 시작하세요."
        )
    origin = headers.get("Origin")
    if origin and urlparse(origin).netloc != headers.get("Host", ""):
        return 403, "다른 사이트에서 보낸 로봇 제어 요청은 받지 않습니다."
    ctype = str(headers.get("Content-Type") or "").split(";")[0].strip().lower()
    if ctype != "application/json":
        return 415, "로봇 제어 요청은 Content-Type: application/json 이어야 합니다."
    return None


def round_block_reason(run_state: Optional[Mapping[str, Any]], cfg: Mapping[str, Any]) -> Optional[str]:
    """실기 판이 진행 중이면 거부 사유. 갱신 시각이 없는 진행 단계는 진행 중으로 본다(보수적)."""
    if not isinstance(run_state, Mapping):
        return None
    phase = str(run_state.get("phase") or "")
    if phase not in cfg["round_active_phases"]:
        return None
    age = run_state.get("age_s")
    if isinstance(age, (int, float)) and age > float(cfg["round_state_max_age_s"]):
        return None
    age_txt = f", {age:.0f}s 전 갱신" if isinstance(age, (int, float)) else ""
    return f"실기 판 진행 중(단계 {phase}{age_txt})이라 로봇 제어를 거부합니다. 판이 끝난 뒤 다시 누르세요."


def _robot_precheck(robot_base_url: str, run_state: Optional[Mapping[str, Any]], cfg: Mapping[str, Any]) -> Optional[Result]:
    block = round_block_reason(run_state, cfg)
    if block:
        return 409, {"ok": False, "reason": block}
    robot = fetch_robot_state(robot_base_url)
    if not robot.get("online"):
        return 503, {"ok": False, "reason": f"로봇 서버({robot_base_url})에 연결하지 못했습니다: {robot.get('error')}"}
    if robot.get("busy"):
        return 409, {"ok": False, "reason": "로봇 서버가 이동 요청을 처리 중입니다. 이동이 끝난 뒤 다시 누르세요."}
    return None


def _robot_call(fn: Callable[[], Dict[str, Any]]) -> Result:
    """Pi 응답 오류를 대시보드 응답으로 옮긴다. 404(옛 서버 미지원)→501, 503(I2C 잠금)→503, 그 밖의 거부→409."""
    try:
        return 200, fn()
    except RobotHTTPError as exc:
        status = {404: 501, 503: 503}.get(exc.code, 409)
        return status, {"ok": False, "reason": exc.detail, "robot_status": exc.code, "robot": exc.body}
    except Exception as exc:  # 연결 끊김·시간 초과
        return 502, {"ok": False, "reason": f"로봇 서버 요청 실패: {type(exc).__name__}: {exc}"}


def _client(robot_base_url: str, cfg: Mapping[str, Any]) -> HardwareClient:
    # 사용자가 대시보드 버튼을 눌러 승인한 요청만 여기 온다. 그래서 dry_run=False 로 만든다.
    return HardwareClient(robot_base_url=robot_base_url, dry_run=False, timeout_s=float(cfg["robot_timeout_s"]))


def torque_action(robot_base_url: str, run_state: Optional[Mapping[str, Any]], body: Mapping[str, Any],
                  cfg: Mapping[str, Any]) -> Result:
    on = body.get("on")
    if type(on) is not bool:
        return 400, {"ok": False, "reason": "on 은 true/false 여야 합니다."}
    pre = _robot_precheck(robot_base_url, run_state, cfg)
    if pre:
        return pre
    status, result = _robot_call(lambda: _client(robot_base_url, cfg).set_torque(on))
    if status != 200:
        return status, result
    if on:
        drift = result.get("drift_max_deg")
        drift_txt = f" 힘 넣은 뒤 1초 사이 최대 변화 {drift}°." if drift is not None else ""
        message = f"힘을 넣었습니다. 팔은 정지 상태로 유지됩니다.{drift_txt} 이동을 다시 허용하려면 '이동 재개'를 누르세요."
    else:
        message = "힘을 뺐습니다. 손으로 팔을 받친 채 정답 자세를 잡고 '정답 자세 저장'을 누르세요."
    out: Dict[str, Any] = {
        "ok": True,
        "torque_released": not on,
        "resume_needed": on,
        "message": message,
        "robot": result,
    }
    for key in ("fallback", "warning", "drift_max_deg"):
        if result.get(key) is not None:
            out[key] = result[key]
    return 200, out


def resume_action(robot_base_url: str, run_state: Optional[Mapping[str, Any]], body: Mapping[str, Any],
                  cfg: Mapping[str, Any]) -> Result:
    if body.get("confirm") != RESUME_CONFIRM:
        return 400, {"ok": False, "reason": f'confirm 에 "{RESUME_CONFIRM}" 가 필요합니다.'}
    pre = _robot_precheck(robot_base_url, run_state, cfg)
    if pre:
        return pre
    robot = fetch_robot_state(robot_base_url)
    if not robot.get("resume_needed"):
        return 409, {
            "ok": False,
            "reason": f"힘을 넣은 뒤에만 이동 재개를 합니다(지금 정지 사유: {robot.get('stop_reason') or '없음'}).",
        }
    status, result = _robot_call(lambda: _client(robot_base_url, cfg).resume_motion())
    if status != 200:
        return status, result
    return 200, {"ok": True, "resume_needed": False, "message": "이동 재개를 허용했습니다(정지 잠김 해제).", "robot": result}


def pose_fk(servo_deg: Any) -> Dict[str, Any]:
    """서보각 → 손끝 위치·자세·집게 간격. 규약은 state_provider.fetch_robot_state 와 같다:
    servo_to_real(configs/arm_limits.json servo_zero_offsets_deg) → kinematics.arm_points/tip_state(로봇 기준, z 위)."""
    q = [float(v) for v in servo_deg[:6]]
    real = servo_to_real(q)
    pts, _ = arm_points(real)
    tip_m, tool_dir, tilt = tip_state(real)
    tip_cm = [round(float(v) * 100.0, 2) for v in tip_m]
    return {
        "convention": "servo_to_real(arm_limits.json servo_zero_offsets_deg) → kinematics.tip_state, 로봇 기준 cm",
        "real_deg": [round(v, 2) for v in real],
        "tip_cm": tip_cm,
        "radius_cm": round(math.hypot(tip_cm[0], tip_cm[1]), 2),
        "tool_dir": [round(float(v), 4) for v in tool_dir],
        "tilt_from_vertical_deg": round(float(tilt), 1),
        "pad_center_cm": list(pad_center_cm(real)),
        "shoulder_load": round(float(shoulder_load(pts)), 2),
        # J6 오프셋 0(arm_limits.json)이라 서보각 그대로 gripper_geom 간격 표에 넣는다(server.py finger_gap_cm(40.0)과 같은 규약).
        "finger_gap_cm": round(float(finger_gap_cm(q[5])), 2),
    }


def _new_label_dir(root: Path, stamp: str) -> Path:
    for k in range(1, 100):
        target = root / (stamp if k == 1 else f"{stamp}_{k}")
        try:
            target.mkdir(parents=True, exist_ok=False)
            return target
        except FileExistsError:
            continue
    raise FileExistsError(f"같은 초에 저장한 라벨이 너무 많습니다: {root / stamp}")


def save_pose_label(
    *,
    robot_base_url: str,
    cam_base_url: str,
    body: Mapping[str, Any],
    vision_cache: Optional[Mapping[str, Any]],
    vision_age_s: Optional[float],
    root: Optional[Path],
    cfg: Mapping[str, Any],
) -> Result:
    note = body.get("note", "")
    target = body.get("target")
    if not isinstance(note, str):
        return 400, {"ok": False, "saved": False, "reason": "note 는 문자열이어야 합니다."}
    if target is not None and not isinstance(target, str):
        return 400, {"ok": False, "saved": False, "reason": "target 은 문자열이어야 합니다."}
    note = note.strip()
    if len(note) > int(cfg["note_max_chars"]):
        return 400, {"ok": False, "saved": False, "reason": f"메모는 {cfg['note_max_chars']}자 이하여야 합니다."}

    robot = fetch_robot_state(robot_base_url)
    if not robot.get("online"):
        return 503, {"ok": False, "saved": False, "reason": f"로봇 서버에 연결하지 못해 저장하지 않았습니다: {robot.get('error')}"}
    actual = robot.get("actual_deg")
    if not isinstance(actual, list) or len(actual) < 6 or any(v is None for v in actual[:6]):
        unread = (
            [f"J{i + 1}" for i, v in enumerate(actual[:6]) if v is None] if isinstance(actual, list) else ["J1~J6"]
        )
        return 409, {
            "ok": False,
            "saved": False,
            "reason": f"관절 각도를 읽지 못해 저장하지 않았습니다({', '.join(unread) or '6축 미만'}). 잠시 뒤 다시 누르세요.",
            "actual_deg": actual,
        }
    servo_deg = [round(float(v), 2) for v in actual[:6]]
    fk = pose_fk(servo_deg)

    storage = cfg["storage"]
    warnings = []
    jpg: Optional[bytes] = None
    image_info: Dict[str, Any] = {"camera": storage["camera"], "file": None}
    try:
        jpg, meta = fetch_frame_jpeg(cam_base_url, storage["camera"], timeout_s=float(cfg["camera_timeout_s"]))
        image_info.update(file=storage["image_file"], bytes=len(jpg), meta=meta)
    except Exception as exc:  # 카메라가 없어도 관절 라벨은 남긴다
        image_info["error"] = f"{type(exc).__name__}: {exc}"
        warnings.append(f"탑뷰 카메라 프레임을 읽지 못해 사진 없이 저장했습니다({image_info['error']}).")

    vision: Dict[str, Any] = {"objects": [], "available": False}
    if vision_cache:
        vision = {
            "available": True,
            "updated_at": vision_cache.get("updated_at"),
            "age_s": None if vision_age_s is None else round(float(vision_age_s), 2),
            "vision_mode": vision_cache.get("vision_mode"),
            "proposal_backend": vision_cache.get("proposal_backend"),
            "decision": vision_cache.get("decision"),
            "objects": list(vision_cache.get("objects") or []),
        }
    else:
        warnings.append("직전 비전 결과(/api/twin/vision 캐시)가 없어 물체 목록 없이 저장했습니다.")

    now = time.time()
    label_root = root if root is not None else PACKAGE_ROOT / storage["root"]
    out_dir = _new_label_dir(Path(label_root), time.strftime(storage["dir_time_format"], time.localtime(now)))
    files = []
    if jpg is not None:
        (out_dir / storage["image_file"]).write_bytes(jpg)
        files.append(storage["image_file"])
    label = {
        "schema": LABEL_SCHEMA,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "saved_at_epoch": round(now, 3),
        "note": note,
        "target": target,
        "servo_deg": servo_deg,
        "fk": fk,
        "robot": {
            "url": robot.get("url"),
            "torque_released": robot.get("torque_released"),
            "busy": robot.get("busy"),
            "stop_reason": robot.get("stop_reason"),
            "held_deg": robot.get("held_deg"),
        },
        "top_image": image_info,
        "vision": vision,
        "warnings": warnings,
    }
    # 라벨 파일을 마지막에 쓴다(label.json 이 있으면 묶음이 끝까지 저장된 것).
    (out_dir / storage["label_file"]).write_text(json.dumps(label, ensure_ascii=False, indent=2), encoding="utf-8")
    files.append(storage["label_file"])
    try:
        shown_dir = str(out_dir.relative_to(PACKAGE_ROOT))
    except ValueError:
        shown_dir = str(out_dir)
    tip = fk["tip_cm"]
    return 200, {
        "ok": True,
        "saved": True,
        "dir": shown_dir,
        "files": files,
        "warnings": warnings,
        "message": (
            f"정답 자세를 저장했습니다: {shown_dir} · 손끝 ({tip[0]}, {tip[1]}, {tip[2]})cm · "
            f"집게 간격 {fk['finger_gap_cm']}cm · 물체 {len(vision['objects'])}개"
        ),
        "servo_deg": servo_deg,
        "fk": fk,
    }


def dispatch(
    path: str,
    body: Mapping[str, Any],
    *,
    robot_base_url: str,
    cam_base_url: str,
    run_state: Optional[Mapping[str, Any]],
    vision_cache: Optional[Mapping[str, Any]],
    vision_age_s: Optional[float],
    label_root: Optional[Path],
) -> Result:
    cfg = load_pose_label_config()
    if path == "/api/robot/torque":
        return torque_action(robot_base_url, run_state, body, cfg["robot_control"])
    if path == "/api/robot/resume":
        return resume_action(robot_base_url, run_state, body, cfg["robot_control"])
    if path == "/api/robot/pose_label":
        return save_pose_label(
            robot_base_url=robot_base_url,
            cam_base_url=cam_base_url,
            body=body,
            vision_cache=vision_cache,
            vision_age_s=vision_age_s,
            root=label_root,
            cfg=cfg,
        )
    return 404, {"ok": False, "reason": f"없는 경로입니다: {path}"}

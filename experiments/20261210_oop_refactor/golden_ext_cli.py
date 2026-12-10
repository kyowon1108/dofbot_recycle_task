"""실기 CLI/영상 확인 배선을 네트워크와 모델 없이 실행한다. Mac Python 3.12, cm/도."""

from __future__ import annotations

import io
import json
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from pathlib import Path
from typing import Final
from unittest.mock import patch

from pydantic import JsonValue

from dofbot_hybrid import orchestrator, round_runner
from dofbot_hybrid.orch_settings import OrchestratorSettings, load_orchestrator_settings
from dofbot_hybrid.round_runner import OracleOrchestrator
from dofbot_hybrid.vision_bridge import DetectedObject, LocalVLMClassifier, VisionBridge
from scripts import run_real_round as cli

from .golden_ext_ports import FakeClient, FakeClock, FakeDetector, Payload, Replies

CAM: Final = "http://golden-camera.invalid"
ROBOT: Final = "http://golden-arm.invalid"
SESSION_TYPE: Final = cli.LiveVisionSession


def fake_session(detector: FakeDetector, **options: JsonValue) -> cli.LiveVisionSession:
    """실기 세션의 디스크 기록을 순서가 있는 메모리 이벤트로 받는다."""
    client = detector.client

    def state(payload: Payload) -> None:
        client.log("run_state", payload=payload)

    session = SESSION_TYPE(detector, write_state_fn=state, **options)
    session.stationary_cache.clock = client.clock.monotonic
    return session


def parsed_matrix() -> Payload:
    """실기 파서와 force 옵션의 설정 전달을 기록한다. main을 실행하지 않는다."""
    cases = {
        "defaults": [],
        "six_force": ["--approved", "--n-objects", "6", "--test2", "--test2-policy", "force"],
        "explicit_overrides": ["--n-objects", "6", "--max-picks", "2", "--profile", "extended_verified",
                               "--proposal-backend", "yolo", "--no-allow-reposition", "--no-allow-rim-pinch",
                               "--latent", "shadow", "--vlm-other-policy", "skip"],
    }
    rows: dict[str, JsonValue] = {}
    for name, flags in cases.items():
        args = cli._parse_args(flags)
        configured = load_orchestrator_settings(profile=args.profile, n_objects=args.n_objects)
        settings = cli._orchestrator_settings(args, configured)
        rows[name] = {
            "approved": args.approved, "profile": args.profile, "n_objects": args.n_objects,
            "max_picks": args.max_picks, "limit_s": settings.time_limit_s, "proposal_backend": args.proposal_backend,
            "effective_latent_mode": cli._effective_latent_mode(args), "latent_explicit": args.latent_explicit,
            "allow_reposition": args.allow_reposition, "allow_rim_pinch": args.allow_rim_pinch,
            "vlm_other_policy": args.vlm_other_policy, "vlm_conf_threshold": settings.vlm_conf_threshold,
            "test2_policy": args.test2_policy,
        }
    return rows


def run_cli(target: DetectedObject, other: DetectedObject) -> Payload:
    """실기 main과 조립/실행/검증/정리 코드를 가짜 서버에 배선한다."""
    settings = load_orchestrator_settings(n_objects=6)
    client = FakeClient(settings.park_pose_deg, FakeClock(), Replies())
    sx, sy = settings.sheet_centers_cm[target.material]
    placed = replace(target, x_cm=sx, y_cm=sy)
    detector = FakeDetector(client, ((other, target), (other,), (placed, other), (placed, other), (placed, other)))
    argv = [
        "run_real_round.py", "--approved", "--n-objects", "6", "--materials", "plastic",
        "--camera-drift", "off", "--cam-url", CAM, "--robot-url", ROBOT, "--no-allow-rim-pinch",
        "--no-allow-reposition", "--out", "golden-no-disk", "--after-image", "golden-no-disk.jpg",
    ]

    class FixedPreload(LocalVLMClassifier):
        def load(self) -> None:
            client.log("vlm_load")

        def close(self) -> None:
            client.log("vlm_close")

    def create_client(**options: JsonValue) -> FakeClient:
        client.log("client_create", options=options)
        return client

    def create_detector(backend: str, *, latent_classifier: str, **options: JsonValue) -> FakeDetector:
        client.log("detector_create", backend=backend, latent_classifier=latent_classifier, options=options)
        return detector

    def create_recorder(**options: str | int) -> None:
        client.log("recorder_request", options={key: str(value) for key, value in options.items()})

    def write_state(payload: Payload) -> None:
        client.log("run_state", payload=payload)

    def load_latent(mode: str) -> tuple[str, Payload]:
        client.log("latent_load", mode=mode)
        return "골든 가짜 latent", {"latent_mode": mode}

    def ensure_classifier(bridge: VisionBridge) -> LocalVLMClassifier:
        classifier = FixedPreload()
        bridge.vlm_classifier = classifier
        return classifier

    build_original = cli.build_hardware_orchestrator

    def build(path: Path, *, settings: OrchestratorSettings, **options: str | bool | None) -> OracleOrchestrator:
        client.log("assembly", options=options, time_limit_s=settings.time_limit_s, max_picks=settings.max_picks)
        orch = build_original(path, settings=settings, **options)
        orch.clock, orch.sleep = client.clock.monotonic, client.clock.sleep
        return orch

    # 순수 생산 세션은 유지한다. CWD의 실행 로그·녹화·오버레이는 대역에만 기록한다.
    out = io.StringIO()
    with ExitStack() as stack:
        stack.enter_context(patch.object(cli, "time", client.clock))
        stack.enter_context(patch.object(round_runner, "time", client.clock))
        stack.enter_context(patch.object(cli, "HardwareClient", create_client))
        stack.enter_context(patch.object(orchestrator, "HardwareClient", create_client))
        stack.enter_context(patch.object(cli.DetectorFactory, "create", side_effect=create_detector))
        stack.enter_context(patch.object(cli, "LiveVisionSession", fake_session))
        stack.enter_context(patch.object(cli, "build_hardware_orchestrator", build))
        stack.enter_context(patch.object(cli, "_build_latent", side_effect=load_latent))
        stack.enter_context(patch.object(VisionBridge, "ensure_vlm_classifier", ensure_classifier))
        stack.enter_context(patch.object(cli, "EpisodeRecorder", create_recorder))
        stack.enter_context(patch.object(orchestrator, "EpisodeRecorder", create_recorder))
        stack.enter_context(patch.object(cli, "_write_run_state", write_state))
        decision_log = getattr(cli, "RoundDecisionLog", None)
        if decision_log is not None:
            # 재구성본도 메모리 판정을 실행하되 새 로그의 디스크 쓰기만 막는다.
            stack.enter_context(patch.object(decision_log, "write", return_value=None))
        stack.enter_context(patch.object(cli, "_configure_logging"))
        stack.enter_context(patch("sys.argv", argv))
        stack.enter_context(redirect_stdout(out))
        with patch("sys.argv", [arg for arg in argv if arg != "--approved"]):
            try:
                cli.main()
            except SystemExit as exc:
                client.log("unapproved_exit", reason=str(exc.code))
        exit_code = cli.main()

    # main이 출력하는 연속 JSON 문서를 각각 읽는다. 마지막 요약까지 비교한다.
    text = out.getvalue().lstrip()
    decoder = json.JSONDecoder()
    messages: list[JsonValue] = []
    while text:
        message, end = decoder.raw_decode(text)
        messages.append(message)
        text = text[end:].lstrip()
    return {"exit_code": exit_code, "messages": messages, "ports": client.trace, "state_reads": client.reads}

"""한 판의 보고서용 기록. 제어 경로에서는 메모리만 사용한다."""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid4

from .catalog import (
    ADJACENT, COMPENSATE, HOLD_OTHER, PLASTIC_VETO, PROFILE, RANK, RECOVERY, REJUDGE, SHEET_PRIORITY,
    STRATEGY, Policy,
)

if TYPE_CHECKING:
    from ..plan_types import PickPlan
    from ..stage_execute import PickResult
    from ..vision_bridge import DetectedObject

type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]
type Fields = dict[str, JsonValue]

LOG = logging.getLogger(__name__)
TRACK = re.compile(r"#(-?\d+)\b")


def _observe_only[**P, R](method: Callable[P, R | None]) -> Callable[P, R | None]:
    """기록 메서드 예외를 경고로만 남긴다. 결정 기록은 관찰 전용이라 팔 명령·판 결과를 바꾸면 안 된다."""

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R | None:
        try:
            return method(*args, **kwargs)
        except Exception as exc:  # noqa: BROAD_EXCEPT_OK 보고용 기록 실패를 제어 경로에서 격리한다.
            LOG.warning("판 결정 기록 실패(%s): %s", getattr(method, "__name__", "?"), exc)
            return None

    return wrapper


def _json_default(value: object) -> JsonValue:
    """numpy 스칼라·튜플 등 기본 직렬화가 거부하는 값을 기록 가능한 값으로 바꾼다."""
    item = getattr(value, "item", None)
    if callable(item):
        converted = item()
        if isinstance(converted, float) and not math.isfinite(converted):
            return None
        return converted
    if isinstance(value, (tuple, set, frozenset)):
        return [_finite_json(v) for v in value]
    return str(value)


class NullSink:
    """실기 CLI가 아닌 호출에서 보고용 자료를 만들지 않는다."""

    def active(self) -> None:
        return None


def _object_fields(obj: DetectedObject) -> Fields:
    return {
        "track_id": int(obj.track_id),
        "material": obj.material,
        "source": obj.source,
        "confidence": float(obj.confidence),
        "posture": obj.posture,
        "xy_cm": [float(obj.x_cm), float(obj.y_cm)],
        "dimensions_cm": [float(obj.width_cm), float(obj.length_cm), float(obj.height_cm)],
    }


def _finite_json(value: JsonValue) -> JsonValue:
    match value:
        case float() if not math.isfinite(value):
            return None
        case dict():
            return {key: _finite_json(item) for key, item in value.items()}
        case list() | tuple():
            return [_finite_json(item) for item in value]
        case _:
            return value


def _selection_policy(note: str) -> Policy | None:
    """기존 선택기가 남긴 사유만 분류한다. 물체에 대한 판정을 다시 하지 않는다."""
    if "하향 차단" in note:
        return PLASTIC_VETO
    if "명시적 other" in note:
        return HOLD_OTHER
    if "색종이" in note or "이미 배치 완료" in note:
        return SHEET_PRIORITY
    if "VLM" in note or "로짓 판정" in note:
        return REJUDGE
    return None


class RoundDecisionLog:
    """보고서를 위한 판/시도 누적기. 관측값은 실기 정책의 입력으로 되돌아가지 않는다."""

    def __init__(self) -> None:
        self.round_id = uuid4().hex
        self.round_meta: Fields = {"round_id": self.round_id, "status": "starting"}
        self.attempts: list[JsonValue] = []
        self.failures: list[JsonValue] = []
        self.scans: list[JsonValue] = []
        self.policies: list[JsonValue] = []
        self._attempt: Fields | None = None
        self._attempt_failures: list[JsonValue] = []
        self._attempt_policies: list[JsonValue] = []
        self._phases: list[str] = []
        self._started_s = 0.0
        self._vision: Fields = {}
        self._scene: dict[int, Fields] = {}
        self._notes_by_track: dict[int, list[str]] = {}
        self._vision_pending: list[JsonValue] = []

    def active(self) -> RoundDecisionLog:
        return self

    @_observe_only
    def policy(self, policy: Policy, outcome: str, reason: str = "", **values: JsonValue) -> None:
        entry: Fields = {"policy_id": policy.policy_id, "outcome": outcome, "reason": reason, **values}
        (self._attempt_policies if self._attempt is not None else self.policies).append(entry)

    @_observe_only
    def failure(self, policy: Policy | None, reason: str, alternative: str | None = None) -> None:
        entry: Fields = {
            "policy_id": policy.policy_id if policy is not None else None,
            "reason": reason,
            "alternative": alternative,
            "attempt_index": self._attempt["attempt_index"] if self._attempt is not None else None,
        }
        self.failures.append(entry)
        if self._attempt is not None:
            self._attempt_failures.append(entry)

    @_observe_only
    def vision_evidence(self, evidence: Fields) -> None:
        self._vision = evidence

    @_observe_only
    def scan(self, scene: Sequence[DetectedObject]) -> None:
        self._scene = {int(obj.track_id): _object_fields(obj) for obj in scene}
        self._notes_by_track = {}
        self._vision_pending = []
        self.scans.append({
            "scan_index": len(self.scans) + 1,
            "objects": list(self._scene.values()),
            "vision_evidence": self._vision,
            "policy_results": self._vision_pending,
        })

    @_observe_only
    def selection(self, ordered: Sequence[DetectedObject], notes: Sequence[str]) -> None:
        for note in notes:
            for track in {int(match) for match in TRACK.findall(note)}:
                self._notes_by_track.setdefault(track, []).append(note)
            policy = _selection_policy(note)
            if policy is not None:
                row: Fields = {"policy_id": policy.policy_id, "reason": note}
                self._vision_pending.append(row)
                if policy == HOLD_OTHER:
                    self.failure(policy, note, "후보 제외·장애물 유지")
                elif policy == PLASTIC_VETO:
                    self.failure(policy, note, "YOLO plastic 유지")
                elif policy == REJUDGE and "실패" in note:
                    self.failure(policy, note, "기존 재질 정책에 따름")
        self._vision_pending.append({"policy_id": RANK.policy_id, "ordered_track_ids": [int(obj.track_id) for obj in ordered]})

    @_observe_only
    def begin_attempt(self, target: DetectedObject, rank: int | None) -> None:
        self.end_attempt()
        track = int(target.track_id)
        notes = self._notes_by_track.get(track, [])
        raw_materials = self._vision.get("raw_materials")
        latent = self._vision.get("latent")
        self._attempt_failures = []
        self._attempt_policies = []
        self._phases = []
        self._attempt = {
            "attempt_index": len(self.attempts) + 1,
            "scan_index": len(self.scans),
            "perception": self._scene.get(track),
            "material": {
                "selected": _object_fields(target), "notes": notes,
                "raw": raw_materials.get(str(track)) if isinstance(raw_materials, dict) else None,
                "latent": latent.get(str(track)) if isinstance(latent, dict) else None,
            },
            "selection": {"rank": rank, "notes": notes},
            "grasp": None,
            "placement": None,
            "execution": None,
            "verification": None,
            "elapsed_s": None,
            "episode_dir": None,
            "failures_and_fallbacks": self._attempt_failures,
            "policy_results": self._attempt_policies,
        }
        self.attempts.append(self._attempt)
        self._started_s = perf_counter()

    @_observe_only
    def plan(self, plan: PickPlan) -> None:
        if self._attempt is None:
            self.begin_attempt(plan.target, None)
        if self._attempt is None:
            return
        grasp: Fields = {
            "strategy": plan.strategy_primitive, "profile": plan.profile, "tip_cm": list(plan.grasp_tip_cm),
            "j5_deg": float(plan.grasp.real_deg[4]), "close_deg": plan.close_deg, "note": plan.plan_note,
            "strategy_reason": plan.spec.reason if plan.spec is not None else None,
        }
        placement: Fields | None = None
        if plan.strategy_primitive != "reposition":
            drop = plan.drop
            orient = drop.orientation or {}
            placement = {
                "method": drop.method, "target_xy_cm": list(drop.target_xy_cm), "z_cm": drop.drop_z_cm,
                "carry_height_cm": drop.carry_height_cm, "j5_deg": drop.drop_j5_real_deg,
                "center_xy_cm": orient.get("center_xy_cm"),
            }
            self.policy(ADJACENT, drop.method)
            self.policy(COMPENSATE, "center_compensate" if "center_compensate" in orient.get("tags", ()) else "미적용")
        if plan.regrasp_variant:
            self._attempt["regrasp_plan"] = {"grasp": grasp, "placement": placement}
        else:
            self._attempt.update(grasp=grasp, placement=placement)
        self.policy(STRATEGY, "채택", plan.plan_note, strategy=plan.strategy_primitive, profile=plan.profile)
        if "프로필 폴백" in plan.plan_note or "회피 폴백" in plan.plan_note:
            self.failure(PROFILE, plan.plan_note, plan.profile)
        if "전략 폴백" in plan.plan_note:
            self.failure(STRATEGY, plan.plan_note, plan.strategy_primitive)

    @_observe_only
    def j6(self, label: str, actual_deg: float, source: str) -> None:
        if self._attempt is not None:
            self.policy(RECOVERY, "J6 실측", label, actual_j6_deg=actual_deg, source=source)

    @_observe_only
    def phase(self, phase: str) -> None:
        if self._attempt is not None and (not self._phases or self._phases[-1] != phase):
            self._phases.append(phase)

    @_observe_only
    def verified(self, success: bool, reason: str, *, overwrite: bool = True) -> None:
        if self._attempt is not None and (overwrite or self._attempt["verification"] is None):
            self._attempt["verification"] = {"checked": True, "success": success, "reason": reason}

    def verification_reason(self, default: str) -> str:
        try:
            if self._attempt is not None:
                match self._attempt["verification"]:
                    case {"reason": str(reason)}:
                        return reason
        except Exception as exc:  # noqa: BROAD_EXCEPT_OK 보고용 기록 실패를 제어 경로에서 격리한다.
            LOG.warning("판 결정 기록 실패(verification_reason): %s", exc)
        return default

    @_observe_only
    def executed(self, result: PickResult) -> None:
        if self._attempt is None:
            return
        self._attempt["execution"] = {
            "motion_ok": result.motion_ok, "success": result.success, "fatal": result.fatal,
            "abandoned": result.abandoned, "failure_mode": result.failure_mode,
            "reason": result.reason, "warnings": list(result.warnings), "regrasps": result.regrasps,
            "phases": list(self._phases),
            "commands": [{"label": label, "servo_deg": list(deg), "ms": ms} for label, deg, ms in result.commands],
            "final_regrasp_variant": result.plan.regrasp_variant if result.plan else None,
        }
        self._attempt["episode_dir"] = result.record.episode_dir
        if self._attempt["verification"] is None:
            self._attempt["verification"] = {"checked": False, "success": None, "reason": result.reason}

    @_observe_only
    def end_attempt(self) -> None:
        if self._attempt is not None:
            self._attempt["elapsed_s"] = round(perf_counter() - self._started_s, 3)
            self._attempt = None

    def snapshot(self) -> Fields:
        return {"schema_version": 1, "round_meta": self.round_meta, "attempts": self.attempts,
                "failures_and_fallbacks": self.failures, "scans": self.scans, "policy_results": self.policies}

    def write(self, directory: Path) -> None:
        """실기 CLI 마감에서만 호출한다. 기록 예외가 원래 종료를 가리지 않는다."""
        temp: Path | None = None
        try:
            self.end_attempt()
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                             prefix=f".{self.round_id}.", delete=False) as stream:
                temp = Path(stream.name)
                json.dump(_finite_json(self.snapshot()), stream, ensure_ascii=False, allow_nan=False, indent=2,
                          default=_json_default)
                stream.write("\n")
            os.replace(temp, directory / f"{self.round_id}.json")
        except Exception as exc:  # noqa: BROAD_EXCEPT_OK 실기 마감에서 기록 실패만 격리한다.
            LOG.warning("판 결정 로그 저장 실패: %s", exc)
        finally:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError as exc:
                    LOG.warning("판 결정 로그 임시 파일 정리 실패: %s", exc)

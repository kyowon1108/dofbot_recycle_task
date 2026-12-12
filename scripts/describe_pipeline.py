"""실기 단계 그림과 결정 로그의 보고서 표를 모델 없이 생성한다."""
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# 실행: PYTHONPATH=src 지정 Python scripts/describe_pipeline.py --format markdown

from __future__ import annotations

import argparse
import json
import runpy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dofbot_hybrid.pipeline.catalog import Policy, StageInfo

CATALOG = Path(__file__).resolve().parents[1] / "src" / "dofbot_hybrid" / "pipeline" / "catalog.py"
type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]
type Fields = Mapping[str, JsonValue]


def _mermaid(stages: Sequence[StageInfo], edges: Sequence[tuple[str, str, str]]) -> str:
    rows = ["flowchart TD", *(f'    {stage.stage_id}["{stage.name}"]' for stage in stages)]
    for source, dest, label in edges:
        rows.append(f'    {source} -->|"{label}"| {dest}' if label else f"    {source} --> {dest}")
    return "\n".join(rows)


def _markdown(
    stages: Sequence[StageInfo], edges: Sequence[tuple[str, str, str]], policies: Sequence[Policy],
) -> str:
    rows = ["# 실기 파이프라인", "", "```mermaid", _mermaid(stages, edges), "```", "",
            "| 단계 | 정책 | 설명 | 설정·근거 |", "|---|---|---|---|"]
    for stage in stages:
        for policy in policies:
            if policy.stage == stage:
                rows.append(
                    f"| {stage.name} | {policy.name} (`{policy.policy_id}`) | {policy.description} | "
                    f"`configs/{policy.config}`의 `{policy.key}` · `{policy.basis_key}` |"
                )
    return "\n".join(rows)


def _cell(value: JsonValue) -> str:
    if value is None or value == "":
        return "—"
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text.replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def _fields(value: JsonValue) -> Fields:
    return value if isinstance(value, dict) else {}


def _rows(value: JsonValue) -> list[Fields]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _attempt_rows(attempt: Fields) -> list[tuple[str, JsonValue]]:
    material = _fields(attempt.get("material"))
    selected = _fields(material.get("selected"))
    grasp = _fields(attempt.get("grasp"))
    placement = _fields(attempt.get("placement"))
    execution = _fields(attempt.get("execution"))
    verification = _fields(attempt.get("verification"))
    evidence = [
        {key: row[key] for key in ("reason", "actual_j6_deg", "source") if key in row}
        for row in _rows(attempt.get("policy_results")) if "actual_j6_deg" in row
    ]
    return [
        ("1. 인식·재질", {
            "관측": attempt.get("perception"),
            "원재질 증거": material.get("raw"),
            "잠재 증거": material.get("latent"),
            "채택": {k: selected.get(k) for k in ("track_id", "material", "source", "confidence")} if selected else None,
            "판정 노트": material.get("notes"),
        }),
        ("2. 대상 선택", attempt.get("selection")),
        ("3. 파지 계획", dict(grasp) or None),
        ("4. 놓기 계획", dict(placement) or None),
        ("5. 실행", {
            "단계": execution.get("phases"),
            "재파지": execution.get("regrasps"),
            "재파지 계획": attempt.get("regrasp_plan"),
            "경고": execution.get("warnings"),
            "실측 J6": evidence,
            "사유": execution.get("reason"),
        } if execution else None),
        ("6. 확인", {**verification, "소요 시간(s)": attempt.get("elapsed_s"), "녹화": attempt.get("episode_dir")}),
    ]


def _round_report(doc: Fields) -> str:
    meta = _fields(doc.get("round_meta"))
    title = _cell(meta.get("round_id"))
    lines = [
        f"# 판 결정 보고서 — {title}", "",
        f"물체 {_cell(meta.get('n_objects'))}개 · 한도 {_cell(meta.get('time_limit_s'))}초 · "
        f"백엔드 {_cell(meta.get('backend'))} · 성공 {_cell(meta.get('n_success'))}개",
        f"종료 사유 {_cell(meta.get('stop_reason'))} · 상태 파일 {_cell(meta.get('live_run_state'))} · "
        f"오버레이 {_cell(meta.get('after_image'))}", "",
        "## 시도별 단계 순서", "", "| 시도 | 단계 | 결과·근거 |", "|---|---|---|",
    ]
    attempts = _rows(doc.get("attempts"))
    for attempt in attempts:
        for stage, value in _attempt_rows(attempt):
            lines.append(f"| {_cell(attempt.get('attempt_index'))} | {stage} | {_cell(value)} |")
    if not attempts:
        lines.append("| — | — | 집기·재배치 계획을 시도한 대상 없음 |")
    lines += ["", "## 실패 원인과 대안", "", "| 시도 | 정책 | 사유 | 대안 |", "|---|---|---|---|"]
    failures = _rows(doc.get("failures_and_fallbacks"))
    for row in failures:
        cells = [_cell(row.get(key)) for key in ("attempt_index", "policy_id", "reason", "alternative")]
        lines.append("| " + " | ".join(cells) + " |")
    if not failures:
        lines.append("| — | — | 기록된 실패·폴백 없음 | — |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("mermaid", "markdown"), default="markdown")
    parser.add_argument("--round", type=Path, help="결정 로그 JSON을 보고서용 Markdown으로 표시")
    args = parser.parse_args(argv)
    if args.round is not None:
        try:
            data = json.loads(args.round.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"판 결정 로그를 읽을 수 없습니다: {exc}")
        if not isinstance(data, dict) or not isinstance(data.get("round_meta"), dict):
            parser.error("판 결정 로그 형식이 아닙니다.")
        print(_round_report(data))
    else:
        catalog = runpy.run_path(str(CATALOG))  # 패키지 루트의 검출·기하 의존성을 불러오지 않는다.
        stages, edges = catalog["STAGES"], catalog["EDGES"]
        print(_mermaid(stages, edges) if args.format == "mermaid" else _markdown(stages, edges, catalog["POLICIES"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

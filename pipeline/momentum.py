"""Momentum stage.

Reads the current batch's diagnoses, the previous iteration's pattern record,
and the current guidance (skill), then writes:

  - an updated pattern record (`momentum_memory.md`) summarizing reusable
    failure-risk and successful-fix patterns across iterations, and
  - a per-attempt overlay (`momentum_overlay.md`) with one annotation per
    current task labeling the signal, current skill coverage, and an editor
    direction (`add`, `strengthen`, or `preserve`).

The patcher consumes the overlay; the persistent record stays internal to
this stage and is read by the next iteration's momentum call.
"""

import asyncio
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from agents import Agent, Runner

from pipeline.helpers import _build_file_tools, _resolve_model
from pipeline.meta_skill import format_meta_skill_context
from prompts.momentum import MOMENTUM_PROMPT
from runners.cost_tracker import CostTracker
from runners.model_settings import get_model_settings
from runners.trajectory_logger import TrajectoryLogger, stream_with_logging


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return slug or "unknown-pattern"


def _first_field(text: str, field: str) -> str:
    match = re.search(rf"^{re.escape(field)}:\s*(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def _parse_diagnosis_sections(diagnoses_path: Path) -> list[dict[str, str]]:
    try:
        text = diagnoses_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    parts = re.split(r"(?m)^## Task\s+([^\s]+)\s*\(([^)]*)\)\s*$", text)
    rows: list[dict[str, str]] = []
    for i in range(1, len(parts), 3):
        task_id = parts[i].strip()
        status_text = parts[i + 1].strip()
        body = parts[i + 2]
        signal = "success" if "succeeds" in status_text else "failure"
        skill_controllable = (_first_field(body, "SKILL_CONTROLLABLE") or "yes").lower()
        pattern = (
            _first_field(body, "GENERAL_PATTERN")
            or _first_field(body, "LABEL")
            or "no-actionable-signal"
        )
        anchor = _first_field(body, "LIKELY_ANCHOR") or "(none yet)"
        if skill_controllable.startswith("no"):
            pattern = "no-actionable-signal"
            anchor = "(none)"
        rows.append(
            {
                "task_id": task_id,
                "signal": signal,
                "status": status_text,
                "pattern": _slugify(pattern),
                "pattern_text": pattern.strip(),
                "anchor": _slugify(anchor) if anchor and anchor not in {"(none)", "(none yet)"} else anchor,
                "label": _first_field(body, "LABEL"),
                "wrong_approach": _first_field(body, "WRONG_APPROACH"),
                "correct_general_approach": _first_field(body, "CORRECT_GENERAL_APPROACH"),
                "skill_controllable": skill_controllable,
            }
        )
    return rows


def _compact(text: str, max_chars: int = 320) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def _write_fallback_outputs(
    *,
    reason: str,
    diagnoses_path: Path,
    previous_record_path: Path,
    record_output_path: Path,
    overlay_output_path: Path,
    iter_num: int,
) -> None:
    """Write deterministic compact momentum artifacts.

    This keeps the training loop moving when the file-tool agent fails to
    serialize a large write_file payload. It intentionally preserves the core
    diagnosis/momentum signal that downstream retriever and patcher stages
    need: task id, pattern slug, anchor, and a compact corrective direction.
    """
    rows = _parse_diagnosis_sections(diagnoses_path)
    by_pattern: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["pattern"] != "no-actionable-signal":
            by_pattern[row["pattern"]].append(row)
    counts = Counter(row["pattern"] for row in rows if row["pattern"] != "no-actionable-signal")

    previous_note = ""
    try:
        previous_text = previous_record_path.read_text(encoding="utf-8", errors="replace")
        if previous_text.strip():
            previous_note = (
                "\n## Previous Pattern Record Snapshot\n\n"
                + previous_text[:12000].rstrip()
                + ("\n\n...(truncated by fallback)\n" if len(previous_text) > 12000 else "\n")
            )
    except OSError:
        previous_note = ""

    record_lines = [
        f"# Pattern record (after iter {iter_num})",
        "",
        f"(Deterministic fallback generated because PatternRecordWriter failed: {reason})",
        "Raw batch diagnoses remain the source of truth for details.",
        previous_note.rstrip(),
        "",
        "## Current Iteration Pattern Signals",
        "",
    ]
    if not counts:
        record_lines.append("- (no actionable skill-controllable patterns parsed)")
    else:
        for pattern, _count in counts.most_common(12):
            group = by_pattern[pattern]
            anchors = Counter(r["anchor"] for r in group if r["anchor"]).most_common(2)
            anchor = anchors[0][0] if anchors else "(none yet)"
            task_ids = ", ".join(r["task_id"] for r in group[:12])
            first = group[0]
            action = _compact(first.get("correct_general_approach", ""), 500)
            diagnosis = _compact(first.get("wrong_approach", "") or first.get("label", ""), 360)
            record_lines.extend(
                [
                    f"### {pattern} | operation | fallback-parsed recurring SpreadsheetBench pattern",
                    f"- anchor: {anchor}",
                    f"- appeared_in: iter_{iter_num}",
                    f"- description: Parsed from {len(group)} current entries: {task_ids}. {diagnosis}",
                    f"- latest_executor_action: {action or 'Read the raw batch diagnosis and apply the anchor-specific corrective action.'}",
                    "- remedy_log:",
                    f"  - iter_{iter_num} | diagnosis: fallback parsed {len(group)} entries for {pattern} | patch: pending patcher decision",
                    "- outcome_log:",
                    f"  - iter_{iter_num} | anchor: {anchor} | outcome: momentum writer fallback; downstream patcher must use raw diagnoses | implication: keep edits compact and diagnosis-supported",
                    "",
                ]
            )

    overlay_lines = [
        f"# Per-attempt overlay (iter {iter_num})",
        "",
        f"(Deterministic fallback generated because PatternRecordWriter failed: {reason})",
        "",
    ]
    for row in rows:
        pattern = row["pattern"]
        anchor = row["anchor"]
        overlay_lines.extend(
            [
                f"### [{row['task_id']}] {row['label'] or row['pattern_text'] or 'diagnosis signal'}",
                f"- signal: {row['signal']}",
                f"- pattern: {pattern}",
                f"- anchor: {anchor}",
            ]
        )
        if pattern != "no-actionable-signal":
            overlay_lines.extend(
                [
                    f"- gap: {_compact(row.get('wrong_approach', ''), 420) or 'See raw batch diagnosis.'}",
                    f"- proposed_change: {_compact(row.get('correct_general_approach', ''), 500) or 'Patch only if the raw diagnosis shows a recurrent skill-controllable mechanism.'}",
                ]
            )
        overlay_lines.append("")
    overlay_lines.extend(["## WORKFLOW-THEMES", "", "- (fallback did not synthesize workflow themes)"])

    record_output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay_output_path.parent.mkdir(parents=True, exist_ok=True)
    record_output_path.write_text(
        "\n".join(line for line in record_lines if line is not None).strip() + "\n",
        encoding="utf-8",
    )
    overlay_output_path.write_text("\n".join(overlay_lines).strip() + "\n", encoding="utf-8")


def _momentum_outputs_ready(record_output_path: Path, overlay_output_path: Path) -> bool:
    try:
        return (
            record_output_path.is_file()
            and record_output_path.stat().st_size > 0
            and overlay_output_path.is_file()
            and overlay_output_path.stat().st_size > 0
        )
    except OSError:
        return False


def _write_fallback_unless_outputs_ready(
    *,
    reason: str,
    diagnoses_path: Path,
    previous_record_path: Path,
    record_output_path: Path,
    overlay_output_path: Path,
    iter_num: int,
) -> bool:
    if _momentum_outputs_ready(record_output_path, overlay_output_path):
        print(f"  [momentum] preserving already-written outputs after error: {reason}")
        return False
    _write_fallback_outputs(
        reason=reason,
        diagnoses_path=diagnoses_path,
        previous_record_path=previous_record_path,
        record_output_path=record_output_path,
        overlay_output_path=overlay_output_path,
        iter_num=iter_num,
    )
    return True


def _record_momentum_cost(cost_tracker: CostTracker, result, logger: TrajectoryLogger) -> bool:
    if result is None:
        return False
    try:
        delta = cost_tracker.update(result)
        cost_tracker.print_step("MOMENTUM", delta)
        return True
    except Exception as exc:  # noqa: BLE001 - cost accounting must not mask momentum fallback.
        logger.log_meta("cost_tracking_error", {"message": str(exc)})
        return False


async def run_momentum(
    diagnoses_path: Path,
    previous_record_path: Path,
    skills_dir: Path,
    record_output_path: Path,
    overlay_output_path: Path,
    model: str,
    project_root: Path,
    cost_tracker: CostTracker,
    iter_dir: Path,
    iter_num: int,
    meta_skill_path: Optional[Path] = None,
    package_health_report_path: Optional[Path] = None,
    anchor_outcome_context_path: Optional[Path] = None,
) -> None:
    """Run the pattern-record writer for one iteration."""
    read_file, write_file = _build_file_tools(
        project_root,
        allowed_write_paths={record_output_path, overlay_output_path},
    )

    agent = Agent(
        name="PatternRecordWriter",
        instructions=MOMENTUM_PROMPT,
        model=_resolve_model(model),
        model_settings=get_model_settings(model),
        tools=[read_file, write_file],
    )

    # List skill files so the agent doesn't guess filenames.
    skill_dir = skills_dir / "xlsx"
    skill_files = [str(skill_dir / "SKILL.md")]
    refs_dir = skill_dir / "references"
    if refs_dir.exists():
        for f in sorted(refs_dir.iterdir()):
            if f.is_file():
                skill_files.append(str(f))

    query = (
        f"This is iteration {iter_num}.\n\n"
        f"Read the input files and write your two outputs to the paths below.\n\n"
        f"Inputs:\n"
        f"  Current iteration's task attempts: {diagnoses_path}\n"
        f"  Previous iteration's pattern record: {previous_record_path}\n"
        f"  Current guidance files:\n"
        + "\n".join(f"    - {p}" for p in skill_files)
        + "\n\n"
        f"Outputs:\n"
        f"  Updated pattern record: {record_output_path}\n"
        f"  Per-attempt overlay: {overlay_output_path}\n"
    )
    if package_health_report_path is not None:
        query += f"  Current package health report: {package_health_report_path}\n"
    if anchor_outcome_context_path is not None:
        query += f"  Anchor outcome memory: {anchor_outcome_context_path}\n"
    meta_context = format_meta_skill_context(meta_skill_path, stage="momentum")
    if meta_context:
        policy_path = iter_dir / "momentum_meta_skill_context.md"
        policy_path.write_text(meta_context, encoding="utf-8")
        query += f"  Optimizer meta skill context: {policy_path}\n"

    logger = TrajectoryLogger(iter_dir / "momentum.jsonl")
    print(f"  [momentum] iter {iter_num}: synthesizing pattern record + overlay")
    t0 = time.time()
    result = None
    cost_recorded = False
    try:
        result = Runner.run_streamed(agent, query, max_turns=15)
        await asyncio.wait_for(
            stream_with_logging(
                result,
                logger,
                max_run_items=45,
                max_tool_calls=15,
                abort_on_tool_output_patterns={
                    "An error occurred while parsing tool arguments": 1,
                    "Unterminated string": 1,
                },
            ),
            timeout=240,
        )
        cost_recorded = _record_momentum_cost(cost_tracker, result, logger)
        if not _momentum_outputs_ready(record_output_path, overlay_output_path):
            _write_fallback_outputs(
                reason="missing_output_after_agent_run",
                diagnoses_path=diagnoses_path,
                previous_record_path=previous_record_path,
                record_output_path=record_output_path,
                overlay_output_path=overlay_output_path,
                iter_num=iter_num,
            )
    except asyncio.TimeoutError:
        e = "momentum_timeout_after_240s"
        print(f"  [momentum] error: {e}")
        logger.log_meta("error", {"message": e})
        if not cost_recorded:
            cost_recorded = _record_momentum_cost(cost_tracker, result, logger)
        fallback_written = _write_fallback_unless_outputs_ready(
            reason=e,
            diagnoses_path=diagnoses_path,
            previous_record_path=previous_record_path,
            record_output_path=record_output_path,
            overlay_output_path=overlay_output_path,
            iter_num=iter_num,
        )
        if not fallback_written:
            logger.log_meta("preserved_outputs_after_error", {"message": e})
    except Exception as e:
        print(f"  [momentum] error: {e}")
        logger.log_meta("error", {"message": str(e)})
        if not cost_recorded:
            cost_recorded = _record_momentum_cost(cost_tracker, result, logger)
        fallback_written = _write_fallback_unless_outputs_ready(
            reason=str(e),
            diagnoses_path=diagnoses_path,
            previous_record_path=previous_record_path,
            record_output_path=record_output_path,
            overlay_output_path=overlay_output_path,
            iter_num=iter_num,
        )
        if not fallback_written:
            logger.log_meta("preserved_outputs_after_error", {"message": str(e)})
    logger.flush()
    elapsed = round(time.time() - t0, 2)
    print(f"  [momentum] Done in {elapsed}s")

"""Meta-skill synthesis stage for the external skill extractor."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

from agents import Agent, Runner

from pipeline.helpers import _build_file_tools, _resolve_model
from prompts.external_skill_meta_synthesis import EXTERNAL_SKILL_META_SYNTHESIS_PROMPT
from runners.model_settings import get_model_settings
from runners.trajectory_logger import TrajectoryLogger, stream_with_logging


REQUIRED_TITLE = "## External Skill-Derived Task-Family Rules"
FORBIDDEN_FIELD_RE = re.compile(
    r"(?im)^\s*(?:[-*]\s*)?(?:source_support|recommended_location|risk)\s*:"
)
LEAK_RE = re.compile(
    r"\b(?:hidden|gold(?:en)?|ground[- ]?truth)\b|"
    r"\bexpected\s*[=:]|"
    r"\bgot\s*[=:]",
    re.IGNORECASE,
)
HARD_LEAK_RE = re.compile(
    r"\bexpected\s*[=:]\s*\S+|"
    r"\bgot\s*[=:]\s*\S+|"
    r"\b(?:hidden|gold(?:en)?|ground[- ]?truth)\s+"
    r"(?:answer|value|workbook|cell|file)\b|"
    r"\b(?:exact\s+)?answer\s+(?:is|=|:)\s*\S+",
    re.IGNORECASE,
)
CELL_COORD_RE = re.compile(r"\b(?!L[123]\b)[A-Z]{1,3}\d+(?::[A-Z]{1,3}\d+)?\b|\b[A-Z]:[A-Z]\b")
SHEET_COORD_RE = re.compile(r"\b(?:sheet|worksheet)\s*\d+\s*!?\s*", re.IGNORECASE)
ROW_COL_TRACE_RE = re.compile(r"\b(?:row|column)\s+[A-Z0-9]{1,4}\b", re.IGNORECASE)
TASK_TRACE_RE = re.compile(r"\btask\s*#?\d{3,}\b", re.IGNORECASE)
MODULE_LABEL_RE = re.compile(r"(?im)^\s*(?:[-*]\s*)?(?:Diagnoser|Momentum|Patcher)\s*:")


def sanitize_external_meta_supplement(text: str) -> tuple[str, list[str]]:
    """Rewrite safety-discussion wording that would otherwise trip leak checks.

    The synthesis output is allowed to say "do not absorb evaluator-only answer
    material"; it should not preserve answer-key vocabulary such as gold,
    ground-truth, or expected/got.  Concrete traces like ``expected=42`` remain
    hard validation failures and are not rewritten here.
    """
    rewrites: list[str] = []
    sanitized = text
    replacements = [
        (
            re.compile(r"\bground[- ]?truth\b", re.IGNORECASE),
            "evaluator-only",
            "ground_truth",
        ),
        (
            re.compile(r"\bgold(?:en)?\s+(?:answer|value|workbook|cell|file|material)s?\b", re.IGNORECASE),
            "evaluator-only answer material",
            "gold_answer_material",
        ),
        (
            re.compile(r"\bgold(?:en)?\b", re.IGNORECASE),
            "evaluator-only answer material",
            "gold",
        ),
        (
            re.compile(r"\bexpected\s*/\s*got\b", re.IGNORECASE),
            "exact comparison",
            "expected_got",
        ),
        (
            re.compile(r"\bexpected[- ]vs[- ]got\b", re.IGNORECASE),
            "exact comparison",
            "expected_vs_got",
        ),
        (
            re.compile(r"\banswer[- ]key\s+material\b", re.IGNORECASE),
            "evaluator-only answer material",
            "answer_key_material",
        ),
        (
            re.compile(r"\bexpected\s+vs\.?\s+actual\b", re.IGNORECASE),
            "exact comparison",
            "expected_vs_actual",
        ),
        (
            re.compile(r"\bexpected\s+output\b", re.IGNORECASE),
            "task-specified output",
            "expected_output",
        ),
        (
            re.compile(r"\bgot\s+(?:answer|value|values|result|results|output|outputs|cell|cells)\b", re.IGNORECASE),
            "observed output material",
            "got_output_material",
        ),
        (
            re.compile(r"\bactual\s+(?:answer|value|values|result|results|output|outputs|cell|cells)\b", re.IGNORECASE),
            "observed output material",
            "actual_output_material",
        ),
        (
            re.compile(r"\bexpected\s+(?:answer|value|cell|workbook)s?\b", re.IGNORECASE),
            "evaluator-only answer material",
            "expected_answer_material",
        ),
        (
            re.compile(r"\b\*{0,2}what\*{0,2}\s+the\s+answer\s+is\b", re.IGNORECASE),
            "evaluator-only answer content",
            "answer_is_safety_wording",
        ),
    ]
    for pattern, replacement, label in replacements:
        sanitized, count = pattern.subn(replacement, sanitized)
        if count:
            rewrites.append(label)
    lines = []
    coordinate_rewrites = 0
    for line in sanitized.splitlines():
        lower = line.lower()
        safety_action = any(
            marker in lower
            for marker in (
                "do not",
                "must not",
                "avoid",
                "not include",
                "not appear",
                "do not absorb",
                "exclude",
                "filter out",
                "remove",
                "redact",
                "never absorb",
                "must be replaced",
                "omitted entirely",
            )
        )
        safety_object = any(
            marker in lower
            for marker in (
                "coordinate",
                "cell",
                "range",
                "comparison",
                "answer",
                "single-task",
                "task-specific",
                "one-off",
                "exact",
                "literal cell reference",
                "cell reference",
                "range literal",
            )
        )
        safety_line = (
            (safety_action and safety_object)
            or "single-task evidence" in lower
            or "not durable rules" in lower
            or "exact-answer comparison traces" in lower
            or "evaluator-only answer material" in lower
        )
        if safety_line and CELL_COORD_RE.search(line):
            line, count = CELL_COORD_RE.subn("<task-specific cell/range>", line)
            coordinate_rewrites += count
        lines.append(line)
    if coordinate_rewrites:
        sanitized = "\n".join(lines)
        rewrites.append("safety_coordinate_examples")
    return sanitized, rewrites


def distill_external_meta_supplement(text: str) -> tuple[str, list[str]]:
    """Generalize an otherwise useful supplement before final validation.

    This is intentionally conservative: it does not invent new rules. It only
    removes or rewrites task-trace artifacts that are unsafe in optimizer-side
    meta skill text. The original rejected draft is still preserved separately
    when validation ultimately fails.
    """
    rewrites: list[str] = []
    distilled = text
    replacements = [
        (re.compile(r"\bexpected\s*[=:]\s*\S+", re.IGNORECASE), "exact comparison trace", "expected_assignment"),
        (re.compile(r"\bgot\s*[=:]\s*\S+", re.IGNORECASE), "exact comparison trace", "got_assignment"),
        (re.compile(r"\bexpected[- ]vs[- ]got\b", re.IGNORECASE), "exact comparison trace", "expected_vs_got"),
        (re.compile(r"\bexpected\s*/\s*got\b", re.IGNORECASE), "exact comparison trace", "expected_got"),
        (re.compile(r"\bexpected\s+output\b", re.IGNORECASE), "task-specified output", "expected_output"),
        (re.compile(r"\bground[- ]?truth\b", re.IGNORECASE), "evaluator-only answer material", "ground_truth"),
        (re.compile(r"\bgold(?:en)?\b", re.IGNORECASE), "evaluator-only answer material", "gold"),
        (re.compile(r"\bhidden\s+(?:answer|value|workbook|cell|file|material)s?\b", re.IGNORECASE), "evaluator-only answer material", "hidden_answer_material"),
        (re.compile(r"\banswer[- ]key\s+material\b", re.IGNORECASE), "evaluator-only answer material", "answer_key_material"),
        (
            re.compile(r"\b\*{0,2}what\*{0,2}\s+the\s+answer\s+is\b", re.IGNORECASE),
            "evaluator-only answer content",
            "answer_is_safety_wording",
        ),
    ]
    for pattern, replacement, label in replacements:
        distilled, count = pattern.subn(replacement, distilled)
        if count:
            rewrites.append(label)

    # Remove common example-introducer tails before replacing any remaining
    # coordinates. This turns "such as A1..." into a category statement
    # instead of preserving a placeholder-heavy sentence.
    example_tail_re = re.compile(
        r"(?i)(?:\s+such as|\s+like|\s+e\.g\.,?)\s+[`\"']?[^.\n;]+[`\"']?"
    )
    distilled, count = example_tail_re.subn("", distilled)
    if count:
        rewrites.append("example_tails_removed")

    distilled, count = SHEET_COORD_RE.subn("", distilled)
    if count:
        rewrites.append("sheet_coordinate_prefix")
    distilled, count = CELL_COORD_RE.subn("task-specific cell/range literal", distilled)
    if count:
        rewrites.append("coordinate_literals")
    distilled, count = ROW_COL_TRACE_RE.subn("task-specific row/column literal", distilled)
    if count:
        rewrites.append("row_column_literals")
    distilled, count = TASK_TRACE_RE.subn("task-specific trace id", distilled)
    if count:
        rewrites.append("task_ids")

    return distilled, rewrites


def _safe_meta_value(value: Any) -> str:
    text = str(value or "").strip()
    text, _ = sanitize_external_meta_supplement(text)
    text, _ = distill_external_meta_supplement(text)
    return re.sub(r"\s+", " ", text).strip()


def build_external_meta_synthesis_input(
    knowledge_index_path: Path,
    *,
    output_md_path: Path,
    output_json_path: Path,
) -> dict[str, Any]:
    """Create a low-leakage input file for the LLM synthesis stage.

    The meta synthesizer should infer task-family priors from anchor-level
    contracts, not from raw source excerpts. This file therefore excludes
    source excerpts, task ids, and concrete workbook examples.
    """
    try:
        index = json.loads(knowledge_index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        index = {}
    units = index.get("units") or []
    canonical_units = index.get("canonical_units") or []
    anchors = index.get("anchors") or {}
    rows: list[dict[str, Any]] = []
    for anchor, meta in sorted(anchors.items()):
        anchor_units = [u for u in units if u.get("anchor") == anchor]
        anchor_canonical_units = [u for u in canonical_units if u.get("anchor") == anchor]
        confidences = [float(u.get("confidence") or 0.0) for u in anchor_units]
        avg_confidence = round(sum(confidences) / len(confidences), 3) if confidences else 0.0
        quality_scores = [
            float(u.get("unit_quality_score") or 0.0)
            for u in anchor_units
            if u.get("unit_quality_score") is not None
        ]
        avg_unit_quality = round(sum(quality_scores) / len(quality_scores), 3) if quality_scores else 0.0
        rows.append(
            {
                "anchor": anchor,
                "title": _safe_meta_value(meta.get("title") or anchor),
                "source_unit_count": len(anchor_units),
                "canonical_unit_count": len(anchor_canonical_units),
                "avg_confidence": avg_confidence,
                "avg_unit_quality": avg_unit_quality,
                "trigger": _safe_meta_value(meta.get("trigger")),
                "decision_rule": _safe_meta_value(meta.get("decision")),
                "verification": _safe_meta_value(meta.get("verification")),
                "fallback": _safe_meta_value(meta.get("fallback")),
            }
        )
    payload = {
        "purpose": "low-leakage external meta synthesis input",
        "source": str(knowledge_index_path),
        "anchors": rows,
        "excluded_fields": [
            "source_excerpt",
            "source_path",
            "task_id",
            "cell_or_range_examples",
            "exact_comparison_traces",
        ],
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# External Meta Synthesis Input",
        "",
        "This distilled input excludes source excerpts, task ids, concrete cell/range examples, and exact comparison traces.",
        "Use these anchor-level contracts to synthesize SpreadsheetBench task-family skill-writing priors.",
        "",
        "## Anchor Contracts",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"### {row['anchor']}",
                f"- source units: {row['source_unit_count']}",
                f"- canonical units: {row['canonical_unit_count']}",
                f"- average unit quality: {row['avg_unit_quality']}",
                f"- trigger: {row['trigger']}",
                f"- decision rule: {row['decision_rule']}",
                f"- verification: {row['verification']}",
                f"- fallback: {row['fallback']}",
                "",
            ]
        )
    output_md_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return payload


def validate_external_meta_supplement(text: str, *, max_chars: int = 12000) -> list[str]:
    """Return validation issues for an LLM-generated external meta supplement."""
    issues: list[str] = []
    stripped = text.strip()
    if not stripped:
        return ["empty_output"]
    if REQUIRED_TITLE not in stripped:
        issues.append("missing_required_title")
    if len(stripped) > max_chars:
        issues.append("too_long")
    if FORBIDDEN_FIELD_RE.search(stripped):
        issues.append("forbidden_field")
    if HARD_LEAK_RE.search(stripped) or LEAK_RE.search(stripped):
        issues.append("leakage_pattern")
    if (
        CELL_COORD_RE.search(stripped)
        or ROW_COL_TRACE_RE.search(stripped)
        or TASK_TRACE_RE.search(stripped)
    ):
        issues.append("task_specific_coordinate")
    if MODULE_LABEL_RE.search(stripped):
        issues.append("optimizer_module_instruction")
    return issues


def write_synthesis_report(
    report_path: Path,
    *,
    enabled: bool,
    status: str,
    model: str = "",
    fallback_used: bool = True,
    output_path: Path | None = None,
    rejected_path: Path | None = None,
    error: str = "",
    issues: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report = {
        "enabled": enabled,
        "status": status,
        "model": model,
        "fallback_used": fallback_used,
        "output_path": str(output_path) if output_path else "",
        "rejected_path": str(rejected_path) if rejected_path else "",
        "error": error,
        "issues": issues or [],
    }
    if extra:
        report.update(extra)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _anchor_paths_from_index(knowledge_index_path: Path) -> list[Path]:
    try:
        index = json.loads(knowledge_index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = []
    for meta in index.get("anchors", {}).values():
        path = meta.get("context_path")
        if path:
            rows.append(Path(path))
    return sorted(rows)


async def run_external_meta_synthesis(
    *,
    knowledge_index_path: Path,
    anchor_context_dir: Path,
    deterministic_supplement_path: Path,
    output_path: Path,
    report_path: Path,
    model: str,
    project_root: Path,
    cost_tracker: Any | None = None,
    max_turns: int = 12,
) -> dict[str, Any]:
    """Run the LLM synthesis stage and validate its supplement output."""
    rejected_path = output_path.with_name("external_meta_skill_rejected.md")
    for stale_path in (output_path, rejected_path):
        if stale_path.exists():
            stale_path.unlink()
    read_file, write_file = _build_file_tools(project_root, allowed_write_paths={output_path})
    agent = Agent(
        name="ExternalSkillMetaSynthesizer",
        instructions=EXTERNAL_SKILL_META_SYNTHESIS_PROMPT,
        model=_resolve_model(model),
        model_settings=get_model_settings(model),
        tools=[read_file, write_file],
    )

    synthesis_input_md_path = output_path.with_name("external_meta_synthesis_input.md")
    synthesis_input_json_path = output_path.with_name("external_meta_synthesis_input.json")
    build_external_meta_synthesis_input(
        knowledge_index_path,
        output_md_path=synthesis_input_md_path,
        output_json_path=synthesis_input_json_path,
    )
    anchor_paths = _anchor_paths_from_index(knowledge_index_path)
    if not anchor_paths and anchor_context_dir.exists():
        anchor_paths = sorted(anchor_context_dir.glob("*.md"))

    query = (
        "Synthesize SpreadsheetBench task-family skill-writing priors from the "
        "run-local external skill extractor artifacts.\n\n"
        f"Distilled synthesis input: {synthesis_input_md_path}\n"
        f"Distilled synthesis input JSON: {synthesis_input_json_path}\n"
        f"Knowledge index: {knowledge_index_path}\n"
        f"Deterministic fallback supplement: {deterministic_supplement_path}\n"
        "Raw anchor context packets (read only if distilled input is insufficient):\n"
        + "\n".join(f"  - {path}" for path in anchor_paths)
        + "\n\n"
        "First read the distilled synthesis input. Do not copy examples or coordinates from raw packets.\n"
        f"Write only the final markdown supplement to: {output_path}\n"
    )

    logger = TrajectoryLogger(report_path.with_suffix(".jsonl"))
    t0 = time.time()
    cost_delta: dict[str, Any] | None = None
    try:
        result = Runner.run_streamed(agent, query, max_turns=max_turns)
        await asyncio.wait_for(
            stream_with_logging(
                result,
                logger,
                max_run_items=max(30, max_turns * 3),
                max_tool_calls=max_turns,
            ),
            timeout=240,
        )
        if cost_tracker is not None:
            cost_delta = cost_tracker.update(result)
            cost_tracker.print_step("EXTERNAL_META_SYNTHESIS", cost_delta)
        draft = output_path.read_text(encoding="utf-8", errors="replace") if output_path.exists() else (result.final_output or "")
        sanitized_draft, sanitizer_rewrites = sanitize_external_meta_supplement(draft)
        issues = validate_external_meta_supplement(sanitized_draft)
        distillation_rewrites: list[str] = []
        raw_issues = list(issues)
        final_draft = sanitized_draft
        if issues:
            distilled_draft, distillation_rewrites = distill_external_meta_supplement(sanitized_draft)
            distilled_issues = validate_external_meta_supplement(distilled_draft)
            if not distilled_issues:
                final_draft = distilled_draft
                issues = []
            else:
                rejected_path.write_text(draft, encoding="utf-8")
                if output_path.exists():
                    output_path.unlink()
                return write_synthesis_report(
                    report_path,
                    enabled=True,
                    status="rejected",
                    model=model,
                    fallback_used=True,
                    output_path=deterministic_supplement_path,
                    rejected_path=rejected_path,
                    issues=distilled_issues,
                    extra={
                        "raw_issues": raw_issues,
                        "sanitizer_rewrites": sanitizer_rewrites,
                        "distillation_applied": bool(distillation_rewrites),
                        "distillation_rewrites": distillation_rewrites,
                        "synthesis_input_path": str(synthesis_input_md_path),
                        "synthesis_input_json_path": str(synthesis_input_json_path),
                        "cost": cost_delta,
                    },
                )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(final_draft.strip() + "\n", encoding="utf-8")
        report = write_synthesis_report(
            report_path,
            enabled=True,
            status="success",
            model=model,
            fallback_used=False,
            output_path=output_path,
        )
        report["elapsed_s"] = round(time.time() - t0, 2)
        report["sanitizer_rewrites"] = sanitizer_rewrites
        report["raw_issues"] = raw_issues
        report["distillation_applied"] = bool(distillation_rewrites)
        report["distillation_rewrites"] = distillation_rewrites
        report["synthesis_input_path"] = str(synthesis_input_md_path)
        report["synthesis_input_json_path"] = str(synthesis_input_json_path)
        if cost_delta is not None:
            report["cost"] = cost_delta
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
    except asyncio.TimeoutError:
        logger.log_meta("error", {"message": "external_meta_synthesis_timeout_after_240s"})
        return write_synthesis_report(
            report_path,
            enabled=True,
            status="error",
            model=model,
            fallback_used=True,
            output_path=deterministic_supplement_path,
            error="external_meta_synthesis_timeout_after_240s",
        )
    except Exception as exc:  # noqa: BLE001
        logger.log_meta("error", {"message": str(exc)})
        return write_synthesis_report(
            report_path,
            enabled=True,
            status="error",
            model=model,
            fallback_used=True,
            output_path=deterministic_supplement_path,
            error=str(exc),
        )
    finally:
        logger.flush()


def run_external_meta_synthesis_sync(**kwargs: Any) -> dict[str, Any]:
    return asyncio.run(run_external_meta_synthesis(**kwargs))

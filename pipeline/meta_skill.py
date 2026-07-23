"""Optimizer-side meta skill memory."""

from __future__ import annotations

import shutil
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

from agents import Agent, Runner

from pipeline.helpers import _build_file_tools, _resolve_model
from prompts.meta_skill import (
    INITIAL_META_SKILL_SPREADSHEETBENCH,
    META_SKILL_PROMPT,
    PATCHER_META_SKILL_PROMPT,
)
from runners.cost_tracker import CostTracker
from runners.model_settings import get_model_settings
from runners.trajectory_logger import TrajectoryLogger, stream_with_logging


DIAGNOSIS_TASK_RE = re.compile(r"^##\s+Task\s+(.+?)\s+\(", re.MULTILINE)
LABEL_RE = re.compile(r"^LABEL:\s*(.+?)\s*$", re.MULTILINE)
ANCHOR_RE = re.compile(r"^LIKELY_ANCHOR:\s*(.+?)\s*$", re.MULTILINE)
H2_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
OVERLAY_BLOCK_RE = re.compile(r"(?=^###\s+\[)", re.MULTILINE)
OVERLAY_TITLE_RE = re.compile(r"^###\s+\[([^\]]+)\]", re.MULTILINE)
OVERLAY_FIELD_RE = re.compile(r"^-\s*([A-Za-z_ -]+):\s*(.*?)\s*$", re.MULTILINE)
FORBIDDEN_PATCHER_META_SECTION_RE = re.compile(
    r"^##\s+(Diagnoser|Momentum|MCTS|Acceptance|Rollout|Evaluator|Executor)\b",
    re.IGNORECASE | re.MULTILINE,
)
LEAKAGE_RE = re.compile(
    r"(\bexpected\s*=|\bgot\s*=|\bactual\s*=|\bgold(?:en)?\s+(?:answer|value|workbook)|"
    r"\bhidden\s+(?:answer|value|workbook)|\bexpected\s+vs\.?\s+actual\b)",
    re.IGNORECASE,
)
TASK_COORD_RE = re.compile(
    r"(\b(?![HL][1-3]\b)\$?[A-Z]{1,3}\$?\d+\b|"
    r"\b\$?[A-Z]{1,3}\$?\d+\s*:\s*\$?[A-Z]{1,3}\$?\d+\b|"
    r"\b\$?[A-Z]{1,3}\s*:\s*\$?[A-Z]{1,3}\b)",
    re.IGNORECASE,
)
TASK_ID_RE = re.compile(
    r"(\btask(?:s)?\s+(?:id(?:s)?\s*)?(?:#?\d{2,6}(?:-\d{1,4})?"
    r"(?:\s*,\s*#?\d{2,6}(?:-\d{1,4})?)*)\b|"
    r"\b\d{3,6}-\d{1,4}\b|"
    r"\b(?:lesson|case)\s+#?\d{4,6}\b|"
    r"(?<=[(\[,])\s*#?\d{2,6}(?:-\d{1,4})?(?=\s*[:),\]])|"
    r"(?<=,\s)#?\d{2,6}(?:-\d{1,4})?(?=\s*[:),\]])|"
    r"^\s*#?\d{4,6}(?=\s*[:),\]]))",
    re.IGNORECASE,
)
COLUMN_ROW_RE = re.compile(
    r"\b(?:column|col)\s+\$?[A-Z]{1,3}\b|\brow\s+\d+\b",
    re.IGNORECASE,
)
PATCHER_META_ALLOWED_SECTIONS = (
    "Patcher Editing Policy",
    "Prior Remedy Outcome Handling",
    "Anchor Outcome Policy",
    "Package Hygiene Policy",
    "External Knowledge Policy",
)
PATCHER_META_REQUIRED_SECTIONS = (
    "Patcher Editing Policy",
    "Prior Remedy Outcome Handling",
    "Anchor Outcome Policy",
    "Package Hygiene Policy",
)
PATCHER_META_LEGACY_SECTION_ALIASES = {
    "Prior Remedy Outcome Handling": ("Failed Candidate Retry Policy",),
}


async def _stream_with_optional_guards(
    result,
    logger: TrajectoryLogger,
    *,
    timeout: int,
    max_run_items: int,
    max_tool_calls: int,
) -> None:
    """Drain a stream with guards while preserving older test monkeypatches."""
    try:
        stream_coro = stream_with_logging(
            result,
            logger,
            max_run_items=max_run_items,
            max_tool_calls=max_tool_calls,
        )
    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        stream_coro = stream_with_logging(result, logger)
    await asyncio.wait_for(stream_coro, timeout=timeout)


def load_initial_meta_skill(seed_name: str | None) -> str:
    name = str(seed_name or "").strip().lower()
    if not name or name in {"none", "false", "off", "disabled"}:
        return ""
    if name in {"spreadsheetbench", "spreadsheetbench_policy_v1", "default"}:
        return INITIAL_META_SKILL_SPREADSHEETBENCH.strip() + "\n"
    path = Path(seed_name)
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace").strip() + "\n"
    return ""


def format_meta_skill_context(meta_skill_path: Path | None, *, stage: str) -> str:
    if meta_skill_path is None or not meta_skill_path.exists():
        return ""
    text = meta_skill_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return ""
    return (
        "## Optimizer Meta Skill\n"
        f"Stage: {stage}\n"
        "This is optimizer-side policy. Use it to decide how this stage should "
        "diagnose, merge, patch, or preserve package content. Do not copy it "
        "into target-facing SKILL.md.\n\n"
        f"{text}\n"
    )


def format_patcher_meta_skill_context(meta_skill_path: Path | None) -> str:
    """Format patcher-only optimizer memory for the Patcher stage."""
    if meta_skill_path is None or not meta_skill_path.exists():
        return ""
    text = meta_skill_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return ""
    return (
        "## Patcher-Only Meta Skill\n"
        "Stage: patcher\n"
        "This is optimizer-side policy for editing the skill package. Use it "
        "to decide how to patch anchors, references, and package structure. "
        "Do not copy it into target-facing SKILL.md.\n\n"
        f"{text}\n"
    )


def ensure_initial_meta_skill(
    run_dir: Path,
    *,
    seed_name: str | None,
    existing_path: Path | None = None,
) -> Path | None:
    if existing_path is not None and existing_path.exists():
        return existing_path
    content = load_initial_meta_skill(seed_name)
    if not content:
        return None
    out = run_dir / "meta_skill" / "meta_skill.md"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
    return out


def ensure_initial_patcher_meta_skill(
    run_dir: Path,
    *,
    source_meta_skill_path: Path | None,
) -> Path | None:
    """Create canonical patcher-only memory from the static meta seed."""
    if source_meta_skill_path is None or not source_meta_skill_path.exists():
        return None
    out = run_dir / "meta_skill" / "patcher_meta_skill.md"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            _derive_initial_patcher_meta_skill(
                source_meta_skill_path.read_text(encoding="utf-8", errors="replace")
            ),
            encoding="utf-8",
        )
    return out


def _extract_h2_section(markdown: str, title: str) -> str:
    matches = list(H2_RE.finditer(markdown or ""))
    for i, match in enumerate(matches):
        if match.group(1).strip().lower() != title.strip().lower():
            continue
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        return markdown[start:end].strip()
    return ""


def _derive_initial_patcher_meta_skill(static_meta_skill: str) -> str:
    """Filter the static optimizer seed down to patcher-consumable policy."""
    patcher = _extract_h2_section(static_meta_skill, "Patcher Policy")
    package = _extract_h2_section(static_meta_skill, "Package Health Policy")
    dataset = _extract_h2_section(static_meta_skill, "SpreadsheetBench Dataset Policy")
    anchors = _extract_h2_section(static_meta_skill, "Mechanism-Level Anchor Library")
    external_rules = _extract_h2_section(
        static_meta_skill,
        "External Skill-Derived Task-Family Rules",
    )

    lines = [
        "# Patcher-Only Optimizer Policy Memory",
        "",
        "This file is read by the Patcher only. It stores editing strategy for",
        "maintaining the L1/L2/L3 skill package, not target-facing task rules.",
        "",
        "## Patcher Editing Policy",
        patcher or "- Edit by supported pattern anchor; avoid duplicate or one-off patches.",
        "",
        "## Prior Remedy Outcome Handling",
        "- This policy applies only when `failed_candidate_retry:<pattern>` "
        "strategies or Prior Remedy Outcomes are provided. Normal first-pass "
        "candidates still follow the ordinary Patcher Editing Policy.",
        "- Retry regeneration starts from the parent package and produces a "
        "fresh sibling candidate; never patch the failed package in place.",
        "- Give the Patcher the same reference inputs as normal candidate "
        "generation: original batch diagnoses, target inventory, candidate "
        "generation context, momentum, meta skill, anchor outcomes, package "
        "health, regression/preservation memory, and selected external "
        "knowledge.",
        "- Treat Prior Remedy Outcomes as weak anchor history only. Use them "
        "only to avoid repeating a failed edit shape or known guard regression; "
        "do not optimize directly against the failed candidate or generate the "
        "opposite remedy unless current diagnosis and target evidence support it.",
        "- If target evidence is absent, weak, infra-only, provider-only, no-op, "
        "or unverifiable, prefer no retry and record the outcome in anchor "
        "history/backlog rather than broadening the skill.",
        "- Retry success requires target/pattern improvement, no preservation/"
        "regression degradation, full batch meeting the parent floor, clean "
        "package health, and no task-specific evidence leaking into "
        "target-facing SKILL.md or references/*.md.",
        "",
        "## Anchor Outcome Policy",
        "- Before patching an existing anchor, inspect prior remedy and outcome history.",
        "- If local edits recur without gains, prefer merge, rewrite, split, or L3 lift.",
        "",
        "## Package Hygiene Policy",
        package or "- Keep L2 compact, keep L3 closed-loop, and prevent leakage.",
        "",
        "## External Knowledge Policy",
        "- Read selected external knowledge when provided, but use it only when "
        "the current diagnosis or momentum supports the same pattern anchor.",
        "- Classify every selected unit as used or ignored before editing. Use "
        "supporting units to shape terminology, verification, fallback, L3 "
        "structure, or code pattern only when they add information beyond the "
        "current package.",
        "- Finish every patcher response with an `EXTERNAL_KNOWLEDGE_AUDIT` "
        "block containing exact selected unit ids in `external_units_used` and "
        "`external_units_ignored`, one valid `ignore_reason`, and one valid "
        "`external_knowledge_effect`. External units may be ignored, but never "
        "silently.",
    ]
    if anchors:
        lines.extend(["", "## Mechanism Anchor Library", anchors])
    if dataset:
        lines.extend(["", "## SpreadsheetBench Dataset Policy", dataset])
    if external_rules:
        lines.extend(
            [
                "",
                "## External Skill-Derived Task-Family Rules",
                external_rules,
            ]
        )
    return "\n".join(lines).strip() + "\n"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _task_diagnosis_metadata(diagnoses_path: Path) -> dict[str, dict[str, str]]:
    if not diagnoses_path.exists():
        return {}
    text = diagnoses_path.read_text(encoding="utf-8", errors="replace")
    matches = list(DIAGNOSIS_TASK_RE.finditer(text))
    result: dict[str, dict[str, str]] = {}
    for i, match in enumerate(matches):
        task_id = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[start:end]
        label_match = LABEL_RE.search(block)
        anchor_match = ANCHOR_RE.search(block)
        result[task_id] = {
            "diagnosis_label": label_match.group(1).strip() if label_match else "",
            "likely_anchor": anchor_match.group(1).strip() if anchor_match else "",
        }
    return result


def _momentum_overlay_metadata(overlay_path: Path) -> dict[str, dict[str, str]]:
    if not overlay_path.exists():
        return {}
    text = overlay_path.read_text(encoding="utf-8", errors="replace")
    result: dict[str, dict[str, str]] = {}
    for block in OVERLAY_BLOCK_RE.split(text):
        if not block.strip().startswith("###"):
            continue
        title_match = OVERLAY_TITLE_RE.search(block)
        if not title_match:
            continue
        task_id = title_match.group(1).strip()
        fields = {
            match.group(1).strip().lower().replace(" ", "_"): match.group(2).strip()
            for match in OVERLAY_FIELD_RE.finditer(block)
        }
        result[task_id] = {
            "momentum_signal": fields.get("signal", ""),
            "momentum_pattern": fields.get("pattern", ""),
            "momentum_anchor": fields.get("anchor", ""),
        }
    return result


def select_meta_skill_comparison_tasks(
    train_dir: Path,
    *,
    window_start_iteration: int,
    window_end_iteration: int,
    max_items: int = 40,
) -> list[dict[str, Any]]:
    """Select comparable tasks from rollout batches inside one update window."""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for iteration in range(window_start_iteration, window_end_iteration + 1):
        iter_dir = train_dir / f"iter_{iteration}"
        batch_path = iter_dir / "batch_seeds.json"
        if not batch_path.exists():
            continue
        try:
            batch_ids = json.loads(batch_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        diagnosis_meta = _task_diagnosis_metadata(iter_dir / "batch_diagnoses.md")
        overlay_meta = _momentum_overlay_metadata(iter_dir / "momentum_overlay.md")
        for task_id in batch_ids:
            task_id = str(task_id)
            if task_id in seen:
                continue
            assessment = _read_json(iter_dir / f"evolve_{task_id}" / "assessment_r0.json")
            if not assessment:
                continue
            is_correct = bool(assessment.get("is_correct"))
            skill_controllable = bool(assessment.get("skill_controllable_failure", True))
            if not is_correct and not skill_controllable:
                continue
            seen.add(task_id)
            meta = diagnosis_meta.get(task_id, {})
            overlay = overlay_meta.get(task_id, {})
            accuracy = assessment.get("accuracy", 0.0)
            records.append(
                {
                    "iteration": iteration,
                    "task_id": task_id,
                    "is_correct": is_correct,
                    "accuracy": float(accuracy or 0.0),
                    "failure_reason": str(assessment.get("failure_reason") or ""),
                    "diagnosis_label": meta.get("diagnosis_label", ""),
                    "likely_anchor": meta.get("likely_anchor", ""),
                    "momentum_signal": overlay.get("momentum_signal", ""),
                    "momentum_pattern": overlay.get("momentum_pattern", ""),
                    "momentum_anchor": overlay.get("momentum_anchor", ""),
                }
            )

    def priority(row: dict[str, Any]) -> tuple[int, int, str]:
        failed = not bool(row.get("is_correct"))
        has_label = bool(
            row.get("diagnosis_label")
            or row.get("likely_anchor")
            or row.get("momentum_pattern")
            or row.get("momentum_anchor")
        )
        if failed and has_label:
            bucket = 0
        elif failed:
            bucket = 1
        else:
            bucket = 2
        return (bucket, int(row.get("iteration") or 0), str(row.get("task_id") or ""))

    records.sort(key=priority)
    if max_items and max_items > 0:
        records = _stratified_meta_task_sample(records, max_items)
    return records


def _stratified_meta_task_sample(
    records: list[dict[str, Any]],
    max_items: int,
) -> list[dict[str, Any]]:
    if len(records) <= max_items:
        return records
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    def add(row: dict[str, Any]) -> None:
        if len(selected) >= max_items:
            return
        task_id = str(row.get("task_id") or "")
        if task_id and task_id not in selected_ids:
            selected.append(row)
            selected_ids.add(task_id)

    key_fields = (
        "iteration",
        "momentum_anchor",
        "likely_anchor",
        "momentum_pattern",
        "diagnosis_label",
    )
    for field in key_fields:
        seen_values: set[str] = set()
        for row in records:
            value = str(row.get(field) or "").strip()
            if not value or value in {"(none)", "no-actionable-signal"}:
                continue
            if value in seen_values:
                continue
            seen_values.add(value)
            add(row)
            if len(selected) >= max_items:
                return selected

    for row in records:
        add(row)
        if len(selected) >= max_items:
            break
    return selected


def _assessment_comparable(assessment: dict[str, Any] | None) -> bool:
    if not assessment:
        return False
    if assessment.get("is_correct"):
        return True
    return bool(assessment.get("skill_controllable_failure", True))


def build_meta_skill_comparison_pairs(
    *,
    selected_tasks: list[dict[str, Any]],
    previous_assessments: list[dict[str, Any]],
    current_assessments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build hard/soft comparison pairs for patcher meta-skill learning."""
    prev_by_id = {str(a.get("id")): a for a in previous_assessments}
    curr_by_id = {str(a.get("id")): a for a in current_assessments}
    pairs: list[dict[str, Any]] = []
    for task in selected_tasks:
        task_id = str(task.get("task_id"))
        prev = prev_by_id.get(task_id)
        curr = curr_by_id.get(task_id)
        if not _assessment_comparable(prev) or not _assessment_comparable(curr):
            continue
        prev_correct = bool(prev.get("is_correct"))
        curr_correct = bool(curr.get("is_correct"))
        if curr_correct and not prev_correct:
            category = "improved"
        elif prev_correct and not curr_correct:
            category = "regressed"
        elif prev_correct and curr_correct:
            category = "stable_success"
        else:
            category = "persistent_fail"
        prev_soft = float((prev.get("accuracy") or {}).get("accuracy", 0.0))
        curr_soft = float((curr.get("accuracy") or {}).get("accuracy", 0.0))
        pairs.append(
            {
                "task_id": task_id,
                "source_iteration": task.get("iteration"),
                "category": category,
                "prev_correct": prev_correct,
                "curr_correct": curr_correct,
                "prev_soft": round(prev_soft, 4),
                "curr_soft": round(curr_soft, 4),
                "soft_delta": round(curr_soft - prev_soft, 4),
                "diagnosis_label": task.get("diagnosis_label", ""),
                "likely_anchor": task.get("likely_anchor", ""),
                "momentum_pattern": task.get("momentum_pattern", ""),
                "momentum_anchor": task.get("momentum_anchor", ""),
                "prev_failure_reason": str(prev.get("failure_reason") or "")[:240],
                "curr_failure_reason": str(curr.get("failure_reason") or "")[:240],
            }
        )
    return pairs


def write_meta_skill_comparison_artifacts(
    *,
    selected_tasks: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    json_path: Path,
    md_path: Path,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "selected_tasks": selected_tasks,
        "pairs": pairs,
        "counts": {
            "selected": len(selected_tasks),
            "comparable": len(pairs),
            "improved": sum(1 for p in pairs if p["category"] == "improved"),
            "regressed": sum(1 for p in pairs if p["category"] == "regressed"),
            "persistent_fail": sum(1 for p in pairs if p["category"] == "persistent_fail"),
            "stable_success": sum(1 for p in pairs if p["category"] == "stable_success"),
        },
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Patcher Meta Skill Comparison Pairs", ""]
    lines.append("## Counts")
    for key, value in payload["counts"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Pairs")
    if not pairs:
        lines.append("(No comparable pairs after filtering provider/infra noise.)")
    for pair in pairs:
        anchor = (
            pair.get("momentum_anchor")
            or pair.get("likely_anchor")
            or "(none)"
        )
        label = (
            pair.get("momentum_pattern")
            or pair.get("diagnosis_label")
            or "(none)"
        )
        lines.append(
            "- {task_id}: {category} prev={prev_soft:.2f}/{prev_hard} "
            "curr={curr_soft:.2f}/{curr_hard} anchor={anchor} label={label}".format(
                task_id=pair["task_id"],
                category=pair["category"],
                prev_soft=pair["prev_soft"],
                prev_hard="pass" if pair["prev_correct"] else "fail",
                curr_soft=pair["curr_soft"],
                curr_hard="pass" if pair["curr_correct"] else "fail",
                anchor=anchor,
                label=label,
            )
        )
    md_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def validate_patcher_meta_skill(text: str) -> list[str]:
    """Validate model-written patcher-only optimizer memory."""
    issues: list[str] = []
    stripped = (text or "").strip()
    if not stripped:
        return ["empty_output"]
    required_sections = (
        "Patcher Editing Policy",
        "Prior Remedy Outcome Handling",
        "Anchor Outcome Policy",
        "Package Hygiene Policy",
    )
    for section in required_sections:
        if not re.search(rf"^##\s+{re.escape(section)}\s*$", stripped, re.MULTILINE):
            issues.append(f"missing_section:{section}")
    if FORBIDDEN_PATCHER_META_SECTION_RE.search(stripped):
        issues.append("forbidden_optimizer_stage_section")
    if "```" in stripped:
        issues.append("code_block_not_allowed")
    if LEAKAGE_RE.search(stripped):
        issues.append("leakage_pattern")
    if TASK_COORD_RE.search(stripped) or TASK_ID_RE.search(stripped) or COLUMN_ROW_RE.search(stripped):
        issues.append("task_specific_coordinate")
    lower = stripped.lower()
    if "solution.py should" in lower or "executor should" in lower:
        issues.append("target_facing_executor_instruction")
    for line in stripped.splitlines():
        line_lower = line.lower()
        if "failed candidate" not in line_lower or "in place" not in line_lower:
            continue
        if not re.search(r"\b(do not|don't|never|not|instead of|rather than)\b", line_lower):
            issues.append("retry_in_place_policy")
            break
    return issues


def _section_with_legacy_alias(sections: dict[str, str], title: str) -> str:
    source = sections.get(title, "")
    if source:
        return source
    for alias in PATCHER_META_LEGACY_SECTION_ALIASES.get(title, ()):
        source = sections.get(alias, "")
        if source:
            return source
    return ""


def _redact_task_specific_meta_text(text: str) -> str:
    """Remove task-level identifiers while preserving anchor-level policy signal."""
    if not text:
        return ""
    redacted = TASK_ID_RE.sub("<comparison-task>", text)
    redacted = TASK_COORD_RE.sub("<task-specific cell/range>", redacted)
    redacted = re.sub(
        r"\b(?:column|col)\s+\$?[A-Z]{1,3}\b",
        "task-specific column",
        redacted,
        flags=re.IGNORECASE,
    )
    redacted = re.sub(
        r"\brow\s+\d+\b",
        "task-specific row",
        redacted,
        flags=re.IGNORECASE,
    )
    return redacted


def _extract_markdown_sections(markdown: str) -> dict[str, str]:
    matches = list(H2_RE.finditer(markdown or ""))
    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        sections[title] = markdown[start:end].strip()
    return sections


def _clean_patcher_meta_section(section: str) -> str:
    cleaned: list[str] = []
    in_code_block = False
    section = _redact_task_specific_meta_text(section or "")
    section = re.sub(r"\([^)]*<comparison-task>[^)]*\)", "", section, flags=re.DOTALL)
    section = re.sub(
        r"<task-specific cell/range>\s*=\s*(['\"]).*?\1",
        "task-specific cell content",
        section,
    )
    for raw_line in section.splitlines():
        line = raw_line.rstrip()
        if "```" in line:
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        if FORBIDDEN_PATCHER_META_SECTION_RE.match(line):
            continue
        line = _redact_task_specific_meta_text(line)
        if "<comparison-task>" in line or "<task-specific cell/range>" in line:
            continue
        if LEAKAGE_RE.search(line):
            continue
        if TASK_ID_RE.search(line) or TASK_COORD_RE.search(line) or COLUMN_ROW_RE.search(line):
            continue
        if "solution.py should" in line.lower() or "executor should" in line.lower():
            continue
        line_lower = line.lower()
        if (
            "failed candidate" in line_lower
            and "in place" in line_lower
            and not re.search(r"\b(do not|don't|never|not|instead of|rather than)\b", line_lower)
        ):
            continue
        cleaned.append(line)

    text = "\n".join(cleaned).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def distill_patcher_meta_skill_draft(
    draft: str,
    *,
    previous_text: str = "",
) -> tuple[str, list[str]]:
    """Conservatively clean a rejected patcher-meta draft.

    This is intentionally deterministic. It redacts task-specific evidence,
    keeps only patcher-meta sections, and fills missing required sections from
    the previous valid policy. If the draft contains no patcher-policy section,
    the caller should treat it as not recoverable and fall back.
    """
    draft_sections = _extract_markdown_sections(draft)
    previous_sections = _extract_markdown_sections(previous_text)
    has_allowed_draft_section = any(
        _section_with_legacy_alias(draft_sections, title)
        for title in PATCHER_META_ALLOWED_SECTIONS
    )
    if not has_allowed_draft_section:
        return "", ["no_allowed_patcher_policy_section"]

    rewrites = ["redacted_task_specific_evidence"]
    lines = [
        "# Patcher-Only Optimizer Policy Memory",
        "",
        "This file is read by the Patcher only. It stores editing strategy for",
        "maintaining the L1/L2/L3 skill package, not target-facing task rules.",
        "",
    ]
    for title in PATCHER_META_ALLOWED_SECTIONS:
        source = _section_with_legacy_alias(draft_sections, title)
        if not source and title in PATCHER_META_REQUIRED_SECTIONS:
            source = _section_with_legacy_alias(previous_sections, title)
            if source:
                rewrites.append(f"filled_missing_section_from_previous:{title}")
        if not source and title not in PATCHER_META_REQUIRED_SECTIONS:
            continue
        cleaned = _clean_patcher_meta_section(source)
        if not cleaned and title in PATCHER_META_REQUIRED_SECTIONS:
            cleaned = _clean_patcher_meta_section(
                _section_with_legacy_alias(previous_sections, title)
            )
            if cleaned:
                rewrites.append(f"recovered_empty_section_from_previous:{title}")
        if not cleaned and title in PATCHER_META_REQUIRED_SECTIONS:
            cleaned = "- Preserve the previous valid policy; no reliable clean update signal."
            rewrites.append(f"inserted_safe_placeholder:{title}")
        if cleaned:
            lines.extend([f"## {title}", cleaned, ""])
    distilled = "\n".join(lines).strip() + "\n"
    return distilled, rewrites


def _format_meta_comparison_pairs_summary(path: Path) -> str:
    """Summarize comparison pairs without leaking task ids or cell evidence."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return _redact_task_specific_meta_text(path.read_text(encoding="utf-8", errors="replace"))
    pairs = payload.get("pairs") if isinstance(payload, dict) else None
    counts = payload.get("counts") if isinstance(payload, dict) else {}
    if not isinstance(pairs, list):
        return _redact_task_specific_meta_text(json.dumps(payload, ensure_ascii=False, indent=2))

    aggregate: dict[tuple[str, str], dict[str, Any]] = {}
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        anchor = str(
            pair.get("momentum_anchor")
            or pair.get("likely_anchor")
            or "(none)"
        ).strip()
        category = str(pair.get("category") or "unknown").strip()
        key = (anchor or "(none)", category or "unknown")
        bucket = aggregate.setdefault(key, {"count": 0, "soft_delta": 0.0})
        bucket["count"] += 1
        try:
            bucket["soft_delta"] += float(pair.get("soft_delta") or 0.0)
        except Exception:
            pass

    lines = [
        "# Sanitized Patcher Meta Comparison Summary",
        "",
        "Task-level evidence is intentionally omitted here. The full audit remains",
        f"in {path.name}. Use this summary for anchor-level patcher policy only.",
        "",
        "## Counts",
    ]
    if isinstance(counts, dict) and counts:
        for key in ("selected", "comparable", "improved", "regressed", "persistent_fail", "stable_success"):
            if key in counts:
                lines.append(f"- {key}: {counts[key]}")
    else:
        lines.append(f"- comparable: {len(pairs)}")
    lines.extend(["", "## Anchor/Outcome Aggregates"])
    if not aggregate:
        lines.append("- (No comparable anchor-level pairs.)")
    for (anchor, category), bucket in sorted(aggregate.items()):
        count = int(bucket["count"])
        avg_delta = float(bucket["soft_delta"]) / max(1, count)
        safe_anchor = _redact_task_specific_meta_text(anchor)
        safe_category = _redact_task_specific_meta_text(category)
        lines.append(
            f"- anchor={safe_anchor} category={safe_category} "
            f"count={count} avg_soft_delta={avg_delta:.4f}"
        )
    return "\n".join(lines).rstrip() + "\n"


def _compact_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n\n...[truncated middle for meta-skill update]...\n\n"
    keep = max(0, max_chars - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head].rstrip() + marker + text[-tail:].lstrip()


def write_patcher_meta_update_context(
    *,
    output_path: Path,
    sections: list[tuple[str, Path | None]],
    max_chars: int,
) -> Path:
    """Write a bounded context file for patcher meta-skill updates."""
    usable_sections = [(label, path) for label, path in sections if path is not None and path.exists()]
    if not usable_sections:
        text = "# Patcher Meta Skill Update Context\n\n(No input context files available.)\n"
    else:
        per_section_budget = max(800, int(max_chars / max(1, len(usable_sections))))
        lines = [
            "# Patcher Meta Skill Update Context",
            "",
            "This compact file is bounded by --meta-skill-trace-max-chars.",
            "",
        ]
        for label, path in usable_sections:
            if "comparison pairs" in label.lower():
                json_path = path if path.suffix == ".json" else path.with_suffix(".json")
                if json_path.exists():
                    source = _format_meta_comparison_pairs_summary(json_path)
                else:
                    source = _redact_task_specific_meta_text(
                        path.read_text(encoding="utf-8", errors="replace")
                    )
            else:
                source = _redact_task_specific_meta_text(
                    path.read_text(encoding="utf-8", errors="replace")
                )
            compact = _compact_text(source, per_section_budget)
            lines.extend(
                [
                    f"## {label}",
                    f"Source: {path.name}",
                    "",
                    compact.rstrip(),
                    "",
                ]
            )
        text = "\n".join(lines).rstrip() + "\n"
        text = _compact_text(text, max_chars)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return output_path


async def run_meta_skill_update(
    *,
    previous_meta_skill_path: Path,
    output_path: Path,
    iter_dir: Path,
    skills_dir: Path,
    model: str,
    project_root: Path,
    cost_tracker: CostTracker,
    batch_diagnoses_path: Path,
    momentum_memory_path: Optional[Path] = None,
    momentum_overlay_path: Optional[Path] = None,
    package_health_report_path: Optional[Path] = None,
    anchor_outcome_context_path: Optional[Path] = None,
) -> Path:
    """Run a file-tool agent to update optimizer-side meta skill memory."""
    read_file, write_file = _build_file_tools(
        project_root,
        allowed_write_paths={output_path},
    )
    agent = Agent(
        name="MetaSkillWriter",
        instructions=META_SKILL_PROMPT,
        model=_resolve_model(model),
        model_settings=get_model_settings(model),
        tools=[read_file, write_file],
    )

    skill_dir = skills_dir / "xlsx"
    skill_files = [str(skill_dir / "SKILL.md")]
    refs_dir = skill_dir / "references"
    if refs_dir.exists():
        skill_files.extend(str(path) for path in sorted(refs_dir.glob("*.md")))

    query = (
        "Update optimizer-side meta skill memory for future optimizer stages.\n\n"
        f"Previous meta skill: {previous_meta_skill_path}\n"
        f"Current batch diagnoses: {batch_diagnoses_path}\n"
    )
    if momentum_memory_path is not None:
        query += f"Momentum memory: {momentum_memory_path}\n"
    if momentum_overlay_path is not None:
        query += f"Momentum overlay: {momentum_overlay_path}\n"
    if package_health_report_path is not None:
        query += f"Package health report: {package_health_report_path}\n"
    if anchor_outcome_context_path is not None:
        query += f"Anchor outcome context: {anchor_outcome_context_path}\n"
    query += (
        "Current skill files:\n"
        + "\n".join(f"  - {path}" for path in skill_files)
        + "\n"
        f"Write the updated meta skill to: {output_path}\n"
    )

    logger = TrajectoryLogger(iter_dir / "meta_skill.jsonl")
    print("  [meta-skill] updating optimizer policy memory")
    t0 = time.time()
    try:
        result = Runner.run_streamed(agent, query, max_turns=12)
        await _stream_with_optional_guards(
            result,
            logger,
            max_run_items=40,
            max_tool_calls=12,
            timeout=180,
        )
        delta = cost_tracker.update(result)
        cost_tracker.print_step("META_SKILL", delta)
    except asyncio.TimeoutError:
        exc = "meta_skill_timeout_after_180s"
        print(f"  [meta-skill] error: {exc}")
        logger.log_meta("error", {"message": exc})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_meta_skill_path, output_path)
    except Exception as exc:  # noqa: BLE001
        print(f"  [meta-skill] error: {exc}")
        logger.log_meta("error", {"message": str(exc)})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_meta_skill_path, output_path)
    logger.flush()

    if not output_path.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_meta_skill_path, output_path)

    elapsed = round(time.time() - t0, 2)
    print(f"  [meta-skill] Done in {elapsed}s")
    return output_path


async def run_patcher_meta_skill_update(
    *,
    previous_meta_skill_path: Path,
    output_path: Path,
    report_path: Path,
    iter_dir: Path,
    skills_dir: Path,
    model: str,
    project_root: Path,
    cost_tracker: CostTracker,
    comparison_pairs_path: Path,
    comparison_pairs_json_path: Optional[Path] = None,
    compact_update_context_path: Optional[Path] = None,
    batch_diagnoses_path: Optional[Path] = None,
    momentum_memory_path: Optional[Path] = None,
    momentum_overlay_path: Optional[Path] = None,
    package_health_report_path: Optional[Path] = None,
    anchor_outcome_context_path: Optional[Path] = None,
    regression_bank_context_path: Optional[Path] = None,
    candidate_audit_context_path: Optional[Path] = None,
    external_unit_outcome_context_path: Optional[Path] = None,
) -> Path:
    """Run a patcher-only meta-skill update agent."""
    read_file, write_file = _build_file_tools(
        project_root,
        allowed_write_paths={output_path},
    )
    agent = Agent(
        name="PatcherMetaSkillWriter",
        instructions=PATCHER_META_SKILL_PROMPT,
        model=_resolve_model(model),
        model_settings=get_model_settings(model),
        tools=[read_file, write_file],
    )

    skill_dir = skills_dir / "xlsx"
    skill_files = [str(skill_dir / "SKILL.md")]
    refs_dir = skill_dir / "references"
    if refs_dir.exists():
        skill_files.extend(str(path) for path in sorted(refs_dir.glob("*.md")))

    query = (
        "Update patcher-only meta skill memory for future package edits.\n\n"
        f"Previous patcher meta skill: {previous_meta_skill_path}\n"
    )
    if compact_update_context_path is not None:
        query += f"Compact bounded update context: {compact_update_context_path}\n"
    else:
        query += f"Comparison pairs markdown: {comparison_pairs_path}\n"
        if comparison_pairs_json_path is not None:
            query += f"Comparison pairs JSON: {comparison_pairs_json_path}\n"
        if batch_diagnoses_path is not None:
            query += f"Recent batch diagnoses: {batch_diagnoses_path}\n"
        if momentum_memory_path is not None:
            query += f"Momentum memory: {momentum_memory_path}\n"
        if momentum_overlay_path is not None:
            query += f"Momentum overlay: {momentum_overlay_path}\n"
        if package_health_report_path is not None:
            query += f"Package health report: {package_health_report_path}\n"
        if anchor_outcome_context_path is not None:
            query += f"Anchor outcome context: {anchor_outcome_context_path}\n"
        if regression_bank_context_path is not None:
            query += f"Final/heldout regression bank context: {regression_bank_context_path}\n"
        if candidate_audit_context_path is not None:
            query += f"Candidate audit context: {candidate_audit_context_path}\n"
        if external_unit_outcome_context_path is not None:
            query += f"External unit outcome context: {external_unit_outcome_context_path}\n"
    query += (
        "Current skill files:\n"
        + "\n".join(f"  - {path}" for path in skill_files)
        + "\n"
        f"Write the updated patcher-only meta skill to: {output_path}\n"
    )

    logger = TrajectoryLogger(iter_dir / "patcher_meta_skill.jsonl")
    print("  [patcher-meta] updating patcher editing policy memory")
    t0 = time.time()
    status = "success"
    error = ""
    validation_issues: list[str] = []
    distilled_validation_issues: list[str] = []
    distillation_rewrites: list[str] = []
    rejected_path = ""
    distilled_path = ""
    try:
        result = Runner.run_streamed(agent, query, max_turns=20)
        await _stream_with_optional_guards(
            result,
            logger,
            max_run_items=70,
            max_tool_calls=20,
            timeout=300,
        )
        delta = cost_tracker.update(result)
        cost_tracker.print_step("PATCHER_META_SKILL", delta)
    except asyncio.TimeoutError:
        error_msg = "patcher_meta_skill_timeout_after_300s"
        print(f"  [patcher-meta] error: {error_msg}")
        logger.log_meta("error", {"message": error_msg})
        status = "error"
        error = error_msg
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_meta_skill_path, output_path)
    except Exception as exc:  # noqa: BLE001
        print(f"  [patcher-meta] error: {exc}")
        logger.log_meta("error", {"message": str(exc)})
        status = "error"
        error = str(exc)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_meta_skill_path, output_path)
    logger.flush()

    fallback_used = False
    if not output_path.exists():
        status = "missing_output" if status == "success" else status
        fallback_used = True
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_meta_skill_path, output_path)
    elif status == "success":
        validation_issues = validate_patcher_meta_skill(
            output_path.read_text(encoding="utf-8", errors="replace")
        )
        if validation_issues:
            status = "rejected"
            fallback_used = True
            rejected = output_path.with_name(f"{output_path.stem}.rejected.md")
            shutil.copy2(output_path, rejected)
            rejected_path = str(rejected)
            distilled, distillation_rewrites = distill_patcher_meta_skill_draft(
                output_path.read_text(encoding="utf-8", errors="replace"),
                previous_text=previous_meta_skill_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                ),
            )
            if distilled:
                distilled_candidate = output_path.with_name(
                    f"{output_path.stem}.distilled.md"
                )
                distilled_candidate.write_text(distilled, encoding="utf-8")
                distilled_path = str(distilled_candidate)
                distilled_validation_issues = validate_patcher_meta_skill(distilled)
                if not distilled_validation_issues:
                    shutil.copy2(distilled_candidate, output_path)
                    status = "success_after_distillation"
                    fallback_used = False
                else:
                    shutil.copy2(previous_meta_skill_path, output_path)
            else:
                distilled_validation_issues = ["distillation_empty"] + distillation_rewrites
                shutil.copy2(previous_meta_skill_path, output_path)

    elapsed = round(time.time() - t0, 2)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "status": status,
                "fallback_used": fallback_used
                or status not in {"success", "success_after_distillation"},
                "model": model,
                "output_path": str(output_path),
                "previous_meta_skill_path": str(previous_meta_skill_path),
                "comparison_pairs_path": str(comparison_pairs_path),
                "compact_update_context_path": str(compact_update_context_path) if compact_update_context_path else "",
                "rejected_path": rejected_path,
                "distilled_path": distilled_path,
                "validation_issues": validation_issues,
                "distilled_validation_issues": distilled_validation_issues,
                "distillation_rewrites": distillation_rewrites,
                "error": error,
                "elapsed_s": elapsed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"  [patcher-meta] Done in {elapsed}s")
    return output_path

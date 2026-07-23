"""Optional pattern-based evolutionary search for SkillGradOptES.

The module adapts the SkillOptES genetic optimizer shape to SkillGrad's
structured skill-package loop:

1. group the current batch diagnoses by reusable pattern;
2. create one sandboxed candidate package per pattern;
3. score all candidates on the same rollout batch;
4. merge the best survivors when useful;
5. copy only the selected package back into the live skill directory.

It is deliberately optional.  The default training path still runs one
in-place patcher update.
"""

from __future__ import annotations

import difflib
import inspect
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from external_skills.formula_policy import (
    has_explicit_live_formula_signal,
    has_strong_literal_output_signal,
)
from external_skills.outcomes import (
    append_external_unit_outcomes,
    build_external_unit_outcome_records,
    parse_external_knowledge_decision,
)
from external_skills.dynamic_extractor import (
    assess_unit_coverage,
    extract_units_for_target,
    load_combined_knowledge_index,
)
from external_skills.retriever import retrieve_external_knowledge
from pipeline.anchor_outcomes import (
    build_evolution_repair_outcome_records,
    changed_skill_files,
    skill_file_fingerprints,
)
from pipeline.package_health import (
    dedupe_l2_reference_pointers,
    has_fatal_health_issues,
    repair_l3_common_imports,
    write_package_health_report,
)
from pipeline.patcher import run_patch
from pipeline.execution import _write_workspace


EvaluateCandidateFn = Callable[..., Awaitable[list[dict[str, Any]]]]
MAX_FAILED_CANDIDATE_RETRIES_PER_ITER = 2


@dataclass
class EvolutionPatternTarget:
    index: int
    pattern_id: str
    label: str
    task_ids: list[str] = field(default_factory=list)
    contrastive_task_ids: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    preservation_evidence: list[str] = field(default_factory=list)
    anchor: str = "(none yet)"
    recommended_skill_location: str = ""
    kind: str = "failure_repair"
    source: str = "current_batch"
    priority: float = 0.0
    appeared_in: list[int] = field(default_factory=list)
    backlog_reason: str = ""
    eval_task_ids: list[str] = field(default_factory=list)
    preservation_task_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "rank": self.index + 1,
            "pattern_id": self.pattern_id,
            "label": self.label,
            "task_ids": list(self.task_ids),
            "target_task_ids": list(self.task_ids),
            "contrastive_task_ids": list(self.contrastive_task_ids),
            "evidence": list(self.evidence),
            "preservation_evidence": list(self.preservation_evidence),
            "anchor": self.anchor,
            "recommended_skill_location": self.recommended_skill_location,
            "kind": self.kind,
            "source": self.source,
            "priority": round(float(self.priority or 0.0), 6),
            "appeared_in": list(self.appeared_in),
            "backlog_reason": self.backlog_reason,
            "eval_task_ids": list(self.eval_task_ids),
            "preservation_task_ids": list(self.preservation_task_ids),
        }


@dataclass
class EvolutionSkippedTarget:
    task_id: str
    type: str
    pattern_id: str
    label: str
    reason: str
    anchor: str = ""
    recommended_skill_location: str = ""
    skill_controllable: str = ""
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "type": self.type,
            "pattern_id": self.pattern_id,
            "label": self.label,
            "reason": self.reason,
            "anchor": self.anchor,
            "recommended_skill_location": self.recommended_skill_location,
            "skill_controllable": self.skill_controllable,
            "evidence": self.evidence,
        }


def _clean_text(value: Any, *, limit: int = 500) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit]


def _is_placeholder_field(value: Any) -> bool:
    text = str(value or "").strip()
    lower = text.lower()
    if not text:
        return True
    if text.startswith("<") and text.endswith(">"):
        return True
    if "<" in text and ">" in text:
        return True
    if " | " in text:
        return True
    if lower in {"yes | no", "none | l2_pointer | l3_reference | l3_pitfall | meta_only"}:
        return True
    return False


def _slug(value: Any) -> str:
    text = _clean_text(value, limit=160).lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:120] or "unlabeled-pattern"


def _extract_field(block: str, names: tuple[str, ...]) -> str:
    for name in names:
        for match in re.finditer(rf"^\s*{re.escape(name)}\s*:\s*(.+?)\s*$", block, re.I | re.M):
            value = _clean_text(match.group(1), limit=300)
            if _is_placeholder_field(value):
                continue
            return value
    return ""


def _has_field(block: str, names: tuple[str, ...]) -> bool:
    for name in names:
        if re.search(rf"^\s*{re.escape(name)}\s*:", block or "", re.I | re.M):
            return True
    return False


def _trace_paths_for_block(block: str) -> list[Path]:
    paths: list[Path] = []
    for match in re.finditer(r"\btrace:\s*([^\s`]+\.jsonl)", block, flags=re.IGNORECASE):
        raw = match.group(1).strip().strip("`\"'")
        if raw:
            paths.append(Path(raw))
    return paths


def _trace_text_for_block(block: str, *, max_chars: int = 12000) -> str:
    chunks: list[str] = []
    remaining = max_chars
    for path in _trace_paths_for_block(block):
        if remaining <= 0:
            break
        if not path.exists() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not text:
            continue
        chunk = text[:remaining]
        chunks.append(chunk)
        remaining -= len(chunk)
    return "\n".join(chunks)


def _has_explicit_live_formula_evidence(block: str) -> bool:
    """Detect formula-delivery tasks that must not be pushed to literalization."""
    trace_text = _trace_text_for_block(block)
    if not trace_text:
        return False
    return has_explicit_live_formula_signal(trace_text)


def _has_strong_literal_output_evidence(block: str) -> bool:
    """Detect diagnosis evidence that should block live-formula reclassification."""
    evidence_text = "\n".join(
        part
        for part in [
            _extract_field(block, ("WRONG_APPROACH", "wrong_approach")),
            _extract_field(block, ("OBSERVABLE_EVIDENCE", "observable_evidence")),
            _extract_field(block, ("MISSING_REASONING_STEP", "missing_reasoning_step")),
            _extract_field(block, ("CORRECT_GENERAL_APPROACH", "correct_general_approach")),
            _extract_field(block, ("DIAGNOSIS", "diagnosis")),
        ]
        if part
    )
    return has_strong_literal_output_signal(evidence_text)


def _is_formula_literal_target(label: str, block: str) -> bool:
    combined = " ".join(
        [
            _slug(label),
            _slug(_extract_field(block, ("GENERAL_PATTERN", "general_pattern"))),
            _slug(_extract_field(block, ("DIAGNOSIS", "diagnosis"))),
        ]
    )
    return "formula-vs-literal-output" in combined or "unevaluated-formula" in combined


def _maybe_reclassify_live_formula_target(
    row: dict[str, str],
    *,
    label: str,
    anchor: str,
    recommended_location: str,
) -> tuple[str, str, str, str]:
    block = row["block"]
    if row["type"] != "failure":
        return label, anchor, recommended_location, ""
    if not _is_formula_literal_target(label, block):
        return label, anchor, recommended_location, ""
    if _has_strong_literal_output_evidence(block):
        return label, anchor, recommended_location, ""
    if not _has_explicit_live_formula_evidence(block):
        return label, anchor, recommended_location, ""
    evidence = (
        "Reclassified from formula-vs-literal-output because the trace/task wording "
        "explicitly requests live or drag-fill formulas; literalization is outside "
        "this target's scope boundary."
    )
    return "live-formula-delivery", "formula-vs-direct-assignment", "L3_reference", evidence


def _live_formula_reclassified_evidence(block: str) -> str:
    wrong = _extract_field(block, ("WRONG_APPROACH", "wrong_approach"))
    observable = _extract_field(block, ("OBSERVABLE_EVIDENCE", "observable_evidence"))
    details = []
    if wrong:
        details.append(f"ORIGINAL_WRONG_APPROACH: {wrong}")
    if observable:
        details.append(f"OBSERVABLE_EVIDENCE: {observable}")
    details_text = "; ".join(details)
    if details_text:
        details_text = "; " + details_text
    return (
        "LABEL: Live formula delivery; GENERAL_PATTERN: live-formula-delivery; "
        "WRONG_APPROACH: The executor failed to construct robust live formulas for an explicit formula/drag-fill deliverable. "
        "MISSING_REASONING_STEP: It did not classify this as a live-formula task before choosing the write strategy. "
        "CORRECT_GENERAL_APPROACH: Build workbook formulas with stable source ranges, relative row references where dragged down, "
        "header-driven lookup when headers determine the return column, and verify saved formula text in every target cell. "
        "SCOPE_BOUNDARY: Tasks that explicitly ask for formulas, lookup formulas, drag/fill behavior, or editable Excel references. "
        "DO_NOT_GENERALIZE_TO: Final-value tasks where no live formula is requested and saved literals are safer. "
        "RECOMMENDED_SKILL_LOCATION: L3_reference; CONFIDENCE: medium"
        f"{details_text}"
    )


def _normalized_token(value: Any) -> str:
    return re.sub(r"[\s_/-]+", "-", str(value or "").strip().strip("`'\"").lower())


def _is_no_value(value: Any) -> bool:
    return _normalized_token(value) in {"false", "no", "0", "n"}


def _is_none_anchor(value: Any) -> bool:
    raw = str(value or "").strip().strip("`'\"").lower()
    if re.match(r"^\(?\s*(?:none|n/?a)\s*\)?(?:\s*$|\s*[-:|/–—]\s+)", raw):
        return True
    token = _normalized_token(value)
    return token in {
        "",
        "none",
        "(none)",
        "none-yet",
        "(none-yet)",
        "n-a",
        "(n-a)",
        "na",
        "null",
        "meta-only",
        "optimizer-only",
    }


def _is_non_target_location(value: Any) -> bool:
    token = _normalized_token(value)
    return token in {
        "",
        "none",
        "(none)",
        "meta-only",
        "optimizer-only",
        "not-applicable",
        "n-a",
        "na",
        "null",
    }


def _is_optimizer_or_infra_diagnosis(block: str) -> bool:
    """Return true for optimizer/runtime failures that should not patch target skills."""
    lower = (block or "").lower()
    markers = (
        "[diagnosis error]",
        "diagnoser_timeout",
        "diagnosis-error",
        "stream_guard",
        "executor_stream_item_limit",
        "executor_tool_call_limit",
        "provider timeout",
        "provider/runtime",
        "infrastructure-only",
        "infrastructure-level",
        "infrastructure failure",
        "system failure",
        "system/api failure",
        "exec_error_no_output",
        "shell tool",
        "shell execution",
        "tool invocation failure",
        "tool failure",
        "command string character",
        "character-level command",
        "optimizer-side",
        "meta skill",
        "patcher timeout",
        "momentum timeout",
    )
    return any(marker in lower for marker in markers)


def _is_compact_fallback(block: str) -> bool:
    lower = (block or "").lower()
    return "[compact fallback]" in lower or "compact fallback" in lower


def _diagnosis_blocks(markdown: str) -> list[dict[str, str]]:
    matches = list(re.finditer(r"^##\s+Task\s+(.+?)\s*$", markdown or "", re.M))
    rows: list[dict[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
        heading = match.group(1).strip()
        block = markdown[start:end].strip()
        task_id = heading.split("(", 1)[0].strip()
        dtype = "contrastive_success" if "now succeeds" in heading.lower() else "failure"
        rows.append({"task_id": task_id, "type": dtype, "block": block, "heading": heading})
    return rows


def _label_for_block(block: str) -> str:
    return (
        _extract_field(block, ("GENERAL_PATTERN", "general_pattern"))
        or _extract_field(block, ("LABEL", "label"))
        or _clean_text(block.splitlines()[0] if block.splitlines() else "", limit=120)
        or "Unlabeled pattern"
    )


def _diagnosis_evidence_for_block(block: str) -> str:
    """Keep the action-driving diagnosis fields together for pattern candidates."""
    parts: list[str] = []
    for name in (
        "LABEL",
        "GENERAL_PATTERN",
        "WRONG_APPROACH",
        "MISSING_REASONING_STEP",
        "CORRECT_GENERAL_APPROACH",
        "SCOPE_BOUNDARY",
        "DO_NOT_GENERALIZE_TO",
        "RECOMMENDED_SKILL_LOCATION",
        "CONFIDENCE",
    ):
        value = _extract_field(block, (name, name.lower()))
        if value:
            parts.append(f"{name}: {value}")
    if parts:
        return _clean_text("; ".join(parts), limit=1200)
    return _clean_text(block, limit=1200)


def _is_compact_fallback_without_single_pattern(block: str, label: str) -> bool:
    if not _is_compact_fallback(block):
        return False
    if _slug(label) == "compact-fallback":
        return True
    pattern = _extract_field(block, ("GENERAL_PATTERN", "general_pattern"))
    return not pattern or _slug(pattern) == "compact-fallback"


def _skip_target_record(
    row: dict[str, str],
    *,
    reason: str,
    label: str,
    anchor: str = "",
    recommended_skill_location: str = "",
    skill_controllable: str = "",
    evidence: str = "",
) -> EvolutionSkippedTarget:
    return EvolutionSkippedTarget(
        task_id=row.get("task_id", ""),
        type=row.get("type", ""),
        pattern_id=_slug(label),
        label=label,
        reason=reason,
        anchor=anchor,
        recommended_skill_location=recommended_skill_location,
        skill_controllable=skill_controllable,
        evidence=evidence or _clean_text(row.get("block", ""), limit=500),
    )


def _extract_pattern_targets_with_skips(
    diagnoses_markdown: str,
    *,
    max_patterns: int = 0,
) -> tuple[list[EvolutionPatternTarget], list[EvolutionSkippedTarget]]:
    """Group skill-controllable failure diagnoses by reusable pattern label.

    Evolutionary search intentionally creates one candidate per extracted
    pattern.  ``max_patterns`` is accepted for older callers but no longer
    truncates targets; limiting targets made multi-pattern batches silently
    ignore actionable failures and prevented survivor merge from being tested.
    """
    grouped: dict[str, EvolutionPatternTarget] = {}
    ordered_keys: list[str] = []
    skipped: list[EvolutionSkippedTarget] = []

    for row in _diagnosis_blocks(diagnoses_markdown):
        block = row["block"]
        label = _label_for_block(block)
        anchor = _extract_field(block, ("LIKELY_ANCHOR", "ANCHOR", "anchor"))
        recommended_location = _extract_field(
            block,
            (
                "RECOMMENDED_SKILL_LOCATION",
                "recommended_skill_location",
                "recommended-location",
            ),
        )
        (
            label,
            anchor,
            recommended_location,
            reclassification_evidence,
        ) = _maybe_reclassify_live_formula_target(
            row,
            label=label,
            anchor=anchor,
            recommended_location=recommended_location,
        )
        skill_controllable = _extract_field(
            block, ("SKILL_CONTROLLABLE", "skill_controllable", "skill-controllable"),
        ).lower()
        has_recommended_location_field = _has_field(
            block,
            (
                "RECOMMENDED_SKILL_LOCATION",
                "recommended_skill_location",
                "recommended-location",
            ),
        )
        if _is_compact_fallback_without_single_pattern(block, label):
            skipped.append(
                _skip_target_record(
                    row,
                    reason="compact_fallback_without_single_pattern",
                    label=label,
                    anchor=anchor,
                    recommended_skill_location=recommended_location,
                    skill_controllable=skill_controllable,
                )
            )
            continue
        if _is_optimizer_or_infra_diagnosis(block):
            skipped.append(
                _skip_target_record(
                    row,
                    reason="infra_or_optimizer_diagnosis",
                    label=label,
                    anchor=anchor,
                    recommended_skill_location=recommended_location,
                    skill_controllable=skill_controllable,
                )
            )
            continue
        if _is_no_value(skill_controllable):
            skipped.append(
                _skip_target_record(
                    row,
                    reason="non_skill_controllable",
                    label=label,
                    anchor=anchor,
                    recommended_skill_location=recommended_location,
                    skill_controllable=skill_controllable,
                )
            )
            continue
        if (
            row["type"] == "failure"
            and _is_none_anchor(anchor)
            and not recommended_location
            and not has_recommended_location_field
        ):
            recommended_location = "L3_reference"
        compact_target_override = (
            row["type"] == "failure"
            and _is_compact_fallback(block)
            and skill_controllable in {"yes", "true", "1", "y"}
            and not _is_none_anchor(anchor)
            and not _is_optimizer_or_infra_diagnosis(block)
        )
        if (
            row["type"] == "failure"
            and bool(recommended_location)
            and _is_non_target_location(recommended_location)
            and not compact_target_override
        ):
            skipped.append(
                _skip_target_record(
                    row,
                    reason="non_target_skill_location",
                    label=label,
                    anchor=anchor,
                    recommended_skill_location=recommended_location,
                    skill_controllable=skill_controllable,
                )
            )
            continue
        if (
            row["type"] == "failure"
            and _is_none_anchor(anchor)
            and _is_non_target_location(recommended_location)
        ):
            skipped.append(
                _skip_target_record(
                    row,
                    reason="no_actionable_anchor_or_skill_location",
                    label=label,
                    anchor=anchor,
                    recommended_skill_location=recommended_location,
                    skill_controllable=skill_controllable,
                )
            )
            continue
        key = _slug(label)
        if key not in grouped:
            grouped[key] = EvolutionPatternTarget(
                index=len(grouped),
                pattern_id=key,
                label=label,
                anchor=anchor or "(none yet)",
                recommended_skill_location=recommended_location,
            )
            ordered_keys.append(key)
        target = grouped[key]
        if not target.recommended_skill_location and recommended_location:
            target.recommended_skill_location = recommended_location
        if _is_none_anchor(target.anchor) and not _is_none_anchor(anchor):
            target.anchor = anchor
        if row["type"] == "contrastive_success":
            if row["task_id"] and row["task_id"] not in target.contrastive_task_ids:
                target.contrastive_task_ids.append(row["task_id"])
            evidence = _extract_field(block, ("DIAGNOSIS", "diagnosis")) or _clean_text(block, limit=600)
            if evidence and evidence not in target.preservation_evidence:
                target.preservation_evidence.append(evidence)
            continue
        if row["task_id"] and row["task_id"] not in target.task_ids:
            target.task_ids.append(row["task_id"])
        if reclassification_evidence:
            evidence = f"{_live_formula_reclassified_evidence(block)}; {reclassification_evidence}"
        else:
            evidence = _diagnosis_evidence_for_block(block)
        if evidence and evidence not in target.evidence:
            target.evidence.append(evidence)

    targets: list[EvolutionPatternTarget] = []
    for key in ordered_keys:
        target = grouped[key]
        if not target.task_ids:
            skipped.append(
                EvolutionSkippedTarget(
                    task_id=", ".join(target.contrastive_task_ids),
                    type="contrastive_only_target",
                    pattern_id=target.pattern_id,
                    label=target.label,
                    reason="no_failure_task_ids",
                    anchor=target.anchor,
                    recommended_skill_location=target.recommended_skill_location,
                    evidence=(
                        "; ".join(target.preservation_evidence[:2])
                        or "contrastive/preservation signal has no failed task in this batch"
                    ),
                )
            )
            continue
        if target.recommended_skill_location and _is_non_target_location(target.recommended_skill_location):
            skipped.append(
                EvolutionSkippedTarget(
                    task_id=", ".join(target.task_ids),
                    type="failure_target",
                    pattern_id=target.pattern_id,
                    label=target.label,
                    reason="non_target_facing_skill_location",
                    anchor=target.anchor,
                    recommended_skill_location=target.recommended_skill_location,
                    evidence="; ".join(target.evidence[:2]),
                )
            )
            continue
        if _is_none_anchor(target.anchor) and (
            not target.recommended_skill_location
            or _is_non_target_location(target.recommended_skill_location)
        ):
            skipped.append(
                EvolutionSkippedTarget(
                    task_id=", ".join(target.task_ids),
                    type="failure_target",
                    pattern_id=target.pattern_id,
                    label=target.label,
                    reason="no_actionable_anchor_or_skill_location",
                    anchor=target.anchor,
                    recommended_skill_location=target.recommended_skill_location,
                    evidence="; ".join(target.evidence[:2]),
                )
            )
            continue
        targets.append(target)

    for idx, target in enumerate(targets):
        target.index = idx
    return targets, skipped


def extract_pattern_targets(
    diagnoses_markdown: str,
    *,
    max_patterns: int = 0,
) -> list[EvolutionPatternTarget]:
    targets, _skipped = _extract_pattern_targets_with_skips(
        diagnoses_markdown,
        max_patterns=max_patterns,
    )
    return targets


def _target_inventory_context(targets: list[EvolutionPatternTarget]) -> str:
    lines = [
        "# Evolution Pattern Target Inventory",
        "",
        "Each target is one reusable diagnosis pattern. Do not split targets by "
        "file path, task id, or package location.",
    ]
    for target in targets:
        lines.extend(
            [
                "",
                f"## Pattern {target.index + 1}: {target.pattern_id}",
                f"Label: {target.label}",
                f"Anchor: {target.anchor}",
                f"Kind: {target.kind}",
                f"Source: {target.source}",
                f"Priority: {target.priority:.3f}",
                f"Appeared in: {target.appeared_in or '(current)'}",
                f"Backlog reason: {target.backlog_reason or '(none)'}",
                "Failure task IDs: " + (", ".join(target.task_ids) or "(none)"),
                "Contrastive task IDs: "
                + (", ".join(target.contrastive_task_ids) or "(none)"),
                "Target eval task IDs: "
                + (", ".join(target.eval_task_ids) or "(same as current batch target IDs)"),
                "Preservation eval task IDs: "
                + (", ".join(target.preservation_task_ids) or "(none)"),
            ]
        )
        if target.evidence:
            lines.append("Failure evidence:")
            lines.extend(f"- {item}" for item in target.evidence[:6])
        if target.preservation_evidence:
            lines.append("Preserve successful behavior:")
            lines.extend(f"- {item}" for item in target.preservation_evidence[:6])
    return "\n".join(lines).rstrip() + "\n"


def _skipped_targets_context(skipped: list[EvolutionSkippedTarget]) -> str:
    lines = [
        "# Skipped Evolution Pattern Targets",
        "",
        "These diagnosis signals were intentionally not sent to patcher candidate "
        "generation because they are not actionable target-skill edits.",
    ]
    if not skipped:
        lines.extend(["", "(none)"])
        return "\n".join(lines).rstrip() + "\n"
    for item in skipped:
        lines.extend(
            [
                "",
                f"## {item.pattern_id}",
                f"Reason: {item.reason}",
                f"Task IDs: {item.task_id or '(none)'}",
                f"Type: {item.type or '(unknown)'}",
                f"Anchor: {item.anchor or '(none)'}",
                "Recommended skill location: "
                + (item.recommended_skill_location or "(none)"),
                f"Skill controllable: {item.skill_controllable or '(unspecified)'}",
                f"Evidence: {_clean_text(item.evidence, limit=500)}",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


BACKLOG_TARGET_MIN_TOTAL = 3
BACKLOG_TARGET_MAX_ADDED = 3
BACKLOG_EVIDENCE_LIMIT = 6


def _read_jsonl_rows(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except Exception:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _append_jsonl_rows(path: Path | None, rows: list[dict[str, Any]]) -> None:
    if path is None or not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _merge_unique_texts(existing: list[str], incoming: list[str], *, limit: int) -> list[str]:
    seen = {_clean_text(item, limit=1200) for item in existing if _clean_text(item, limit=1200)}
    merged = list(existing)
    for item in incoming:
        text = _clean_text(item, limit=1200)
        if not text or text in seen:
            continue
        seen.add(text)
        merged.append(text)
    return merged[-limit:]


def _merge_unique_values(existing: list[Any], incoming: list[Any], *, limit: int = 50) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for item in list(existing or []) + list(incoming or []):
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        merged.append(text)
    return merged[-limit:]


def _target_priority(target: EvolutionPatternTarget) -> float:
    priority = 0.0
    if target.kind == "failure_repair":
        priority += 6.0
    elif target.kind == "historical_recurrence":
        priority += 5.0
    elif target.kind == "contrastive_success_promotion":
        priority += 4.0
    elif target.kind == "stable_success_promotion":
        priority += 3.0
    elif target.kind == "package_refactor":
        priority += 2.5
    if target.task_ids:
        priority += min(3.0, len(target.task_ids) * 0.75)
    if target.contrastive_task_ids:
        priority += min(2.0, len(target.contrastive_task_ids) * 0.5)
    if target.evidence:
        priority += min(1.5, len(target.evidence) * 0.25)
    if target.preservation_evidence:
        priority += min(1.0, len(target.preservation_evidence) * 0.2)
    if not _is_none_anchor(target.anchor):
        priority += 1.0
    priority += min(2.0, len(target.appeared_in) * 0.25)
    return round(priority, 6)


def _assessment_ids(assessments: list[dict[str, Any]]) -> set[str]:
    return {
        task_id
        for task_id in (_assessment_task_id(item) for item in assessments)
        if task_id
    }


def _is_preservation_or_success_target(target: EvolutionPatternTarget) -> bool:
    return target.kind in {
        "contrastive_success_promotion",
        "stable_success_promotion",
        "package_refactor",
    }


def _target_current_verifiability(
    target: EvolutionPatternTarget,
    current_task_ids: set[str],
) -> tuple[float, str]:
    """Score whether a target can be verified in the current candidate eval.

    Backlog targets are still useful, but they must either carry concrete
    historical task ids for a mini target eval or be explicitly preservation
    oriented. Empty-target backlog edits are what produced the no-signal
    candidates in recent runs.
    """
    target_ids = [task_id for task_id in target.task_ids if task_id]
    current_matches = [task_id for task_id in target_ids if task_id in current_task_ids]
    if current_matches:
        return 4.0, "current_batch_target_eval"
    if target_ids:
        return 1.5, "requires_extra_target_eval"
    if _is_preservation_or_success_target(target) and (
        target.preservation_task_ids or target.contrastive_task_ids
    ):
        return 0.75, "preservation_or_success_target"
    return -6.0, "unverifiable_no_target_task"


def _rerank_targets_by_verifiability(
    targets: list[EvolutionPatternTarget],
    skipped: list[EvolutionSkippedTarget],
    *,
    parent_assessments: list[dict[str, Any]],
) -> tuple[list[EvolutionPatternTarget], list[EvolutionSkippedTarget]]:
    current_task_ids = _assessment_ids(parent_assessments)
    kept: list[EvolutionPatternTarget] = []
    skipped_out = list(skipped)
    for target in targets:
        bonus, reason = _target_current_verifiability(target, current_task_ids)
        if reason == "unverifiable_no_target_task":
            skipped_out.append(
                EvolutionSkippedTarget(
                    task_id=", ".join(target.task_ids or target.contrastive_task_ids),
                    type=target.kind,
                    pattern_id=target.pattern_id,
                    label=target.label,
                    reason="unverifiable_no_target_task",
                    anchor=target.anchor,
                    recommended_skill_location=target.recommended_skill_location,
                    evidence=(
                        "candidate target has no current or historical task id "
                        "that can be evaluated"
                    ),
                )
            )
            continue
        target.priority = round(float(target.priority or _target_priority(target)) + bonus, 6)
        note = f"verifiability={reason}"
        target.backlog_reason = (
            (target.backlog_reason + "; " + note)
            if target.backlog_reason
            else note
        )
        kept.append(target)
    kept.sort(key=lambda item: (float(item.priority or 0.0), -item.index), reverse=True)
    for idx, target in enumerate(kept):
        target.index = idx
    return kept, skipped_out


def _backlog_kind_for_skipped(item: EvolutionSkippedTarget) -> str:
    if "contrastive" in (item.type or ""):
        return "contrastive_success_promotion"
    if item.reason == "no_failure_task_ids":
        return "stable_success_promotion"
    return ""


def _is_backlog_eligible_skipped(item: EvolutionSkippedTarget) -> bool:
    if item.reason != "no_failure_task_ids":
        return False
    if _is_none_anchor(item.anchor):
        return False
    if item.recommended_skill_location and _is_non_target_location(item.recommended_skill_location):
        return False
    if _is_optimizer_or_infra_diagnosis(item.evidence):
        return False
    return bool(_backlog_kind_for_skipped(item))


def _target_from_skipped(item: EvolutionSkippedTarget, *, iteration: int) -> EvolutionPatternTarget:
    kind = _backlog_kind_for_skipped(item) or "stable_success_promotion"
    task_ids = []
    contrastive_task_ids = []
    ids = [part.strip() for part in str(item.task_id or "").split(",") if part.strip()]
    if kind == "contrastive_success_promotion":
        contrastive_task_ids = ids
    elif kind == "historical_recurrence":
        task_ids = ids
    else:
        contrastive_task_ids = ids
    evidence = []
    preservation_evidence = []
    if kind == "historical_recurrence":
        evidence = [item.evidence] if item.evidence else []
    else:
        preservation_evidence = [item.evidence] if item.evidence else []
    target = EvolutionPatternTarget(
        index=0,
        pattern_id=item.pattern_id,
        label=item.label,
        task_ids=task_ids,
        contrastive_task_ids=contrastive_task_ids,
        evidence=evidence,
        preservation_evidence=preservation_evidence,
        anchor=item.anchor or "(none yet)",
        recommended_skill_location=item.recommended_skill_location,
        kind=kind,
        source="current_batch_skipped_signal",
        appeared_in=[iteration] if iteration else [],
        backlog_reason=f"promoted skipped target: {item.reason}",
    )
    if kind in {"contrastive_success_promotion", "stable_success_promotion"}:
        target.preservation_task_ids = _merge_unique_values(
            target.preservation_task_ids,
            ids,
            limit=8,
        )
    target.priority = _target_priority(target)
    return target


def _backlog_state_from_events(path: Path | None) -> dict[str, dict[str, Any]]:
    state: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl_rows(path):
        pattern_id = str(row.get("pattern_id") or "").strip()
        if not pattern_id:
            continue
        current = state.setdefault(
            pattern_id,
            {
                "pattern_id": pattern_id,
                "label": row.get("label") or pattern_id,
                "anchor": row.get("anchor") or "(none yet)",
                "recommended_skill_location": row.get("recommended_skill_location") or "",
                "kind": row.get("kind") or "historical_recurrence",
                "status": "active",
                "appeared_in": [],
                "task_ids": [],
                "contrastive_task_ids": [],
                "preservation_task_ids": [],
                "evidence": [],
                "preservation_evidence": [],
                "priority": 0.0,
                "last_seen_iteration": None,
                "last_attempted_iteration": None,
                "last_outcome": "",
                "outcome_log": [],
                "resolved_task_ids": [],
                "unresolved_task_ids": [],
                "broken_task_ids": [],
            },
        )
        event = str(row.get("event") or "observed")
        if row.get("label"):
            current["label"] = row.get("label")
        if row.get("anchor") and _is_none_anchor(current.get("anchor")):
            current["anchor"] = row.get("anchor")
        elif row.get("anchor") and not _is_none_anchor(row.get("anchor")):
            current["anchor"] = row.get("anchor")
        if row.get("recommended_skill_location"):
            current["recommended_skill_location"] = row.get("recommended_skill_location")
        if row.get("kind"):
            current["kind"] = row.get("kind")
        iteration = row.get("iteration")
        if isinstance(iteration, int):
            current["appeared_in"] = _merge_unique_values(
                current.get("appeared_in") or [],
                [iteration],
                limit=30,
            )
            current["last_seen_iteration"] = iteration
        if event == "observed":
            current["status"] = "active"
        target_eval = row.get("target_eval") if isinstance(row.get("target_eval"), dict) else {}
        row_target_ids = _merge_unique_values(
            row.get("task_ids") or [],
            row.get("target_task_ids") or [],
            limit=80,
        )
        row_target_ids = _merge_unique_values(
            row_target_ids,
            row.get("eval_task_ids") or [],
            limit=80,
        )
        target_eval_ids = _merge_unique_values(
            target_eval.get("task_ids") or [],
            target_eval.get("matched_task_ids") or [],
            limit=80,
        )
        outcome_target_ids = _merge_unique_values(
            row.get("resolved_task_ids") or [],
            row.get("unresolved_task_ids") or [],
            limit=80,
        )
        current["task_ids"] = _merge_unique_values(
            current.get("task_ids") or [],
            _merge_unique_values(
                _merge_unique_values(row_target_ids, target_eval_ids, limit=80),
                outcome_target_ids,
                limit=80,
            ),
            limit=80,
        )
        current["contrastive_task_ids"] = _merge_unique_values(
            current.get("contrastive_task_ids") or [],
            row.get("contrastive_task_ids") or [],
            limit=80,
        )
        current["preservation_task_ids"] = _merge_unique_values(
            current.get("preservation_task_ids") or [],
            _merge_unique_values(
                row.get("preservation_task_ids") or [],
                row.get("broken_task_ids") or [],
                limit=80,
            ),
            limit=80,
        )
        current["evidence"] = _merge_unique_texts(
            current.get("evidence") or [],
            row.get("evidence") or [],
            limit=BACKLOG_EVIDENCE_LIMIT,
        )
        current["preservation_evidence"] = _merge_unique_texts(
            current.get("preservation_evidence") or [],
            row.get("preservation_evidence") or [],
            limit=BACKLOG_EVIDENCE_LIMIT,
        )
        if event in {"candidate_outcome", "selected_for_generation"}:
            current["last_attempted_iteration"] = iteration
        if event == "backlog_precheck_completed":
            current["status"] = "completed"
            current["last_attempted_iteration"] = iteration
            reason = str(row.get("reason") or "parent_precheck_passed")
            hard = row.get("hard")
            soft = row.get("soft")
            current["last_outcome"] = (
                f"iter_{iteration} backlog_precheck_completed reason={reason} "
                f"hard={hard} soft={soft}"
            )
            current["outcome_log"] = (current.get("outcome_log") or [])[-7:] + [
                current["last_outcome"]
            ]
            current["resolved_task_ids"] = _merge_unique_values(
                current.get("resolved_task_ids") or [],
                row.get("resolved_task_ids") or target_eval.get("matched_task_ids") or [],
                limit=80,
            )
        if event == "backlog_precheck_failed":
            current["status"] = "active"
            current["last_attempted_iteration"] = iteration
            hard = row.get("hard")
            soft = row.get("soft")
            current["last_outcome"] = (
                f"iter_{iteration} backlog_precheck_failed hard={hard} soft={soft}"
            )
            current["outcome_log"] = (current.get("outcome_log") or [])[-7:] + [
                current["last_outcome"]
            ]
            current["unresolved_task_ids"] = _merge_unique_values(
                current.get("unresolved_task_ids") or [],
                row.get("unresolved_task_ids") or target_eval.get("matched_task_ids") or [],
                limit=80,
            )
        if event == "backlog_precheck_unavailable":
            current["status"] = "needs_evaluable_failure_task"
            current["last_attempted_iteration"] = iteration
            reason = str(row.get("reason") or "precheck_unavailable")
            current["last_outcome"] = f"iter_{iteration} backlog_precheck_unavailable reason={reason}"
            current["outcome_log"] = (current.get("outcome_log") or [])[-7:] + [
                current["last_outcome"]
            ]
        if event == "candidate_outcome":
            effect = row.get("pattern_effect") if isinstance(row.get("pattern_effect"), dict) else {}
            hard = row.get("hard")
            soft = row.get("soft")
            status = row.get("status") or ""
            selected = bool(row.get("selected"))
            repair_text = ""
            if row.get("score_repair_attempted"):
                repair_text = (
                    f" repair={row.get('score_repair_status') or ''}"
                    f"/applied={bool(row.get('score_repair_applied'))}"
                )
            current["last_outcome"] = (
                f"iter_{iteration} status={status} hard={hard} soft={soft} "
                f"selected={selected} source={row.get('selected_source') or ''} "
                f"pattern_outcome={effect.get('pattern_outcome') or row.get('pattern_outcome') or ''} "
                f"reuse_role={effect.get('reuse_role') or row.get('reuse_role') or ''}"
                f"{repair_text}"
            )
            current["outcome_log"] = (current.get("outcome_log") or [])[-7:] + [
                current["last_outcome"]
            ]
            current["resolved_task_ids"] = _merge_unique_values(
                current.get("resolved_task_ids") or [],
                effect.get("resolved_task_ids") or row.get("resolved_task_ids") or [],
                limit=80,
            )
            current["broken_task_ids"] = _merge_unique_values(
                current.get("broken_task_ids") or [],
                effect.get("broken_task_ids") or row.get("broken_task_ids") or [],
                limit=80,
            )
            current["unresolved_task_ids"] = _merge_unique_values(
                current.get("unresolved_task_ids") or [],
                effect.get("unresolved_task_ids") or row.get("unresolved_task_ids") or [],
                limit=80,
            )
            if selected:
                current["status"] = "solved_or_promoted"
            elif status in {"health_rejected", "materialization_rejected"}:
                current["status"] = "active"
            else:
                current["status"] = "active"
        if row.get("priority") is not None:
            try:
                current["priority"] = max(float(current.get("priority") or 0.0), float(row.get("priority") or 0.0))
            except Exception:
                pass
    return state


def _target_from_backlog_entry(entry: dict[str, Any], *, reason: str) -> EvolutionPatternTarget:
    entry_target_ids = _merge_unique_values(
        entry.get("task_ids") or [],
        entry.get("target_task_ids") or [],
        limit=80,
    )
    task_ids = _merge_unique_values(
        _merge_unique_values(
            entry_target_ids,
            entry.get("resolved_task_ids") or [],
            limit=80,
        ),
        entry.get("unresolved_task_ids") or [],
        limit=80,
    )
    target = EvolutionPatternTarget(
        index=0,
        pattern_id=str(entry.get("pattern_id") or ""),
        label=str(entry.get("label") or entry.get("pattern_id") or "Backlog pattern"),
        task_ids=[str(x) for x in task_ids],
        contrastive_task_ids=[str(x) for x in entry.get("contrastive_task_ids") or []],
        evidence=[str(x) for x in entry.get("evidence") or []],
        preservation_evidence=[str(x) for x in entry.get("preservation_evidence") or []],
        anchor=str(entry.get("anchor") or "(none yet)"),
        recommended_skill_location=str(entry.get("recommended_skill_location") or ""),
        kind=str(entry.get("kind") or "historical_recurrence"),
        source="pattern_backlog",
        priority=float(entry.get("priority") or 0.0),
        appeared_in=[int(x) for x in entry.get("appeared_in") or [] if str(x).isdigit()],
        backlog_reason=reason,
    )
    preservation_ids = [str(x) for x in entry.get("preservation_task_ids") or []]
    preservation_ids = _merge_unique_values(
        preservation_ids,
        [str(x) for x in entry.get("broken_task_ids") or []],
        limit=80,
    )
    if target.kind in {"contrastive_success_promotion", "stable_success_promotion"}:
        preservation_ids = _merge_unique_values(
            preservation_ids,
            target.contrastive_task_ids,
            limit=80,
        )
    target.preservation_task_ids = preservation_ids
    target.priority = max(target.priority, _target_priority(target))
    return target


def _write_pattern_backlog_artifacts(
    *,
    backlog_path: Path | None,
    output_dir: Path,
    state: dict[str, dict[str, Any]],
    selected: list[EvolutionPatternTarget],
) -> None:
    if backlog_path is None:
        return
    active = sorted(
        state.values(),
        key=lambda item: (
            float(item.get("priority") or 0.0),
            int(item.get("last_seen_iteration") or 0),
            str(item.get("pattern_id") or ""),
        ),
        reverse=True,
    )
    _write_workspace(output_dir / "pattern_backlog_active.json", active)
    lines = [
        "# Pattern Backlog",
        "",
        f"Memory path: `{backlog_path}`",
        f"Active patterns: `{len(active)}`",
        "",
        "## Selected for this generation",
    ]
    if not selected:
        lines.append("(none)")
    for target in selected:
        lines.extend(
            [
                "",
                f"### {target.pattern_id}",
                f"- kind: `{target.kind}`",
                f"- anchor: `{target.anchor}`",
                f"- priority: `{target.priority:.3f}`",
                f"- appeared_in: `{target.appeared_in}`",
                f"- reason: {target.backlog_reason or '(none)'}",
            ]
        )
    lines.extend(["", "## Top Active Patterns"])
    for item in active[:20]:
        lines.extend(
            [
                "",
                f"### {item.get('pattern_id')}",
                f"- kind: `{item.get('kind')}`",
                f"- anchor: `{item.get('anchor')}`",
                f"- priority: `{float(item.get('priority') or 0.0):.3f}`",
                f"- appeared_in: `{item.get('appeared_in')}`",
                f"- task_ids: `{item.get('task_ids')}`",
                f"- preservation_task_ids: `{item.get('preservation_task_ids') or []}`",
                f"- contrastive_task_ids: `{item.get('contrastive_task_ids')}`",
                f"- last_outcome: {item.get('last_outcome') or '(none)'}",
                f"- resolved_task_ids: `{item.get('resolved_task_ids') or []}`",
                f"- unresolved_task_ids: `{item.get('unresolved_task_ids') or []}`",
                f"- broken_task_ids: `{item.get('broken_task_ids') or []}`",
            ]
        )
    (output_dir / "pattern_backlog.md").write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )


def _augment_targets_with_pattern_backlog(
    *,
    targets: list[EvolutionPatternTarget],
    skipped_targets: list[EvolutionSkippedTarget],
    iteration: int,
    pattern_backlog_path: Path | None,
    output_dir: Path,
) -> tuple[list[EvolutionPatternTarget], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Persist pattern signals and add a small number of backlog targets.

    The goal is to keep evolutionary search from being limited to the current
    batch's failed tasks.  Current failure targets still lead; backlog only
    fills the generation when too few actionable targets remain.
    """
    if pattern_backlog_path is None:
        return targets, [], {}

    observed: list[dict[str, Any]] = []
    for target in targets:
        target.kind = target.kind or "failure_repair"
        target.source = target.source or "current_batch"
        target.appeared_in = _merge_unique_values(target.appeared_in, [iteration], limit=30)
        target.appeared_in = [int(x) for x in target.appeared_in if str(x).isdigit()]
        target.priority = _target_priority(target)
        observed.append(
            {
                "event": "observed",
                "iteration": iteration,
                **target.to_dict(),
            }
        )
    for item in skipped_targets:
        if not _is_backlog_eligible_skipped(item):
            continue
        target = _target_from_skipped(item, iteration=iteration)
        observed.append(
            {
                "event": "observed",
                "iteration": iteration,
                **target.to_dict(),
                "skip_reason": item.reason,
            }
        )
    _append_jsonl_rows(pattern_backlog_path, observed)

    state = _backlog_state_from_events(pattern_backlog_path)
    existing = {target.pattern_id for target in targets}
    slots = max(0, BACKLOG_TARGET_MIN_TOTAL - len(targets))
    slots = min(slots, BACKLOG_TARGET_MAX_ADDED)
    selected: list[EvolutionPatternTarget] = []
    if slots:
        candidates = []
        for entry in state.values():
            pattern_id = str(entry.get("pattern_id") or "")
            if not pattern_id or pattern_id in existing:
                continue
            if entry.get("status") in {"completed", "needs_evaluable_failure_task"}:
                continue
            if entry.get("status") == "solved_or_promoted":
                # Solved patterns can still come back as recurrence, but do
                # not spend a candidate immediately after a successful patch.
                last_attempt = entry.get("last_attempted_iteration")
                if isinstance(last_attempt, int) and iteration - last_attempt <= 1:
                    continue
            if _is_none_anchor(entry.get("anchor")):
                continue
            if entry.get("recommended_skill_location") and _is_non_target_location(entry.get("recommended_skill_location")):
                continue
            priority = float(entry.get("priority") or 0.0)
            candidates.append((priority, int(entry.get("last_seen_iteration") or 0), pattern_id, entry))
        candidates.sort(reverse=True)
        for _priority, _last_seen, _pattern_id, entry in candidates[:slots]:
            target = _target_from_backlog_entry(
                entry,
                reason=(
                    "selected from cross-step pattern backlog because the "
                    "current batch had limited actionable failure targets"
                ),
            )
            selected.append(target)
            existing.add(target.pattern_id)
    if selected:
        _append_jsonl_rows(
            pattern_backlog_path,
            [
                {
                    "event": "selected_for_generation",
                    "iteration": iteration,
                    **target.to_dict(),
                }
                for target in selected
            ],
        )
        state = _backlog_state_from_events(pattern_backlog_path)
    augmented = list(targets) + selected
    for idx, target in enumerate(augmented):
        target.index = idx
    _write_pattern_backlog_artifacts(
        backlog_path=pattern_backlog_path,
        output_dir=output_dir,
        state=state,
        selected=selected,
    )
    return augmented, [target.to_dict() for target in selected], state


def _append_pattern_backlog_outcomes(
    *,
    pattern_backlog_path: Path | None,
    output_dir: Path,
    iteration: int,
    candidates: list[dict[str, Any]],
    selected_source: str,
) -> None:
    if pattern_backlog_path is None:
        return
    rows: list[dict[str, Any]] = []
    generated_from_backlog: list[EvolutionPatternTarget] = []
    for candidate in candidates:
        target = candidate.get("target") or {}
        effect = candidate.get("pattern_effect") or {}
        pattern_id = str(target.get("pattern_id") or "")
        if not pattern_id:
            continue
        if str(target.get("source") or "") == "pattern_backlog":
            generated_from_backlog.append(
                EvolutionPatternTarget(
                    index=int(target.get("index") or candidate.get("index") or 0),
                    pattern_id=pattern_id,
                    label=str(target.get("label") or pattern_id),
                    task_ids=[str(x) for x in target.get("task_ids") or []],
                    contrastive_task_ids=[
                        str(x) for x in target.get("contrastive_task_ids") or []
                    ],
                    evidence=[str(x) for x in target.get("evidence") or []],
                    preservation_evidence=[
                        str(x) for x in target.get("preservation_evidence") or []
                    ],
                    anchor=str(target.get("anchor") or "(none yet)"),
                    recommended_skill_location=str(
                        target.get("recommended_skill_location") or ""
                    ),
                    kind=str(target.get("kind") or "historical_recurrence"),
                    source="pattern_backlog",
                    priority=float(target.get("priority") or 0.0),
                    appeared_in=[
                        int(x) for x in target.get("appeared_in") or [] if str(x).isdigit()
                    ],
                    backlog_reason=str(target.get("backlog_reason") or ""),
                )
            )
            generated_from_backlog[-1].preservation_task_ids = [
                str(x) for x in target.get("preservation_task_ids") or []
            ]
        rows.append(
            {
                "event": "candidate_outcome",
                "iteration": iteration,
                "pattern_id": pattern_id,
                "label": target.get("label") or pattern_id,
                "anchor": target.get("anchor") or "(none yet)",
                "kind": target.get("kind") or "failure_repair",
                "recommended_skill_location": target.get("recommended_skill_location") or "",
                "task_ids": target.get("task_ids") or [],
                "contrastive_task_ids": target.get("contrastive_task_ids") or [],
                "eval_task_ids": target.get("eval_task_ids") or [],
                "preservation_task_ids": target.get("preservation_task_ids") or [],
                "evidence": target.get("evidence") or [],
                "preservation_evidence": target.get("preservation_evidence") or [],
                "status": candidate.get("status"),
                "hard": candidate.get("hard"),
                "soft": candidate.get("soft"),
                "selected": (
                    selected_source == f"survivor:{candidate.get('index')}"
                    or selected_source == f"fallback_survivor:{candidate.get('index')}"
                    or effect.get("selection_outcome") in {
                        "selected_as_survivor",
                        "merged_as_survivor",
                    }
                    or (
                        selected_source == "merged_survivors"
                        and bool(candidate.get("merge_material_reason"))
                    )
                ),
                "selected_source": selected_source,
                "changed_files": candidate.get("changed_files") or [],
                "survivor_reason": candidate.get("survivor_reason") or "",
                "merge_material_reason": candidate.get("merge_material_reason") or "",
                "target_eval": candidate.get("target_eval") or {},
                "preservation_eval": candidate.get("preservation_eval") or {},
                "pattern_effect": effect,
                "pattern_outcome": effect.get("pattern_outcome") or "",
                "reuse_role": effect.get("reuse_role") or "",
                "selection_outcome": effect.get("selection_outcome") or "",
                "resolved_task_ids": effect.get("resolved_task_ids") or [],
                "unresolved_task_ids": effect.get("unresolved_task_ids") or [],
                "broken_task_ids": effect.get("broken_task_ids") or [],
                "score_repair_attempted": bool(candidate.get("score_repair_attempted")),
                "score_repair_applied": bool(candidate.get("score_repair_applied")),
                "score_repair_status": (candidate.get("score_repair") or {}).get("status") or "",
                "score_repair_parent_floor_met": bool((candidate.get("score_repair") or {}).get("parent_floor_met")),
                "score_repair_changed_files": (candidate.get("score_repair") or {}).get("changed_files") or [],
                "score_repair_health_fatal": ((candidate.get("score_repair") or {}).get("package_health") or {}).get("fatal_count"),
                "score_repair_error": (candidate.get("score_repair") or {}).get("error") or "",
                "health_fatal": (candidate.get("package_health") or {}).get("fatal_count"),
                "priority": float((target.get("priority") or 0.0)),
            }
        )
    _append_jsonl_rows(pattern_backlog_path, rows)
    state = _backlog_state_from_events(pattern_backlog_path)
    _write_pattern_backlog_artifacts(
        backlog_path=pattern_backlog_path,
        output_dir=output_dir,
        state=state,
        selected=generated_from_backlog,
    )


async def _precheck_pattern_backlog_targets(
    *,
    targets: list[EvolutionPatternTarget],
    skipped_targets: list[EvolutionSkippedTarget],
    iteration: int,
    pattern_backlog_path: Path | None,
    output_dir: Path,
    parent_skills_dir: Path,
    parent_assessments: list[dict[str, Any]],
    evaluate_candidate_fn: EvaluateCandidateFn,
) -> tuple[list[EvolutionPatternTarget], list[EvolutionSkippedTarget], list[dict[str, Any]]]:
    """Keep backlog patches tied to a still-failing historical target.

    Backlog is memory, not a mandate to edit.  Before spending a patcher call on
    a historical pattern, re-run the current parent skill on the pattern's
    associated failure tasks.  If the parent now passes, mark the backlog entry
    complete and skip candidate generation.  Success-only backlog entries carry
    preservation evidence but no repair target, so they are also completed here
    instead of becoming broad "improve a success" patches.
    """
    if not pattern_backlog_path:
        return targets, skipped_targets, []

    kept: list[EvolutionPatternTarget] = []
    skipped_out = list(skipped_targets)
    records: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    current_parent_assessments = list(parent_assessments)
    precheck_root = output_dir / "backlog_precheck"

    for target in targets:
        if target.source != "pattern_backlog":
            kept.append(target)
            continue

        task_ids = _target_eval_task_ids(
            target,
            parent_assessments=current_parent_assessments,
        )
        task_ids = _merge_unique_values([], task_ids, limit=4)
        base_record = {
            "iteration": iteration,
            "pattern_id": target.pattern_id,
            "label": target.label,
            "anchor": target.anchor,
            "kind": target.kind,
            "source": target.source,
            "target_task_ids": list(target.task_ids),
            "contrastive_task_ids": list(target.contrastive_task_ids),
            "preservation_task_ids": list(target.preservation_task_ids),
            "eval_task_ids": list(task_ids),
            "backlog_reason": target.backlog_reason,
        }

        if not task_ids:
            reason = "no_failure_target_for_backlog_repair"
            record = {
                **base_record,
                "status": "completed",
                "reason": reason,
                "hard": 1.0 if target.preservation_task_ids else 0.0,
                "soft": 1.0 if target.preservation_task_ids else 0.0,
                "target_eval": {
                    "task_ids": [],
                    "matched_task_ids": [],
                    "parent_hard": 0.0,
                    "parent_soft": 0.0,
                    "hard": 0.0,
                    "soft": 0.0,
                    "n_parent": 0,
                    "n_candidate": 0,
                },
            }
            records.append(record)
            events.append(
                {
                    "event": "backlog_precheck_completed",
                    **base_record,
                    "reason": reason,
                    "hard": record["hard"],
                    "soft": record["soft"],
                    "target_eval": record["target_eval"],
                    "resolved_task_ids": [],
                }
            )
            skipped_out.append(
                EvolutionSkippedTarget(
                    task_id=", ".join(target.contrastive_task_ids or target.preservation_task_ids),
                    type=target.kind,
                    pattern_id=target.pattern_id,
                    label=target.label,
                    reason=reason,
                    anchor=target.anchor,
                    recommended_skill_location=target.recommended_skill_location,
                    evidence=(
                        "pattern backlog entry has preservation/success evidence "
                        "but no failed target task to re-test"
                    ),
                )
            )
            continue

        precheck_assessments = _filter_assessments_by_ids(
            current_parent_assessments,
            task_ids,
        )
        missing_ids = [
            task_id
            for task_id in task_ids
            if task_id not in {_assessment_task_id(item) for item in precheck_assessments}
        ]
        precheck_error = ""
        if missing_ids:
            if _evaluate_fn_accepts_task_ids(evaluate_candidate_fn):
                try:
                    precheck_dir = precheck_root / f"target_{target.index:03d}_{target.pattern_id}"
                    extra_parent = await _call_evaluate_candidate(
                        evaluate_candidate_fn,
                        parent_skills_dir,
                        precheck_dir,
                        620 + int(target.index or 0),
                        task_ids=missing_ids,
                    )
                    _write_workspace(precheck_dir / "assessments.json", extra_parent)
                    current_parent_assessments.extend(extra_parent)
                    precheck_assessments.extend(extra_parent)
                except Exception as exc:  # noqa: BLE001
                    precheck_error = str(exc)
            else:
                precheck_error = "evaluate_candidate_fn does not accept task_ids"

        matched_ids = [_assessment_task_id(item) for item in precheck_assessments]
        if not matched_ids:
            reason = "parent_precheck_unavailable"
            record = {
                **base_record,
                "status": "unavailable",
                "reason": reason,
                "error": precheck_error,
                "hard": 0.0,
                "soft": 0.0,
                "target_eval": {
                    "task_ids": task_ids,
                    "matched_task_ids": [],
                    "parent_hard": 0.0,
                    "parent_soft": 0.0,
                    "hard": 0.0,
                    "soft": 0.0,
                    "n_parent": 0,
                    "n_candidate": 0,
                },
            }
            records.append(record)
            events.append(
                {
                    "event": "backlog_precheck_unavailable",
                    **base_record,
                    "reason": reason,
                    "error": precheck_error,
                    "target_eval": record["target_eval"],
                }
            )
            skipped_out.append(
                EvolutionSkippedTarget(
                    task_id=", ".join(task_ids),
                    type=target.kind,
                    pattern_id=target.pattern_id,
                    label=target.label,
                    reason=reason,
                    anchor=target.anchor,
                    recommended_skill_location=target.recommended_skill_location,
                    evidence=precheck_error or "parent precheck could not evaluate target ids",
                )
            )
            continue

        precheck_eval = _target_eval_record(
            parent_assessments=current_parent_assessments,
            candidate_assessments=current_parent_assessments,
            target=target,
        )
        hard = float(precheck_eval.get("hard") or 0.0)
        soft = float(precheck_eval.get("soft") or 0.0)
        parent_still_fails = hard < 1.0
        if not parent_still_fails:
            reason = "parent_precheck_passed"
            record = {
                **base_record,
                "status": "completed",
                "reason": reason,
                "hard": hard,
                "soft": soft,
                "target_eval": precheck_eval,
            }
            records.append(record)
            events.append(
                {
                    "event": "backlog_precheck_completed",
                    **base_record,
                    "reason": reason,
                    "hard": hard,
                    "soft": soft,
                    "target_eval": precheck_eval,
                    "resolved_task_ids": precheck_eval.get("matched_task_ids") or [],
                }
            )
            skipped_out.append(
                EvolutionSkippedTarget(
                    task_id=", ".join(task_ids),
                    type=target.kind,
                    pattern_id=target.pattern_id,
                    label=target.label,
                    reason=reason,
                    anchor=target.anchor,
                    recommended_skill_location=target.recommended_skill_location,
                    evidence=(
                        "current parent skill already passes the historical "
                        "backlog target; no patch needed"
                    ),
                )
            )
            continue

        target.eval_task_ids = _merge_unique_values(target.eval_task_ids, task_ids, limit=4)
        target.backlog_reason = (
            (target.backlog_reason + "; parent_precheck_failed")
            if target.backlog_reason
            else "parent_precheck_failed"
        )
        record = {
            **base_record,
            "status": "active",
            "reason": "parent_precheck_failed",
            "hard": hard,
            "soft": soft,
            "target_eval": precheck_eval,
        }
        records.append(record)
        events.append(
            {
                "event": "backlog_precheck_failed",
                **base_record,
                "reason": "parent_precheck_failed",
                "hard": hard,
                "soft": soft,
                "target_eval": precheck_eval,
                "unresolved_task_ids": precheck_eval.get("matched_task_ids") or [],
            }
        )
        kept.append(target)

    if records:
        _write_workspace(precheck_root / "summary.json", records)
        lines = ["# Pattern Backlog Parent Precheck", ""]
        for record in records:
            lines.extend(
                [
                    f"## {record.get('pattern_id')}",
                    f"- status: `{record.get('status')}`",
                    f"- reason: `{record.get('reason')}`",
                    f"- hard: `{record.get('hard')}`",
                    f"- soft: `{record.get('soft')}`",
                    f"- eval_task_ids: `{record.get('eval_task_ids')}`",
                    "",
                ]
            )
        (precheck_root / "summary.md").write_text(
            "\n".join(lines).rstrip() + "\n",
            encoding="utf-8",
        )
    if events:
        _append_jsonl_rows(pattern_backlog_path, events)
        state = _backlog_state_from_events(pattern_backlog_path)
        _write_pattern_backlog_artifacts(
            backlog_path=pattern_backlog_path,
            output_dir=output_dir,
            state=state,
            selected=kept,
        )
    for idx, target in enumerate(kept):
        target.index = idx
    return kept, skipped_out, records


def _candidate_context(
    *,
    target: EvolutionPatternTarget,
    inventory_context: str,
    strategy: str,
) -> str:
    return "\n".join(
        [
            "# Evolution Candidate Context",
            "",
            f"Strategy: `{strategy}`",
            f"Target kind: `{target.kind}`",
            f"Target source: `{target.source}`",
            f"Target priority: `{target.priority:.3f}`",
            "",
            "Generate a focused candidate package for exactly this pattern. "
            "Use the shared diagnosis/momentum/anchor-outcome context, but do "
            "not repair unrelated patterns in this candidate.",
            "",
            "Diversity discipline: sibling candidates in this generation target "
            "different patterns. This candidate should make the smallest mature "
            "L1/L2/L3 structural move that can plausibly improve the target "
            "pattern while preserving existing successful behavior.",
            "",
            _target_inventory_context([target]).rstrip(),
            "",
            "## Backlog / recurrence reason",
            target.backlog_reason or "(current-batch failure target)",
            "",
            "## Full target inventory",
            inventory_context.rstrip(),
        ]
    ).rstrip() + "\n"


def _read_text_if_exists(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _truncate_block(text: str, *, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n...[truncated]..."


def _compact_patch_summary(patch_output: str, changed_files: list[str], *, limit: int = 800) -> str:
    lines = []
    for line in (patch_output or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("#", "-", "*")) or any(
            marker in stripped.lower()
            for marker in (
                "changed",
                "updated",
                "created",
                "deleted",
                "external_knowledge_effect",
                "used",
                "ignored",
            )
        ):
            lines.append(stripped)
        if len("\n".join(lines)) > limit:
            break
    if changed_files:
        lines.insert(0, "changed_files=" + ",".join(changed_files[:8]))
    text = "\n".join(lines).strip()
    return _truncate_block(text, limit=limit) if text else ""


def _survivor_changed_file_evidence(
    *,
    parent_skills_dir: Path,
    survivor: dict[str, Any],
    max_chars_per_file: int = 3500,
    base_label: str = "parent",
    candidate_label: str = "survivor",
) -> list[str]:
    survivor_index = int(survivor.get("index", -1))
    survivor_root = Path(str(survivor.get("skill_dir") or "")) / "xlsx"
    parent_root = parent_skills_dir / "xlsx"
    candidate_path_label = "Survivor" if candidate_label == "survivor" else "Candidate"
    diff_heading_base = "Parent" if base_label == "parent" else base_label
    blocks: list[str] = []
    for rel_path in survivor.get("changed_files") or []:
        rel = str(rel_path).strip()
        if not rel:
            continue
        parent_path = parent_root / rel
        survivor_path = survivor_root / rel
        parent_text = _read_text_if_exists(parent_path)
        survivor_text = _read_text_if_exists(survivor_path)
        if not survivor_text and not parent_text:
            blocks.append(
                "\n".join(
                    [
                        f"### `{rel}`",
                        "",
                        "Changed-file evidence unavailable: file missing in both parent and survivor.",
                    ]
                )
            )
            continue
        if not parent_text:
            body = _truncate_block(survivor_text, limit=max_chars_per_file)
            blocks.append(
                "\n".join(
                    [
                        f"### `{rel}`",
                        "",
                        f"Survivor file path: `{survivor_path}`",
                        "",
                        f"New file in {candidate_label} {survivor_index}. Candidate excerpt:",
                        "",
                        "```markdown",
                        body,
                        "```",
                    ]
                )
            )
            continue
        if not survivor_text:
            blocks.append(
                "\n".join(
                    [
                        f"### `{rel}`",
                        "",
                        f"{candidate_path_label} file path: `{survivor_path}`",
                        "",
                        f"File deleted in {candidate_label} {survivor_index}.",
                    ]
                )
            )
            continue
        diff = "\n".join(
            difflib.unified_diff(
                parent_text.splitlines(),
                survivor_text.splitlines(),
                fromfile=f"{base_label}/{rel}",
                tofile=f"{candidate_label}_{survivor_index}/{rel}",
                lineterm="",
                n=3,
            )
        )
        if not diff:
            diff = "(No textual diff despite fingerprint change.)"
        blocks.append(
            "\n".join(
                [
                    f"### `{rel}`",
                    "",
                    f"{candidate_path_label} file path: `{survivor_path}`",
                    "",
                    f"{diff_heading_base}-vs-{candidate_label} diff:",
                    "",
                    "```diff",
                    _truncate_block(diff, limit=max_chars_per_file),
                    "```",
                ]
            )
        )
    return blocks


def _survivor_merge_context(
    survivors: list[dict[str, Any]],
    *,
    parent_skills_dir: Path,
) -> str:
    base_survivor = survivors[0] if survivors else {}
    lines = [
        "# Evolution Survivor Merge Context",
        "",
        "The merge workspace starts from the highest-scoring survivor package, "
        "not from the parent. Treat that package as the preferred behavioral "
        "base, while the best single survivor score is the acceptance floor for "
        "the final merged package.",
        "",
        f"Base survivor: `{base_survivor.get('index', '(none)')}` "
        f"pattern=`{(base_survivor.get('target') or {}).get('pattern_id', '(none)')}` "
        f"hard={base_survivor.get('hard')} soft={base_survivor.get('soft')}",
        "",
        "Merge only the reusable remedies supported by these scored survivors. "
        "If lower-scoring survivor edits conflict with the base survivor, keep "
        "the base survivor unchanged. Preserve package hygiene and do not "
        "introduce a new unsupported pattern.",
        "",
        "Before editing, read the survivor package paths and changed files listed "
        "below. The changed-file diffs are the primary evidence for what each "
        "survivor actually changed; patcher output is secondary audit context.",
        "",
        "Lower-scoring survivors are optional source material. Import only "
        "non-conflicting changed files or narrow mechanisms that improve a "
        "different canonical anchor. Do not append an entire lower-scoring "
        "reference into an existing base reference; rewrite the canonical "
        "reference cleanly or leave the base survivor unchanged.",
    ]
    for survivor in survivors:
        survivor_skill_dir = Path(str(survivor.get("skill_dir") or ""))
        survivor_xlsx_dir = survivor_skill_dir if survivor_skill_dir.name == "xlsx" else survivor_skill_dir / "xlsx"
        evidence_blocks = _survivor_changed_file_evidence(
            parent_skills_dir=parent_skills_dir,
            survivor=survivor,
        )
        lines.extend(
            [
                "",
                f"## Survivor {survivor['index']}: {survivor['target']['pattern_id']}",
                f"Score: hard={survivor.get('hard')} soft={survivor.get('soft')}",
                f"Skill package directory: {survivor_xlsx_dir}",
                f"Changed files: {', '.join(survivor.get('changed_files') or []) or '(none)'}",
                f"Patcher output summary: {_clean_text(survivor.get('patch_output'), limit=500)}",
            ]
        )
        if evidence_blocks:
            lines.extend(["", "### Changed-file evidence", *evidence_blocks])
    return "\n".join(lines).rstrip() + "\n"


def _underperforming_merge_retry_context(
    *,
    merge_record: dict[str, Any],
    survivors: list[dict[str, Any]],
    parent_assessments: list[dict[str, Any]],
    merge_assessments: list[dict[str, Any]],
    parent_hard: float,
    parent_soft: float,
    parent_skills_dir: Path,
    merge_skills_dir: Path,
) -> str:
    best_survivor = survivors[0] if survivors else {}
    best_tuple = (
        float(best_survivor.get("hard") or 0.0),
        float(best_survivor.get("soft") or 0.0),
    )
    effect = _task_delta_summary(
        parent_assessments=parent_assessments,
        candidate_assessments=merge_assessments,
    )
    lines = [
        "# Underperforming Merge Retry Evidence",
        "",
        "This is optimizer-side evidence for retrying a survivor merge through "
        "the normal merge patcher. "
        "Do not copy task ids, score anecdotes, or comparison wording into "
        "target-facing SKILL.md or references/*.md.",
        "Treat all task ids, score deltas, expected/actual wording, concrete "
        "cell/range/column examples, and regressed-task anecdotes below as "
        "private retry evidence only.",
        "",
        "## Score",
        f"- parent hard/soft: `{parent_hard}` / `{parent_soft}`",
        f"- best survivor hard/soft: `{best_tuple[0]}` / `{best_tuple[1]}`",
        f"- merge hard/soft: `{merge_record.get('hard')}` / `{merge_record.get('soft')}`",
        "- decision: merge scored below best survivor, so retry the merge once "
        "from the best survivor package before falling back.",
        "",
        "## Merge Package",
        f"- parent skill package: `{parent_skills_dir / 'xlsx'}`",
        f"- underperforming merged package: `{merge_skills_dir / 'xlsx'}`",
        f"- retry base skill package: `{Path(str(best_survivor.get('skill_dir') or '')) / 'xlsx'}`",
        f"- merge changed files: `{merge_record.get('changed_files') or []}`",
        "",
        "## Observed Task Effect",
        f"- improved_task_ids: `{effect.get('improved_task_ids') or []}`",
        f"- regressed_task_ids: `{effect.get('regressed_task_ids') or []}`",
        f"- stable_success_task_ids: `{effect.get('stable_success_task_ids') or []}`",
        f"- stable_fail_task_ids: `{effect.get('stable_fail_task_ids') or []}`",
        "",
        "## Retry Contract",
        "- Treat the underperforming merge as weak prior outcome history.",
        "- The retry package must start from the best survivor package, not from "
        "the underperforming merged package.",
        "- Re-run the normal merge logic using only non-conflicting survivor "
        "remedies supported by changed-file evidence.",
        "- Preserve the best survivor behavior; import lower-scoring survivor "
        "remedies only when they have a distinct, target-supported mechanism.",
        "- Do not add new pattern mechanisms that were not present in the scored survivors.",
        "- Use the changed-file evidence below as the authority for what may be "
        "merged. If the unsafe remedy cannot be isolated from those changed "
        "files, leave the retry package unchanged and let selection fall back.",
        "- Never move the optimizer-side diagnosis wording into the package. "
        "Rewrite any necessary text with generic mechanism names only.",
        "- Do not run another evolution search; this is one normal merge retry pass.",
        "- The retry package is acceptable only if it scores at least as well as the best survivor.",
        "",
        "## Scored Survivor Remedies",
    ]
    for survivor in survivors:
        lines.extend(
            [
                "",
                f"### Survivor {survivor.get('index')}",
                f"- pattern: `{(survivor.get('target') or {}).get('pattern_id', '')}`",
                f"- anchor: `{(survivor.get('target') or {}).get('anchor', '')}`",
                f"- score: hard={survivor.get('hard')} soft={survivor.get('soft')}",
                f"- skill package: `{Path(str(survivor.get('skill_dir') or '')) / 'xlsx'}`",
                f"- changed files: `{survivor.get('changed_files') or []}`",
                f"- merge material reason: `{survivor.get('merge_material_reason') or ''}`",
            ]
        )
        evidence_blocks = _survivor_changed_file_evidence(
            parent_skills_dir=parent_skills_dir,
            survivor=survivor,
        )
        if evidence_blocks:
            lines.extend(["", "### Survivor changed-file evidence", *evidence_blocks])
    return "\n".join(lines).rstrip() + "\n"


async def _retry_underperforming_merge(
    *,
    batch_diagnoses_path: Path,
    merge_record: dict[str, Any],
    survivors: list[dict[str, Any]],
    parent_assessments: list[dict[str, Any]],
    parent_hard: float,
    parent_soft: float,
    parent_fatal: int,
    parent_skills_dir: Path,
    merge_skills_dir: Path,
    merge_dir: Path,
    evaluate_candidate_fn: EvaluateCandidateFn,
    model: str,
    project_root: Path,
    cost_tracker: Any,
    overlay_path: Path | None,
    momentum_memory_path: Path | None,
    meta_skill_path: Path | None,
    package_health_report_path: Path | None,
    anchor_outcome_context_path: Path | None,
    regression_bank_context_path: Path | None,
    external_knowledge_context_path: Path | None,
) -> dict[str, Any]:
    """Retry an underperforming merge using the normal diagnoser + merge patcher."""
    repair_dir = merge_dir / "underperforming_merge_retry"
    repair_dir.mkdir(parents=True, exist_ok=True)
    original_merge_skill_dir = repair_dir / "original_underperforming_merge_skills"
    if original_merge_skill_dir.exists():
        shutil.rmtree(original_merge_skill_dir)
    if (merge_skills_dir / "xlsx").exists():
        shutil.copytree(merge_skills_dir / "xlsx", original_merge_skill_dir / "xlsx")
    base_survivor = survivors[0] if survivors else {}
    base_survivor_skill_dir = Path(str(base_survivor.get("skill_dir") or parent_skills_dir))
    retry_skills_dir = repair_dir / "candidate" / "skills"
    if retry_skills_dir.parent.exists():
        shutil.rmtree(retry_skills_dir.parent)
    retry_skills_dir.parent.mkdir(parents=True, exist_ok=True)
    _copy_skill_root(base_survivor_skill_dir, retry_skills_dir)
    merge_assessments = _read_assessments(merge_record.get("eval_assessments_path"))
    failure_context_path = repair_dir / "underperforming_merge_context.md"
    failure_context = _underperforming_merge_retry_context(
        merge_record=merge_record,
        survivors=survivors,
        parent_assessments=parent_assessments,
        merge_assessments=merge_assessments,
        parent_hard=parent_hard,
        parent_soft=parent_soft,
        parent_skills_dir=parent_skills_dir,
        merge_skills_dir=merge_skills_dir,
    )
    failure_context_path.write_text(
        failure_context,
        encoding="utf-8",
    )
    merge_prior_outcome = {
        "event": "anchor_outcome",
        "outcome_role": "remedy_attempt",
        "source": "underperforming_merge_precheck",
        "patcher_use_policy": "weak_history_only",
        "pattern_id": "merge_survivor_patterns",
        "anchor": "merge_survivor_patterns",
        "attempted_remedy": _compact_patch_summary(
            str(merge_record.get("patch_output") or ""),
            list(merge_record.get("changed_files") or []),
        ),
        "target_effect": "not_evaluated",
        "full_effect": (
            "preserved_or_improved"
            if _score_at_least(
                _record_score_tuple(merge_record, default=0.0),
                (float(parent_hard or 0.0), float(parent_soft or 0.0)),
            )
            else "regressed"
        ),
        "preservation_effect": "not_evaluated",
        "guard_regression_task_ids": list(
            _task_delta_summary(
                parent_assessments=parent_assessments,
                candidate_assessments=merge_assessments,
            ).get("regressed_task_ids")
            or []
        ),
        "do_not_repeat": "do not repeat the underperforming merge shape; preserve the best survivor as the behavioral floor",
        "useful_fragment": "reuse only scored survivor remedies that are present in changed-file evidence and do not conflict with the base survivor",
        "next_patch_hint": "Use normal merge_survivor_patterns rules; this record is weak history only.",
        "context_path": str(failure_context_path),
    }
    _write_workspace(
        repair_dir / "prior_remedy_outcome.json",
        merge_prior_outcome,
    )
    (repair_dir / "prior_remedy_outcome.md").write_text(
        _format_prior_remedy_outcome(merge_prior_outcome),
        encoding="utf-8",
    )
    repair_context_path = repair_dir / "merge_retry_context.md"
    repair_context_path.write_text(
        _underperforming_merge_retry_context(
            merge_record=merge_record,
            survivors=survivors,
            parent_assessments=parent_assessments,
            merge_assessments=merge_assessments,
            parent_hard=parent_hard,
            parent_soft=parent_soft,
            parent_skills_dir=parent_skills_dir,
            merge_skills_dir=merge_skills_dir,
        )
        + "\n\n"
        + _format_prior_remedy_outcome(merge_prior_outcome)
        + "\n\n## Retry Instruction\n"
        + "Use the normal `merge_survivor_patterns` strategy from the best survivor package. "
        + "Treat the underperforming merged package outcome as weak history only.\n",
        encoding="utf-8",
    )
    fingerprints_before = skill_file_fingerprints(retry_skills_dir / "xlsx")
    repair_output = await run_patch(
        batch_diagnoses_path,
        retry_skills_dir,
        model,
        project_root,
        cost_tracker,
        repair_dir,
        overlay_path=_existing_path(overlay_path),
        momentum_memory_path=_existing_path(momentum_memory_path),
        meta_skill_path=_existing_path(meta_skill_path),
        package_health_report_path=_existing_path(package_health_report_path),
        anchor_outcome_context_path=_existing_path(anchor_outcome_context_path),
        regression_bank_context_path=_existing_path(regression_bank_context_path),
        external_knowledge_context_path=_existing_path(external_knowledge_context_path),
        evolution_context_path=repair_context_path,
        candidate_strategy="merge_survivor_patterns",
    )
    sidecar_cleanup = _remove_optimizer_sidecar_files(
        retry_skills_dir,
        repair_dir / "optimizer_sidecar_cleanup.json",
    )
    if sidecar_cleanup.get("removed_files"):
        repair_output = (
            repair_output.rstrip()
            + "\n\n[OPTIMIZER SIDECAR CLEANUP] "
            + ", ".join(sidecar_cleanup.get("removed_files") or [])
        )
    dedupe_report = dedupe_l2_reference_pointers(
        retry_skills_dir / "xlsx",
        repair_dir / "l2_pointer_dedupe.json",
    )
    if dedupe_report.get("changed"):
        repair_output = repair_output.rstrip() + "\n\n[L2 POINTER DEDUPE] SKILL.md"
    import_repair = repair_l3_common_imports(
        retry_skills_dir / "xlsx",
        repair_dir / "l3_common_import_repair.json",
    )
    if import_repair.get("changed"):
        repair_output = (
            repair_output.rstrip()
            + "\n\n[L3 COMMON IMPORT REPAIR] "
            + ", ".join(import_repair.get("changed_files") or [])
        )
    fingerprints_after = skill_file_fingerprints(retry_skills_dir / "xlsx")
    changed = changed_skill_files(fingerprints_before, fingerprints_after)
    health_path = repair_dir / "package_health.json"
    health = write_package_health_report(retry_skills_dir / "xlsx", health_path)
    health, deterministic_health_output, deterministic_health_applied = (
        _apply_deterministic_package_health_repair(
            skill_root=retry_skills_dir,
            work_dir=repair_dir,
            health=health,
            health_path=health_path,
            parent_fatal=parent_fatal,
            patcher_changed_files=changed,
            target=_package_health_repair_target("merge_survivor_patterns"),
            include_target_reference=False,
            marker="DETERMINISTIC HEALTH REPAIR",
        )
    )
    if deterministic_health_output:
        repair_output = repair_output.rstrip() + "\n\n" + deterministic_health_output
        fingerprints_after = skill_file_fingerprints(retry_skills_dir / "xlsx")
        changed = changed_skill_files(fingerprints_before, fingerprints_after)
    best_tuple = (
        float(base_survivor.get("hard") or parent_hard),
        float(base_survivor.get("soft") or parent_soft),
    )
    try:
        base_survivor_index = int(base_survivor.get("index", -1))
    except Exception:
        base_survivor_index = -1
    record: dict[str, Any] = {
        "strategy": "merge_survivor_patterns_retry",
        "patcher_strategy": "merge_survivor_patterns",
        "uses_original_patcher": True,
        "skill_dir": str(retry_skills_dir),
        "original_merge_skill_dir": str(original_merge_skill_dir),
        "base_survivor_index": base_survivor_index,
        "base_survivor_skill_dir": str(base_survivor_skill_dir),
        "context_path": str(repair_context_path),
        "prior_remedy_outcome": merge_prior_outcome,
        "patch_output": repair_output,
        "changed_files": changed,
        "package_health": {
            "path": str(health_path),
            "fatal_count": health.get("fatal_count", 0),
            "warning_count": health.get("warning_count", 0),
        },
        "deterministic_health_repair_applied": deterministic_health_applied,
        "parent_hard": parent_hard,
        "parent_soft": parent_soft,
        "best_survivor_hard": best_tuple[0],
        "best_survivor_soft": best_tuple[1],
        "original_merge_hard": merge_record.get("hard"),
        "original_merge_soft": merge_record.get("soft"),
        "status": "created",
        "hard": None,
        "soft": None,
        "accepted": False,
        "eval_assessments_path": str(repair_dir / "eval" / "assessments.json"),
        "error": "",
    }
    if has_fatal_health_issues(health.get("issues", [])) and int(health.get("fatal_count", 0) or 0) > parent_fatal:
        record["status"] = "health_rejected"
        record["error"] = "merge retry introduces new fatal package health issues"
    elif _patch_failed(repair_output) or not changed:
        record["status"] = "no_change"
        record["error"] = "merge retry produced no package file changes"
    else:
        try:
            assessments = await _call_evaluate_candidate(
                evaluate_candidate_fn,
                retry_skills_dir,
                repair_dir / "eval",
                92,
            )
            hard, soft = _score_assessments(assessments)
            record["hard"] = hard
            record["soft"] = soft
            record["status"] = "scored"
            record["accepted"] = _score_at_least((hard, soft), best_tuple)
            record["parent_floor_met"] = _score_at_least((hard, soft), (parent_hard, parent_soft))
            record["best_survivor_floor_met"] = record["accepted"]
            record["task_effect"] = _task_delta_summary(
                parent_assessments=parent_assessments,
                candidate_assessments=assessments,
            )
            _write_workspace(repair_dir / "eval" / "assessments.json", assessments)
        except Exception as exc:  # noqa: BLE001
            record["status"] = "eval_error"
            record["error"] = str(exc)
    _write_workspace(repair_dir / "summary.json", record)
    return record


def _underperforming_candidate_repair_context(
    *,
    candidate: dict[str, Any],
    parent_assessments: list[dict[str, Any]],
    candidate_assessments: list[dict[str, Any]],
    parent_hard: float,
    parent_soft: float,
    parent_skills_dir: Path,
    candidate_skills_dir: Path,
) -> str:
    target = candidate.get("target") or {}
    target_eval = candidate.get("target_eval") or {}
    preservation_eval = candidate.get("preservation_eval") or {}
    full_effect = _task_delta_summary(
        parent_assessments=parent_assessments,
        candidate_assessments=candidate_assessments,
    )
    lines = [
        "# Underperforming Candidate Outcome",
        "",
        "This is optimizer-side outcome context for failed-candidate retry "
        "regeneration. Do not copy task ids, score "
        "anecdotes, or comparison wording into target-facing SKILL.md or "
        "references/*.md.",
        "Treat all task ids, score deltas, expected/actual wording, concrete "
        "cell/range/column examples, and regressed-task anecdotes below as "
        "private optimizer history only.",
        "",
        "## Candidate",
        f"- candidate_index: `{candidate.get('index')}`",
        f"- pattern_id: `{target.get('pattern_id') or ''}`",
        f"- anchor: `{target.get('anchor') or ''}`",
        f"- kind: `{target.get('kind') or ''}`",
        f"- skill package: `{candidate_skills_dir / 'xlsx'}`",
        f"- parent skill package: `{parent_skills_dir / 'xlsx'}`",
        f"- changed files: `{candidate.get('changed_files') or []}`",
        "",
        "## Score",
        f"- parent hard/soft: `{parent_hard}` / `{parent_soft}`",
        f"- candidate hard/soft: `{candidate.get('hard')}` / `{candidate.get('soft')}`",
        "- decision: candidate did not meet the parent floor, or it carried a "
        "preservation regression. Regenerate from the parent package before "
        "deciding whether the remedy can become survivor evidence or only "
        "target-local regression history.",
        "",
        "## Target Effect",
        f"- target task ids: `{target_eval.get('task_ids') or []}`",
        f"- matched target ids: `{target_eval.get('matched_task_ids') or []}`",
        f"- target parent hard/soft: `{target_eval.get('parent_hard')}` / `{target_eval.get('parent_soft')}`",
        f"- target candidate hard/soft: `{target_eval.get('hard')}` / `{target_eval.get('soft')}`",
        "",
        "## Preservation Effect",
        f"- preservation task ids: `{preservation_eval.get('task_ids') or []}`",
        f"- preservation parent hard/soft: `{preservation_eval.get('parent_hard')}` / `{preservation_eval.get('parent_soft')}`",
        f"- preservation candidate hard/soft: `{preservation_eval.get('hard')}` / `{preservation_eval.get('soft')}`",
        "",
        "## Full Batch Effect",
        f"- improved_task_ids: `{full_effect.get('improved_task_ids') or []}`",
        f"- regressed_task_ids: `{full_effect.get('regressed_task_ids') or []}`",
        f"- stable_success_task_ids: `{full_effect.get('stable_success_task_ids') or []}`",
        f"- stable_fail_task_ids: `{full_effect.get('stable_fail_task_ids') or []}`",
        "",
        "## Retry Regeneration Contract",
        "- Use the original SkillGrad-style batch diagnoses as the primary "
        "diagnostic signal.",
        "- Start any retry from the parent package, not from this failed "
        "candidate package.",
        "- Treat the failed candidate only as weak prior remedy history.",
        "- Preserve a target-supported remedy shape only when current target "
        "evidence still supports it.",
        "- Avoid repeating parts that caused full-batch or preservation "
        "regression.",
        "- Do not add a new pattern mechanism outside this candidate's pattern "
        "and anchor.",
        "- Do not create new references or new L2 workflow/Common Pitfalls text "
        "unless the normal pattern-candidate evidence requires it.",
        "- Use the changed-file evidence below as the authority for what may be "
        "edited. If the useful target remedy cannot be isolated from those "
        "changed files, leave the retry unchanged and record this as weak prior "
        "outcome history.",
        "- Never move diagnosis wording into the package. Rewrite any necessary "
        "text with generic mechanism names only; no exact column letters, "
        "cell/range literals, expected/got language, task ids, or score terms.",
        "- Do not broaden L2 workflow rules to compensate for a fragile "
        "candidate; prefer a sharper L3 trigger, verification, or fallback.",
        "- The retry candidate may become a survivor only if it scores at least "
        "as well as the parent. If it still falls below parent but solves its "
        "target pattern, it should remain target-local regression history. If "
        "it does not improve the matched target pattern, it should remain "
        "reject/no-use history.",
    ]
    evidence_blocks = _survivor_changed_file_evidence(
        parent_skills_dir=parent_skills_dir,
        survivor=candidate,
    )
    if evidence_blocks:
        lines.extend(["", "## Candidate Changed-File Evidence", *evidence_blocks])
    return "\n".join(lines).rstrip() + "\n"


def _failed_candidate_retry_context(
    *,
    candidate: dict[str, Any],
    parent_assessments: list[dict[str, Any]],
    candidate_assessments: list[dict[str, Any]],
    parent_hard: float,
    parent_soft: float,
    parent_skills_dir: Path,
    candidate_skills_dir: Path,
) -> str:
    base = _underperforming_candidate_repair_context(
        candidate=candidate,
        parent_assessments=parent_assessments,
        candidate_assessments=candidate_assessments,
        parent_hard=parent_hard,
        parent_soft=parent_soft,
        parent_skills_dir=parent_skills_dir,
        candidate_skills_dir=candidate_skills_dir,
    )
    return (
        base
        + "\n\n## Prior Remedy Outcome Use Policy\n"
        "- This is weak optimizer-side history, not a patch instruction.\n"
        "- The retry candidate must start from the parent package, not from the failed candidate package.\n"
        "- Use this history only to avoid repeating a failed edit shape or known guard regression.\n"
        "- Current batch diagnoses, momentum, target evidence, external knowledge, and preservation context dominate.\n"
    )


def _effect_label_for_delta(
    *,
    parent_value: float | None,
    candidate_value: float | None,
    improved_label: str = "improved",
    unchanged_label: str = "unchanged",
    worsened_label: str = "worsened",
    missing_label: str = "not_evaluated",
) -> str:
    if parent_value is None or candidate_value is None:
        return missing_label
    if candidate_value > parent_value:
        return improved_label
    if candidate_value < parent_value:
        return worsened_label
    return unchanged_label


def _prior_remedy_outcome_for_failed_candidate(
    *,
    candidate: dict[str, Any],
    target: EvolutionPatternTarget,
    parent_assessments: list[dict[str, Any]],
    candidate_assessments: list[dict[str, Any]],
    parent_hard: float,
    parent_soft: float,
    failure_context_path: Path,
) -> dict[str, Any]:
    """Summarize a failed candidate as weak history, without an extra diagnoser."""
    target_eval = candidate.get("target_eval") or {}
    preservation_eval = candidate.get("preservation_eval") or {}
    full_effect = _task_delta_summary(
        parent_assessments=parent_assessments,
        candidate_assessments=candidate_assessments,
    )
    target_parent_soft = target_eval.get("parent_soft")
    target_soft = target_eval.get("soft")
    preservation_parent_soft = preservation_eval.get("parent_soft")
    preservation_soft = preservation_eval.get("soft")
    attempted_remedy = _compact_patch_summary(
        str(candidate.get("patch_output") or ""),
        list(candidate.get("changed_files") or []),
    )
    if not attempted_remedy:
        attempted_remedy = f"candidate changed files: {candidate.get('changed_files') or []}"
    regressed_ids = list(full_effect.get("regressed_task_ids") or [])
    preservation_regressed = _target_eval_regressed(preservation_eval)
    target_improved = _target_eval_improved(target_eval)
    full_tuple = _record_score_tuple(candidate, default=0.0)
    parent_tuple = (float(parent_hard or 0.0), float(parent_soft or 0.0))
    if _score_at_least(full_tuple, parent_tuple):
        full_effect_label = "preserved_or_improved"
    elif regressed_ids:
        full_effect_label = "regressed"
    else:
        full_effect_label = "worsened"
    do_not_repeat_parts: list[str] = []
    if not target_eval.get("matched_task_ids"):
        do_not_repeat_parts.append("unverifiable edit without matched target evidence")
    if preservation_regressed or regressed_ids:
        do_not_repeat_parts.append("edit shape that regressed preservation or neighboring guard tasks")
    if not target_improved:
        do_not_repeat_parts.append("same wording or structure when target evidence did not improve")
    useful_fragment = (
        "target-supported fragment may be reused only if current diagnosis and preservation evidence still support it"
        if target_improved
        else ""
    )
    return {
        "event": "anchor_outcome",
        "outcome_role": "remedy_attempt",
        "source": "failed_candidate_retry_precheck",
        "patcher_use_policy": "weak_history_only",
        "pattern_id": target.pattern_id,
        "anchor": target.anchor,
        "candidate_index": int(candidate.get("index", 0) or 0),
        "source_candidate_index": int(candidate.get("index", 0) or 0),
        "attempted_remedy": attempted_remedy,
        "attempted_changed_files": list(candidate.get("changed_files") or []),
        "target_effect": _effect_label_for_delta(
            parent_value=float(target_parent_soft) if target_parent_soft is not None else None,
            candidate_value=float(target_soft) if target_soft is not None else None,
            missing_label="unverifiable",
        ),
        "target_improved": target_improved,
        "full_effect": full_effect_label,
        "preservation_effect": (
            "regressed"
            if preservation_regressed
            else _effect_label_for_delta(
                parent_value=(
                    float(preservation_parent_soft)
                    if preservation_parent_soft is not None
                    else None
                ),
                candidate_value=(
                    float(preservation_soft)
                    if preservation_soft is not None
                    else None
                ),
                improved_label="preserved_or_improved",
                unchanged_label="preserved",
                worsened_label="regressed",
                missing_label="not_evaluated",
            )
        ),
        "guard_regression_task_ids": regressed_ids,
        "do_not_repeat": "; ".join(do_not_repeat_parts) or "no specific failed edit shape identified",
        "useful_fragment": useful_fragment,
        "next_patch_hint": (
            "Use the original SkillGrad-style batch diagnoses and current pattern evidence; "
            "treat this record only as weak history."
        ),
        "context_path": str(failure_context_path),
    }


def _format_prior_remedy_outcome(outcome: dict[str, Any]) -> str:
    lines = [
        "## Prior Remedy Outcome",
        "",
        "This is weak optimizer-side history, not a patch instruction. Use it only",
        "to avoid repeating a failed remedy shape or known guard regression. Current",
        "batch diagnoses, momentum, target evidence, external knowledge, and",
        "preservation context override it.",
        "",
        f"- outcome_role: `{outcome.get('outcome_role')}`",
        f"- patcher_use_policy: `{outcome.get('patcher_use_policy')}`",
        f"- pattern_id: `{outcome.get('pattern_id')}`",
        f"- anchor: `{outcome.get('anchor')}`",
        f"- source_candidate_index: `{outcome.get('source_candidate_index')}`",
        f"- target_effect: `{outcome.get('target_effect')}`",
        f"- full_effect: `{outcome.get('full_effect')}`",
        f"- preservation_effect: `{outcome.get('preservation_effect')}`",
        f"- guard_regression_task_ids: `{outcome.get('guard_regression_task_ids') or []}`",
        f"- attempted_changed_files: `{outcome.get('attempted_changed_files') or []}`",
        f"- attempted_remedy: {outcome.get('attempted_remedy') or '(none)'}",
        f"- do_not_repeat: {outcome.get('do_not_repeat') or '(none)'}",
        f"- useful_fragment: {outcome.get('useful_fragment') or '(none)'}",
        f"- next_patch_hint: {outcome.get('next_patch_hint') or '(none)'}",
    ]
    return "\n".join(lines).rstrip() + "\n"


def _batch_diagnoses_excerpt_for_retry(
    batch_diagnoses_path: Path,
    target: EvolutionPatternTarget,
    *,
    max_chars: int = 8000,
) -> str:
    """Return parent/batch diagnosis context relevant to a retry target."""
    if not batch_diagnoses_path.exists():
        return "(batch diagnoses file missing)"
    text = batch_diagnoses_path.read_text(encoding="utf-8", errors="replace")
    task_ids = _merge_unique_values(
        _merge_unique_values(target.task_ids, target.contrastive_task_ids, limit=40),
        target.preservation_task_ids,
        limit=40,
    )
    blocks: list[str] = []
    if task_ids:
        matches = list(re.finditer(r"(?m)^## Task ([^\s(]+).*", text))
        for idx, match in enumerate(matches):
            task_id = match.group(1).strip()
            if task_id not in task_ids:
                continue
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            blocks.append(text[start:end].strip())
    if not blocks:
        anchor_terms = [
            str(target.anchor or "").strip().lower(),
            str(target.pattern_id or "").strip().lower(),
            str(target.label or "").strip().lower(),
        ]
        anchor_terms = [term for term in anchor_terms if term and term != "(none)"]
        matches = list(re.finditer(r"(?m)^## Task [^\n]+", text))
        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            block = text[start:end].strip()
            lower = block.lower()
            if any(term in lower for term in anchor_terms):
                blocks.append(block)
    excerpt = "\n\n".join(blocks).strip() if blocks else text
    return _truncate_block(excerpt, limit=max_chars)


def _retry_outcome_from_record(record: dict[str, Any]) -> str:
    if record.get("status") != "scored":
        return "retry_reject"
    target_eval = record.get("target_eval") or {}
    target_improved = _target_eval_improved(target_eval)
    full_tuple = _record_score_tuple(record)
    parent_tuple = (
        float(record.get("parent_hard") or 0.0),
        float(record.get("parent_soft") or 0.0),
    )
    full_ok = _score_at_least(full_tuple, parent_tuple)
    preservation_eval = record.get("preservation_eval") or {}
    preservation_bad = _target_eval_regressed(preservation_eval)
    if target_improved and full_ok and not preservation_bad:
        return "retry_survivor"
    if target_improved:
        return "retry_target_local_regression"
    if full_ok:
        return "retry_safety_recovered"
    return "retry_reject"


async def _retry_failed_candidate(
    *,
    batch_diagnoses_path: Path,
    candidate: dict[str, Any],
    retry_index: int,
    parent_assessments: list[dict[str, Any]],
    parent_hard: float,
    parent_soft: float,
    parent_fatal: int,
    parent_skills_dir: Path,
    inventory_context: str,
    evaluate_candidate_fn: EvaluateCandidateFn,
    model: str,
    project_root: Path,
    cost_tracker: Any,
    overlay_path: Path | None,
    momentum_memory_path: Path | None,
    meta_skill_path: Path | None,
    package_health_report_path: Path | None,
    anchor_outcome_context_path: Path | None,
    regression_bank_context_path: Path | None,
    external_knowledge_context_path: Path | None,
    external_knowledge_index_path: Path | None = None,
    external_knowledge_json_path: Path | None = None,
    external_unit_outcomes_path: Path | None = None,
) -> dict[str, Any]:
    """Regenerate a new candidate from the parent package using failed-candidate outcome history."""
    idx = int(candidate.get("index", 0) or 0)
    target_payload = dict(candidate.get("target") or {})
    target_payload.pop("rank", None)
    target = EvolutionPatternTarget(
        **{
            key: value
            for key, value in target_payload.items()
            if key in EvolutionPatternTarget.__dataclass_fields__
        }
    )
    candidate_dir_text = str(candidate.get("candidate_dir") or "").strip()
    candidate_dir = (
        Path(candidate_dir_text)
        if candidate_dir_text
        else Path(str(candidate.get("skill_dir") or "")).parent
    )
    retry_root = candidate_dir / "retry"
    retry_candidate_dir = retry_root / "candidate"
    retry_skills_dir = retry_candidate_dir / "skills"
    retry_root.mkdir(parents=True, exist_ok=True)
    if retry_candidate_dir.exists():
        shutil.rmtree(retry_candidate_dir)
    retry_candidate_dir.mkdir(parents=True, exist_ok=True)
    _copy_skill_root(parent_skills_dir, retry_skills_dir)

    original_assessments = _candidate_eval_assessments(candidate)
    failure_context_path = retry_root / "failed_candidate_context.md"
    failure_context = _failed_candidate_retry_context(
        candidate=candidate,
        parent_assessments=parent_assessments,
        candidate_assessments=original_assessments,
        parent_hard=parent_hard,
        parent_soft=parent_soft,
        parent_skills_dir=parent_skills_dir,
        candidate_skills_dir=Path(str(candidate.get("skill_dir") or "")),
    )
    failure_context_path.write_text(failure_context, encoding="utf-8")
    prior_remedy_outcome = _prior_remedy_outcome_for_failed_candidate(
        candidate=candidate,
        target=target,
        parent_assessments=parent_assessments,
        candidate_assessments=original_assessments,
        parent_hard=parent_hard,
        parent_soft=parent_soft,
        failure_context_path=failure_context_path,
    )
    prior_remedy_outcome_text = _format_prior_remedy_outcome(prior_remedy_outcome)
    (retry_root / "prior_remedy_outcome.md").write_text(
        prior_remedy_outcome_text,
        encoding="utf-8",
    )
    _write_workspace(
        retry_root / "prior_remedy_outcome.json",
        prior_remedy_outcome,
    )
    original_batch_excerpt = _batch_diagnoses_excerpt_for_retry(
        batch_diagnoses_path,
        target,
    )
    original_candidate_context = _candidate_context(
        target=target,
        inventory_context=inventory_context,
        strategy=f"pattern:{target.pattern_id}",
    )
    retry_diagnoses_path = retry_root / "retry_diagnoses.md"
    retry_diagnoses_path.write_text(
        "\n".join(
            [
                "# Failed Candidate Retry Diagnosis",
                "",
                "This file reuses the original SkillGrad-style batch diagnoses for a retry candidate.",
                "The retry candidate must be regenerated from the parent package.",
                "The failed candidate is summarized only as a weak prior remedy outcome;",
                "do not patch it in place or optimize directly against it.",
                "",
                f"- source_candidate_index: `{idx}`",
                f"- retry_candidate_index: `{retry_index}`",
                f"- pattern_id: `{target.pattern_id}`",
                f"- anchor: `{target.anchor}`",
                f"- parent_package: `{parent_skills_dir / 'xlsx'}`",
                f"- failed_candidate_package: `{Path(str(candidate.get('skill_dir') or '')) / 'xlsx'}`",
                f"- original_batch_diagnoses: `{batch_diagnoses_path}`",
                "",
                "## Original Candidate Generation Context",
                "",
                original_candidate_context,
                "",
                "## Original Batch Diagnoses Excerpt",
                "",
                original_batch_excerpt,
                "",
                prior_remedy_outcome_text,
            ]
        ).rstrip() + "\n",
        encoding="utf-8",
    )
    retry_external_context_path = external_knowledge_context_path
    retry_external_json_path = external_knowledge_json_path
    retry_external_payload: dict[str, Any] | None = None
    if external_knowledge_index_path is not None and external_knowledge_index_path.exists():
        retry_external_context_path = retry_root / "external_knowledge_selected.md"
        retry_external_json_path = retry_root / "external_knowledge_selected.json"
        retry_external_payload = retrieve_external_knowledge(
            knowledge_index_path=external_knowledge_index_path,
            diagnoses_path=retry_diagnoses_path,
            momentum_overlay_path=_existing_path(overlay_path),
            momentum_memory_path=_existing_path(momentum_memory_path),
            output_md_path=retry_external_context_path,
            output_json_path=retry_external_json_path,
            external_unit_outcomes_path=external_unit_outcomes_path,
            context_text=(
                original_candidate_context
                + "\n\n## Original Batch Diagnoses Excerpt\n"
                + original_batch_excerpt
                + "\n\n"
                + prior_remedy_outcome_text
            ),
            preferred_anchor=target.anchor if target.anchor not in {"", "(none)", "(none yet)"} else None,
            max_anchors=1,
            max_units_per_anchor=5,
        )
    retry_context_path = retry_root / "retry_candidate_context.md"
    retry_context_path.write_text(
        "\n".join(
            [
                "# Failed Candidate Retry Context",
                "",
                f"- source_candidate_index: `{idx}`",
                f"- retry_candidate_index: `{retry_index}`",
                f"- pattern_id: `{target.pattern_id}`",
                f"- anchor: `{target.anchor}`",
                f"- parent package: `{parent_skills_dir / 'xlsx'}`",
                f"- failed candidate package: `{Path(str(candidate.get('skill_dir') or '')) / 'xlsx'}`",
                "",
                "## Original Candidate Generation Context",
                original_candidate_context,
                "",
                "## Original Batch Diagnoses Excerpt",
                original_batch_excerpt,
                "",
                prior_remedy_outcome_text,
                "",
                "## Retry Instruction",
                "Generate a fresh candidate from the parent package using normal pattern candidate rules. Treat the prior remedy outcome as weak history only.",
            ]
        ).rstrip() + "\n",
        encoding="utf-8",
    )

    fingerprints_before = skill_file_fingerprints(retry_skills_dir / "xlsx")
    try:
        retry_output = await run_patch(
            batch_diagnoses_path,
            retry_skills_dir,
            model,
            project_root,
            cost_tracker,
            retry_candidate_dir,
            overlay_path=_existing_path(overlay_path),
            momentum_memory_path=_existing_path(momentum_memory_path),
            meta_skill_path=_existing_path(meta_skill_path),
            package_health_report_path=_existing_path(package_health_report_path),
            anchor_outcome_context_path=_existing_path(anchor_outcome_context_path),
            regression_bank_context_path=_existing_path(regression_bank_context_path),
            external_knowledge_context_path=_existing_path(retry_external_context_path),
            evolution_context_path=retry_context_path,
            candidate_strategy=f"failed_candidate_retry:{target.pattern_id}",
        )
    except Exception as exc:  # noqa: BLE001
        retry_output = f"[PATCH ERROR] failed_candidate_retry_exception: {exc}"
    raw_retry_output = retry_output
    primary_patch_files_changed = changed_skill_files(
        fingerprints_before,
        skill_file_fingerprints(retry_skills_dir / "xlsx"),
    )
    retry_external_decision = parse_external_knowledge_decision(
        retry_output,
        selected_json_path=_existing_path(retry_external_json_path),
    )
    _write_workspace(
        retry_root / "external_knowledge_decision.json",
        retry_external_decision,
    )
    (retry_root / "external_knowledge_decision.md").write_text(
        "\n".join(
            [
                "# Failed Candidate Retry External Knowledge Decision",
                "",
                f"- parse_status: `{retry_external_decision.get('parse_status')}`",
                f"- decision_quality: `{retry_external_decision.get('decision_quality')}`",
                f"- selected: `{retry_external_decision.get('external_units_selected')}`",
                f"- used: `{retry_external_decision.get('external_units_used')}`",
                f"- ignored: `{retry_external_decision.get('external_units_ignored')}`",
                f"- ignore_reason: `{retry_external_decision.get('ignore_reason')}`",
                f"- effect: `{retry_external_decision.get('external_knowledge_effect')}`",
                f"- issues: `{retry_external_decision.get('decision_issues')}`",
            ]
        ).rstrip() + "\n",
        encoding="utf-8",
    )
    sidecar_cleanup = _remove_optimizer_sidecar_files(
        retry_skills_dir,
        retry_candidate_dir / "optimizer_sidecar_cleanup.json",
    )
    if sidecar_cleanup.get("removed_files"):
        retry_output = (
            retry_output.rstrip()
            + "\n\n[OPTIMIZER SIDECAR CLEANUP] "
            + ", ".join(sidecar_cleanup.get("removed_files") or [])
        )
    dedupe_report = dedupe_l2_reference_pointers(
        retry_skills_dir / "xlsx",
        retry_candidate_dir / "l2_pointer_dedupe.json",
    )
    if dedupe_report.get("changed"):
        retry_output = retry_output.rstrip() + "\n\n[L2 POINTER DEDUPE] SKILL.md"
    import_repair = repair_l3_common_imports(
        retry_skills_dir / "xlsx",
        retry_candidate_dir / "l3_common_import_repair.json",
    )
    if import_repair.get("changed"):
        retry_output = (
            retry_output.rstrip()
            + "\n\n[L3 COMMON IMPORT REPAIR] "
            + ", ".join(import_repair.get("changed_files") or [])
        )
    fingerprints_after = skill_file_fingerprints(retry_skills_dir / "xlsx")
    changed = changed_skill_files(fingerprints_before, fingerprints_after)
    canonicalized_files = _canonicalize_candidate_references(
        skill_root=retry_skills_dir,
        target=target,
        candidate_dir=retry_candidate_dir,
    )
    if canonicalized_files:
        retry_output = (
            retry_output.rstrip()
            + "\n\n[CANONICAL REFERENCE PATCH] "
            + ", ".join(canonicalized_files)
        )
        fingerprints_after = skill_file_fingerprints(retry_skills_dir / "xlsx")
        changed = changed_skill_files(fingerprints_before, fingerprints_after)
    canonical_contract_files = _ensure_canonical_candidate_contract(
        skill_root=retry_skills_dir,
        target=target,
        candidate_dir=retry_candidate_dir,
    )
    if canonical_contract_files:
        retry_output = (
            retry_output.rstrip()
            + "\n\n[CANONICAL CONTRACT AUGMENTATION] "
            + ", ".join(canonical_contract_files)
        )
        fingerprints_after = skill_file_fingerprints(retry_skills_dir / "xlsx")
        changed = changed_skill_files(fingerprints_before, fingerprints_after)
    health_path = retry_candidate_dir / "package_health.json"
    health = write_package_health_report(retry_skills_dir / "xlsx", health_path)
    health, deterministic_health_output, deterministic_health_applied = (
        _apply_deterministic_package_health_repair(
            skill_root=retry_skills_dir,
            work_dir=retry_candidate_dir,
            health=health,
            health_path=health_path,
            parent_fatal=parent_fatal,
            patcher_changed_files=changed,
            target=target,
            include_target_reference=True,
            marker="DETERMINISTIC HEALTH REPAIR",
        )
    )
    if deterministic_health_output:
        retry_output = retry_output.rstrip() + "\n\n" + deterministic_health_output
        fingerprints_after = skill_file_fingerprints(retry_skills_dir / "xlsx")
        changed = changed_skill_files(fingerprints_before, fingerprints_after)
    health_repair_attempted = False
    health_repair_applied = False
    health_repair_changed = False
    health_repair_fatal_reduced = False
    health_repair_fully_resolved = False
    health_repair_remaining_fatal: int | None = None
    health_repair_record: dict[str, Any] = {}
    if has_fatal_health_issues(health.get("issues", [])) and int(health.get("fatal_count", 0) or 0) > parent_fatal:
        health_repair_attempted = True
        repair_dir = retry_candidate_dir / "health_repair"
        repair_dir.mkdir(parents=True, exist_ok=True)
        repair_context_path = repair_dir / "health_repair_context.md"
        repair_context_path.write_text(
            "\n".join(
                [
                    "# Failed Candidate Retry Health Repair Context",
                    "",
                    f"- source_candidate_index: `{idx}`",
                    f"- retry_candidate_index: `{retry_index}`",
                    f"- retry_strategy: `failed_candidate_retry:{target.pattern_id}`",
                    f"- target_pattern_id: `{target.pattern_id}`",
                    f"- target_anchor: `{target.anchor}`",
                    f"- parent_fatal_count: `{parent_fatal}`",
                    f"- current_fatal_count: `{health.get('fatal_count', 0)}`",
                    "",
                    "Repair only the fatal package-health issues listed in the "
                    "package health report. Do not add a new mechanism, new "
                    "anchor, new reference, retry wording, donor wording, or "
                    "unrelated batch fix.",
                    "",
                    "This health repair runs after failed-candidate retry "
                    "regeneration. The retry candidate must remain a sibling "
                    "candidate regenerated from the parent package; the failed "
                    "candidate remains weak prior outcome history only.",
                ]
            ).rstrip() + "\n",
            encoding="utf-8",
        )
        repair_input_snapshot = repair_dir / "input_skills_snapshot"
        if repair_input_snapshot.exists():
            shutil.rmtree(repair_input_snapshot)
        repair_input_snapshot.mkdir(parents=True, exist_ok=True)
        if (retry_skills_dir / "xlsx").exists():
            shutil.copytree(retry_skills_dir / "xlsx", repair_input_snapshot / "xlsx")
        repair_before_fatal = int(health.get("fatal_count", 0) or 0)
        fingerprints_before_repair = skill_file_fingerprints(retry_skills_dir / "xlsx")
        repair_output = await run_patch(
            retry_diagnoses_path,
            retry_skills_dir,
            model,
            project_root,
            cost_tracker,
            repair_dir,
            overlay_path=None,
            momentum_memory_path=None,
            meta_skill_path=None,
            package_health_report_path=health_path.with_suffix(".md"),
            anchor_outcome_context_path=None,
            regression_bank_context_path=None,
            external_knowledge_context_path=None,
            evolution_context_path=repair_context_path,
            candidate_strategy=f"health_repair:{target.pattern_id}",
            health_repair_only=True,
        )
        repair_sidecar_cleanup = _remove_optimizer_sidecar_files(
            retry_skills_dir,
            repair_dir / "optimizer_sidecar_cleanup.json",
        )
        if repair_sidecar_cleanup.get("removed_files"):
            repair_output = (
                repair_output.rstrip()
                + "\n\n[OPTIMIZER SIDECAR CLEANUP] "
                + ", ".join(repair_sidecar_cleanup.get("removed_files") or [])
            )
        repair_dedupe = dedupe_l2_reference_pointers(
            retry_skills_dir / "xlsx",
            repair_dir / "l2_pointer_dedupe.json",
        )
        if repair_dedupe.get("changed"):
            repair_output = repair_output.rstrip() + "\n\n[L2 POINTER DEDUPE] SKILL.md"
        repair_imports = repair_l3_common_imports(
            retry_skills_dir / "xlsx",
            repair_dir / "l3_common_import_repair.json",
        )
        if repair_imports.get("changed"):
            repair_output = (
                repair_output.rstrip()
                + "\n\n[L3 COMMON IMPORT REPAIR] "
                + ", ".join(repair_imports.get("changed_files") or [])
            )
        health = write_package_health_report(retry_skills_dir / "xlsx", health_path)
        post_repair_health_fallback_output = ""
        if (
            has_fatal_health_issues(health.get("issues", []))
            and int(health.get("fatal_count", 0) or 0) > parent_fatal
        ):
            post_repair_health_fallback_output = _apply_candidate_health_fallback_patch(
                skill_root=retry_skills_dir,
                target=target,
                candidate_dir=repair_dir,
                health=health,
                patcher_changed_files=changed_skill_files(
                    fingerprints_before_repair,
                    skill_file_fingerprints(retry_skills_dir / "xlsx"),
                ),
            )
            if post_repair_health_fallback_output:
                repair_output = (
                    repair_output.rstrip()
                    + "\n\n[DETERMINISTIC HEALTH POST-REPAIR]\n"
                    + post_repair_health_fallback_output
                )
                repair_dedupe_after_fallback = dedupe_l2_reference_pointers(
                    retry_skills_dir / "xlsx",
                    repair_dir / "l2_pointer_dedupe_after_deterministic_health.json",
                )
                if repair_dedupe_after_fallback.get("changed"):
                    repair_output = repair_output.rstrip() + "\n\n[L2 POINTER DEDUPE AFTER DETERMINISTIC HEALTH] SKILL.md"
                repair_imports_after_fallback = repair_l3_common_imports(
                    retry_skills_dir / "xlsx",
                    repair_dir / "l3_common_import_repair_after_deterministic_health.json",
                )
                if repair_imports_after_fallback.get("changed"):
                    repair_output = (
                        repair_output.rstrip()
                        + "\n\n[L3 COMMON IMPORT REPAIR AFTER DETERMINISTIC HEALTH] "
                        + ", ".join(repair_imports_after_fallback.get("changed_files") or [])
                    )
                health = write_package_health_report(retry_skills_dir / "xlsx", health_path)
        fingerprints_after = skill_file_fingerprints(retry_skills_dir / "xlsx")
        changed = changed_skill_files(fingerprints_before, fingerprints_after)
        repair_files_changed = changed_skill_files(
            fingerprints_before_repair,
            fingerprints_after,
        )
        repair_after_fatal = int(health.get("fatal_count", 0) or 0)
        remaining_fatal_issues = [
            issue
            for issue in (health.get("issues", []) or [])
            if str(issue.get("severity") or "fatal") == "fatal"
        ]
        health_repair_changed = bool(repair_files_changed)
        health_repair_fatal_reduced = repair_after_fatal < repair_before_fatal
        health_repair_fully_resolved = (
            repair_after_fatal <= parent_fatal
            and not has_fatal_health_issues(health.get("issues", []))
        )
        health_repair_remaining_fatal = repair_after_fatal
        health_repair_applied = health_repair_fully_resolved
        health_repair_record = {
            "attempted": True,
            "input_health_path": str(health_path),
            "repair_dir": str(repair_dir),
            "before_fatal": repair_before_fatal,
            "after_fatal": repair_after_fatal,
            "changed_files": repair_files_changed,
            "changed": health_repair_changed,
            "fatal_reduced": health_repair_fatal_reduced,
            "fully_resolved": health_repair_fully_resolved,
            "remaining_issues": remaining_fatal_issues,
            "deterministic_post_repair_applied": bool(post_repair_health_fallback_output),
            "applied": health_repair_applied,
        }
        _write_workspace(repair_dir / "summary.json", health_repair_record)
        (repair_dir / "summary.md").write_text(
            "\n".join(
                [
                    "# Failed Candidate Retry Health Repair",
                    "",
                    f"- before_fatal: `{repair_before_fatal}`",
                    f"- after_fatal: `{repair_after_fatal}`",
                    f"- applied: `{health_repair_applied}`",
                    f"- changed: `{health_repair_changed}`",
                    f"- fatal_reduced: `{health_repair_fatal_reduced}`",
                    f"- fully_resolved: `{health_repair_fully_resolved}`",
                    f"- changed_files: `{repair_files_changed}`",
                ]
            ).rstrip() + "\n",
            encoding="utf-8",
        )
        retry_output = (
            retry_output.rstrip()
            + "\n\n[CONSTRAINED RETRY HEALTH REPAIR]\n"
            + repair_output
        )
    materialization_audit = _audit_candidate_materialization(
        skill_root=retry_skills_dir,
        target=target,
        candidate_dir=retry_candidate_dir,
        patch_output=raw_retry_output,
        primary_patch_files_changed=primary_patch_files_changed,
        fallback_patch_applied=False,
    )
    record: dict[str, Any] = {
        "strategy": f"failed_candidate_retry:{target.pattern_id}",
        "source": "failed_candidate_retry",
        "candidate_index": idx,
        "retry_candidate_index": retry_index,
        "retry_source_candidate_index": idx,
        "regeneration_from_parent": True,
        "retry_diagnoses_path": str(retry_diagnoses_path),
        "skill_dir": str(retry_skills_dir),
        "parent_skill_dir": str(parent_skills_dir),
        "original_candidate_skill_dir": candidate.get("skill_dir") or "",
        "context_path": str(retry_context_path),
        "patch_output": retry_output,
        "changed_files": changed,
        "external_knowledge": {
            "context_path": str(retry_external_context_path) if retry_external_context_path else "",
            "json_path": str(retry_external_json_path) if retry_external_json_path else "",
            "selected_anchors": (retry_external_payload or {}).get("selected_anchors", []),
            "unit_ids": [
                unit_id
                for block in (retry_external_payload or {}).get("matched", [])
                for unit_id in block.get("unit_ids", [])
                if unit_id
            ],
        },
        "package_health": {
            "path": str(health_path),
            "fatal_count": health.get("fatal_count", 0),
            "warning_count": health.get("warning_count", 0),
        },
        "deterministic_health_repair_applied": deterministic_health_applied,
        "health_repair_attempted": health_repair_attempted,
        "health_repair_applied": health_repair_applied,
        "health_repair_changed": health_repair_changed,
        "health_repair_fatal_reduced": health_repair_fatal_reduced,
        "health_repair_fully_resolved": health_repair_fully_resolved,
        "health_repair_remaining_fatal": health_repair_remaining_fatal,
        "health_repair": health_repair_record,
        "parent_hard": parent_hard,
        "parent_soft": parent_soft,
        "original_candidate_hard": candidate.get("hard"),
        "original_candidate_soft": candidate.get("soft"),
        "negative_candidate_dir": str(candidate_dir),
        "negative_candidate_skill_dir": candidate.get("skill_dir") or "",
        "prior_remedy_outcome": prior_remedy_outcome,
        "materialization_audit": {
            "path": str(retry_candidate_dir / "materialization_audit.json"),
            "ok": materialization_audit.get("ok", False),
            "issues": materialization_audit.get("issues", []),
        },
        "status": "created",
        "hard": None,
        "soft": None,
        "parent_floor_met": False,
        "applied_to_candidate": False,
        "retry_outcome": "retry_reject",
        "eval_assessments_path": str(retry_candidate_dir / "eval" / "assessments.json"),
        "target_eval": {},
        "preservation_eval": {},
        "full_eval_effect": {},
        "external_knowledge_decision": retry_external_decision,
        "error": "",
    }
    if has_fatal_health_issues(health.get("issues", [])) and int(health.get("fatal_count", 0) or 0) > parent_fatal:
        record["status"] = "health_rejected"
        record["error"] = "failed candidate retry introduces new fatal package health issues"
    elif not materialization_audit.get("ok", False):
        record["status"] = "materialization_rejected"
        record["error"] = "failed candidate retry failed materialization audit"
    elif _patch_failed(retry_output) or not changed:
        record["status"] = "no_change"
        record["error"] = "failed candidate retry produced no package file changes"
    else:
        try:
            assessments = await _call_evaluate_candidate(
                evaluate_candidate_fn,
                retry_skills_dir,
                retry_candidate_dir / "eval",
                320 + idx,
            )
            parent_for_target_eval = list(parent_assessments)
            candidate_for_target_eval = list(assessments)
            extra_ids = _merge_unique_values(
                _extra_target_eval_task_ids(target, parent_assessments=parent_assessments),
                list(target.preservation_task_ids),
                limit=4,
            )
            if extra_ids and _evaluate_fn_accepts_task_ids(evaluate_candidate_fn):
                try:
                    extra_candidate = await _call_evaluate_candidate(
                        evaluate_candidate_fn,
                        retry_skills_dir,
                        retry_candidate_dir / "target_eval",
                        420 + idx,
                        task_ids=extra_ids,
                    )
                    extra_parent = await _call_evaluate_candidate(
                        evaluate_candidate_fn,
                        parent_skills_dir,
                        retry_candidate_dir / "parent_target_eval",
                        520 + idx,
                        task_ids=extra_ids,
                    )
                    candidate_for_target_eval.extend(extra_candidate)
                    parent_for_target_eval.extend(extra_parent)
                    _write_workspace(
                        retry_candidate_dir / "target_eval" / "assessments.json",
                        extra_candidate,
                    )
                    _write_workspace(
                        retry_candidate_dir / "parent_target_eval" / "assessments.json",
                        extra_parent,
                    )
                except Exception as extra_exc:  # noqa: BLE001
                    record["target_eval_extra_error"] = str(extra_exc)
            hard, soft = _score_assessments(assessments)
            record["hard"] = hard
            record["soft"] = soft
            record["status"] = "scored"
            record["parent_floor_met"] = _score_at_least(
                (hard, soft),
                (parent_hard, parent_soft),
            )
            record["full_eval_effect"] = _task_delta_summary(
                parent_assessments=parent_assessments,
                candidate_assessments=assessments,
            )
            record["target_eval"] = _target_eval_record(
                parent_assessments=parent_for_target_eval,
                candidate_assessments=candidate_for_target_eval,
                target=target,
            )
            if target.preservation_task_ids:
                record["preservation_eval"] = _preservation_eval_record(
                    parent_assessments=parent_for_target_eval,
                    candidate_assessments=candidate_for_target_eval,
                    task_ids=target.preservation_task_ids,
                )
            _write_workspace(retry_candidate_dir / "eval" / "assessments.json", assessments)
        except Exception as exc:  # noqa: BLE001
            record["status"] = "eval_error"
            record["error"] = str(exc)
    record["retry_outcome"] = _retry_outcome_from_record(record)
    retry_candidate_summary = {
        "index": retry_index,
        "source": "failed_candidate_retry",
        "retry_source_candidate_index": idx,
        "retry_outcome": record["retry_outcome"],
        "regeneration_from_parent": True,
        "retry_diagnoses_path": str(retry_diagnoses_path),
        "parent_skill_dir": str(parent_skills_dir),
        "target": target.to_dict(),
        "strategy": record["strategy"],
        "candidate_dir": str(retry_candidate_dir),
        "skill_dir": str(retry_skills_dir),
        "patch_output": retry_output,
        "changed_files": changed,
        "external_knowledge": record["external_knowledge"],
        "external_knowledge_decision": retry_external_decision,
        "fallback_patch_applied": False,
        "health_fallback_applied": False,
        "health_repair_attempted": record.get("health_repair_attempted", False),
        "health_repair_applied": record.get("health_repair_applied", False),
        "health_repair_changed": record.get("health_repair_changed", False),
        "health_repair_fatal_reduced": record.get("health_repair_fatal_reduced", False),
        "health_repair_fully_resolved": record.get("health_repair_fully_resolved", False),
        "health_repair_remaining_fatal": record.get("health_repair_remaining_fatal"),
        "health_repair": record.get("health_repair") or {},
        "materialization_audit": record["materialization_audit"],
        "package_health": record["package_health"],
        "target_eval": record.get("target_eval") or {},
        "preservation_eval": record.get("preservation_eval") or {},
        "full_eval_effect": record.get("full_eval_effect") or {},
        "eval_assessments_path": record.get("eval_assessments_path"),
        "survivor_reason": "",
        "merge_material_reason": "",
        "parent_hard": parent_hard,
        "parent_soft": parent_soft,
        "score_repair_attempted": False,
        "score_repair_applied": False,
        "score_repair": {},
        "status": record.get("status"),
        "hard": record.get("hard"),
        "soft": record.get("soft"),
        "error": record.get("error") or "",
        "prior_remedy_outcome": prior_remedy_outcome,
    }
    record["retry_candidate"] = retry_candidate_summary
    _write_workspace(retry_root / "summary.json", record)
    _write_workspace(retry_candidate_dir / "summary.json", retry_candidate_summary)
    return record


def _candidate_needs_score_repair(candidate: dict[str, Any], parent_tuple: tuple[float, float]) -> bool:
    if candidate.get("status") != "scored":
        return False
    target_eval = candidate.get("target_eval") or {}
    if not target_eval.get("matched_task_ids"):
        return False
    if not candidate.get("changed_files"):
        return False
    # A pattern candidate that fails to improve its own matched target should
    # be regenerated from the parent as a negative-example retry, even if it
    # happens to improve an unrelated full-batch soft score. Otherwise weak
    # candidates can enter survivor merge without evidence that they solved the
    # pattern they were generated for.
    if not _target_eval_improved(target_eval):
        return True
    if _preservation_regressed(candidate):
        return True
    return _score_below(_record_score_tuple(candidate), parent_tuple)


def _copy_skill_root(src_root: Path, dest_root: Path) -> None:
    src = src_root / "xlsx"
    dest = dest_root / "xlsx"
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest)


def _remove_optimizer_sidecar_files(skill_root: Path, report_path: Path | None = None) -> dict[str, Any]:
    """Remove optimizer/audit sidecars that do not belong in target skills."""
    skill_dir = skill_root if skill_root.name == "xlsx" else skill_root / "xlsx"
    removed: list[str] = []
    if skill_dir.exists():
        allowed_root_files = {"SKILL.md", "skill.yaml"}
        for child in sorted(skill_dir.iterdir()):
            if not child.is_file() or child.name in allowed_root_files:
                continue
            if child.suffix.lower() == ".md" or child.name.startswith("."):
                removed.append(child.name)
                child.unlink()
    report = {
        "changed": bool(removed),
        "skill_dir": str(skill_dir),
        "removed_files": removed,
    }
    if report_path is not None:
        _write_workspace(report_path, report)
    return report


def _existing_path(path: Path | None) -> Path | None:
    return path if path is not None and path.exists() else None


def _patch_failed(output: str) -> bool:
    return str(output or "").lstrip().startswith("[PATCH ERROR]")


def _safe_anchor_slug(value: str) -> str:
    slug = _slug(value)
    if slug in {"", "none", "none-yet", "n-a", "na", "null"}:
        return "evidence-guided-verification"
    return slug


def _neutral_mechanism_text(value: str, *, limit: int = 180) -> str:
    text = _clean_text(value, limit=limit)
    text = re.sub(r"\b[A-Z]{1,3}\d+(?::[A-Z]{1,3}\d+)?\b", "target cells", text)
    text = re.sub(r"\b[A-Z]{1,3}:[A-Z]{1,3}\b", "workbook columns", text)
    text = re.sub(r"\b(expected|got|gold|answer key)\b", "target", text, flags=re.I)
    return _clean_text(text, limit=limit) or "this workbook mechanism affects target cells"


def _target_reference_name(target: EvolutionPatternTarget) -> str:
    combined = " ".join([target.pattern_id, target.label, target.anchor]).lower()
    if "wrong-cells" in combined or "target-range" in combined or "destination" in combined:
        return "target-range-hygiene.md"
    if "live-formula" in combined:
        return "formula-vs-direct-assignment.md"
    if "direct-assignment" in combined and "formula" in combined:
        return "formula-vs-direct-assignment.md"
    if "formula" in combined or "literal" in combined or "concrete" in combined:
        return "formula-vs-literal-output.md"
    if "aggregation" in combined or "aggregate" in combined or "scope" in combined:
        return "aggregation-scope-verification.md"
    if "column" in combined or "header" in combined or "semantic" in combined:
        return "workbook-grounded-discovery.md"
    anchor = target.anchor if not _is_none_anchor(target.anchor) else target.pattern_id
    return f"{_safe_anchor_slug(anchor)}.md"


def _normalize_formula_reference_pointers(text: str) -> tuple[str, bool]:
    literal_line = (
        "- If the task involves final saved values, stale cached formulas, or formula text "
        "but does not explicitly require live formulas, read references/formula-vs-literal-output.md before coding."
    )
    direct_line = (
        "- If the task asks for live formulas, lookup formulas, drag/fill behavior, formula propagation, "
        "direct assignment, cross-sheet lookup, or dynamic recalculation, read references/formula-vs-direct-assignment.md before coding."
    )
    out: list[str] = []
    changed = False
    for line in text.splitlines():
        lower = line.lower()
        if "references/formula-vs-literal-output.md" in lower and any(
            marker in lower
            for marker in (
                "drag/fill",
                "dragged",
                "live formula",
                "formula propagation",
                "direct assignment",
                "both branches",
            )
        ):
            if literal_line not in out:
                out.append(literal_line)
            changed = True
            continue
        if "references/formula-vs-direct-assignment.md" in lower and line.strip() != direct_line:
            if direct_line not in out:
                out.append(direct_line)
            changed = True
            continue
        out.append(line)
    normalized = "\n".join(out).rstrip() + "\n"
    return normalized, changed or normalized != text


def _ensure_reference_usage_protocol(skill_path: Path) -> bool:
    text = skill_path.read_text(encoding="utf-8", errors="replace") if skill_path.exists() else ""
    text, normalized_pointers = _normalize_formula_reference_pointers(text)
    if normalized_pointers:
        skill_path.write_text(text, encoding="utf-8")
    lower = text.lower()
    refs_dir = skill_path.parent / "references"
    existing_refs = {
        path.name
        for path in refs_dir.glob("*.md")
        if refs_dir.exists()
    }
    gate_specs = [
        (
            "target-range-hygiene.md",
            "If the task gives explicit answer cells, an output range, or sparse target cells, read references/target-range-hygiene.md before coding.",
        ),
        (
            "formula-vs-literal-output.md",
            "If the task involves final saved values, stale cached formulas, or formula text but does not explicitly require live formulas, read references/formula-vs-literal-output.md before coding.",
        ),
        (
            "formula-vs-direct-assignment.md",
            "If the task asks for live formulas, lookup formulas, drag/fill behavior, formula propagation, direct assignment, cross-sheet lookup, or dynamic recalculation, read references/formula-vs-direct-assignment.md before coding.",
        ),
        (
            "openpyxl-api-pitfalls.md",
            "If the task asks for lookup, cross-sheet matching, VLOOKUP/XLOOKUP/INDEX/MATCH, or openpyxl formula/API handling, read references/openpyxl-api-pitfalls.md before coding.",
        ),
        (
            "aggregation-order-preservation.md",
            "If the task asks for grouping, summing, counting, latest/first/last item, per-row/global aggregation, or order-preserving lists, read references/aggregation-order-preservation.md before coding.",
        ),
        (
            "aggregation-scope-verification.md",
            "If the task asks for grouping, summing, counting, conditional aggregation, per-row/global aggregation, or scope-sensitive totals, read references/aggregation-scope-verification.md before coding.",
        ),
        (
            "workbook-grounded-discovery.md",
            "If headers, sheet names, table boundaries, or source ranges must be inferred from workbook evidence, read references/workbook-grounded-discovery.md before coding.",
        ),
    ]
    gate_lines = [
        f"- {line}"
        for ref_name, line in gate_specs
        if ref_name in existing_refs
    ]
    gates = ""
    if gate_lines:
        gates = (
            "## Mandatory Reference Gates\n\n"
            + "\n".join(gate_lines)
            + "\n- When several gates match, read all matching references and carry each checklist into solution.py.\n"
        )
    gates_changed = False
    if gates and "## mandatory reference gates" not in lower:
        trigger_index = re.search(r"(?im)^##\s+Reference\s+Trigger\s+Index\s*$", text)
        if trigger_index:
            text = text[:trigger_index.start()].rstrip() + "\n\n" + gates + "\n" + text[trigger_index.start():].lstrip()
        else:
            text = text.rstrip() + "\n\n" + gates
        skill_path.write_text(text.rstrip() + "\n", encoding="utf-8")
        gates_changed = True
        lower = text.lower()
    if (
        "## reference usage protocol" in lower
        and "part of this skill" in lower
        and "before coding" in lower
        and "all applicable" in lower
        and "checklist" in lower
        and "prefer the reference" in lower
    ):
        return normalized_pointers or gates_changed
    protocol = (
        "## Reference Usage Protocol\n\n"
        "- References are part of this skill, not optional background.\n"
        "- Before coding, read every reference whose trigger matches the workbook evidence.\n"
        "- If all applicable references include multiple mechanisms, use all applicable references.\n"
        "- Convert each selected reference into a short solution.py checklist and run its verification step.\n"
        "- If a reference conflicts with a local guess, prefer the reference unless workbook evidence disproves it.\n"
    )
    heading = re.search(r"(?im)^##\s+Reference\s+Usage\s+Protocol\s*$", text)
    if heading:
        next_header = re.search(r"(?m)^##\s+", text[heading.end():])
        end = heading.end() + next_header.start() if next_header else len(text)
        new_text = text[:heading.start()].rstrip() + "\n\n" + protocol + "\n" + text[end:].lstrip()
    else:
        first_h2 = re.search(r"(?m)^##\s+", text)
        if first_h2:
            new_text = text[:first_h2.start()].rstrip() + "\n\n" + protocol + "\n" + text[first_h2.start():].lstrip()
        else:
            new_text = text.rstrip() + "\n\n" + protocol
    skill_path.write_text(new_text.rstrip() + "\n", encoding="utf-8")
    return True


def _insert_reference_pointer(
    skill_path: Path,
    *,
    reference_name: str,
    trigger: str,
    skip: str,
) -> bool:
    text = skill_path.read_text(encoding="utf-8", errors="replace") if skill_path.exists() else ""
    protocol_changed = _ensure_reference_usage_protocol(skill_path)
    text = skill_path.read_text(encoding="utf-8", errors="replace") if skill_path.exists() else ""
    ref_token = f"references/{reference_name}"
    if ref_token in text:
        return protocol_changed
    pointer = f"- Read {ref_token} when {trigger}. Skip when {skip}."
    header_match = re.search(r"(?im)^##\s+Reference Trigger Index\s*$", text)
    if not header_match:
        addition = "\n\n## Reference Trigger Index\n\n" + pointer + "\n"
        skill_path.write_text(text.rstrip() + addition, encoding="utf-8")
        return True
    next_header = re.search(r"(?m)^##\s+", text[header_match.end():])
    if next_header:
        insert_at = header_match.end() + next_header.start()
        new_text = text[:insert_at].rstrip() + "\n" + pointer + "\n\n" + text[insert_at:].lstrip()
    else:
        new_text = text.rstrip() + "\n" + pointer + "\n"
    skill_path.write_text(new_text, encoding="utf-8")
    return True


def _remove_reference_pointer(skill_path: Path, reference_name: str) -> bool:
    if not skill_path.exists():
        return False
    text = skill_path.read_text(encoding="utf-8", errors="replace")
    ref_token = f"references/{reference_name}"
    kept = [line for line in text.splitlines() if ref_token not in line]
    new_text = "\n".join(kept).rstrip() + "\n"
    if new_text == text:
        return False
    skill_path.write_text(new_text, encoding="utf-8")
    return True


def _target_reference_alias_names(target: EvolutionPatternTarget) -> set[str]:
    canonical_name = _target_reference_name(target)
    candidate_names = {
        canonical_name,
        f"{_safe_anchor_slug(target.pattern_id)}.md",
        f"{_safe_anchor_slug(target.label)}.md",
    }
    if canonical_name == "formula-vs-literal-output.md":
        candidate_names.update(
            {
                "formula-cell-evaluation.md",
                "formula-generated-result-mismatch.md",
                "unevaluated-formula-cells-treated-as-strings.md",
                "literal-vs-formula-output.md",
            }
        )
    elif canonical_name == "target-range-hygiene.md":
        candidate_names.update(
            {
                "aggregation-to-wrong-cells.md",
                "wrong-cell-mapping.md",
                "destination-mapping.md",
                "target-cell-destination-mapping.md",
            }
        )
    return candidate_names


def _canonicalize_candidate_references(
    *,
    skill_root: Path,
    target: EvolutionPatternTarget,
    candidate_dir: Path,
) -> list[str]:
    """Collapse pattern-named sibling references into the canonical anchor."""
    skill_dir = skill_root / "xlsx"
    skill_path = skill_dir / "SKILL.md"
    refs_dir = skill_dir / "references"
    canonical_name = _target_reference_name(target)
    candidate_names = _target_reference_alias_names(target)
    sibling_names = sorted(name for name in candidate_names if name != canonical_name)
    removed: list[str] = []
    changed: list[str] = []
    for ref_name in sibling_names:
        ref_path = refs_dir / ref_name
        if not ref_path.exists():
            continue
        ref_path.unlink()
        removed.append(ref_name)
        changed.append(f"references/{ref_name}")
        if _remove_reference_pointer(skill_path, ref_name):
            changed.append("SKILL.md")
    if not removed:
        return []
    canonical_path = refs_dir / canonical_name
    if _append_reference_contract(canonical_path, _reference_content(canonical_name, target)):
        changed.append(f"references/{canonical_name}")
    if _insert_reference_pointer(
        skill_path,
        reference_name=canonical_name,
        trigger=_neutral_mechanism_text(target.label),
        skip="that workbook mechanism is absent",
    ):
        changed.append("SKILL.md")
    report = {
        "canonical_reference": canonical_name,
        "removed_sibling_references": removed,
        "changed_files": sorted(set(changed)),
    }
    _write_workspace(candidate_dir / "canonical_reference_patch.json", report)
    (candidate_dir / "canonical_reference_patch.md").write_text(
        "\n".join(
            [
                "[CANONICAL REFERENCE PATCH] pattern-named sibling references collapsed",
                f"canonical_reference: {canonical_name}",
                f"removed_sibling_references: {removed}",
                f"files_changed: {sorted(set(changed))}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return sorted(set(changed))


def _restore_unrelated_reference_edits(
    *,
    candidate_skills_dir: Path,
    parent_skills_dir: Path,
    target: EvolutionPatternTarget,
    candidate_dir: Path,
) -> list[str]:
    """Keep a pattern candidate scoped to its target reference anchor."""
    refs_dir = candidate_skills_dir / "xlsx" / "references"
    parent_refs_dir = parent_skills_dir / "xlsx" / "references"
    if not refs_dir.exists():
        return []
    allowed = _target_reference_alias_names(target)
    canonical_name = _target_reference_name(target)
    skill_path = candidate_skills_dir / "xlsx" / "SKILL.md"
    restored: list[str] = []
    removed: list[str] = []
    removed_reference_pointers: list[str] = []
    for ref_path in sorted(refs_dir.glob("*.md")):
        if ref_path.name in allowed:
            continue
        parent_ref = parent_refs_dir / ref_path.name
        rel = f"references/{ref_path.name}"
        if parent_ref.exists():
            parent_text = parent_ref.read_text(encoding="utf-8", errors="replace")
            current_text = ref_path.read_text(encoding="utf-8", errors="replace")
            if current_text != parent_text:
                ref_path.write_text(parent_text, encoding="utf-8")
                restored.append(rel)
        else:
            ref_path.unlink()
            removed.append(rel)
            if _remove_reference_pointer(skill_path, ref_path.name):
                removed_reference_pointers.append(rel)
    if not restored and not removed and not removed_reference_pointers:
        return []
    report = {
        "scope": "pattern_candidate_target_reference_only",
        "target_reference": canonical_name,
        "allowed_reference_aliases": sorted(allowed),
        "restored_references": restored,
        "removed_references": removed,
        "removed_reference_pointers": removed_reference_pointers,
    }
    _write_workspace(candidate_dir / "scope_restoration.json", report)
    (candidate_dir / "scope_restoration.md").write_text(
        "\n".join(
            [
                "[SCOPE RESTORATION] reverted non-target reference edits",
                f"target_reference: {canonical_name}",
                f"restored_references: {restored}",
                f"removed_references: {removed}",
                f"removed_reference_pointers: {removed_reference_pointers}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    changed = restored + removed
    if removed_reference_pointers:
        changed.append("SKILL.md")
    return sorted(set(changed))


def _ensure_canonical_candidate_contract(
    *,
    skill_root: Path,
    target: EvolutionPatternTarget,
    candidate_dir: Path,
) -> list[str]:
    """Ensure the candidate carries the canonical closed-loop L3 contract.

    The LLM patcher may produce a structurally healthy but weak rewrite of the
    right anchor.  Evolution candidates should still contain the deterministic
    mechanism contract for the anchor they target; scoring can then decide
    whether that stronger candidate is useful.
    """
    skill_dir = skill_root / "xlsx"
    skill_path = skill_dir / "SKILL.md"
    refs_dir = skill_dir / "references"
    canonical_name = _target_reference_name(target)
    canonical_path = refs_dir / canonical_name
    changed: list[str] = []
    if _append_reference_contract(canonical_path, _reference_content(canonical_name, target)):
        changed.append(f"references/{canonical_name}")
    if _insert_reference_pointer(
        skill_path,
        reference_name=canonical_name,
        trigger=_neutral_mechanism_text(target.label),
        skip="that workbook mechanism is absent",
    ):
        changed.append("SKILL.md")
    if changed:
        report = {
            "canonical_reference": canonical_name,
            "target": target.to_dict(),
            "changed_files": sorted(set(changed)),
        }
        _write_workspace(candidate_dir / "canonical_contract_augmentation.json", report)
        (candidate_dir / "canonical_contract_augmentation.md").write_text(
            "\n".join(
                [
                    "[CANONICAL CONTRACT AUGMENTATION] deterministic anchor contract ensured",
                    f"canonical_reference: {canonical_name}",
                    f"files_changed: {sorted(set(changed))}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
    return sorted(set(changed))


def _reference_content(reference_name: str, target: EvolutionPatternTarget) -> str:
    label = _neutral_mechanism_text(target.label)
    if reference_name == "formula-vs-literal-output.md":
        return """# Formula vs Literal Output

<!-- skillgradoptes-canonical-contract-v2:formula-vs-literal-output -->

## Closed-loop literalization protocol

Trigger this reference when the deliverable depends on computed workbook
values and the saved output must contain stable literal values rather than
unevaluated formulas.

Decision rule: first classify the deliverable. If the task explicitly asks for
live Excel formulas or says the formula must work when dragged/fill-copied,
write valid formulas with full cell coordinates/ranges and verify them with
`data_only=False`; do not literalize those target cells. If the task asks for
final values and does not require formulas, compute the result in Python from
workbook evidence and write literal values. Save, reopen with
`data_only=False`, and verify target cells match the chosen branch.

```python
from openpyxl import load_workbook


def write_literal_outputs(input_path, output_path, sheet_name, cell_to_value):
    wb = load_workbook(input_path, data_only=False)
    ws = wb[sheet_name] if sheet_name else wb.active
    for cell_addr, value in cell_to_value.items():
        ws[cell_addr].value = value
    wb.save(output_path)

    check_wb = load_workbook(output_path, data_only=False)
    check_ws = check_wb[ws.title]
    formula_cells = [
        addr for addr in cell_to_value
        if isinstance(check_ws[addr].value, str) and check_ws[addr].value.startswith("=")
    ]
    if formula_cells:
        raise ValueError(f"literal output check failed for {formula_cells}")
```

Verification: inspect only the declared target cells after the write. In the
formula branch, every target formula must start with `=` and must not be
self-referential. In the literal branch, if any target cell still contains a
formula string, recompute that target in Python and overwrite it with the
concrete value before the final save.

Fallback: when workbook formulas are present in source cells, use them only as
evidence for the intended calculation; do not rely on spreadsheet recalculation
inside the predicted workbook. If a source value is itself a formula and no
cached value is available, reproduce the visible formula logic in Python from
the referenced cells.

```python
from openpyxl import load_workbook


def open_write_and_cached_value_workbooks(input_path):
    write_wb = load_workbook(input_path, data_only=False)
    values_wb = load_workbook(input_path, data_only=True)
    return write_wb, values_wb
```

Use the `values_wb` workbook only for reading cached source values. Save the
`write_wb` workbook to `output.xlsx` after writing target cells.

## Header-name lookup formulas

When the task explicitly asks for a formula that returns results based on
header names and works when dragged or filled, do not use VLOOKUP against the
header row itself. The stable mechanism is `INDEX` over the current data row
plus `MATCH` over the header row. The lookup header cell should move by row;
the header row range should stay absolute.

```python
from openpyxl import load_workbook


def write_row_header_lookup_formulas(input_path, output_path, sheet_name, output_col, lookup_col, first_row, last_row, table_first_col, table_last_col, header_row):
    wb = load_workbook(input_path, data_only=False)
    ws = wb[sheet_name] if sheet_name else wb.active
    for row in range(first_row, last_row + 1):
        lookup_header = f"${lookup_col}{row}"
        row_range = f"${table_first_col}{row}:${table_last_col}{row}"
        header_range = f"${table_first_col}${header_row}:${table_last_col}${header_row}"
        ws[f"{output_col}{row}"].value = f"=INDEX({row_range},MATCH({lookup_header},{header_range},0))"
    wb.save(output_path)

    check_wb = load_workbook(output_path, data_only=False)
    check_ws = check_wb[ws.title]
    bad = []
    for row in range(first_row, last_row + 1):
        value = check_ws[f"{output_col}{row}"].value
        if not (isinstance(value, str) and value.startswith("=INDEX(") and "MATCH(" in value):
            bad.append(f"{output_col}{row}")
    if bad:
        raise ValueError(f"header lookup formula check failed for {bad}")
```

Fallback: if the task instead asks for concrete final values, use the same
header matching in Python and write literals. Do not leave formula strings in
literal-output tasks.
"""
    if reference_name == "formula-vs-direct-assignment.md":
        return """# Formula vs Direct Assignment

<!-- skillgradoptes-canonical-contract-v2:formula-vs-direct-assignment -->

## Live formula propagation protocol

Trigger this reference when target cells must stay linked to workbook source
ranges, or when the task explicitly asks for a formula that works when filled,
dragged, or recalculated in Excel.

Decision rule: do not replace a live-formula deliverable with Python-computed
dead values. Build formulas from workbook-visible labels, headers, and full
cell coordinates. Use direct `.value = computed_value` only when the task asks
for final saved values rather than live formulas.

```python
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


def relative_row_ref(column, row):
    \"\"\"Lock the column but let the row move when a formula is filled down.\"\"\"
    if isinstance(column, int):
        column = get_column_letter(column)
    return f"${column}{int(row)}"


def absolute_range(start_col, start_row, end_col, end_row):
    if isinstance(start_col, int):
        start_col = get_column_letter(start_col)
    if isinstance(end_col, int):
        end_col = get_column_letter(end_col)
    return f"${start_col}${int(start_row)}:${end_col}${int(end_row)}"


def first_match_formula(return_range, criteria_range, lookup_ref):
    return f"=INDEX({return_range},MATCH({lookup_ref},{criteria_range},0))"


def write_same_row_first_match_formulas(
    ws,
    *,
    output_col,
    output_rows,
    lookup_col,
    criteria_col,
    return_col,
    data_start_row,
    data_end_row,
):
    return_range = absolute_range(return_col, data_start_row, return_col, data_end_row)
    criteria_range = absolute_range(criteria_col, data_start_row, criteria_col, data_end_row)
    for row in output_rows:
        lookup_ref = relative_row_ref(lookup_col, row)  # "$A2", "$A3", ...
        ws[f"{output_col}{row}"] = first_match_formula(return_range, criteria_range, lookup_ref)


def write_header_lookup_formulas(input_path, output_path, sheet_name, output_cells, formula_for_cell):
    wb = load_workbook(input_path, data_only=False)
    ws = wb[sheet_name] if sheet_name else wb.active
    for cell_addr in output_cells:
        formula = formula_for_cell(ws, cell_addr)
        if not isinstance(formula, str) or not formula.startswith("="):
            raise ValueError(f"formula branch produced non-formula for {cell_addr}")
        if cell_addr in formula.replace("$", ""):
            raise ValueError(f"formula branch self-references {cell_addr}")
        ws[cell_addr].value = formula
    wb.save(output_path)

    check_wb = load_workbook(output_path, data_only=False)
    check_ws = check_wb[ws.title]
    bad = [
        cell_addr for cell_addr in output_cells
        if not (isinstance(check_ws[cell_addr].value, str) and check_ws[cell_addr].value.startswith("="))
    ]
    if bad:
        raise ValueError(f"formula readback failed for {bad}")
```

For same-row lookup formulas, build the row-relative lookup reference from the
numeric row exactly once. Use `write_same_row_first_match_formulas(...)` or
the same construction pattern: `lookup_ref = relative_row_ref("A", row)`,
then pass that lookup reference to `first_match_formula(...)`.

Do not concatenate a partly formed address with the row again. Bad examples:
`f"$A{row}${row}"`, `"$A2$2"`, or any generated formula containing a
coordinate shaped like `$A2$2`.

Checklist:
- Decide from the prompt and workbook whether the answer cells must remain live formulas.
- Use full addresses or ranges such as `$A$2:$E$25`; never write bare column letters.
- Preserve relative references only where fill/drag behavior requires them.
- Generate lookup references with helpers such as `relative_row_ref("A", row)`; verify there is no malformed address like `$A2$2`.
- If target cells overlap source cells, snapshot the original source values and avoid self-referential formulas.
- Reopen with `data_only=False` and verify that every declared target cell contains the intended formula shape.

Fallback: if a formula branch cannot be made non-self-referential with workbook
evidence, leave the ambiguous target unchanged and implement a literal branch
only when the task permits final saved values.

## Cross-sheet keyed lookup protocol

For cross-sheet table lookup tasks, first determine whether the target cells
must contain live formulas or stable saved values. Do not infer that formulas
are required merely because the task resembles VLOOKUP; use formulas only when
the prompt asks for formulas, dynamic updates, drag/fill behavior, or workbook
recalculation. In both branches, build the lookup key from all workbook-visible
dimensions, such as origin, destination, equipment type, date, or category.

```python
from openpyxl import load_workbook


def read_port_volume_table(ws):
    # Generic pattern for a source table with key columns plus destination
    # headers. Adapt row/column numbers after workbook-grounded discovery.
    destination_by_col = {
        col: str(ws.cell(2, col).value).strip()
        for col in range(4, ws.max_column + 1)
        if ws.cell(2, col).value
    }
    lookup = {}
    for row in range(3, ws.max_row + 1):
        origin = str(ws.cell(row, 1).value or "").strip()
        equipment = str(ws.cell(row, 2).value or "").strip()
        if not origin or not equipment:
            continue
        for col, destination in destination_by_col.items():
            value = ws.cell(row, col).value
            if value is not None:
                lookup[(origin, equipment, destination)] = value
    return lookup


def fill_lookup_values(input_path, output_path, rate_sheet, source_sheet, target_col):
    wb = load_workbook(input_path, data_only=False)
    rates = wb[rate_sheet]
    source = wb[source_sheet]
    lookup = read_port_volume_table(source)
    for row in range(2, rates.max_row + 1):
        origin = str(rates.cell(row, 2).value or "").strip()
        destination = str(rates.cell(row, 4).value or "").strip()
        equipment = str(rates.cell(row, 5).value or "").strip()
        rates.cell(row, target_col).value = lookup.get((origin, equipment, destination))
    wb.save(output_path)
```

Verification: spot-check at least one row for each destination/header branch
and at least one repeated origin/equipment pair. If a row is wrong while the
origin and destination match, check whether a missing key dimension such as
equipment type was omitted.
"""
    if reference_name == "aggregation-scope-verification.md":
        return """# Aggregation Scope Verification

<!-- skillgradoptes-canonical-contract-v2:aggregation-scope-verification -->

## Scope-first aggregation loop

Trigger this reference when a count, sum, average, grouping, conditional
aggregation, or row-filtered computation can be either row-local or global.

Decision rule: identify the source population before computing the aggregate.
Do not restrict the scan to visible nearby rows unless workbook evidence proves
that boundary is the whole population for the requested operation.

```python
def aggregate_rows(rows, row_matches, value_from_row, mode="sum"):
    matched = [row for row in rows if row_matches(row)]
    values = [value_from_row(row) for row in matched]
    if mode == "count":
        return len(matched)
    if mode == "average":
        return sum(values) / len(values) if values else 0
    return sum(values)
```

Verification: after computing the aggregate, rerun the population selection
with a deliberately broader worksheet boundary and confirm the same source
rows are selected. If new matching rows appear, recompute using the broader
population before writing output.

Fallback: when the intended population remains ambiguous, prefer a workbook-
grounded full-table scan plus explicit row predicate over a narrow local range.
"""
    if reference_name == "target-range-hygiene.md":
        return """# Target Range Hygiene

<!-- skillgradoptes-canonical-contract-v2:target-range-hygiene -->

## Destination-first write protocol

Trigger this reference when the task gives an explicit output range, sparse
answer cells, or category totals that must be written into specific cells. Use
it especially when the destination cells overlap a source row or when category
headers repeat across a wide sheet.

Decision rule: snapshot all source values first, build the destination map
before computing or writing, then write only the declared destination cells. Do
not use computation order as the destination order. When the task explicitly
requires formulas, build those formulas from full cell coordinates or ranges
and prevent self references when target cells overlap source cells.

```python
from openpyxl.utils import get_column_letter


def numeric(value):
    if isinstance(value, str) and value.startswith("="):
        return None
    return value if isinstance(value, (int, float)) else None


def category_columns(ws, header_row, value_row, allowed_cols):
    # Return category -> numeric source values from a frozen worksheet row.
    by_category = {}
    for col in allowed_cols:
        label = ws.cell(header_row, col).value
        value = numeric(ws.cell(value_row, col).value)
        if not label or value is None:
            continue
        by_category.setdefault(str(label).strip().upper(), []).append(value)
    return by_category


def write_destination_totals(ws, output_cells, destination_to_category, by_category):
    for cell_addr in output_cells:
        category = destination_to_category[cell_addr]
        ws[cell_addr].value = sum(by_category.get(category, []))


def build_category_sum_formula(ws, header_row, value_row, output_cell, category, source_cols):
    # Use a frozen source snapshot before overwriting any target cells.
    snapshot = {
        col: ws.cell(value_row, col).value
        for col in source_cols
    }
    output_col = ws[output_cell].column
    terms = []
    for col in source_cols:
        label = ws.cell(header_row, col).value
        if str(label or "").strip().upper() != str(category).strip().upper():
            continue
        addr = f"{get_column_letter(col)}{value_row}"
        value = snapshot[col]
        if col == output_col:
            # Avoid a target formula that refers to itself after overwrite.
            if isinstance(value, (int, float)):
                terms.append(str(value))
            elif isinstance(value, str) and value.startswith("="):
                terms.append(f"({value[1:]})")
            continue
        terms.append(addr)
    return "=SUM(" + ",".join(terms) + ")" if terms else ""


def write_header_mapped_sum_formulas(ws, output_cells, header_row, value_row, source_cols):
    # Use this branch when the task explicitly asks for formulas.
    for output_cell in output_cells:
        category = str(ws.cell(header_row, ws[output_cell].column).value or "").strip()
        formula = build_category_sum_formula(
            ws, header_row, value_row, output_cell, category, source_cols,
        )
        if not formula:
            continue
        ws[output_cell].value = formula
```

Checklist:
- Define `output_cells` from the task before touching the workbook.
- If output cells overlap source cells, read all source values into Python data
  structures before the first write.
- Infer each output cell's meaning from the answer-position labels, header row,
  nearby labels, or task text; never from the order in which totals are computed.
- Exclude label columns, row-id columns, blank cells, and non-numeric text from
  numeric totals.
- For repeated measure headers such as SPEND/SALES/REVENUE/GP, build a mapping
  from measure name to all numeric source cells with that header, then map each
  destination cell to exactly one measure.
- If the task only asks for a subset of measures in a broader answer row, do
  not invent totals for the other measure slots. Preserve cells whose measure
  is not requested, or restore them from the pre-write snapshot.
- When a diagnosis says some cells should preserve first-group/source values
  while adjacent cells receive totals, encode that as two disjoint sets before
  computing: `preserve_cells` and `write_cells`.
- If the task requires formulas, formulas must use full coordinates/ranges such
  as `B3` or `B3:B20`; never write bare column letters such as `=B+F+J`.
- If the task asks for a formula, do not convert the requested target cells to
  literal totals. Use a formula branch such as `write_header_mapped_sum_formulas`
  and verify the saved formulas.
- If an output cell is also one of the source cells for its category, use the
  pre-write snapshot for that old value and do not create a self-referential
  formula.
- Never clear an entire source row, source column, or worksheet to make room
  for outputs. Replace only the declared output cells.

Verification: after saving, reopen the workbook and read back exactly the
declared destination cells. Confirm that every destination cell was written
once, formulas use full references when formulas are required, and no source
cell or neighboring answer slot was overwritten.

Fallback: if the category-to-cell mapping is ambiguous, do not write guesses.
Rederive the map from workbook headers, answer-position text, and neighboring
labels. If a target cell's category is still unknown, leave it unchanged and
document the unresolved mapping in `solution.py` rather than overwriting a
source cell.
"""
    title = label.title()
    return f"""# {title}

<!-- skillgradoptes-canonical-contract-v2:{_safe_anchor_slug(reference_name)} -->

## Evidence-guided verification loop

Trigger this reference when `{label}` affects the workbook output and the
solution needs a repeatable check rather than a one-off edit.

Decision rule: derive the operation from workbook-visible evidence, write only
target cells, and run a post-save read-back check over those targets.

```python
from openpyxl import load_workbook


def verify_target_cells(output_path, target_cells, accepts_value):
    wb = load_workbook(output_path, data_only=False)
    ws = wb.active
    failures = []
    for addr in target_cells:
        value = ws[addr].value
        if not accepts_value(value):
            failures.append(addr)
    if failures:
        raise ValueError(f"target-cell verification failed for {{failures}}")
```

Verification: if read-back fails, return to workbook evidence and repair the
operation branch before writing again. Do not add unrelated workflow rules.

Fallback: if the mechanism is not reproducible across tasks, keep it out of
L2 and treat it as a local implementation detail.
"""


def _canonical_contract_marker(content: str) -> str:
    match = re.search(r"<!--\s*skillgradoptes-canonical-contract-v2:[^>]+-->", content)
    return match.group(0) if match else ""


def _reference_has_closed_loop_contract(text: str) -> bool:
    """Return true when an existing L3 already has the required durable shape."""
    lower = text.lower()
    has_trigger = bool(re.search(r"(?im)^(##\s*)?trigger\b|trigger\s*:", text))
    has_decision = bool(
        re.search(r"(?im)^(##\s*)?(decision rule|decision|correct general approach)\b", text)
        or "decision rule:" in lower
        or "correct general approach:" in lower
    )
    has_code = "```python" in lower or "runnable pattern" in lower
    has_verification = "verification" in lower or "verify" in lower or "read-back" in lower
    has_fallback = "fallback" in lower or "on mismatch" in lower
    return has_trigger and has_decision and has_code and has_verification and has_fallback


def _strip_reference_h1(content: str) -> str:
    lines = content.strip().splitlines()
    if lines and lines[0].lstrip().startswith("# "):
        return "\n".join(lines[1:]).strip()
    return content.strip()


def _append_reference_contract(reference_path: Path, content: str) -> bool:
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    if not reference_path.exists():
        reference_path.write_text(content.rstrip() + "\n", encoding="utf-8")
        return True
    text = reference_path.read_text(encoding="utf-8", errors="replace")
    canonical_marker = _canonical_contract_marker(content)
    if canonical_marker and canonical_marker in text:
        return False
    if canonical_marker:
        # Generic contracts are only a fallback for missing or weak references.
        # Do not overwrite a substantive L3 written by the patcher; that loses
        # the actual pattern remedy while leaving a superficially healthy file.
        if "## Evidence-guided verification loop" in content and _reference_has_closed_loop_contract(text):
            return False
        contract_body = _strip_reference_h1(content)
        marker = "## Closed-loop literalization protocol"
        if "Aggregation Scope Verification" in content:
            marker = "## Scope-first aggregation loop"
        elif "Destination-first write protocol" in content:
            marker = "## Destination-first write protocol"
        elif "## Evidence-guided verification loop" in content:
            marker = "## Evidence-guided verification loop"
        if marker in text:
            return False
        insert_at = 0
        frontmatter = re.match(r"\A---\n.*?\n---\n", text, flags=re.S)
        if frontmatter:
            insert_at = frontmatter.end()
        h1 = re.search(r"(?m)^#\s+.+$", text[insert_at:])
        if h1:
            insert_at = insert_at + h1.end()
        if insert_at:
            new_text = text[:insert_at].rstrip() + "\n\n" + contract_body.rstrip() + "\n\n" + text[insert_at:].lstrip()
        else:
            new_text = text.rstrip() + "\n\n" + contract_body.rstrip()
        reference_path.write_text(new_text.rstrip() + "\n", encoding="utf-8")
        return True
    marker = "## Closed-loop literalization protocol"
    if "Aggregation Scope Verification" in content:
        marker = "## Scope-first aggregation loop"
    elif "Destination-first write protocol" in content:
        marker = "## Destination-first write protocol"
    elif "## Evidence-guided verification loop" in content:
        marker = "## Evidence-guided verification loop"
    if marker in text and not canonical_marker:
        return False
    insert_at = 0
    frontmatter = re.match(r"\A---\n.*?\n---\n", text, flags=re.S)
    if frontmatter:
        insert_at = frontmatter.end()
    h1 = re.search(r"(?m)^#\s+.+$", text[insert_at:])
    if h1:
        insert_at = insert_at + h1.end()
    if insert_at:
        new_text = text[:insert_at].rstrip() + "\n\n" + content.rstrip() + "\n\n" + text[insert_at:].lstrip()
    else:
        new_text = content.rstrip() + "\n\n" + text.lstrip()
    reference_path.write_text(new_text.rstrip() + "\n", encoding="utf-8")
    return True


def _is_generic_canonical_reference_only(text: str) -> bool:
    lower = text.lower()
    h2_count = len(re.findall(r"(?m)^##\s+", text))
    has_native_l3_contract = bool(
        re.search(r"(?im)^trigger\s*:", text)
        or re.search(r"(?im)^##\s+trigger\b", text)
        or re.search(r"(?im)^##\s+runnable pattern\b", text)
        or re.search(r"(?im)^##\s+decision rule\b", text)
    )
    return (
        "skillgradoptes-canonical-contract-v2:" in lower
        and "## evidence-guided verification loop" in lower
        and "def verify_target_cells" in text
        and h2_count <= 1
        and not has_native_l3_contract
    )


def _sanitize_l3_health_text(text: str) -> tuple[str, list[str]]:
    """Generalize target-facing L3 wording without removing the remedy body."""
    replacements = [
        (r"\bprint\s+value\s+frequencies\b", "return value frequencies"),
        (r"\bprint\s+value\s+frequency\b", "return value frequency"),
        (r"\bprint\s+the\s+value\s+frequencies\b", "return the value frequencies"),
        (r"\bprint\s+the\s+value\s+frequency\b", "return the value frequency"),
        (r"\bexpected\s+outputs\b", "required outputs"),
        (r"\bexpected\s+output\b", "required output"),
        (r"\bexpected\s+grader\s+outputs\b", "required grader outputs"),
        (r"\bexpected\s+grader\s+output\b", "required grader output"),
        (r"\bexpected\s+answers\b", "required answers"),
        (r"\bexpected\s+answer\b", "required answer"),
        (r"\bexpected\s+values\b", "required values"),
        (r"\bexpected\s+value\b", "required value"),
        (r"\bexpected\s+results\b", "required results"),
        (r"\bexpected\s+result\b", "required result"),
        (r"\bexpected\s+cells\b", "target cells"),
        (r"\bexpected\s+cell\b", "target cell"),
        (r"\bactual\s+outputs\b", "observed outputs"),
        (r"\bactual\s+output\b", "observed output"),
        (r"\bactual\s+cells\b", "observed cells"),
        (r"\bactual\s+cell\b", "observed cell"),
        (r"\bactual\s+values\b", "observed values"),
        (r"\bactual\s+value\b", "observed value"),
        (r"\bgot\s+outputs\b", "observed outputs"),
        (r"\bgot\s+output\b", "observed output"),
        (r"\bgot\s+values\b", "observed values"),
        (r"\bgot\s+value\b", "observed value"),
        (r"\bknown\s+expected\b", "known required"),
        (r"\banswer\s+key\b", "workbook evidence"),
        (r"\bexpected_cells\b", "target_cells"),
        (r"\bexpected_cell\b", "target_cell"),
        (r"\bcell_to_expected_value\b", "cell_to_required_value"),
        (r"\bexpected_values\b", "required_values"),
        (r"\bexpected_value\b", "required_value"),
        (r"\bexpected_results\b", "required_results"),
        (r"\bexpected_result\b", "required_result"),
        (r"\bexpected_outputs\b", "required_outputs"),
        (r"\bexpected_output\b", "required_output"),
        (r"\bactual_cells\b", "observed_cells"),
        (r"\bactual_cell\b", "observed_cell"),
        (r"\bactual_values\b", "observed_values"),
        (r"\bactual_value\b", "observed_value"),
        (r"\bactual_results\b", "observed_results"),
        (r"\bactual_result\b", "observed_result"),
        (r"\bgot_values\b", "observed_values"),
        (r"\bgot_value\b", "observed_value"),
        (r"\bexpected[-\s]+vs\.?[-\s]+actual\b", "required-versus-observed"),
        (r"\bdiagnosis\s+(?:suggests|showed|shows|indicates)\b", "the verification branch indicates"),
        (r"\bdiagnoser\s+(?:suggests|showed|shows|indicates)\b", "the verification branch indicates"),
        (r"\bexpected\b", "required_value"),
        (r"\bactual\b", "observed_value"),
        (r"\bgot\b", "observed_value"),
    ]
    changed: list[str] = []
    new_text = text
    for pattern, repl in replacements:
        updated = re.sub(pattern, repl, new_text, flags=re.I)
        if updated != new_text:
            changed.append(pattern)
            new_text = updated
    for pattern, repl in [
        (r"\bexpected\s*=", "required_value ="),
        (r"\bexpected\s*:", "required_value:"),
        (r"\bactual\s*=", "observed_value ="),
        (r"\bactual\s*:", "observed_value:"),
        (r"\bgot\s*=", "observed_value ="),
        (r"\bgot\s*:", "observed_value:"),
    ]:
        updated = re.sub(pattern, repl, new_text, flags=re.I)
        if updated != new_text:
            changed.append(pattern)
            new_text = updated
    return new_text, sorted(set(changed))


def _materialization_text_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _materialized_term_present(term: str, text: str) -> bool:
    term_lower = str(term or "").lower()
    text_lower = str(text or "").lower()
    term_key = _materialization_text_key(term_lower)
    text_key = _materialization_text_key(text_lower)
    if term_key and term_key in text_key:
        return True
    if "frequency" in term_lower:
        return "frequency" in text_lower and (
            "analysis" in text_lower
            or "counter" in text_lower
            or "freq" in text_lower
        )
    if term_key == "blankzeroplaceholder":
        return (
            "zero placeholder" in text_lower
            or ("empty string" in text_lower and "numeric zero" in text_lower)
            or ("0:00:00" in text_lower and "zero" in text_lower)
        )
    if term_key == "typedzero":
        return "typed zero" in text_lower or "numeric zero" in text_lower or "zero time" in text_lower
    if term_key == "typeddefault":
        return "typed default" in text_lower or "default zero" in text_lower
    return False


def _claimed_materialized_terms(patch_output: str) -> list[str]:
    """Extract strong remedy terms the patcher claims should appear in L3."""
    text = str(patch_output or "")[-12000:]
    terms: list[str] = []
    ignored = {
        "verify_target_cells",
        "load_workbook",
        "print",
        "range",
        "len",
        "str",
        "int",
        "float",
        "dict",
        "list",
        "set",
    }
    for match in re.finditer(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", text):
        term = match.group(1)
        if term not in ignored and term not in terms:
            terms.append(term)
    phrase_patterns = [
        r"\bAmbiguous-Relation Resolution\b",
        r"\btyped[- ]zero\b",
        r"\btyped[- ]default\b",
        r"\bfrequency analysis\b",
        r"\bper-row uniqueness\b",
        r"\bblank-zero-placeholder\b",
    ]
    for pattern in phrase_patterns:
        for match in re.finditer(pattern, text, flags=re.I):
            term = match.group(0)
            if term not in terms:
                terms.append(term)
    return terms


def _audit_candidate_materialization(
    *,
    skill_root: Path,
    target: EvolutionPatternTarget,
    candidate_dir: Path,
    patch_output: str,
    primary_patch_files_changed: list[str],
    fallback_patch_applied: bool,
) -> dict[str, Any]:
    """Verify that a patcher's claimed target-reference remedy survived post-processing."""
    skill_dir = skill_root / "xlsx"
    canonical_name = _target_reference_name(target)
    reference_rel = f"references/{canonical_name}"
    reference_path = skill_dir / reference_rel
    text = reference_path.read_text(encoding="utf-8", errors="replace") if reference_path.exists() else ""
    patch_text = str(patch_output or "")
    patcher_targeted_reference = (
        reference_rel in primary_patch_files_changed
        or reference_rel in patch_text
        or canonical_name in patch_text
    )
    issues: list[dict[str, Any]] = []
    if not reference_path.exists():
        issues.append(
            {
                "code": "target_reference_missing",
                "message": f"target reference {reference_rel} is missing after package materialization",
            }
        )
    elif patcher_targeted_reference and not fallback_patch_applied:
        if _is_generic_canonical_reference_only(text):
            issues.append(
                {
                    "code": "generic_canonical_overwrite",
                    "message": (
                        "target reference only contains the generic Evidence-guided "
                        "verification loop; substantive patcher remedy did not survive"
                    ),
                }
            )
        claimed_terms = _claimed_materialized_terms(patch_text)
        missing_terms = [
            term for term in claimed_terms
            if not _materialized_term_present(term, text)
        ]
        if claimed_terms and len(missing_terms) == len(claimed_terms):
            issues.append(
                {
                    "code": "claimed_mechanism_missing",
                    "message": "patcher claimed remedy terms that are absent from the final target reference",
                    "claimed_terms": claimed_terms[:12],
                    "missing_terms": missing_terms[:12],
                }
            )
    report = {
        "ok": not issues,
        "target_reference": reference_rel,
        "target_reference_exists": reference_path.exists(),
        "fallback_patch_applied": bool(fallback_patch_applied),
        "patcher_targeted_reference": bool(patcher_targeted_reference),
        "reference_chars": len(text),
        "generic_canonical_only": bool(text and _is_generic_canonical_reference_only(text)),
        "claimed_terms": _claimed_materialized_terms(patch_text),
        "issues": issues,
    }
    _write_workspace(candidate_dir / "materialization_audit.json", report)
    (candidate_dir / "materialization_audit.md").write_text(
        "\n".join(
            [
                "# Candidate Materialization Audit",
                "",
                f"- ok: `{report['ok']}`",
                f"- target_reference: `{reference_rel}`",
                f"- patcher_targeted_reference: `{report['patcher_targeted_reference']}`",
                f"- fallback_patch_applied: `{report['fallback_patch_applied']}`",
                f"- generic_canonical_only: `{report['generic_canonical_only']}`",
                f"- claimed_terms: `{report['claimed_terms']}`",
                f"- issues: `{issues}`",
            ]
        ).rstrip() + "\n",
        encoding="utf-8",
    )
    return report


def _selected_external_unit_ids(payload: dict[str, Any] | None) -> list[str]:
    ids: list[str] = []
    for block in (payload or {}).get("matched", []):
        for unit_id in block.get("unit_ids", []):
            if unit_id and unit_id not in ids:
                ids.append(str(unit_id))
    return ids


def _dynamic_external_unit_ids(
    payload: dict[str, Any] | None,
    *,
    dynamic_index_path: Path | None = None,
) -> list[str]:
    ids: list[str] = []
    dynamic_index_ids: set[str] = set()
    if dynamic_index_path is not None and dynamic_index_path.exists():
        try:
            dynamic_payload = json.loads(dynamic_index_path.read_text(encoding="utf-8"))
        except Exception:
            dynamic_payload = {}
        for unit in dynamic_payload.get("units") or []:
            if isinstance(unit, dict) and unit.get("dynamic"):
                unit_id = str(unit.get("unit_id") or "")
                if unit_id:
                    dynamic_index_ids.add(unit_id)
    for block in (payload or {}).get("matched", []):
        for unit_id_raw in block.get("unit_ids", []) or []:
            unit_id = str(unit_id_raw or "")
            if unit_id and unit_id in dynamic_index_ids and unit_id not in ids:
                ids.append(unit_id)
        for unit in block.get("units", []) or []:
            if not isinstance(unit, dict) or not unit.get("dynamic"):
                continue
            unit_id = str(unit.get("unit_id") or "")
            if unit_id and unit_id not in ids:
                ids.append(unit_id)
    return ids


def _dynamic_external_iteration_summary(
    candidates: list[dict[str, Any]],
    *,
    enabled: bool,
) -> dict[str, Any]:
    records = [
        (candidate.get("external_knowledge") or {}).get("dynamic") or {}
        for candidate in candidates
    ]
    return {
        "enabled": bool(enabled),
        "candidate_count": len(records),
        "enabled_candidate_count": sum(1 for record in records if record.get("enabled")),
        "triggered_count": sum(int(record.get("trigger_count") or 0) for record in records),
        "coverage_trigger_count": sum(
            1 for record in records if record.get("triggered_by") == "coverage"
        ),
        "retriever_request_trigger_count": sum(
            1 for record in records if record.get("triggered_by") == "retriever_request"
        ),
        "retrieval_refresh_count": sum(
            int(record.get("retrieval_refresh_count") or 0) for record in records
        ),
        "candidate_participation_count": sum(
            1 for record in records if record.get("participated_in_candidate")
        ),
    }


def _write_combined_knowledge_index(
    *,
    static_index_path: Path,
    dynamic_index_path: Path,
    output_path: Path,
) -> Path:
    payload = load_combined_knowledge_index(static_index_path, dynamic_index_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def _apply_candidate_fallback_patch(
    *,
    skill_root: Path,
    target: EvolutionPatternTarget,
    candidate_dir: Path,
    external_payload: dict[str, Any] | None,
) -> str:
    """Create a conservative package candidate when the LLM patcher times out.

    The fallback is intentionally narrow: it writes one L3 verification
    contract plus one L2 pointer for the current pattern target, then the normal
    package-health and evaluation path decides whether the candidate survives.
    """
    skill_dir = skill_root / "xlsx"
    skill_path = skill_dir / "SKILL.md"
    refs_dir = skill_dir / "references"
    reference_name = _target_reference_name(target)
    reference_path = refs_dir / reference_name
    trigger = _neutral_mechanism_text(target.label)
    skip = "the task does not require this mechanism"
    changed: list[str] = []
    if _append_reference_contract(reference_path, _reference_content(reference_name, target)):
        changed.append(f"references/{reference_name}")
    if _insert_reference_pointer(
        skill_path,
        reference_name=reference_name,
        trigger=trigger,
        skip=skip,
    ):
        changed.append("SKILL.md")
    unit_ids = _selected_external_unit_ids(external_payload)
    report = {
        "fallback_type": "candidate_timeout_or_empty_patch",
        "target": target.to_dict(),
        "reference_name": reference_name,
        "changed_files": changed,
        "external_unit_ids_seen": unit_ids,
    }
    _write_workspace(candidate_dir / "fallback_patch.json", report)
    lines = [
        "[FALLBACK PATCH] deterministic candidate fallback applied",
        f"pattern_or_merge_target: {target.pattern_id}",
        f"files_changed: {changed}",
        "why_not_single_task_patch: updates one reusable pattern anchor with a "
        "closed-loop L3 contract and one L2 trigger pointer.",
        "external_units_used: []",
        f"external_units_ignored: {unit_ids}",
        "ignore_reason: already_covered",
        "external_knowledge_effect: none",
    ]
    (candidate_dir / "fallback_patch.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def _strip_l2_pollution(text: str, examples: list[str]) -> tuple[str, list[str]]:
    """Remove target-facing L2 details that should live in references/*.md."""
    removed: list[str] = []
    stripped_lines: list[str] = []
    in_code_block = False
    code_block: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("```"):
            code_block.append(line)
            if in_code_block:
                removed.append("fenced_code_block")
                code_block = []
                in_code_block = False
            else:
                in_code_block = True
            continue
        if in_code_block:
            code_block.append(line)
            continue
        if any(example and example in line for example in examples):
            removed.extend(example for example in examples if example and example in line)
            continue
        stripped_lines.append(line)
    if code_block:
        removed.append("unterminated_fenced_code_block")
    cleaned = "\n".join(stripped_lines).rstrip() + "\n"
    return cleaned, sorted(set(removed))


def _repair_skill_frontmatter(text: str) -> tuple[str, bool]:
    stripped = text.lstrip()
    if stripped.startswith("---\n"):
        return text, False
    if stripped.startswith("name:"):
        return "---\n" + stripped, True
    default = (
        "---\n"
        "name: xlsx\n"
        "description: Solve spreadsheet editing tasks with workbook-grounded Python and closed-loop verification.\n"
        "---\n\n"
    )
    return default + stripped, True


def _apply_candidate_health_fallback_patch(
    *,
    skill_root: Path,
    target: EvolutionPatternTarget,
    candidate_dir: Path,
    health: dict[str, Any],
    patcher_changed_files: list[str],
    include_target_reference: bool = True,
) -> str:
    """Repair L3-only candidate health failures with a conservative contract.

    This does not try to launder unsafe L2 edits. It only repairs failure modes
    where the patcher attempted an L3 move but left broken code, missing
    trigger/verification/fallback pieces, an orphan reference, or diagnosis
    wording that can be replaced by a neutral mechanism contract.
    """
    issues = list(health.get("issues", []) or [])
    fatal_types = {
        str(issue.get("type") or "")
        for issue in issues
        if str(issue.get("severity") or "fatal") == "fatal"
    }
    repairable = {
        "invalid_frontmatter",
        "l3_code_unresolved_symbol",
        "l3_code_syntax_error",
        "l3_placeholder_code",
        "l3_incomplete_contract",
        "l3_expected_actual_diagnosis_leakage",
        "l3_task_specific_example_literal",
        "l3_debug_probe_instruction",
        "orphan_reference",
    }
    l2_cleanable = {
        "l2_debug_probe_code",
        "l2_formula_literal_detail",
        "l2_runtime_api_pitfall_detail",
        "l2_task_specific_coordinates",
        "l2_expected_actual_leakage",
    }
    if not fatal_types or not fatal_types.issubset(repairable | l2_cleanable):
        return ""
    skill_dir = skill_root / "xlsx"
    skill_path = skill_dir / "SKILL.md"
    refs_dir = skill_dir / "references"
    reference_name = _target_reference_name(target)
    reference_names = {reference_name} if include_target_reference else set()
    for issue in issues:
        issue_path = str(issue.get("path") or "")
        if issue_path.startswith("references/") and issue_path.endswith(".md"):
            reference_names.add(Path(issue_path).name)
    target_reference_path = f"references/{reference_name}"
    target_reference_changed = target_reference_path in set(patcher_changed_files or [])
    target_reference_has_fatal = any(
        str(issue.get("path") or "") == target_reference_path
        and str(issue.get("severity") or "fatal") == "fatal"
        for issue in issues
    )
    skill_md_changed = "SKILL.md" in set(patcher_changed_files or [])
    if fatal_types & l2_cleanable and not (
        target_reference_changed
        or target_reference_has_fatal
        or (not include_target_reference and skill_md_changed)
    ):
        return ""
    trigger = _neutral_mechanism_text(target.label)
    changed: list[str] = []
    l2_removed_examples: list[str] = []
    if "invalid_frontmatter" in fatal_types and skill_path.exists():
        text = skill_path.read_text(encoding="utf-8", errors="replace")
        repaired, repaired_frontmatter = _repair_skill_frontmatter(text)
        if repaired_frontmatter:
            skill_path.write_text(repaired, encoding="utf-8")
            changed.append("SKILL.md")
    if fatal_types & l2_cleanable and skill_path.exists():
        text = skill_path.read_text(encoding="utf-8", errors="replace")
        examples = [
            str(example)
            for issue in issues
            if str(issue.get("type") or "") in l2_cleanable
            for example in (issue.get("examples") or [])
            if str(example)
        ]
        cleanable_keywords = {
            "l2_debug_probe_code": ["print(", "ws.max_row", "ws.max_column"],
            "l2_formula_literal_detail": ["=SUM(", "=INDEX(", "=MATCH(", "=VLOOKUP(", "=XLOOKUP("],
            "l2_runtime_api_pitfall_detail": [".value on tuple", "iter_rows tuple"],
            "l2_task_specific_coordinates": [],
            "l2_expected_actual_leakage": ["expected=", "got=", "actual="],
        }
        for issue in issues:
            issue_type = str(issue.get("type") or "")
            if issue_type in l2_cleanable:
                examples.extend(cleanable_keywords.get(issue_type, []))
        if examples:
            cleaned, removed = _strip_l2_pollution(text, examples)
            l2_removed_examples.extend(removed)
            if cleaned != text:
                skill_path.write_text(cleaned, encoding="utf-8")
                changed.append("SKILL.md")
    for ref_name in sorted(reference_names):
        reference_path = refs_dir / ref_name
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        if reference_path.exists():
            existing = reference_path.read_text(encoding="utf-8", errors="replace")
            repaired, sanitized_patterns = _sanitize_l3_health_text(existing)
            if repaired != existing:
                reference_path.write_text(repaired.rstrip() + "\n", encoding="utf-8")
                changed.append(f"references/{ref_name}")
                l2_removed_examples.extend(sanitized_patterns)
            if _reference_has_closed_loop_contract(
                reference_path.read_text(encoding="utf-8", errors="replace")
            ):
                # Existing substantive L3 content should survive health repair.
                # Generic contracts may only fill missing structure; they must
                # not replace the patcher's actual mechanism.
                pass
            elif _append_reference_contract(reference_path, _reference_content(ref_name, target)):
                changed.append(f"references/{ref_name}")
        else:
            reference_path.write_text(
                _reference_content(ref_name, target).rstrip() + "\n",
                encoding="utf-8",
            )
            changed.append(f"references/{ref_name}")
        if _insert_reference_pointer(
            skill_path,
            reference_name=ref_name,
            trigger=trigger,
            skip="that workbook mechanism is absent",
        ):
            changed.append("SKILL.md")
    if not changed:
        return ""
    report = {
        "fallback_type": "candidate_l3_health_repair",
        "target": target.to_dict(),
        "reference_name": reference_name,
        "repaired_reference_names": sorted(reference_names),
        "repair_scope": "target_canonical_reference_only",
        "repaired_health_issue_types": sorted(fatal_types),
        "l2_removed_examples": sorted(set(l2_removed_examples)),
        "changed_files": sorted(set(changed)),
    }
    _write_workspace(candidate_dir / "health_fallback_patch.json", report)
    lines = [
        "[FALLBACK PATCH] deterministic L3 health repair applied",
        f"pattern_or_merge_target: {target.pattern_id}",
        f"files_changed: {sorted(set(changed))}",
        "why_not_single_task_patch: repairs the target pattern with a reusable, "
        "self-contained L3 contract after the generated candidate failed package health.",
        "external_units_used: []",
        "external_units_ignored: []",
        "ignore_reason: already_covered",
        "external_knowledge_effect: none",
    ]
    (candidate_dir / "health_fallback_patch.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8",
    )
    return "\n".join(lines)


def _package_health_repair_target(strategy: str) -> EvolutionPatternTarget:
    strategy_key = str(strategy or "package-health-repair").lower()
    if any(term in strategy_key for term in ("merge", "survivor", "repair")):
        label = "corresponding workbook mechanism"
    else:
        label = strategy.replace("_", " ").replace("-", " ").strip().title() or "workbook mechanism"
    anchor = _safe_anchor_slug(strategy or "package-health-repair")
    return EvolutionPatternTarget(
        index=0,
        pattern_id=anchor,
        label=label,
        anchor=anchor,
        kind="package_health_repair",
        source="deterministic_health_fallback",
    )


def _apply_deterministic_package_health_repair(
    *,
    skill_root: Path,
    work_dir: Path,
    health: dict[str, Any],
    health_path: Path,
    parent_fatal: int,
    patcher_changed_files: list[str],
    target: EvolutionPatternTarget,
    include_target_reference: bool,
    marker: str,
) -> tuple[dict[str, Any], str, bool]:
    """Apply deterministic package-health cleanup for merge/repair products.

    Candidate generation has a richer health-repair branch; merge products and
    constrained repairs still need the same low-risk structural cleanup for
    orphan L3 pointers, target-facing diagnosis wording, L2 pollution, and
    missing imports. This helper deliberately does not invent a new mechanism:
    when include_target_reference is false, it only touches files named by the
    package-health report plus generic dedupe/import repairs.
    """
    if not (
        has_fatal_health_issues(health.get("issues", []))
        and int(health.get("fatal_count", 0) or 0) > parent_fatal
    ):
        return health, "", False
    repair_output = _apply_candidate_health_fallback_patch(
        skill_root=skill_root,
        target=target,
        candidate_dir=work_dir,
        health=health,
        patcher_changed_files=patcher_changed_files,
        include_target_reference=include_target_reference,
    )
    if not repair_output:
        return health, "", False
    chunks = [f"[{marker}]", repair_output]
    health = write_package_health_report(skill_root / "xlsx", health_path)
    dedupe_report = dedupe_l2_reference_pointers(
        skill_root / "xlsx",
        work_dir / "l2_pointer_dedupe_after_deterministic_health.json",
    )
    if dedupe_report.get("changed"):
        chunks.append("[L2 POINTER DEDUPE AFTER DETERMINISTIC HEALTH] SKILL.md")
        health = write_package_health_report(skill_root / "xlsx", health_path)
    import_repair = repair_l3_common_imports(
        skill_root / "xlsx",
        work_dir / "l3_common_import_repair_after_deterministic_health.json",
    )
    if import_repair.get("changed"):
        chunks.append(
            "[L3 COMMON IMPORT REPAIR AFTER DETERMINISTIC HEALTH] "
            + ", ".join(import_repair.get("changed_files") or [])
        )
        health = write_package_health_report(skill_root / "xlsx", health_path)
    return health, "\n".join(chunks), True


def _collect_reference_pointer_lines(skill_path: Path) -> list[str]:
    if not skill_path.exists():
        return []
    lines: list[str] = []
    for line in skill_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if "references/" in stripped.lower() and stripped not in lines:
            lines.append(stripped if stripped.startswith("-") else f"- {stripped}")
    return lines


def _canonical_reference_name_for_merge(ref_name: str) -> str:
    name = Path(ref_name).name
    if name in {
        "aggregation-to-wrong-cells.md",
        "wrong-cell-mapping.md",
        "destination-mapping.md",
        "target-cell-destination-mapping.md",
        "assignment-to-wrong-target-cells.md",
    }:
        return "target-range-hygiene.md"
    if name in {
        "formula-cell-evaluation.md",
        "formula-generated-result-mismatch.md",
        "unevaluated-formula-cells-treated-as-strings.md",
        "literal-vs-formula-output.md",
    }:
        return "formula-vs-literal-output.md"
    if name in {"live-formula-delivery.md", "direct-assignment-without-formula.md"}:
        return "formula-vs-direct-assignment.md"
    return name


def _apply_survivor_merge_fallback(
    *,
    merge_skills_dir: Path,
    survivors: list[dict[str, Any]],
    merge_dir: Path,
) -> str:
    """Best-effort deterministic merge of already-scored survivor package edits."""
    skill_dir = merge_skills_dir / "xlsx"
    skill_path = skill_dir / "SKILL.md"
    refs_dir = skill_dir / "references"
    changed: list[str] = []
    merged_survivors: list[int] = []

    # Preserve the strongest scored package as the merge base.  Starting from
    # parent and appending the best survivor as a later branch can bury the
    # strongest contract behind weaker parent wording.
    remaining_survivors = list(survivors)
    if remaining_survivors:
        best = remaining_survivors.pop(0)
        best_root = Path(str(best.get("skill_dir") or "")) / "xlsx"
        if best_root.exists():
            if skill_dir.exists():
                shutil.rmtree(skill_dir)
            skill_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(best_root, skill_dir)
            _remove_optimizer_sidecar_files(merge_skills_dir, merge_dir / "optimizer_sidecar_cleanup.json")
            skill_path = skill_dir / "SKILL.md"
            refs_dir = skill_dir / "references"
            merged_survivors.append(int(best.get("index", -1)))
            changed.extend(str(item) for item in (best.get("changed_files") or []))

    skipped_conflicts: list[dict[str, Any]] = []
    for survivor in remaining_survivors:
        survivor_root = Path(str(survivor.get("skill_dir") or "")) / "xlsx"
        if not survivor_root.exists():
            continue
        merged_survivors.append(int(survivor.get("index", -1)))
        pointer_ref_names: list[str] = []
        for pointer in _collect_reference_pointer_lines(survivor_root / "SKILL.md"):
            match = re.search(r"references/([^`\s)]+\.md)", pointer)
            if not match:
                continue
            ref_name = _canonical_reference_name_for_merge(match.group(1))
            if ref_name not in pointer_ref_names:
                pointer_ref_names.append(ref_name)
        survivor_refs = survivor_root / "references"
        if not survivor_refs.exists():
            continue
        copied_ref_names: set[str] = set()
        for src_ref in sorted(survivor_refs.glob("*.md")):
            dest_ref = refs_dir / _canonical_reference_name_for_merge(src_ref.name)
            src_text = src_ref.read_text(encoding="utf-8", errors="replace")
            if not dest_ref.exists():
                dest_ref.parent.mkdir(parents=True, exist_ok=True)
                dest_ref.write_text(src_text, encoding="utf-8")
                changed.append(f"references/{dest_ref.name}")
                copied_ref_names.add(dest_ref.name)
                continue
            dest_text = dest_ref.read_text(encoding="utf-8", errors="replace")
            if dest_text == src_text or src_text in dest_text:
                continue
            skipped_conflicts.append(
                {
                    "survivor_index": int(survivor.get("index", -1)),
                    "reference": f"references/{dest_ref.name}",
                    "reason": "canonical_reference_exists_in_base_survivor",
                }
            )
        for ref_name in pointer_ref_names:
            if ref_name not in copied_ref_names:
                continue
            if _insert_reference_pointer(
                skill_path,
                reference_name=ref_name,
                trigger="the corresponding workbook mechanism appears",
                skip="that workbook mechanism is absent",
            ):
                changed.append("SKILL.md")
    cleanup_report = _remove_optimizer_sidecar_files(
        merge_skills_dir,
        merge_dir / "optimizer_sidecar_cleanup_after_merge.json",
    )
    if cleanup_report.get("removed_files"):
        changed.extend(str(item) for item in cleanup_report.get("removed_files") or [])
    changed = sorted(set(changed))
    report = {
        "fallback_type": "survivor_merge_timeout_or_empty_patch",
        "merged_survivor_indices": merged_survivors,
        "changed_files": changed,
        "skipped_conflicting_references": skipped_conflicts,
    }
    _write_workspace(merge_dir / "merge_fallback.json", report)
    lines = [
        "[FALLBACK PATCH] deterministic survivor merge fallback applied",
        "pattern_or_merge_target: merge_survivor_patterns",
        f"files_changed: {changed}",
        "why_not_single_task_patch: combines already-scored survivor package "
        "edits without adding new unsupported mechanisms.",
        "external_units_used: []",
        "external_units_ignored: []",
        "ignore_reason: already_covered",
        "external_knowledge_effect: none",
    ]
    (merge_dir / "merge_fallback.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def _score_assessments(assessments: list[dict[str, Any]]) -> tuple[float, float]:
    if not assessments:
        return 0.0, 0.0
    hard = sum(1 for item in assessments if item.get("is_correct")) / len(assessments)
    soft = sum(_assessment_accuracy(item) for item in assessments) / len(assessments)
    return round(hard, 6), round(soft, 6)


def _score_at_least(candidate: tuple[float, float], baseline: tuple[float, float]) -> bool:
    """Return true when candidate is no worse than baseline by hard, then soft."""
    hard, soft = candidate
    base_hard, base_soft = baseline
    if hard > base_hard:
        return True
    if hard < base_hard:
        return False
    return soft + 1e-9 >= base_soft


def _score_below(candidate: tuple[float, float], baseline: tuple[float, float]) -> bool:
    return not _score_at_least(candidate, baseline)


def _record_score_tuple(record: dict[str, Any], *, default: float = -1.0) -> tuple[float, float]:
    hard = record.get("hard")
    soft = record.get("soft")
    return (
        float(hard if hard is not None else default),
        float(soft if soft is not None else default),
    )


def _assessment_accuracy(item: dict[str, Any]) -> float:
    accuracy = item.get("accuracy")
    if isinstance(accuracy, dict):
        value = accuracy.get("accuracy", 0.0)
    else:
        value = accuracy
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _assessment_task_id(item: dict[str, Any]) -> str:
    example = item.get("example") if isinstance(item.get("example"), dict) else {}
    return str(item.get("id") or item.get("task_id") or example.get("id") or "").strip()


def _filter_assessments_by_ids(
    assessments: list[dict[str, Any]],
    task_ids: list[str],
) -> list[dict[str, Any]]:
    wanted = {str(task_id).strip() for task_id in task_ids if str(task_id).strip()}
    if not wanted:
        return []
    return [item for item in assessments if _assessment_task_id(item) in wanted]


def _evaluate_fn_accepts_task_ids(fn: EvaluateCandidateFn) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    positional = 0
    for param in signature.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.kind in {
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        }:
            positional += 1
    return positional >= 4


async def _call_evaluate_candidate(
    evaluate_candidate_fn: EvaluateCandidateFn,
    skill_root: Path,
    workdir: Path,
    round_num: int,
    *,
    task_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    if task_ids and _evaluate_fn_accepts_task_ids(evaluate_candidate_fn):
        return await evaluate_candidate_fn(skill_root, workdir, round_num, task_ids)
    return await evaluate_candidate_fn(skill_root, workdir, round_num)


def _read_assessments(path: Path | str | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    path = Path(path)
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _candidate_eval_assessments(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    return _read_assessments(candidate.get("eval_assessments_path"))


def _selected_current_assessments(
    *,
    selected_source: str,
    parent_assessments: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    merge_record: dict[str, Any],
) -> list[dict[str, Any]]:
    if selected_source == "parent_no_survivor":
        return list(parent_assessments)
    survivor_match = re.match(r"^(?:fallback_)?survivor:(\d+)$", selected_source or "")
    if survivor_match:
        wanted = int(survivor_match.group(1))
        for candidate in candidates:
            if int(candidate.get("index", -1) or -1) == wanted:
                assessments = _candidate_eval_assessments(candidate)
                return assessments or list(parent_assessments)
    if selected_source == "merged_survivors":
        assessments = _read_assessments(merge_record.get("eval_assessments_path"))
        return assessments or list(parent_assessments)
    return list(parent_assessments)


def _extra_target_eval_task_ids(
    target: EvolutionPatternTarget,
    *,
    parent_assessments: list[dict[str, Any]],
    max_items: int = 2,
) -> list[str]:
    current_ids = _assessment_ids(parent_assessments)
    extra: list[str] = []
    for task_id in target.task_ids:
        task_id = str(task_id).strip()
        if task_id and task_id not in current_ids and task_id not in extra:
            extra.append(task_id)
        if len(extra) >= max_items:
            break
    return extra


def _target_eval_task_ids(
    target: EvolutionPatternTarget,
    *,
    parent_assessments: list[dict[str, Any]],
) -> list[str]:
    current_ids = _assessment_ids(parent_assessments)
    ids = [task_id for task_id in target.task_ids if task_id in current_ids]
    ids.extend(_extra_target_eval_task_ids(target, parent_assessments=parent_assessments))
    return _merge_unique_values([], ids, limit=4)


def _regression_bank_rows(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _regression_preservation_task_ids(
    *,
    regression_bank_path: Path | None,
    target: EvolutionPatternTarget,
    parent_assessments: list[dict[str, Any]],
    max_items: int = 2,
) -> list[str]:
    rows = _regression_bank_rows(regression_bank_path)
    if not rows:
        return []
    current_ids = _assessment_ids(parent_assessments)
    target_anchor = str(target.anchor or "").strip()
    selected: list[str] = []
    for row in reversed(rows):
        task_id = str(row.get("task_id") or "").strip()
        if not task_id or task_id in current_ids or task_id in selected:
            continue
        anchors = {
            str(row.get("anchor") or "").strip(),
            str(row.get("likely_anchor") or "").strip(),
            str(row.get("momentum_anchor") or "").strip(),
        }
        if target_anchor and target_anchor not in anchors:
            continue
        selected.append(task_id)
        if len(selected) >= max_items:
            break
    return selected


def _target_eval_record(
    *,
    parent_assessments: list[dict[str, Any]],
    candidate_assessments: list[dict[str, Any]],
    target: EvolutionPatternTarget,
) -> dict[str, Any]:
    task_ids = list(target.eval_task_ids or target.task_ids)
    parent_subset = _filter_assessments_by_ids(parent_assessments, task_ids)
    candidate_subset = _filter_assessments_by_ids(candidate_assessments, task_ids)
    parent_hard, parent_soft = _score_assessments(parent_subset)
    target_hard, target_soft = _score_assessments(candidate_subset)
    return {
        "task_ids": task_ids,
        "matched_task_ids": [_assessment_task_id(item) for item in candidate_subset],
        "parent_hard": parent_hard,
        "parent_soft": parent_soft,
        "hard": target_hard,
        "soft": target_soft,
        "n_parent": len(parent_subset),
        "n_candidate": len(candidate_subset),
    }


def _preservation_eval_record(
    *,
    parent_assessments: list[dict[str, Any]],
    candidate_assessments: list[dict[str, Any]],
    task_ids: list[str],
) -> dict[str, Any]:
    parent_subset = _filter_assessments_by_ids(parent_assessments, task_ids)
    candidate_subset = _filter_assessments_by_ids(candidate_assessments, task_ids)
    parent_hard, parent_soft = _score_assessments(parent_subset)
    hard, soft = _score_assessments(candidate_subset)
    return {
        "task_ids": list(task_ids),
        "matched_task_ids": [_assessment_task_id(item) for item in candidate_subset],
        "parent_hard": parent_hard,
        "parent_soft": parent_soft,
        "hard": hard,
        "soft": soft,
        "n_parent": len(parent_subset),
        "n_candidate": len(candidate_subset),
    }


def _preservation_regressed(candidate: dict[str, Any]) -> bool:
    record = candidate.get("preservation_eval") or {}
    if not record.get("matched_task_ids"):
        return False
    hard = float(record.get("hard") or 0.0)
    soft = float(record.get("soft") or 0.0)
    parent_hard = float(record.get("parent_hard") or 0.0)
    parent_soft = float(record.get("parent_soft") or 0.0)
    return hard < parent_hard or (hard == parent_hard and soft + 1e-9 < parent_soft)


def _candidate_sort_key(candidate: dict[str, Any]) -> tuple[float, float, int]:
    return (
        float(candidate.get("hard") if candidate.get("hard") is not None else -1.0),
        float(candidate.get("soft") if candidate.get("soft") is not None else -1.0),
        -int(candidate.get("index", 0)),
    )


def _filter_low_headroom_targets(
    targets: list[EvolutionPatternTarget],
    skipped: list[EvolutionSkippedTarget],
    *,
    parent_assessments: list[dict[str, Any]],
    soft_threshold: float = 0.85,
) -> tuple[list[EvolutionPatternTarget], list[EvolutionSkippedTarget]]:
    """Skip near-solved singleton targets that are more likely to regress.

    Evolutionary search needs useful repair material, not every visible failed
    task. A singleton target with very high parent soft score has little
    headroom and often rewards a broad rewrite that destroys mostly-correct
    behavior. Recurring targets are kept because recurrence is a stronger
    signal that the package needs a real pattern-level edit.
    """
    kept: list[EvolutionPatternTarget] = []
    skipped_out = list(skipped)
    for target in targets:
        target_record = _target_eval_record(
            parent_assessments=parent_assessments,
            candidate_assessments=parent_assessments,
            target=target,
        )
        parent_hard = float(target_record.get("parent_hard") or 0.0)
        parent_soft = float(target_record.get("parent_soft") or 0.0)
        if (
            len(target.task_ids) <= 1
            and target_record.get("matched_task_ids")
            and parent_hard < 1.0
            and parent_soft >= soft_threshold
        ):
            skipped_out.append(
                EvolutionSkippedTarget(
                    task_id=", ".join(target.task_ids),
                    type="failure_target",
                    pattern_id=target.pattern_id,
                    label=target.label,
                    reason="parent_target_soft_high_low_headroom",
                    anchor=target.anchor,
                    recommended_skill_location=target.recommended_skill_location,
                    evidence=(
                        f"parent target soft={parent_soft:.6g} with only "
                        f"{len(target.task_ids)} failed task; skip high-risk "
                        "near-solved target for this generation"
                    ),
                )
            )
            continue
        kept.append(target)
    for idx, target in enumerate(kept):
        target.index = idx
    return kept, skipped_out


def _full_batch_survivor_reason(
    candidate: dict[str, Any],
    *,
    min_hard: float,
    parent_soft: float,
) -> str:
    hard = float(candidate.get("hard") or 0.0)
    soft = float(candidate.get("soft") or 0.0)
    if hard > min_hard:
        return "full_batch_hard_improvement"
    if hard == min_hard and soft >= parent_soft:
        return "full_batch_soft_non_regression"
    return ""


def _target_local_survivor_reason(candidate: dict[str, Any]) -> str:
    # Target-local improvements are useful merge material only when the
    # candidate is non-regressing on the full batch. Otherwise the merge stage
    # tends to absorb brittle remedies that solved one diagnosis by breaking
    # stable behavior elsewhere; those candidates are recorded as rejected
    # target-local evidence instead of being merged into the live skill.
    parent_hard = float(candidate.get("parent_hard") or 0.0)
    parent_soft = float(candidate.get("parent_soft") or 0.0)
    full_hard = float(candidate.get("hard") or 0.0)
    full_soft = float(candidate.get("soft") or 0.0)
    if full_hard < parent_hard or (
        full_hard == parent_hard and full_soft + 1e-9 < parent_soft
    ):
        return ""
    if (candidate.get("full_eval_effect") or {}).get("regressed_task_ids"):
        return ""
    target_eval = candidate.get("target_eval") or {}
    if not target_eval.get("matched_task_ids"):
        return ""
    hard = float(target_eval.get("hard") or 0.0)
    soft = float(target_eval.get("soft") or 0.0)
    parent_hard = float(target_eval.get("parent_hard") or 0.0)
    parent_soft = float(target_eval.get("parent_soft") or 0.0)
    if hard > parent_hard:
        return "target_local_hard_improvement"
    if hard == parent_hard and soft > parent_soft:
        return "target_local_soft_improvement"
    if hard == parent_hard and soft == parent_soft:
        return "target_local_non_regression_for_merge"
    return ""


def _is_target_repair_candidate(candidate: dict[str, Any]) -> bool:
    target = candidate.get("target") if isinstance(candidate.get("target"), dict) else {}
    kind = str(target.get("kind") or "")
    target_eval = candidate.get("target_eval") if isinstance(candidate.get("target_eval"), dict) else {}
    return bool(target_eval.get("matched_task_ids")) and kind in {
        "failure_repair",
        "historical_recurrence",
    }


def _full_eval_has_task_regression(candidate: dict[str, Any]) -> bool:
    effect = candidate.get("full_eval_effect") if isinstance(candidate.get("full_eval_effect"), dict) else {}
    return bool(effect.get("regressed_task_ids"))


def _candidate_survivor_reason(
    candidate: dict[str, Any],
    *,
    min_hard: float,
    parent_soft: float,
) -> str:
    if _preservation_regressed(candidate):
        return ""
    if _is_target_repair_candidate(candidate):
        if not _target_eval_improved(candidate.get("target_eval") or {}):
            return ""
        if _full_eval_has_task_regression(candidate):
            return ""
    return _full_batch_survivor_reason(
        candidate,
        min_hard=min_hard,
        parent_soft=parent_soft,
    ) or _target_local_survivor_reason(candidate)


def _candidate_merge_material_reason(candidate: dict[str, Any]) -> str:
    """Return the positive signal that makes a survivor worth merging.

    Merge is intentionally opportunity-seeking: once a candidate is safe enough
    to be a survivor and its full-batch score is not below the parent, it should
    be available as merge material.  The downstream merge eval still protects
    the live skill by falling back to the best survivor when the merged package
    scores worse.
    """
    parent_hard = float(candidate.get("parent_hard") or 0.0)
    parent_soft = float(candidate.get("parent_soft") or 0.0)
    hard = float(candidate.get("hard") or 0.0)
    soft = float(candidate.get("soft") or 0.0)
    target_eval = candidate.get("target_eval") or {}
    target_matched = bool(target_eval.get("matched_task_ids"))
    target_hard = float(target_eval.get("hard") or 0.0)
    target_soft = float(target_eval.get("soft") or 0.0)
    parent_target_hard = float(target_eval.get("parent_hard") or 0.0)
    parent_target_soft = float(target_eval.get("parent_soft") or 0.0)
    target_improved = target_matched and (
        target_hard > parent_target_hard
        or (target_hard == parent_target_hard and target_soft > parent_target_soft)
    )
    if _is_target_repair_candidate(candidate):
        if not target_improved or _full_eval_has_task_regression(candidate):
            return ""
    full_strict_improvement = hard > parent_hard or (
        hard == parent_hard and soft > parent_soft
    )
    if not target_matched and not full_strict_improvement:
        return ""
    if hard < parent_hard:
        return ""
    if hard > parent_hard:
        return "full_batch_hard_improvement"
    if soft > parent_soft:
        return "full_batch_soft_improvement"
    if soft == parent_soft:
        return "full_batch_non_regression_for_merge"
    if not target_matched:
        return ""
    if target_hard > parent_target_hard:
        return "target_local_hard_improvement"
    if target_hard == parent_target_hard and target_soft > parent_target_soft:
        return "target_local_soft_improvement"
    return ""


def _assessment_map(assessments: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        task_id: item
        for item in assessments
        if (task_id := _assessment_task_id(item))
    }


def _task_delta_summary(
    *,
    parent_assessments: list[dict[str, Any]],
    candidate_assessments: list[dict[str, Any]],
    task_ids: list[str] | None = None,
    soft_regression_margin: float = 0.05,
) -> dict[str, Any]:
    parent_by_id = _assessment_map(parent_assessments)
    candidate_by_id = _assessment_map(candidate_assessments)
    if task_ids:
        ordered_ids = [
            str(task_id).strip()
            for task_id in task_ids
            if str(task_id).strip()
        ]
    else:
        ordered_ids = sorted(set(parent_by_id) & set(candidate_by_id))
    improved: list[str] = []
    regressed: list[str] = []
    stable_success: list[str] = []
    stable_fail: list[str] = []
    for task_id in ordered_ids:
        parent = parent_by_id.get(task_id)
        candidate = candidate_by_id.get(task_id)
        if not parent or not candidate:
            continue
        parent_correct = bool(parent.get("is_correct"))
        candidate_correct = bool(candidate.get("is_correct"))
        parent_acc = _assessment_accuracy(parent)
        candidate_acc = _assessment_accuracy(candidate)
        if (not parent_correct and candidate_correct) or (
            candidate_acc > parent_acc + soft_regression_margin
        ):
            improved.append(task_id)
        elif (parent_correct and not candidate_correct) or (
            candidate_acc + soft_regression_margin < parent_acc
        ):
            regressed.append(task_id)
        elif parent_correct and candidate_correct:
            stable_success.append(task_id)
        else:
            stable_fail.append(task_id)
    return {
        "task_ids": ordered_ids,
        "matched_task_ids": [
            task_id
            for task_id in ordered_ids
            if task_id in parent_by_id and task_id in candidate_by_id
        ],
        "improved_task_ids": improved,
        "regressed_task_ids": regressed,
        "stable_success_task_ids": stable_success,
        "stable_fail_task_ids": stable_fail,
    }


def _target_eval_improved(record: dict[str, Any]) -> bool:
    if not record.get("matched_task_ids"):
        return False
    hard = float(record.get("hard") or 0.0)
    soft = float(record.get("soft") or 0.0)
    parent_hard = float(record.get("parent_hard") or 0.0)
    parent_soft = float(record.get("parent_soft") or 0.0)
    return hard > parent_hard or (hard == parent_hard and soft > parent_soft)


def _target_eval_regressed(record: dict[str, Any]) -> bool:
    if not record.get("matched_task_ids"):
        return False
    hard = float(record.get("hard") or 0.0)
    soft = float(record.get("soft") or 0.0)
    parent_hard = float(record.get("parent_hard") or 0.0)
    parent_soft = float(record.get("parent_soft") or 0.0)
    return hard < parent_hard or (hard == parent_hard and soft + 1e-9 < parent_soft)


def _candidate_pattern_effect(candidate: dict[str, Any]) -> dict[str, Any]:
    target = candidate.get("target") or {}
    target_eval = candidate.get("target_eval") or {}
    preservation_eval = candidate.get("preservation_eval") or {}
    full_effect = candidate.get("full_eval_effect") or {}
    status = str(candidate.get("status") or "")
    target_improved = _target_eval_improved(target_eval)
    target_regressed = _target_eval_regressed(target_eval)
    preservation_regressed = _preservation_regressed(candidate)
    full_hard = float(candidate.get("hard") or 0.0)
    full_soft = float(candidate.get("soft") or 0.0)
    parent_hard = float(candidate.get("parent_hard") or 0.0)
    parent_soft = float(candidate.get("parent_soft") or 0.0)
    full_regressed = full_hard < parent_hard or (
        full_hard == parent_hard and full_soft + 1e-9 < parent_soft
    )
    full_improved = full_hard > parent_hard or (
        full_hard == parent_hard and full_soft > parent_soft
    )
    broken_task_ids = _merge_unique_values(
        full_effect.get("regressed_task_ids") or [],
        preservation_eval.get("matched_task_ids") or [] if preservation_regressed else [],
        limit=40,
    )

    if status in {"health_rejected", "materialization_rejected"}:
        pattern_outcome = "health_or_materialization_rejected"
        reuse_role = "health_rejected"
    elif status in {"eval_error"}:
        pattern_outcome = "unverifiable"
        reuse_role = "unverifiable"
    elif status != "scored":
        pattern_outcome = "no_effect"
        reuse_role = "reject_no_use"
    elif not target_eval.get("matched_task_ids"):
        pattern_outcome = "unverifiable"
        reuse_role = "unverifiable"
    elif preservation_regressed and not target_improved:
        pattern_outcome = "regressed_preservation"
        reuse_role = "reject_no_use"
    elif target_improved and (full_regressed or preservation_regressed or broken_task_ids):
        pattern_outcome = "resolved_locally_rejected_globally"
        reuse_role = "reject_no_use"
    elif target_improved and candidate.get("survivor_reason"):
        pattern_outcome = "resolved_locally_accepted"
        reuse_role = "global_survivor"
    elif target_improved:
        pattern_outcome = "improved_locally_not_enough"
        reuse_role = "reject_no_use"
    elif target_regressed:
        pattern_outcome = "not_resolved"
        reuse_role = "reject_no_use"
    elif full_improved:
        pattern_outcome = "no_effect"
        reuse_role = "global_survivor" if candidate.get("survivor_reason") else "reject_no_use"
    else:
        pattern_outcome = "no_effect"
        reuse_role = "reject_no_use"

    resolved_task_ids = (
        list(target_eval.get("matched_task_ids") or [])
        if target_improved
        else []
    )
    unresolved_task_ids = (
        list(target_eval.get("matched_task_ids") or [])
        if status == "scored" and target_eval.get("matched_task_ids") and not target_improved
        else []
    )
    reuse_advice = ""
    if pattern_outcome == "resolved_locally_rejected_globally":
        reuse_advice = (
            "Candidate improved its target pattern but regressed the full batch "
            "or preservation set. Donor synthesis is disabled; record the "
            "target-local improvement and broken tasks as negative/positive "
            "outcome evidence for future candidate generation, but do not "
            "merge this candidate into the live skill."
        )
    elif reuse_role == "global_survivor":
        reuse_advice = "Candidate is safe enough to serve as survivor or merge base."
    elif reuse_role == "unverifiable":
        reuse_advice = "Do not merge until the pattern has a matched target task."
    else:
        reuse_advice = "Do not reuse unless future evidence shows a target-local improvement."
    repair_record = candidate.get("score_repair") or {}
    repair_health = repair_record.get("package_health") or {}
    repair_external_decision = repair_record.get("external_knowledge_decision") or {}
    repair_summary = {
        "attempted": bool(candidate.get("score_repair_attempted")),
        "applied": bool(candidate.get("score_repair_applied")),
        "status": repair_record.get("status") or "",
        "retry_outcome": repair_record.get("retry_outcome") or "",
        "retry_candidate_index": repair_record.get("retry_candidate_index"),
        "retry_source_candidate_index": repair_record.get("retry_source_candidate_index"),
        "generated_candidate": bool(candidate.get("score_repair_generated_candidate")),
        "admitted": bool(candidate.get("score_repair_admitted")),
        "applied_to_original": bool(candidate.get("score_repair_applied_to_original")),
        "parent_floor_met": bool(repair_record.get("parent_floor_met")),
        "changed_files": list(repair_record.get("changed_files") or []),
        "health_fatal": repair_health.get("fatal_count", 0),
        "health_warning": repair_health.get("warning_count", 0),
        "hard": repair_record.get("hard"),
        "soft": repair_record.get("soft"),
        "target_eval": repair_record.get("target_eval") or {},
        "external_units_used": repair_external_decision.get("external_units_used") or [],
        "external_knowledge_effect": repair_external_decision.get("external_knowledge_effect") or "",
        "external_decision_quality": repair_external_decision.get("decision_quality") or "",
        "error": repair_record.get("error") or "",
    }
    if repair_summary["attempted"] and not repair_summary["applied"]:
        if repair_summary["status"] in {"health_rejected", "materialization_rejected"}:
            reuse_advice += (
                " A score-repair attempt was rejected; future patcher should "
                "avoid that repair shape and prefer narrower rollback/isolation."
            )
        elif repair_summary["status"] == "scored":
            reuse_advice += (
                " A score-repair attempt was scored but not applied; compare "
                "its target_eval before reusing the same remedy."
            )

    return {
        "candidate_index": int(candidate.get("index", 0) or 0),
        "pattern_id": target.get("pattern_id") or "",
        "label": target.get("label") or target.get("pattern_id") or "",
        "anchor": target.get("anchor") or "(none yet)",
        "status": status,
        "pattern_outcome": pattern_outcome,
        "reuse_role": reuse_role,
        "reuse_advice": reuse_advice,
        "selection_outcome": "pending",
        "rejection_reason": candidate.get("error") or "",
        "target_eval": target_eval,
        "full_eval": {
            "parent_hard": parent_hard,
            "parent_soft": parent_soft,
            "hard": candidate.get("hard"),
            "soft": candidate.get("soft"),
            "hard_delta": round(full_hard - parent_hard, 6),
            "soft_delta": round(full_soft - parent_soft, 6),
        },
        "preservation_eval": preservation_eval,
        "resolved_patterns": [
            {
                "pattern_id": target.get("pattern_id") or "",
                "anchor": target.get("anchor") or "(none yet)",
                "task_ids": resolved_task_ids,
            }
        ] if resolved_task_ids else [],
        "broken_patterns": [
            {
                "pattern_id": "preservation_or_full_batch_regression",
                "anchor": target.get("anchor") or "(none yet)",
                "task_ids": broken_task_ids,
            }
        ] if broken_task_ids else [],
        "neutral_patterns": [
            {
                "pattern_id": target.get("pattern_id") or "",
                "anchor": target.get("anchor") or "(none yet)",
                "task_ids": list(target_eval.get("matched_task_ids") or []),
            }
        ] if not resolved_task_ids and target_eval.get("matched_task_ids") else [],
        "resolved_task_ids": resolved_task_ids,
        "unresolved_task_ids": unresolved_task_ids,
        "broken_task_ids": broken_task_ids,
        "changed_files": list(candidate.get("changed_files") or []),
        "package_health": candidate.get("package_health") or {},
        "score_repair": repair_summary,
    }


def _refresh_candidate_effect_selection(
    *,
    candidates: list[dict[str, Any]],
    selected_source: str,
    merge_record: dict[str, Any],
) -> None:
    survivor_merge_indices = {
        int(index)
        for index in merge_record.get("survivor_indices") or []
        if str(index).lstrip("-").isdigit()
    }
    for candidate in candidates:
        effect = candidate.get("pattern_effect") or {}
        idx = int(candidate.get("index", 0) or 0)
        outcome = "not_selected"
        if selected_source in {f"survivor:{idx}", f"fallback_survivor:{idx}"}:
            outcome = "selected_as_survivor"
            effect["reuse_role"] = "global_survivor"
        elif selected_source == "merged_survivors" and idx in survivor_merge_indices:
            outcome = "merged_as_survivor"
            effect["reuse_role"] = "global_survivor"
        elif effect.get("pattern_outcome") == "resolved_locally_rejected_globally":
            outcome = "target_local_regression_recorded"
        effect["selection_outcome"] = outcome
        candidate["pattern_effect"] = effect


def _write_candidate_effect_artifacts(output_dir: Path, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    effects = [candidate.get("pattern_effect") or {} for candidate in candidates]
    _write_workspace(output_dir / "candidate_effects.json", effects)
    lines = ["# Candidate Pattern Effects", ""]
    if not effects:
        lines.append("(none)")
    for effect in effects:
        target_eval = effect.get("target_eval") or {}
        full_eval = effect.get("full_eval") or {}
        lines.extend(
            [
                f"## candidate_{int(effect.get('candidate_index', 0)):03d} `{effect.get('pattern_id')}`",
                f"- anchor: `{effect.get('anchor')}`",
                f"- status: `{effect.get('status')}`",
                f"- pattern_outcome: `{effect.get('pattern_outcome')}`",
                f"- reuse_role: `{effect.get('reuse_role')}`",
                f"- selection_outcome: `{effect.get('selection_outcome')}`",
                f"- target_eval: parent `{target_eval.get('parent_hard')}/{target_eval.get('parent_soft')}` -> candidate `{target_eval.get('hard')}/{target_eval.get('soft')}`",
                f"- full_eval: parent `{full_eval.get('parent_hard')}/{full_eval.get('parent_soft')}` -> candidate `{full_eval.get('hard')}/{full_eval.get('soft')}`",
                f"- resolved_task_ids: `{effect.get('resolved_task_ids')}`",
                f"- unresolved_task_ids: `{effect.get('unresolved_task_ids')}`",
                f"- broken_task_ids: `{effect.get('broken_task_ids')}`",
                f"- changed_files: `{effect.get('changed_files')}`",
                f"- score_repair: `{effect.get('score_repair')}`",
                f"- reuse_advice: {effect.get('reuse_advice') or '(none)'}",
                "",
            ]
        )
    (output_dir / "candidate_effects.md").write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )
    for candidate in candidates:
        idx = int(candidate.get("index", 0) or 0)
        candidate_dir = output_dir / "candidates" / f"candidate_{idx:03d}"
        effect = candidate.get("pattern_effect") or {}
        _write_workspace(candidate_dir / "pattern_effect.json", effect)
        (candidate_dir / "pattern_effect.md").write_text(
            "\n".join(
                [
                    f"# Candidate {idx:03d} Pattern Effect",
                    "",
                    f"- pattern_id: `{effect.get('pattern_id')}`",
                    f"- anchor: `{effect.get('anchor')}`",
                    f"- pattern_outcome: `{effect.get('pattern_outcome')}`",
                    f"- reuse_role: `{effect.get('reuse_role')}`",
                    f"- selection_outcome: `{effect.get('selection_outcome')}`",
                    f"- resolved_task_ids: `{effect.get('resolved_task_ids')}`",
                    f"- unresolved_task_ids: `{effect.get('unresolved_task_ids')}`",
                    f"- broken_task_ids: `{effect.get('broken_task_ids')}`",
                    "",
                    effect.get("reuse_advice") or "",
                ]
            ).rstrip() + "\n",
            encoding="utf-8",
        )
    return effects


def _write_repair_outcome_artifacts(
    output_dir: Path,
    *,
    iteration: int,
    evolution_record: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = build_evolution_repair_outcome_records(
        iteration=iteration,
        evolution_record=evolution_record,
    )
    _write_workspace(output_dir / "repair_outcomes.json", rows)
    lines = ["# Evolution Repair Outcomes", ""]
    if not rows:
        lines.append("(none)")
    for row in rows:
        event = row.get("event") or ""
        if event in {"candidate_score_repair", "failed_candidate_retry"}:
            lines.extend(
                [
                    f"## candidate_{int(row.get('candidate_index', 0)):03d} `{row.get('pattern_id')}`",
                    f"- event: `{event}`",
                    f"- retry_candidate_index: `{row.get('retry_candidate_index')}`",
                    f"- retry_outcome: `{row.get('retry_outcome') or ''}`",
                    f"- anchor: `{row.get('anchor')}`",
                    f"- status: `{row.get('repair_status')}`",
                    f"- applied: `{row.get('repair_applied')}`",
                    f"- parent_floor_met: `{row.get('parent_floor_met')}`",
                    f"- original: `{row.get('original_candidate_hard')}/{row.get('original_candidate_soft')}`",
                    f"- repair: `{row.get('repair_hard')}/{row.get('repair_soft')}`",
                    f"- target_repair: `{row.get('target_repair_hard')}/{row.get('target_repair_soft')}`",
                    f"- matched target count: `{row.get('target_matched_count')}`",
                    f"- health issues: `{row.get('health_issue_types') or []}`",
                    f"- external_units_used: `{row.get('external_units_used') or []}`",
                    f"- external_knowledge_effect: `{row.get('external_knowledge_effect') or ''}`",
                    f"- changed_files: `{row.get('files_changed') or []}`",
                    "",
                ]
            )
        elif event == "survivor_merge_repair":
            lines.extend(
                [
                    f"## survivor merge repair `{row.get('pattern_id')}`",
                    f"- candidate_index: `{row.get('candidate_index')}`",
                    f"- status: `{row.get('repair_status')}`",
                    f"- accepted: `{row.get('repair_accepted')}`",
                    f"- original_merge: `{row.get('original_merge_hard')}/{row.get('original_merge_soft')}`",
                    f"- repair: `{row.get('repair_hard')}/{row.get('repair_soft')}`",
                    f"- changed_files: `{row.get('files_changed') or []}`",
                    "",
                ]
            )
    (output_dir / "repair_outcomes.md").write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )
    return rows


def _write_retry_outcome_artifacts(output_dir: Path, repair_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [row for row in repair_rows if row.get("event") == "failed_candidate_retry"]
    _write_workspace(output_dir / "retry_outcomes.json", rows)
    lines = ["# Failed Candidate Retry Outcomes", ""]
    if not rows:
        lines.append("(none)")
    for row in rows:
        lines.extend(
            [
                f"## candidate_{int(row.get('candidate_index', 0)):03d} -> retry_{row.get('retry_candidate_index')}",
                f"- pattern_id: `{row.get('pattern_id')}`",
                f"- anchor: `{row.get('anchor')}`",
                f"- retry_outcome: `{row.get('retry_outcome')}`",
                f"- status: `{row.get('repair_status')}`",
                f"- parent_floor_met: `{row.get('parent_floor_met')}`",
                f"- original: `{row.get('original_candidate_hard')}/{row.get('original_candidate_soft')}`",
                f"- retry: `{row.get('repair_hard')}/{row.get('repair_soft')}`",
                f"- target_retry: `{row.get('target_repair_hard')}/{row.get('target_repair_soft')}`",
                f"- matched target count: `{row.get('target_matched_count')}`",
                f"- changed_files: `{row.get('files_changed') or []}`",
                f"- external_units_used: `{row.get('external_units_used') or []}`",
                "",
            ]
        )
    (output_dir / "retry_outcomes.md").write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )
    return rows


def _write_selection_md(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Evolutionary Search Selection",
        "",
        f"- Candidate generation mode: `{payload.get('candidate_generation_mode')}`",
        f"- Parent hard: `{payload.get('parent_hard')}`",
        f"- Parent soft: `{payload.get('parent_soft')}`",
        f"- Selected source: `{payload.get('selected_source')}`",
        f"- Selected hard: `{payload.get('selected_hard')}`",
        f"- Selected soft: `{payload.get('selected_soft')}`",
        f"- Targets: `{len(payload.get('targets') or [])}`",
        f"- Skipped targets: `{len(payload.get('skipped_targets') or [])}`",
        f"- Backlog-added targets: `{len(payload.get('backlog_added_targets') or [])}`",
        f"- Candidates: `{len(payload.get('candidates') or [])}`",
        f"- Repair outcomes: `{payload.get('repair_outcome_count', 0)}`",
        f"- Dynamic external triggers: `{(payload.get('dynamic_external_units') or {}).get('triggered_count', 0)}`",
        f"- Dynamic external candidate participation: `{(payload.get('dynamic_external_units') or {}).get('candidate_participation_count', 0)}`",
        "",
        "## Candidates",
    ]
    for candidate in payload.get("candidates") or []:
        target_eval = candidate.get("target_eval") or {}
        preservation_eval = candidate.get("preservation_eval") or {}
        effect = candidate.get("pattern_effect") or {}
        dynamic = (candidate.get("external_knowledge") or {}).get("dynamic") or {}
        lines.append(
            "- candidate_{index:03d} `{pattern}` status={status} hard={hard} soft={soft} "
            "target={target_hard}/{target_soft} parent_target={parent_target_hard}/{parent_target_soft} "
            "preservation={preservation_hard}/{preservation_soft} "
            "parent_preservation={parent_preservation_hard}/{parent_preservation_soft} "
            "survivor_reason={survivor_reason} merge_material={merge_material} "
            "pattern_outcome={pattern_outcome} reuse_role={reuse_role} selection_outcome={selection_outcome} "
            "resolved={resolved} unresolved={unresolved} broken={broken} "
            "dynamic_triggered_by={dynamic_triggered_by} dynamic_participated={dynamic_participated}".format(
                index=int(candidate.get("index", 0)),
                pattern=(candidate.get("target") or {}).get("pattern_id", ""),
                status=candidate.get("status"),
                hard=candidate.get("hard"),
                soft=candidate.get("soft"),
                target_hard=target_eval.get("hard"),
                target_soft=target_eval.get("soft"),
                parent_target_hard=target_eval.get("parent_hard"),
                parent_target_soft=target_eval.get("parent_soft"),
                preservation_hard=preservation_eval.get("hard"),
                preservation_soft=preservation_eval.get("soft"),
                parent_preservation_hard=preservation_eval.get("parent_hard"),
                parent_preservation_soft=preservation_eval.get("parent_soft"),
                survivor_reason=candidate.get("survivor_reason") or "",
                merge_material=candidate.get("merge_material_reason") or "",
                pattern_outcome=effect.get("pattern_outcome") or "",
                reuse_role=effect.get("reuse_role") or "",
                selection_outcome=effect.get("selection_outcome") or "",
                resolved=effect.get("resolved_task_ids") or [],
                unresolved=effect.get("unresolved_task_ids") or [],
                broken=effect.get("broken_task_ids") or [],
                dynamic_triggered_by=dynamic.get("triggered_by") or "",
                dynamic_participated=dynamic.get("participated_in_candidate", False),
            )
        )
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


async def run_evolutionary_search(
    *,
    batch_diagnoses_path: Path,
    parent_skills_dir: Path,
    parent_assessments: list[dict[str, Any]],
    evaluate_candidate_fn: EvaluateCandidateFn,
    model: str,
    project_root: Path,
    cost_tracker,
    output_dir: Path,
    overlay_path: Path | None = None,
    momentum_memory_path: Path | None = None,
    meta_skill_path: Path | None = None,
    package_health_report_path: Path | None = None,
    anchor_outcome_context_path: Path | None = None,
    regression_bank_context_path: Path | None = None,
    external_knowledge_context_path: Path | None = None,
    external_knowledge_index_path: Path | None = None,
    external_skill_corpus_path: Path | None = None,
    external_unit_outcomes_path: Path | None = None,
    pattern_backlog_path: Path | None = None,
    regression_bank_path: Path | None = None,
    iteration: int = 0,
    max_patterns: int = 0,
    survivor_top_k: int = 2,
    survivor_min_parent_delta: float = 0.0,
    dynamic_external_units: bool = False,
    dynamic_external_min_units: int = 2,
    dynamic_external_min_confidence: float = 0.6,
    dynamic_external_max_new_units_per_target: int = 5,
    dynamic_external_min_relevance: int = 3,
    max_failed_candidate_retries_per_iter: int = MAX_FAILED_CANDIDATE_RETRIES_PER_ITER,
) -> dict[str, Any]:
    """Run one optional evolutionary generation and update parent_skills_dir.

    Candidate generation is sequential and exhaustive over the current batch's
    reusable patterns: every extracted pattern gets exactly one sandboxed
    candidate before survivor selection and optional merge.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        selected_dir_text = str(payload.get("selected_skill_dir") or "")
        selected_dir = Path(selected_dir_text) if selected_dir_text else None
        if (
            payload.get("selected_source") != "parent_no_survivor"
            and selected_dir is not None
            and selected_dir.exists()
        ):
            _copy_skill_root(selected_dir, parent_skills_dir)
        payload["resumed"] = True
        _write_workspace(output_dir / "resume_applied.json", payload)
        return payload

    parent_hard, parent_soft = _score_assessments(parent_assessments)
    parent_health = write_package_health_report(
        parent_skills_dir / "xlsx", output_dir / "parent_health.json",
    )
    parent_fatal = int(parent_health.get("fatal_count", 0) or 0)
    diagnoses_text = batch_diagnoses_path.read_text(encoding="utf-8", errors="replace")
    targets, skipped_targets = _extract_pattern_targets_with_skips(
        diagnoses_text,
        max_patterns=max_patterns,
    )
    targets, skipped_targets = _filter_low_headroom_targets(
        targets,
        skipped_targets,
        parent_assessments=parent_assessments,
    )
    targets, backlog_added_targets, backlog_state = _augment_targets_with_pattern_backlog(
        targets=targets,
        skipped_targets=skipped_targets,
        iteration=iteration,
        pattern_backlog_path=pattern_backlog_path,
        output_dir=output_dir,
    )
    targets, skipped_targets = _rerank_targets_by_verifiability(
        targets,
        skipped_targets,
        parent_assessments=parent_assessments,
    )
    for target in targets:
        target.eval_task_ids = _target_eval_task_ids(
            target,
            parent_assessments=parent_assessments,
        )
        existing_preservation_ids = list(target.preservation_task_ids or [])
        if _is_preservation_or_success_target(target):
            existing_preservation_ids = _merge_unique_values(
                existing_preservation_ids,
                target.contrastive_task_ids,
                limit=8,
            )
        regression_preservation_ids = _regression_preservation_task_ids(
            regression_bank_path=regression_bank_path,
            target=target,
            parent_assessments=parent_assessments,
        )
        target.preservation_task_ids = _merge_unique_values(
            existing_preservation_ids,
            regression_preservation_ids,
            limit=8,
        )
    targets, skipped_targets, backlog_precheck_records = await _precheck_pattern_backlog_targets(
        targets=targets,
        skipped_targets=skipped_targets,
        iteration=iteration,
        pattern_backlog_path=pattern_backlog_path,
        output_dir=output_dir,
        parent_skills_dir=parent_skills_dir,
        parent_assessments=parent_assessments,
        evaluate_candidate_fn=evaluate_candidate_fn,
    )
    inventory_context = _target_inventory_context(targets)
    (output_dir / "pattern_targets.md").write_text(inventory_context, encoding="utf-8")
    _write_workspace(output_dir / "pattern_targets.json", [target.to_dict() for target in targets])
    skipped_context = _skipped_targets_context(skipped_targets)
    (output_dir / "pattern_targets_skipped.md").write_text(skipped_context, encoding="utf-8")
    _write_workspace(
        output_dir / "pattern_targets_skipped.json",
        [target.to_dict() for target in skipped_targets],
    )

    candidates: list[dict[str, Any]] = []
    for idx, target in enumerate(targets):
        candidate_dir = output_dir / "candidates" / f"candidate_{idx:03d}"
        candidate_skills_dir = candidate_dir / "skills"
        _copy_skill_root(parent_skills_dir, candidate_skills_dir)
        strategy = f"pattern:{target.pattern_id}"
        context_path = candidate_dir / "evolution_candidate_context.md"
        context_path.parent.mkdir(parents=True, exist_ok=True)
        context_path.write_text(
            _candidate_context(
                target=target,
                inventory_context=inventory_context,
                strategy=strategy,
            ),
            encoding="utf-8",
        )
        candidate_external_context_path = external_knowledge_context_path
        candidate_external_json_path: Path | None = None
        candidate_external_payload: dict[str, Any] | None = None
        candidate_dynamic_external: dict[str, Any] = {}
        if external_knowledge_index_path is not None and external_knowledge_index_path.exists():
            candidate_external_context_path = candidate_dir / "external_knowledge_selected.md"
            candidate_external_json_path = candidate_dir / "external_knowledge_selected.json"
            candidate_knowledge_index_path = external_knowledge_index_path
            candidate_context_text = _candidate_context(
                target=target,
                inventory_context=inventory_context,
                strategy=strategy,
            )
            dynamic_enabled_for_candidate = bool(
                dynamic_external_units and external_skill_corpus_path is not None
            )
            external_root = external_knowledge_index_path.parent
            dynamic_index_path = external_root / "dynamic_knowledge_index.json"
            dynamic_units_path = external_root / "dynamic_units.jsonl"
            dynamic_anchor_dir = external_root / "dynamic_anchors"
            dynamic_log_path = external_root / "dynamic_extractor_log.jsonl"
            if dynamic_external_units and external_skill_corpus_path is not None:
                coverage = assess_unit_coverage(
                    static_index_path=external_knowledge_index_path,
                    dynamic_index_path=dynamic_index_path,
                    outcomes_path=external_unit_outcomes_path,
                    target=target,
                    context_text=candidate_context_text,
                    diagnosis_evidence_root_path=batch_diagnoses_path.parent,
                    min_units=dynamic_external_min_units,
                    min_confidence=dynamic_external_min_confidence,
                )
                extract_report: dict[str, Any] = {}
                if not coverage.get("sufficient"):
                    extract_report = extract_units_for_target(
                        corpus_dir=external_skill_corpus_path,
                        dynamic_index_path=dynamic_index_path,
                        dynamic_units_path=dynamic_units_path,
                        dynamic_anchor_dir=dynamic_anchor_dir,
                        log_path=dynamic_log_path,
                        target=target,
                        context_text=candidate_context_text,
                        diagnosis_evidence_root_path=batch_diagnoses_path.parent,
                        created_iteration=iteration,
                        min_relevance=dynamic_external_min_relevance,
                        max_new_units=dynamic_external_max_new_units_per_target,
                    )
                if dynamic_index_path.exists():
                    candidate_knowledge_index_path = _write_combined_knowledge_index(
                        static_index_path=external_knowledge_index_path,
                        dynamic_index_path=dynamic_index_path,
                        output_path=candidate_dir / "combined_knowledge_index.json",
                    )
                candidate_dynamic_external = {
                    "enabled": True,
                    "coverage": coverage,
                    "extraction": extract_report,
                    "dynamic_index_path": str(dynamic_index_path),
                    "combined_index_path": (
                        str(candidate_knowledge_index_path)
                        if candidate_knowledge_index_path != external_knowledge_index_path
                        else ""
                    ),
                    "triggered_by": "coverage" if extract_report else "",
                    "trigger_count": 1 if extract_report else 0,
                    "retriever_request": {},
                    "retrieval_refresh_count": 0,
                    "participated_in_candidate": False,
                    "dynamic_unit_ids_in_candidate": [],
                }
            candidate_external_payload = retrieve_external_knowledge(
                knowledge_index_path=candidate_knowledge_index_path,
                diagnoses_path=batch_diagnoses_path,
                momentum_overlay_path=_existing_path(overlay_path),
                momentum_memory_path=_existing_path(momentum_memory_path),
                output_md_path=candidate_external_context_path,
                output_json_path=candidate_external_json_path,
                external_unit_outcomes_path=external_unit_outcomes_path,
                context_text=candidate_context_text,
                preferred_anchor=target.anchor if target.anchor not in {"", "(none)", "(none yet)"} else None,
                max_anchors=1,
                max_units_per_anchor=5,
            )
            if (
                candidate_dynamic_external.get("triggered_by") == "coverage"
                and int(candidate_dynamic_external.get("trigger_count") or 0) > 0
            ):
                candidate_dynamic_external["retrieval_refresh_count"] = 1
            if dynamic_enabled_for_candidate:
                candidate_dynamic_external.setdefault("enabled", True)
                candidate_dynamic_external.setdefault("coverage", {})
                candidate_dynamic_external.setdefault("extraction", {})
                candidate_dynamic_external.setdefault("dynamic_index_path", str(dynamic_index_path))
                candidate_dynamic_external.setdefault("combined_index_path", "")
                candidate_dynamic_external.setdefault("triggered_by", "")
                candidate_dynamic_external.setdefault("trigger_count", 0)
                candidate_dynamic_external.setdefault("retriever_request", {})
                candidate_dynamic_external.setdefault("retrieval_refresh_count", 0)
                candidate_dynamic_external.setdefault("participated_in_candidate", False)
                candidate_dynamic_external.setdefault("dynamic_unit_ids_in_candidate", [])
                retriever_request = (
                    (candidate_external_payload or {}).get("dynamic_extractor_request")
                    or {}
                )
                candidate_dynamic_external["retriever_request"] = retriever_request
                candidate_dynamic_external["first_retrieval_insufficient"] = bool(
                    (candidate_external_payload or {}).get("insufficient_units")
                )
                if (
                    retriever_request.get("should_trigger")
                    and int(candidate_dynamic_external.get("trigger_count") or 0) <= 0
                ):
                    before_refresh_payload = candidate_external_payload or {}
                    _write_workspace(
                        candidate_dir / "external_knowledge_before_dynamic_request.json",
                        before_refresh_payload,
                    )
                    extract_report = extract_units_for_target(
                        corpus_dir=external_skill_corpus_path,
                        dynamic_index_path=dynamic_index_path,
                        dynamic_units_path=dynamic_units_path,
                        dynamic_anchor_dir=dynamic_anchor_dir,
                        log_path=dynamic_log_path,
                        target=target,
                        context_text=candidate_context_text,
                        diagnosis_evidence_root_path=batch_diagnoses_path.parent,
                        created_iteration=iteration,
                        min_relevance=dynamic_external_min_relevance,
                        max_new_units=dynamic_external_max_new_units_per_target,
                    )
                    candidate_dynamic_external["extraction"] = extract_report
                    candidate_dynamic_external["triggered_by"] = "retriever_request"
                    candidate_dynamic_external["trigger_count"] = 1
                    if dynamic_index_path.exists():
                        candidate_knowledge_index_path = _write_combined_knowledge_index(
                            static_index_path=external_knowledge_index_path,
                            dynamic_index_path=dynamic_index_path,
                            output_path=candidate_dir / "combined_knowledge_index.json",
                        )
                        candidate_dynamic_external["combined_index_path"] = str(candidate_knowledge_index_path)
                    candidate_external_payload = retrieve_external_knowledge(
                        knowledge_index_path=candidate_knowledge_index_path,
                        diagnoses_path=batch_diagnoses_path,
                        momentum_overlay_path=_existing_path(overlay_path),
                        momentum_memory_path=_existing_path(momentum_memory_path),
                        output_md_path=candidate_external_context_path,
                        output_json_path=candidate_external_json_path,
                        external_unit_outcomes_path=external_unit_outcomes_path,
                        context_text=candidate_context_text,
                        preferred_anchor=(
                            target.anchor
                            if target.anchor not in {"", "(none)", "(none yet)"}
                            else None
                        ),
                        max_anchors=1,
                        max_units_per_anchor=5,
                    )
                    candidate_dynamic_external["retrieval_refresh_count"] = 1
                elif retriever_request.get("should_trigger"):
                    candidate_dynamic_external["retriever_request_skipped_reason"] = (
                        "already_triggered_for_candidate"
                    )
                dynamic_unit_ids = _dynamic_external_unit_ids(
                    candidate_external_payload,
                    dynamic_index_path=dynamic_index_path,
                )
                candidate_dynamic_external["dynamic_unit_ids_in_candidate"] = dynamic_unit_ids
                candidate_dynamic_external["participated_in_candidate"] = bool(dynamic_unit_ids)
                _write_workspace(candidate_dir / "dynamic_external.json", candidate_dynamic_external)
        fingerprints_before = skill_file_fingerprints(candidate_skills_dir / "xlsx")
        patch_output = await run_patch(
            batch_diagnoses_path,
            candidate_skills_dir,
            model,
            project_root,
            cost_tracker,
            candidate_dir,
            overlay_path=_existing_path(overlay_path),
            momentum_memory_path=_existing_path(momentum_memory_path),
            meta_skill_path=_existing_path(meta_skill_path),
            package_health_report_path=_existing_path(package_health_report_path),
            anchor_outcome_context_path=_existing_path(anchor_outcome_context_path),
            regression_bank_context_path=_existing_path(regression_bank_context_path),
            external_knowledge_context_path=candidate_external_context_path,
            evolution_context_path=context_path,
            candidate_strategy=strategy,
        )
        raw_patch_output = patch_output
        sidecar_cleanup = _remove_optimizer_sidecar_files(
            candidate_skills_dir,
            candidate_dir / "optimizer_sidecar_cleanup.json",
        )
        if sidecar_cleanup.get("removed_files"):
            patch_output = (
                patch_output.rstrip()
                + "\n\n[OPTIMIZER SIDECAR CLEANUP] "
                + ", ".join(sidecar_cleanup.get("removed_files") or [])
            )
        fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
        files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
        fallback_patch_applied = False
        if _patch_failed(patch_output) or not files_changed:
            fingerprints_before_fallback = fingerprints_after
            fallback_output = _apply_candidate_fallback_patch(
                skill_root=candidate_skills_dir,
                target=target,
                candidate_dir=candidate_dir,
                external_payload=candidate_external_payload,
            )
            fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
            fallback_files_changed = changed_skill_files(
                fingerprints_before_fallback, fingerprints_after,
            )
            files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            patch_output = patch_output.rstrip() + "\n\n" + fallback_output
            fallback_patch_applied = bool(fallback_files_changed)
        scope_restored_files = _restore_unrelated_reference_edits(
            candidate_skills_dir=candidate_skills_dir,
            parent_skills_dir=parent_skills_dir,
            target=target,
            candidate_dir=candidate_dir,
        )
        if scope_restored_files:
            fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
            files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            patch_output = (
                patch_output.rstrip()
                + "\n\n[SCOPE RESTORATION] "
                + ", ".join(scope_restored_files)
            )
        primary_patch_files_changed = list(files_changed)
        canonicalized_files = _canonicalize_candidate_references(
            skill_root=candidate_skills_dir,
            target=target,
            candidate_dir=candidate_dir,
        )
        if canonicalized_files:
            fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
            files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            patch_output = (
                patch_output.rstrip()
                + "\n\n[CANONICAL REFERENCE PATCH] "
                + ", ".join(canonicalized_files)
            )
        canonical_contract_files = _ensure_canonical_candidate_contract(
            skill_root=candidate_skills_dir,
            target=target,
            candidate_dir=candidate_dir,
        )
        if canonical_contract_files:
            fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
            files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            patch_output = (
                patch_output.rstrip()
                + "\n\n[CANONICAL CONTRACT AUGMENTATION] "
                + ", ".join(canonical_contract_files)
            )
        dedupe_report = dedupe_l2_reference_pointers(
            candidate_skills_dir / "xlsx",
            candidate_dir / "l2_pointer_dedupe.json",
        )
        if dedupe_report.get("changed"):
            fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
            files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            patch_output = patch_output.rstrip() + "\n\n[L2 POINTER DEDUPE] SKILL.md"
        import_repair_report = repair_l3_common_imports(
            candidate_skills_dir / "xlsx",
            candidate_dir / "l3_common_import_repair.json",
        )
        if import_repair_report.get("changed"):
            fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
            files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            repaired_files = ", ".join(import_repair_report.get("changed_files") or [])
            patch_output = (
                patch_output.rstrip()
                + "\n\n[L3 COMMON IMPORT REPAIR] "
                + repaired_files
            )
        health_path = candidate_dir / "package_health.json"
        health = write_package_health_report(candidate_skills_dir / "xlsx", health_path)
        health_fallback_applied = False
        health_repair_attempted = False
        health_repair_applied = False
        health_repair_changed = False
        health_repair_fatal_reduced = False
        health_repair_fully_resolved = False
        health_repair_remaining_fatal: int | None = None
        health_repair_record: dict[str, Any] = {}
        if has_fatal_health_issues(health.get("issues", [])) and int(health.get("fatal_count", 0) or 0) > parent_fatal:
            health_fallback_output = _apply_candidate_health_fallback_patch(
                skill_root=candidate_skills_dir,
                target=target,
                candidate_dir=candidate_dir,
                health=health,
                patcher_changed_files=primary_patch_files_changed,
            )
            if health_fallback_output:
                fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
                files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
                patch_output = patch_output.rstrip() + "\n\n" + health_fallback_output
                health = write_package_health_report(candidate_skills_dir / "xlsx", health_path)
                health_fallback_applied = int(health.get("fatal_count", 0) or 0) <= parent_fatal
                canonicalized_after_health = _canonicalize_candidate_references(
                    skill_root=candidate_skills_dir,
                    target=target,
                    candidate_dir=candidate_dir,
                )
                if canonicalized_after_health:
                    fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
                    files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
                    patch_output = (
                        patch_output.rstrip()
                        + "\n\n[CANONICAL REFERENCE PATCH AFTER HEALTH FALLBACK] "
                        + ", ".join(canonicalized_after_health)
                    )
                    health = write_package_health_report(candidate_skills_dir / "xlsx", health_path)
                dedupe_after_health = dedupe_l2_reference_pointers(
                    candidate_skills_dir / "xlsx",
                    candidate_dir / "l2_pointer_dedupe_after_health.json",
                )
                if dedupe_after_health.get("changed"):
                    fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
                    files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
                    patch_output = patch_output.rstrip() + "\n\n[L2 POINTER DEDUPE AFTER HEALTH FALLBACK] SKILL.md"
                    health = write_package_health_report(candidate_skills_dir / "xlsx", health_path)
                import_repair_after_health = repair_l3_common_imports(
                    candidate_skills_dir / "xlsx",
                    candidate_dir / "l3_common_import_repair_after_health.json",
                )
                if import_repair_after_health.get("changed"):
                    fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
                    files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
                    repaired_files = ", ".join(import_repair_after_health.get("changed_files") or [])
                    patch_output = (
                        patch_output.rstrip()
                        + "\n\n[L3 COMMON IMPORT REPAIR AFTER HEALTH FALLBACK] "
                        + repaired_files
                    )
                    health = write_package_health_report(candidate_skills_dir / "xlsx", health_path)
        if has_fatal_health_issues(health.get("issues", [])) and int(health.get("fatal_count", 0) or 0) > parent_fatal:
            health_repair_attempted = True
            repair_dir = candidate_dir / "health_repair"
            repair_dir.mkdir(parents=True, exist_ok=True)
            repair_context_path = repair_dir / "health_repair_context.md"
            repair_context_path.write_text(
                "\n".join(
                    [
                        "# Candidate Health Repair Context",
                        "",
                        f"- candidate_index: `{idx}`",
                        f"- original_strategy: `{strategy}`",
                        f"- target_pattern_id: `{target.pattern_id}`",
                        f"- target_anchor: `{target.anchor}`",
                        f"- parent_fatal_count: `{parent_fatal}`",
                        f"- current_fatal_count: `{health.get('fatal_count', 0)}`",
                        "",
                        "Repair only the fatal package-health issues listed in the "
                        "package health report. Do not add a new mechanism, new "
                        "anchor, new reference, or unrelated batch fix.",
                    ]
                ).rstrip() + "\n",
                encoding="utf-8",
            )
            repair_input_snapshot = repair_dir / "input_skills_snapshot"
            if repair_input_snapshot.exists():
                shutil.rmtree(repair_input_snapshot)
            repair_input_snapshot.mkdir(parents=True, exist_ok=True)
            if (candidate_skills_dir / "xlsx").exists():
                shutil.copytree(candidate_skills_dir / "xlsx", repair_input_snapshot / "xlsx")
            repair_before_fatal = int(health.get("fatal_count", 0) or 0)
            fingerprints_before_repair = skill_file_fingerprints(candidate_skills_dir / "xlsx")
            repair_output = await run_patch(
                batch_diagnoses_path,
                candidate_skills_dir,
                model,
                project_root,
                cost_tracker,
                repair_dir,
                overlay_path=None,
                momentum_memory_path=None,
                meta_skill_path=None,
                package_health_report_path=health_path.with_suffix(".md"),
                anchor_outcome_context_path=None,
                regression_bank_context_path=None,
                external_knowledge_context_path=None,
                evolution_context_path=repair_context_path,
                candidate_strategy=f"health_repair:{target.pattern_id}",
                health_repair_only=True,
            )
            repair_sidecar_cleanup = _remove_optimizer_sidecar_files(
                candidate_skills_dir,
                repair_dir / "optimizer_sidecar_cleanup.json",
            )
            if repair_sidecar_cleanup.get("removed_files"):
                repair_output = (
                    repair_output.rstrip()
                    + "\n\n[OPTIMIZER SIDECAR CLEANUP] "
                    + ", ".join(repair_sidecar_cleanup.get("removed_files") or [])
                )
            repair_dedupe = dedupe_l2_reference_pointers(
                candidate_skills_dir / "xlsx",
                repair_dir / "l2_pointer_dedupe.json",
            )
            if repair_dedupe.get("changed"):
                repair_output = repair_output.rstrip() + "\n\n[L2 POINTER DEDUPE] SKILL.md"
            repair_imports = repair_l3_common_imports(
                candidate_skills_dir / "xlsx",
                repair_dir / "l3_common_import_repair.json",
            )
            if repair_imports.get("changed"):
                repair_output = (
                    repair_output.rstrip()
                    + "\n\n[L3 COMMON IMPORT REPAIR] "
                    + ", ".join(repair_imports.get("changed_files") or [])
                )
            health = write_package_health_report(candidate_skills_dir / "xlsx", health_path)
            post_repair_health_fallback_output = ""
            if (
                has_fatal_health_issues(health.get("issues", []))
                and int(health.get("fatal_count", 0) or 0) > parent_fatal
            ):
                post_repair_health_fallback_output = _apply_candidate_health_fallback_patch(
                    skill_root=candidate_skills_dir,
                    target=target,
                    candidate_dir=repair_dir,
                    health=health,
                    patcher_changed_files=changed_skill_files(
                        fingerprints_before_repair,
                        skill_file_fingerprints(candidate_skills_dir / "xlsx"),
                    ),
                )
                if post_repair_health_fallback_output:
                    repair_output = (
                        repair_output.rstrip()
                        + "\n\n[DETERMINISTIC HEALTH POST-REPAIR]\n"
                        + post_repair_health_fallback_output
                    )
                    repair_dedupe_after_fallback = dedupe_l2_reference_pointers(
                        candidate_skills_dir / "xlsx",
                        repair_dir / "l2_pointer_dedupe_after_deterministic_health.json",
                    )
                    if repair_dedupe_after_fallback.get("changed"):
                        repair_output = repair_output.rstrip() + "\n\n[L2 POINTER DEDUPE AFTER DETERMINISTIC HEALTH] SKILL.md"
                    repair_imports_after_fallback = repair_l3_common_imports(
                        candidate_skills_dir / "xlsx",
                        repair_dir / "l3_common_import_repair_after_deterministic_health.json",
                    )
                    if repair_imports_after_fallback.get("changed"):
                        repair_output = (
                            repair_output.rstrip()
                            + "\n\n[L3 COMMON IMPORT REPAIR AFTER DETERMINISTIC HEALTH] "
                            + ", ".join(repair_imports_after_fallback.get("changed_files") or [])
                        )
                    health = write_package_health_report(candidate_skills_dir / "xlsx", health_path)
            fingerprints_after = skill_file_fingerprints(candidate_skills_dir / "xlsx")
            files_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            repair_files_changed = changed_skill_files(
                fingerprints_before_repair,
                fingerprints_after,
            )
            repair_after_fatal = int(health.get("fatal_count", 0) or 0)
            remaining_fatal_issues = [
                issue
                for issue in (health.get("issues", []) or [])
                if str(issue.get("severity") or "fatal") == "fatal"
            ]
            health_repair_changed = bool(repair_files_changed)
            health_repair_fatal_reduced = repair_after_fatal < repair_before_fatal
            health_repair_fully_resolved = (
                repair_after_fatal <= parent_fatal
                and not has_fatal_health_issues(health.get("issues", []))
            )
            health_repair_remaining_fatal = repair_after_fatal
            health_repair_applied = health_repair_fully_resolved
            health_repair_record = {
                "attempted": True,
                "input_health_path": str(health_path),
                "repair_dir": str(repair_dir),
                "before_fatal": repair_before_fatal,
                "after_fatal": repair_after_fatal,
                "changed_files": repair_files_changed,
                "changed": health_repair_changed,
                "fatal_reduced": health_repair_fatal_reduced,
                "fully_resolved": health_repair_fully_resolved,
                "remaining_issues": remaining_fatal_issues,
                "deterministic_post_repair_applied": bool(post_repair_health_fallback_output),
                "applied": health_repair_applied,
            }
            _write_workspace(repair_dir / "summary.json", health_repair_record)
            (repair_dir / "summary.md").write_text(
                "\n".join(
                    [
                        "# Candidate Health Repair",
                        "",
                        f"- before_fatal: `{repair_before_fatal}`",
                        f"- after_fatal: `{repair_after_fatal}`",
                        f"- applied: `{health_repair_applied}`",
                        f"- changed: `{health_repair_changed}`",
                        f"- fatal_reduced: `{health_repair_fatal_reduced}`",
                        f"- fully_resolved: `{health_repair_fully_resolved}`",
                        f"- changed_files: `{repair_files_changed}`",
                    ]
                ).rstrip() + "\n",
                encoding="utf-8",
            )
            patch_output = (
                patch_output.rstrip()
                + "\n\n[CONSTRAINED HEALTH REPAIR]\n"
                + repair_output
            )
        materialization_audit = _audit_candidate_materialization(
            skill_root=candidate_skills_dir,
            target=target,
            candidate_dir=candidate_dir,
            patch_output=raw_patch_output,
            primary_patch_files_changed=primary_patch_files_changed,
            fallback_patch_applied=fallback_patch_applied,
        )
        external_knowledge_decision = parse_external_knowledge_decision(
            patch_output,
            selected_json_path=candidate_external_json_path,
        )
        _write_workspace(candidate_dir / "external_knowledge_decision.json", external_knowledge_decision)
        (candidate_dir / "external_knowledge_decision.md").write_text(
            "\n".join(
                [
                    "# External Knowledge Decision",
                    "",
                    f"- parse_status: `{external_knowledge_decision.get('parse_status')}`",
                    f"- decision_quality: `{external_knowledge_decision.get('decision_quality')}`",
                    f"- selected: `{external_knowledge_decision.get('external_units_selected')}`",
                    f"- used: `{external_knowledge_decision.get('external_units_used')}`",
                    f"- ignored: `{external_knowledge_decision.get('external_units_ignored')}`",
                    f"- ignore_reason: `{external_knowledge_decision.get('ignore_reason')}`",
                    f"- effect: `{external_knowledge_decision.get('external_knowledge_effect')}`",
                    f"- issues: `{external_knowledge_decision.get('decision_issues')}`",
                    f"- per_unit_ignore_reasons: `{external_knowledge_decision.get('per_unit_ignore_reasons')}`",
                ]
            ).rstrip() + "\n",
            encoding="utf-8",
        )
        candidate: dict[str, Any] = {
            "index": idx,
            "target": target.to_dict(),
            "strategy": strategy,
            "candidate_dir": str(candidate_dir),
            "skill_dir": str(candidate_skills_dir),
            "patch_output": patch_output,
            "changed_files": files_changed,
            "external_knowledge": {
                "context_path": str(candidate_external_context_path) if candidate_external_context_path else "",
                "json_path": str(candidate_external_json_path) if candidate_external_json_path else "",
                "selected_anchors": (candidate_external_payload or {}).get("selected_anchors", []),
                "unit_ids": [
                    unit_id
                    for block in (candidate_external_payload or {}).get("matched", [])
                    for unit_id in block.get("unit_ids", [])
                    if unit_id
                ],
                "dynamic": candidate_dynamic_external,
            },
            "external_knowledge_decision": external_knowledge_decision,
            "fallback_patch_applied": fallback_patch_applied,
            "health_fallback_applied": health_fallback_applied,
            "health_repair_attempted": health_repair_attempted,
            "health_repair_applied": health_repair_applied,
            "health_repair_changed": health_repair_changed,
            "health_repair_fatal_reduced": health_repair_fatal_reduced,
            "health_repair_fully_resolved": health_repair_fully_resolved,
            "health_repair_remaining_fatal": health_repair_remaining_fatal,
            "health_repair": health_repair_record,
            "materialization_audit": {
                "path": str(candidate_dir / "materialization_audit.json"),
                "ok": materialization_audit.get("ok", False),
                "issues": materialization_audit.get("issues", []),
            },
            "package_health": {
                "path": str(health_path),
                "fatal_count": health.get("fatal_count", 0),
                "warning_count": health.get("warning_count", 0),
            },
            "target_eval": {},
            "preservation_eval": {},
            "full_eval_effect": {},
            "eval_assessments_path": str(candidate_dir / "eval" / "assessments.json"),
            "survivor_reason": "",
            "merge_material_reason": "",
            "parent_hard": parent_hard,
            "parent_soft": parent_soft,
            "score_repair_attempted": False,
            "score_repair_applied": False,
            "score_repair": {},
            "status": "created",
            "hard": None,
            "soft": None,
            "error": "",
        }
        if has_fatal_health_issues(health.get("issues", [])) and int(health.get("fatal_count", 0) or 0) > parent_fatal:
            candidate["status"] = "health_rejected"
            candidate["error"] = "candidate introduces new fatal package health issues"
        elif not materialization_audit.get("ok", False):
            candidate["status"] = "materialization_rejected"
            issue_codes = [
                str(issue.get("code") or "materialization_issue")
                for issue in materialization_audit.get("issues", [])
            ]
            candidate["error"] = "candidate package materialization failed: " + ", ".join(issue_codes)
        elif not files_changed:
            candidate["status"] = "no_change"
            candidate["error"] = "patcher produced no package file changes"
        else:
            try:
                assessments = await _call_evaluate_candidate(
                    evaluate_candidate_fn,
                    candidate_skills_dir,
                    candidate_dir / "eval",
                    20 + idx,
                )
                parent_for_target_eval = list(parent_assessments)
                candidate_for_target_eval = list(assessments)
                extra_eval_ids = _extra_target_eval_task_ids(
                    target,
                    parent_assessments=parent_assessments,
                )
                preservation_eval_ids = list(target.preservation_task_ids)
                extra_ids = _merge_unique_values(
                    extra_eval_ids,
                    preservation_eval_ids,
                    limit=4,
                )
                if extra_ids and _evaluate_fn_accepts_task_ids(evaluate_candidate_fn):
                    try:
                        extra_candidate = await _call_evaluate_candidate(
                            evaluate_candidate_fn,
                            candidate_skills_dir,
                            candidate_dir / "target_eval",
                            120 + idx,
                            task_ids=extra_ids,
                        )
                        extra_parent = await _call_evaluate_candidate(
                            evaluate_candidate_fn,
                            parent_skills_dir,
                            candidate_dir / "parent_target_eval",
                            220 + idx,
                            task_ids=extra_ids,
                        )
                        candidate_for_target_eval.extend(extra_candidate)
                        parent_for_target_eval.extend(extra_parent)
                        _write_workspace(
                            candidate_dir / "target_eval" / "assessments.json",
                            extra_candidate,
                        )
                        _write_workspace(
                            candidate_dir / "parent_target_eval" / "assessments.json",
                            extra_parent,
                        )
                    except Exception as extra_exc:  # noqa: BLE001
                        candidate["target_eval_extra_error"] = str(extra_exc)
                hard, soft = _score_assessments(assessments)
                candidate["hard"] = hard
                candidate["soft"] = soft
                candidate["full_eval_effect"] = _task_delta_summary(
                    parent_assessments=parent_assessments,
                    candidate_assessments=assessments,
                )
                candidate["target_eval"] = _target_eval_record(
                    parent_assessments=parent_for_target_eval,
                    candidate_assessments=candidate_for_target_eval,
                    target=target,
                )
                if preservation_eval_ids:
                    candidate["preservation_eval"] = _preservation_eval_record(
                        parent_assessments=parent_for_target_eval,
                        candidate_assessments=candidate_for_target_eval,
                        task_ids=preservation_eval_ids,
                    )
                candidate["status"] = "scored"
                _write_workspace(candidate_dir / "eval" / "assessments.json", assessments)
            except Exception as exc:  # noqa: BLE001
                candidate["status"] = "eval_error"
                candidate["error"] = str(exc)
        candidates.append(candidate)
        _write_workspace(candidate_dir / "summary.json", candidate)

    parent_tuple = (parent_hard, parent_soft)
    retry_candidates: list[dict[str, Any]] = []
    retry_source_candidates = [
        candidate for candidate in candidates
        if _candidate_needs_score_repair(candidate, parent_tuple)
    ]
    retry_source_candidates.sort(
        key=lambda item: (
            _target_eval_improved(item.get("target_eval") or {}),
            float(item.get("parent_soft") or parent_soft) - float(item.get("soft") or 0.0),
            float((item.get("target_eval") or {}).get("parent_soft") or 0.0)
            - float((item.get("target_eval") or {}).get("soft") or 0.0),
        ),
        reverse=True,
    )
    retry_limit = max(0, int(max_failed_candidate_retries_per_iter or 0))
    for candidate in retry_source_candidates[:retry_limit]:
        candidate["score_repair_attempted"] = True
        candidate["score_repair_applied_to_original"] = False
        idx = int(candidate.get("index", 0) or 0)
        retry_index = len(candidates) + len(retry_candidates)
        repair_record = await _retry_failed_candidate(
            batch_diagnoses_path=batch_diagnoses_path,
            candidate=candidate,
            retry_index=retry_index,
            parent_assessments=parent_assessments,
            parent_hard=parent_hard,
            parent_soft=parent_soft,
            parent_fatal=parent_fatal,
            parent_skills_dir=parent_skills_dir,
            inventory_context=inventory_context,
            evaluate_candidate_fn=evaluate_candidate_fn,
            model=model,
            project_root=project_root,
            cost_tracker=cost_tracker,
            overlay_path=overlay_path,
            momentum_memory_path=momentum_memory_path,
            meta_skill_path=meta_skill_path,
            package_health_report_path=package_health_report_path,
            anchor_outcome_context_path=anchor_outcome_context_path,
            regression_bank_context_path=regression_bank_context_path,
            external_knowledge_context_path=(
                Path(str((candidate.get("external_knowledge") or {}).get("context_path")))
                if (candidate.get("external_knowledge") or {}).get("context_path")
                else external_knowledge_context_path
            ),
            external_knowledge_index_path=external_knowledge_index_path,
            external_unit_outcomes_path=external_unit_outcomes_path,
            external_knowledge_json_path=(
                Path(str((candidate.get("external_knowledge") or {}).get("json_path")))
                if (candidate.get("external_knowledge") or {}).get("json_path")
                else None
            ),
        )
        candidate["score_repair"] = repair_record
        candidate["retry_candidate_index"] = retry_index
        candidate["retry_outcome"] = repair_record.get("retry_outcome") or "retry_reject"
        retry_candidate = repair_record.get("retry_candidate") or {}
        candidate["score_repair_generated_candidate"] = bool(retry_candidate)
        if retry_candidate and repair_record.get("retry_outcome") == "retry_survivor":
            retry_candidates.append(retry_candidate)
        if repair_record.get("retry_outcome") == "retry_survivor":
            candidate["score_repair_admitted"] = True
            candidate["score_repair_applied"] = True
        else:
            candidate["score_repair_admitted"] = False
        _write_workspace(output_dir / "candidates" / f"candidate_{idx:03d}" / "summary.json", candidate)
    if retry_candidates:
        candidates.extend(retry_candidates)

    scored = [c for c in candidates if c.get("status") == "scored"]
    scored.sort(key=_candidate_sort_key, reverse=True)
    min_hard = parent_hard + float(survivor_min_parent_delta or 0.0)
    survivor_pool: list[dict[str, Any]] = []
    for candidate in scored:
        reason = _candidate_survivor_reason(
            candidate,
            min_hard=min_hard,
            parent_soft=parent_soft,
        )
        if reason:
            candidate["survivor_reason"] = reason
            candidate["merge_material_reason"] = _candidate_merge_material_reason(candidate)
            survivor_pool.append(candidate)
    survivors = survivor_pool[: max(1, int(survivor_top_k or 1))]
    merge_survivors = [
        candidate for candidate in survivors if candidate.get("merge_material_reason")
    ]
    for candidate in candidates:
        candidate["pattern_effect"] = _candidate_pattern_effect(candidate)
    for candidate in candidates:
        idx = int(candidate.get("index", 0) or 0)
        _write_workspace(output_dir / "candidates" / f"candidate_{idx:03d}" / "summary.json", candidate)

    selected_source = "parent_no_survivor"
    selected_skill_dir = str(parent_skills_dir)
    selected_hard = parent_hard
    selected_soft = parent_soft
    merge_record: dict[str, Any] = {}
    merge_skip_reason = ""
    if len(survivors) == 1:
        best = survivors[0]
        best_tuple = (float(best.get("hard") or 0.0), float(best.get("soft") or 0.0))
        if _score_at_least(best_tuple, parent_tuple):
            selected_source = f"survivor:{best['index']}"
            selected_skill_dir = str(best["skill_dir"])
            selected_hard = best_tuple[0]
            selected_soft = best_tuple[1]
    elif survivors and (
        float(survivors[0].get("hard") or 0.0) >= 1.0 - 1e-9
        and float(survivors[0].get("soft") or 0.0) >= 1.0 - 1e-9
    ):
        best = survivors[0]
        best_tuple = (float(best.get("hard") or 0.0), float(best.get("soft") or 0.0))
        merge_skip_reason = "best_survivor_full_score"
        selected_source = f"survivor:{best['index']}"
        selected_skill_dir = str(best["skill_dir"])
        selected_hard = best_tuple[0]
        selected_soft = best_tuple[1]
    elif len(merge_survivors) > 1:
        merge_dir = output_dir / "merge"
        merge_skills_dir = merge_dir / "skills"
        base_survivor = merge_survivors[0]
        _copy_skill_root(Path(str(base_survivor["skill_dir"])), merge_skills_dir)
        merge_context_path = merge_dir / "survivor_merge_context.md"
        merge_context_path.parent.mkdir(parents=True, exist_ok=True)
        merge_context_path.write_text(
            _survivor_merge_context(
                merge_survivors,
                parent_skills_dir=parent_skills_dir,
            ),
            encoding="utf-8",
        )
        fingerprints_before = skill_file_fingerprints(merge_skills_dir / "xlsx")
        merge_output = await run_patch(
            batch_diagnoses_path,
            merge_skills_dir,
            model,
            project_root,
            cost_tracker,
            merge_dir,
            overlay_path=_existing_path(overlay_path),
            momentum_memory_path=_existing_path(momentum_memory_path),
            meta_skill_path=_existing_path(meta_skill_path),
            package_health_report_path=_existing_path(package_health_report_path),
            anchor_outcome_context_path=_existing_path(anchor_outcome_context_path),
            regression_bank_context_path=_existing_path(regression_bank_context_path),
            external_knowledge_context_path=_existing_path(external_knowledge_context_path),
            evolution_context_path=merge_context_path,
            candidate_strategy="merge_survivor_patterns",
        )
        sidecar_cleanup = _remove_optimizer_sidecar_files(
            merge_skills_dir,
            merge_dir / "optimizer_sidecar_cleanup_llm.json",
        )
        if sidecar_cleanup.get("removed_files"):
            merge_output = (
                merge_output.rstrip()
                + "\n\n[OPTIMIZER SIDECAR CLEANUP] "
                + ", ".join(sidecar_cleanup.get("removed_files") or [])
            )
        fingerprints_after = skill_file_fingerprints(merge_skills_dir / "xlsx")
        merge_changed = changed_skill_files(fingerprints_before, fingerprints_after)
        fallback_merge_applied = False
        if _patch_failed(merge_output) or not merge_changed:
            fallback_output = _apply_survivor_merge_fallback(
                merge_skills_dir=merge_skills_dir,
                survivors=merge_survivors,
                merge_dir=merge_dir,
            )
            fingerprints_after = skill_file_fingerprints(merge_skills_dir / "xlsx")
            merge_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            merge_output = merge_output.rstrip() + "\n\n" + fallback_output
            fallback_merge_applied = bool(merge_changed)
        merge_dedupe_report = dedupe_l2_reference_pointers(
            merge_skills_dir / "xlsx",
            merge_dir / "l2_pointer_dedupe.json",
        )
        if merge_dedupe_report.get("changed"):
            fingerprints_after = skill_file_fingerprints(merge_skills_dir / "xlsx")
            merge_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            merge_output = merge_output.rstrip() + "\n\n[L2 POINTER DEDUPE] SKILL.md"
        merge_import_repair = repair_l3_common_imports(
            merge_skills_dir / "xlsx",
            merge_dir / "l3_common_import_repair.json",
        )
        if merge_import_repair.get("changed"):
            fingerprints_after = skill_file_fingerprints(merge_skills_dir / "xlsx")
            merge_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            repaired_files = ", ".join(merge_import_repair.get("changed_files") or [])
            merge_output = (
                merge_output.rstrip()
                + "\n\n[L3 COMMON IMPORT REPAIR] "
                + repaired_files
            )
        merge_health_path = merge_dir / "package_health.json"
        merge_health = write_package_health_report(merge_skills_dir / "xlsx", merge_health_path)
        health_fallback_merge_applied = False
        merge_health, deterministic_merge_health_output, deterministic_merge_health_applied = (
            _apply_deterministic_package_health_repair(
                skill_root=merge_skills_dir,
                work_dir=merge_dir,
                health=merge_health,
                health_path=merge_health_path,
                parent_fatal=parent_fatal,
                patcher_changed_files=merge_changed,
                target=_package_health_repair_target("merge_survivor_patterns"),
                include_target_reference=False,
                marker="DETERMINISTIC MERGE HEALTH REPAIR",
            )
        )
        if deterministic_merge_health_output:
            fingerprints_after = skill_file_fingerprints(merge_skills_dir / "xlsx")
            merge_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            merge_output = merge_output.rstrip() + "\n\n" + deterministic_merge_health_output
        if has_fatal_health_issues(merge_health.get("issues", [])) and int(merge_health.get("fatal_count", 0) or 0) > parent_fatal:
            rejected_dir = merge_dir / "health_rejected_generated_skills"
            if rejected_dir.exists():
                shutil.rmtree(rejected_dir)
            if (merge_skills_dir / "xlsx").exists():
                shutil.copytree(merge_skills_dir / "xlsx", rejected_dir / "xlsx")
            _copy_skill_root(Path(str(base_survivor["skill_dir"])), merge_skills_dir)
            fallback_output = _apply_survivor_merge_fallback(
                merge_skills_dir=merge_skills_dir,
                survivors=merge_survivors,
                merge_dir=merge_dir,
            )
            fingerprints_after = skill_file_fingerprints(merge_skills_dir / "xlsx")
            merge_changed = changed_skill_files(fingerprints_before, fingerprints_after)
            merge_output = merge_output.rstrip() + "\n\n[HEALTH-REJECTED MERGE CLEAN FALLBACK]\n" + fallback_output
            fallback_merge_applied = True
            health_fallback_merge_applied = True
            merge_dedupe_report = dedupe_l2_reference_pointers(
                merge_skills_dir / "xlsx",
                merge_dir / "l2_pointer_dedupe_after_health.json",
            )
            if merge_dedupe_report.get("changed"):
                fingerprints_after = skill_file_fingerprints(merge_skills_dir / "xlsx")
                merge_changed = changed_skill_files(fingerprints_before, fingerprints_after)
                merge_output = merge_output.rstrip() + "\n\n[L2 POINTER DEDUPE AFTER HEALTH FALLBACK] SKILL.md"
            merge_import_repair_after_health = repair_l3_common_imports(
                merge_skills_dir / "xlsx",
                merge_dir / "l3_common_import_repair_after_health.json",
            )
            if merge_import_repair_after_health.get("changed"):
                fingerprints_after = skill_file_fingerprints(merge_skills_dir / "xlsx")
                merge_changed = changed_skill_files(fingerprints_before, fingerprints_after)
                repaired_files = ", ".join(merge_import_repair_after_health.get("changed_files") or [])
                merge_output = (
                    merge_output.rstrip()
                    + "\n\n[L3 COMMON IMPORT REPAIR AFTER HEALTH FALLBACK] "
                    + repaired_files
                )
            merge_health = write_package_health_report(merge_skills_dir / "xlsx", merge_health_path)
            merge_health, deterministic_after_fallback_output, deterministic_after_fallback_applied = (
                _apply_deterministic_package_health_repair(
                    skill_root=merge_skills_dir,
                    work_dir=merge_dir,
                    health=merge_health,
                    health_path=merge_health_path,
                    parent_fatal=parent_fatal,
                    patcher_changed_files=merge_changed,
                    target=_package_health_repair_target("merge_survivor_patterns"),
                    include_target_reference=False,
                    marker="DETERMINISTIC MERGE HEALTH REPAIR AFTER FALLBACK",
                )
            )
            if deterministic_after_fallback_output:
                fingerprints_after = skill_file_fingerprints(merge_skills_dir / "xlsx")
                merge_changed = changed_skill_files(fingerprints_before, fingerprints_after)
                merge_output = merge_output.rstrip() + "\n\n" + deterministic_after_fallback_output
                deterministic_merge_health_applied = (
                    deterministic_merge_health_applied or deterministic_after_fallback_applied
                )
        merge_record = {
            "strategy": "merge_survivor_patterns",
            "skill_dir": str(merge_skills_dir),
            "patch_output": merge_output,
            "changed_files": merge_changed,
            "package_health": {
                "path": str(merge_health_path),
                "fatal_count": merge_health.get("fatal_count", 0),
                "warning_count": merge_health.get("warning_count", 0),
            },
            "survivor_indices": [int(c["index"]) for c in merge_survivors],
            "fallback_merge_applied": fallback_merge_applied,
            "health_fallback_merge_applied": health_fallback_merge_applied,
            "deterministic_health_repair_applied": deterministic_merge_health_applied,
            "score_fallback_merge_applied": False,
            "llm_merge_record": {},
            "status": "created",
            "hard": None,
            "soft": None,
            "eval_assessments_path": str(merge_dir / "eval" / "assessments.json"),
            "error": "",
        }
        if has_fatal_health_issues(merge_health.get("issues", [])) and int(merge_health.get("fatal_count", 0) or 0) > parent_fatal:
            merge_record["status"] = "health_rejected"
            merge_record["error"] = "merged candidate introduces new fatal package health issues"
        elif not merge_changed:
            merge_record["status"] = "no_change"
            merge_record["error"] = "merge patcher produced no package file changes"
        else:
            try:
                merge_assessments = await evaluate_candidate_fn(merge_skills_dir, merge_dir / "eval", 90)
                merge_hard, merge_soft = _score_assessments(merge_assessments)
                merge_record["hard"] = merge_hard
                merge_record["soft"] = merge_soft
                merge_record["status"] = "scored"
                _write_workspace(merge_dir / "eval" / "assessments.json", merge_assessments)
            except Exception as exc:  # noqa: BLE001
                merge_record["status"] = "eval_error"
                merge_record["error"] = str(exc)
        _write_workspace(merge_dir / "summary.json", merge_record)
        best = survivors[0]
        best_tuple = (float(best.get("hard") or 0.0), float(best.get("soft") or 0.0))
        merge_tuple = _record_score_tuple(merge_record)
        if merge_record.get("status") == "scored" and _score_below(merge_tuple, best_tuple):
            underperforming_merge_record = dict(merge_record)
            _write_workspace(
                merge_dir / "underperforming_merge_record.json",
                underperforming_merge_record,
            )
            repair_record = await _retry_underperforming_merge(
                batch_diagnoses_path=batch_diagnoses_path,
                merge_record=underperforming_merge_record,
                survivors=merge_survivors,
                parent_assessments=parent_assessments,
                parent_hard=parent_hard,
                parent_soft=parent_soft,
                parent_fatal=parent_fatal,
                parent_skills_dir=parent_skills_dir,
                merge_skills_dir=merge_skills_dir,
                merge_dir=merge_dir,
                evaluate_candidate_fn=evaluate_candidate_fn,
                model=model,
                project_root=project_root,
                cost_tracker=cost_tracker,
                overlay_path=overlay_path,
                momentum_memory_path=momentum_memory_path,
                meta_skill_path=meta_skill_path,
                package_health_report_path=package_health_report_path,
                anchor_outcome_context_path=anchor_outcome_context_path,
                regression_bank_context_path=regression_bank_context_path,
                external_knowledge_context_path=external_knowledge_context_path,
            )
            merge_record["underperforming_merge_record"] = underperforming_merge_record
            merge_record["underperforming_repair"] = repair_record
            if repair_record.get("status") == "scored" and repair_record.get("accepted"):
                merge_record["status"] = "retry_scored"
                merge_record["hard"] = repair_record.get("hard")
                merge_record["soft"] = repair_record.get("soft")
                merge_record["skill_dir"] = repair_record.get("skill_dir") or str(merge_skills_dir)
                merge_record["eval_assessments_path"] = repair_record.get("eval_assessments_path")
                merge_record["changed_files_after_retry"] = repair_record.get("changed_files") or []
                merge_record["package_health_after_retry"] = repair_record.get("package_health") or {}
                merge_record["patch_output"] = (
                    str(merge_record.get("patch_output") or "").rstrip()
                    + "\n\n[UNDERPERFORMING MERGE RETRY]\n"
                    + str(repair_record.get("patch_output") or "").strip()
                ).rstrip()
                merge_tuple = _record_score_tuple(repair_record)
            else:
                merge_tuple = _record_score_tuple(underperforming_merge_record)
            _write_workspace(merge_dir / "summary.json", merge_record)
        merge_record["acceptance_floor"] = "best_survivor"
        merge_record["accepted_if_at_least_parent"] = False
        merge_record["accepted_if_at_least_best_survivor"] = True
        merge_record["best_survivor_index"] = int(best.get("index", -1))
        merge_record["best_survivor_hard"] = best_tuple[0]
        merge_record["best_survivor_soft"] = best_tuple[1]
        if merge_record.get("status") in {"scored", "retry_scored"} and _score_at_least(merge_tuple, best_tuple):
            selected_source = "merged_survivors"
            selected_skill_dir = str(merge_record.get("skill_dir") or merge_skills_dir)
            selected_hard = merge_tuple[0]
            selected_soft = merge_tuple[1]
        elif _score_at_least(best_tuple, parent_tuple):
            if merge_record.get("status") in {"scored", "retry_scored"}:
                merge_record["score_fallback_merge_applied"] = True
                merge_record["score_fallback_reason"] = (
                    "merged_survivors_scored_below_best_survivor"
                )
            selected_source = f"fallback_survivor:{best['index']}"
            selected_skill_dir = str(best["skill_dir"])
            selected_hard = best_tuple[0]
            selected_soft = best_tuple[1]
        else:
            selected_source = "parent_no_survivor"
            selected_skill_dir = str(parent_skills_dir)
            selected_hard = parent_hard
            selected_soft = parent_soft
        _write_workspace(merge_dir / "summary.json", merge_record)
    elif len(survivors) > 1:
        best = survivors[0]
        best_tuple = (float(best.get("hard") or 0.0), float(best.get("soft") or 0.0))
        if _score_at_least(best_tuple, parent_tuple):
            selected_source = f"fallback_survivor:{best['index']}"
            selected_skill_dir = str(best["skill_dir"])
            selected_hard = best_tuple[0]
            selected_soft = best_tuple[1]

    _refresh_candidate_effect_selection(
        candidates=candidates,
        selected_source=selected_source,
        merge_record=merge_record,
    )
    _write_candidate_effect_artifacts(output_dir, candidates)
    for candidate in candidates:
        idx = int(candidate.get("index", 0) or 0)
        _write_workspace(output_dir / "candidates" / f"candidate_{idx:03d}" / "summary.json", candidate)

    if selected_source != "parent_no_survivor":
        _copy_skill_root(Path(selected_skill_dir), parent_skills_dir)

    if external_unit_outcomes_path is not None:
        rows: list[dict[str, Any]] = []
        for candidate in candidates:
            external_json_path = (candidate.get("external_knowledge") or {}).get("json_path")
            rows.extend(
                build_external_unit_outcome_records(
                    iteration=iteration,
                    candidate=candidate,
                    selected_json_path=Path(external_json_path) if external_json_path else None,
                    decision=candidate.get("external_knowledge_decision") or {},
                    parent_hard=parent_hard,
                    parent_soft=parent_soft,
                    selected_source=selected_source,
                    merge_record=merge_record,
                )
            )
        append_external_unit_outcomes(external_unit_outcomes_path, rows)

    _append_pattern_backlog_outcomes(
        pattern_backlog_path=pattern_backlog_path,
        output_dir=output_dir,
        iteration=iteration,
        candidates=candidates,
        selected_source=selected_source,
    )
    final_backlog_state = (
        _backlog_state_from_events(pattern_backlog_path)
        if pattern_backlog_path
        else backlog_state
    )

    candidate_effects = [candidate.get("pattern_effect") or {} for candidate in candidates]
    dynamic_external_summary = _dynamic_external_iteration_summary(
        candidates,
        enabled=bool(dynamic_external_units),
    )
    payload = {
        "search_algorithm": "pattern_evolutionary_search",
        "candidate_generation_mode": "one_candidate_per_pattern_sequential",
        "parent_skill_dir": str(parent_skills_dir),
        "parent_hard": parent_hard,
        "parent_soft": parent_soft,
        "parent_health": parent_health,
        "targets": [target.to_dict() for target in targets],
        "skipped_targets": [target.to_dict() for target in skipped_targets],
        "backlog_added_targets": backlog_added_targets,
        "backlog_precheck": backlog_precheck_records,
        "pattern_backlog": {
            "path": str(pattern_backlog_path) if pattern_backlog_path else "",
            "active_count": len(final_backlog_state) if pattern_backlog_path else 0,
            "active_path": str(output_dir / "pattern_backlog_active.json") if pattern_backlog_path else "",
            "context_path": str(output_dir / "pattern_backlog.md") if pattern_backlog_path else "",
        },
        "candidates": candidates,
        "survivors": survivors,
        "candidate_effects": candidate_effects,
        "merge_survivor_indices": [
            int(candidate["index"])
            for candidate in survivors
            if candidate.get("merge_material_reason")
        ],
        "merge": merge_record,
        "merge_skip_reason": merge_skip_reason,
        "selected_source": selected_source,
        "selected_skill_dir": selected_skill_dir,
        "selected_hard": selected_hard,
        "selected_soft": selected_soft,
        "accepted_candidate": selected_source != "parent_no_survivor",
        "external_unit_outcomes_path": str(external_unit_outcomes_path) if external_unit_outcomes_path else "",
        "dynamic_external_units": dynamic_external_summary,
        "regression_bank_path": str(regression_bank_path) if regression_bank_path else "",
        "regression_bank_context_path": str(regression_bank_context_path) if regression_bank_context_path else "",
        "pattern_count": len(targets),
        "skipped_target_count": len(skipped_targets),
        "candidate_count": len(candidates),
        "max_patterns_requested": int(max_patterns or 0),
        "max_patterns": 0,
        "survivor_top_k": int(survivor_top_k or 0),
        "survivor_min_parent_delta": float(survivor_min_parent_delta or 0.0),
        "max_failed_candidate_retries_per_iter": retry_limit,
    }
    repair_outcomes = _write_repair_outcome_artifacts(
        output_dir,
        iteration=iteration,
        evolution_record=payload,
    )
    retry_outcomes = _write_retry_outcome_artifacts(output_dir, repair_outcomes)
    payload["repair_outcomes_path"] = str(output_dir / "repair_outcomes.json")
    payload["repair_outcome_count"] = len(repair_outcomes)
    payload["retry_outcomes_path"] = str(output_dir / "retry_outcomes.json")
    payload["retry_outcome_count"] = len(retry_outcomes)
    _write_workspace(summary_path, payload)
    _write_selection_md(output_dir / "selection.md", payload)
    return payload

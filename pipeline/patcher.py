"""Skill patch stage.

The patcher reads the current task evidence, optional momentum overlay, and
current skill files. It evolves the skill in place by writing new content via
the write_file tool. In the current pipeline every patch is accepted; skill
snapshots are kept for forensics.
"""

import asyncio
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

from agents import Agent, Runner

from pipeline.helpers import _build_file_tools, _resolve_model
from pipeline.meta_skill import format_patcher_meta_skill_context
from prompts.patcher import (
    COMPACT_EVOLUTION_PATCHER_PROMPT,
    HEALTH_REPAIR_PATCHER_PROMPT,
    PATCHER_PROMPT,
)
from runners.cost_tracker import CostTracker
from runners.model_settings import get_model_settings
from runners.trajectory_logger import TrajectoryLogger, stream_with_logging


WORKFLOW_LOCALIZATION_SOURCE_PRIORITY = {
    "diagnoser": 30,
    "diagnosis": 30,
    "retriever": 20,
    "external_retriever": 20,
    "dynamic_extractor": 10,
    "extractor": 10,
}

WORKFLOW_LOCALIZATION_FIELDS = (
    "primary_file_hint",
    "patch_section_hint",
    "patch_edit_hint",
    "workflow_node_hint",
    "related_verifier_hint",
    "scope_boundary",
)


def _read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"_read_error": str(exc)}
    return payload if isinstance(payload, dict) else {"_read_error": "json_root_not_object"}


def _read_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return rows
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _infer_workflow_hints_path(batch_diagnoses_path: Path) -> Path:
    return batch_diagnoses_path.with_name("workflow_hints.jsonl")


def _infer_external_knowledge_json_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    candidate = path.with_suffix(".json")
    return candidate if candidate.exists() else None


def _normalize_hint_text(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower() in {"", "none", "(none)", "n/a", "na", "unknown", "(unknown)"}:
        return ""
    return text


def _normalize_skill_file_hint(value: Any) -> str:
    text = _normalize_hint_text(value).replace("\\", "/").removeprefix("./")
    if not text or text.startswith("/"):
        return ""
    parts = [part for part in text.split("/") if part]
    if not parts or any(part in {".", ".."} or part.startswith(".") for part in parts):
        return ""
    normalized = "/".join(parts)
    if normalized == "xlsx/SKILL.md":
        return normalized
    if re.fullmatch(r"xlsx/references/[A-Za-z0-9_.\-/]+\.md", normalized):
        return normalized
    return ""


def _anchor_reference_hint(anchor: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(anchor or "").strip()).strip("-")
    return f"xlsx/references/{safe}.md" if safe else ""


def _normalize_signal(row: dict[str, Any], source: str) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None
    status = str(row.get("status") or "usable")
    if status == "ignored" or row.get("target_facing") is False:
        return None
    anchor = _normalize_hint_text(row.get("anchor") or row.get("selected_anchor"))
    if not anchor:
        return None
    signal = {
        "source": source,
        "status": status,
        "anchor": anchor,
        "pattern_id": _normalize_hint_text(row.get("pattern_id")),
        "task_id": _normalize_hint_text(row.get("task_id")),
        "diagnosis_task_ids": [
            str(item)
            for item in (row.get("diagnosis_task_ids") or [])
            if str(item or "").strip()
        ],
        "secondary_files_hint": [],
    }
    for field in WORKFLOW_LOCALIZATION_FIELDS:
        signal[field] = _normalize_hint_text(row.get(field))
    signal["primary_file_hint"] = _normalize_skill_file_hint(signal.get("primary_file_hint"))
    secondary = row.get("secondary_files_hint") or []
    if isinstance(secondary, str):
        secondary = re.split(r"[,;\n]+", secondary)
    if isinstance(secondary, list):
        signal["secondary_files_hint"] = [
            normalized
            for normalized in (_normalize_skill_file_hint(item) for item in secondary)
            if normalized
        ]
    if not signal["primary_file_hint"]:
        signal["primary_file_hint"] = _anchor_reference_hint(anchor)
    return signal


def _retriever_hints_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    hints: list[dict[str, Any]] = []
    for block in payload.get("matched") or []:
        if not isinstance(block, dict):
            continue
        anchor = _normalize_hint_text(block.get("anchor"))
        if not anchor:
            continue
        proposal = block.get("reference_upgrade_proposal") or {}
        target_reference = _normalize_hint_text(proposal.get("target_reference"))
        primary = ""
        if target_reference:
            primary = target_reference.replace("\\", "/").removeprefix("./")
            if primary.startswith("references/"):
                primary = f"xlsx/{primary}"
            elif primary.startswith("xlsx/"):
                primary = primary
            else:
                primary = f"xlsx/references/{Path(primary).name}"
        section = ""
        required_sections = proposal.get("required_l3_sections") or []
        if isinstance(required_sections, list) and required_sections:
            section = _normalize_hint_text(required_sections[0])
        verification = proposal.get("verification_must_include") or []
        verifier_hint = ""
        if isinstance(verification, list) and verification:
            verifier_hint = _normalize_hint_text(verification[0])
        hints.append(
            {
                "source": "retriever",
                "status": "usable",
                "target_facing": True,
                "anchor": anchor,
                "primary_file_hint": _normalize_skill_file_hint(primary),
                "patch_section_hint": section,
                "patch_edit_hint": (
                    "edit_existing_l3"
                    if _normalize_hint_text(proposal.get("upgrade_action"))
                    else ""
                ),
                "related_verifier_hint": verifier_hint,
            }
        )
    return hints


def _merge_value(
    target: dict[str, Any],
    field: str,
    value: Any,
    source: str,
    conflicts: list[dict[str, Any]],
) -> None:
    if field == "secondary_files_hint":
        existing = list(target.get(field) or [])
        for item in value or []:
            if item and item not in existing:
                existing.append(item)
        target[field] = existing
        return
    text = _normalize_hint_text(value)
    if not text:
        return
    existing = _normalize_hint_text(target.get(field))
    if not existing:
        target[field] = text
        target.setdefault("field_sources", {})[field] = source
        return
    if existing != text and target.get("field_sources", {}).get(field) != source:
        conflicts.append(
            {
                "anchor": target.get("anchor", ""),
                "field": field,
                "kept": existing,
                "kept_source": target.get("field_sources", {}).get(field, ""),
                "dropped": text,
                "dropped_source": source,
            }
        )


def _merge_workflow_localization_context(
    *,
    diagnosis_hints: list[dict[str, Any]],
    retriever_hints: Optional[list[dict[str, Any]]] = None,
    extractor_hints: Optional[list[dict[str, Any]]] = None,
    health_repair_only: bool = False,
    target_anchor: Optional[str] = None,
) -> dict[str, Any]:
    if health_repair_only:
        return {
            "schema_version": 1,
            "context_status": "not_applicable",
            "fallback_reason": "health_repair_only",
            "targets": [],
            "conflicts": [],
            "warnings": [],
        }

    signals: list[dict[str, Any]] = []
    for source, rows in (
        ("diagnoser", diagnosis_hints),
        ("retriever", retriever_hints or []),
        ("dynamic_extractor", extractor_hints or []),
    ):
        for row in rows:
            normalized = _normalize_signal(row, source)
            if normalized is not None:
                signals.append(normalized)

    preferred = _normalize_hint_text(target_anchor)
    if preferred:
        signals = [signal for signal in signals if signal.get("anchor") == preferred]
    if not signals:
        return {
            "schema_version": 1,
            "context_status": "absent",
            "fallback_reason": "no_workflow_localization_signals",
            "targets": [],
            "conflicts": [],
            "warnings": [],
        }

    signals.sort(
        key=lambda signal: WORKFLOW_LOCALIZATION_SOURCE_PRIORITY.get(str(signal.get("source")), 0),
        reverse=True,
    )
    targets_by_anchor: dict[str, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    for signal in signals:
        source = str(signal.get("source") or "")
        source_counts[source] = source_counts.get(source, 0) + 1
        anchor = str(signal.get("anchor") or "")
        target = targets_by_anchor.setdefault(
            anchor,
            {
                "anchor": anchor,
                "pattern_id": "",
                "status": "usable",
                "diagnosis_task_ids": [],
                "primary_file_hint": "",
                "secondary_files_hint": [],
                "patch_section_hint": "",
                "patch_edit_hint": "",
                "workflow_node_hint": "",
                "related_verifier_hint": "",
                "scope_boundary": "",
                "field_sources": {},
            },
        )
        if signal.get("status") != "usable":
            target["status"] = "partial"
        if signal.get("pattern_id") and not target.get("pattern_id"):
            target["pattern_id"] = signal["pattern_id"]
        task_ids = list(target.get("diagnosis_task_ids") or [])
        for item in [signal.get("task_id"), *(signal.get("diagnosis_task_ids") or [])]:
            if item and item not in task_ids:
                task_ids.append(item)
        target["diagnosis_task_ids"] = task_ids
        for field in (*WORKFLOW_LOCALIZATION_FIELDS, "secondary_files_hint"):
            _merge_value(target, field, signal.get(field), source, conflicts)

    targets = list(targets_by_anchor.values())
    for target in targets:
        target.pop("field_sources", None)
    status = "usable"
    if conflicts:
        status = "conflicted"
    elif any(target.get("status") != "usable" for target in targets):
        status = "partial"
    return {
        "schema_version": 1,
        "context_status": status,
        "fallback_reason": "none",
        "targets": targets,
        "conflicts": conflicts,
        "warnings": [],
        "source_counts": source_counts,
    }


def _build_workflow_localization_context(
    *,
    batch_diagnoses_path: Path,
    external_knowledge_context_path: Path | None = None,
    workflow_hints_path: Path | None = None,
    health_repair_only: bool = False,
    target_anchor: Optional[str] = None,
) -> dict[str, Any]:
    workflow_path = workflow_hints_path or _infer_workflow_hints_path(batch_diagnoses_path)
    external_json_path = _infer_external_knowledge_json_path(external_knowledge_context_path)
    diagnosis_hints = _read_jsonl(workflow_path)
    retriever_hints = _retriever_hints_from_payload(_read_json(external_json_path))
    context = _merge_workflow_localization_context(
        diagnosis_hints=diagnosis_hints,
        retriever_hints=retriever_hints,
        health_repair_only=health_repair_only,
        target_anchor=target_anchor,
    )
    context["inputs"] = {
        "workflow_hints_path": str(workflow_path) if workflow_path.exists() else "",
        "external_knowledge_json_path": str(external_json_path) if external_json_path else "",
    }
    return context


def _render_workflow_localization_context(context: dict[str, Any]) -> str:
    lines = [
        "# Workflow Localization Context",
        "",
        f"- schema_version: {context.get('schema_version', 1)}",
        f"- context_status: {context.get('context_status', 'absent')}",
        f"- fallback_reason: {context.get('fallback_reason', 'none')}",
        "",
        "Use these hints to choose the first file, section, and edit kind to try. They do not override diagnosis evidence, current skill contents, package health, or candidate strategy.",
    ]
    if context.get("conflicts"):
        lines.extend(["", "## Conflicts"])
        for conflict in context.get("conflicts") or []:
            lines.append(
                "- "
                f"{conflict.get('anchor')}: {conflict.get('field')} kept "
                f"`{conflict.get('kept')}` from {conflict.get('kept_source')} "
                f"over `{conflict.get('dropped')}` from {conflict.get('dropped_source')}"
            )
    for target in context.get("targets") or []:
        lines.extend(["", f"## Target Anchor: {target.get('anchor', '')}"])
        for field in (
            "pattern_id",
            "status",
            "diagnosis_task_ids",
            "primary_file_hint",
            "secondary_files_hint",
            "patch_section_hint",
            "patch_edit_hint",
            "workflow_node_hint",
            "related_verifier_hint",
            "scope_boundary",
        ):
            value = target.get(field)
            if value:
                lines.append(f"- {field}: {value}")
    lines.extend(
        [
            "",
            "Final answer requirement when this context is present:",
            "WORKFLOW_LOCALIZATION_AUDIT",
            "workflow_context_used: true | false",
            "target_file: <path or none>",
            "target_section: <heading or none>",
            "edit_kind_used: <edit kind or none>",
            "fallback_reason: none | missing_file | missing_section | conflicting_hint | already_covered | no_safe_patch",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def _snapshot_skill_files(skills_dir: Path) -> dict[str, str]:
    skill_dir = skills_dir if skills_dir.name == "xlsx" else skills_dir / "xlsx"
    files = [skill_dir / "SKILL.md"]
    refs_dir = skill_dir / "references"
    if refs_dir.exists():
        files.extend(sorted(path for path in refs_dir.iterdir() if path.is_file()))
    snapshot: dict[str, str] = {}
    root = skill_dir.parent
    for path in files:
        if path.exists() and path.is_file():
            rel = path.relative_to(root).as_posix()
            snapshot[rel] = path.read_text(encoding="utf-8", errors="replace")
    return snapshot


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _markdown_section_hashes(text: str) -> dict[str, str]:
    matches = list(re.finditer(r"^(#{1,6})\s+(.+?)\s*$", text, flags=re.MULTILINE))
    if not matches:
        return {"__whole_file__": _text_hash(text)}
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        title = match.group(2).strip()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[title] = _text_hash(text[match.start():end])
    return sections


def _changed_markdown_sections(before: str, after: str) -> list[str]:
    before_sections = _markdown_section_hashes(before)
    after_sections = _markdown_section_hashes(after)
    changed = [
        name
        for name, digest in after_sections.items()
        if before_sections.get(name) != digest
    ]
    return changed or (["__whole_file__"] if before != after else [])


def _parse_workflow_localization_audit(output: str) -> dict[str, str]:
    match = re.search(
        r"WORKFLOW_LOCALIZATION_AUDIT\s*(.*?)(?:\n[A-Z][A-Z0-9_ ]{4,}\n|\Z)",
        str(output or ""),
        flags=re.DOTALL,
    )
    if not match:
        return {}
    audit: dict[str, str] = {}
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower().replace(" ", "_")
        if key:
            audit[key] = value.strip()
    return audit


def _compute_patch_workflow_hit(
    context: dict[str, Any],
    before_snapshot: dict[str, str],
    after_snapshot: dict[str, str],
    model_audit: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    status = str(context.get("context_status") or "absent")
    changed_files = sorted(
        path
        for path in set(before_snapshot) | set(after_snapshot)
        if before_snapshot.get(path) != after_snapshot.get(path)
    )
    changed_sections = {
        path: _changed_markdown_sections(before_snapshot.get(path, ""), after_snapshot.get(path, ""))
        for path in changed_files
    }
    if status in {"absent", "not_applicable"}:
        return {
            "schema_version": 1,
            "context_status": status,
            "changed_files": changed_files,
            "changed_sections": changed_sections,
            "hint_file_hit": "not_applicable",
            "hint_section_hit": "not_applicable",
            "edit_kind_hit": "not_applicable",
            "model_audit": model_audit or {},
            "warnings": [],
        }

    targets = context.get("targets") or []
    primary_files = {
        str(target.get("primary_file_hint") or "")
        for target in targets
        if target.get("primary_file_hint")
    }
    hinted_files = set(primary_files)
    for target in targets:
        hinted_files.update(str(item) for item in target.get("secondary_files_hint") or [] if item)
    changed_set = set(changed_files)
    if changed_set & primary_files:
        file_hit = "yes"
    elif changed_set & hinted_files:
        file_hit = "partial"
    elif changed_files:
        file_hit = "no"
    else:
        file_hit = "no_changes"

    section_hit = "not_applicable"
    hinted_sections = [
        str(target.get("patch_section_hint") or "")
        for target in targets
        if target.get("patch_section_hint")
    ]
    if hinted_sections and changed_files:
        normalized_hints = [section.lower() for section in hinted_sections]
        changed_names = [
            section.lower()
            for file_sections in changed_sections.values()
            for section in file_sections
        ]
        if any(hint == section for hint in normalized_hints for section in changed_names):
            section_hit = "yes"
        elif file_hit in {"yes", "partial"}:
            section_hit = "partial"
        else:
            section_hit = "no"

    edit_kind_hit = "unknown"
    expected_edits = {
        str(target.get("patch_edit_hint") or "")
        for target in targets
        if target.get("patch_edit_hint")
    }
    used_edit = str((model_audit or {}).get("edit_kind_used") or "")
    if expected_edits and used_edit:
        edit_kind_hit = "matched" if used_edit in expected_edits else "mismatch"
    elif not expected_edits:
        edit_kind_hit = "not_applicable"

    return {
        "schema_version": 1,
        "context_status": status,
        "changed_files": changed_files,
        "changed_sections": changed_sections,
        "hint_file_hit": file_hit,
        "hint_section_hit": section_hit,
        "edit_kind_hit": edit_kind_hit,
        "model_audit": model_audit or {},
        "warnings": [],
    }


async def run_patch(
    batch_diagnoses_path: Path,
    skills_dir: Path,
    model: str,
    project_root: Path,
    cost_tracker: CostTracker,
    iter_dir: Path,
    overlay_path: Optional[Path] = None,
    momentum_memory_path: Optional[Path] = None,
    meta_skill_path: Optional[Path] = None,
    package_health_report_path: Optional[Path] = None,
    anchor_outcome_context_path: Optional[Path] = None,
    regression_bank_context_path: Optional[Path] = None,
    external_knowledge_context_path: Optional[Path] = None,
    evolution_context_path: Optional[Path] = None,
    candidate_strategy: Optional[str] = None,
    health_repair_only: bool = False,
) -> str:
    """Run the patcher agent to evolve the skill."""
    read_file, write_file = _build_file_tools(
        project_root,
        allowed_write_paths={skills_dir},
    )
    is_evolution_candidate = bool(candidate_strategy)
    if health_repair_only:
        instructions = HEALTH_REPAIR_PATCHER_PROMPT
    elif is_evolution_candidate:
        instructions = COMPACT_EVOLUTION_PATCHER_PROMPT
    else:
        instructions = PATCHER_PROMPT

    agent = Agent(
        name="Patcher",
        instructions=instructions,
        model=_resolve_model(model),
        model_settings=get_model_settings(model),
        tools=[read_file, write_file],
    )

    # List actual files so the agent doesn't guess filenames
    skill_dir = skills_dir / "xlsx"
    skill_files = [str(skill_dir / "SKILL.md")]
    refs_dir = skill_dir / "references"
    if refs_dir.exists():
        for f in sorted(refs_dir.iterdir()):
            if f.is_file():
                skill_files.append(str(f))

    before_skill_snapshot = _snapshot_skill_files(skills_dir)
    workflow_context = _build_workflow_localization_context(
        batch_diagnoses_path=batch_diagnoses_path,
        external_knowledge_context_path=external_knowledge_context_path,
        health_repair_only=health_repair_only,
    )
    workflow_context_md_path: Path | None = None
    try:
        iter_dir.mkdir(parents=True, exist_ok=True)
        workflow_context_path = iter_dir / "patcher_workflow_context.json"
        workflow_context_path.write_text(
            json.dumps(workflow_context, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        if workflow_context.get("context_status") not in {"absent", "not_applicable"}:
            workflow_context_md_path = iter_dir / "patcher_workflow_context.md"
            workflow_context_md_path.write_text(
                _render_workflow_localization_context(workflow_context),
                encoding="utf-8",
            )
    except OSError as exc:
        workflow_context.setdefault("warnings", []).append(f"context_write_failed:{exc}")

    if health_repair_only:
        query = (
            "Repair package-health issues only. Do not add new mechanisms, "
            "new anchors, or unrelated batch fixes.\n\n"
            f"Original diagnoses: {batch_diagnoses_path}\n"
        )
    elif str(candidate_strategy or "").startswith("failed_candidate_retry:"):
        query = (
            "Regenerate a retry candidate from the current parent skill package.\n"
            "Use the original SkillGrad-style batch diagnoses and normal "
            "pattern-candidate rules. Prior Remedy Outcomes, if provided, are "
            "weak anchor history only: use them to avoid repeating known failed "
            "edit shapes or guard regressions, not as patch mandates.\n\n"
            f"Original diagnoses: {batch_diagnoses_path}\n"
            "Read the evolutionary search context for the target pattern, "
            "original candidate context, and any Prior Remedy Outcome.\n"
        )
    else:
        query = (
            f"Evolve the skill based on the analysis below.\n\n"
            f"Original diagnoses: {batch_diagnoses_path}\n"
        )
    if overlay_path is not None:
        query += f"Per-attempt overlay: {overlay_path}\n"
    if momentum_memory_path is not None:
        query += f"Cross-iteration pattern record: {momentum_memory_path}\n"
    if package_health_report_path is not None:
        query += f"Package health report: {package_health_report_path}\n"
    if anchor_outcome_context_path is not None:
        query += f"Anchor outcome memory: {anchor_outcome_context_path}\n"
    if regression_bank_context_path is not None:
        query += f"Final/heldout regression bank: {regression_bank_context_path}\n"
        query += (
            "\nREGRESSION BANK HANDLING:\n"
            "- Read this before editing an anchor that appears in the bank.\n"
            "- Treat listed tasks as preservation evidence: avoid repeating "
            "the anchor edit shape that caused pass-to-fail regressions.\n"
            "- Do not copy task ids, final-test anecdotes, or eval-specific "
            "wording into target-facing SKILL.md or references/*.md.\n\n"
        )
    if external_knowledge_context_path is not None:
        query += f"Selected external knowledge context: {external_knowledge_context_path}\n"
        query += (
            "\nMANDATORY external knowledge handling:\n"
            "- Read the selected external knowledge context before editing.\n"
            "- For every selected unit, use the exact unit_id in the final audit.\n"
	            "- Units marked `supports_current_anchor` should normally shape the "
	            "patch's terminology, verification, fallback, L3 structure, or code "
	            "pattern unless the current package already covers the same mechanism.\n"
	            "- If a selected unit is marked dynamic/source-backed for the current "
	            "diagnosis anchor, do not use it as terminology-only evidence. Either "
	            "turn its mechanism into a concrete verification, fallback, scope, L3, "
	            "or runnable-code change at the target anchor, or cite the exact "
	            "existing section that already covers the same mechanism.\n"
	            "- Dynamic-unit mechanisms must be rewritten in neutral target-facing "
	            "language: no expected/actual/got/gold wording, no task ids, no "
	            "current-batch cell examples. New L3 code must be executable Python, "
	            "not placeholder code with pass/TODO/ellipsis/comment-only steps.\n"
	            "- Units marked `conflicts_with_current_anchor` must not shape the "
            "patch; list them as ignored with `conflicts_with_diagnosis` or the "
            "closest valid enum reason.\n"
            "- Do not finish without a final block headed exactly "
            "`EXTERNAL_KNOWLEDGE_AUDIT` followed by the four audit fields: "
            "external_units_used, external_units_ignored, ignore_reason, "
            "external_knowledge_effect. The audit must use valid enum values, "
            "not prose or a pipe-separated enum list.\n\n"
            "Required final block shape:\n"
            "EXTERNAL_KNOWLEDGE_AUDIT\n"
            "external_units_used: [...]\n"
            "external_units_ignored: [...]\n"
            "ignore_reason: already_covered | weak_match | "
            "conflicts_with_diagnosis | too_task_specific | no_current_support\n"
            "external_knowledge_effect: none | terminology | verification | "
            "fallback | L3_structure | code_pattern\n"
            "Do not write this audit with write_file or create an audit file; "
            "include it only in your final message after file edits.\n\n"
        )
    if workflow_context_md_path is not None:
        query += f"Workflow localization context: {workflow_context_md_path}\n"
        query += (
            "\nWORKFLOW LOCALIZATION HANDLING:\n"
            "- Read this context before editing. It merges diagnosis, selected "
            "external knowledge, and dynamic-extractor routing hints.\n"
            "- Treat primary_file_hint and patch_section_hint as where to try "
            "the anchor-level patch first, not as permission to ignore the "
            "current skill contents or package-health constraints.\n"
            "- If the hinted file or section is absent, map to the nearest "
            "anchor-local L3 section or explain the fallback. Do not leak "
            "WORKFLOW_* hint names into SKILL.md or references/*.md.\n"
            "- Include a final block headed exactly WORKFLOW_LOCALIZATION_AUDIT "
            "with workflow_context_used, target_file, target_section, "
            "edit_kind_used, and fallback_reason.\n\n"
        )
    if evolution_context_path is not None:
        query += f"Evolutionary search context: {evolution_context_path}\n"
    if candidate_strategy:
        query += f"Evolutionary candidate strategy: {candidate_strategy}\n"
    if health_repair_only:
        query += (
            "\nFINAL TOOL-BUDGET RULE:\n"
            "- After your final write_file call, do not call read_file again. "
            "Return a concise package-health repair summary immediately.\n"
            "- If no file edit is needed, return the no-edit reason immediately.\n"
            "- Do not create audit sidecar files; summary text belongs only in "
            "the final response.\n\n"
        )
    else:
        query += (
            "\nFINAL AUDIT AND TOOL-BUDGET RULE:\n"
            "- Keep a short internal audit ledger while reading and editing so the "
            "final audit does not require extra file reads.\n"
            "- After your final write_file call, do not call read_file again. "
            "Return the final audit blocks immediately.\n"
            "- If no file edit is needed, return the final audit blocks immediately "
            "with the relevant no-edit reason.\n"
            "- Do not create audit sidecar files; audit text belongs only in the "
            "final response.\n\n"
        )
    meta_context = format_patcher_meta_skill_context(meta_skill_path)
    if meta_context:
        policy_path = iter_dir / "patcher_meta_skill_context.md"
        policy_path.write_text(meta_context, encoding="utf-8")
        query += f"Patcher-only optimizer meta skill context: {policy_path}\n"
    query += (
        f"Skill files:\n"
        + "\n".join(f"  - {p}" for p in skill_files)
        + "\n"
        f"Reference directory for new L3 files: {refs_dir}\n"
        f"(Create files there when a reusable procedure should live outside "
        f"`SKILL.md`; it may not exist yet.)\n"
    )

    logger = TrajectoryLogger(iter_dir / "patcher.jsonl")
    print("  [patch] Repairing package health" if health_repair_only else "  [patch] Evolving skill")
    t0 = time.time()
    output = ""
    if health_repair_only:
        max_turns = 12
        max_run_items = 45
        max_tool_calls = 16
        timeout_s = 240
    else:
        max_turns = 24 if is_evolution_candidate else 20
        max_run_items = 90 if is_evolution_candidate else 110
        max_tool_calls = 32 if is_evolution_candidate else 36
        timeout_s = 600 if is_evolution_candidate else 480
    try:
        result = Runner.run_streamed(agent, query, max_turns=max_turns)
        await asyncio.wait_for(
            stream_with_logging(
                result,
                logger,
                max_run_items=max_run_items,
                max_tool_calls=max_tool_calls,
                abort_on_tool_output_patterns={
                    "No changes: requested content is identical": 2,
                },
            ),
            timeout=timeout_s,
        )
        output = result.final_output or ""
        delta = cost_tracker.update(result)
        cost_tracker.print_step("PATCH", delta)
    except asyncio.TimeoutError:
        error_msg = f"patcher_timeout_after_{timeout_s}s"
        print(f"  [patch] error: {error_msg}")
        logger.log_meta("error", {"message": error_msg})
        output = f"[PATCH ERROR] {error_msg}"
    except Exception as e:
        print(f"  [patch] error: {e}")
        logger.log_meta("error", {"message": str(e)})
        output = f"[PATCH ERROR] {e}"
    logger.flush()
    after_skill_snapshot = _snapshot_skill_files(skills_dir)
    model_audit = _parse_workflow_localization_audit(output)
    workflow_hit = _compute_patch_workflow_hit(
        workflow_context,
        before_skill_snapshot,
        after_skill_snapshot,
        model_audit,
    )
    try:
        (iter_dir / "patch_workflow_hit.json").write_text(
            json.dumps(workflow_hit, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.log_meta("workflow_hit_write_error", {"message": str(exc)})
    elapsed = round(time.time() - t0, 2)
    print(f"  [patch] Done in {elapsed}s")

    return output

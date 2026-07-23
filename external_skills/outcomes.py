"""Outcome memory for retrieved external skill knowledge units."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from pipeline.workflow_nodes import infer_semantic_node, related_anchors_for_node


DECISION_EFFECTS = {
    "none",
    "terminology",
    "verification",
    "fallback",
    "L3_structure",
    "code_pattern",
}
IGNORE_REASONS = {
    "already_covered",
    "weak_match",
    "conflicts_with_diagnosis",
    "too_task_specific",
    "no_current_support",
    "decision_missing",
    "not_reported",
}
AUDIT_BLOCK_RE = re.compile(r"(?im)^\s*EXTERNAL_KNOWLEDGE_AUDIT\s*$")


ANCHOR_CONFLICT_GUARDS: dict[str, list[str]] = {
    "formula-vs-literal-output": [
        "openpyxl-api-pitfalls",
        "workbook-grounded-discovery",
        "target-range-hygiene",
    ],
    "formula-vs-direct-assignment": [
        "formula-vs-literal-output",
        "openpyxl-api-pitfalls",
        "workbook-grounded-discovery",
    ],
    "live-formula-delivery": [
        "formula-vs-literal-output",
        "openpyxl-api-pitfalls",
        "workbook-grounded-discovery",
    ],
    "target-range-hygiene": [
        "workbook-grounded-discovery",
        "aggregation-order-preservation",
    ],
    "aggregation-order-preservation": [
        "workbook-grounded-discovery",
        "target-range-hygiene",
    ],
    "openpyxl-api-pitfalls": [
        "workbook-grounded-discovery",
        "formula-vs-literal-output",
    ],
}


def _selected_units(selected_json_path: Path | None) -> list[dict[str, Any]]:
    if selected_json_path is None or not selected_json_path.exists():
        return []
    try:
        payload = json.loads(selected_json_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    units: list[dict[str, Any]] = []
    for block in payload.get("matched") or []:
        block_anchor = block.get("anchor")
        block_alias_for = block.get("alias_for")
        block_alias_policy = block.get("alias_policy")
        block_score = block.get("score")
        for unit in block.get("units") or []:
            if unit.get("dynamic") and unit.get("patch_context_allowed") is False:
                continue
            if unit.get("unit_id"):
                enriched = dict(unit)
                enriched.setdefault("selected_anchor", block_anchor)
                enriched.setdefault("selected_anchor_alias_for", block_alias_for)
                enriched.setdefault("selected_anchor_alias_policy", block_alias_policy)
                enriched.setdefault("retrieval_score", block_score)
                enriched.setdefault("selected_trigger", block.get("trigger"))
                enriched.setdefault("selected_decision_rule", block.get("decision_rule"))
                enriched.setdefault("selected_verification", block.get("verification"))
                enriched.setdefault("selected_fallback", block.get("fallback"))
                enriched.setdefault("selected_is_guard_unit", False)
                units.append(enriched)
        for guard in block.get("guard_knowledge") or []:
            guard_anchor = guard.get("anchor")
            for unit in guard.get("units") or []:
                if unit.get("unit_id"):
                    enriched = dict(unit)
                    enriched.setdefault("selected_anchor", guard_anchor)
                    enriched.setdefault("selected_anchor_alias_for", block_alias_for)
                    enriched.setdefault("selected_anchor_alias_policy", block_alias_policy)
                    enriched.setdefault("retrieval_score", block_score)
                    enriched.setdefault("selected_trigger", guard.get("trigger"))
                    enriched.setdefault("selected_decision_rule", guard.get("decision_rule"))
                    enriched.setdefault("selected_verification", guard.get("verification"))
                    enriched.setdefault("selected_fallback", guard.get("fallback"))
                    enriched.setdefault("selected_is_guard_unit", True)
                    enriched.setdefault("selected_guard_for_anchor", block_anchor)
                    enriched.setdefault("selected_guard_reason", guard.get("reason"))
                    units.append(enriched)
    return units


def _parse_list_field(text: str, field: str) -> list[str]:
    patterns = [
        rf"(?im)^\s*(?:[-*]\s*)?`?{re.escape(field)}`?\s*[:=]\s*(.+?)\s*$",
        rf"(?im)^\s*(?:[-*]\s*)?{re.escape(field.replace('_', ' '))}\s*[:=]\s*(.+?)\s*$",
    ]
    raw = ""
    for pattern in patterns:
        match = re.search(pattern, text or "")
        if match:
            raw = match.group(1).strip()
            break
    if not raw or raw.lower() in {"none", "none directly", "n/a", "[]"}:
        return []
    if raw.startswith("["):
        try:
            value = ast.literal_eval(raw)
            if isinstance(value, list):
                return [str(item).strip("` ") for item in value if str(item).strip("` ")]
        except Exception:
            pass
    return [
        item.strip("` \"'")
        for item in re.split(r"[,;]\s*", raw)
        if item.strip("` \"'") and item.strip().lower() not in {"none", "n/a"}
    ]


def _parse_scalar_field(text: str, field: str) -> str:
    patterns = [
        rf"(?im)^\s*(?:[-*]\s*)?`?{re.escape(field)}`?\s*[:=]\s*(.+?)\s*$",
        rf"(?im)^\s*(?:[-*]\s*)?{re.escape(field.replace('_', ' '))}\s*[:=]\s*(.+?)\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, text or "")
        if match:
            return match.group(1).strip("` .")
    return ""


def _parse_per_unit_ignore_reasons(text: str, selected_ids: list[str]) -> dict[str, str]:
    reasons = sorted(IGNORE_REASONS - {"decision_missing", "not_reported"}, key=len, reverse=True)
    mapping: dict[str, str] = {}
    for line in (text or "").splitlines():
        lower_line = line.lower()
        for unit_id in selected_ids:
            if unit_id in line and unit_id not in mapping:
                for reason in reasons:
                    if reason in lower_line:
                        mapping[unit_id] = reason
                        break
    return mapping


def _normalize_unit_ids(
    values: list[str],
    selected_ids: list[str],
) -> tuple[list[str], list[str]]:
    if not selected_ids:
        return values, []
    selected = set(selected_ids)
    normalized: list[str] = []
    unknown: list[str] = []
    for value in values:
        if value in selected and value not in normalized:
            normalized.append(value)
        elif value not in selected:
            unknown.append(value)
    return normalized, unknown


def _unit_kind(unit: dict[str, Any]) -> str:
    for field in (
        "kind",
        "unit_kind",
        "canonical_kind",
        "distilled_field",
        "field",
        "section",
    ):
        value = str(unit.get(field) or "").strip().lower()
        if value:
            return value
    text = " ".join(
        str(unit.get(field) or "")
        for field in (
            "decision_boundary",
            "action_protocol",
            "verification_check",
            "fallback_on_mismatch",
            "scope_boundary",
            "source_excerpt",
        )
    ).lower()
    if "verification" in text or "reopen" in text or "check" in text or "audit" in text:
        return "verification"
    if "fallback" in text or "if ambiguous" in text or "if mismatch" in text:
        return "fallback"
    if "scope" in text or "boundary" in text or "do not" in text or "avoid" in text:
        return "scope_guard"
    if "protocol" in text or "compute" in text or "write" in text:
        return "action_protocol"
    return ""


def _infer_used_units_from_effect(
    *,
    selected_units: list[dict[str, Any]],
    used: list[str],
    effect: str,
) -> list[str]:
    """Recover conservative unit usage when patcher reports an effect but omits IDs.

    Patcher traces often say external knowledge shaped verification/fallback while
    leaving `external_units_used` empty.  In that case, infer only primary
    non-guard units whose distilled kind matches the reported effect.  Guard
    units remain selectable/accounted-for but are not auto-marked used.
    """
    if used or effect in {"", "none"}:
        return []
    effect_to_kinds = {
        "verification": {"verification", "verification_check", "action_protocol"},
        "fallback": {"fallback", "fallback_on_mismatch", "action_protocol"},
        "L3_structure": {
            "decision_boundary",
            "action_protocol",
            "verification",
            "verification_check",
            "fallback",
            "fallback_on_mismatch",
            "scope_guard",
            "scope_boundary",
        },
        "code_pattern": {"action_protocol", "runnable_pattern", "code_pattern"},
        "terminology": {"decision_boundary", "scope_guard", "scope_boundary"},
    }
    allowed = effect_to_kinds.get(effect, set())
    inferred: list[str] = []
    for unit in selected_units:
        if unit.get("selected_is_guard_unit"):
            continue
        unit_id = str(unit.get("unit_id") or "")
        if not unit_id:
            continue
        kind = _unit_kind(unit)
        if kind in allowed or not allowed:
            inferred.append(unit_id)
    if inferred:
        return inferred
    for unit in selected_units:
        if unit.get("selected_is_guard_unit"):
            continue
        unit_id = str(unit.get("unit_id") or "")
        if unit_id:
            return [unit_id]
    return []


def parse_external_knowledge_decision(
    patch_output: str,
    *,
    selected_json_path: Path | None = None,
) -> dict[str, Any]:
    """Parse patcher final-message external knowledge audit fields."""
    selected_units = _selected_units(selected_json_path)
    selected_ids = [str(unit.get("unit_id")) for unit in selected_units if unit.get("unit_id")]
    raw_used = _parse_list_field(patch_output, "external_units_used")
    raw_ignored = _parse_list_field(patch_output, "external_units_ignored")
    used, unknown_used = _normalize_unit_ids(raw_used, selected_ids)
    ignored, unknown_ignored = _normalize_unit_ids(raw_ignored, selected_ids)
    raw_ignore_reason = _parse_scalar_field(patch_output, "ignore_reason") or _parse_scalar_field(patch_output, "reason")
    raw_effect = _parse_scalar_field(patch_output, "external_knowledge_effect")
    external_scope_boundary = _parse_scalar_field(patch_output, "external_scope_boundary")
    ignore_reason = raw_ignore_reason
    effect = raw_effect
    per_unit_ignore_reasons = _parse_per_unit_ignore_reasons(patch_output, selected_ids)
    issues: list[str] = []
    audit_block_present = bool(AUDIT_BLOCK_RE.search(patch_output or ""))
    if used and ignored:
        used_set = set(used)
        overlapped = [unit_id for unit_id in ignored if unit_id in used_set]
        if overlapped:
            ignored = [unit_id for unit_id in ignored if unit_id not in used_set]
            issues.append("used_units_removed_from_ignored:" + ",".join(overlapped))
    if used and per_unit_ignore_reasons:
        used_set = set(used)
        overlapped = [unit_id for unit_id in per_unit_ignore_reasons if unit_id in used_set]
        if overlapped:
            per_unit_ignore_reasons = {
                unit_id: reason
                for unit_id, reason in per_unit_ignore_reasons.items()
                if unit_id not in used_set
            }
            issues.append("used_units_removed_from_per_unit_ignore:" + ",".join(overlapped))

    parse_status = "parsed"
    if not used and not ignored and selected_ids:
        parse_status = "missing_decision"
        ignored = selected_ids
        ignore_reason = "decision_missing"
        effect = "none"
        issues.append("missing_external_knowledge_audit")
    elif selected_ids and not audit_block_present:
        parse_status = "partial_decision"
        issues.append("missing_external_knowledge_audit_block")
    if selected_ids and used and not ignored:
        used_set = set(used)
        ignored = [unit_id for unit_id in selected_ids if unit_id not in used_set]
    if selected_ids:
        accounted = set(used) | set(ignored)
        missing = [unit_id for unit_id in selected_ids if unit_id not in accounted]
        if missing:
            ignored.extend(missing)
            issues.append("selected_units_not_accounted_for:" + ",".join(missing))
            if parse_status == "parsed":
                parse_status = "partial_decision"
    if unknown_used:
        issues.append("unknown_used_units:" + ",".join(unknown_used))
        if parse_status == "parsed":
            parse_status = "partial_decision"
    if unknown_ignored:
        issues.append("unknown_ignored_units:" + ",".join(unknown_ignored))
        if parse_status == "parsed":
            parse_status = "partial_decision"
    if not ignore_reason:
        ignore_reason = "not_reported" if ignored else ""
    if ignore_reason and ignore_reason not in IGNORE_REASONS:
        issues.append(f"invalid_ignore_reason:{raw_ignore_reason}")
        ignore_reason = "not_reported"
    if not effect or effect not in DECISION_EFFECTS:
        if raw_effect:
            issues.append(f"invalid_external_knowledge_effect:{raw_effect}")
        elif used:
            issues.append("missing_effect_for_used_units")
        effect = "none"
    inferred_used = _infer_used_units_from_effect(
        selected_units=selected_units,
        used=used,
        effect=effect,
    )
    if inferred_used:
        used = inferred_used
        ignored = [unit_id for unit_id in ignored if unit_id not in set(used)]
        issues.append("inferred_used_units_from_effect:" + ",".join(inferred_used))
        if parse_status == "parsed":
            parse_status = "partial_decision"
        per_unit_ignore_reasons = {
            unit_id: reason
            for unit_id, reason in per_unit_ignore_reasons.items()
            if unit_id not in set(used)
        }
        if ignore_reason == "decision_missing":
            ignore_reason = "not_reported"
    if used and effect == "none":
        issues.append("used_units_with_no_effect")
    if ignored and ignore_reason == "not_reported" and not per_unit_ignore_reasons:
        issues.append("ignored_units_without_reason")
    decision_quality = "complete"
    if parse_status == "missing_decision":
        decision_quality = "missing"
    elif issues:
        decision_quality = "partial"

    return {
        "parse_status": parse_status,
        "decision_quality": decision_quality,
        "decision_issues": issues,
        "audit_block_present": audit_block_present,
        "external_units_selected": selected_ids,
        "external_units_used": used,
        "external_units_ignored": ignored,
        "ignore_reason": ignore_reason,
        "external_knowledge_effect": effect,
        "external_scope_boundary": external_scope_boundary,
        "per_unit_ignore_reasons": per_unit_ignore_reasons,
    }


def build_external_unit_outcome_records(
    *,
    iteration: int,
    candidate: dict[str, Any],
    selected_json_path: Path | None,
    decision: dict[str, Any],
    parent_hard: float,
    parent_soft: float,
    selected_source: str,
    merge_record: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    units = _selected_units(selected_json_path)
    used = set(decision.get("external_units_used") or [])
    ignored = set(decision.get("external_units_ignored") or [])
    candidate_index = int(candidate.get("index", -1))
    accepted_sources = {f"survivor:{candidate_index}", f"fallback_survivor:{candidate_index}"}
    accepted = selected_source in accepted_sources
    if selected_source == "merged_survivors" and merge_record:
        accepted = candidate_index in set(merge_record.get("survivor_indices") or [])
    candidate_hard = _as_float_or_none(candidate.get("hard"))
    candidate_soft = _as_float_or_none(candidate.get("soft"))
    parent_hard_value = _as_float_or_none(parent_hard)
    parent_soft_value = _as_float_or_none(parent_soft)
    hard_delta = (
        candidate_hard - parent_hard_value
        if candidate_hard is not None and parent_hard_value is not None
        else None
    )
    soft_delta = (
        candidate_soft - parent_soft_value
        if candidate_soft is not None and parent_soft_value is not None
        else None
    )
    target_eval = candidate.get("target_eval") or {}
    preservation_eval = candidate.get("preservation_eval") or {}
    pattern_effect = candidate.get("pattern_effect") or {}
    target_anchor = (candidate.get("target") or {}).get("anchor") or pattern_effect.get("anchor") or ""
    target_semantic_node = infer_semantic_node(target_anchor)
    composition_issue = bool(
        (candidate.get("target") or {}).get("composition_issue_hint")
        or candidate.get("composition_issue_hint")
        or pattern_effect.get("composition_issue")
    )
    resolved_task_ids = _unique_strings(pattern_effect.get("resolved_task_ids") or [])
    broken_task_ids = _unique_strings(pattern_effect.get("broken_task_ids") or [])
    if not resolved_task_ids and _eval_improved(target_eval):
        resolved_task_ids = _unique_strings(target_eval.get("matched_task_ids") or target_eval.get("task_ids") or [])
    if not broken_task_ids and _eval_regressed(preservation_eval):
        broken_task_ids = _unique_strings(preservation_eval.get("matched_task_ids") or preservation_eval.get("task_ids") or [])
    side_effect = _side_effect_label(
        used_helped=bool(resolved_task_ids),
        used_hurt=bool(broken_task_ids),
        hard_delta=hard_delta,
        soft_delta=soft_delta,
        pattern_outcome=str(pattern_effect.get("pattern_outcome") or ""),
    )
    hurt_reason = _infer_hurt_reason(
        target_anchor=target_anchor,
        pattern_id=str((candidate.get("target") or {}).get("pattern_id") or ""),
        label=str((candidate.get("target") or {}).get("label") or ""),
        pattern_effect=pattern_effect,
        broken_task_ids=broken_task_ids,
    )
    guard_anchors = ANCHOR_CONFLICT_GUARDS.get(str(target_anchor), [])

    rows: list[dict[str, Any]] = []
    for unit in units:
        unit_id = str(unit.get("unit_id") or "")
        if not unit_id:
            continue
        used_in_candidate = unit_id in used
        ignored_by_candidate = unit_id in ignored
        unit_anchor = str(unit.get("selected_anchor") or unit.get("anchor") or target_anchor or "")
        semantic_node = target_semantic_node or infer_semantic_node(unit_anchor)
        related_anchors = related_anchors_for_node(
            semantic_node,
            exclude_anchor=target_anchor or unit_anchor,
        )
        rows.append(
            {
                "iteration": iteration,
                "event": "external_unit_candidate_outcome",
                "unit_id": unit_id,
                "anchor": unit.get("anchor"),
                "selected_anchor": unit.get("selected_anchor"),
                "selected_anchor_alias_for": unit.get("selected_anchor_alias_for"),
                "selected_anchor_alias_policy": unit.get("selected_anchor_alias_policy"),
                "retrieval_score": unit.get("retrieval_score"),
                "selected_decision_rule": unit.get("selected_decision_rule"),
                "source_path": unit.get("source_path"),
                "candidate_index": candidate_index,
                "pattern_id": (candidate.get("target") or {}).get("pattern_id"),
                "target_anchor": (candidate.get("target") or {}).get("anchor"),
                "semantic_node": semantic_node,
                "related_anchors": related_anchors,
                "composition_issue": composition_issue,
                "selected_for_candidate": True,
                "used_in_candidate": used_in_candidate,
                "ignored_by_candidate": ignored_by_candidate,
                "ignore_reason": decision.get("ignore_reason", ""),
                "external_knowledge_effect": decision.get("external_knowledge_effect", "none"),
                "external_scope_boundary": decision.get("external_scope_boundary", ""),
                "decision_quality": decision.get("decision_quality", ""),
                "decision_parse_status": decision.get("parse_status", ""),
                "decision_issues": decision.get("decision_issues", []),
                "per_unit_ignore_reason": (decision.get("per_unit_ignore_reasons") or {}).get(unit_id, ""),
                "package_files_changed": candidate.get("changed_files") or [],
                "candidate_status": candidate.get("status"),
                "candidate_hard": candidate_hard,
                "candidate_soft": candidate_soft,
                "parent_hard": parent_hard_value,
                "parent_soft": parent_soft_value,
                "candidate_hard_delta": hard_delta,
                "candidate_soft_delta": soft_delta,
                "improved_over_parent_hard": hard_delta is not None and hard_delta > 0,
                "improved_over_parent_soft": soft_delta is not None and soft_delta > 0,
                "regressed_vs_parent_hard": hard_delta is not None and hard_delta < 0,
                "regressed_vs_parent_soft": soft_delta is not None and soft_delta < 0,
                "used_and_accepted": used_in_candidate and accepted,
                "used_and_improved": used_in_candidate and (
                    (hard_delta is not None and hard_delta > 0)
                    or (soft_delta is not None and soft_delta > 0)
                ),
                "used_and_regressed": used_in_candidate and (
                    (hard_delta is not None and hard_delta < 0)
                    or (soft_delta is not None and soft_delta < 0)
                ),
                "target_eval": target_eval,
                "preservation_eval": preservation_eval,
                "accepted": accepted,
                "selected_source": selected_source,
                "health_fatal": (candidate.get("package_health") or {}).get("fatal_count"),
                "health_warning": (candidate.get("package_health") or {}).get("warning_count"),
                "later_recurrence": None,
                "helped_task_ids": resolved_task_ids if used_in_candidate else [],
                "hurt_task_ids": broken_task_ids if used_in_candidate else [],
                "side_effect": side_effect if used_in_candidate else "",
                "hurt_reason": hurt_reason if used_in_candidate and broken_task_ids else "",
                "guard_anchors": guard_anchors if used_in_candidate else [],
                "pattern_outcome": pattern_effect.get("pattern_outcome") or "",
                "reuse_role": pattern_effect.get("reuse_role") or "",
            }
        )
    return rows


def _unique_strings(values: list[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in out:
            out.append(text)
    return out


def _eval_improved(record: dict[str, Any]) -> bool:
    if not record:
        return False
    try:
        return (
            float(record.get("hard") or 0.0) > float(record.get("parent_hard") or 0.0)
            or float(record.get("soft") or 0.0) > float(record.get("parent_soft") or 0.0)
        )
    except (TypeError, ValueError):
        return False


def _eval_regressed(record: dict[str, Any]) -> bool:
    if not record:
        return False
    try:
        return (
            float(record.get("hard") or 0.0) < float(record.get("parent_hard") or 0.0)
            or float(record.get("soft") or 0.0) < float(record.get("parent_soft") or 0.0)
        )
    except (TypeError, ValueError):
        return False


def _side_effect_label(
    *,
    used_helped: bool,
    used_hurt: bool,
    hard_delta: float | None,
    soft_delta: float | None,
    pattern_outcome: str,
) -> str:
    if used_helped and used_hurt:
        return "helped_target_but_hurt_preservation_or_batch"
    if used_helped:
        return "helped_target"
    if used_hurt:
        return "hurt_preservation_or_batch"
    if hard_delta is not None and hard_delta < 0:
        return "global_hard_regression"
    if soft_delta is not None and soft_delta < 0:
        return "global_soft_regression"
    return pattern_outcome or "no_structured_effect"


def _infer_hurt_reason(
    *,
    target_anchor: str,
    pattern_id: str,
    label: str,
    pattern_effect: dict[str, Any],
    broken_task_ids: list[str],
) -> str:
    if not broken_task_ids:
        return ""
    text = " ".join(
        [
            target_anchor,
            pattern_id,
            label,
            str(pattern_effect.get("rejection_reason") or ""),
            str(pattern_effect.get("reuse_advice") or ""),
        ]
    ).lower()
    if target_anchor == "formula-vs-literal-output":
        if any(term in text for term in ("lookup", "vlookup", "xlookup", "index", "match", "key", "supplier", "item")):
            return "lookup/API semantic matching should be solved before final write/readback"
        return "formula/literal final-write remedy may need guard anchors for lookup, workbook discovery, or target-range preservation"
    if target_anchor == "target-range-hygiene":
        return "target-write remedy may need workbook discovery and aggregation/order guards"
    if target_anchor == "aggregation-order-preservation":
        return "aggregation remedy may need workbook discovery and target-range guards"
    return "candidate improved some evidence but caused batch or preservation regression"


def _as_float_or_none(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def append_external_unit_outcomes(path: Path, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return len(rows)


def write_external_unit_outcome_context(
    jsonl_path: Path,
    output_path: Path,
    *,
    max_rows: int = 120,
) -> Path:
    """Write a compact optimizer-readable summary of external unit outcomes."""
    rows: list[dict[str, Any]] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if max_rows and len(rows) > max_rows:
        rows = rows[-max_rows:]

    unit_stats: dict[str, dict[str, Any]] = {}
    anchor_stats: dict[str, dict[str, int]] = {}
    node_stats: dict[str, dict[str, Any]] = {}
    for row in rows:
        unit_id = str(row.get("unit_id") or "")
        anchor = str(row.get("anchor") or row.get("selected_anchor") or "(unknown)")
        semantic_node = str(row.get("semantic_node") or "")
        if not unit_id:
            continue
        stats = unit_stats.setdefault(
            unit_id,
            {
                "anchor": anchor,
                "selected": 0,
                "used": 0,
                "accepted": 0,
                "improved": 0,
                "regressed": 0,
                "ignored": 0,
                "effects": set(),
                "ignore_reasons": set(),
                "decision_qualities": set(),
                "decision_issues": set(),
                "alias_policies": set(),
                "preservation_regressions": 0,
                "helped_task_ids": set(),
                "hurt_task_ids": set(),
                "hurt_reasons": set(),
                "guard_anchors": set(),
                "side_effects": set(),
                "semantic_nodes": set(),
                "related_anchors": set(),
                "composition_issues": 0,
            },
        )
        if semantic_node:
            stats["semantic_nodes"].add(semantic_node)
        for related in row.get("related_anchors") or []:
            stats["related_anchors"].add(str(related))
        if row.get("composition_issue"):
            stats["composition_issues"] += 1
        stats["selected"] += 1
        if row.get("used_in_candidate"):
            stats["used"] += 1
            for task_id in row.get("helped_task_ids") or []:
                stats["helped_task_ids"].add(str(task_id))
            for task_id in row.get("hurt_task_ids") or []:
                stats["hurt_task_ids"].add(str(task_id))
            if row.get("hurt_reason"):
                stats["hurt_reasons"].add(str(row.get("hurt_reason")))
            for guard in row.get("guard_anchors") or []:
                stats["guard_anchors"].add(str(guard))
            if row.get("side_effect"):
                stats["side_effects"].add(str(row.get("side_effect")))
        if row.get("accepted"):
            stats["accepted"] += 1
        if row.get("used_and_improved"):
            stats["improved"] += 1
        if row.get("used_and_regressed"):
            stats["regressed"] += 1
        preservation_eval = row.get("preservation_eval") or {}
        if preservation_eval.get("matched_task_ids"):
            try:
                if (
                    float(preservation_eval.get("hard") or 0.0)
                    < float(preservation_eval.get("parent_hard") or 0.0)
                ):
                    stats["preservation_regressions"] += 1
            except (TypeError, ValueError):
                pass
        if row.get("ignored_by_candidate"):
            stats["ignored"] += 1
        if row.get("external_knowledge_effect"):
            stats["effects"].add(str(row.get("external_knowledge_effect")))
        if row.get("ignore_reason"):
            stats["ignore_reasons"].add(str(row.get("ignore_reason")))
        if row.get("decision_quality"):
            stats["decision_qualities"].add(str(row.get("decision_quality")))
        for issue in row.get("decision_issues") or []:
            stats["decision_issues"].add(str(issue))
        if row.get("selected_anchor_alias_policy"):
            stats["alias_policies"].add(str(row.get("selected_anchor_alias_policy")))

        anchor_row = anchor_stats.setdefault(
            anchor,
            {"selected": 0, "used": 0, "improved": 0, "regressed": 0},
        )
        anchor_row["selected"] += 1
        if row.get("used_in_candidate"):
            anchor_row["used"] += 1
        if row.get("used_and_improved"):
            anchor_row["improved"] += 1
        if row.get("used_and_regressed"):
            anchor_row["regressed"] += 1

        if semantic_node:
            node_row = node_stats.setdefault(
                semantic_node,
                {
                    "selected": 0,
                    "used": 0,
                    "improved": 0,
                    "regressed": 0,
                    "composition_issues": 0,
                    "related_anchors": set(),
                },
            )
            node_row["selected"] += 1
            if row.get("used_in_candidate"):
                node_row["used"] += 1
            if row.get("used_and_improved"):
                node_row["improved"] += 1
            if row.get("used_and_regressed"):
                node_row["regressed"] += 1
            if row.get("composition_issue"):
                node_row["composition_issues"] += 1
            for related in row.get("related_anchors") or []:
                node_row["related_anchors"].add(str(related))

    lines = [
        "# External Unit Outcome Memory",
        "",
        f"Source: {jsonl_path}",
        f"Rows summarized: {len(rows)}",
        "",
        "This is optimizer-side memory for whether selected external knowledge helped a candidate. External knowledge remains reference material only; current diagnosis/momentum must still support any patch.",
        "",
        "## By Anchor",
    ]
    if not anchor_stats:
        lines.append("- No external unit outcomes recorded yet.")
    for anchor, stats in sorted(anchor_stats.items()):
        lines.append(
            "- `{anchor}` selected={selected} used={used} improved={improved} regressed={regressed}".format(
                anchor=anchor,
                **stats,
            )
        )

    lines.extend(["", "## Node-Aware Composition Summary"])
    if not node_stats:
        lines.append("- No semantic node outcomes recorded yet.")
    for node, stats in sorted(node_stats.items()):
        lines.append(
            "- `{node}` selected={selected} used={used} improved={improved} regressed={regressed} "
            "composition_issues={composition_issues} related_anchors={related_anchors}".format(
                node=node,
                selected=stats["selected"],
                used=stats["used"],
                improved=stats["improved"],
                regressed=stats["regressed"],
                composition_issues=stats["composition_issues"],
                related_anchors=",".join(sorted(stats["related_anchors"])) or "none",
            )
        )

    lines.extend(["", "## By Unit"])
    for unit_id, stats in sorted(unit_stats.items()):
        lines.append(
            "- `{unit_id}` anchor={anchor} selected={selected} used={used} accepted={accepted} "
            "used_improved={improved} used_regressed={regressed} ignored={ignored} effects={effects} "
            "ignore_reasons={ignore_reasons} decision_quality={decision_quality} "
            "decision_issues={decision_issues} alias_policies={alias_policies} "
            "semantic_nodes={semantic_nodes} related_anchors={related_anchors} composition_issues={composition_issues} "
            "preservation_regressions={preservation_regressions} helped_tasks={helped_tasks} "
                "hurt_tasks={hurt_tasks} side_effects={side_effects} guard_anchors={guard_anchors} "
                "hurt_reasons={hurt_reasons}".format(
                unit_id=unit_id,
                anchor=stats["anchor"],
                selected=stats["selected"],
                used=stats["used"],
                accepted=stats["accepted"],
                improved=stats["improved"],
                regressed=stats["regressed"],
                ignored=stats["ignored"],
                effects=",".join(sorted(stats["effects"])) or "none",
                ignore_reasons=",".join(sorted(stats["ignore_reasons"])) or "none",
                decision_quality=",".join(sorted(stats["decision_qualities"])) or "none",
                decision_issues=",".join(sorted(stats["decision_issues"])) or "none",
                alias_policies=",".join(sorted(stats["alias_policies"])) or "none",
                semantic_nodes=",".join(sorted(stats["semantic_nodes"])) or "none",
                related_anchors=",".join(sorted(stats["related_anchors"])) or "none",
                composition_issues=stats["composition_issues"],
                preservation_regressions=stats["preservation_regressions"],
                helped_tasks=",".join(sorted(stats["helped_task_ids"])) or "none",
                hurt_tasks=",".join(sorted(stats["hurt_task_ids"])) or "none",
                side_effects=",".join(sorted(stats["side_effects"])) or "none",
                guard_anchors=",".join(sorted(stats["guard_anchors"])) or "none",
                hurt_reasons=" | ".join(sorted(stats["hurt_reasons"])) or "none",
            )
        )

    lines.extend(["", "## Recent Records"])
    for row in rows[-20:]:
        lines.append(
            "- iter={iteration} candidate={candidate_index} unit={unit_id} used={used} "
            "hard_delta={hard_delta} soft_delta={soft_delta} accepted={accepted} effect={effect} "
            "quality={quality} helped={helped} hurt={hurt} side_effect={side_effect}".format(
                iteration=row.get("iteration"),
                candidate_index=row.get("candidate_index"),
                unit_id=row.get("unit_id"),
                used=row.get("used_in_candidate"),
                hard_delta=row.get("candidate_hard_delta"),
                soft_delta=row.get("candidate_soft_delta"),
                accepted=row.get("accepted"),
                effect=row.get("external_knowledge_effect"),
                quality=row.get("decision_quality"),
                helped=row.get("helped_task_ids") or [],
                hurt=row.get("hurt_task_ids") or [],
                side_effect=row.get("side_effect") or "",
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output_path

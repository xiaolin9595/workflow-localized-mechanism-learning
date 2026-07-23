"""Training-time retrieval over run-local external skill knowledge."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from external_skills.formula_policy import has_explicit_live_formula_signal


_LEAK_RE = re.compile(
    r"\b(?:hidden|gold(?:en)?|ground[- ]?truth)\b|"
    r"\bexpected\s*[=:]\s*\S+|"
    r"\bgot\s*[=:]\s*\S+",
    re.IGNORECASE,
)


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

_LIVE_FORMULA_PRIMARY_ANCHORS = {
    "formula-vs-direct-assignment",
    "live-formula-delivery",
    "formula-delivery-and-cache-safety",
}

_FORMULA_LITERAL_DOMINANT_MARKERS = (
    "general_pattern: formula-vs-literal-output",
    "pattern: formula-vs-literal-output",
    "target anchor: formula-vs-literal-output",
    "formula output where literal",
    "formula written where literal",
    "saved formula instead of computed literal",
    "literal values required",
)
_TARGET_MECHANISM_TERMS = {
    "add",
    "added",
    "addition",
    "array",
    "arithmetic",
    "assign",
    "assignment",
    "cached",
    "column",
    "columns",
    "comma",
    "commas",
    "cse",
    "decimal",
    "delimiter",
    "delimiters",
    "destination",
    "epsilon",
    "factor",
    "floating",
    "formula_attributes",
    "format",
    "header",
    "headers",
    "if",
    "index",
    "integer",
    "join",
    "joined",
    "joining",
    "joins",
    "key",
    "keys",
    "leading",
    "lookup",
    "mapping",
    "match",
    "merge",
    "merged",
    "offset",
    "offsets",
    "operation",
    "percentage",
    "place",
    "placement",
    "precision",
    "ratio",
    "replace",
    "replaced",
    "replacing",
    "round",
    "row",
    "source",
    "space",
    "spaces",
    "small",
    "strip",
    "stripped",
    "stripping",
    "threshold",
    "thresholds",
    "tolerance",
    "trailing",
    "whitespace",
    "xlfn",
}

_MECHANISM_FAMILY_TERMS: dict[str, set[str]] = {
    "array_formula": {
        "array",
        "cached",
        "cse",
        "formula_attributes",
        "if",
        "index",
        "match",
        "offset",
        "offsets",
        "row",
        "small",
        "xlfn",
    },
    "header_column_mapping": {
        "column",
        "columns",
        "header",
        "headers",
        "index",
        "mapping",
        "offset",
        "offsets",
    },
    "lookup_merge": {
        "destination",
        "join",
        "joined",
        "joining",
        "joins",
        "key",
        "keys",
        "lookup",
        "mapping",
        "match",
        "merge",
        "merged",
        "source",
    },
    "lookup_operation": {
        "add",
        "added",
        "addition",
        "arithmetic",
        "assign",
        "assignment",
        "operation",
        "place",
        "placement",
        "replace",
        "replaced",
        "replacing",
    },
    "text_formatting": {
        "comma",
        "commas",
        "delimiter",
        "delimiters",
        "format",
        "leading",
        "space",
        "spaces",
        "strip",
        "stripped",
        "stripping",
        "trailing",
        "whitespace",
    },
}
_LOOKUP_OPERATION_CONCRETE_TERMS = {
    "add",
    "added",
    "addition",
    "arithmetic",
    "assign",
    "assignment",
    "place",
    "placement",
    "replace",
    "replaced",
    "replacing",
}

RETRIEVAL_THRESHOLDS: dict[str, float | int] = {
    "min_units_per_anchor": 2,
    "min_supporting_units": 1,
    "min_selected_unit_confidence": 0.6,
    "min_mechanism_overlap": 2,
}

GENERIC_TOKEN_BLACKLIST = {
    "cell",
    "cells",
    "data",
    "excel",
    "file",
    "openpyxl",
    "sheet",
    "sheets",
    "table",
    "value",
    "values",
    "workbook",
    "worksheet",
}

MECHANISM_TOKEN_WHITELIST = set(_TARGET_MECHANISM_TERMS)


def _read_optional(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _safe_excerpt(text: str) -> str:
    if _LEAK_RE.search(text):
        return "[redacted unsafe external excerpt]"
    return " ".join(text.split())


def _read_outcome_rows(path: Path | None, *, max_rows: int = 400) -> list[dict[str, Any]]:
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
    return rows[-max_rows:] if max_rows and len(rows) > max_rows else rows


def _outcome_summary_for_unit(
    unit_id: str,
    rows: list[dict[str, Any]],
    *,
    source_unit_ids: list[str] | None = None,
) -> dict[str, Any]:
    selected = used = helped = hurt = 0
    helped_task_ids: list[str] = []
    hurt_task_ids: list[str] = []
    hurt_reasons: list[str] = []
    side_effects: list[str] = []
    guard_anchors: list[str] = []
    ids = {str(unit_id)}
    ids.update(str(item) for item in (source_unit_ids or []) if item)
    for row in rows:
        row_ids = {str(row.get("unit_id") or "")}
        row_ids.update(str(item) for item in row.get("source_unit_ids") or [] if item)
        if not ids.intersection(row_ids):
            continue
        selected += 1
        if row.get("used_in_candidate"):
            used += 1
        if row.get("used_and_improved") or row.get("helped_task_ids"):
            helped += 1
        if row.get("used_and_regressed") or row.get("hurt_task_ids"):
            hurt += 1
        for field, target in (
            ("helped_task_ids", helped_task_ids),
            ("hurt_task_ids", hurt_task_ids),
            ("hurt_reason", hurt_reasons),
            ("side_effect", side_effects),
        ):
            value = row.get(field)
            values = value if isinstance(value, list) else [value]
            for item in values:
                text = str(item or "").strip()
                if text and text not in target:
                    target.append(text)
        for guard in row.get("guard_anchors") or []:
            text = str(guard or "").strip()
            if text and text not in guard_anchors:
                guard_anchors.append(text)
    return {
        "selected_count": selected,
        "used_count": used,
        "helped_count": helped,
        "hurt_count": hurt,
        "helped_task_ids": helped_task_ids[-8:],
        "hurt_task_ids": hurt_task_ids[-8:],
        "hurt_reasons": hurt_reasons[-4:],
        "side_effects": side_effects[-4:],
        "guard_anchors": guard_anchors,
    }


def _units_from_index(index: dict[str, Any], index_path: Path) -> tuple[list[dict[str, Any]], str, int, int]:
    raw_units = index.get("units") or []
    canonical_units = index.get("canonical_units") or []
    workflow_units = index.get("workflow_units") or []
    canonical_path = index.get("canonical_units_path")
    if canonical_units:
        return list(canonical_units) + list(workflow_units), "canonical", len(canonical_units), len(raw_units)
    if canonical_path:
        path = Path(str(canonical_path))
        if not path.is_absolute():
            path = index_path.parent / path
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                units = payload.get("canonical_units") or []
                if units:
                    return list(units) + list(workflow_units), "canonical", len(units), len(raw_units)
            except json.JSONDecodeError:
                pass
    return list(raw_units) + list(workflow_units), "raw", len(canonical_units), len(raw_units)


def _unit_text(unit: dict[str, Any]) -> str:
    fields = [
        "source_excerpt",
        "decision_boundary",
        "action_protocol",
        "verification_check",
        "fallback_on_mismatch",
        "scope_boundary",
        "do_not_generalize_to",
        "trigger",
        "patcher_contract",
    ]
    chunks = [str(unit.get(field) or "") for field in fields]
    for field in (
        "ordered_steps",
        "must_do",
        "must_not_do",
        "verification_gates",
        "fallback_on_mismatch",
        "mechanism_families",
    ):
        value = unit.get(field)
        if isinstance(value, list):
            chunks.extend(str(item or "") for item in value)
        elif value:
            chunks.append(str(value))
    return " ".join(chunks).lower()


def _mechanism_tokens(text: str) -> set[str]:
    lower = str(text or "").lower()
    tokens = {
        token
        for token in re.split(r"[^a-z0-9_]+", lower)
        if len(token) >= 2 and token in _TARGET_MECHANISM_TERMS
    }
    if "if(" in lower or "if(" in lower.replace(" ", ""):
        tokens.add("if")
    if "formula_attributes" in lower or "formula attributes" in lower:
        tokens.add("formula_attributes")
    if "lookup-and-place" in lower or "lookup and place" in lower:
        tokens.update({"place", "placement"})
    if "lookup-and-assign" in lower or "lookup and assign" in lower:
        tokens.update({"assign", "assignment"})
    return tokens


def _target_feature_summary(text: str) -> dict[str, Any]:
    mechanism_tokens = sorted(
        token
        for token in _mechanism_tokens(text)
        if token in MECHANISM_TOKEN_WHITELIST and token not in GENERIC_TOKEN_BLACKLIST
    )
    return {
        "mechanism_tokens": mechanism_tokens,
        "required_mechanism_families": sorted(_required_mechanism_families(text)),
        "generic_token_blacklist": sorted(GENERIC_TOKEN_BLACKLIST),
        "mechanism_token_whitelist_size": len(MECHANISM_TOKEN_WHITELIST),
    }


def _unit_confidence(unit: dict[str, Any]) -> float:
    for field in ("confidence", "unit_quality_score"):
        raw = unit.get(field)
        if raw in (None, ""):
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return 0.0


def _unit_score_breakdown(
    unit: dict[str, Any],
    *,
    target_context: str,
    relation_rank: int,
    target_mechanism_overlap: int,
) -> dict[str, Any]:
    target_tokens = _mechanism_tokens(target_context)
    unit_tokens = _mechanism_tokens(_unit_text(unit))
    return {
        "unit_relation": unit.get("unit_relation", ""),
        "relation_rank": relation_rank,
        "target_mechanism_overlap": target_mechanism_overlap,
        "mechanism_phrase_matches": sorted(target_tokens & unit_tokens),
        "required_mechanism_families": sorted(_required_mechanism_families(target_context)),
        "missing_required_mechanism_families": sorted(
            _missing_required_mechanism_families(unit, target_context)
        ),
        "confidence": _unit_confidence(unit),
        "unit_quality_score": float(unit.get("unit_quality_score", 0.0) or 0.0),
    }


def _dynamic_gate_phrase_matches(
    *,
    unit: dict[str, Any],
    anchor: str,
    target_context: str,
) -> list[str]:
    unit_text = _unit_text(unit)
    target_tokens = _mechanism_tokens(target_context)
    unit_tokens = _mechanism_tokens(unit_text)
    matches = set(target_tokens & unit_tokens)
    target_lower = str(target_context or "").lower()
    if anchor == "formula-vs-literal-output" and (
        "formula-vs-literal-output" in target_lower
        or "literal values required" in target_lower
        or "saved literal" in target_lower
        or "computed literal" in target_lower
    ):
        literal_phrases = {
            "compute final values in python": "compute_final_values_in_python",
            "write saved literals": "write_saved_literals",
            "write results as values": "write_results_as_values",
            "write result as values": "write_results_as_values",
            "do not leave any formula string": "reject_residual_formula_strings",
            "openpyxl stores the formula string": "openpyxl_formula_string_cache",
            "cell value remains empty until excel recalculates": "openpyxl_formula_cache_empty",
        }
        for phrase, label in literal_phrases.items():
            if phrase in unit_text:
                matches.add(label)
    return sorted(matches)


def _dynamic_unit_patch_gate(
    unit: dict[str, Any],
    *,
    anchor: str,
    target_context: str,
) -> dict[str, Any]:
    if not unit.get("dynamic"):
        return {
            "status": "not_dynamic",
            "patch_context_allowed": True,
            "phrase_hits": 0,
            "same_anchor": True,
            "scope_match": True,
            "reason": "",
        }
    phrase_matches = _dynamic_gate_phrase_matches(
        unit=unit,
        anchor=anchor,
        target_context=target_context,
    )
    missing_families = sorted(_missing_required_mechanism_families(unit, target_context))
    same_anchor = str(unit.get("anchor") or "") == anchor
    scope_match = not missing_families
    allowed = same_anchor and bool(phrase_matches) and scope_match
    reasons: list[str] = []
    if not same_anchor:
        reasons.append("anchor_mismatch")
    if not phrase_matches:
        reasons.append("no_mechanism_phrase_hits")
    if missing_families:
        reasons.append("missing_required_mechanism_family:" + ",".join(missing_families))
    return {
        "status": "usable_for_patch_context" if allowed else "evidence_only_quarantined",
        "patch_context_allowed": allowed,
        "phrase_hits": len(phrase_matches),
        "mechanism_phrase_matches": phrase_matches,
        "same_anchor": same_anchor,
        "scope_match": scope_match,
        "missing_required_mechanism_families": missing_families,
        "reason": ";".join(reasons) if reasons else "same_anchor_phrase_and_scope_match",
    }


def _required_mechanism_families(text: str) -> set[str]:
    terms = _mechanism_tokens(text)
    required: set[str] = set()
    text_hits = terms & _MECHANISM_FAMILY_TERMS["text_formatting"]
    if len(text_hits) >= 2:
        required.add("text_formatting")
    lookup_hits = terms & _MECHANISM_FAMILY_TERMS["lookup_merge"]
    operation_hits = terms & _LOOKUP_OPERATION_CONCRETE_TERMS
    if lookup_hits and operation_hits:
        required.add("lookup_operation")
    array_hits = terms & _MECHANISM_FAMILY_TERMS["array_formula"]
    if "array" in terms and len(array_hits) >= 2:
        required.add("array_formula")
    elif array_hits & {"small", "cse", "xlfn"}:
        required.add("array_formula")
    elif "index" in array_hits and "row" in array_hits:
        required.add("array_formula")
    header_hits = terms & _MECHANISM_FAMILY_TERMS["header_column_mapping"]
    if (header_hits & {"header", "headers"}) and (
        header_hits & {"column", "columns", "index", "mapping", "offset", "offsets"}
    ):
        required.add("header_column_mapping")
    return required


def _source_satisfies_mechanism_family(source_text: str, family: str) -> bool:
    terms = _mechanism_tokens(source_text)
    hits = terms & _MECHANISM_FAMILY_TERMS.get(family, set())
    if family == "text_formatting":
        return len(hits) >= 2
    if family == "lookup_operation":
        lookup_hits = terms & _MECHANISM_FAMILY_TERMS["lookup_merge"]
        operation_hits = terms & _LOOKUP_OPERATION_CONCRETE_TERMS
        return bool(lookup_hits and operation_hits)
    if family == "array_formula":
        strong_hits = hits & {"array", "cse", "formula_attributes", "if", "small", "xlfn"}
        return bool(strong_hits and len(hits) >= 2)
    if family == "header_column_mapping":
        has_header = bool(hits & {"header", "headers"})
        has_mapping = bool(hits & {"column", "columns", "index", "mapping", "offset", "offsets"})
        return has_header and has_mapping
    return bool(hits)


def _missing_required_mechanism_families(unit: dict[str, Any], target_context: str) -> set[str]:
    required = _required_mechanism_families(target_context)
    if not required:
        return set()
    unit_text = _unit_text(unit)
    return {
        family
        for family in required
        if not _source_satisfies_mechanism_family(unit_text, family)
    }


def _target_local_context(context: str) -> str:
    return str(context or "").split("## Full target inventory", 1)[0]


def _target_mechanism_overlap(unit: dict[str, Any], target_context: str) -> int:
    target_terms = _mechanism_tokens(target_context)
    if len(target_terms) < 2:
        return 0
    unit_terms = _mechanism_tokens(_unit_text(unit))
    return len(target_terms & unit_terms)


def _as_nonempty_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item or "").strip()]
    if value:
        text = str(value).strip()
        return [text] if text else []
    return []


def _is_workflow_contract(unit: dict[str, Any]) -> bool:
    return str(unit.get("source_type") or "") == "workflow_contract" or bool(unit.get("workflow_id"))


def _workflow_contract_issues(unit: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    for field in ("source_unit_ids", "ordered_steps", "must_do", "must_not_do", "verification_gates"):
        if not _as_nonempty_list(unit.get(field)):
            issues.append(f"missing_{field}")
    if not _as_nonempty_list(unit.get("mechanism_families")):
        issues.append("missing_mechanism_families")
    return issues


def _workflow_matches_target_mechanism(unit: dict[str, Any], target_context: str) -> bool:
    required = _required_mechanism_families(target_context)
    if not required:
        return _target_mechanism_overlap(unit, target_context) >= 2
    workflow_families = {family.lower() for family in _as_nonempty_list(unit.get("mechanism_families"))}
    return bool(required & workflow_families)


def _is_target_matching_source_unit(unit: dict[str, Any], target_context: str) -> bool:
    if _is_workflow_contract(unit):
        return not _workflow_contract_issues(unit) and _workflow_matches_target_mechanism(unit, target_context)
    if _is_canonical_unit(unit):
        return False
    if unit.get("source_type") not in {"external_source", "diagnosis_derived"} and not unit.get("dynamic"):
        return False
    return _target_mechanism_overlap(unit, target_context) >= 3


def _guard_reason(anchor: str, guard_anchor: str, outcome_rows: list[dict[str, Any]]) -> str:
    if any(
        str(row.get("anchor") or row.get("selected_anchor") or "") == anchor
        and row.get("hurt_task_ids")
        for row in outcome_rows
    ):
        return "outcome memory observed this anchor helping some tasks while hurting others; use guard knowledge to preserve neighboring mechanisms"
    if anchor == "formula-vs-literal-output":
        return "formula/literal output controls final write/readback only; guard against lookup, discovery, and target-range regressions"
    if anchor == "target-range-hygiene":
        return "write-boundary patches need discovery and aggregation guards to avoid correct-value/wrong-cell regressions"
    return "deterministic conflict guard for neighboring anchors"


def _anchor_score(anchor: str, meta: dict[str, Any], context: str) -> int:
    lower = context.lower()
    score = lower.count(anchor.lower()) * 10
    title = str(meta.get("title", "")).lower()
    if title:
        score += lower.count(title) * 8
    for keyword in str(meta.get("keywords", "")).split():
        score += lower.count(keyword.lower())
    return score


def _suppress_live_formula_primary_anchor(
    *,
    anchor: str,
    preferred_anchor: str,
    context: str,
) -> bool:
    """Keep live/direct formula anchors out of batch-level retrieval by default.

    SpreadsheetBench prompts often say "Formula" while the graded output still
    needs saved literal values.  Target-level retrieval can still request a live
    formula boundary explicitly; batch-level retrieval should not promote those
    anchors unless the evidence says formula text itself is the delivered
    artifact or formulas will be inspected as formulas.
    """
    if preferred_anchor:
        return False
    if anchor not in _LIVE_FORMULA_PRIMARY_ANCHORS:
        return False
    lower = context.lower()
    if any(marker in lower for marker in _FORMULA_LITERAL_DOMINANT_MARKERS):
        return True
    return not has_explicit_live_formula_signal(context)


def _warns_against_term(text: str, term: str) -> bool:
    """Return true when a conflict phrase is mentioned as an anti-pattern.

    External skills often encode good advice as "do not clear whole rows" or
    "never treat an iter_rows tuple as a Cell". Those mentions should support
    the anchor instead of being ranked as conflicts.
    """
    escaped = re.escape(term.lower())
    prefix = (
        r"(?:never|do\s+not|don't|avoid|must\s+not|should\s+not|"
        r"refuse\s+to|reject|forbid(?:s|den)?|unsafe\s+to|anti[- ]pattern)"
    )
    suffix = (
        r"(?:forbidden|invalid|unsafe|brittle|not\s+allowed|"
        r"an?\s+anti[- ]pattern|a\s+target-facing\s+anti[- ]pattern)"
    )
    return bool(
        re.search(rf"\b{prefix}\b[^.;\n]{{0,120}}\b{escaped}\b", text)
        or re.search(rf"\b{escaped}\b[^.;\n]{{0,120}}\b{suffix}\b", text)
    )


def _unit_relation_for_context(
    unit: dict[str, Any],
    *,
    anchor: str,
    context_meta: dict[str, Any],
) -> tuple[str, str, int]:
    """Classify whether an external unit supports the current anchor direction.

    This remains conservative: the relation is advisory metadata for the
    patcher and a deterministic ranking signal for retrieval, not permission to
    patch without diagnosis/momentum support.
    """
    excerpt = _unit_text(unit)
    target_context = str(context_meta.get("_target_context") or "")
    if _is_workflow_contract(unit):
        issues = _workflow_contract_issues(unit)
        if issues:
            return (
                "weak_match",
                "workflow contract missing required gates: " + ", ".join(issues),
                1,
            )
        if not _workflow_matches_target_mechanism(unit, target_context):
            return (
                "weak_match",
                "workflow contract does not match the current target mechanism family",
                1,
            )
        return (
            "supports_current_anchor",
            "workflow contract provides ordered MUST/FORBID/VERIFY gates for the current mechanism",
            5,
        )
    if unit.get("source_type") == "diagnosis_derived":
        if not _is_target_matching_source_unit(unit, target_context):
            return (
                "weak_match",
                "diagnosis-derived unit does not match the current target mechanism terms",
                1,
            )
        return (
            "supports_current_anchor",
            "diagnosis-derived unit matches the current target mechanism terms and still requires candidate validation",
            4,
        )
    if unit.get("dynamic") and str(unit.get("anchor") or "") == anchor:
        gate = _dynamic_unit_patch_gate(unit, anchor=anchor, target_context=target_context)
        if not gate.get("patch_context_allowed"):
            return (
                "weak_match",
                "dynamic unit quarantined as evidence only: " + str(gate.get("reason") or ""),
                1,
            )
        return (
            "supports_current_anchor",
            "run-local dynamic source-backed unit was extracted for the current diagnosis anchor and requires candidate validation",
            4,
        )
    missing_families = _missing_required_mechanism_families(unit, target_context)
    if missing_families:
        return (
            "weak_match",
            "same anchor but missing current target mechanism family terms: "
            + ", ".join(sorted(missing_families)),
            1,
        )
    if _is_target_matching_source_unit(unit, target_context):
        return (
            "supports_current_anchor",
            "source-backed unit matches the current target mechanism terms",
            4,
        )
    decision = str(context_meta.get("decision") or context_meta.get("decision_rule") or "").lower()
    alias_policy = str(context_meta.get("alias_policy", "")).lower()
    explicit_live = alias_policy == "explicit_live_formula_boundary"
    if explicit_live:
        support_terms = [
            "range grows with each row",
            "drag",
            "fill down",
            "use cell references instead of hardcoded values in formulas",
            "ensure consistent formulas",
        ]
        conflict_terms = [
            "never write excel formulas",
            "write results as values",
            "write saved literals",
            "compute the logic directly in python",
            "compute final values in python",
        ]
        if any(term in excerpt for term in support_terms):
            return "supports_current_anchor", "supports explicit live-formula delivery mechanics", 3
        if any(term in excerpt for term in conflict_terms):
            return "conflicts_with_current_anchor", "leans toward saved literals while current evidence requires live formulas", 0
        return "weak_match", "same boundary family but not directly about live-formula mechanics", 1
    literal_default = (
        anchor == "formula-vs-literal-output"
        or alias_policy == "spreadsheetbench_literal_boundary_default"
        or "write saved literals" in decision
        or "save the literal" in decision
        or "compute final values in python" in decision
    )
    if literal_default:
        support_terms = [
            "never write excel formulas",
            "write results as values",
            "write result as values",
            "write saved literals",
            "compute the logic directly in python",
            "compute final values in python",
            "openpyxl stores the formula string",
            "cell value remains empty until excel recalculates",
            "cannot evaluate",
            "does not evaluate",
        ]
        conflict_terms = [
            "preserve formulas",
            "use cell references instead of hardcoded values in formulas",
            "ensure consistent formulas",
            "range grows with each row",
            "drag",
            "fill down",
        ]
        if any(term in excerpt for term in support_terms):
            return "supports_current_anchor", "supports literal-output decision or post-save formula readback risk", 3
        if any(term in excerpt for term in conflict_terms):
            return "conflicts_with_current_anchor", "leans toward live/preserved formulas while current evidence favors saved literals", 0
        return "weak_match", "same anchor but does not directly support the current decision boundary", 1
    non_formula_relations: dict[str, dict[str, list[str]]] = {
        "workbook-grounded-discovery": {
            "support": [
                "header row",
                "headers",
                "sheet layout",
                "table bounds",
                "neighboring labels",
                "nearby labels",
                "unique match",
                "ambiguous",
                "workbook-visible",
                "discover",
                "locate",
            ],
            "conflict": [
                "always row 1",
                "print dimensions",
                "print sample",
                "hardcoded cell",
                "exact cell",
            ],
        },
        "target-range-hygiene": {
            "support": [
                "target range",
                "answer cells",
                "changed cells",
                "preserve source",
                "snapshot",
                "allowed write",
                "allowed cells",
                "bounded",
                "writeback",
                "restore",
            ],
            "conflict": [
                "clear entire row",
                "clear whole row",
                "clear entire column",
                "overwrite sheet",
                "write broad",
            ],
        },
        "openpyxl-api-pitfalls": {
            "support": [
                "values_only",
                "cell object",
                "iter_rows",
                "tuple",
                "merged cell",
                "style copy",
                "data_only",
                "save and reopen",
                "reopen",
                "load_workbook",
            ],
            "conflict": [
                "row tuple as cell",
                "print max_row",
                "print max_column",
                "manual probe",
            ],
        },
        "aggregation-order-preservation": {
            "support": [
                "group",
                "aggregate",
                "sum",
                "count",
                "rank",
                "source order",
                "destination order",
                "ordered",
                "key",
                "measure",
            ],
            "conflict": [
                "sort alphabetically by default",
                "row order guess",
                "hardcoded order",
            ],
        },
        "blank-zero-placeholder": {
            "support": [
                "blank",
                "empty",
                "zero",
                "placeholder",
                "none",
                "missing",
            ],
            "conflict": [
                "treat blanks as zero",
                "fill every blank",
            ],
        },
        "formatting-preservation": {
            "support": [
                "format",
                "style",
                "font",
                "fill",
                "border",
                "alignment",
                "number format",
            ],
            "conflict": [
                "ignore formatting",
                "clear styles",
            ],
        },
    }
    relation = non_formula_relations.get(anchor)
    if relation:
        conflict_terms = [term for term in relation.get("conflict", []) if term in excerpt]
        warned_conflicts = [term for term in conflict_terms if _warns_against_term(excerpt, term)]
        if warned_conflicts:
            return "supports_current_anchor", "warns against a known anti-pattern for this anchor", 3
        if conflict_terms:
            return "conflicts_with_current_anchor", "suggests a brittle or target-facing anti-pattern for this anchor", 0
        if any(term in excerpt for term in relation.get("support", [])):
            return "supports_current_anchor", "supports the current non-formula anchor's L3 contract", 3
        return "weak_match", "same anchor but does not directly support the current L3 contract", 1
    return "supports_current_anchor", "same anchor and no deterministic conflict detected", 2


def _select_units(
    units: list[dict[str, Any]],
    *,
    anchor: str,
    max_units: int,
    context_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    anchor_units = [unit for unit in units if unit.get("anchor") == anchor]
    enriched: list[dict[str, Any]] = []
    for unit in anchor_units:
        relation, reason, rank = _unit_relation_for_context(
            unit,
            anchor=anchor,
            context_meta=context_meta,
        )
        enriched.append(
            {
                **unit,
                "unit_relation": relation,
                "unit_relevance_reason": reason,
                "_relation_rank": rank,
                "_target_mechanism_overlap": _target_mechanism_overlap(
                    unit,
                    str(context_meta.get("_target_context") or ""),
                ),
            }
        )
    enriched.sort(
        key=lambda unit: (
            int(unit.get("_relation_rank", 0) or 0),
            int(unit.get("_target_mechanism_overlap", 0) or 0),
            float(unit.get("unit_quality_score", 0.0) or 0.0),
            float(unit.get("confidence", 0.0) or 0.0),
            str(unit.get("unit_id", "")),
        ),
        reverse=True,
    )
    selected = enriched[:max_units]
    for unit in selected:
        target_context = str(context_meta.get("_target_context") or "")
        unit["score_breakdown"] = _unit_score_breakdown(
            unit,
            target_context=target_context,
            relation_rank=int(unit.get("_relation_rank", 0) or 0),
            target_mechanism_overlap=int(unit.get("_target_mechanism_overlap", 0) or 0),
        )
        gate = _dynamic_unit_patch_gate(unit, anchor=anchor, target_context=target_context)
        unit["patch_context_allowed"] = bool(gate.get("patch_context_allowed", True))
        if unit.get("dynamic"):
            unit["dynamic_quarantine"] = gate
            unit["dynamic_quarantine_status"] = gate.get("status", "")
        unit.pop("_relation_rank", None)
        unit.pop("_target_mechanism_overlap", None)
    return selected


def _select_guard_blocks(
    *,
    anchor: str,
    anchors: dict[str, Any],
    units: list[dict[str, Any]],
    outcome_rows: list[dict[str, Any]],
    max_units_per_guard: int = 2,
) -> list[dict[str, Any]]:
    guard_blocks: list[dict[str, Any]] = []
    for guard_anchor in ANCHOR_CONFLICT_GUARDS.get(anchor, [])[:3]:
        meta = anchors.get(guard_anchor)
        if not meta:
            continue
        guard_units = _select_units(
            units,
            anchor=guard_anchor,
            max_units=max_units_per_guard,
            context_meta=meta,
        )
        guard_unit_ids = [
            str(unit.get("unit_id") or "")
            for unit in guard_units
            if unit.get("unit_id")
        ]
        proposal = _reference_upgrade_proposal(
            anchor=guard_anchor,
            block={
                "anchor": guard_anchor,
                "trigger": meta.get("trigger", ""),
                "decision_rule": meta.get("decision", ""),
                "verification": meta.get("verification", ""),
                "fallback": meta.get("fallback", ""),
            },
            unit_ids=[
                str(unit.get("unit_id") or "")
                for unit in guard_units
                if unit.get("unit_id") and unit.get("unit_relation") == "supports_current_anchor"
            ],
        )
        guard_blocks.append(
            {
                "anchor": guard_anchor,
                "reason": _guard_reason(anchor, guard_anchor, outcome_rows),
                "trigger": meta.get("trigger", ""),
                "decision_rule": meta.get("decision", ""),
                "verification": meta.get("verification", ""),
                "fallback": meta.get("fallback", ""),
                "unit_ids": guard_unit_ids,
                "reference_upgrade_proposal": proposal,
                "units": [
                    {
                        **unit,
                        "source_excerpt": _safe_excerpt(str(unit.get("source_excerpt", ""))),
                    }
                    for unit in guard_units
                ],
            }
        )
    return guard_blocks


_ANCHOR_ALIASES: dict[str, list[str]] = {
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
    "aggregation-scope-verification": [
        "aggregation-order-preservation",
        "target-range-hygiene",
    ],
}

def _anchor_lookup_candidates(preferred_anchor: str, anchors: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    if not preferred_anchor:
        return list(anchors.items())
    names: list[str] = []
    aliases = _ANCHOR_ALIASES.get(preferred_anchor, [])
    if preferred_anchor in {"formula-vs-direct-assignment", "live-formula-delivery"}:
        names.extend(aliases)
    else:
        if preferred_anchor in anchors:
            names.append(preferred_anchor)
        names.extend(aliases)
    deduped: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for name in names:
        if name in seen or name not in anchors:
            continue
        seen.add(name)
        deduped.append((name, anchors[name]))
    return deduped


def _context_meta_for_preferred_anchor(
    *,
    preferred_anchor: str,
    anchor: str,
    meta: dict[str, Any],
    context: str,
) -> dict[str, Any]:
    """Adapt alias metadata so borrowed units do not invert the target rule."""
    if (
        preferred_anchor in {"formula-vs-direct-assignment", "live-formula-delivery"}
        and anchor == "formula-vs-literal-output"
    ):
        adapted = dict(meta)
        explicit_live = has_explicit_live_formula_signal(context)
        if explicit_live:
            adapted["trigger"] = (
                "explicit live-formula deliverables: formula text itself is the workbook output or formulas "
                "will be inspected as formulas. Plain 'write formula', drag/fill, or recalculation wording alone is not enough."
            )
            adapted["decision"] = (
                "Use borrowed formula/literal units only to keep the boundary explicit: deliver live formulas only when "
                "explicit live-formula evidence is present; otherwise compute and save literal values."
            )
            adapted["verification"] = (
                "Reopen with data_only=False and verify target cells contain the intended formula text, stable ranges, "
                "relative references where needed, and no malformed addresses."
            )
            adapted["fallback"] = (
                "If formula text is wrong, rebuild formulas from workbook headers and target geometry; if live-formula evidence "
                "is weak, fall back to formula-vs-literal-output rather than forcing direct assignment."
            )
            adapted["alias_policy"] = "explicit_live_formula_boundary"
        else:
            adapted["trigger"] = (
                "formula/literal ambiguity for SpreadsheetBench final outputs. Ordinary prompt wording such as 'write a formula', "
                "'with Formula', or 'using formula' is not enough to require live formulas."
            )
            adapted["decision"] = (
                "Default to formula-vs-literal-output: compute final values in Python and write saved literals. Do not update "
                "formula-vs-direct-assignment unless current evidence says formula text itself is the delivered artifact."
            )
            adapted["verification"] = (
                "Reopen the saved workbook and verify final answer cells are concrete values when literal output is expected; "
                "use data_only=False to reject residual formula strings in graded value cells."
            )
            adapted["fallback"] = (
                "If evidence is ambiguous, repair formula-vs-literal-output instead of creating or strengthening a live-formula "
                "direct-assignment rule."
            )
            adapted["alias_policy"] = "spreadsheetbench_literal_boundary_default"
        adapted["alias_for"] = preferred_anchor
        return adapted
    return meta


_ANCHOR_UPGRADE_TEMPLATES: dict[str, dict[str, Any]] = {
    "workbook-grounded-discovery": {
        "upgrade_action": "rewrite_existing_l3_or_add_missing_sections",
        "why_current_anchor_is_weak": [
            "executor failures often come from assuming a header row, sheet role, or source column before proving it from workbook-visible evidence",
            "weak L3 references mention discovery but do not force uniqueness, ambiguity fallback, or target/source role separation",
        ],
        "required_l3_sections": [
            "Header and table discovery protocol",
            "Unique semantic match requirement",
            "Header-vs-data row classification",
            "Target/source role separation",
            "Ambiguity fallback and fail-closed behavior",
        ],
        "runnable_pattern_must_include": [
            "discover_candidate_header_rows(workbook_or_sheet)",
            "classify_header_vs_data_row(row_values, nearby_rows)",
            "require_unique_semantic_match(candidates, label_or_role)",
            "derive_table_bounds_from_non_empty_geometry(ws, header_row)",
        ],
        "verification_must_include": [
            "selected source and target positions are supported by workbook-visible labels or table geometry",
            "semantic matches are unique; ambiguous matches stop the write",
            "target writes do not depend on row-1/header assumptions alone",
        ],
        "fallback_must_include": [
            "add secondary cues from neighboring labels, sheet role, target geometry, or table boundaries",
            "if still ambiguous, do not write broadly; keep the repair local and fail closed",
        ],
        "must_not_add": [
            "debug/probe instructions such as printing dimensions or sample rows",
            "specific cell coordinates, task ids, or source excerpts",
            "a broad always-read L2 workflow mandate",
            "a duplicate sibling reference for the same discovery mechanism",
        ],
    },
    "target-range-hygiene": {
        "upgrade_action": "rewrite_existing_l3_or_add_missing_sections",
        "why_current_anchor_is_weak": [
            "executor failures often come from computing correctly but writing outside the intended answer region",
            "weak L3 references do not force allowed-write sets, source snapshots, or changed-cell audits",
        ],
        "required_l3_sections": [
            "Destination-first allowed-write-set construction",
            "Source snapshot before write",
            "Changed-cell audit after save",
            "Source/target overlap handling",
            "Bounded repair fallback",
        ],
        "runnable_pattern_must_include": [
            "build_allowed_targets(task_or_workbook_evidence)",
            "snapshot_cells(ws, coordinates)",
            "write_allowed_values(ws, values_by_coord, allowed_targets)",
            "audit_changed_cells(ws, before_snapshot, allowed_targets)",
        ],
        "verification_must_include": [
            "changed cells are a subset of the allowed target set",
            "required target cells are populated after save/reopen",
            "source cells near or overlapping the target region are preserved unless explicitly requested",
        ],
        "fallback_must_include": [
            "restore extra changed cells from the snapshot",
            "repair only missing target cells; do not clear broad rows or columns",
        ],
        "must_not_add": [
            "whole-row/whole-column clearing as a default repair",
            "bare column-letter formula ranges without row bounds",
            "single-task coordinate examples in L2",
            "a duplicate destination-mapping sibling reference",
        ],
    },
    "openpyxl-api-pitfalls": {
        "upgrade_action": "rewrite_existing_l3_or_add_missing_sections",
        "why_current_anchor_is_weak": [
            "executor failures often come from confusing Cell objects with raw values or relying on unevaluated workbook state",
            "weak L3 references list API cautions but do not provide safe iterator, merged-cell, style, or save/reopen branches",
        ],
        "required_l3_sections": [
            "Cell object vs raw value decision",
            "iter_rows(values_only=...) rule",
            "Merged-cell write handling",
            "Formula/source workbook dual-load",
            "Save/reopen validation",
        ],
        "runnable_pattern_must_include": [
            "iter_cells_with_coordinates(ws, ..., values_only=False)",
            "load write_wb with data_only=False and values_wb with data_only=True",
            "copy_cell_style(src_cell, dst_cell)",
            "save_and_reopen(output_path)",
        ],
        "verification_must_include": [
            "target cells are writable Cell objects when coordinates/styles/writeback matter",
            "workbook opens after save and formulas/styles are intentionally preserved or replaced",
            "iterator branches do not treat row tuples as single cells",
        ],
        "fallback_must_include": [
            "switch values_only=False when coordinate/style/writeback is required",
            "write only to the top-left cell of a merged range unless the task explicitly changes structure",
            "replace unsupported API calls with documented openpyxl iterator or key-access patterns",
        ],
        "must_not_add": [
            "debug prints of ws.max_row/ws.max_column or sample rows",
            "API anecdotes in L2",
            "placeholder snippets without imports or defined helpers",
            "task-specific workbook coordinates",
        ],
    },
}


def _reference_upgrade_proposal(
    *,
    anchor: str,
    block: dict[str, Any],
    unit_ids: list[str],
) -> dict[str, Any]:
    template = _ANCHOR_UPGRADE_TEMPLATES.get(anchor)
    if template:
        return {
            "kind": "anchor_level_l3_contract",
            "target_reference": f"references/{anchor}.md",
            "supported_unit_ids": unit_ids,
            **template,
        }
    return {
        "kind": "generic_anchor_contract",
        "target_reference": f"references/{anchor}.md",
        "supported_unit_ids": unit_ids,
        "upgrade_action": "rewrite_existing_l3_or_ignore_if_already_covered",
        "why_current_anchor_is_weak": [
            "current evidence may indicate the existing anchor lacks a clear trigger, decision boundary, verification, or fallback",
        ],
        "required_l3_sections": [
            "Trigger",
            "Decision Rule",
            "Runnable Pattern or Checklist",
            "Verification",
            "Fallback On Mismatch",
            "Scope Boundary",
        ],
        "runnable_pattern_must_include": [],
        "verification_must_include": [str(block.get("verification") or "")],
        "fallback_must_include": [str(block.get("fallback") or "")],
        "must_not_add": [
            "task-specific coordinates",
            "debug probes",
            "duplicate references",
            "external source excerpts copied verbatim",
        ],
    }


def _render_list(label: str, values: list[str]) -> list[str]:
    lines = [f"- {label}:"]
    if not values:
        lines.append("  - (none)")
        return lines
    lines.extend(f"  - {value}" for value in values if value)
    return lines


def _is_canonical_unit(unit: dict[str, Any]) -> bool:
    if _is_workflow_contract(unit):
        return False
    return bool(unit.get("source_unit_ids")) or str(unit.get("source_path") or "").startswith("canonical://")


def _render_workflow_unit(unit: dict[str, Any]) -> list[str]:
    lines = [
        f"- `{unit['unit_id']}` from `{unit.get('source_path', 'workflow')}`",
        "  - kind: `workflow_contract`",
        f"  - source_unit_ids: `{unit.get('source_unit_ids') or []}`",
        f"  - mechanism_families: `{unit.get('mechanism_families') or []}`",
        f"  - relation: `{unit.get('unit_relation', 'unknown')}`",
        f"  - relation reason: {unit.get('unit_relevance_reason', '')}",
        f"  - quality: `{unit.get('unit_quality_score', unit.get('confidence', ''))}`",
        "",
        "#### Workflow Contract",
        "",
        f"- trigger: {unit.get('trigger') or ''}",
        f"- scope_boundary: {unit.get('scope_boundary') or ''}",
        f"- patcher_contract: {unit.get('patcher_contract') or ''}",
        "",
        "##### Ordered Steps",
    ]
    lines.extend(f"- {step}" for step in _as_nonempty_list(unit.get("ordered_steps")))
    lines.extend(["", "##### MUST"])
    lines.extend(f"- {item}" for item in _as_nonempty_list(unit.get("must_do")))
    lines.extend(["", "##### FORBID"])
    lines.extend(f"- {item}" for item in _as_nonempty_list(unit.get("must_not_do")))
    lines.extend(["", "##### Verification Gates"])
    lines.extend(f"- {item}" for item in _as_nonempty_list(unit.get("verification_gates")))
    fallback = _as_nonempty_list(unit.get("fallback_on_mismatch"))
    if fallback:
        lines.extend(["", "##### Fallback"])
        lines.extend(f"- {item}" for item in fallback)
    return lines


def _render_unit(unit: dict[str, Any]) -> list[str]:
    if _is_workflow_contract(unit):
        return _render_workflow_unit(unit)
    if _is_canonical_unit(unit):
        lines = [
            f"- `{unit['unit_id']}` from `{unit.get('source_path', 'canonical')}`",
            f"  - kind: `{unit.get('kind', 'canonical')}`",
            f"  - source_unit_ids: `{unit.get('source_unit_ids') or []}`",
            f"  - relation: `{unit.get('unit_relation', 'unknown')}`",
            f"  - relation reason: {unit.get('unit_relevance_reason', '')}",
            f"  - decision_boundary: {unit.get('decision_boundary') or unit.get('decision_rule') or ''}",
            f"  - action_protocol: {unit.get('action_protocol') or ''}",
            f"  - quality: `{unit.get('unit_quality_score', unit.get('confidence', ''))}`",
        ]
        if unit.get("kind") in {"verification", "fallback", "scope_guard"}:
            lines.append(
                f"  - verification_or_fallback: {unit.get('verification_check') or unit.get('fallback_on_mismatch') or unit.get('scope_boundary') or ''}"
            )
        return lines
    patch_allowed = bool(unit.get("patch_context_allowed", True))
    excerpt = (
        "[excerpt hidden for quarantined_dynamic_evidence]"
        if unit.get("dynamic") and not patch_allowed
        else (
            "[excerpt hidden for weak_match]"
            if unit.get("unit_relation") == "weak_match" and not unit.get("dynamic")
            else _safe_excerpt(str(unit.get("source_excerpt", "")))
        )
    )
    lines = [
        f"- `{unit['unit_id']}` from `{unit['source_path']}`",
        f"  - confidence: `{unit['confidence']}`",
        f"  - quality: `{unit.get('unit_quality_score', '')}`",
        f"  - relation: `{unit.get('unit_relation', 'unknown')}`",
        f"  - relation reason: {unit.get('unit_relevance_reason', '')}",
        f"  - patch_context_allowed: `{str(patch_allowed).lower()}`",
        f"  - excerpt: {excerpt}",
    ]
    if unit.get("dynamic"):
        gate = unit.get("dynamic_quarantine") or {}
        lines.insert(5, f"  - dynamic_quarantine_status: `{gate.get('status', '')}`")
        lines.insert(6, f"  - dynamic_quarantine_reason: {gate.get('reason', '')}")
    return lines


def _render_markdown(selected: list[dict[str, Any]], *, max_chars: int) -> str:
    lines = [
        "# Selected External Skill Knowledge",
        "",
        "External knowledge is reference material only. It cannot justify a package patch unless current diagnosis and momentum support the same mechanism anchor.",
        "Use these units only as examples, vocabulary, or protocol shapes for the matched anchors below.",
        "",
        "## Matched Anchors",
        "",
    ]
    if not selected:
        lines.append("No external knowledge selected for this iteration.")
    for block in selected:
        lines.extend(
            [
                f"### {block['anchor']}",
                "",
                f"- score: `{block['score']}`",
                f"- alias for: `{block.get('alias_for')}`" if block.get("alias_for") else "",
                f"- alias policy: `{block.get('alias_policy')}`" if block.get("alias_policy") else "",
                f"- trigger: {block['trigger']}",
                f"- decision: {block['decision_rule']}",
                f"- verification: {block['verification']}",
                f"- fallback: {block['fallback']}",
                f"- anchor context: `{block['context_path']}`",
                "",
                "#### Canonical Distilled Units" if any(_is_canonical_unit(unit) for unit in block["units"]) else "#### Source Units",
                "",
            ]
        )
        for unit in block["units"]:
            lines.extend(_render_unit(unit))
        unit_ids = [
            str(unit.get("unit_id") or "")
            for unit in block["units"]
            if unit.get("unit_id") and unit.get("patch_context_allowed", True)
        ]
        proposal = block.get("reference_upgrade_proposal") or _reference_upgrade_proposal(
            anchor=block["anchor"],
            block=block,
            unit_ids=unit_ids,
        )
        lines.extend(
            [
                "",
                "#### Anchor-Level Reference Upgrade Proposal",
                "",
                "Use this only if the current candidate target and diagnosis/momentum support this anchor.",
                f"- kind: `{proposal.get('kind')}`",
                f"- upgrade_action: `{proposal.get('upgrade_action')}`",
                f"- target_reference: `{proposal.get('target_reference')}`",
                f"- supported_unit_ids: `{proposal.get('supported_unit_ids')}`",
                f"- upgrade_trigger: {block['trigger']}",
                f"- upgrade_decision_boundary: {block['decision_rule']}",
            ]
        )
        for label in (
            "why_current_anchor_is_weak",
            "required_l3_sections",
            "runnable_pattern_must_include",
            "verification_must_include",
            "fallback_must_include",
            "must_not_add",
        ):
            lines.extend(_render_list(label, list(proposal.get(label) or [])))
        lines.extend(
            [
                "- If the current package already covers this exact mechanism, ignore these units as `already_covered` instead of duplicating a reference.",
            ]
        )
        if block.get("guard_knowledge"):
            lines.extend(
                [
                    "",
                    "#### Conflict Guard Knowledge",
                    "",
                    "These guard anchors are not permission to patch extra mechanisms. Use them to scope the primary remedy and preserve neighboring behavior.",
                ]
            )
            for guard in block.get("guard_knowledge") or []:
                lines.extend(
                    [
                        "",
                        f"##### Guard: {guard.get('anchor')}",
                        f"- reason: {guard.get('reason')}",
                        f"- trigger: {guard.get('trigger')}",
                        f"- decision: {guard.get('decision_rule')}",
                        f"- verification: {guard.get('verification')}",
                        f"- fallback: {guard.get('fallback')}",
                        f"- guard_unit_ids: `{guard.get('unit_ids')}`",
                    ]
                )
                proposal = guard.get("reference_upgrade_proposal") or {}
                if proposal:
                    lines.extend(
                        [
                            f"- guard_target_reference: `{proposal.get('target_reference')}`",
                            f"- guard_must_not_add: `{proposal.get('must_not_add')}`",
                        ]
                    )
                for unit in guard.get("units") or []:
                    lines.extend(_render_unit(unit))
        outcome_lines: list[str] = []
        for unit in block["units"]:
            summary = unit.get("outcome_summary") or {}
            if summary.get("selected_count"):
                outcome_lines.append(
                    "- `{unit}` used={used} helped={helped} hurt={hurt} helped_tasks={helped_tasks} hurt_tasks={hurt_tasks} side_effects={side_effects} guard_anchors={guards}".format(
                        unit=unit.get("unit_id"),
                        used=summary.get("used_count", 0),
                        helped=summary.get("helped_count", 0),
                        hurt=summary.get("hurt_count", 0),
                        helped_tasks=summary.get("helped_task_ids") or [],
                        hurt_tasks=summary.get("hurt_task_ids") or [],
                        side_effects=summary.get("side_effects") or [],
                        guards=summary.get("guard_anchors") or [],
                    )
                )
                for reason in summary.get("hurt_reasons") or []:
                    outcome_lines.append(f"  - hurt_reason: {reason}")
        if outcome_lines:
            lines.extend(
                [
                    "",
                    "#### External Unit Outcome Memory",
                    "",
                    "Use this memory as a scope guard. If a unit helped target tasks but hurt other tasks, preserve the helper only behind the primary trigger and check the guard anchors above.",
                    *outcome_lines,
                ]
            )
        lines.append("")
    text = "\n".join(lines).rstrip() + "\n"
    if len(text) > max_chars:
        return text[: max(0, max_chars - 80)].rstrip() + "\n\n[Truncated by external knowledge max chars]\n"
    return text


def _anchor_score_breakdown(
    *,
    anchor: str,
    meta: dict[str, Any],
    context: str,
    preferred_anchor: str,
    final_score: int,
) -> dict[str, Any]:
    base_score = _anchor_score(anchor, meta, context)
    if preferred_anchor and anchor == preferred_anchor:
        preferred_bonus = 100
    elif preferred_anchor:
        preferred_bonus = 60
    else:
        preferred_bonus = 0
    return {
        "base_anchor_score": base_score,
        "preferred_anchor_bonus": preferred_bonus,
        "final_score": final_score,
        "anchor_literal_mentions": context.lower().count(anchor.lower()),
        "title_mentions": context.lower().count(str(meta.get("title", "")).lower())
        if meta.get("title")
        else 0,
        "target_features": _target_feature_summary(_target_local_context(context)),
    }


def _assess_retrieval_sufficiency(
    *,
    selected: list[dict[str, Any]],
    anchors: dict[str, Any],
    units: list[dict[str, Any]],
    context: str,
    context_text: str,
    preferred_anchor: str,
    target_level: bool,
    anchor_items: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    target_context = _target_local_context(context_text or context)
    target_features = _target_feature_summary(target_context)
    reasons: list[str] = []
    anchor_reasons: dict[str, list[str]] = {}
    threshold_payload = {
        "min_units_per_anchor": RETRIEVAL_THRESHOLDS["min_units_per_anchor"],
        "min_supporting_units": RETRIEVAL_THRESHOLDS["min_supporting_units"],
        "min_selected_unit_confidence": RETRIEVAL_THRESHOLDS["min_selected_unit_confidence"],
        "min_mechanism_overlap": RETRIEVAL_THRESHOLDS["min_mechanism_overlap"],
    }

    if preferred_anchor and not anchor_items:
        reasons.append("preferred_anchor_not_in_index")
    if target_level and not selected:
        reasons.append("no_selected_anchor_for_target_pattern")

    required_families = set(target_features.get("required_mechanism_families") or [])
    for block in selected:
        anchor = str(block.get("anchor") or "")
        block_reasons: list[str] = []
        anchor_unit_count = sum(1 for unit in units if unit.get("anchor") == anchor)
        selected_units = block.get("units") or []
        usable_selected_units = [
            unit for unit in selected_units if unit.get("patch_context_allowed", True)
        ]
        supporting_units = [
            unit
            for unit in usable_selected_units
            if unit.get("unit_relation") == "supports_current_anchor"
        ]
        highest_confidence = max(
            (_unit_confidence(unit) for unit in usable_selected_units),
            default=0.0,
        )
        if anchor_unit_count < int(RETRIEVAL_THRESHOLDS["min_units_per_anchor"]):
            block_reasons.append("unit_count_below_minimum")
        if len(supporting_units) < int(RETRIEVAL_THRESHOLDS["min_supporting_units"]):
            block_reasons.append("no_supporting_units_for_current_pattern")
        if selected_units and highest_confidence < float(RETRIEVAL_THRESHOLDS["min_selected_unit_confidence"]):
            block_reasons.append("selected_units_below_confidence_threshold")
        if required_families:
            covered_families = {
                family
                for family in required_families
                if any(
                    _source_satisfies_mechanism_family(_unit_text(unit), family)
                    for unit in usable_selected_units
                )
            }
            if not required_families <= covered_families:
                block_reasons.append("selected_units_missing_required_mechanism_family")
        if block_reasons:
            anchor_reasons[anchor] = block_reasons
            for reason in block_reasons:
                if reason not in reasons:
                    reasons.append(reason)
        block["sufficiency"] = {
            "available_unit_count": anchor_unit_count,
            "selected_unit_count": len(selected_units),
            "usable_selected_unit_count": len(usable_selected_units),
            "supporting_unit_count": len(supporting_units),
            "highest_selected_confidence": highest_confidence,
            "reasons": block_reasons,
        }

    insufficient = bool(target_level and reasons)
    target_anchor = preferred_anchor or (selected[0]["anchor"] if selected else "")
    return {
        "retrieval_schema_version": 2,
        "target_features": target_features,
        "thresholds": threshold_payload,
        "insufficient_units": insufficient,
        "insufficient_reasons": reasons if insufficient else [],
        "anchor_insufficient_reasons": anchor_reasons if insufficient else {},
        "selection_status": "insufficient" if insufficient else ("selected" if selected else "empty"),
        "allow_empty_result_before_dynamic_extractor": True,
        "dynamic_extractor_request": {
            "should_trigger": insufficient,
            "target_anchor": target_anchor,
            "reason": reasons[0] if reasons else "",
            "target_features": target_features,
        },
        "index_anchor_count": len(anchors),
        "candidate_anchor_count": len(anchor_items),
    }


def retrieve_external_knowledge(
    *,
    knowledge_index_path: Path,
    diagnoses_path: Path | None,
    momentum_overlay_path: Path | None,
    momentum_memory_path: Path | None,
    output_md_path: Path,
    output_json_path: Path,
    external_unit_outcomes_path: Path | None = None,
    context_text: str = "",
    preferred_anchor: str | None = None,
    max_anchors: int = 3,
    max_units_per_anchor: int = 5,
    max_chars: int = 12000,
) -> dict[str, Any]:
    """Select external knowledge supported by current diagnosis/momentum text."""
    index = json.loads(knowledge_index_path.read_text(encoding="utf-8"))
    context = "\n\n".join(
        [
            _read_optional(diagnoses_path),
            _read_optional(momentum_overlay_path),
            _read_optional(momentum_memory_path),
            context_text or "",
        ]
    )
    anchors = index.get("anchors", {})
    units, unit_layer, canonical_units_available, raw_units_available = _units_from_index(
        index,
        knowledge_index_path,
    )
    outcome_rows = _read_outcome_rows(external_unit_outcomes_path)

    scored: list[tuple[int, str, dict[str, Any], dict[str, Any]]] = []
    preferred_anchor = (preferred_anchor or "").strip()
    anchor_items = _anchor_lookup_candidates(preferred_anchor, anchors)
    for anchor, meta in anchor_items:
        if _suppress_live_formula_primary_anchor(
            anchor=anchor,
            preferred_anchor=preferred_anchor,
            context=context,
        ):
            continue
        score = _anchor_score(anchor, meta, context)
        if preferred_anchor and anchor == preferred_anchor:
            score += 100
        elif preferred_anchor:
            score += 60
        if score > 0:
            scored.append(
                (
                    score,
                    anchor,
                    meta,
                    _anchor_score_breakdown(
                        anchor=anchor,
                        meta=meta,
                        context=context,
                        preferred_anchor=preferred_anchor,
                        final_score=score,
                    ),
                )
            )
    scored.sort(key=lambda item: (-item[0], item[1]))

    selected: list[dict[str, Any]] = []
    for score, anchor, meta, score_breakdown in scored[:max_anchors]:
        context_meta = _context_meta_for_preferred_anchor(
            preferred_anchor=preferred_anchor,
            anchor=anchor,
            meta=meta,
            context=context,
        )
        context_meta = dict(context_meta)
        target_context_source = context_text or context
        context_meta["_target_context"] = _target_local_context(target_context_source)
        anchor_units = _select_units(
            units,
            anchor=anchor,
            max_units=max_units_per_anchor,
            context_meta=context_meta,
        )
        for unit in anchor_units:
            unit_id = str(unit.get("unit_id") or "")
            if unit_id:
                unit["outcome_summary"] = _outcome_summary_for_unit(
                    unit_id,
                    outcome_rows,
                    source_unit_ids=[str(item) for item in unit.get("source_unit_ids") or []],
                )
        patch_allowed_units = [
            unit for unit in anchor_units if unit.get("patch_context_allowed", True)
        ]
        unit_ids = [
            str(unit.get("unit_id") or "")
            for unit in patch_allowed_units
            if unit.get("unit_id")
        ]
        supporting_unit_ids = [
            str(unit.get("unit_id") or "")
            for unit in patch_allowed_units
            if unit.get("unit_id") and unit.get("unit_relation") == "supports_current_anchor"
        ]
        block_for_proposal = {
            "anchor": anchor,
            "trigger": context_meta.get("trigger", ""),
            "decision_rule": context_meta.get("decision", ""),
            "verification": context_meta.get("verification", ""),
            "fallback": context_meta.get("fallback", ""),
        }
        reference_upgrade_proposal = _reference_upgrade_proposal(
            anchor=anchor,
            block=block_for_proposal,
            unit_ids=supporting_unit_ids,
        )
        guard_knowledge = _select_guard_blocks(
            anchor=anchor,
            anchors=anchors,
            units=units,
            outcome_rows=outcome_rows,
        )
        selected.append(
            {
                "anchor": anchor,
                "score": score,
                "score_breakdown": score_breakdown,
                "alias_for": context_meta.get("alias_for", ""),
                "alias_policy": context_meta.get("alias_policy", ""),
                "trigger": context_meta.get("trigger", ""),
                "decision_rule": context_meta.get("decision", ""),
                "verification": context_meta.get("verification", ""),
                "fallback": context_meta.get("fallback", ""),
                "context_path": context_meta.get("context_path", ""),
                "unit_ids": unit_ids,
                "reference_upgrade_proposal": reference_upgrade_proposal,
                "guard_knowledge": guard_knowledge,
                "units": [
                    {
                        **unit,
                        "source_excerpt": _safe_excerpt(str(unit.get("source_excerpt", ""))),
                    }
                    for unit in anchor_units
                ],
            }
        )

    sufficiency = _assess_retrieval_sufficiency(
        selected=selected,
        anchors=anchors,
        units=units,
        context=context,
        context_text=context_text,
        preferred_anchor=preferred_anchor,
        target_level=bool(context_text or preferred_anchor),
        anchor_items=anchor_items,
    )
    payload = {
        **sufficiency,
        "knowledge_index_path": str(knowledge_index_path),
        "external_unit_outcomes_path": str(external_unit_outcomes_path) if external_unit_outcomes_path else "",
        "outcome_rows_available": len(outcome_rows),
        "knowledge_unit_layer": unit_layer,
        "canonical_units_available": canonical_units_available,
        "raw_units_available": raw_units_available,
        "selected_anchors": [block["anchor"] for block in selected],
        "guard_anchors": sorted(
            {
                str(guard.get("anchor") or "")
                for block in selected
                for guard in block.get("guard_knowledge") or []
                if guard.get("anchor")
            }
        ),
        "max_anchors": max_anchors,
        "max_units_per_anchor": max_units_per_anchor,
        "max_chars": max_chars,
        "preferred_anchor": preferred_anchor,
        "preferred_anchor_aliases": _ANCHOR_ALIASES.get(preferred_anchor, []),
        "target_level": bool(context_text or preferred_anchor),
        "matched": selected,
    }
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    output_md_path.write_text(_render_markdown(selected, max_chars=max_chars), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Select run-local external skill knowledge for one training iteration.")
    parser.add_argument("--knowledge-index", required=True)
    parser.add_argument("--diagnoses", required=True)
    parser.add_argument("--momentum-overlay")
    parser.add_argument("--momentum-memory")
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--external-unit-outcomes")
    parser.add_argument("--max-anchors", type=int, default=3)
    parser.add_argument("--max-units-per-anchor", type=int, default=5)
    parser.add_argument("--max-chars", type=int, default=12000)
    args = parser.parse_args()

    payload = retrieve_external_knowledge(
        knowledge_index_path=Path(args.knowledge_index),
        diagnoses_path=Path(args.diagnoses),
        momentum_overlay_path=Path(args.momentum_overlay) if args.momentum_overlay else None,
        momentum_memory_path=Path(args.momentum_memory) if args.momentum_memory else None,
        output_md_path=Path(args.output_md),
        output_json_path=Path(args.output_json),
        external_unit_outcomes_path=Path(args.external_unit_outcomes) if args.external_unit_outcomes else None,
        max_anchors=args.max_anchors,
        max_units_per_anchor=args.max_units_per_anchor,
        max_chars=args.max_chars,
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

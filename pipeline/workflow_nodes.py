"""Semantic workflow-node registry for anchor-local skill mechanisms.

The registry is intentionally static and lightweight.  Anchors remain the
primary retrieval/edit key; semantic nodes only organize same-node composition
context for diagnoser hints, patcher routing, bootstrap L2 text, and outcome
summaries.
"""

from __future__ import annotations

import re
from typing import Any


SEMANTIC_NODE_ORDER = (
    "workbook_grounded_discovery",
    "target_range_binding",
    "operation_decision",
    "compute_or_transform",
    "writeback",
    "verification",
)

SEMANTIC_NODE_REGISTRY: dict[str, dict[str, Any]] = {
    "workbook_grounded_discovery": {
        "anchors": ["workbook-grounded-discovery", "openpyxl-api-pitfalls"],
        "protocol_lines": [
            "1. Inspect workbook inventory:",
            "   - Open the workbook and list sheet names, used ranges, visible tables, formulas, merged cells, defined names, and style-only regions.",
            "   - Check both values and formulas when formula behavior may affect downstream decisions.",
            "",
            "2. Locate semantic structure:",
            "   - Identify headers, row labels, section boundaries, source tables, target regions, and cross-sheet references from workbook evidence.",
            "   - Treat ambiguous labels, hidden rows/columns, and formatted-but-empty areas as discovery issues before writing.",
            "",
            "3. Prefer workbook evidence over prompt guesses:",
            "   - Do not hardcode row or column positions until visible labels, formulas, or table geometry confirm them.",
            "   - Resolve workbook ambiguity before target binding, computation, or structural edits.",
            "",
            "4. Emit discovery facts:",
            "   - source sheet/range",
            "   - target sheet/range candidates",
            "   - header rows/columns",
            "   - ambiguous labels or missing structures",
            "   - workbook structures that must be preserved",
        ],
    },
    "target_range_binding": {
        "anchors": [
            "target-range-hygiene",
            "workbook-grounded-discovery",
            "modify-specific-columns",
            "period-category-grid-placement",
        ],
        "protocol_lines": [
            "1. Bind write targets before computation:",
            "   - Identify the exact cells, ranges, rows, columns, or sheets that are allowed to change.",
            "   - Separate source ranges from answer ranges when the workbook uses nearby or overlapping regions.",
            "",
            "2. Snapshot non-target content:",
            "   - Record nearby values, formulas, formatting, merged regions, and labels before any write.",
            "   - Treat every unbound cell as forbidden to change unless the task explicitly says otherwise.",
            "",
            "3. Map outputs to target geometry:",
            "   - Align computed results to the target shape, sparse destinations, row/column labels, and declared answer cells.",
            "   - Do not expand the write area to convenient helper ranges or entire rows/columns.",
            "",
            "4. Emit target constraints:",
            "   - allowed writes",
            "   - forbidden writes",
            "   - overlapping source/target cells",
            "   - shape and coverage expectations",
            "   - post-save changed-cell audit",
        ],
    },
    "operation_decision": {
        "anchors": [
            "formula-vs-literal-output",
            "blank-zero-placeholder",
            "matching-normalization",
            "aggregation-order-preservation",
            "formula-vs-direct-assignment",
            "live-formula-delivery",
            "formula-delivery-and-cache-safety",
            "structural-edit-vs-output-placement",
        ],
        "protocol_lines": [
            "1. Decide the output contract first:",
            "   - If the task asks for final values and does not explicitly require formulas, compute in Python and write literal values.",
            "   - If the task explicitly asks to create, preserve, or update formulas, follow the formula path.",
            "",
            "2. Resolve blank/zero/placeholder semantics before computation:",
            "   - Treat blanks, zeros, dashes, N/A, and placeholders according to workbook evidence and task wording.",
            "   - Do not let formula/literal rules convert blanks or placeholders into values unless required.",
            "",
            "3. Normalize matching keys before lookup or grouping:",
            "   - Apply trim/case/type normalization when workbook evidence shows inconsistent keys.",
            "   - Preserve original displayed labels unless the target explicitly requires normalized labels.",
            "",
            "4. Preserve aggregation and output-order boundaries:",
            "   - If grouping or summarization is involved, preserve the required group order, row scope, and source boundary.",
            "   - Do not reorder outputs unless the task asks for sorting.",
            "",
            "5. Emit an operation plan:",
            "   - operation kind: formula / literal / lookup / aggregation / transform / format",
            "   - selected references",
            "   - forbidden edits",
            "   - required verification checks",
        ],
    },
    "compute_or_transform": {
        "anchors": [
            "aggregation-order-preservation",
            "matching-normalization",
            "lookup-merge",
            "row-column-reordering-by-label",
            "row-pair-deletion-and-filtering",
            "rolling-window-scope",
            "openpyxl-api-pitfalls",
        ],
        "protocol_lines": [
            "1. Choose computation grain:",
            "   - Decide whether the operation is per-cell, per-row, per-group, whole-table, cross-sheet, or structural.",
            "   - Keep the grain consistent with the target geometry and operation_decision branch.",
            "",
            "2. Apply selected operation references:",
            "   - Use lookup, aggregation, matching, reorder, filtering, parsing, rolling-window, or API-safety references only when their triggers are present.",
            "   - Normalize keys before matching and preserve source order when output order is graded.",
            "",
            "3. Preserve source semantics:",
            "   - Keep row order, grouping keys, displayed labels, units, dates, blanks, zeros, and numeric types unless the task requires conversion.",
            "   - Do not let a broad transform rewrite target binding or workbook discovery decisions.",
            "",
            "4. Emit computed result table:",
            "   - output rows/columns",
            "   - key mapping",
            "   - unmatched or ambiguous items",
            "   - fallback values",
            "   - mechanism-specific verification checks",
        ],
    },
    "writeback": {
        "anchors": [
            "target-range-hygiene",
            "formula-vs-literal-output",
            "blank-zero-placeholder",
            "formatting-preservation",
        ],
        "protocol_lines": [
            "1. Write only bound targets:",
            "   - Restrict writes to the allowed target set from target_range_binding.",
            "   - Never clear or rewrite entire rows, columns, sheets, or helper ranges unless explicitly required.",
            "",
            "2. Preserve workbook state:",
            "   - Preserve formulas, formatting, merged cells, blanks, zeros, comments, dimensions, and unrelated regions unless the task asks to change them.",
            "   - Restore accidental non-target changes before saving the final output.",
            "",
            "3. Use correct value type:",
            "   - Write a literal value, formula, blank, zero, formatted value, or structural change according to operation_decision.",
            "   - Do not convert blanks/placeholders, formulas, or formatting as a side effect of another mechanism.",
            "",
            "4. Save and reopen:",
            "   - Save output.xlsx, reopen it, and compare written targets plus sampled non-target cells.",
            "   - Treat save/reopen mismatch as a repair signal before final verification.",
        ],
    },
    "verification": {
        "anchors": [
            "target-range-hygiene",
            "formula-vs-literal-output",
            "workbook-grounded-discovery",
            "openpyxl-api-pitfalls",
            "formatting-preservation",
        ],
        "protocol_lines": [
            "1. Reopen output.xlsx after save.",
            "",
            "2. Verify target correctness:",
            "   - Check target values, formulas, blanks, zeros, formatting, row order, column order, and output shape according to the selected mechanisms.",
            "   - Use formula and data-only read paths separately when formula preservation or literal output matters.",
            "",
            "3. Verify preservation invariants:",
            "   - Confirm non-target cells, formulas, formatting, merged regions, workbook structure, and key source ranges were not unintentionally changed.",
            "   - Audit nearby cells around the target boundary, not only the exact answer cells.",
            "",
            "4. Run mechanism-specific checks:",
            "   - formula/literal branch check",
            "   - target-range changed-cell audit",
            "   - workbook-discovery sanity check",
            "   - openpyxl API safety check",
            "   - blank/zero, matching, aggregation, or formatting checks when those references were selected",
            "",
            "5. Emit repair decision:",
            "   - pass",
            "   - recompute",
            "   - narrow write range",
            "   - restore non-target cells",
            "   - switch formula/literal branch",
        ],
    },
}

ANCHOR_PRIMARY_NODE: dict[str, str] = {
    "workbook-grounded-discovery": "workbook_grounded_discovery",
    "openpyxl-api-pitfalls": "workbook_grounded_discovery",
    "target-range-hygiene": "target_range_binding",
    "modify-specific-columns": "target_range_binding",
    "period-category-grid-placement": "target_range_binding",
    "formula-vs-literal-output": "operation_decision",
    "formula-vs-direct-assignment": "operation_decision",
    "live-formula-delivery": "operation_decision",
    "formula-delivery-and-cache-safety": "operation_decision",
    "aggregation-order-preservation": "operation_decision",
    "blank-zero-placeholder": "operation_decision",
    "matching-normalization": "operation_decision",
    "structural-edit-vs-output-placement": "operation_decision",
    "lookup-merge": "compute_or_transform",
    "row-column-reordering-by-label": "compute_or_transform",
    "row-pair-deletion-and-filtering": "compute_or_transform",
    "rolling-window-scope": "compute_or_transform",
    "formatting-preservation": "writeback",
}

ANCHOR_ROLE_LABELS: dict[str, str] = {
    "workbook-grounded-discovery": "workbook discovery",
    "openpyxl-api-pitfalls": "API safety",
    "target-range-hygiene": "target range boundary",
    "modify-specific-columns": "column binding",
    "period-category-grid-placement": "row/column grid placement",
    "formula-vs-literal-output": "output type decision",
    "formula-vs-direct-assignment": "formula/direct assignment boundary",
    "live-formula-delivery": "live formula branch",
    "formula-delivery-and-cache-safety": "formula cache safety",
    "aggregation-order-preservation": "grouping/order boundary",
    "blank-zero-placeholder": "missing-value semantics",
    "matching-normalization": "key/text matching boundary",
    "structural-edit-vs-output-placement": "structural edit branch",
    "lookup-merge": "lookup/join computation",
    "row-column-reordering-by-label": "label-based reordering",
    "row-pair-deletion-and-filtering": "filter/delete transform",
    "rolling-window-scope": "rolling-window scope",
    "formatting-preservation": "formatting writeback",
}

GLOBAL_COMPOSITION_RULES = (
    "Select references by concrete workbook/task evidence, then combine only the mechanisms whose triggers are present.",
    "Preserve each matched reference's scope boundary; a numeric, formatting, lookup, aggregation, or matching remedy must not rewrite unrelated traversal, target-range, or workbook-discovery logic.",
    "When two references conflict, keep the narrower target-supported mechanism and document the rejected branch in code comments or verification assertions.",
    "Add at least one post-save check for every selected mechanism, including conflict checks for untouched cells, order, formulas, formatting, blanks/zeros, or source references when relevant.",
)

CORE_WORKFLOW_NODE_STEPS: dict[str, str] = {
    "workbook_grounded_discovery": "Inspect sheets, headers, table boundaries, formulas, and workbook structures before choosing the operation path.",
    "target_range_binding": "Bind source ranges, target cells, and non-target preservation boundaries before computing or writing.",
    "operation_decision": "Decide the operation branch, including formula vs literal output, aggregation, lookup, formatting, structural edit, blank/zero semantics, and matching requirements.",
    "compute_or_transform": "Compute, match, aggregate, parse, reorder, or transform data using workbook evidence and the selected mechanism references.",
    "writeback": "Write only the intended answer region while preserving unrelated values, formulas, formatting, blanks, and zeros.",
    "verification": "Reopen output.xlsx and verify target values, types, formulas, non-target preservation, and key workbook invariants.",
}


def normalize_anchor(anchor: Any) -> str:
    text = str(anchor or "").strip().lower().replace("_", "-")
    text = re.sub(r"[^a-z0-9.-]+", "-", text).strip("-")
    return text


def normalize_semantic_node(node: Any) -> str:
    text = str(node or "").strip().lower().replace("-", "_").replace(" ", "_")
    text = re.sub(r"[^a-z0-9_]+", "_", text).strip("_")
    return text if text in SEMANTIC_NODE_REGISTRY else ""


def infer_semantic_node(anchor: Any) -> str:
    slug = normalize_anchor(anchor)
    if not slug:
        return ""
    if slug in ANCHOR_PRIMARY_NODE:
        return ANCHOR_PRIMARY_NODE[slug]
    if any(token in slug for token in ("header", "sheet", "workbook", "table", "openpyxl")):
        return "workbook_grounded_discovery"
    if any(token in slug for token in ("target", "range", "column", "placement", "cell")):
        return "target_range_binding"
    if any(token in slug for token in ("formula", "literal", "blank", "zero", "placeholder", "aggregation", "matching")):
        return "operation_decision"
    if any(token in slug for token in ("lookup", "join", "merge", "filter", "delete", "rolling", "reorder")):
        return "compute_or_transform"
    if any(token in slug for token in ("format", "writeback", "style")):
        return "writeback"
    return ""


def anchors_for_node(node: Any) -> list[str]:
    semantic_node = normalize_semantic_node(node)
    if not semantic_node:
        return []
    return list(SEMANTIC_NODE_REGISTRY[semantic_node].get("anchors") or [])


def related_anchors_for_node(node: Any, exclude_anchor: str = "") -> list[str]:
    excluded = normalize_anchor(exclude_anchor)
    return [anchor for anchor in anchors_for_node(node) if normalize_anchor(anchor) != excluded]


def node_reference_paths(
    node: Any,
    *,
    available_reference_slugs: set[str] | None = None,
    prefix: str = "references/",
) -> list[str]:
    available = {normalize_anchor(item) for item in available_reference_slugs or set()}
    paths: list[str] = []
    for anchor in anchors_for_node(node):
        slug = normalize_anchor(anchor)
        if available and slug not in available:
            continue
        paths.append(f"{prefix}{slug}.md")
    return paths


def render_node_aware_core_workflow() -> str:
    lines = [
        "## Core Workflow",
        "",
        "Use this node order as the default control flow; skip a node only when concrete task/workbook evidence makes it irrelevant.",
        "",
    ]
    for index, node in enumerate(SEMANTIC_NODE_ORDER, start=1):
        step = CORE_WORKFLOW_NODE_STEPS[node]
        lines.append(f"{index}. **{node}**: {step}")
    lines.extend(
        [
            "",
            "For same-node cross-mechanism conflicts, use the Mechanism Composition Protocol below to coordinate the applicable references.",
        ]
    )
    return "\n".join(lines).rstrip()


def _node_should_render(
    node: str,
    selected: set[str],
    available: set[str],
) -> bool:
    anchors = {normalize_anchor(anchor) for anchor in anchors_for_node(node)}
    if anchors & selected:
        return True
    if anchors & available:
        return True
    return False


def render_node_aware_mechanism_composition_protocol(
    *,
    selected_anchors: list[str],
    available_reference_slugs: set[str],
) -> str:
    selected = {normalize_anchor(anchor) for anchor in selected_anchors}
    available = {normalize_anchor(anchor) for anchor in available_reference_slugs}
    lines = [
        "## Mechanism Composition Protocol",
        "",
        *[f"- {rule}" for rule in GLOBAL_COMPOSITION_RULES],
    ]
    for node in SEMANTIC_NODE_ORDER:
        if not _node_should_render(node, selected, available):
            continue
        refs = node_reference_paths(node, available_reference_slugs=available)
        if not refs:
            continue
        lines.extend(["", f"### {node}", "", "Coordinate:"])
        for ref in refs:
            slug = ref.removeprefix("references/").removesuffix(".md")
            role = ANCHOR_ROLE_LABELS.get(slug, "same-node mechanism")
            lines.append(f"- {ref} - {role}")
        lines.extend(["", "Protocol:"])
        protocol_lines = SEMANTIC_NODE_REGISTRY[node].get("protocol_lines")
        if protocol_lines:
            lines.extend(str(line) for line in protocol_lines)
        else:
            for rule in SEMANTIC_NODE_REGISTRY[node].get("protocol") or []:
                lines.append(f"- {rule}")
    return "\n".join(lines).rstrip()

"""Run-local bootstrap from downloaded high-quality spreadsheet skills.

This is deliberately conservative: external knowledge can initialize the run's
skill package and meta policy, but later training still requires current
diagnosis/momentum evidence before patching the package.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
import argparse

from external_skills.meta_synthesis import (
    run_external_meta_synthesis_sync,
    write_synthesis_report,
)
from pipeline.package_health import write_package_health_report
from pipeline.workflow_nodes import (
    SEMANTIC_NODE_ORDER,
    render_node_aware_core_workflow,
    render_node_aware_mechanism_composition_protocol,
)
from prompts.meta_skill import INITIAL_META_SKILL_SPREADSHEETBENCH


ANCHOR_LIBRARY: dict[str, dict[str, str]] = {
    "formula-vs-literal-output": {
        "title": "Formula vs Literal Output",
        "trigger": "graded cells may contain formulas, stale cached calculations, or formula text where concrete saved values are safer.",
        "decision": "If the task asks for final values and does not explicitly require formulas, compute the value in Python and save the literal result.",
        "verification": "Reopen the saved workbook and confirm checked cells do not contain residual formula strings.",
        "fallback": "If a checked cell still starts with '=', recompute it in Python and overwrite the cell with a literal value.",
        "keywords": "formula formulas literal concrete computed data_only recalc readback",
    },
    "target-range-hygiene": {
        "title": "Target Range Hygiene",
        "trigger": "the task gives explicit answer cells, a bounded output area, or sparse destinations.",
        "decision": "Map computations to allowed cells before writing and leave cells outside the allowed set unchanged.",
        "verification": "Compare the set of changed cells with the intended target set.",
        "fallback": "Restore any extra changed cell from the input copy and rerun with corrected bounds.",
        "keywords": "target range answer position bounds writeback sparse cells",
    },
    "workbook-grounded-discovery": {
        "title": "Workbook Grounded Discovery",
        "trigger": "headers, sheet names, or table layout must be inferred from the workbook rather than the prompt alone.",
        "decision": "Inspect actual sheets and locate semantic headers before choosing reads or writes.",
        "verification": "Check that discovered positions contain the expected labels and neighboring data shape.",
        "fallback": "If discovery is ambiguous, narrow the search using nearby labels, sheet names, or table boundaries.",
        "keywords": "header headers sheet table layout discover locate workbook structure",
    },
    "matching-normalization": {
        "title": "Matching Normalization",
        "trigger": "labels, keys, or names must be matched across rows, columns, or sheets.",
        "decision": "Normalize whitespace and case for semantic matching, then require a unique match before using it.",
        "verification": "Each selected key maps to exactly one source item and one destination item.",
        "fallback": "If multiple candidates match, add a secondary key or inspect adjacent context before writing.",
        "keywords": "match matching lookup key normalize normalization whitespace case join",
    },
    "aggregation-order-preservation": {
        "title": "Aggregation Order Preservation",
        "trigger": "records must be grouped, ranked, counted, summed, or listed in source order.",
        "decision": "Aggregate with explicit ordering rather than incidental dictionary or sort behavior.",
        "verification": "Output keys and aggregate values follow the requested or source-derived order.",
        "fallback": "If ordering is wrong, rebuild from original records with an explicit order list.",
        "keywords": "aggregate group count sum rank sort order ordering first seen",
    },
    "blank-zero-placeholder": {
        "title": "Blank Zero Placeholder",
        "trigger": "empty, missing, zero, or placeholder output behavior affects grading.",
        "decision": "Distinguish intentional blank, numeric zero, and display-only placeholders before writing.",
        "verification": "Blank cells, zero-valued cells, and formatted placeholders match their intended roles.",
        "fallback": "If blank/zero role was confused, clear or rewrite only those cells and verify again.",
        "keywords": "blank zero missing empty placeholder none null dash",
    },
    "openpyxl-api-pitfalls": {
        "title": "Openpyxl API Pitfalls",
        "trigger": "openpyxl code touches iter_rows results, merged cells, defined names, or formula-related attributes.",
        "decision": "Choose values_only deliberately and distinguish Cell objects from raw values.",
        "verification": "The script runs without AttributeError and the workbook opens after save.",
        "fallback": "If an API call fails, replace it with a supported iterator or key-access pattern.",
        "keywords": "openpyxl iter_rows tuple merged defined names worksheet api value",
    },
    "formatting-preservation": {
        "title": "Formatting Preservation",
        "trigger": "new values must visually match existing styled cells.",
        "decision": "Copy style from a neighboring exemplar only after identifying the corresponding styled region.",
        "verification": "Inserted values align visually with the surrounding styled region.",
        "fallback": "If style is inconsistent, recopy from the closest same-role exemplar.",
        "keywords": "format style font fill border color alignment number format",
    },
    "multi-table-section-scoping": {
        "title": "Multi Table Section Scoping",
        "trigger": "multiple tables, repeated headers, sections, or subtables appear in one sheet.",
        "decision": "Bind each computation to the intended section before reading or writing; never let a same-named header in a neighboring table capture the operation.",
        "verification": "Source rows, target rows, and header labels all belong to the same discovered section.",
        "fallback": "If section identity is ambiguous, use nearby titles, blank-row boundaries, or target geometry before writing.",
        "keywords": "section sections subtable subtables repeated header multiple tables table block",
    },
    "structural-edit-vs-output-placement": {
        "title": "Structural Edit vs Output Placement",
        "trigger": "the task may require inserting/deleting/reordering structure rather than only filling values.",
        "decision": "Classify whether the deliverable is a structural workbook edit or a value placement before mutating rows, columns, or sheets.",
        "verification": "Workbook shape, formulas, and target values match the requested structural change after save/reopen.",
        "fallback": "If structure changed incorrectly, restore from input and reapply the minimal row/column/sheet operation.",
        "keywords": "insert delete remove move reorder structure row column sheet placement output",
    },
    "row-column-reordering-by-label": {
        "title": "Row Column Reordering By Label",
        "trigger": "rows or columns must be reordered, sorted, aligned, or copied according to labels.",
        "decision": "Use labels and stable keys to map old positions to new positions; do not rely on current positional coincidence.",
        "verification": "Every moved row or column preserves its label, values, formulas, and formatting in the requested order.",
        "fallback": "If order is wrong, rebuild the mapping from labels and restore untouched rows/columns from the input copy.",
        "keywords": "reorder sort align row column label order move copy transpose",
    },
    "modify-specific-columns": {
        "title": "Modify Specific Columns",
        "trigger": "only named columns or selected measures should be modified.",
        "decision": "Resolve requested column names to workbook headers and restrict writes to those columns.",
        "verification": "Changed cells appear only under the intended column headers.",
        "fallback": "If a wrong column changed, restore it and rerun with a header-to-column map.",
        "keywords": "column columns header selected named modify update measure field",
    },
    "row-pair-deletion-and-filtering": {
        "title": "Row Pair Deletion And Filtering",
        "trigger": "rows must be deleted, filtered, paired, or retained according to conditions.",
        "decision": "Compute the keep/delete mask from workbook evidence before mutating row order or deleting rows.",
        "verification": "Remaining rows match the intended predicate and preserve the order of retained records.",
        "fallback": "If deletion removes the wrong rows, restore and apply a mask from bottom to top.",
        "keywords": "delete filter remove retain rows condition pair mask drop keep",
    },
    "rolling-window-scope": {
        "title": "Rolling Window Scope",
        "trigger": "moving averages, cumulative values, trailing periods, or rolling windows are requested.",
        "decision": "Define each window's start, end, inclusivity, and reset boundary before computing.",
        "verification": "Window outputs match expected row/period counts and reset at the right group boundary.",
        "fallback": "If windows shift, recompute with explicit index ranges rather than formula fill assumptions.",
        "keywords": "rolling moving trailing cumulative window average period reset",
    },
    "period-category-grid-placement": {
        "title": "Period Category Grid Placement",
        "trigger": "values must be placed at the intersection of periods, months, quarters, years, categories, or labels.",
        "decision": "Normalize period and category labels, then write to the matched row/column intersection.",
        "verification": "Each output lands at the correct period-category coordinate and neighboring cells remain unchanged.",
        "fallback": "If placement is off, rebuild row and column maps from workbook labels before recomputing.",
        "keywords": "month quarter year period category grid intersection placement date label",
    },
    "formula-delivery-and-cache-safety": {
        "title": "Formula Delivery And Cache Safety",
        "trigger": "the task explicitly requires formulas or formula text and grading may inspect formula strings or cached values.",
        "decision": "Deliver live formulas only when explicitly required, and verify formula text separately from cached values.",
        "verification": "Formula cells contain valid formulas under data_only=False and do not depend on unavailable recalculation when values are graded.",
        "fallback": "If formulas cannot be safely cached, switch to literal output unless the task explicitly requires formulas.",
        "keywords": "formula cache cached recalculation recalculate data_only formula text live formula",
    },
    "formula-vs-direct-assignment": {
        "title": "Formula Vs Direct Assignment",
        "trigger": "the task wording may be interpreted as either writing a formula or directly assigning computed values.",
        "decision": "Choose direct saved values by default for final-answer cells; write formulas only when editable/recalculable formulas are explicitly required.",
        "verification": "Check both formula text and readback value according to the selected branch.",
        "fallback": "If the branch is ambiguous, use formula-vs-literal-output rather than introducing live formulas.",
        "keywords": "formula direct assignment write formula saved value literal editable recalculable",
    },
    "live-formula-delivery": {
        "title": "Live Formula Delivery",
        "trigger": "the task explicitly requires editable formulas, fill-down behavior, formula text, or recalculation by the spreadsheet.",
        "decision": "Write live formulas only behind explicit evidence, with stable references and target-bounded ranges.",
        "verification": "Under data_only=False, every target formula has the intended text, references, and fill behavior.",
        "fallback": "If live-formula evidence is weak or formula cache matters more than formula text, fall back to saved literal output.",
        "keywords": "live formula editable fill down drag formula text references recalculable",
    },
    "lookup-merge": {
        "title": "Lookup Merge",
        "trigger": "data must be looked up, joined, merged, or mapped across tables or sheets.",
        "decision": "Build normalized unique keys for both source and destination before joining values.",
        "verification": "Every joined destination has exactly one source match or an explicit fallback value.",
        "fallback": "If joins are ambiguous, add secondary keys or inspect nearby labels before writing.",
        "keywords": "lookup merge join vlookup xlookup index match map key",
    },
    "selection-control-cell-semantics": {
        "title": "Selection Control Cell Semantics",
        "trigger": "a dropdown, checkbox, selector, control cell, or parameter cell changes downstream output.",
        "decision": "Identify control cells and update only the intended controls before reading dependent outputs.",
        "verification": "Dependent values reflect the selected control state after save/reopen or explicit recomputation.",
        "fallback": "If dependencies do not update, reconstruct the controlled logic directly in Python.",
        "keywords": "dropdown checkbox selector control parameter validation option choice dependent",
    },
    "label-semantics-position-mapping": {
        "title": "Label Semantics Position Mapping",
        "trigger": "semantic labels determine where values should be read or written.",
        "decision": "Map labels to coordinates through workbook text, not through hardcoded row/column positions.",
        "verification": "Every selected coordinate is justified by a visible label or nearby semantic cue.",
        "fallback": "If label mapping is ambiguous, add context from neighboring labels or sheet title.",
        "keywords": "label semantic position mapping coordinate header named row column",
    },
    "cell-color-and-style-semantics": {
        "title": "Cell Color And Style Semantics",
        "trigger": "cell color, fill, font, border, or visual style carries semantic meaning.",
        "decision": "Read style attributes as data only when the task explicitly uses visual semantics.",
        "verification": "Style-derived classifications match workbook-visible examples and output preserves necessary styling.",
        "fallback": "If style semantics conflict with values, prioritize the task's explicit rule and verify both.",
        "keywords": "color fill font border style highlight visual shaded conditional formatting",
    },
    "balancing-direction": {
        "title": "Balancing Direction",
        "trigger": "values must be balanced, reconciled, allocated, or adjusted to match totals.",
        "decision": "Determine whether the task adjusts sources to totals, totals to sources, or residuals to a balancing row.",
        "verification": "Post-save subtotals, totals, and residuals reconcile in the requested direction.",
        "fallback": "If totals drift, recompute the residual or allocation from the original source values.",
        "keywords": "balance balancing reconcile residual allocation total subtotal difference variance",
    },
    "number-formatting": {
        "title": "Number Formatting",
        "trigger": "numeric display, percentages, currency, dates, times, or precision affect the answer.",
        "decision": "Write typed values and apply workbook-consistent number formats; do not store display strings unless requested.",
        "verification": "Saved cells have the intended raw value and display format after reopen.",
        "fallback": "If display differs, copy number format from a same-role exemplar while preserving the typed value.",
        "keywords": "number format percent percentage currency decimal precision date time display",
    },
    "propagate-derived-columns": {
        "title": "Propagate Derived Columns",
        "trigger": "a derived column, formula pattern, or computed field must extend across rows.",
        "decision": "Infer the row-level derivation from existing exemplars and propagate only to intended rows.",
        "verification": "Each derived row uses the correct row-local inputs and stops at the table boundary.",
        "fallback": "If propagation spills, rebuild from table bounds and row-local dependencies.",
        "keywords": "derived column propagate fill down computed field formula pattern row local",
    },
    "text-transformation-and-parsing": {
        "title": "Text Transformation And Parsing",
        "trigger": "text must be parsed, split, concatenated, normalized, or transformed.",
        "decision": "Derive parsing rules from workbook examples and preserve separators, case, and blank behavior.",
        "verification": "Transformed text matches workbook examples and does not corrupt unrelated text cells.",
        "fallback": "If parsing is ambiguous, use surrounding examples or leave unsupported rows unchanged.",
        "keywords": "text parse split concatenate normalize case prefix suffix separator string",
    },
    "conditional-aggregation-scope": {
        "title": "Conditional Aggregation Scope",
        "trigger": "sums, counts, averages, or filters depend on conditions.",
        "decision": "Classify whether the condition applies per row, per group, per section, or globally before aggregating.",
        "verification": "Included/excluded rows match the condition and aggregate scope.",
        "fallback": "If result is wrong, audit inclusion rows before changing the write location.",
        "keywords": "conditional condition sumif countif averageif filter aggregate criteria scope",
    },
}

CORE_INITIAL_ANCHORS = [
    "formula-vs-literal-output",
    "target-range-hygiene",
    "workbook-grounded-discovery",
    "openpyxl-api-pitfalls",
    "aggregation-order-preservation",
    "blank-zero-placeholder",
    "matching-normalization",
]

SEED_COMMON_PITFALLS = [
    "- **Cell indices are 1-based**: `ws.cell(row=1, column=1)` is A1.",
    "- **`data_only=True` destroys formulas on save**: Use a separate workbook object for reading calculated values.",
    "- **`ws.max_row` overcounts**: May include formatted-but-empty rows. Scan the column to find the last non-empty cell when you need the true data range.",
]

WORKFLOW_COMMON_PITFALLS = [
    "- Do not rely on openpyxl to calculate formulas after saving; compute required final values in Python when literal output is expected.",
    "- Do not fill blanks, zeros, or placeholders interchangeably; preserve the role implied by the workbook and task.",
    "- Do not rewrite broad workbook regions when the answer position is bounded.",
]

DEFAULT_MAX_REFERENCES = 7
DEFAULT_MAX_KNOWLEDGE_ANCHORS = 32
DEFAULT_MAX_UNITS_PER_ANCHOR = 32


@dataclass
class BootstrapReport:
    corpus_dir: str
    output_dir: str
    source_files: int = 0
    selected_anchors: list[str] = field(default_factory=list)
    initial_skill_dir: str = ""
    initial_meta_skill_path: str = ""
    health_report_path: str = ""
    knowledge_index_path: str = ""
    canonical_units_path: str = ""
    anchor_context_dir: str = ""
    sources_manifest_path: str = ""
    external_meta_supplement_path: str = ""
    external_meta_synthesis_report_path: str = ""
    external_meta_synthesis_status: str = ""
    external_meta_fallback_used: bool = True
    external_meta_synthesis_cost: dict[str, Any] = field(default_factory=dict)
    selected_anchor_count: int = 0
    knowledge_unit_count: int = 0
    canonical_unit_count: int = 0
    reused_existing: bool = False
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SKIP_SOURCE_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "node_modules",
    "site-packages",
    "venv",
}


def _has_skipped_source_part(path: Path) -> bool:
    return any(part in _SKIP_SOURCE_PARTS for part in path.parts)


def _is_skill_package_path(rel_path: Path) -> bool:
    parts = rel_path.parts
    if not parts:
        return False
    lower_path = str(rel_path).lower()
    if "xlsx" not in parts and "spreadsheet" not in lower_path:
        return False
    return (
        "skills" in parts
        or "final_skill" in parts
        or "seeds" in parts
        or any(part.startswith("snapshot_iter_") for part in parts)
    )


def _is_reference_source_path(rel_path: Path) -> bool:
    return rel_path.suffix == ".md" and "references" in rel_path.parts and _is_skill_package_path(rel_path)


def _is_skill_md_source_path(rel_path: Path) -> bool:
    return rel_path.name == "SKILL.md" and _is_skill_package_path(rel_path)


def _is_skill_source_path(rel_path: Path) -> bool:
    if _is_reference_source_path(rel_path):
        return True
    if _is_skill_md_source_path(rel_path):
        return True
    return False


def _read_markdown_files(corpus_dir: Path) -> dict[str, str]:
    all_files: dict[str, str] = {}
    skill_files: dict[str, str] = {}
    if not corpus_dir.exists():
        return all_files
    for path in sorted(corpus_dir.rglob("*.md")):
        if _has_skipped_source_part(path):
            continue
        try:
            rel_path = path.relative_to(corpus_dir)
        except ValueError:
            rel_path = Path(path.name)
        rel = str(rel_path)
        text = path.read_text(encoding="utf-8", errors="replace")
        all_files[rel] = text
        if _is_skill_source_path(rel_path):
            skill_files[rel] = text
    return skill_files or all_files


def _source_manifest(corpus_dir: Path, files: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rel, text in sorted(files.items()):
        path = corpus_dir / rel
        rows.append(
            {
                "source_path": rel,
                "absolute_path": str(path),
                "chars": len(text),
                "lines": text.count("\n") + 1,
            }
        )
    return rows


def _score_anchor(anchor: str, corpus_text: str) -> int:
    keywords = ANCHOR_LIBRARY[anchor]["keywords"].split()
    lower = corpus_text.lower()
    return sum(lower.count(keyword) for keyword in keywords)


_LEAK_RE = re.compile(
    r"\b(?:hidden|gold(?:en)?|ground[- ]?truth)\b|"
    r"\bexpected\s*[=:]|"
    r"\bgot\s*[=:]",
    re.IGNORECASE,
)

_CELL_COORD_RE = re.compile(r"\b[A-Z]{1,3}\d{1,7}(?::[A-Z]{1,3}\d{1,7})?\b")
_COLUMN_RANGE_RE = re.compile(r"\b[A-Z]{1,3}:[A-Z]{1,3}\b")
_DEBUG_PROBE_RE = re.compile(
    r"\bprint\s*\(|\bws\.max_row\b|\bws\.max_column\b|sample rows?|raw values?",
    re.IGNORECASE,
)
_WEAK_GENERIC_RE = re.compile(
    r"^(?:read|inspect|check|use|verify)\s+(?:the\s+)?(?:workbook|spreadsheet|data|file)\s*(?:carefully)?\.?$",
    re.IGNORECASE,
)


def _clean_source_line(line: str) -> str:
    clean = " ".join(line.strip("-*# \t").split())
    clean = clean.replace("`", "'")
    return clean


def _unit_risk_flags(text: str) -> list[str]:
    flags: list[str] = []
    if _LEAK_RE.search(text):
        flags.append("leakage_pattern")
    if _DEBUG_PROBE_RE.search(text):
        flags.append("debug_probe_or_print")
    if _CELL_COORD_RE.search(text) or _COLUMN_RANGE_RE.search(text):
        flags.append("specific_cell_or_range")
    if _WEAK_GENERIC_RE.search(text):
        flags.append("too_generic")
    if len(text.split()) < 7:
        flags.append("too_short")
    return flags


def _unit_quality(text: str, *, hits: int) -> tuple[float, list[str], list[str]]:
    flags = _unit_risk_flags(text)
    reasons: list[str] = []
    score = min(0.86, 0.45 + hits * 0.08)
    lower = text.lower()
    if any(term in lower for term in ("verify", "reopen", "read back", "readback", "check")):
        score += 0.08
        reasons.append("has_verification_signal")
    if any(term in lower for term in ("fallback", "if", "otherwise", "when", "unless")):
        score += 0.06
        reasons.append("has_branch_or_fallback_signal")
    if any(term in lower for term in ("do not", "never", "avoid", "must not", "refuse")):
        score += 0.05
        reasons.append("has_boundary_or_antipattern_signal")
    if any(term in lower for term in ("compute", "write", "preserve", "snapshot", "normalize", "match", "group")):
        score += 0.04
        reasons.append("has_action_signal")
    if not reasons:
        reasons.append("keyword_overlap_only")
    if "leakage_pattern" in flags:
        score -= 0.5
    if "debug_probe_or_print" in flags:
        score -= 0.2
    if "specific_cell_or_range" in flags:
        score -= 0.18
    if "too_generic" in flags:
        score -= 0.22
    if "too_short" in flags:
        score -= 0.18
    return round(max(0.0, min(0.95, score)), 3), reasons, flags


def _knowledge_units(
    anchor: str,
    files: dict[str, str],
    *,
    max_items: int = 8,
) -> list[dict[str, Any]]:
    keywords = ANCHOR_LIBRARY[anchor]["keywords"].split()
    item = ANCHOR_LIBRARY[anchor]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rel, text in files.items():
        for line in text.splitlines():
            clean = _clean_source_line(line)
            if len(clean) < 35 or len(clean) > 220:
                continue
            if _LEAK_RE.search(clean):
                continue
            lower = clean.lower()
            hits = sum(1 for keyword in keywords if keyword in lower)
            if hits >= 2 and clean not in seen:
                quality_score, quality_reasons, risk_flags = _unit_quality(clean, hits=hits)
                unit_id = f"{anchor}-{len(rows) + 1:03d}"
                rows.append(
                    {
                        "unit_id": unit_id,
                        "anchor": anchor,
                        "source_path": rel,
                        "trigger": item["trigger"],
                        "decision_rule": item["decision"],
                        "verification": item["verification"],
                        "fallback": item["fallback"],
                        "confidence": round(min(0.95, 0.5 + hits * 0.1), 2),
                        "unit_quality_score": quality_score,
                        "unit_quality_reasons": quality_reasons,
                        "risk_flags": risk_flags,
                        "source_excerpt": clean,
                    }
                )
                seen.add(clean)
                break
        if len(rows) >= max_items:
            break
    return rows


_CANONICAL_UNIT_KINDS: list[tuple[str, str]] = [
    ("decision_boundary", "Use the anchor's decision rule to classify when this mechanism applies before editing cells."),
    ("action_protocol", "Execute the mechanism as a closed loop: discover evidence, compute or transform, write only intended cells, then verify."),
    ("verification", "Convert the anchor verification into explicit save/reopen or changed-cell checks in generated solution code."),
    ("fallback", "When verification fails, narrow the repair to this anchor's fallback instead of broad workbook rewrites."),
    ("scope_guard", "Keep the remedy behind the trigger and preserve neighboring anchors that could conflict."),
]


def _canonical_action_protocol(anchor: str, item: dict[str, str]) -> str:
    protocols = {
        "formula-vs-literal-output": (
            "Classify whether target cells require live formulas or saved literals, compute literal values in Python when formulas are not explicitly required, write them, and verify with both data_only=True and data_only=False."
        ),
        "target-range-hygiene": (
            "Build an allowed-write set, snapshot nearby/source cells, write only allowed targets, and audit changed cells after save."
        ),
        "workbook-grounded-discovery": (
            "Discover sheets, headers, table bounds, and target geometry from workbook-visible evidence before selecting reads or writes."
        ),
        "openpyxl-api-pitfalls": (
            "Choose Cell objects versus raw values deliberately, keep code branches self-contained, and save/reopen to catch openpyxl API mistakes."
        ),
        "aggregation-order-preservation": (
            "Classify per-row, per-group, ranked, or global aggregation scope before reducing values, and preserve source or destination order explicitly."
        ),
        "blank-zero-placeholder": (
            "Classify missing-looking outputs as intentional blank, numeric zero, placeholder, or unresolved value before writing."
        ),
    }
    return protocols.get(anchor, item["decision"])


def _canonical_do_not_generalize(anchor: str) -> str:
    guards = {
        "formula-vs-literal-output": (
            "Do not turn ordinary formula wording into a blanket live-formula or blanket literal-output rule without workbook and task evidence."
        ),
        "target-range-hygiene": (
            "Do not replace destination planning with broad row/column clearing or single-task coordinates."
        ),
        "workbook-grounded-discovery": (
            "Do not expose debug probes or fixed workbook coordinates as durable skill instructions."
        ),
        "openpyxl-api-pitfalls": (
            "Do not move API anecdotes, debug prints, or tuple errors into L2 mandatory workflow."
        ),
        "aggregation-order-preservation": (
            "Do not sort, group, or aggregate by incidental Python behavior when the workbook implies an order."
        ),
    }
    return guards.get(anchor, "Do not convert one external example into a broad rule unless current diagnosis/momentum supports it.")


def _canonical_source_excerpt(anchor: str, kind: str) -> str:
    return (
        f"Canonical distilled {kind.replace('_', ' ')} for {anchor}; "
        "abstracted from external skills without copying source excerpts."
    )


def _canonical_units_for_anchor(
    anchor: str,
    raw_units: list[dict[str, Any]],
    *,
    max_units: int = 7,
) -> list[dict[str, Any]]:
    item = ANCHOR_LIBRARY[anchor]
    safe_raw = [
        unit
        for unit in raw_units
        if not any(flag in {"leakage_pattern", "debug_probe_or_print"} for flag in unit.get("risk_flags", []))
    ]
    safe_raw.sort(
        key=lambda unit: (
            float(unit.get("unit_quality_score", 0.0) or 0.0),
            float(unit.get("confidence", 0.0) or 0.0),
            str(unit.get("unit_id", "")),
        ),
        reverse=True,
    )
    source_ids = [str(unit.get("unit_id")) for unit in safe_raw if unit.get("unit_id")]
    source_paths = _dedupe_preserve_order(
        [str(unit.get("source_path")) for unit in safe_raw if unit.get("source_path")]
    )
    quality = max([float(unit.get("unit_quality_score", 0.0) or 0.0) for unit in safe_raw] or [0.74])
    distilled: list[dict[str, Any]] = []
    for idx, (kind, default_protocol) in enumerate(_CANONICAL_UNIT_KINDS, start=1):
        action_protocol = _canonical_action_protocol(anchor, item)
        if kind == "decision_boundary":
            action_protocol = item["decision"]
        elif kind == "verification":
            action_protocol = item["verification"]
        elif kind == "fallback":
            action_protocol = item["fallback"]
        elif kind == "scope_guard":
            action_protocol = _canonical_do_not_generalize(anchor)
        elif not action_protocol:
            action_protocol = default_protocol
        distilled.append(
            {
                "unit_id": f"{anchor}.canonical.{idx:03d}",
                "anchor": anchor,
                "kind": kind,
                "trigger": item["trigger"],
                "decision_rule": item["decision"],
                "decision_boundary": item["decision"],
                "action_protocol": action_protocol,
                "verification": item["verification"],
                "verification_check": item["verification"],
                "fallback": item["fallback"],
                "fallback_on_mismatch": item["fallback"],
                "scope_boundary": (
                    f"Use this mechanism only when the current diagnosis or momentum pattern matches `{anchor}`. "
                    "Keep the edit behind the trigger and preserve neighboring anchors that may conflict."
                ),
                "do_not_generalize_to": _canonical_do_not_generalize(anchor),
                "source_path": f"canonical://{anchor}",
                "source_excerpt": _canonical_source_excerpt(anchor, kind),
                "source_unit_ids": source_ids[:16],
                "source_paths": source_paths[:8],
                "confidence": round(max(0.74, min(0.95, quality + 0.04)), 3),
                "unit_quality_score": round(max(0.74, min(0.95, quality + 0.04)), 3),
                "unit_quality_reasons": [
                    "canonical_distillation",
                    f"source_unit_count={len(source_ids)}",
                    "abstracted_no_source_excerpt",
                ],
                "risk_flags": [],
            }
        )
    for idx, line in enumerate(_corpus_theme_lines(anchor, safe_raw), start=len(distilled) + 1):
        if len(distilled) >= max_units:
            break
        distilled.append(
            {
                "unit_id": f"{anchor}.canonical.{idx:03d}",
                "anchor": anchor,
                "kind": "corpus_theme",
                "trigger": item["trigger"],
                "decision_rule": item["decision"],
                "decision_boundary": item["decision"],
                "action_protocol": line,
                "verification": item["verification"],
                "verification_check": item["verification"],
                "fallback": item["fallback"],
                "fallback_on_mismatch": item["fallback"],
                "scope_boundary": (
                    f"Use this corpus-derived theme only under `{anchor}` evidence; do not copy external wording."
                ),
                "do_not_generalize_to": _canonical_do_not_generalize(anchor),
                "source_path": f"canonical://{anchor}",
                "source_excerpt": _canonical_source_excerpt(anchor, "corpus_theme"),
                "source_unit_ids": source_ids[:16],
                "source_paths": source_paths[:8],
                "confidence": round(max(0.74, min(0.95, quality + 0.02)), 3),
                "unit_quality_score": round(max(0.74, min(0.95, quality + 0.02)), 3),
                "unit_quality_reasons": [
                    "canonical_distillation",
                    "corpus_theme",
                    f"source_unit_count={len(source_ids)}",
                ],
                "risk_flags": [],
            }
        )
    return distilled[:max_units]


def _canonical_units(
    *,
    anchors: list[str],
    knowledge_units: list[dict[str, Any]],
    max_units_per_anchor: int = 7,
) -> list[dict[str, Any]]:
    by_anchor: dict[str, list[dict[str, Any]]] = {
        anchor: [unit for unit in knowledge_units if unit.get("anchor") == anchor]
        for anchor in anchors
    }
    rows: list[dict[str, Any]] = []
    for anchor in anchors:
        if anchor not in ANCHOR_LIBRARY:
            continue
        rows.extend(
            _canonical_units_for_anchor(
                anchor,
                by_anchor.get(anchor, []),
                max_units=max_units_per_anchor,
            )
        )
    return rows


def _corpus_theme_lines(anchor: str, units: list[dict[str, Any]]) -> list[str]:
    text = "\n".join(str(unit.get("source_excerpt") or "") for unit in units).lower()
    if not text:
        return []
    theme_bank: dict[str, list[tuple[str, str]]] = {
        "workbook-grounded-discovery": [
            (r"\bheader|sheet|layout|table\b", "Treat header, sheet, and table-boundary discovery as a required precondition before selecting source or destination cells."),
            (r"\bunique|ambiguous|match\b", "Require uniqueness for discovered labels; if multiple labels match, add a secondary workbook-visible cue before writing."),
            (r"\bneighbor|nearby|context\b", "Use neighboring labels and non-empty cell geometry as tie-breakers when prompt wording is underspecified."),
        ],
        "target-range-hygiene": [
            (r"\btarget|answer|range|bounds?\b", "Build the allowed-write set before computing, then verify the post-save changed-cell set stays inside it."),
            (r"\bpreserve|source|unrelated|overwrite\b", "Snapshot source and non-target cells that are near the write region so accidental overwrites can be detected and restored."),
            (r"\bsparse|blank|clear\b", "For sparse targets, repair only missing target cells; do not clear broad rows or columns as a shortcut."),
        ],
        "openpyxl-api-pitfalls": [
            (r"\biter_rows|tuple|cell object|values_only\b", "Decide `values_only` at each iterator call; use Cell objects whenever coordinates, style, formula text, or writeback matters."),
            (r"\bmerged|style|copy\b", "Handle merged cells and styles through explicit supported branches rather than ad hoc writes to non-writable cells."),
            (r"\bsave|reopen|workbook opens\b", "Treat save/reopen as part of the implementation check, not a cosmetic final step."),
        ],
        "aggregation-order-preservation": [
            (r"\bgroup|aggregate|sum|count|rank\b", "Classify aggregation scope before computing: per-row, per-group, ranked list, or one global result."),
            (r"\border|sort|first\b", "Preserve source or destination order explicitly unless the task asks for sorting or ranking."),
            (r"\bkey|measure|column\b", "Separate grouping keys from numeric measures before reducing; do not infer the measure column from position alone."),
        ],
        "formula-vs-literal-output": [
            (r"\bformula|literal|concrete|data_only|recalc\b", "When final answer cells are graded as values, prefer computed literals and verify no unintended formula strings remain."),
            (r"\breadback|reopen|cache\b", "Use save/reopen readback to catch stale formula caches and residual formula text."),
        ],
        "blank-zero-placeholder": [
            (r"\bblank|empty|zero|placeholder|none\b", "Distinguish intentional blank, numeric zero, and display placeholder before writing any missing-looking output."),
        ],
        "formatting-preservation": [
            (r"\bformat|style|font|fill|border|alignment\b", "Copy formatting only from a same-role exemplar after the target region is known."),
        ],
    }
    lines: list[str] = []
    for pattern, line in theme_bank.get(anchor, []):
        if re.search(pattern, text) and line not in lines:
            lines.append(line)
    return lines


def _corpus_emphasis_section(anchor: str, units: list[dict[str, Any]] | None) -> str:
    lines = _corpus_theme_lines(anchor, units or [])
    if not lines:
        return ""
    body = "\n".join(f"- {line}" for line in lines)
    return f"\n\n## Corpus-Derived Emphasis\n\n{body}\n"


def _with_corpus_emphasis(text: str, anchor: str, units: list[dict[str, Any]] | None) -> str:
    emphasis = _corpus_emphasis_section(anchor, units)
    if not emphasis:
        return text
    marker = "\n## Scope Boundary\n"
    if marker in text:
        return text.replace(marker, emphasis + marker, 1)
    return text.rstrip() + emphasis


def _reference_text(anchor: str, units: list[dict[str, Any]]) -> str:
    mature = _mature_reference_text(anchor, units)
    if mature:
        return mature
    item = ANCHOR_LIBRARY[anchor]
    fn_name = "apply_" + re.sub(r"[^a-z0-9]+", "_", anchor.lower()).strip("_")
    return f"""# {item['title']}

## Trigger

Use this reference when {item['trigger']}

## Decision Rule

{item['decision']}

## Runnable Pattern

```python
def {fn_name}(workbook, context):
    \"\"\"Adapt this mechanism to the discovered workbook structure.\"\"\"
    if context.get("applies"):
        result = context["compute"]()
    else:
        result = context.get("passthrough")
    return result
```

## Verification

{item['verification']}

## Fallback On Mismatch

{item['fallback']}

## Scope Boundary

Apply this mechanism only when the trigger is present. If a task explicitly
contradicts the decision rule, follow the task and document the exception in
the generated solution code.
"""


def _mature_reference_text(anchor: str, units: list[dict[str, Any]] | None = None) -> str:
    if anchor == "workbook-grounded-discovery":
        return _with_corpus_emphasis("""# Workbook Grounded Discovery

## Trigger

Use this reference when sheet names, headers, table bounds, target positions, or source columns must be inferred from the workbook rather than trusted from the prompt alone.

## Decision Rule

Discover workbook structure before computing. Bind every read/write to sheet-local evidence: header labels, nearby non-empty cells, table boundaries, formulas, and target geometry. Do not guess a column or row from prompt wording when the workbook can confirm it.

## Runnable Pattern

```python
from openpyxl import load_workbook

def discover_tables(path):
    wb = load_workbook(path, data_only=False)
    tables = []
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=False))
        for r_idx, row in enumerate(rows, start=1):
            labels = []
            for c_idx, cell in enumerate(row, start=1):
                value = cell.value
                if isinstance(value, str) and value.strip():
                    labels.append((c_idx, value.strip().lower()))
            if len(labels) >= 2:
                tables.append({
                    "sheet": ws.title,
                    "header_row": r_idx,
                    "headers": labels,
                    "max_row": ws.max_row,
                    "max_col": ws.max_column,
                })
    return tables

def require_unique_header(tables, keyword):
    matches = []
    for table in tables:
        for col_idx, label in table["headers"]:
            if keyword.lower() in label:
                matches.append((table["sheet"], table["header_row"], col_idx, label))
    if len(matches) != 1:
        raise ValueError(f"ambiguous header discovery for {keyword}: {matches}")
    return matches[0]
```

## Verification

Before writing, assert that every chosen source column, destination column, and target region is supported by workbook-visible labels or geometry. Reopen the saved workbook and verify the same discovered locations still contain the expected role labels.

## Fallback On Mismatch

If discovery is ambiguous, do not write broadly. Add a secondary cue from neighboring labels, sheet role, table boundary, formula pattern, or target geometry, then rediscover. If a discovered header maps to multiple places, require a tie-breaker before computing.

## Scope Boundary

Use this for structural discovery. Do not turn it into a mandate to probe or print workbook dimensions in target-facing instructions; all discovery should be implemented inside `solution.py` and verified by assertions/readback.
""", anchor, units)
    if anchor == "target-range-hygiene":
        return _with_corpus_emphasis("""# Target Range Hygiene

## Trigger

Use this reference when the task gives answer cells, bounded output areas, sparse destinations, protected source regions, or any operation that could accidentally overwrite headers, formulas, or unrelated cells.

## Decision Rule

Plan destinations before computing. Build an explicit allowed-write set, snapshot any source cells that overlap the destination, write only allowed cells, then compare changed cells against the allowed set after saving.

## Runnable Pattern

```python
from openpyxl import load_workbook

def snapshot_cells(ws, coordinates):
    return {coord: ws[coord].value for coord in coordinates}

def write_allowed_values(ws, values_by_coord, allowed):
    extra = set(values_by_coord) - set(allowed)
    if extra:
        raise ValueError(f"refusing writes outside target set: {sorted(extra)}")
    before = snapshot_cells(ws, allowed)
    for coord, value in values_by_coord.items():
        ws[coord].value = value
    return before

def changed_cells(ws, before):
    changed = set()
    for coord, old_value in before.items():
        if ws[coord].value != old_value:
            changed.add(coord)
    return changed
```

## Verification

After save/reopen, recompute the changed-cell set for the target worksheet. The changed set must be a subset of the intended target set, and every required target cell must contain a workbook-visible value or formula required by the task.

## Fallback On Mismatch

If extra cells changed, restore them from the source snapshot and rerun with narrower write bounds. If required target cells are missing, repair only those cells; do not clear full rows, columns, or source tables to make room.

## Scope Boundary

Use this to protect workbook regions. It does not decide the computation itself; combine it with formula/literal, aggregation, matching, or formatting references when those triggers also apply.
""", anchor, units)
    if anchor == "openpyxl-api-pitfalls":
        return _with_corpus_emphasis("""# Openpyxl API Pitfalls

## Trigger

Use this reference when code touches `iter_rows`, merged cells, formulas, styles, workbook save/reopen, defined names, or any branch where Cell objects versus raw values matter.

## Decision Rule

Choose `values_only` deliberately. Use Cell objects when coordinates, styles, formulas, or writeback are needed; use raw values only for read-only computation. Never treat an `iter_rows()` row tuple as a single cell.

## Runnable Pattern

```python
from copy import copy
from openpyxl import load_workbook

def iter_cells_with_coordinates(ws, min_row=None, max_row=None, min_col=None, max_col=None):
    for row in ws.iter_rows(
        min_row=min_row,
        max_row=max_row,
        min_col=min_col,
        max_col=max_col,
        values_only=False,
    ):
        for cell in row:
            yield cell.coordinate, cell.value, cell

def copy_cell_style(src, dst):
    if src.has_style:
        dst.font = copy(src.font)
        dst.fill = copy(src.fill)
        dst.border = copy(src.border)
        dst.alignment = copy(src.alignment)
        dst.number_format = src.number_format

def save_and_reopen(path):
    wb = load_workbook(path, data_only=False)
    wb.save(path)
    return load_workbook(path, data_only=False)
```

## Inline Rich Text Branch

If the task asks for mixed formatting inside one cell, such as making only
some words bold, red, italic, or underlined, do not explore unrelated
openpyxl APIs. Try `CellRichText` once. If the runtime does not support the
needed rich text writeback, save normal cell values first and patch the sheet
XML with `zipfile` and `xml.etree.ElementTree`.

```python
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
ET.register_namespace("", MAIN_NS)

def q(tag):
    return f"{{{MAIN_NS}}}{tag}"

def patch_inline_rich_text(xlsx_path, sheet_xml_name, cell_ref, runs):
    xlsx_path = Path(xlsx_path)
    with zipfile.ZipFile(xlsx_path, "r") as zin:
        payload = {name: zin.read(name) for name in zin.namelist()}

    root = ET.fromstring(payload[sheet_xml_name])
    cell = root.find(f".//{q('c')}[@r='{cell_ref}']")
    if cell is None:
        raise ValueError(f"missing cell {cell_ref} in {sheet_xml_name}")
    for child in list(cell):
        cell.remove(child)
    cell.set("t", "inlineStr")
    inline = ET.SubElement(cell, q("is"))
    for text, style in runs:
        run = ET.SubElement(inline, q("r"))
        if style:
            rpr = ET.SubElement(run, q("rPr"))
            if style.get("bold"):
                ET.SubElement(rpr, q("b"))
            if style.get("italic"):
                ET.SubElement(rpr, q("i"))
            if style.get("underline"):
                ET.SubElement(rpr, q("u"))
            if style.get("color"):
                ET.SubElement(rpr, q("color"), {"rgb": style["color"]})
        node = ET.SubElement(run, q("t"))
        if text.strip() != text:
            node.set(f"{{{XML_NS}}}space", "preserve")
        node.text = text

    payload[sheet_xml_name] = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    tmp_path = xlsx_path.with_suffix(xlsx_path.suffix + ".tmp")
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in payload.items():
            zout.writestr(name, data)
    tmp_path.replace(xlsx_path)
```

## Verification

Run the script end-to-end, save, and reopen the workbook. Verify that target cells are writable Cell objects, workbook opens without corruption, formula cells are intentionally formula strings only when required, and style-copy branches do not mutate source cells.

## Fallback On Mismatch

If an AttributeError mentions tuple/value confusion, switch to `values_only=False` and unpack row tuples into cells. If merged-cell writes fail, write to the top-left cell of the merged range or unmerge only when the task explicitly requires structure changes.

## Scope Boundary

Use this for implementation safety. Do not add debug probes, print workbook dimensions, or expose API exception anecdotes in SKILL.md; keep API details in this L3 reference.
""", anchor, units)
    if anchor == "aggregation-order-preservation":
        return _with_corpus_emphasis("""# Aggregation Order Preservation

## Trigger

Use this reference when records must be grouped, counted, summed, ranked, filtered, deduplicated, listed, or mapped back to rows while preserving source order or requested output order.

## Decision Rule

Decide whether the task wants per-row computation, per-group aggregation, or one global aggregate before writing. Preserve source order unless the task explicitly asks for sorting/ranking. Keep grouping keys separate from numeric measure columns.

## Runnable Pattern

```python
from collections import OrderedDict

def ordered_groupby(records, key_fn, value_fn):
    groups = OrderedDict()
    for record in records:
        key = key_fn(record)
        groups.setdefault(key, []).append(value_fn(record))
    return groups

def aggregate_groups(records, key_fn, value_fn, reducer=sum):
    groups = ordered_groupby(records, key_fn, value_fn)
    return [(key, reducer(values)) for key, values in groups.items()]

def align_to_destination_order(aggregates, destination_keys):
    by_key = {key: value for key, value in aggregates}
    missing = [key for key in destination_keys if key not in by_key]
    if missing:
        raise ValueError(f"missing aggregate keys for destinations: {missing}")
    return [(key, by_key[key]) for key in destination_keys]
```

## Verification

Check that aggregate scope matches the prompt: per-row results preserve row count, per-group results preserve group count, and global aggregates write to a single intended target. Verify output key order against source order or destination label order before saving.

## Fallback On Mismatch

If counts or sums are wrong, reclassify the scope before changing formulas or target cells. If ordering is wrong, rebuild from an explicit source-order or destination-order list rather than sorting incidentally.

## Scope Boundary

Use this for grouping and ordering mechanics. Combine with target-range hygiene for where to write and workbook-grounded discovery for which columns are keys versus measures.
""", anchor, units)
    return ""


def _anchor_context_text(anchor: str, units: list[dict[str, Any]]) -> str:
    item = ANCHOR_LIBRARY[anchor]
    lines = [
        f"# External Knowledge Anchor: {anchor}",
        "",
        "External knowledge is reference material only. It cannot justify a package patch unless current diagnosis and momentum support this same anchor.",
        "",
        "## Trigger",
        "",
        item["trigger"],
        "",
        "## Decision Rule",
        "",
        item["decision"],
        "",
        "## Verification",
        "",
        item["verification"],
        "",
        "## Fallback",
        "",
        item["fallback"],
        "",
        "## Knowledge Units",
        "",
    ]
    if not units:
        lines.append("- No source-backed units found; use only the canonical mechanism contract.")
    for unit in units:
        lines.extend(
            [
                f"### {unit['unit_id']}",
                "",
                f"- source: `{unit['source_path']}`",
                f"- confidence: `{unit['confidence']}`",
                f"- excerpt: {unit['source_excerpt']}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _skill_md(selected: list[str]) -> str:
    selected = _dedupe_preserve_order(selected)
    lines = [
        "---",
        yaml.safe_dump(
            {
                "name": "xlsx",
                "description": "Solve spreadsheet editing tasks with workbook-grounded Python and closed-loop verification.",
            },
            sort_keys=False,
        ).strip(),
        "---",
        "",
        "# SpreadsheetBench Skill",
        "",
        render_node_aware_core_workflow(),
        "",
        "## Reference Usage Protocol",
        "",
        "- Treat every referenced file as part of this skill package, not optional background.",
        "- Before writing `solution.py`, scan the task for all reference triggers listed below.",
        "- If multiple references match, read all applicable references and combine their checklists.",
        "- Carry each applicable reference checklist into the generated `solution.py` and post-save verification.",
        "- If an applicable reference conflicts with an improvised approach, prefer the reference unless the task explicitly contradicts it.",
        "",
        render_node_aware_mechanism_composition_protocol(
            selected_anchors=selected,
            available_reference_slugs=set(selected),
        ),
        "",
        "## Reference Trigger Index",
        "",
    ]
    for anchor in selected:
        if anchor not in ANCHOR_LIBRARY:
            continue
        item = ANCHOR_LIBRARY[anchor]
        lines.append(
            f"- Read references/{anchor}.md when {item['trigger']} Skip when the task explicitly makes this mechanism irrelevant."
        )
    lines.extend(
        [
            "",
            "## Common Pitfalls",
            "",
            *SEED_COMMON_PITFALLS,
            *WORKFLOW_COMMON_PITFALLS,
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _semantic_node_block_count(text: str) -> int:
    return sum(
        1
        for node in SEMANTIC_NODE_ORDER
        if re.search(rf"(?m)^###\s+{re.escape(node)}\s*$", text)
    )


def _split_node_blocks(rendered_protocol: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    matches = list(
        re.finditer(r"(?m)^###\s+([A-Za-z0-9_]+)\s*$", rendered_protocol)
    )
    for index, match in enumerate(matches):
        node = match.group(1)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(rendered_protocol)
        blocks[node] = rendered_protocol[match.start():end].strip()
    return blocks


def _ensure_node_aware_composition_protocol(
    initial_skill_dir: Path,
    selected_anchors: list[str],
) -> bool:
    """Upgrade a reused initial skill with missing semantic-node L2 blocks."""
    skill_path = initial_skill_dir / "SKILL.md"
    refs_dir = initial_skill_dir / "references"
    if not skill_path.exists():
        return False
    available = {
        path.stem
        for path in sorted(refs_dir.glob("*.md"))
    } if refs_dir.exists() else set()
    selected = selected_anchors or sorted(available)
    rendered = render_node_aware_mechanism_composition_protocol(
        selected_anchors=selected,
        available_reference_slugs=available,
    )
    if _semantic_node_block_count(rendered) < 1:
        return False
    text = skill_path.read_text(encoding="utf-8", errors="replace")
    if _semantic_node_block_count(text) >= 3:
        return False

    heading = "## Mechanism Composition Protocol"
    next_h2_re = re.compile(r"(?m)^##\s+(?!#)")
    start = text.find(heading)
    if start < 0:
        insert_at = text.find("## Reference Trigger Index")
        replacement = rendered.rstrip() + "\n\n"
        if insert_at < 0:
            upgraded = text.rstrip() + "\n\n" + replacement
        else:
            upgraded = (
                text[:insert_at].rstrip()
                + "\n\n"
                + replacement
                + text[insert_at:].lstrip()
            )
        if upgraded != text:
            skill_path.write_text(upgraded, encoding="utf-8")
            return True
        return False

    next_match = next_h2_re.search(text, start + len(heading))
    end = next_match.start() if next_match else len(text)
    section = text[start:end].rstrip()
    additions = [
        block
        for node, block in _split_node_blocks(rendered).items()
        if re.search(rf"(?m)^###\s+{re.escape(node)}\s*$", section) is None
    ]
    if not additions:
        return False
    upgraded_section = section + "\n\n" + "\n\n".join(additions) + "\n\n"
    upgraded = text[:start] + upgraded_section + text[end:].lstrip()
    if upgraded == text:
        return False
    skill_path.write_text(upgraded, encoding="utf-8")
    return True


def _ensure_node_aware_core_workflow(initial_skill_dir: Path) -> bool:
    """Upgrade a reused initial skill with the semantic-node Core Workflow."""
    skill_path = initial_skill_dir / "SKILL.md"
    if not skill_path.exists():
        return False
    text = skill_path.read_text(encoding="utf-8", errors="replace")
    if all(f"**{node}**" in text for node in SEMANTIC_NODE_ORDER):
        return False

    rendered = render_node_aware_core_workflow().rstrip() + "\n\n"
    heading = "## Core Workflow"
    next_h2_re = re.compile(r"(?m)^##\s+(?!#)")
    start = text.find(heading)
    if start < 0:
        insert_at = text.find("## Reference Usage Protocol")
        if insert_at < 0:
            h1_match = re.search(r"(?m)^#\s+.+$", text)
            if h1_match:
                insert_at = h1_match.end()
                upgraded = text[:insert_at].rstrip() + "\n\n" + rendered + text[insert_at:].lstrip()
            else:
                upgraded = rendered + text.lstrip()
        else:
            upgraded = text[:insert_at].rstrip() + "\n\n" + rendered + text[insert_at:].lstrip()
    else:
        next_match = next_h2_re.search(text, start + len(heading))
        end = next_match.start() if next_match else len(text)
        upgraded = text[:start] + rendered + text[end:].lstrip()
    if upgraded == text:
        return False
    skill_path.write_text(upgraded, encoding="utf-8")
    return True


def _ensure_seed_common_pitfalls(initial_skill_dir: Path) -> bool:
    """Preserve seed xlsx Common Pitfalls in reused bootstrap packages."""
    skill_path = initial_skill_dir / "SKILL.md"
    if not skill_path.exists():
        return False
    text = skill_path.read_text(encoding="utf-8", errors="replace")
    missing = [line for line in SEED_COMMON_PITFALLS if line not in text]
    if not missing:
        return False
    heading = "## Common Pitfalls"
    start = text.find(heading)
    if start < 0:
        addition = "\n\n".join([
            "## Common Pitfalls",
            "\n".join([*SEED_COMMON_PITFALLS, *WORKFLOW_COMMON_PITFALLS]),
        ])
        upgraded = text.rstrip() + "\n\n" + addition.rstrip() + "\n"
    else:
        section_start = start + len(heading)
        insertion = "\n\n" + "\n".join(missing)
        upgraded = text[:section_start] + insertion + text[section_start:]
    if upgraded == text:
        return False
    skill_path.write_text(upgraded, encoding="utf-8")
    return True


def _skill_yaml() -> str:
    return yaml.safe_dump(
        {
            "name": "xlsx",
            "description": "Solve spreadsheet editing tasks with workbook-grounded Python and closed-loop verification.",
        },
        sort_keys=False,
    )


def _external_meta_skill_rules(
    selected: list[str],
    knowledge_units: list[dict[str, Any]],
) -> str:
    units_by_anchor: dict[str, list[dict[str, Any]]] = {
        anchor: [unit for unit in knowledge_units if unit.get("anchor") == anchor]
        for anchor in selected
    }
    lines = [
        "## External Skill-Derived Task-Family Rules",
        "",
        "These rules are distilled from the run-local external high-quality skill corpus. They describe what a strong SpreadsheetBench skill should cover for this task family. They are meta-skill priors, not literal target-facing text; rewrite them into concise L2/L3 package content when evidence supports using them.",
        "",
        "### Recurring Skill Mechanisms",
        "",
        "High-quality external skills repeatedly encode these mechanisms as reusable SpreadsheetBench competence, not as single-task fixes:",
        "",
    ]
    for anchor in selected:
        item = ANCHOR_LIBRARY[anchor]
        count = len(units_by_anchor.get(anchor, []))
        lines.extend(
            [
                f"- `{anchor}` (source_units={count})",
                f"  - skill rule: {item['decision']}",
                f"  - when it matters: {item['trigger']}",
                f"  - closed-loop check: {item['verification']}",
                f"  - fallback habit: {item['fallback']}",
            ]
        )
    lines.extend(
        [
            "",
            "### Cross-Cutting SpreadsheetBench Skill Shape",
            "",
            "- Strong skills connect task reading, workbook-grounded discovery, code generation, save/reopen verification, and fallback repair into one closed loop.",
            "- L2 should stay short: global workflow, reference usage protocol, and trigger index. It should not carry long algorithms, source excerpts, code blocks, or task anecdotes.",
            "- L3 references should carry the detailed task-family mechanisms: trigger, decision rule, implementation sketch, runtime branch, verification/readback, fallback, and scope boundary.",
            "- Reference usage should be explicit enough that applicable references are treated as part of the skill, multiple matching references can be combined, and reference checklists appear in generated solution code.",
            "- The most valuable initial references are broad mechanisms that recur across workbook tasks, especially formula/literal output, target range hygiene, workbook discovery, matching/normalization, aggregation order, blank/zero semantics, openpyxl pitfalls, and formatting preservation.",
            "",
            "### Do Not Absorb From External Skills",
            "",
            "- Do not absorb source excerpts verbatim as durable skill rules.",
            "- Do not absorb answer-key material, exact-answer comparison traces, concrete cell coordinates, or one-off examples.",
            "- Do not turn a narrow external task trick into a broad L2 rule unless it is supported as a recurring task-family mechanism.",
            "- Do not create duplicate references for the same trigger, decision, verification, and fallback contract.",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _compose_initial_meta_skill(selected: list[str], supplement: str) -> str:
    return (
        INITIAL_META_SKILL_SPREADSHEETBENCH.rstrip()
        + "\n\n"
        + supplement.strip()
        + "\n\n## External Bootstrap Notes\n\n"
        + "- Initial package was built from downloaded high-quality SpreadsheetBench skills.\n"
        + "- Treat extracted source guidance as reference material only; later package edits still require current diagnosis/momentum support.\n"
        + "- Prefer canonical anchors already present in the initial package over creating duplicate mechanism references.\n"
        + f"- Bootstrapped anchors: {', '.join(selected)}.\n"
    )


def build_external_bootstrap(
    *,
    corpus_dir: Path,
    output_dir: Path,
    max_references: int = DEFAULT_MAX_REFERENCES,
    max_knowledge_anchors: int = DEFAULT_MAX_KNOWLEDGE_ANCHORS,
    max_units_per_anchor: int = DEFAULT_MAX_UNITS_PER_ANCHOR,
    force: bool = False,
    meta_synthesis_model: str | None = None,
    project_root: Path | None = None,
    cost_tracker: Any | None = None,
) -> BootstrapReport:
    report = BootstrapReport(corpus_dir=str(corpus_dir), output_dir=str(output_dir))
    initial_skill_dir = output_dir / "initial_skill" / "xlsx"
    report.initial_skill_dir = str(initial_skill_dir)
    report.initial_meta_skill_path = str(output_dir / "initial_meta_skill.md")
    report.health_report_path = str(output_dir / "package_health.json")
    report.knowledge_index_path = str(output_dir / "knowledge_index.json")
    report.canonical_units_path = str(output_dir / "canonical_units.json")
    report.anchor_context_dir = str(output_dir / "anchors")
    report.sources_manifest_path = str(output_dir / "sources_manifest.json")
    report.external_meta_supplement_path = str(output_dir / "external_meta_skill_supplement.md")
    report.external_meta_synthesis_report_path = str(output_dir / "external_meta_synthesis_report.json")

    if initial_skill_dir.joinpath("SKILL.md").exists() and not force:
        report.reused_existing = True
        report.source_files = len(_read_markdown_files(corpus_dir))
        report.selected_anchors = [
            path.stem for path in sorted((initial_skill_dir / "references").glob("*.md"))
        ] if (initial_skill_dir / "references").exists() else []
        report.selected_anchor_count = len(report.selected_anchors)
        if _ensure_node_aware_composition_protocol(
            initial_skill_dir,
            report.selected_anchors,
        ):
            report.issues.append("reused_initial_skill_node_composition_upgraded")
        if _ensure_node_aware_core_workflow(initial_skill_dir):
            report.issues.append("reused_initial_skill_node_core_workflow_upgraded")
        if _ensure_seed_common_pitfalls(initial_skill_dir):
            report.issues.append("reused_initial_skill_seed_common_pitfalls_restored")
        index_path = output_dir / "knowledge_index.json"
        if index_path.exists():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                report.knowledge_unit_count = len(index.get("units", []))
                report.canonical_unit_count = len(index.get("canonical_units", []))
                if index.get("canonical_units_path"):
                    report.canonical_units_path = str(index.get("canonical_units_path"))
            except json.JSONDecodeError:
                report.issues.append("knowledge_index.json is unreadable")
        synthesis_report_path = output_dir / "external_meta_synthesis_report.json"
        if synthesis_report_path.exists():
            try:
                synthesis_report = json.loads(synthesis_report_path.read_text(encoding="utf-8"))
                report.external_meta_synthesis_status = synthesis_report.get("status", "")
                report.external_meta_fallback_used = bool(synthesis_report.get("fallback_used", True))
                if synthesis_report.get("cost"):
                    report.external_meta_synthesis_cost = synthesis_report["cost"]
                if synthesis_report.get("output_path"):
                    report.external_meta_supplement_path = synthesis_report["output_path"]
            except json.JSONDecodeError:
                report.issues.append("external_meta_synthesis_report.json is unreadable")
        elif (output_dir / "external_meta_skill_fallback.md").exists():
            report.external_meta_supplement_path = str(output_dir / "external_meta_skill_fallback.md")
        return report

    files = _read_markdown_files(corpus_dir)
    report.source_files = len(files)
    if not files:
        report.issues.append("external skill corpus missing or empty")

    corpus_text = "\n\n".join(files.values())
    ranked = sorted(
        ANCHOR_LIBRARY,
        key=lambda anchor: (-_score_anchor(anchor, corpus_text), anchor),
    )
    knowledge_anchors = [anchor for anchor in CORE_INITIAL_ANCHORS if anchor in ANCHOR_LIBRARY]
    knowledge_anchors.extend(anchor for anchor in ranked if _score_anchor(anchor, corpus_text) > 0)
    knowledge_anchors = _dedupe_preserve_order(knowledge_anchors)[: max(1, max_knowledge_anchors)]
    if not knowledge_anchors:
        knowledge_anchors = [
            "formula-vs-literal-output",
            "target-range-hygiene",
            "workbook-grounded-discovery",
            "matching-normalization",
        ][: max(1, max_knowledge_anchors)]
    knowledge_anchors = _dedupe_preserve_order(knowledge_anchors)
    selected = _dedupe_preserve_order(
        [anchor for anchor in CORE_INITIAL_ANCHORS if anchor in knowledge_anchors]
        + knowledge_anchors
    )[:max_references]
    if not selected:
        selected = knowledge_anchors[:max_references]
    selected = _dedupe_preserve_order(selected)
    report.selected_anchors = selected

    if initial_skill_dir.exists():
        shutil.rmtree(initial_skill_dir)
    refs_dir = initial_skill_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)
    (initial_skill_dir / "skill.yaml").write_text(_skill_yaml(), encoding="utf-8")
    (initial_skill_dir / "SKILL.md").write_text(_skill_md(selected), encoding="utf-8")
    anchor_dir = output_dir / "anchors"
    if anchor_dir.exists():
        shutil.rmtree(anchor_dir)
    anchor_dir.mkdir(parents=True, exist_ok=True)
    knowledge_units: list[dict[str, Any]] = []
    units_by_anchor: dict[str, list[dict[str, Any]]] = {}
    for anchor in knowledge_anchors:
        units = _knowledge_units(anchor, files, max_items=max_units_per_anchor)
        units_by_anchor[anchor] = units
        knowledge_units.extend(units)
        (anchor_dir / f"{anchor}.md").write_text(_anchor_context_text(anchor, units), encoding="utf-8")
    for anchor in selected:
        (refs_dir / f"{anchor}.md").write_text(
            _reference_text(anchor, units_by_anchor.get(anchor, [])),
            encoding="utf-8",
        )
    canonical_units = _canonical_units(
        anchors=knowledge_anchors,
        knowledge_units=knowledge_units,
        max_units_per_anchor=7,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    context_lines = [
        "# External Skill Knowledge Context",
        "",
        "External knowledge is reference material only. It cannot justify a package patch unless current diagnosis and momentum support the same mechanism anchor.",
        "",
        "## Bootstrapped Anchors",
        "",
    ]
    for anchor in selected:
        item = ANCHOR_LIBRARY[anchor]
        anchor_path = output_dir / "anchors" / f"{anchor}.md"
        context_lines.append(f"- **{anchor}**: {item['decision']}")
        context_lines.append(f"  - run-local context: `{anchor_path}`")
    context_lines.append("")
    context_lines.append("## Knowledge Anchors")
    for anchor in knowledge_anchors:
        if anchor not in selected:
            anchor_path = output_dir / "anchors" / f"{anchor}.md"
            context_lines.append(f"- **{anchor}**: `{anchor_path}`")
    context_lines.append("")
    context_lines.append("## Index Files")
    context_lines.append(f"- knowledge index: `{output_dir / 'knowledge_index.json'}`")
    context_lines.append(f"- canonical distilled units: `{output_dir / 'canonical_units.json'}`")
    context_lines.append(f"- source manifest: `{output_dir / 'sources_manifest.json'}`")
    context_lines.append("")
    context_lines.append("Do not try to read source files from this directory. Original corpus paths are recorded in the source manifest; patcher should use selected run-local anchor contexts generated by the retriever.")
    (output_dir / "external_knowledge_context.md").write_text(
        "\n".join(context_lines).rstrip() + "\n",
        encoding="utf-8",
    )

    knowledge_index = {
        "corpus_dir": str(corpus_dir),
        "anchor_context_dir": str(anchor_dir),
        "canonical_units_path": str(output_dir / "canonical_units.json"),
        "anchors": {
            anchor: {
                **ANCHOR_LIBRARY[anchor],
                "context_path": str(anchor_dir / f"{anchor}.md"),
                "unit_ids": [unit["unit_id"] for unit in knowledge_units if unit["anchor"] == anchor],
                "canonical_unit_ids": [
                    unit["unit_id"] for unit in canonical_units if unit["anchor"] == anchor
                ],
            }
            for anchor in knowledge_anchors
        },
        "units": knowledge_units,
        "canonical_units": canonical_units,
    }
    (output_dir / "knowledge_index.json").write_text(
        json.dumps(knowledge_index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "canonical_units.json").write_text(
        json.dumps(
            {
                "corpus_dir": str(corpus_dir),
                "max_canonical_units_per_anchor": 7,
                "anchors": {
                    anchor: {
                        "canonical_unit_ids": [
                            unit["unit_id"] for unit in canonical_units if unit["anchor"] == anchor
                        ],
                        "source_unit_ids": [
                            unit["unit_id"] for unit in knowledge_units if unit["anchor"] == anchor
                        ],
                    }
                    for anchor in knowledge_anchors
                },
                "canonical_units": canonical_units,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (output_dir / "sources_manifest.json").write_text(
        json.dumps(
            {
                "corpus_dir": str(corpus_dir),
                "sources": _source_manifest(corpus_dir, files),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    deterministic_supplement = _external_meta_skill_rules(selected, knowledge_units)
    deterministic_supplement_path = output_dir / "external_meta_skill_fallback.md"
    deterministic_supplement_path.write_text(deterministic_supplement, encoding="utf-8")
    supplement = deterministic_supplement
    active_supplement_path = deterministic_supplement_path
    synthesis_report_path = output_dir / "external_meta_synthesis_report.json"
    if meta_synthesis_model:
        try:
            synthesis_report = run_external_meta_synthesis_sync(
                knowledge_index_path=output_dir / "knowledge_index.json",
                anchor_context_dir=anchor_dir,
                deterministic_supplement_path=deterministic_supplement_path,
                output_path=output_dir / "external_meta_skill_supplement.md",
                report_path=synthesis_report_path,
                model=meta_synthesis_model,
                project_root=(project_root or Path(".")).resolve(),
                cost_tracker=cost_tracker,
            )
        except Exception as exc:  # noqa: BLE001
            synthesis_report = write_synthesis_report(
                synthesis_report_path,
                enabled=True,
                status="error",
                model=meta_synthesis_model,
                fallback_used=True,
                output_path=deterministic_supplement_path,
                error=str(exc),
            )
        if synthesis_report_path.exists():
            try:
                persisted_synthesis_report = json.loads(
                    synthesis_report_path.read_text(encoding="utf-8")
                )
                if isinstance(persisted_synthesis_report, dict):
                    synthesis_report = {
                        **persisted_synthesis_report,
                        **synthesis_report,
                    }
            except json.JSONDecodeError:
                pass
        if synthesis_report.get("cost"):
            report.external_meta_synthesis_cost = synthesis_report["cost"]
        synthesis_report_path.write_text(
            json.dumps(synthesis_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        report.external_meta_synthesis_status = synthesis_report.get("status", "")
        report.external_meta_fallback_used = bool(synthesis_report.get("fallback_used", True))
        if not report.external_meta_fallback_used and (output_dir / "external_meta_skill_supplement.md").exists():
            active_supplement_path = output_dir / "external_meta_skill_supplement.md"
            supplement = active_supplement_path.read_text(encoding="utf-8")
    else:
        synthesis_report = write_synthesis_report(
            synthesis_report_path,
            enabled=False,
            status="disabled",
            fallback_used=True,
            output_path=deterministic_supplement_path,
        )
        report.external_meta_synthesis_status = synthesis_report.get("status", "")
        report.external_meta_fallback_used = True
    report.external_meta_supplement_path = str(active_supplement_path)

    (output_dir / "initial_meta_skill.md").write_text(
        _compose_initial_meta_skill(selected, supplement),
        encoding="utf-8",
    )

    report.selected_anchor_count = len(selected)
    report.knowledge_unit_count = len(knowledge_units)
    report.canonical_unit_count = len(canonical_units)
    write_package_health_report(initial_skill_dir, output_dir / "package_health.json")
    (output_dir / "bootstrap_report.json").write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a run-local initial skill package from external spreadsheet skills.")
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-references", type=int, default=DEFAULT_MAX_REFERENCES)
    parser.add_argument("--max-knowledge-anchors", type=int, default=DEFAULT_MAX_KNOWLEDGE_ANCHORS)
    parser.add_argument("--max-units-per-anchor", type=int, default=DEFAULT_MAX_UNITS_PER_ANCHOR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--meta-skill-model", default=None)
    parser.add_argument("--no-llm-meta-extractor", action="store_true")
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    report = build_external_bootstrap(
        corpus_dir=Path(args.corpus_dir),
        output_dir=Path(args.output_dir),
        max_references=args.max_references,
        max_knowledge_anchors=args.max_knowledge_anchors,
        max_units_per_anchor=args.max_units_per_anchor,
        force=args.force,
        meta_synthesis_model=None if args.no_llm_meta_extractor else args.meta_skill_model,
        project_root=Path(args.project_root),
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

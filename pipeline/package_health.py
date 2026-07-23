"""Skill package health checks for the SkillGradOpt training loop.

SkillGradOpt stores skills as a directory:

    <skills_dir>/xlsx/SKILL.md
    <skills_dir>/xlsx/references/*.md

This module checks the target-facing package shape.  The checks are intentionally
optimizer-side: they produce reports for diagnoser/momentum/patcher and can
block obviously broken patches, but they do not change spreadsheet grading.
"""

from __future__ import annotations

import ast
import builtins
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


REFERENCE_RE = re.compile(r"references/[A-Za-z0-9_.\-/]+\.md")
REFERENCE_USAGE_HEADING_RE = re.compile(
    r"^##\s+Reference\s+Usage\s+Protocol\s*$",
    re.IGNORECASE | re.MULTILINE,
)
FRONTMATTER_RE = re.compile(r"^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n([\s\S]*))?")
CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n.*?```", re.DOTALL | re.IGNORECASE)
CODE_BLOCK_CAPTURE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
CODE_BLOCK_FULL_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

L2_DEBUG_PROBE_RE = re.compile(
    r"(\bprint\s*\(|\b(?:logging|logger)\.|breakpoint\s*\(|pdb\.|"
    r"\bws\.max_(?:row|column)\b|"
    r"\b(?:print|dump|debug|log|inspect)\b.{0,80}\bsample\s+rows?\b|"
    r"\bsample\s+rows?\b.{0,80}\b(?:print|dump|debug|log|inspect)\b)",
    re.IGNORECASE | re.DOTALL,
)
L2_RUNTIME_API_PITFALL_RE = re.compile(
    r"(\.value\s+(?:on|from)\s+(?:a\s+)?tuple|"
    r"tuple\s+(?:has\s+no\s+attribute|object\s+has\s+no\s+attribute)\s+['\"]?value|"
    r"iter_rows[^\n]{0,80}\btuple\b|"
    r"\btuple\b[^\n]{0,80}iter_rows)",
    re.IGNORECASE,
)
L2_COORDINATE_RE = re.compile(
    r"(\b(?![HL][1-3]\b)\$?[A-Z]{1,3}\$?\d+\b|"
    r"\b\$?[A-Z]{1,3}\$?\d+\s*:\s*\$?[A-Z]{1,3}\$?\d+\b|"
    r"\b[A-Z]{1,3}\s*:\s*[A-Z]{1,3}\b|"
    r"\bcolumns?\s+[A-Z](?:\s*(?:-|to|through|:)\s*[A-Z])?\b|"
    r"\brows?\s+\d+(?:\s*(?:-|to|through|:)\s*\d+)?\b)",
    re.IGNORECASE,
)
L2_EXPECTED_ACTUAL_RE = re.compile(
    r"(\bexpected\s*=|\bgot\s*=|\bactual\s*=|\bgold(?:en)?\s+(?:answer|value|workbook)|"
    r"\bexpected\s+(?:answer|value|cell|workbook)|"
    r"\bexpected-vs-actual\b|\bexpected\s+vs\.?\s+actual\b)",
    re.IGNORECASE,
)
L2_FORMULA_LITERAL_RE = re.compile(
    r"((?:['\"`]\s*)?=\s*(?:SUM|AVERAGE|COUNT|COUNTA|COUNTIF|SUMIF|IF|IFS|"
    r"VLOOKUP|HLOOKUP|XLOOKUP|INDEX|MATCH|ROUND|MAX|MIN|LEFT|RIGHT|MID|"
    r"CONCAT|TEXT)\s*\()",
    re.IGNORECASE,
)
L2_OPTIMIZER_MEMORY_RE = re.compile(
    r"(\bMomentum\s+Repair\s+Guard\b|\bremedy_log\b|\bappeared_in\b|"
    r"\blatest_executor_action\b|\bpattern\s+id\b|\bpattern_id\b|"
    r"\bstep_\d{3,5}\b|\biter_\d+\b|"
    r"\bcandidate\s+(?:score|hard|delta|index|strategy)\b|"
    r"\bselection\s+(?:score|hard|delta|set)\b|"
    r"\boptimizer[-\s]?side\b|\bdiagnosis\s+label\b|"
    r"\bdiagnoser(?:_timeout)?\b|\bdiagnosis\s+time\s+budget\b|"
    r"\bpatcher\b|\bmeta[-\s]?skill\b|\bevolutionary\s+search\b|"
    r"\bsurvivor\b|\banchor\s+outcome\b|\bstream_guard\b)",
    re.IGNORECASE,
)
PACKAGE_OPTIMIZER_MEMORY_RE = re.compile(
    r"(\bdiagnoser(?:_timeout)?\b|\bdiagnosis\s+time\s+budget\b|"
    r"\bpatcher\b|\bmomentum\b|\bmeta[-\s]?skill\b|"
    r"\bevolutionary\s+search\b|\bsurvivor\b|\banchor\s+outcome\b|"
    r"\bremedy_log\b|\bpattern_id\b|\bstream_guard\b|"
    r"\bexecutor_stream_item_limit\b|\boptimizer[-\s]?side\b)",
    re.IGNORECASE,
)
L3_EXTERNAL_SOURCE_EXCERPT_RE = re.compile(
    r"(^##\s+Extracted\s+Source\s+Guidance\s*$|"
    r"\(source:\s*[^)]+\)|"
    r"^\s*-\s*source:\s*`?[^`\n]+`?|"
    r"\bsource_excerpt\b|"
    r"\bsource_units\s*=)",
    re.IGNORECASE | re.MULTILINE,
)
TARGET_REDACTION_ARTIFACT_RE = re.compile(
    r"(\[redacted\]|\bredacted\s+(?:value|cell|cells|row|rows|column|columns|answer|data|structure)\b)",
    re.IGNORECASE,
)
L3_EXPECTED_GOT_DIAGNOSIS_RE = re.compile(
    r"(\bexpected\s*(?:=|:)|\bgot\s*(?:=|:)|\bactual\s*(?:=|:)|"
    r"\bgold(?:en)?\s+(?:answer|value|workbook)|"
    r"\bexpected\s+(?:answer|value|values|result|results|output|outputs|count|counts|cell|cells)\b|"
    r"\bactual\s+(?:answer|value|values|result|results|output|outputs|count|counts|cell|cells)\b|"
    r"\bgot\s+(?:answer|value|values|result|results|output|outputs|count|counts|cell|cells)\b|"
    r"\bhalf\s+(?:of\s+)?the\s+expected\b|"
    r"\bevery\s+other\s+(?:pair|row|column|cell)\b|"
    r"\bknown\s+expected\b|"
    r"\banswer\s+key\b)",
    re.IGNORECASE,
)
L3_TASK_SPECIFIC_EXAMPLE_RE = re.compile(
    r"(#\s*Example\s+usage\b|"
    r"\bexample\s+(?:data|input|values?)\s*=|"
    r"\bdata\s*=\s*\[\s*[-+]?\d+(?:\.\d+)?"
    r"(?:\s*,\s*[-+]?\d+(?:\.\d+)?){2,}\s*\]|"
    r"\breturns?\s+[-+]?\d+(?:\.\d+)?\b|"
    r"\bresult\s*=\s*[-+]?\d+(?:\.\d+)?\b|"
    r"\bthreshold\s*=\s*[-+]?\d+(?:\.\d+)?\b)",
    re.IGNORECASE,
)
L3_DEBUG_PROBE_RE = re.compile(
    r"(\badd\s+print\s+statements?\b|"
    r"\bprint\s+intermediate\b|"
    r"\bprint\s+.*(?:current|paired|comparison|debug|trace)\b|"
    r"\bdebug\s+print\b|"
    r"\btrace\s+execution\s+manually\b)",
    re.IGNORECASE | re.DOTALL,
)
L3_ITER_ROWS_CELL_CONFUSION_RE = re.compile(
    r"for\s+cell\s+in\s+[^:\n]*\.iter_rows\s*\([^:\n]*\)\s*:"
    r"(?:(?!```|^\s*for\s+).){0,500}\bcell\s*\[\s*\d+\s*\]",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
L3_PLACEHOLDER_CODE_RE = re.compile(
    r"(^\s*(?:pass|\.{3})\s*(?:#.*)?$|"
    r"\bTODO\b|"
    r"\bNotImplementedError\b|"
    r"\bpseudo[-\s]?code\b)",
    re.IGNORECASE | re.MULTILINE,
)
L3_APPEND_STYLE_MERGE_RE = re.compile(
    r"(^##\s+Additional\s+compatible\s+verification\s+branch\s*$|"
    r"^#\s+.+$\n(?:[\s\S]*?)^#\s+.+$)",
    re.IGNORECASE | re.MULTILINE,
)

SAFE_CODE_GLOBALS = set(dir(builtins)) | {
    "copy",
    "deepcopy",
    "datetime",
    "defaultdict",
    "Counter",
    "Decimal",
    "math",
    "np",
    "openpyxl",
    "pd",
    "Path",
    "re",
    "Workbook",
    "Worksheet",
    "Font",
    "PatternFill",
    "Border",
    "Side",
    "Alignment",
    "get_column_letter",
}

SAFE_IMPORT_REPAIRS: dict[str, str] = {
    "load_workbook": "from openpyxl import load_workbook",
    "Workbook": "from openpyxl import Workbook",
    "get_column_letter": "from openpyxl.utils import get_column_letter",
    "column_index_from_string": "from openpyxl.utils import column_index_from_string",
    "copy": "from copy import copy",
    "deepcopy": "from copy import deepcopy",
    "datetime": "from datetime import datetime",
    "timedelta": "from datetime import timedelta",
    "defaultdict": "from collections import defaultdict",
    "Counter": "from collections import Counter",
    "Decimal": "from decimal import Decimal",
}

MECHANISM_KEYWORDS: dict[str, set[str]] = {
    "formula_literal_output": {
        "formula",
        "literal",
        "concrete",
        "computed",
        "recalc",
        "data_only",
        "readback",
    },
    "target_range_hygiene": {"target", "range", "answer", "position", "bounds"},
    "workbook_discovery": {"header", "headers", "table", "sheet", "layout"},
    "matching_normalization": {"match", "lookup", "key", "normalize", "normalization"},
    "aggregation_order": {"aggregate", "group", "rank", "sort", "order", "count", "sum"},
    "blank_zero_placeholder": {"blank", "zero", "placeholder", "missing", "empty"},
    "openpyxl_api": {"openpyxl", "iter_rows", "tuple", "merged", "worksheet", "api"},
    "formatting_preservation": {"format", "style", "font", "fill", "border", "color"},
    "structural_edit": {"delete", "insert", "shift", "remove", "row", "column"},
}


@dataclass
class SkillPackageSnapshot:
    skill_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)
    skill_md: str = ""
    references: dict[str, str] = field(default_factory=dict)
    frontmatter_error: str = ""


def _issue(
    type_: str,
    *,
    severity: str = "fatal",
    message: str = "",
    **extra: Any,
) -> dict[str, Any]:
    item: dict[str, Any] = {"type": type_, "severity": severity, "message": message}
    item.update({k: v for k, v in extra.items() if v is not None})
    return item


def _regex_examples(pattern: re.Pattern[str], text: str, *, max_items: int = 3) -> list[str]:
    examples: list[str] = []
    for match in pattern.finditer(text or ""):
        snippet = " ".join(str(match.group(0)).split())
        if snippet and snippet not in examples:
            examples.append(snippet[:140])
        if len(examples) >= max_items:
            break
    return examples


def _iter_code_blocks(text: str) -> list[str]:
    return [match.group(1).strip() for match in CODE_BLOCK_CAPTURE_RE.finditer(text or "")]


def _strip_code_blocks(text: str) -> str:
    return CODE_BLOCK_CAPTURE_RE.sub("", text or "")


def _names_from_target(target: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for item in target.elts:
            names.update(_names_from_target(item))
    elif isinstance(target, ast.Starred):
        names.update(_names_from_target(target.value))
    return names


def _code_static_issues(code: str) -> list[dict[str, Any]]:
    """Return lightweight static issues for target-facing L3 code blocks."""
    if not code.strip():
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [
            {
                "type": "l3_code_syntax_error",
                "detail": f"{exc.msg} at line {exc.lineno}",
            }
        ]

    defined: set[str] = set()
    loaded: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                defined.add((alias.asname or alias.name.split(".")[0]).strip())
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                defined.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                loaded.add(node.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            defined.update(_names_from_target(node.target))
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars is not None:
                    defined.update(_names_from_target(item.optional_vars))

    unresolved = sorted(name for name in loaded - defined - SAFE_CODE_GLOBALS if not name.startswith("_"))
    if unresolved:
        return [
            {
                "type": "l3_code_unresolved_symbol",
                "detail": ", ".join(unresolved[:8]),
            }
        ]
    return []


def load_skill_package(skill_dir: str | Path) -> SkillPackageSnapshot:
    """Load a SkillGrad skill directory without mutating it."""
    root = Path(skill_dir)
    skill_md_path = root / "SKILL.md"
    text = skill_md_path.read_text(encoding="utf-8") if skill_md_path.exists() else ""
    metadata: dict[str, Any] = {}
    body = text
    frontmatter_error = ""
    match = FRONTMATTER_RE.match(text)
    if match:
        try:
            parsed = yaml.safe_load(match.group(1)) or {}
            if isinstance(parsed, dict):
                metadata = parsed
            else:
                frontmatter_error = "frontmatter is not a mapping"
        except Exception as exc:  # noqa: BLE001
            frontmatter_error = str(exc)
        body = (match.group(2) or "").strip()
    elif text:
        frontmatter_error = "missing YAML frontmatter"

    refs: dict[str, str] = {}
    refs_dir = root / "references"
    if refs_dir.is_dir():
        for ref in sorted(refs_dir.glob("*.md")):
            refs[f"references/{ref.name}"] = ref.read_text(
                encoding="utf-8", errors="replace",
            )

    return SkillPackageSnapshot(
        skill_dir=root,
        metadata=metadata,
        skill_md=body,
        references=refs,
        frontmatter_error=frontmatter_error,
    )


def _has_reference_usage_protocol(skill_md: str) -> bool:
    lower = str(skill_md or "").lower()
    if not REFERENCE_USAGE_HEADING_RE.search(skill_md or ""):
        return False
    required = (
        ("part of this skill", "part of the skill", "part of the package", "not optional"),
        ("before coding", "before writing", "before implementing", "before solution.py"),
        ("all applicable", "multiple reference", "multiple references", "matching references"),
        ("checklist", "solution.py", "verification"),
        ("conflict", "override", "prefer the reference", "prefer references"),
    )
    return all(any(phrase in lower for phrase in group) for group in required)


def _has_trigger(text: str) -> bool:
    prose = CODE_BLOCK_RE.sub("", text or "")
    lower = prose.lower()
    return any(
        marker in lower
        for marker in ("when to use", "trigger", "applies when", "read this", "use this", "when ", "\nif ", " if ")
    )


def _has_verification(text: str) -> bool:
    lower = (text or "").lower()
    return any(word in lower for word in ("verify", "verification", "check", "assert", "reopen", "read back"))


def _has_fallback(text: str) -> bool:
    lower = (text or "").lower()
    return any(
        word in lower
        for word in ("fallback", "if verification fails", "on mismatch", "otherwise", "retry", "corrective")
    )


def _has_runtime_branch(text: str) -> bool:
    lower = (text or "").lower()
    return any(marker in lower for marker in ("\nif ", "\nelif ", "\nelse", " if ", " otherwise ", " branch", "case "))


def _reference_tokens(path: str, text: str) -> set[str]:
    title_lines = []
    for match in re.finditer(r"^#{1,3}\s+(.+?)\s*$", text or "", re.MULTILINE):
        title_lines.append(match.group(1))
        if len(title_lines) >= 3:
            break
    # Duplicate-reference detection should be conservative.  Use filenames and
    # headings only; full body text often mentions neighboring mechanisms in
    # verification/fallback examples and creates false positives.
    raw = (os.path.splitext(os.path.basename(path))[0] + "\n" + "\n".join(title_lines)).lower()
    raw = raw.replace("-", " ").replace("_", " ")
    tokens = set(re.findall(r"[a-z][a-z0-9]+", raw))
    categories = set()
    for name, words in MECHANISM_KEYWORDS.items():
        hits = sum(1 for word in words if word in tokens or word in raw)
        if hits >= 2:
            categories.add(name)
    return categories


def _duplicate_reference_issues(references: dict[str, str]) -> list[dict[str, Any]]:
    rows = [(path, _reference_tokens(path, text)) for path, text in sorted(references.items())]
    issues: list[dict[str, Any]] = []
    for idx, (left_path, left_tokens) in enumerate(rows):
        if not left_tokens:
            continue
        for right_path, right_tokens in rows[idx + 1:]:
            shared = sorted(left_tokens & right_tokens)
            if shared:
                issues.append(
                    _issue(
                        "duplicate_mechanism_reference",
                        severity="warning",
                        message="Two L3 references appear to cover the same mechanism; merge or rewrite instead of expanding.",
                        paths=[left_path, right_path],
                        mechanisms=shared,
                    )
                )
    return issues


def package_health_issues(skill_dir: str | Path | SkillPackageSnapshot) -> list[dict[str, Any]]:
    """Return target-facing package health issues."""
    package = skill_dir if isinstance(skill_dir, SkillPackageSnapshot) else load_skill_package(skill_dir)
    issues: list[dict[str, Any]] = []
    skill_md = package.skill_md or ""

    if package.skill_dir.exists():
        allowed_root_files = {"SKILL.md", "skill.yaml"}
        for child in sorted(package.skill_dir.iterdir()):
            if child.is_file() and child.name not in allowed_root_files:
                if child.suffix.lower() == ".md" or child.name.startswith("."):
                    issues.append(
                        _issue(
                            "target_facing_optimizer_artifact_file",
                            message="Skill package root must not contain optimizer audit or sidecar markdown files.",
                            path=child.name,
                        )
                    )

    if package.frontmatter_error:
        issues.append(
            _issue(
                "invalid_frontmatter",
                message="SKILL.md must have valid YAML frontmatter for skill selection.",
                detail=package.frontmatter_error,
            )
        )

    l1_yaml_path = package.skill_dir / "skill.yaml"
    l1_metadata: dict[str, Any] = {}
    if l1_yaml_path.exists():
        try:
            parsed = yaml.safe_load(l1_yaml_path.read_text(encoding="utf-8")) or {}
            if isinstance(parsed, dict):
                l1_metadata = parsed
            else:
                issues.append(
                    _issue(
                        "invalid_skill_yaml",
                        message="skill.yaml must be a metadata mapping.",
                    )
                )
        except Exception as exc:  # noqa: BLE001
            issues.append(
                _issue(
                    "invalid_skill_yaml",
                    message="skill.yaml must parse as YAML metadata.",
                    detail=str(exc),
                )
            )
    else:
        issues.append(
            _issue(
                "missing_skill_yaml",
                severity="warning",
                message="Package lacks L1 skill.yaml metadata; SKILL.md frontmatter is kept for executor compatibility.",
            )
        )

    metadata_for_l1_checks = l1_metadata or package.metadata
    description = str(metadata_for_l1_checks.get("description", "") or "")
    if len(description.split()) > 50:
        issues.append(
            _issue(
                "l1_description_too_long",
                message="L1 description should be a single concise selection sentence.",
                words=len(description.split()),
            )
        )
    rule_like = re.compile(r"(```|\b(always|never|must|should|when|if|verify|fallback|openpyxl|python)\b)", re.I)
    for key, value in metadata_for_l1_checks.items():
        if key not in {"name", "description"} and rule_like.search(str(value)):
            issues.append(
                _issue(
                    "l1_rule_like_content",
                    message="L1 metadata must not contain task-solving rules or code.",
                    key=str(key),
                )
            )

    if package.references and not _has_reference_usage_protocol(skill_md):
        issues.append(
            _issue(
                "missing_reference_usage_protocol",
                message="SKILL.md references L3 files but lacks a complete Reference Usage Protocol.",
            )
        )

    l2_checks = [
        ("l2_debug_probe_code", L2_DEBUG_PROBE_RE, "L2 contains debug/probe code or forced printing."),
        ("l2_runtime_api_pitfall_detail", L2_RUNTIME_API_PITFALL_RE, "L2 contains concrete API pitfall detail that belongs in L3."),
        ("l2_task_specific_coordinates", L2_COORDINATE_RE, "L2 contains task-specific cell, range, row, or column literals."),
        ("l2_expected_actual_leakage", L2_EXPECTED_ACTUAL_RE, "L2 contains expected/got/gold-answer style leakage."),
        ("l2_formula_literal_detail", L2_FORMULA_LITERAL_RE, "L2 contains concrete formula literals that belong in L3."),
        ("l2_optimizer_memory_leakage", L2_OPTIMIZER_MEMORY_RE, "Optimizer-side memory leaked into target-facing L2."),
    ]
    for type_, pattern, message in l2_checks:
        examples = _regex_examples(pattern, skill_md)
        if examples:
            issues.append(_issue(type_, message=message, examples=examples))

    package_leak_examples = _regex_examples(PACKAGE_OPTIMIZER_MEMORY_RE, skill_md)
    if package_leak_examples:
        issues.append(
            _issue(
                "target_facing_optimizer_memory_leakage",
                message="Target-facing SKILL.md contains optimizer, diagnoser, momentum, or evolution-system memory.",
                path="SKILL.md",
                examples=package_leak_examples,
            )
        )
    redaction_examples = _regex_examples(TARGET_REDACTION_ARTIFACT_RE, skill_md)
    if redaction_examples:
        issues.append(
            _issue(
                "target_redaction_artifact_leakage",
                message="Target-facing SKILL.md must not contain sanitizer/redaction placeholders.",
                path="SKILL.md",
                examples=redaction_examples,
            )
        )

    pointer_occurrences = REFERENCE_RE.findall(skill_md)
    pointer_counts: dict[str, int] = {}
    for path in pointer_occurrences:
        pointer_counts[path] = pointer_counts.get(path, 0) + 1
    for path, count in sorted(pointer_counts.items()):
        if count > 1:
            issues.append(
                _issue(
                    "duplicate_l2_reference_pointer",
                    severity="warning",
                    message="SKILL.md points to the same L3 reference more than once; keep one concise trigger pointer.",
                    path=path,
                    count=count,
                )
            )

    pointers = sorted(set(pointer_occurrences))
    for path in sorted(package.references):
        if path not in pointers:
            issues.append(
                _issue(
                    "orphan_reference",
                    message="L3 reference exists without an L2 pointer in SKILL.md.",
                    path=path,
                )
            )
    for path in pointers:
        if path not in package.references:
            issues.append(
                _issue(
                    "broken_reference_pointer",
                    message="SKILL.md points to a missing L3 reference.",
                    path=path,
                )
            )

    for path, text in sorted(package.references.items()):
        redaction_examples = _regex_examples(TARGET_REDACTION_ARTIFACT_RE, text)
        if redaction_examples:
            issues.append(
                _issue(
                    "target_redaction_artifact_leakage",
                    message="Target-facing references must not contain sanitizer/redaction placeholders.",
                    path=path,
                    examples=redaction_examples,
                )
            )

        source_examples = _regex_examples(L3_EXTERNAL_SOURCE_EXCERPT_RE, text)
        if source_examples:
            issues.append(
                _issue(
                    "l3_external_source_excerpt_leakage",
                    message="L3 references must not contain external source excerpts, citations, or extractor bookkeeping.",
                    path=path,
                    examples=source_examples,
                )
            )

        diagnosis_examples = _regex_examples(L3_EXPECTED_GOT_DIAGNOSIS_RE, text)
        if diagnosis_examples:
            issues.append(
                _issue(
                    "l3_expected_actual_diagnosis_leakage",
                    message="L3 references must not contain expected/got/gold-answer or diagnosis-outcome wording.",
                    path=path,
                    examples=diagnosis_examples,
                )
            )

        task_example_examples = _regex_examples(L3_TASK_SPECIFIC_EXAMPLE_RE, text)
        if task_example_examples:
            issues.append(
                _issue(
                    "l3_task_specific_example_literal",
                    message="L3 references must not include single-task numeric examples, default thresholds, or example answers.",
                    path=path,
                    examples=task_example_examples,
                )
            )

        debug_examples = _regex_examples(L3_DEBUG_PROBE_RE, text)
        if debug_examples:
            issues.append(
                _issue(
                    "l3_debug_probe_instruction",
                    message="L3 references must use verification/readback checks instead of target-facing print/debug recipes.",
                    path=path,
                    examples=debug_examples,
                )
            )

        row_cell_examples = _regex_examples(L3_ITER_ROWS_CELL_CONFUSION_RE, text)
        if row_cell_examples:
            issues.append(
                _issue(
                    "l3_openpyxl_iter_rows_cell_confusion",
                    message="L3 runnable code appears to treat iter_rows row tuples as individual cells.",
                    path=path,
                    examples=row_cell_examples,
                )
            )

        for idx, code in enumerate(_iter_code_blocks(text), start=1):
            placeholder_examples = _regex_examples(L3_PLACEHOLDER_CODE_RE, code)
            if placeholder_examples:
                issues.append(
                    _issue(
                        "l3_placeholder_code",
                        message="L3 runnable code must not be placeholder-only pseudo-code.",
                        path=path,
                        code_block=idx,
                        examples=placeholder_examples,
                    )
                )
            for code_issue in _code_static_issues(code):
                issues.append(
                    _issue(
                        code_issue["type"],
                        message="L3 runnable code must be syntactically valid and avoid undefined symbols.",
                        path=path,
                        code_block=idx,
                        detail=code_issue.get("detail", ""),
                    )
                )

        ref_leak_examples = _regex_examples(PACKAGE_OPTIMIZER_MEMORY_RE, text)
        if ref_leak_examples:
            issues.append(
                _issue(
                    "reference_optimizer_memory_leakage",
                    message="L3 reference contains optimizer, diagnoser, momentum, or evolution-system memory.",
                    path=path,
                    examples=ref_leak_examples,
                )
            )
        append_merge_examples = _regex_examples(L3_APPEND_STYLE_MERGE_RE, _strip_code_blocks(text))
        if append_merge_examples:
            issues.append(
                _issue(
                    "l3_append_style_merge_artifact",
                    message="L3 references must be rewritten into one canonical chapter, not appended as duplicated H1/additional branches.",
                    path=path,
                    examples=append_merge_examples,
                )
            )
        missing = []
        if not _has_trigger(text):
            missing.append("trigger")
        if not CODE_BLOCK_RE.search(text):
            missing.append("runnable_code_block")
        if not _has_runtime_branch(text):
            missing.append("runtime_branch")
        if not _has_verification(text):
            missing.append("verification")
        if not _has_fallback(text):
            missing.append("fallback")
        if missing:
            issues.append(
                _issue(
                    "l3_incomplete_contract",
                    message="Every L3 reference needs trigger, runnable code, runtime branch, verification, and fallback.",
                    path=path,
                    missing=missing,
                )
            )

    issues.extend(_duplicate_reference_issues(package.references))
    return issues


def has_fatal_health_issues(issues: list[dict[str, Any]]) -> bool:
    return any(item.get("severity", "fatal") == "fatal" for item in issues)


def format_package_health_report(skill_dir: str | Path) -> str:
    package = load_skill_package(skill_dir)
    issues = package_health_issues(package)
    fatal = [item for item in issues if item.get("severity", "fatal") == "fatal"]
    warning = [item for item in issues if item.get("severity") == "warning"]
    lines = [
        "# Package Health Report",
        "",
        f"- Skill dir: `{package.skill_dir}`",
        f"- References: {len(package.references)}",
        f"- Fatal issues: {len(fatal)}",
        f"- Warnings: {len(warning)}",
        "",
    ]
    if not issues:
        lines.append("No package health issues detected.")
    else:
        lines.append("## Issues")
        for item in issues:
            lines.append(
                f"- **{item.get('type')}** ({item.get('severity', 'fatal')}): "
                f"{item.get('message', '')}"
            )
            details = {k: v for k, v in item.items() if k not in {"type", "severity", "message"}}
            if details:
                lines.append(f"  `{json.dumps(details, ensure_ascii=False, sort_keys=True)}`")
    return "\n".join(lines).rstrip() + "\n"


def _reference_label(path: str) -> str:
    name = Path(path).name
    stem = name[:-3] if name.endswith(".md") else name
    return f"the {stem} reference"


def _reference_pointer_priority(line: str, section: str) -> tuple[int, int]:
    stripped = line.strip()
    section_key = section.lower()
    is_table_row = stripped.startswith("|") and stripped.endswith("|")
    if section_key in {"mandatory reference gates", "reference trigger index"}:
        return (0 if is_table_row else 1, len(stripped))
    if stripped.startswith("-") and stripped.lower().startswith("- read references/"):
        return (2, len(stripped))
    if "read references/" in stripped.lower():
        return (3, len(stripped))
    if section_key == "core workflow":
        return (4, len(stripped))
    if section_key == "common pitfalls":
        return (5, len(stripped))
    return (6, len(stripped))


def _normalize_reference_gate_table_line(line: str, section: str, section_has_table: bool) -> str:
    """Repair a bullet accidentally inserted into a Mandatory Gates table."""
    if section.lower() != "mandatory reference gates" or not section_has_table:
        return line
    stripped = line.strip()
    if not stripped.startswith("-") or "references/" not in stripped:
        return line
    match = re.search(
        r"^-\s*If\s+(.+?),?\s+read\s+(references/[A-Za-z0-9_.\-/]+\.md)\s+before\s+coding\.?\s*$",
        stripped,
        re.IGNORECASE,
    )
    if match:
        trigger = match.group(1).strip()
        ref_path = match.group(2).strip()
        return f"| {trigger[0].upper() + trigger[1:] if trigger else trigger} | {ref_path} |"
    match = re.search(
        r"^-\s*Read\s+(references/[A-Za-z0-9_.\-/]+\.md)\s+when\s+(.+?)(?:\.\s*Skip\s+.*)?\.?\s*$",
        stripped,
        re.IGNORECASE,
    )
    if match:
        ref_path = match.group(1).strip()
        trigger = match.group(2).strip()
        return f"| {trigger[0].upper() + trigger[1:] if trigger else trigger} | {ref_path} |"
    return line


def dedupe_l2_reference_pointers(
    skill_dir: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Keep a single path-style L2 pointer per reference in SKILL.md.

    The target-facing L2 should have one clear entry for each reference. Patcher
    edits often restate the same path in Core Workflow, Reference Gates, and
    Common Pitfalls. Those repeats are noisy and can trigger the package health
    duplicate pointer warning. This repair keeps the best path-style pointer and
    rewrites later mentions to prose labels such as "the formula-vs-literal
    reference", preserving the guidance without leaving repeated
    `references/*.md` tokens.
    """
    package = load_skill_package(skill_dir)
    skill_path = package.skill_dir / "SKILL.md"
    original = skill_path.read_text(encoding="utf-8", errors="replace") if skill_path.exists() else ""
    lines = original.splitlines()
    if not lines:
        payload = {
            "changed": False,
            "skill_dir": str(package.skill_dir),
            "reason": "missing_or_empty_skill_md",
        }
        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    sections: list[str] = []
    current_section = ""
    section_has_table: dict[str, bool] = {}
    for line in lines:
        heading = re.match(r"^##\s+(.+?)\s*$", line.strip())
        if heading:
            current_section = heading.group(1).strip()
        sections.append(current_section)
        if current_section.lower() == "mandatory reference gates" and line.strip().startswith("|"):
            section_has_table[current_section.lower()] = True

    normalized_lines = [
        _normalize_reference_gate_table_line(
            line,
            sections[idx],
            section_has_table.get(sections[idx].lower(), False),
        )
        for idx, line in enumerate(lines)
    ]

    occurrences: dict[str, list[dict[str, Any]]] = {}
    for idx, line in enumerate(normalized_lines):
        for match in REFERENCE_RE.finditer(line):
            ref_path = match.group(0)
            occurrences.setdefault(ref_path, []).append(
                {
                    "line_index": idx,
                    "line_number": idx + 1,
                    "section": sections[idx],
                    "text": line.strip(),
                    "priority": _reference_pointer_priority(line, sections[idx]),
                }
            )

    duplicates = {path: items for path, items in occurrences.items() if len(items) > 1}
    if not duplicates and normalized_lines == lines:
        payload = {
            "changed": False,
            "skill_dir": str(package.skill_dir),
            "before_counts": {path: len(items) for path, items in sorted(occurrences.items())},
            "after_counts": {path: len(items) for path, items in sorted(occurrences.items())},
            "deduped": {},
            "gate_table_normalized": False,
        }
        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    keep_line_for_ref: dict[str, int] = {}
    kept_records: dict[str, dict[str, Any]] = {}
    for ref_path, items in duplicates.items():
        keep = sorted(items, key=lambda item: (item["priority"], item["line_index"]))[0]
        keep_line_for_ref[ref_path] = int(keep["line_index"])
        kept_records[ref_path] = {
            "line_number": keep["line_number"],
            "section": keep["section"],
            "text": keep["text"],
        }

    kept_once: dict[str, bool] = {}
    replacements: list[dict[str, Any]] = []

    def replace(match: re.Match[str], *, line_index: int, line_text: str) -> str:
        ref_path = match.group(0)
        if ref_path not in duplicates:
            return ref_path
        if line_index == keep_line_for_ref[ref_path] and not kept_once.get(ref_path):
            kept_once[ref_path] = True
            return ref_path
        label = _reference_label(ref_path)
        replacements.append(
            {
                "reference": ref_path,
                "line_number": line_index + 1,
                "old": ref_path,
                "new": label,
                "line": line_text.strip(),
            }
        )
        return label

    repaired_lines: list[str] = []
    for idx, line in enumerate(normalized_lines):
        repaired_lines.append(
            REFERENCE_RE.sub(lambda match, i=idx, t=line: replace(match, line_index=i, line_text=t), line)
        )

    repaired = "\n".join(repaired_lines).rstrip() + "\n"
    changed = repaired != original
    if changed:
        skill_path.write_text(repaired, encoding="utf-8")

    after_counts: dict[str, int] = {}
    for ref_path in REFERENCE_RE.findall(repaired):
        after_counts[ref_path] = after_counts.get(ref_path, 0) + 1
    payload = {
        "changed": changed,
        "skill_dir": str(package.skill_dir),
        "skill_path": str(skill_path),
        "before_counts": {path: len(items) for path, items in sorted(occurrences.items())},
        "after_counts": dict(sorted(after_counts.items())),
        "deduped": kept_records,
        "replacements": replacements,
        "gate_table_normalized": normalized_lines != lines,
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        md_lines = [
            "# L2 Reference Pointer Dedupe",
            "",
            f"- Changed: {changed}",
            f"- Skill dir: `{package.skill_dir}`",
            f"- Gate table normalized: {payload['gate_table_normalized']}",
            "",
        ]
        if replacements:
            md_lines.append("## Replacements")
            for item in replacements:
                md_lines.append(
                    f"- line {item['line_number']}: `{item['old']}` -> `{item['new']}`"
                )
        else:
            md_lines.append("No duplicate pointer replacements were needed.")
        path.with_suffix(".md").write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8")
    return payload


def _unresolved_symbols_in_code(code: str) -> list[str]:
    """Return unresolved names using the same conservative model as health checks."""
    if not code.strip():
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    defined: set[str] = set()
    loaded: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                defined.add((alias.asname or alias.name.split(".")[0]).strip())
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                defined.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                loaded.add(node.id)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            defined.update(_names_from_target(node.target))
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars is not None:
                    defined.update(_names_from_target(item.optional_vars))
    return sorted(name for name in loaded - defined - SAFE_CODE_GLOBALS if not name.startswith("_"))


def _repair_code_block_common_imports(code: str) -> tuple[str, list[str]]:
    unresolved = _unresolved_symbols_in_code(code)
    imports: list[str] = []
    for name in unresolved:
        import_line = SAFE_IMPORT_REPAIRS.get(name)
        if import_line and import_line not in code and import_line not in imports:
            imports.append(import_line)
    if not imports:
        return code, []
    return "\n".join(imports) + "\n\n" + code.lstrip(), imports


def repair_l3_common_imports(
    skill_dir: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Repair safe missing imports in L3 runnable Python code blocks.

    This is intentionally narrow: it only inserts known stdlib/openpyxl imports
    into the same fenced code block that already uses the symbol. It does not
    invent task variables, change algorithms, or edit L2 policy text.
    """
    root = Path(skill_dir)
    refs_dir = root / "references"
    changed_files: list[str] = []
    repairs: list[dict[str, Any]] = []
    if refs_dir.exists():
        for ref_path in sorted(refs_dir.glob("*.md")):
            original = ref_path.read_text(encoding="utf-8", errors="replace")

            def replace_block(match: re.Match[str]) -> str:
                code = match.group(1)
                repaired, imports = _repair_code_block_common_imports(code)
                if not imports:
                    return match.group(0)
                repairs.append(
                    {
                        "path": f"references/{ref_path.name}",
                        "code_block": len(
                            CODE_BLOCK_FULL_RE.findall(original[: match.start()])
                        ) + 1,
                        "imports_added": imports,
                    }
                )
                return "```python\n" + repaired.rstrip() + "\n```"

            updated = CODE_BLOCK_FULL_RE.sub(replace_block, original)
            if updated != original:
                ref_path.write_text(updated, encoding="utf-8")
                changed_files.append(f"references/{ref_path.name}")

    payload = {
        "changed": bool(changed_files),
        "skill_dir": str(root),
        "changed_files": sorted(set(changed_files)),
        "repairs": repairs,
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def write_package_health_report(skill_dir: str | Path, output_path: str | Path) -> dict[str, Any]:
    issues = package_health_issues(skill_dir)
    payload = {
        "skill_dir": str(skill_dir),
        "issues": issues,
        "fatal_count": sum(1 for item in issues if item.get("severity", "fatal") == "fatal"),
        "warning_count": sum(1 for item in issues if item.get("severity") == "warning"),
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = path.with_suffix(".md")
    md_path.write_text(format_package_health_report(skill_dir), encoding="utf-8")
    return payload

"""Run-local dynamic extraction of source-backed external skill units."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


_LEAK_RE = re.compile(
    r"\b(?:hidden|gold(?:en)?|ground[- ]?truth)\b|"
    r"\bexpected\s*[=:]\s*\S+|"
    r"\bgot\s*[=:]\s*\S+",
    re.IGNORECASE,
)
_NON_ACTIONABLE_RE = re.compile(
    r"\bno source[- ]backed units found\b|"
    r"\buse only the canonical mechanism contract\b|"
    r"\bdynamic units are extracted\b|"
    r"\breference material only\b",
    re.IGNORECASE,
)
_WEAK_ARTIFACT_CHECK_RE = re.compile(
    r"\boutput(?:\.xlsx)?\s+file\s+exists\b|"
    r"\bassert\s+os\.path\.exists\b|"
    r"\boutput(?:\.xlsx)?\s+file\s+missing\b|"
    r"\binput(?:\.xlsx)?\s+file\s+missing\b",
    re.IGNORECASE,
)
_ANCHOR_SOURCE_REQUIREMENTS: dict[str, re.Pattern[str]] = {
    "formula-vs-literal-output": re.compile(
        r"\b(?:literal|formula(?:s)?|cached|cache|recalculat(?:e|ed|ion)|"
        r"data_only|computed?|unevaluated|stale)\b",
        re.IGNORECASE,
    ),
}
_SCOPE_RE = re.compile(r"^\s*SCOPE_BOUNDARY\s*:\s*(.+?)\s*$", re.IGNORECASE)
_SCOPE_STOPWORDS = {
    "and",
    "are",
    "for",
    "into",
    "must",
    "not",
    "only",
    "that",
    "the",
    "then",
    "this",
    "when",
    "where",
    "with",
}
_RELEVANCE_STOPWORDS = _SCOPE_STOPWORDS | {
    "after",
    "also",
    "before",
    "from",
    "into",
    "over",
    "than",
    "use",
    "uses",
    "using",
}
_GENERIC_SPREADSHEET_TERMS = {
    "cell",
    "cells",
    "column",
    "columns",
    "data",
    "datas",
    "excel",
    "file",
    "files",
    "formula",
    "formulas",
    "openpyxl",
    "range",
    "ranges",
    "read",
    "reads",
    "row",
    "rows",
    "sheet",
    "sheets",
    "spreadsheet",
    "spreadsheets",
    "value",
    "values",
    "workbook",
    "workbooks",
    "worksheet",
    "worksheets",
    "write",
    "writes",
    "xlsx",
}
_HIGH_SIGNAL_MECHANISM_TERMS = {
    "add",
    "added",
    "addition",
    "array",
    "arithmetic",
    "assign",
    "assignment",
    "binary",
    "boundary",
    "boundaries",
    "cached",
    "cse",
    "decimal",
    "epsilon",
    "equality",
    "factor",
    "floating",
    "formula_attributes",
    "header",
    "headers",
    "if",
    "index",
    "integer",
    "match",
    "median",
    "multiplication",
    "offset",
    "offsets",
    "operation",
    "percentage",
    "percent",
    "place",
    "placement",
    "precision",
    "ratio",
    "replace",
    "replaced",
    "replacing",
    "round",
    "rounding",
    "row",
    "scaling",
    "small",
    "threshold",
    "thresholds",
    "tolerance",
    "xlfn",
}
_NUMERIC_THRESHOLD_REQUIRED_TERMS = {
    "decimal",
    "epsilon",
    "floating",
    "precision",
    "round",
    "rounding",
    "threshold",
    "thresholds",
    "tolerance",
}
_MECHANISM_FAMILY_TERMS = {
    "array_formula": {
        "array",
        "cached",
        "cse",
        "formula_attributes",
        "if",
        "index",
        "match",
        "median",
        "offset",
        "offsets",
        "row",
        "small",
        "sumif",
        "sumifs",
        "xlfn",
    },
    "lookup_merge": {
        "ambiguous",
        "fallback",
        "join",
        "joins",
        "key",
        "keys",
        "lookup",
        "match",
        "mapping",
        "merge",
        "merged",
        "source",
        "unique",
    },
    "lookup_operation": {
        "add",
        "added",
        "addition",
        "arithmetic",
        "assign",
        "assignment",
        "disambiguate",
        "operation",
        "place",
        "placement",
        "replace",
        "replaced",
        "replacing",
    },
    "header_column_mapping": {
        "column",
        "columns",
        "header",
        "headers",
        "index",
        "indices",
        "mapping",
        "offset",
        "offsets",
    },
    "target_range": {
        "allowed",
        "audit",
        "bounds",
        "changed",
        "destination",
        "overwrite",
        "snapshot",
        "target",
    },
    "sequential_scan": {
        "neighbor",
        "ordered",
        "ordering",
        "reference",
        "restart",
        "sequential",
        "skip",
        "traversal",
    },
    "text_formatting": {
        "comma",
        "delimiter",
        "format",
        "space",
        "strip",
        "trailing",
        "whitespace",
    },
}
_MECHANISM_FAMILY_MIN_SOURCE_HITS = {
    "array_formula": 2,
    "header_column_mapping": 2,
    "lookup_merge": 1,
    "lookup_operation": 2,
    "target_range": 1,
    "sequential_scan": 1,
    "text_formatting": 1,
}
_RAW_EVIDENCE_FILENAMES = (
    "diagnosis.jsonl",
    "diagnosis.txt",
    "execution_trace_r0.md",
    "trace.jsonl",
)
_RAW_MECHANISM_RE = re.compile(
    r"\b(?:floating(?:[- ]point)?|precision|thresholds?|epsilon|tolerance|"
    r"decimal|round(?:ing)?|integer(?:[- ]scaling|[- ]math)?|percentage|"
    r"percent|ratio|factor)\b|"
    r"\b\d+\.\d{10,}\b|"
    r"\b1\.10\b|\b1\.1\b",
    re.IGNORECASE,
)
_FLOAT_ARTIFACT_RE = re.compile(r"\b\d+\.\d{10,}\b")
_RAW_THRESHOLD_CONTEXT_RE = re.compile(
    r"\b(?:thresholds?|percentage|percent|ratio|factor|boundar(?:y|ies)|"
    r"equality|compare|comparison)\b",
    re.IGNORECASE,
)
_RAW_RATIO_FACTOR_RE = re.compile(r"\b1\.10\b|\b1\.1\b", re.IGNORECASE)
_RAW_COMPARISON_RE = re.compile(r"(?:>=|<=|==|=)")
_RAW_PRECISION_WORD_RE = re.compile(
    r"\b(?:floating(?:[- ]point)?|precision|epsilon|tolerance|decimal|"
    r"round(?:ing)?|integer(?:[- ]scaling|[- ]math)?|binary)\b",
    re.IGNORECASE,
)
_RAW_FAILURE_CONTEXT_RE = re.compile(
    r"\b(?:fail(?:ed|s|ure)?|wrong|miss(?:ed|es)?|excluded|artifact|"
    r"mismatch|off[- ]by)\b",
    re.IGNORECASE,
)


def _read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"anchors": {}, "units": [], "workflow_units": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"anchors": {}, "units": [], "workflow_units": []}
    if not isinstance(data, dict):
        return {"anchors": {}, "units": [], "workflow_units": []}
    data.setdefault("anchors", {})
    data.setdefault("units", [])
    data.setdefault("workflow_units", [])
    return data


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _clean_source_line(line: str) -> str:
    return " ".join(line.strip("-*# \t").replace("`", "'").split())


def _slug(value: Any) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")
    return text[:120] or "dynamic-anchor"


def _target_value(target: Any, key: str, default: Any = "") -> Any:
    if isinstance(target, dict):
        return target.get(key, default)
    return getattr(target, key, default)


def _target_anchor(target: Any) -> str:
    anchor = str(_target_value(target, "anchor", "") or "").strip()
    if anchor and anchor.lower() not in {"(none)", "(none yet)", "none", "n/a"}:
        return anchor
    return _slug(_target_value(target, "pattern_id") or _target_value(target, "label"))


def _target_label(target: Any) -> str:
    return str(_target_value(target, "label") or _target_value(target, "pattern_id") or _target_anchor(target))


def _target_evidence(target: Any) -> str:
    evidence = _target_value(target, "evidence", "")
    if isinstance(evidence, list):
        evidence = "\n".join(str(item) for item in evidence)
    return str(evidence or "")


def _target_task_ids(target: Any) -> list[str]:
    task_ids: list[str] = []
    for key in ("task_ids", "target_task_ids", "eval_task_ids"):
        value = _target_value(target, key, [])
        if isinstance(value, str):
            values = [value]
        elif isinstance(value, list):
            values = value
        else:
            values = []
        for item in values:
            text = str(item or "").strip()
            if text and text not in task_ids:
                task_ids.append(text)
    return task_ids


def _target_text(target: Any, context_text: str = "") -> str:
    parts = [
        _target_anchor(target),
        str(_target_value(target, "pattern_id", "") or ""),
        _target_label(target),
        str(_target_value(target, "recommended_skill_location", "") or ""),
        _target_evidence(target),
        context_text or "",
    ]
    return "\n".join(part for part in parts if part)


def _target_local_text(target: Any) -> str:
    return _target_text(target, "")


def _target_mechanism_text(target: Any, raw_mechanism_evidence: str = "") -> str:
    """Text allowed to influence extractor mechanism decisions.

    Candidate context can include sibling targets and full batch inventory. Keep
    mechanism decisions target-local, plus raw evidence from this target's task.
    """
    return _target_text(target, raw_mechanism_evidence)


def _iter_json_texts(value: Any) -> list[str]:
    texts: list[str] = []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        for item in value:
            texts.extend(_iter_json_texts(item))
        return texts
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key).lower()
            if key_text in {"text", "output", "response", "content", "message"}:
                texts.extend(_iter_json_texts(item))
            elif isinstance(item, (dict, list)):
                texts.extend(_iter_json_texts(item))
        return texts
    return texts


def _candidate_raw_evidence_paths(root: Path | None, target: Any) -> list[Path]:
    if root is None:
        return []
    if root.is_file():
        return [root]
    task_ids = _target_task_ids(target)
    if not task_ids or not root.exists():
        return []
    paths: list[Path] = []
    for task_id in task_ids:
        for dirname in (f"diagnose_{task_id}", f"evolve_{task_id}"):
            base = root / dirname
            for filename in _RAW_EVIDENCE_FILENAMES:
                path = base / filename
                if path.exists() and path.is_file() and path not in paths:
                    paths.append(path)
    return paths


def _mechanism_snippets(text: str, *, max_snippets: int = 24) -> list[str]:
    snippets: list[str] = []
    seen: set[str] = set()
    for match in _RAW_MECHANISM_RE.finditer(str(text or "")):
        start = max(0, match.start() - 220)
        end = min(len(text), match.end() + 360)
        snippet = _sanitize_unit_text(text[start:end])
        if not snippet or snippet in seen:
            continue
        snippets.append(snippet)
        seen.add(snippet)
        if len(snippets) >= max_snippets:
            break
    return snippets


def _has_raw_threshold_context(text: str) -> bool:
    lower = str(text or "").lower()
    if _RAW_THRESHOLD_CONTEXT_RE.search(lower):
        return True
    return bool(_RAW_RATIO_FACTOR_RE.search(lower) and _RAW_COMPARISON_RE.search(lower))


def _has_contextual_float_artifact(text: str) -> bool:
    lower = str(text or "").lower()
    for match in _FLOAT_ARTIFACT_RE.finditer(lower):
        start = max(0, match.start() - 120)
        end = min(len(lower), match.end() + 180)
        window = lower[start:end]
        if _has_raw_threshold_context(window) and _RAW_FAILURE_CONTEXT_RE.search(window):
            return True
    return False


def _has_raw_numeric_threshold_evidence(text: str) -> bool:
    lower = str(text or "").lower()
    if not _has_raw_threshold_context(lower):
        return False
    return bool(_RAW_PRECISION_WORD_RE.search(lower) or _has_contextual_float_artifact(lower))


def _raw_mechanism_snippet_score(snippet: str) -> int:
    lower = str(snippet or "").lower()
    score = 0
    if _has_contextual_float_artifact(lower):
        score += 20
    if "floating" in lower or "precision" in lower:
        score += 15
    if any(term in lower for term in ("epsilon", "decimal", "tolerance", "round", "integer scaling")):
        score += 12
    if "integer" in lower:
        score += 6
    if "threshold" in lower or "1.10" in lower or "1.1" in lower:
        score += 4
    if "percentage" in lower or "percent" in lower or "factor" in lower:
        score += 3
    return score


def _raw_mechanism_evidence_text(
    *,
    target: Any,
    diagnosis_evidence_root_path: Path | None,
    max_chars: int = 4000,
) -> str:
    candidates: dict[str, int] = {}
    for path in _candidate_raw_evidence_paths(diagnosis_evidence_root_path, target):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            raw_texts: list[str]
            try:
                raw_texts = _iter_json_texts(json.loads(line))
            except json.JSONDecodeError:
                raw_texts = [line]
            for raw in raw_texts:
                lower = str(raw or "").lower()
                if not _RAW_MECHANISM_RE.search(raw):
                    continue
                if not _has_raw_numeric_threshold_evidence(raw):
                    continue
                snippets = _mechanism_snippets(raw)
                if _has_contextual_float_artifact(raw):
                    snippets.append(
                        "floating point precision artifact in percentage threshold boundary comparison"
                    )
                if _RAW_RATIO_FACTOR_RE.search(lower):
                    snippets.append("percentage factor threshold comparison")
                for snippet in snippets:
                    if not snippet:
                        continue
                    candidates[snippet] = max(
                        candidates.get(snippet, 0),
                        _raw_mechanism_snippet_score(snippet),
                    )
    chunks: list[str] = []
    remaining = max_chars
    for snippet, _score in sorted(candidates.items(), key=lambda item: (-item[1], item[0])):
        if remaining <= 0:
            break
        chunk = snippet[:remaining]
        chunks.append(chunk)
        remaining -= len(chunk)
    return "\n".join(chunks)


def _with_raw_mechanism_evidence(
    *,
    target: Any,
    context_text: str,
    diagnosis_evidence_root_path: Path | None,
) -> tuple[str, str]:
    raw_evidence = _raw_mechanism_evidence_text(
        target=target,
        diagnosis_evidence_root_path=diagnosis_evidence_root_path,
    )
    if not raw_evidence:
        return context_text, ""
    if context_text:
        return f"{context_text}\n\nRAW_MECHANISM_EVIDENCE:\n{raw_evidence}", raw_evidence
    return raw_evidence, raw_evidence


def _scope_boundary_from_text(text: Any, *, allow_raw: bool = False) -> str:
    if isinstance(text, list):
        text = "\n".join(str(item) for item in text)
    raw = str(text or "")
    for line in raw.splitlines():
        match = _SCOPE_RE.match(line)
        if match:
            return match.group(1).strip()
    return raw.strip() if allow_raw else ""


def _target_scope_boundary(target: Any, context_text: str = "") -> str:
    explicit_scope = _scope_boundary_from_text(_target_value(target, "scope_boundary", ""), allow_raw=True)
    if explicit_scope:
        return explicit_scope
    for value in (_target_evidence(target), context_text):
        scope = _scope_boundary_from_text(value)
        if scope:
            return scope
    return _inferred_target_scope_boundary(target, context_text)


def _inferred_target_scope_boundary(target: Any, context_text: str = "") -> str:
    text = _target_text(target, context_text).lower()
    scopes: list[str] = []
    if "restart" in text or "reset" in text:
        scopes.append("sequential restart/reference-update counting")
    if "right neighbor" in text or "right-neighbor" in text:
        scopes.append("right-neighbor reference updates")
    if any(term in text for term in ("ordered", "ordering", "source order", "sequential")):
        scopes.append("source-order traversal")
    if any(term in text for term in ("threshold", "percentage", "percent", "ratio", "factor")):
        scopes.append("threshold comparison boundaries")
    return "; ".join(dict.fromkeys(scopes))


def _tokens(text: str) -> set[str]:
    tokens = {
        token
        for token in re.split(r"[^a-z0-9_]+", str(text or "").lower())
        if len(token) >= 3
    }
    expanded = set(tokens)
    for token in tokens:
        if token.endswith("s") and len(token) > 4:
            expanded.add(token[:-1])
        else:
            expanded.add(token + "s")
    return expanded


def _ordered_tokens(text: str) -> list[str]:
    return [
        token
        for token in re.split(r"[^a-z0-9_]+", str(text or "").lower())
        if len(token) >= 3
    ]


def _is_relevance_stopword(token: str) -> bool:
    if token in _RELEVANCE_STOPWORDS:
        return True
    if token.endswith("s") and len(token) > 4:
        singular = token[:-1]
        return singular in _RELEVANCE_STOPWORDS
    return False


def _is_generic_spreadsheet_token(token: str) -> bool:
    if token in _GENERIC_SPREADSHEET_TERMS:
        return True
    if token.endswith("s") and len(token) > 4:
        return token[:-1] in _GENERIC_SPREADSHEET_TERMS
    return False


def _is_filtered_relevance_token(token: str) -> bool:
    if _is_relevance_stopword(token):
        return True
    if _is_generic_spreadsheet_token(token):
        return True
    return False


def _relevance_terms(text: str) -> set[str]:
    return {
        token
        for token in _tokens(text)
        if not _is_filtered_relevance_token(token)
    }


def _mechanism_phrases(text: str) -> set[tuple[str, ...]]:
    tokens = [
        token
        for token in _ordered_tokens(text)
        if not _is_relevance_stopword(token)
    ]
    phrases: set[tuple[str, ...]] = set()
    for width in (2, 3):
        for idx in range(0, max(0, len(tokens) - width + 1)):
            phrase = tuple(tokens[idx : idx + width])
            if all(_is_generic_spreadsheet_token(token) for token in phrase):
                continue
            phrases.add(phrase)
    return phrases


def _scope_tokens(text: str) -> set[str]:
    return {token for token in _tokens(text) if token not in _SCOPE_STOPWORDS}


def _unit_scope_boundary(unit: dict[str, Any]) -> str:
    return _scope_boundary_from_text(unit.get("scope_boundary") or unit.get("scope") or "", allow_raw=True)


def _unit_text(unit: dict[str, Any]) -> str:
    fields = [
        "source_excerpt",
        "decision_rule",
        "decision_boundary",
        "action_protocol",
        "verification",
        "verification_or_fallback",
        "fallback",
        "trigger",
        "scope_boundary",
        "extraction_reason",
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
    return "\n".join(chunks)


def _target_mechanism_terms(target: Any, context_text: str = "") -> set[str]:
    text = _target_text(target, context_text)
    tokens = _tokens(text)
    terms = {token for token in tokens if token in _HIGH_SIGNAL_MECHANISM_TERMS}
    # `_tokens` strips punctuation, so preserve common function-token intent.
    lower = text.lower()
    if "round(" in lower:
        terms.add("round")
    if "1.10" in lower or "1.1" in lower:
        terms.update({"factor", "percentage", "threshold"})
    return terms


def _selected_mechanism_terms(units: list[dict[str, Any]]) -> set[str]:
    terms: set[str] = set()
    for unit in units:
        lower = _unit_text(unit).lower()
        terms |= {token for token in _tokens(lower) if token in _HIGH_SIGNAL_MECHANISM_TERMS}
        if "round(" in lower:
            terms.add("round")
    return terms


def _mechanism_term_family(term: str) -> str:
    if term in {"thresholds", "threshold"}:
        return "threshold"
    if term in {"rounding", "round"}:
        return "round"
    if term in {"percent", "percentage"}:
        return "percentage"
    if term.endswith("s") and term[:-1] in _HIGH_SIGNAL_MECHANISM_TERMS:
        return term[:-1]
    return term


def _mechanism_mismatch(
    units: list[dict[str, Any]],
    *,
    target: Any,
    context_text: str,
) -> tuple[bool, set[str], set[str], set[str]]:
    target_terms = _target_mechanism_terms(target, context_text)
    required_families = _required_source_mechanism_families(_target_text(target, context_text))
    covered_families = {
        family
        for family in required_families
        if any(_source_satisfies_required_families(_unit_text(unit), {family}) for unit in units)
    }
    missing_families = required_families - covered_families
    if missing_families:
        return True, target_terms, _selected_mechanism_terms(units), missing_families
    if len(target_terms) < 2:
        return False, target_terms, set(), set()
    covered_terms = _selected_mechanism_terms(units)
    target_families = {_mechanism_term_family(term) for term in target_terms}
    covered_term_families = {_mechanism_term_family(term) for term in covered_terms}
    # High-signal numeric mechanisms need at least two direct mechanism terms in
    # the selected units. Anchor-level words alone are too weak here.
    required_overlap = min(2, len(target_families))
    if len(target_families & covered_term_families) >= required_overlap:
        return False, target_terms, covered_terms, set()
    return True, target_terms, covered_terms, set()


def _scope_compatible(target_scope: str, unit_scope: str, min_overlap: int = 2) -> bool:
    target_tokens = _scope_tokens(target_scope)
    unit_tokens = _scope_tokens(unit_scope)
    if not target_tokens or not unit_tokens:
        return True
    return len(target_tokens & unit_tokens) >= min_overlap


def _has_scope_mismatch(
    units: list[dict[str, Any]],
    *,
    target_scope: str,
) -> bool:
    unit_scopes = [scope for unit in units if (scope := _unit_scope_boundary(unit))]
    if not target_scope or not unit_scopes:
        return False
    return not any(_scope_compatible(target_scope, unit_scope) for unit_scope in unit_scopes)


def _source_hash(source_path: str, excerpt: str) -> str:
    return hashlib.sha256(f"{source_path}\n{excerpt}".encode("utf-8")).hexdigest()


def _anchor_score(anchor: str, meta: dict[str, Any], context: str) -> int:
    lower = context.lower()
    score = lower.count(anchor.lower()) * 10
    title = str(meta.get("title", "")).lower()
    if title:
        score += lower.count(title) * 8
    for keyword in str(meta.get("keywords", "")).split():
        score += lower.count(keyword.lower())
    return score


def _unit_confidence(unit: dict[str, Any]) -> float:
    try:
        return float(unit.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _selected_units_for_anchor(
    index: dict[str, Any],
    *,
    anchor: str,
    max_units: int = 5,
) -> list[dict[str, Any]]:
    units = [unit for unit in index.get("units", []) if unit.get("anchor") == anchor]
    units.sort(key=lambda unit: (_unit_confidence(unit), str(unit.get("unit_id", ""))), reverse=True)
    return units[:max_units]


def _negative_counts(outcomes_path: Path | None) -> dict[str, int]:
    counts: dict[str, int] = {}
    if outcomes_path is None or not outcomes_path.exists():
        return counts
    for line in outcomes_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        unit_id = str(row.get("unit_id") or "")
        if not unit_id:
            continue
        if row.get("used_and_regressed") or row.get("ignore_reason") == "weak_match":
            counts[unit_id] = counts.get(unit_id, 0) + 1
    return counts


def _has_strong_negative_history(
    units: list[dict[str, Any]],
    *,
    outcomes_path: Path | None,
    threshold: int,
) -> bool:
    counts = _negative_counts(outcomes_path)
    return any(counts.get(str(unit.get("unit_id") or ""), 0) >= threshold for unit in units)


def _merge_anchor_meta(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in incoming.items():
        if key == "unit_ids":
            continue
        if not merged.get(key) and value:
            merged[key] = value
        elif key == "keywords" and value:
            existing = str(merged.get("keywords", ""))
            words = list(dict.fromkeys((existing + " " + str(value)).split()))
            merged["keywords"] = " ".join(words)
    unit_ids = list(merged.get("unit_ids") or [])
    for unit_id in incoming.get("unit_ids") or []:
        if unit_id not in unit_ids:
            unit_ids.append(unit_id)
    merged["unit_ids"] = unit_ids
    return merged


def load_combined_knowledge_index(
    static_index_path: Path | None,
    dynamic_index_path: Path | None,
) -> dict[str, Any]:
    """Return static and dynamic knowledge indexes merged into retriever schema."""
    combined = {"anchors": {}, "units": [], "workflow_units": []}
    seen_units: set[str] = set()
    seen_workflows: set[str] = set()
    for index in (_read_json(static_index_path), _read_json(dynamic_index_path)):
        for anchor, meta in (index.get("anchors") or {}).items():
            if anchor in combined["anchors"]:
                combined["anchors"][anchor] = _merge_anchor_meta(combined["anchors"][anchor], meta)
            else:
                combined["anchors"][anchor] = dict(meta)
                combined["anchors"][anchor].setdefault("unit_ids", [])
        for unit in index.get("units") or []:
            unit_id = str(unit.get("unit_id") or "")
            if not unit_id or unit_id in seen_units:
                continue
            combined["units"].append(dict(unit))
            seen_units.add(unit_id)
            anchor = unit.get("anchor")
            if anchor:
                combined["anchors"].setdefault(anchor, {"unit_ids": []})
                ids = combined["anchors"][anchor].setdefault("unit_ids", [])
                if unit_id not in ids:
                    ids.append(unit_id)
        for workflow in index.get("workflow_units") or []:
            workflow_id = str(workflow.get("unit_id") or workflow.get("workflow_id") or "")
            if not workflow_id or workflow_id in seen_workflows:
                continue
            combined["workflow_units"].append(dict(workflow))
            seen_workflows.add(workflow_id)
            anchor = workflow.get("anchor")
            if anchor:
                combined["anchors"].setdefault(anchor, {"unit_ids": []})
                ids = combined["anchors"][anchor].setdefault("unit_ids", [])
                if workflow_id not in ids:
                    ids.append(workflow_id)
    return combined


def _workflow_families_for_context(query_text: str) -> list[str]:
    families = set(_required_source_mechanism_families(query_text))
    if _has_numeric_threshold_mechanism(query_text):
        families.add("numeric_threshold")
    return sorted(families)


def assess_unit_coverage(
    *,
    static_index_path: Path | None,
    dynamic_index_path: Path | None,
    outcomes_path: Path | None,
    target: Any,
    context_text: str = "",
    diagnosis_evidence_root_path: Path | None = None,
    min_units: int = 2,
    min_confidence: float = 0.6,
    min_retrieval_score: int = 1,
    negative_outcome_threshold: int = 2,
) -> dict[str, Any]:
    """Decide whether current static+dynamic units are enough for a target."""
    index = load_combined_knowledge_index(static_index_path, dynamic_index_path)
    anchor = _target_anchor(target)
    raw_mechanism_evidence = _raw_mechanism_evidence_text(
        target=target,
        diagnosis_evidence_root_path=diagnosis_evidence_root_path,
    )
    context = _target_mechanism_text(target, raw_mechanism_evidence)
    anchors = index.get("anchors") or {}
    if anchor not in anchors:
        return {
            "sufficient": False,
            "reason": "anchor_missing",
            "anchor": anchor,
            "selected_unit_count": 0,
            "retrieval_score": 0,
            "max_confidence": 0.0,
        }

    retrieval_score = _anchor_score(anchor, anchors[anchor], context)
    if retrieval_score < min_retrieval_score:
        return {
            "sufficient": False,
            "reason": "semantic_mismatch",
            "anchor": anchor,
            "selected_unit_count": 0,
            "retrieval_score": retrieval_score,
            "max_confidence": 0.0,
        }

    selected_units = _selected_units_for_anchor(index, anchor=anchor)
    if len(selected_units) < min_units:
        return {
            "sufficient": False,
            "reason": "insufficient_selected_units",
            "anchor": anchor,
            "selected_unit_count": len(selected_units),
            "retrieval_score": retrieval_score,
            "max_confidence": max([_unit_confidence(unit) for unit in selected_units] or [0.0]),
        }

    max_confidence = max(_unit_confidence(unit) for unit in selected_units)
    if max_confidence < min_confidence:
        return {
            "sufficient": False,
            "reason": "low_confidence",
            "anchor": anchor,
            "selected_unit_count": len(selected_units),
            "retrieval_score": retrieval_score,
            "max_confidence": max_confidence,
        }

    target_scope = _target_scope_boundary(target, raw_mechanism_evidence)
    if _has_scope_mismatch(selected_units, target_scope=target_scope):
        return {
            "sufficient": False,
            "reason": "scope_mismatch",
            "anchor": anchor,
            "selected_unit_count": len(selected_units),
            "retrieval_score": retrieval_score,
            "max_confidence": max_confidence,
            "target_scope_boundary": target_scope,
        }

    mechanism_mismatch, target_terms, covered_terms, missing_families = _mechanism_mismatch(
        selected_units,
        target=target,
        context_text=raw_mechanism_evidence,
    )
    if mechanism_mismatch:
        return {
            "sufficient": False,
            "reason": "mechanism_mismatch",
            "anchor": anchor,
            "selected_unit_count": len(selected_units),
            "retrieval_score": retrieval_score,
            "max_confidence": max_confidence,
            "target_mechanism_terms": sorted(target_terms),
            "covered_mechanism_terms": sorted(covered_terms),
            "missing_mechanism_terms": sorted(target_terms - covered_terms),
            "missing_mechanism_families": sorted(missing_families),
            "raw_mechanism_evidence_used": bool(raw_mechanism_evidence),
        }

    if _has_strong_negative_history(
        selected_units,
        outcomes_path=outcomes_path,
        threshold=negative_outcome_threshold,
    ):
        return {
            "sufficient": False,
            "reason": "negative_outcome_history",
            "anchor": anchor,
            "selected_unit_count": len(selected_units),
            "retrieval_score": retrieval_score,
            "max_confidence": max_confidence,
        }

    return {
        "sufficient": True,
        "reason": "enough_units",
        "anchor": anchor,
        "selected_unit_count": len(selected_units),
        "retrieval_score": retrieval_score,
        "max_confidence": max_confidence,
    }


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
    reference_files: dict[str, str] = {}
    skill_md_files: dict[str, str] = {}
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
        if _is_reference_source_path(rel_path):
            reference_files[rel] = text
        elif _is_skill_md_source_path(rel_path):
            skill_md_files[rel] = text
    return reference_files or skill_md_files or all_files


def _line_relevance_details(
    line: str,
    query_terms: set[str],
    query_phrases: set[tuple[str, ...]],
) -> dict[str, int]:
    line_terms = _relevance_terms(line)
    token_hits = len(line_terms & query_terms)
    phrase_hits = len(_mechanism_phrases(line) & query_phrases)
    return {
        "score": token_hits + phrase_hits * 3,
        "token_hits": token_hits,
        "phrase_hits": phrase_hits,
    }


def _is_source_mechanism_match(details: dict[str, int]) -> bool:
    token_hits = int(details.get("token_hits", 0) or 0)
    phrase_hits = int(details.get("phrase_hits", 0) or 0)
    return (phrase_hits > 0 and token_hits > 0) or token_hits >= 3


def _source_matches_anchor_requirement(anchor: str, clean_source_line: str) -> bool:
    requirement = _ANCHOR_SOURCE_REQUIREMENTS.get(_slug(anchor))
    if requirement is None:
        return True
    return bool(requirement.search(clean_source_line))


def _unit_confidence_from_relevance(details: dict[str, int]) -> float:
    token_hits = int(details.get("token_hits", 0) or 0)
    phrase_hits = int(details.get("phrase_hits", 0) or 0)
    confidence = 0.5 + min(token_hits, 6) * 0.04 + min(phrase_hits, 4) * 0.12
    return round(min(0.95, confidence), 2)


def _source_scope_boundary(clean_source_line: str) -> str:
    return _scope_boundary_from_text(clean_source_line, allow_raw=True)


def _has_numeric_threshold_mechanism(text: str) -> bool:
    terms = _target_mechanism_terms({}, text)
    has_threshold = bool(terms & {"threshold", "thresholds", "percentage", "percent", "ratio", "factor"})
    has_numeric_boundary = bool(terms & {"floating", "precision", "binary", "decimal", "epsilon", "tolerance", "round", "rounding", "integer", "scaling"})
    return has_threshold and has_numeric_boundary


def _mechanism_family_terms(text: str) -> set[str]:
    lower = str(text or "").lower()
    terms = _tokens(lower)
    if "if(" in lower or "if(" in lower.replace(" ", ""):
        terms.add("if")
    if "formula_attributes" in lower or "formula attributes" in lower:
        terms.add("formula_attributes")
    if "_xlfn" in lower:
        terms.add("xlfn")
    if "sumifs" in lower:
        terms.add("sumifs")
    if "sumif" in lower:
        terms.add("sumif")
    if "looked-up" in lower or "looked up" in lower:
        terms.add("lookup")
    if "lookup-and-place" in lower or "lookup and place" in lower:
        terms.add("lookup")
        terms.add("place")
        terms.add("placement")
    if "lookup-and-assign" in lower or "lookup and assign" in lower:
        terms.add("lookup")
        terms.add("assign")
        terms.add("assignment")
    if "changed-cell" in lower or "changed cell" in lower:
        terms.add("changed")
        terms.add("audit")
    if "allowed-write" in lower or "allowed write" in lower:
        terms.add("allowed")
        terms.add("target")
    if "right-neighbor" in lower or "right neighbor" in lower:
        terms.add("neighbor")
    return terms


def _mechanism_family_concepts(terms: set[str], family: str) -> set[str]:
    concepts: set[str] = set()
    for term in terms & _MECHANISM_FAMILY_TERMS.get(family, set()):
        if term in {"commas"}:
            concepts.add("comma")
        elif term in {"delimiters"}:
            concepts.add("delimiter")
        elif term in {"spaces"}:
            concepts.add("space")
        elif term in {"stripped", "stripping"}:
            concepts.add("strip")
        elif term in {"joins", "joined", "joining"}:
            concepts.add("join")
        elif term in {"keys"}:
            concepts.add("key")
        elif term in {"merged"}:
            concepts.add("merge")
        elif term in {"headers"}:
            concepts.add("header")
        elif term == "columns":
            concepts.add("column")
        elif term == "indices":
            concepts.add("index")
        elif term.endswith("s") and len(term) > 4:
            concepts.add(term[:-1])
        else:
            concepts.add(term)
    return concepts


def _required_source_mechanism_families(query_text: str) -> set[str]:
    terms = _mechanism_family_terms(query_text)
    required: set[str] = set()
    array_hits = terms & _MECHANISM_FAMILY_TERMS["array_formula"]
    if "array" in terms and len(array_hits) >= 2:
        required.add("array_formula")
    elif array_hits & {"small", "median", "cse", "xlfn", "sumif", "sumifs"}:
        required.add("array_formula")
    elif "index" in array_hits and "row" in array_hits:
        required.add("array_formula")
    lookup_hits = terms & _MECHANISM_FAMILY_TERMS["lookup_merge"]
    operation_hits = terms & _MECHANISM_FAMILY_TERMS["lookup_operation"]
    if lookup_hits and operation_hits:
        required.add("lookup_operation")
    header_hits = terms & _MECHANISM_FAMILY_TERMS["header_column_mapping"]
    if (header_hits & {"header", "headers"}) and (
        header_hits & {"column", "columns", "index", "indices", "mapping", "offset", "offsets"}
    ):
        required.add("header_column_mapping")
    for family in ("lookup_merge", "target_range", "sequential_scan", "text_formatting"):
        if len(_mechanism_family_concepts(terms, family)) >= 2:
            required.add(family)
    return required


def _source_satisfies_required_families(source_text: str, required_families: set[str]) -> bool:
    if not required_families:
        return True
    terms = _mechanism_family_terms(source_text)
    for family in required_families:
        hits = terms & _MECHANISM_FAMILY_TERMS[family]
        if family == "array_formula":
            strong_hits = hits & {
                "array",
                "cse",
                "formula_attributes",
                "if",
                "small",
                "sumif",
                "sumifs",
                "xlfn",
            }
            if not strong_hits or len(hits) < 2:
                return False
            continue
        if family == "lookup_operation":
            lookup_hits = terms & _MECHANISM_FAMILY_TERMS["lookup_merge"]
            operation_hits = terms & _MECHANISM_FAMILY_TERMS["lookup_operation"]
            if not lookup_hits or not operation_hits:
                return False
            continue
        if family == "header_column_mapping":
            has_header = bool(hits & {"header", "headers"})
            has_mapping = bool(
                hits & {"column", "columns", "index", "indices", "mapping", "offset", "offsets"}
            )
            if not (has_header and has_mapping):
                return False
            continue
        min_hits = _MECHANISM_FAMILY_MIN_SOURCE_HITS.get(family, 1)
        if len(_mechanism_family_concepts(terms, family)) < min_hits:
            return False
    return True


def _can_create_diagnosis_derived_unit(target: Any, context_text: str = "") -> bool:
    terms = _target_mechanism_terms(target, context_text)
    has_failure_mechanism = bool(terms & {"floating", "precision", "binary", "decimal"})
    has_threshold = bool(terms & {"threshold", "thresholds", "percentage", "percent", "ratio", "factor"})
    return has_failure_mechanism and has_threshold and bool(terms & _NUMERIC_THRESHOLD_REQUIRED_TERMS)


_CELL_REF_RE = re.compile(r"\b[A-Z]{1,4}\d{1,7}\b")
_TASK_ID_RE = re.compile(r"\b(?:task[-_\s]*)?\d{1,6}-\d+\b", re.IGNORECASE)
_EXPECTED_VALUE_RE = re.compile(
    r"\b(?:expected|answer|got|actual)\s*(?:answer\s*)?[=:]\s*[-+]?[\w.]+",
    re.IGNORECASE,
)


def _sanitize_unit_text(text: str) -> str:
    sanitized = _CELL_REF_RE.sub("[cell]", str(text or ""))
    sanitized = _TASK_ID_RE.sub("[task]", sanitized)
    sanitized = _EXPECTED_VALUE_RE.sub("[redacted]", sanitized)
    return " ".join(sanitized.split())


def _preserve_existing_scope_instruction(target: Any, context_text: str) -> str:
    target_scope = _sanitize_unit_text(_target_scope_boundary(target, context_text))
    combined = _sanitize_unit_text(_target_text(target, context_text)).lower()
    constraints: list[str] = []
    if any(term in combined for term in ("restart", "reset", "reference update", "right neighbor", "right-neighbor")):
        constraints.append(
            "Preserve the existing restart/reference-update semantics, including any right-neighbor reference rule; change only the numeric threshold comparison."
        )
    if any(term in combined for term in ("ordered", "ordering", "source order", "sequential")):
        constraints.append(
            "Preserve the existing sequential/source-order traversal; do not introduce sorting or extra index movement unless the target scope explicitly requires it."
        )
    if target_scope:
        constraints.append(f"Respect target scope: {target_scope}")
    return " ".join(dict.fromkeys(constraints))


def _diagnosis_derived_unit(
    *,
    anchor: str,
    target: Any,
    context_text: str,
    created_iteration: int,
) -> dict[str, Any] | None:
    if not _can_create_diagnosis_derived_unit(target, context_text):
        return None
    mechanism_text = _sanitize_unit_text(_target_text(target, context_text))
    source_hash = _source_hash("diagnosis://numeric-threshold", mechanism_text)
    label = _target_label(target)
    preserve_instruction = _preserve_existing_scope_instruction(target, context_text)
    action_protocol = (
        "Use round(reference * factor, 9), subtract a small epsilon from the "
        "threshold, use Decimal, or compare with integer scaling."
    )
    if preserve_instruction:
        action_protocol = f"{action_protocol} {preserve_instruction}"
    fallback = "If boundary equality is still excluded, switch to Decimal or integer scaling."
    if preserve_instruction:
        fallback = (
            f"{fallback} If that conflicts with the target scope, keep the existing "
            "scan/update semantics and adjust only the threshold comparator."
        )
    return {
        "unit_id": f"{_slug(anchor)}-diagnosis-{source_hash[:10]}",
        "anchor": anchor,
        "source_path": "diagnosis://numeric-threshold",
        "source_type": "diagnosis_derived",
        "source_hash": source_hash,
        "source_excerpt": (
            "Diagnosis-derived mechanism: percentage or ratio threshold comparisons "
            "using floating-point products need rounded thresholds, epsilon tolerance, "
            "Decimal arithmetic, or integer scaling at exact boundaries."
        ),
        "trigger": "percentage or ratio threshold comparisons using floating-point multiplication",
        "decision_rule": (
            "Do not compare a raw floating-point product directly against an exact "
            "boundary value; normalize the threshold before the comparison."
        ),
        "action_protocol": action_protocol,
        "verification": (
            "Add a boundary assertion using the task's factor and reference value, "
            "then reopen the workbook and verify only intended cells changed."
        ),
        "fallback": fallback,
        "scope_boundary": (
            "Numeric percentage or ratio threshold comparisons where equality at "
            "exact boundaries matters."
        ),
        "target_scope_boundary": _sanitize_unit_text(_target_scope_boundary(target, context_text)),
        "conflict_filter": (
            "Ignore this unit if it would change the target's traversal order, restart/reference-update semantics, "
            "target cell set, or workbook-grounded scope."
        ),
        "confidence": 0.55,
        "unit_quality_score": 1.0,
        "extraction_reason": (
            "diagnosis_derived_provisional;"
            f"target_label={_sanitize_unit_text(label)};"
            f"mechanism_terms={','.join(sorted(_target_mechanism_terms(target, context_text)))}"
        ),
        "created_iteration": created_iteration,
        "dynamic": True,
        "provisional": True,
        "requires_validation": True,
    }


def _anchor_meta(
    *,
    anchor: str,
    target: Any,
    unit_ids: list[str],
    dynamic_anchor_path: Path,
    query_terms: set[str],
) -> dict[str, Any]:
    label = _target_label(target)
    return {
        "title": label,
        "trigger": f"current diagnosis matches {label}",
        "decision": "Use source-backed external units selected for this anchor as reference material only.",
        "verification": "Apply only when current diagnosis and momentum support the same mechanism, then verify workbook output.",
        "fallback": "If selected units conflict with current evidence, ignore them and patch from diagnosis only.",
        "keywords": " ".join(sorted(query_terms)),
        "context_path": str(dynamic_anchor_path),
        "unit_ids": unit_ids,
        "dynamic": True,
    }


def _write_anchor_context(path: Path, *, anchor: str, meta: dict[str, Any], units: list[dict[str, Any]]) -> None:
    lines = [
        f"# Dynamic External Knowledge Anchor: {anchor}",
        "",
        "Dynamic units are extracted from the external high-quality skill corpus at training time.",
        "If source-backed coverage is insufficient, a provisional diagnosis-derived unit may be added for validation.",
        "They are reference material only and require current diagnosis support before use.",
        "",
        "## Trigger",
        "",
        str(meta.get("trigger", "")),
        "",
        "## Decision Rule",
        "",
        str(meta.get("decision", "")),
        "",
        "## Knowledge Units",
        "",
    ]
    for unit in units:
        lines.extend(
            [
                f"### {unit['unit_id']}",
                "",
                f"- source: `{unit['source_path']}`",
                f"- source_hash: `{unit['source_hash']}`",
                f"- confidence: `{unit['confidence']}`",
                f"- excerpt: {unit['source_excerpt']}",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _workflow_steps_for_family(family: str) -> dict[str, list[str] | str]:
    templates: dict[str, dict[str, list[str] | str]] = {
        "text_formatting": {
            "trigger": "joined or rendered output depends on raw cell text whitespace, delimiters, or formatting.",
            "ordered_steps": [
                "Read source text cells with cell objects so raw cell.value is available.",
                "Use normalized text only for semantic matching keys.",
                "Use raw cell.value, including leading and trailing whitespace, for rendered output text.",
                "Build joined strings from raw display values with the task delimiter.",
                "Reopen or reread target cells and compare delimiter characters exactly.",
            ],
            "must_do": [
                "Preserve raw whitespace for values that are rendered into output text.",
                "Separate matching normalization from display-value construction.",
                "Verify the final joined string character by character when spacing matters.",
            ],
            "must_not_do": [
                "Do not strip, lstrip, or rstrip values used in rendered output.",
                "Do not reuse normalized lookup keys as display text.",
            ],
            "verification_gates": [
                "A source value with trailing whitespace plus ', ' must produce a visible space before the comma.",
                "Verify joined output character by character when delimiter spacing such as ' , ' matters.",
                "If expected output contains delimiter spacing such as ' , ', verify the raw source text explains it.",
            ],
            "fallback_on_mismatch": [
                "If delimiter spacing is wrong, reread raw source values with repr-style inspection and rebuild without stripping display text.",
            ],
            "scope_boundary": "Joined/display text where raw source whitespace affects visible output characters.",
        },
        "lookup_operation": {
            "trigger": "task wording such as add, place, map, transfer, fill, or get can mean arithmetic or lookup assignment.",
            "ordered_steps": [
                "Discover source table, destination table, and key columns from workbook evidence.",
                "Build candidate lookup mappings and snapshot existing target values before writing.",
                "Compare existing target values with looked-up source values before choosing the operation branch.",
                "Choose lookup-and-assign when existing target values already equal looked-up values or arithmetic would double correct values.",
                "Write only the intended target cells and verify already-correct rows remain correct.",
            ],
            "must_do": [
                "Disambiguate arithmetic add from lookup-and-assign before writing.",
                "Use workbook evidence from existing target values to choose the operation branch.",
                "Preserve or write the target's blank/zero convention explicitly.",
            ],
            "must_not_do": [
                "Do not perform arithmetic addition when existing target already equals the looked-up source value.",
                "Do not overwrite unrelated source table cells while resolving the operation branch.",
            ],
            "verification_gates": [
                "Rows where target already equals source must not be doubled.",
                "Blank-source or missing-source rows must match the target convention, such as zero versus blank.",
            ],
            "fallback_on_mismatch": [
                "If arithmetic and lookup assignment disagree, restore the snapshot and run the non-doubling branch unless explicit sum wording is present.",
            ],
            "scope_boundary": "Keyed lookup or placement tasks with ambiguous operation words; not explicit sum/total/increase-by arithmetic.",
        },
        "array_formula": {
            "trigger": "filtered lists, nth-match extraction, SMALL/IF/ROW, array formulas, or formula cache behavior affect graded cells.",
            "ordered_steps": [
                "Classify whether the graded deliverable requires live formula text or stable final values.",
                "For final-value SpreadsheetBench targets, compute filtered or nth-match values in Python and write literals.",
                "If live formulas are explicitly required, use row-relative index terms and valid formula ranges.",
                "Clear remainder target cells when the filtered result is shorter than the target range.",
                "Reopen and verify both the nonblank prefix and blank suffix.",
            ],
            "must_do": [
                "Default final-answer cells to Python-computed literals unless live formula behavior is explicitly graded.",
                "Verify filtered-list output positions after save/reopen.",
                "Clear stale values beyond the computed filtered list.",
            ],
            "must_not_do": [
                "Do not rely on Excel recalculation of newly written formulas for graded final values.",
                "Do not use static ROW(k:k) style indices when a per-row progressive index is required.",
            ],
            "verification_gates": [
                "Expected nonblank prefix values appear in the target cells after grading-style recalculation.",
                "Expected blank suffix cells remain blank.",
                "No newly written formula string is used when the deliverable is a final value.",
            ],
            "fallback_on_mismatch": [
                "If formula output is blank or shifted after reopen, compute the filtered list in Python and write literal values.",
            ],
            "scope_boundary": "Filtered-list or array-formula final outputs; live formula delivery only when explicitly required.",
        },
        "numeric_threshold": {
            "trigger": "floating point percentage, ratio, or threshold comparisons sit on exact boundary values.",
            "ordered_steps": [
                "Identify the exact threshold expression and boundary case.",
                "Avoid direct comparison against raw binary floating-point products.",
                "Use Decimal, integer scaling, rounded thresholds, or epsilon-tolerant comparison.",
                "Preserve the existing traversal, grouping, and target-range semantics.",
                "Verify boundary equality cases explicitly.",
            ],
            "must_do": [
                "Normalize numeric thresholds before comparison.",
                "Verify exact-boundary cases that were previously excluded or included incorrectly.",
            ],
            "must_not_do": [
                "Do not change source traversal, grouping order, or target cells while fixing numeric precision.",
                "Do not compare raw floating-point products directly at exact thresholds.",
            ],
            "verification_gates": [
                "Boundary equality cases pass with Decimal, integer scaling, rounding, or epsilon.",
                "Only the threshold comparator changed; neighboring workbook behavior remains in scope.",
            ],
            "fallback_on_mismatch": [
                "If rounding still misses boundary equality, switch to Decimal or integer scaling.",
            ],
            "scope_boundary": "Numeric percentage or ratio threshold comparisons where exact boundary equality matters.",
        },
    }
    return templates.get(family, {
        "trigger": "current diagnosis requires an ordered mechanism-specific patch.",
        "ordered_steps": [
            "Match the source-backed mechanism to the current diagnosis.",
            "Apply the source mechanism only inside the target scope.",
            "Verify workbook output before broadening the rule.",
        ],
        "must_do": ["Keep the remedy scoped to the current mechanism."],
        "must_not_do": ["Do not generalize beyond the source-backed mechanism."],
        "verification_gates": ["Verify target cells and guard against neighboring anchor regressions."],
        "fallback_on_mismatch": ["Ignore the workflow if source evidence conflicts with current diagnosis."],
        "scope_boundary": "Current target mechanism only.",
    })


def _workflow_source_units_for_family(
    units: list[dict[str, Any]],
    family: str,
) -> list[dict[str, Any]]:
    source_units = [
        unit for unit in units
        if unit.get("source_type") != "diagnosis_derived"
    ]
    if family == "numeric_threshold":
        return [
            unit for unit in source_units
            if _has_numeric_threshold_mechanism(_unit_text(unit))
        ]
    return [
        unit for unit in source_units
        if _source_satisfies_required_families(_unit_text(unit), {family})
    ]


def _workflow_contracts_for_target(
    *,
    anchor: str,
    target: Any,
    query_text: str,
    units: list[dict[str, Any]],
    created_iteration: int,
    existing_ids: set[str],
) -> list[dict[str, Any]]:
    workflows: list[dict[str, Any]] = []
    for family in _workflow_families_for_context(query_text):
        source_units = _workflow_source_units_for_family(units, family)
        if not source_units:
            continue
        source_unit_ids = [
            str(unit.get("unit_id") or "")
            for unit in source_units
            if unit.get("unit_id")
        ]
        if not source_unit_ids:
            continue
        template = _workflow_steps_for_family(family)
        workflow_seed = f"{anchor}\n{family}\n" + "\n".join(source_unit_ids)
        source_hash = hashlib.sha256(workflow_seed.encode("utf-8")).hexdigest()
        workflow_id = f"{_slug(anchor)}.workflow.{family}.{source_hash[:8]}"
        if workflow_id in existing_ids:
            continue
        workflows.append(
            {
                "unit_id": workflow_id,
                "workflow_id": workflow_id,
                "anchor": anchor,
                "source_type": "workflow_contract",
                "source_path": f"workflow://{_slug(anchor)}/{family}",
                "source_hash": source_hash,
                "source_unit_ids": source_unit_ids,
                "source_excerpt": f"Workflow contract synthesized from {len(source_unit_ids)} source-backed unit(s).",
                "mechanism_families": [family],
                "trigger": template["trigger"],
                "ordered_steps": list(template["ordered_steps"]),
                "must_do": list(template["must_do"]),
                "must_not_do": list(template["must_not_do"]),
                "verification_gates": list(template["verification_gates"]),
                "fallback_on_mismatch": list(template["fallback_on_mismatch"]),
                "scope_boundary": _sanitize_unit_text(str(template["scope_boundary"])),
                "target_scope_boundary": _sanitize_unit_text(_target_scope_boundary(target, query_text)),
                "patcher_contract": "Rewrite or create the anchor L3 reference with these ordered MUST/FORBID/VERIFY gates.",
                "confidence": round(min(0.97, max(_unit_confidence(unit) for unit in source_units) + 0.04), 2),
                "unit_quality_score": 0.98,
                "created_iteration": created_iteration,
                "dynamic": True,
                "requires_validation": True,
            }
        )
    return workflows


def extract_units_for_target(
    *,
    corpus_dir: Path,
    dynamic_index_path: Path,
    dynamic_units_path: Path,
    dynamic_anchor_dir: Path,
    log_path: Path,
    target: Any,
    context_text: str = "",
    diagnosis_evidence_root_path: Path | None = None,
    created_iteration: int = 0,
    min_relevance: int = 3,
    max_new_units: int = 5,
) -> dict[str, Any]:
    """Extract source-backed units for one target from the external corpus."""
    anchor = _target_anchor(target)
    raw_mechanism_evidence = _raw_mechanism_evidence_text(
        target=target,
        diagnosis_evidence_root_path=diagnosis_evidence_root_path,
    )
    query_text = _target_mechanism_text(target, raw_mechanism_evidence)
    query_terms = _relevance_terms(query_text)
    query_phrases = _mechanism_phrases(query_text)
    requires_numeric_source = _has_numeric_threshold_mechanism(query_text)
    required_source_families = _required_source_mechanism_families(query_text)
    if not corpus_dir.exists():
        _append_jsonl(log_path, {"event": "corpus_missing", "anchor": anchor, "corpus_dir": str(corpus_dir)})
        return {"anchor": anchor, "new_unit_count": 0, "new_workflow_count": 0, "reason": "corpus_missing"}

    index = _read_json(dynamic_index_path)
    existing_hashes = {str(unit.get("source_hash") or "") for unit in index.get("units", [])}
    existing_ids = {str(unit.get("unit_id") or "") for unit in index.get("units", [])}
    existing_workflow_ids = {
        str(workflow.get("unit_id") or workflow.get("workflow_id") or "")
        for workflow in index.get("workflow_units", [])
    }
    new_units: list[dict[str, Any]] = []

    for rel, text in _read_markdown_files(corpus_dir).items():
        for line in text.splitlines():
            clean = _clean_source_line(line)
            if len(clean) < 35 or len(clean) > 260:
                continue
            source_hash = _source_hash(rel, clean)
            if source_hash in existing_hashes:
                continue
            if _LEAK_RE.search(clean):
                _append_jsonl(
                    log_path,
                    {
                        "event": "discarded_leakage",
                        "anchor": anchor,
                        "source_path": rel,
                        "source_hash": source_hash,
                    },
                )
                continue
            if _NON_ACTIONABLE_RE.search(clean):
                _append_jsonl(
                    log_path,
                    {
                        "event": "discarded_non_actionable",
                        "anchor": anchor,
                        "source_path": rel,
                        "source_hash": source_hash,
                    },
                )
                continue
            if _WEAK_ARTIFACT_CHECK_RE.search(clean):
                _append_jsonl(
                    log_path,
                    {
                        "event": "discarded_weak_artifact_check",
                        "anchor": anchor,
                        "source_path": rel,
                        "source_hash": source_hash,
                    },
                )
                continue
            relevance_details = _line_relevance_details(clean, query_terms, query_phrases)
            relevance = relevance_details["score"]
            if not _source_matches_anchor_requirement(anchor, clean):
                continue
            if requires_numeric_source and not _has_numeric_threshold_mechanism(clean):
                continue
            if not _source_satisfies_required_families(clean, required_source_families):
                continue
            if not _is_source_mechanism_match(relevance_details) or relevance < min_relevance:
                continue
            unit_id = f"{_slug(anchor)}-{source_hash[:10]}"
            if unit_id in existing_ids:
                continue
            confidence = _unit_confidence_from_relevance(relevance_details)
            preserve_instruction = _preserve_existing_scope_instruction(target, raw_mechanism_evidence)
            action_protocol = (
                "Use the source excerpt as a mechanism reference, then adapt it to the current diagnosis and target scope."
            )
            if preserve_instruction:
                action_protocol = f"{action_protocol} {preserve_instruction}"
            unit = {
                "unit_id": unit_id,
                "anchor": anchor,
                "source_path": rel,
                "source_type": "external_source",
                "source_hash": source_hash,
                "source_excerpt": clean,
                "trigger": f"current diagnosis matches {_target_label(target)}",
                "decision_rule": clean,
                "action_protocol": action_protocol,
                "verification": "Verify the workbook output after applying this mechanism.",
                "fallback": "Ignore this unit if it conflicts with current task evidence.",
                "scope_boundary": _source_scope_boundary(clean),
                "target_scope_boundary": _target_scope_boundary(target, raw_mechanism_evidence),
                "conflict_filter": (
                    "Ignore this unit if its source excerpt does not match the current mechanism phrases, target scope, "
                    "or workbook evidence."
                ),
                "confidence": confidence,
                "extraction_reason": (
                    f"relevance={relevance};"
                    f"token_hits={relevance_details['token_hits']};"
                    f"phrase_hits={relevance_details['phrase_hits']}"
                ),
                "created_iteration": created_iteration,
                "dynamic": True,
                "requires_validation": True,
            }
            new_units.append(unit)
            existing_hashes.add(source_hash)
            existing_ids.add(unit_id)
            if len(new_units) >= max_new_units:
                break
        if len(new_units) >= max_new_units:
            break

    if not new_units:
        diagnosis_unit = _diagnosis_derived_unit(
            anchor=anchor,
            target=target,
            context_text=raw_mechanism_evidence,
            created_iteration=created_iteration,
        )
        if diagnosis_unit is None:
            _append_jsonl(log_path, {"event": "no_source_backed_units_found", "anchor": anchor})
            return {"anchor": anchor, "new_unit_count": 0, "new_workflow_count": 0, "reason": "no_source_backed_units_found"}
        if diagnosis_unit["unit_id"] in existing_ids:
            _append_jsonl(
                log_path,
                {
                    "event": "diagnosis_derived_unit_already_exists",
                    "anchor": anchor,
                    "unit_id": diagnosis_unit["unit_id"],
                },
            )
            return {
                "anchor": anchor,
                "new_unit_count": 0,
                "new_workflow_count": 0,
                "reason": "diagnosis_derived_unit_already_exists",
            }
        new_units.append(diagnosis_unit)

    index.setdefault("units", []).extend(new_units)
    anchor_units_for_workflow = [
        unit
        for unit in index.get("units", [])
        if unit.get("anchor") == anchor
    ]
    new_workflows = _workflow_contracts_for_target(
        anchor=anchor,
        target=target,
        query_text=query_text,
        units=anchor_units_for_workflow,
        created_iteration=created_iteration,
        existing_ids=existing_workflow_ids,
    )
    index.setdefault("workflow_units", []).extend(new_workflows)
    anchor_path = dynamic_anchor_dir / f"{_slug(anchor)}.md"
    unit_ids = [
        unit["unit_id"]
        for unit in index["units"]
        if unit.get("anchor") == anchor and unit.get("unit_id")
    ]
    for workflow in index.get("workflow_units", []):
        if workflow.get("anchor") == anchor and workflow.get("unit_id") not in unit_ids:
            unit_ids.append(workflow["unit_id"])
    meta = _anchor_meta(
        anchor=anchor,
        target=target,
        unit_ids=unit_ids,
        dynamic_anchor_path=anchor_path,
        query_terms=query_terms,
    )
    index.setdefault("anchors", {})
    if anchor in index["anchors"]:
        index["anchors"][anchor] = _merge_anchor_meta(index["anchors"][anchor], meta)
    else:
        index["anchors"][anchor] = meta
    _write_json(dynamic_index_path, index)
    for unit in new_units:
        _append_jsonl(dynamic_units_path, unit)
        _append_jsonl(
            log_path,
            {
                "event": "unit_extracted",
                "anchor": anchor,
                "unit_id": unit["unit_id"],
                "source_path": unit["source_path"],
                "source_hash": unit["source_hash"],
                "source_type": unit.get("source_type", "external_source"),
            },
        )
    for workflow in new_workflows:
        _append_jsonl(
            log_path,
            {
                "event": "workflow_unit_synthesized",
                "anchor": anchor,
                "workflow_id": workflow["workflow_id"],
                "mechanism_families": workflow.get("mechanism_families") or [],
                "source_unit_ids": workflow.get("source_unit_ids") or [],
            },
        )
    anchor_units = [unit for unit in index["units"] if unit.get("anchor") == anchor]
    _write_anchor_context(anchor_path, anchor=anchor, meta=index["anchors"][anchor], units=anchor_units)
    return {
        "anchor": anchor,
        "new_unit_count": len(new_units),
        "new_workflow_count": len(new_workflows),
        "new_unit_ids": [unit["unit_id"] for unit in new_units],
        "new_workflow_ids": [
            str(workflow.get("unit_id") or workflow.get("workflow_id") or "")
            for workflow in new_workflows
        ],
        "dynamic_index_path": str(dynamic_index_path),
        "dynamic_units_path": str(dynamic_units_path),
        "dynamic_anchor_path": str(anchor_path),
        "reason": (
            "diagnosis_derived_unit_created"
            if any(unit.get("source_type") == "diagnosis_derived" for unit in new_units)
            else "source_backed_units_extracted"
        ),
        "raw_mechanism_evidence_used": bool(raw_mechanism_evidence),
    }

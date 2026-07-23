"""Shared SpreadsheetBench formula/literal boundary helpers."""

from __future__ import annotations

import re


EXPLICIT_LIVE_FORMULA_RE = re.compile(
    r"\b(?:must\s+(?:remain|stay|be)\s+(?:a\s+)?formula|"
    r"formula\s+(?:text|string)\s+(?:as|is|must|should|in)|"
    r"(?:grader|evaluator|test|assessment)\s+(?:will\s+)?(?:inspect|check|grade|read)s?\s+"
    r"(?:the\s+)?formula(?:\s+text|\s+string)?|"
    r"formula(?:\s+text|\s+string)?\s+(?:is|as)\s+the\s+(?:graded\s+)?(?:artifact|deliverable|answer)|"
    r"live\s+formula\s+(?:artifact|deliverable|answer))\b",
    re.IGNORECASE,
)

STRONG_LITERAL_OUTPUT_RE = re.compile(
    r"(?:data_only\s*=\s*true|data[_ -]?only\s+readback|grader\s+reads?\s+"
    r"(?:with\s+)?data_only|openpyxl\s+(?:does\s+not|cannot)\s+"
    r"(?:evaluate|calculate)|returns?\s+none\s+for\s+(?:any\s+)?formula|"
    r"formula\s+cells?\s+(?:read|reads|return|returns)\s+(?:as\s+)?"
    r"(?:none|empty)|no\s+cached\s+(?:computed\s+)?values?|"
    r"write\s+(?:the\s+)?(?:computed\s+)?literal|saved\s+literal|"
    r"literal\s+(?:computed\s+)?(?:value|values|result|results)|"
    r"compute\s+(?:the\s+)?(?:required\s+)?(?:value|values|result|results)"
    r"\s+in\s+python)",
    re.IGNORECASE,
)


def has_explicit_live_formula_signal(context: str) -> bool:
    """Return whether context truly requires delivered workbook formulas.

    SpreadsheetBench prompts often use the word "formula" while the grader
    checks saved concrete values.  Plain wording such as "write a formula",
    "create a formula", "with Formula", or "lookup formula" is not sufficient
    unless paired with grader-level evidence that formula text itself is the
    delivered artifact.  Interactive spreadsheet wording such as drag/fill,
    recalculation, relative references, or Excel-version compatibility is not
    sufficient by itself for SpreadsheetBench routing.
    """
    return bool(EXPLICIT_LIVE_FORMULA_RE.search(context or ""))


def has_strong_literal_output_signal(context: str) -> bool:
    """Return whether diagnosis evidence strongly favors saved literal output.

    This is intentionally stronger than "the prompt mentions formulas".  It is
    meant for optimizer-side routing: when the diagnosis already says the
    grader/readback uses ``data_only=True`` or openpyxl cannot compute cached
    formula values, the repair target should remain the formula-vs-literal
    boundary even if the task surface text contains "create a formula".
    """
    return bool(STRONG_LITERAL_OUTPUT_RE.search(context or ""))

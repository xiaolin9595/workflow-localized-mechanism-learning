import json
from pathlib import Path

from external_skills.meta_synthesis import (
    build_external_meta_synthesis_input,
    distill_external_meta_supplement,
    sanitize_external_meta_supplement,
    validate_external_meta_supplement,
)
from prompts.external_skill_meta_synthesis import EXTERNAL_SKILL_META_SYNTHESIS_PROMPT


VALID_SUPPLEMENT = """\
## External Skill-Derived Task-Family Rules

### Recurring Skill Mechanisms

- Strong SpreadsheetBench skills first bind the task to workbook evidence:
  sheets, headers, table boundaries, intended answer areas, and existing
  formulas.
- Formula and literal-value handling should be expressed as a decision boundary
  with a save-and-reopen check.

### Cross-Cutting SpreadsheetBench Skill Shape

- L2 stays short and names the workflow plus reference triggers.
- L3 references carry implementation sketches, runtime branches, readback
  checks, fallback behavior, and scope boundaries.

### Do Not Absorb From External Skills

- Do not absorb source excerpts verbatim or one-off workbook tricks.
- Do not turn narrow examples into broad rules.
"""


def test_external_meta_synthesis_prompt_forbids_requested_fields() -> None:
    prompt = EXTERNAL_SKILL_META_SYNTHESIS_PROMPT

    assert "Do not output fields named source_support, recommended_location, or risk." in prompt
    assert "Required output shape" in prompt
    assert "## External Skill-Derived Task-Family Rules" in prompt
    assert "distilled synthesis input" in prompt
    assert "task-specific cell/range literal" in prompt
    assert "Do not include example coordinates even in safety warnings" in prompt


def test_external_meta_supplement_validator_accepts_task_family_rules() -> None:
    assert validate_external_meta_supplement(VALID_SUPPLEMENT) == []


def test_external_meta_supplement_validator_rejects_forbidden_fields() -> None:
    bad = VALID_SUPPLEMENT + "\nsource_support: skill_a.md\n"

    assert "forbidden_field" in validate_external_meta_supplement(bad)


def test_external_meta_supplement_validator_rejects_leakage_and_coordinates() -> None:
    assert "leakage_pattern" in validate_external_meta_supplement(
        VALID_SUPPLEMENT + "\n- exact trace: expected=42\n"
    )
    assert "task_specific_coordinate" in validate_external_meta_supplement(
        VALID_SUPPLEMENT + "\n- write the answer to A1.\n"
    )


def test_external_meta_supplement_sanitizer_rewrites_safe_answer_material_terms() -> None:
    draft = (
        VALID_SUPPLEMENT
        + "\n- Do not absorb gold answer material, expected output sheets, "
        "or ground-truth references into durable rules.\n"
        "- Avoid expected/got comparison traces.\n"
        "- Exclude got output and actual values from task-family rules.\n"
        "- Skill rules describe how to compute, not what the answer is.\n"
    )

    sanitized, rewrites = sanitize_external_meta_supplement(draft)

    assert rewrites
    assert "gold" not in sanitized.lower()
    assert "ground-truth" not in sanitized.lower()
    assert "expected output" not in sanitized.lower()
    assert "expected/got" not in sanitized.lower()
    assert "got output" not in sanitized.lower()
    assert "actual values" not in sanitized.lower()
    assert "what the answer is" not in sanitized.lower()
    assert validate_external_meta_supplement(sanitized) == []


def test_external_meta_supplement_sanitizer_keeps_hard_trace_leaks_rejected() -> None:
    sanitized, _rewrites = sanitize_external_meta_supplement(
        VALID_SUPPLEMENT + "\n- exact trace: expected=42 got=0\n"
    )

    assert "leakage_pattern" in validate_external_meta_supplement(sanitized)


def test_external_meta_supplement_sanitizer_rewrites_coordinate_safety_examples() -> None:
    draft = (
        VALID_SUPPLEMENT
        + "\n- Do not include concrete task coordinates such as C1:K6 or A:B.\n"
        "- Exclude task-specific cell examples like D12:F14 from durable rules.\n"
        '- Exact-answer comparison traces such as "cell B2 should equal 42" '
        "are single-task evidence, not durable rules.\n"
    )

    sanitized, rewrites = sanitize_external_meta_supplement(draft)

    assert "safety_coordinate_examples" in rewrites
    assert "C1:K6" not in sanitized
    assert "A:B" not in sanitized
    assert "D12:F14" not in sanitized
    assert "B2" not in sanitized
    assert validate_external_meta_supplement(sanitized) == []


def test_external_meta_supplement_sanitizer_keeps_actionable_coordinates_rejected() -> None:
    sanitized, _rewrites = sanitize_external_meta_supplement(
        VALID_SUPPLEMENT + "\n- Write the result to C1:K6.\n"
    )

    assert "task_specific_coordinate" in validate_external_meta_supplement(sanitized)


def test_external_meta_supplement_validator_rejects_module_instructions() -> None:
    bad = VALID_SUPPLEMENT + "\nPatcher: update the current anchor.\n"

    assert "optimizer_module_instruction" in validate_external_meta_supplement(bad)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_external_meta_supplement_distillation_generalizes_rejected_examples() -> None:
    draft = (
        VALID_SUPPLEMENT
        + "\n- Concrete task-specific cell/range coordinates such as `A1`, "
        "`Sheet2!B3:D10`, or row 14 must not become rules.\n"
        "- Exact-answer comparison traces such as expected=42 got=0 are evidence only.\n"
        "- Do not preserve task 48365 as policy text.\n"
    )

    sanitized, _ = sanitize_external_meta_supplement(draft)
    assert validate_external_meta_supplement(sanitized)

    distilled, rewrites = distill_external_meta_supplement(sanitized)

    assert rewrites
    assert "A1" not in distilled
    assert "B3:D10" not in distilled
    assert "row 14" not in distilled.lower()
    assert "task 48365" not in distilled.lower()
    assert "expected=42" not in distilled
    assert "got=0" not in distilled
    assert validate_external_meta_supplement(distilled) == []


def test_external_meta_synthesis_input_excludes_source_excerpts(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "formula-vs-literal-output": {
                        "title": "Formula vs Literal Output",
                        "trigger": "graded cells may contain formulas.",
                        "decision": "Compute saved literal values.",
                        "verification": "Reopen checked cells.",
                        "fallback": "Overwrite residual formulas with literals.",
                    }
                },
                "units": [
                    {
                        "unit_id": "u1",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.9,
                        "source_excerpt": "write A1 and expected=42",
                        "source_path": "external/source.md",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    payload = build_external_meta_synthesis_input(
        index_path,
        output_md_path=tmp_path / "input.md",
        output_json_path=tmp_path / "input.json",
    )
    text = (tmp_path / "input.md").read_text(encoding="utf-8")
    raw = (tmp_path / "input.json").read_text(encoding="utf-8")

    assert payload["anchors"][0]["source_unit_count"] == 1
    assert "source_excerpt" in payload["excluded_fields"]
    assert "write A1" not in text
    assert "expected=42" not in text
    assert "external/source.md" not in raw


def test_external_meta_synthesis_input_carries_quality_summary_without_excerpts(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "aggregation-order-preservation": {
                        "title": "Aggregation Order Preservation",
                        "trigger": "records must be counted in source order.",
                        "decision": "Preserve source order while aggregating.",
                        "verification": "Compare output order to workbook order.",
                        "fallback": "Rebuild from explicit source order.",
                    }
                },
                "units": [
                    {
                        "unit_id": "u1",
                        "anchor": "aggregation-order-preservation",
                        "confidence": 0.8,
                        "unit_quality_score": 0.91,
                        "source_excerpt": "task-specific coordinate A1 must not appear",
                        "source_path": "external/source.md",
                    },
                    {
                        "unit_id": "u2",
                        "anchor": "aggregation-order-preservation",
                        "confidence": 0.7,
                        "unit_quality_score": 0.81,
                        "source_excerpt": "expected=42 must not appear",
                        "source_path": "external/source.md",
                    },
                ],
                "canonical_units": [
                    {
                        "unit_id": "aggregation-order-preservation.canonical.1",
                        "anchor": "aggregation-order-preservation",
                        "unit_quality_score": 0.93,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    payload = build_external_meta_synthesis_input(
        index_path,
        output_md_path=tmp_path / "input.md",
        output_json_path=tmp_path / "input.json",
    )
    row = payload["anchors"][0]
    text = (tmp_path / "input.md").read_text(encoding="utf-8")
    raw = (tmp_path / "input.json").read_text(encoding="utf-8")

    assert row["canonical_unit_count"] == 1
    assert row["avg_unit_quality"] == 0.86
    assert "- canonical units: 1" in text
    assert "- average unit quality: 0.86" in text
    assert "A1" not in text
    assert "expected=42" not in text
    assert "task-specific coordinate A1" not in raw
    assert "expected=42" not in raw
    assert "external/source.md" not in raw

import json
from pathlib import Path

from external_skills.dynamic_extractor import (
    assess_unit_coverage,
    extract_units_for_target,
    load_combined_knowledge_index,
)


def _write_index(
    path: Path,
    *,
    anchor: str = "known-anchor",
    units: list[dict] | None = None,
) -> Path:
    units = units if units is not None else []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "anchors": {
                    anchor: {
                        "title": "Known Anchor",
                        "trigger": "known trigger",
                        "decision": "known decision",
                        "verification": "known verification",
                        "fallback": "known fallback",
                        "keywords": "known anchor workbook",
                        "context_path": str(path.parent / "anchors" / f"{anchor}.md"),
                        "unit_ids": [unit["unit_id"] for unit in units],
                    }
                },
                "units": units,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def _target(anchor: str = "structural-row-deletion") -> dict:
    return {
        "pattern_id": "structural-row-deletion-over-merged-cells",
        "label": "Structural row deletion over merged cells",
        "anchor": anchor,
        "evidence": [
            "Use worksheet row deletion APIs instead of clearing merged cells.",
            "SCOPE_BOUNDARY: row deletion in workbooks with merged cells.",
        ],
    }


def test_assess_unit_coverage_flags_missing_anchor(tmp_path: Path) -> None:
    static_index = _write_index(tmp_path / "knowledge_index.json")
    coverage = assess_unit_coverage(
        static_index_path=static_index,
        dynamic_index_path=tmp_path / "dynamic_knowledge_index.json",
        outcomes_path=None,
        target=_target(anchor="missing-anchor"),
        context_text="Structural row deletion over merged cells",
        min_units=2,
        min_confidence=0.6,
    )
    assert coverage["sufficient"] is False
    assert coverage["reason"] == "anchor_missing"


def test_assess_unit_coverage_requires_two_selected_units(tmp_path: Path) -> None:
    units = [
        {
            "unit_id": "known-anchor-001",
            "anchor": "known-anchor",
            "confidence": 0.9,
            "source_excerpt": "Known anchor workbook row deletion guidance.",
        }
    ]
    static_index = _write_index(tmp_path / "knowledge_index.json", units=units)
    coverage = assess_unit_coverage(
        static_index_path=static_index,
        dynamic_index_path=tmp_path / "dynamic_knowledge_index.json",
        outcomes_path=None,
        target=_target(anchor="known-anchor"),
        context_text="known anchor workbook row deletion",
        min_units=2,
        min_confidence=0.6,
    )
    assert coverage["sufficient"] is False
    assert coverage["reason"] == "insufficient_selected_units"
    assert coverage["selected_unit_count"] == 1


def test_assess_unit_coverage_flags_scope_mismatch(tmp_path: Path) -> None:
    units = [
        {
            "unit_id": "known-anchor-001",
            "anchor": "known-anchor",
            "confidence": 0.9,
            "source_excerpt": "Known anchor workbook formula preservation guidance.",
            "scope_boundary": "SCOPE_BOUNDARY: formula-only tasks where formulas must remain editable.",
        },
        {
            "unit_id": "known-anchor-002",
            "anchor": "known-anchor",
            "confidence": 0.8,
            "source_excerpt": "Known anchor workbook formula verification guidance.",
            "scope_boundary": "SCOPE_BOUNDARY: formula preservation tasks with editable references.",
        },
    ]
    static_index = _write_index(tmp_path / "knowledge_index.json", units=units)
    coverage = assess_unit_coverage(
        static_index_path=static_index,
        dynamic_index_path=tmp_path / "dynamic_knowledge_index.json",
        outcomes_path=None,
        target=_target(anchor="known-anchor"),
        context_text="known anchor workbook row deletion",
        min_units=2,
        min_confidence=0.6,
    )
    assert coverage["sufficient"] is False
    assert coverage["reason"] == "scope_mismatch"
    assert coverage["selected_unit_count"] == 2


def test_assess_unit_coverage_ignores_plain_evidence_without_scope_boundary(tmp_path: Path) -> None:
    units = [
        {
            "unit_id": "known-anchor-001",
            "anchor": "known-anchor",
            "confidence": 0.9,
            "source_excerpt": "Known anchor workbook row deletion guidance.",
            "scope_boundary": "row deletion in workbooks with merged cells",
        },
        {
            "unit_id": "known-anchor-002",
            "anchor": "known-anchor",
            "confidence": 0.8,
            "source_excerpt": "Known anchor workbook merged cell guidance.",
            "scope_boundary": "row deletion in workbooks with merged cells",
        },
    ]
    static_index = _write_index(tmp_path / "knowledge_index.json", units=units)
    target = _target(anchor="known-anchor")
    target["evidence"] = ["Use worksheet row deletion APIs instead of clearing merged cells."]
    coverage = assess_unit_coverage(
        static_index_path=static_index,
        dynamic_index_path=tmp_path / "dynamic_knowledge_index.json",
        outcomes_path=None,
        target=target,
        context_text="known anchor workbook row deletion",
        min_units=2,
        min_confidence=0.6,
    )
    assert coverage["sufficient"] is True
    assert coverage["reason"] == "enough_units"


def test_assess_unit_coverage_rejects_units_without_target_mechanism(tmp_path: Path) -> None:
    units = [
        {
            "unit_id": "formula-vs-literal-output-001",
            "anchor": "formula-vs-literal-output",
            "confidence": 0.8,
            "source_excerpt": "If the task asks for final values, compute the value in Python and save the literal result.",
            "decision_rule": "Avoid leaving stale formula strings in graded answer cells.",
        },
        {
            "unit_id": "formula-vs-literal-output-002",
            "anchor": "formula-vs-literal-output",
            "confidence": 0.7,
            "source_excerpt": "Reopen the workbook and confirm checked cells do not contain residual formula strings.",
            "decision_rule": "Overwrite formula text with literal values when formulas are not requested.",
        },
    ]
    static_index = _write_index(
        tmp_path / "knowledge_index.json",
        anchor="formula-vs-literal-output",
        units=units,
    )
    target = {
        "pattern_id": "floating-point-threshold-off-by-epsilon",
        "label": "Floating-point threshold comparison without epsilon tolerance",
        "anchor": "formula-vs-literal-output",
        "evidence": [
            "GENERAL_PATTERN: percentage threshold comparison uses floating point multiplication without rounding or epsilon tolerance.",
            "CORRECT_GENERAL_APPROACH: Use round(reference * factor, 9), Decimal, epsilon tolerance, or integer scaling.",
            "SCOPE_BOUNDARY: percentage threshold comparisons where equality at exact numeric boundaries matters.",
        ],
    }
    coverage = assess_unit_coverage(
        static_index_path=static_index,
        dynamic_index_path=tmp_path / "dynamic_knowledge_index.json",
        outcomes_path=None,
        target=target,
        context_text="floating point threshold comparison epsilon round Decimal integer scaling",
        min_units=2,
        min_confidence=0.6,
    )
    assert coverage["sufficient"] is False
    assert coverage["reason"] == "mechanism_mismatch"
    assert coverage["selected_unit_count"] == 2
    assert "floating" in coverage["missing_mechanism_terms"]
    assert "epsilon" in coverage["missing_mechanism_terms"]


def test_extract_units_for_target_writes_source_backed_dynamic_index(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "\n".join(
            [
                "For structural row deletion, use worksheet delete_rows instead of clearing merged cells.",
                "When merged cells are present, avoid assigning values into read-only MergedCell placeholders.",
                "Unsafe expected=42 got=0 gold answer must not become a unit.",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=_target(),
        context_text="structural row deletion merged cells delete_rows",
        created_iteration=3,
        min_relevance=3,
        max_new_units=5,
    )
    assert report["new_unit_count"] == 2
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    assert "structural-row-deletion" in index["anchors"]
    assert len(index["units"]) == 2
    assert all(unit["dynamic"] is True for unit in index["units"])
    assert all(unit["source_path"] == "skill.md" for unit in index["units"])
    assert all(unit.get("source_hash") for unit in index["units"])
    assert all(unit.get("action_protocol") for unit in index["units"])
    assert all(unit.get("conflict_filter") for unit in index["units"])
    assert all("ignore" in unit["conflict_filter"].lower() for unit in index["units"])
    assert all(unit.get("requires_validation") is True for unit in index["units"])
    assert "expected=42" not in json.dumps(index)
    assert (out_dir / "dynamic_anchors" / "structural-row-deletion.md").exists()


def test_extract_units_for_target_synthesizes_workflow_contract(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "raw-whitespace.md").write_text(
        "\n".join(
            [
                "When joining labels with commas, preserve trailing whitespace and do not strip raw header text before delimiter rendering.",
                "Verify joined text character by character when delimiter spacing depends on raw cell whitespace.",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "raw-whitespace-comma-join",
        "label": "Raw whitespace comma join formatting",
        "anchor": "matching-normalization",
        "evidence": [
            "GENERAL_PATTERN: whitespace format mismatch in comma joins.",
            "WRONG_APPROACH: stripped trailing whitespace before joining labels with a delimiter.",
            "CORRECT_GENERAL_APPROACH: preserve raw header whitespace for display output.",
            "SCOPE_BOUNDARY: joined display text where raw header whitespace affects delimiter characters.",
        ],
    }

    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="whitespace comma join strip trailing delimiter raw header display",
        created_iteration=4,
        min_relevance=3,
        max_new_units=5,
    )

    assert report["new_unit_count"] >= 1
    assert report["new_workflow_count"] == 1
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    workflow = index["workflow_units"][0]
    assert workflow["source_type"] == "workflow_contract"
    assert workflow["anchor"] == "matching-normalization"
    assert workflow["mechanism_families"] == ["text_formatting"]
    assert workflow["source_unit_ids"]
    assert workflow["must_do"]
    assert workflow["must_not_do"]
    assert workflow["verification_gates"]
    assert "strip" in " ".join(workflow["must_not_do"]).lower()
    assert "character" in " ".join(workflow["verification_gates"]).lower()


def test_extract_units_for_target_skips_non_actionable_template_lines(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "anchor.md").write_text(
        "\n".join(
            [
                "No source-backed units found; use only the canonical mechanism contract.",
                "When merged cells are present, use worksheet delete_rows instead of clearing read-only MergedCell placeholders.",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=_target(anchor="merged-cell-safe-row-deletion"),
        context_text="merged cells worksheet delete_rows read-only MergedCell placeholders",
        created_iteration=1,
        min_relevance=2,
        max_new_units=5,
    )
    assert report["new_unit_count"] == 1
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    assert len(index["units"]) == 1
    assert "No source-backed units found" not in json.dumps(index)
    assert "delete_rows" in index["units"][0]["source_excerpt"]


def test_extract_units_for_target_filters_generic_spreadsheet_lines(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "xlsx.md").write_text(
        "\n".join(
            [
                "Use 'openpyxl' to read and write .xlsx files.",
                "Cell indices are 1-based: ws.cell(row=1, column=1) points at A1.",
                "For sequential scans, after a match updates the running reference, continue with the next value without skipping positions.",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "reference-update-boundary",
        "label": "After a match triggers a reference update and the counting loop skips the cell immediately after the hit.",
        "anchor": "target-range-hygiene",
        "evidence": [
            "GENERAL_PATTERN: after a match updates the reference, the next value must be checked without skipping.",
            "SCOPE_BOUNDARY: single-row sequential scan with a running reference updated after each match.",
        ],
    }
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="openpyxl workbook cell data row column file",
        created_iteration=1,
        min_relevance=2,
        max_new_units=5,
    )
    assert report["new_unit_count"] == 1
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    assert len(index["units"]) == 1
    unit = index["units"][0]
    assert "running reference" in unit["source_excerpt"]
    assert "openpyxl" not in unit["source_excerpt"].lower()
    assert "phrase_hits=" in unit["extraction_reason"]
    assert unit["confidence"] >= 0.8


def test_extract_units_for_target_prefers_skill_package_sources(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "docs").mkdir(parents=True)
    (corpus / "docs" / "noise.md").write_text(
        "For sequential scans, after a match updates the running reference, continue with the next value without skipping positions.\n",
        encoding="utf-8",
    )
    ref_dir = corpus / "run" / "skills" / "xlsx" / "references"
    ref_dir.mkdir(parents=True)
    (ref_dir / "scan-boundary.md").write_text(
        "For sequential scans, after a match updates the running reference, continue with the next value without skipping positions.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "reference-update-boundary",
        "label": "After a match triggers a reference update and the counting loop skips the cell immediately after the hit.",
        "anchor": "target-range-hygiene",
        "evidence": [
            "GENERAL_PATTERN: after a match updates the reference, the next value must be checked without skipping.",
            "SCOPE_BOUNDARY: single-row sequential scan with a running reference updated after each match.",
        ],
    }
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="single-row sequential scan running reference match updates next value",
        created_iteration=1,
        min_relevance=2,
        max_new_units=5,
    )
    assert report["new_unit_count"] == 1
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    assert index["units"][0]["source_path"] == "run/skills/xlsx/references/scan-boundary.md"


def test_extract_units_for_target_requires_source_mechanism_not_context_only(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "\n".join(
            [
                "For benchmark-style spreadsheet tasks, complete the workbook artifact before grading.",
                "When comparing percentage thresholds, use Decimal or epsilon tolerance to avoid floating point boundary misses.",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "numeric-threshold-floating-point-precision",
        "label": "Floating point precision in threshold comparison",
        "anchor": "openpyxl-api-pitfalls (or a new numeric-precision anchor)",
        "evidence": [
            "GENERAL_PATTERN: numeric-threshold-floating-point-precision",
            "WRONG_APPROACH: 100 * 1.10 became 110.00000000000001, so an exact boundary threshold comparison failed.",
            "SCOPE_BOUNDARY: percentage threshold comparisons where equality at exact numeric boundaries matters.",
        ],
    }
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="For benchmark-style spreadsheet tasks, complete the workbook artifact before grading.",
        created_iteration=2,
        min_relevance=3,
        max_new_units=5,
    )
    assert report["new_unit_count"] == 1
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    unit = index["units"][0]
    assert "floating point" in unit["source_excerpt"].lower()
    assert "benchmark-style" not in unit["source_excerpt"].lower()
    assert "100 * 1.10" not in unit["scope_boundary"]
    assert "target_scope_boundary" in unit


def test_extract_units_for_target_ignores_unrelated_full_inventory_numeric_context(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "For benchmark-style spreadsheet tasks, complete the workbook artifact before grading.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "lookup-merge-operation-confusion",
        "label": "lookup-merge-operation-confusion",
        "anchor": "lookup-merge",
        "task_ids": ["5835"],
        "evidence": [
            "GENERAL_PATTERN: the solver merged rows using the wrong lookup operation.",
            "SCOPE_BOUNDARY: lookup joins where each destination row needs one matching source record.",
        ],
    }
    unrelated_full_inventory = "\n".join(
        [
            "## Full target inventory",
            "Pattern 9: floating-point-threshold-off-by-epsilon",
            "Use Decimal, epsilon tolerance, round(reference * factor, 9), or integer scaling.",
            "SCOPE_BOUNDARY: percentage threshold comparisons at exact numeric boundaries.",
        ]
    )

    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text=unrelated_full_inventory,
        created_iteration=4,
        min_relevance=3,
        max_new_units=5,
    )

    assert report["new_unit_count"] == 0
    assert report["reason"] == "no_source_backed_units_found"
    assert not (out_dir / "dynamic_knowledge_index.json").exists()


def test_extract_units_for_target_rejects_table_ordering_excerpt_for_array_formula_target(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Treat the expected table as the definitive ordering guide; each row defines where the actual row should end up.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "small-if-row-k-array-formula-static-index",
        "label": (
            "Expected table mismatch caused by SMALL(IF(...), ROW(k:k)) array formula "
            "using a static row index rather than a relative output position."
        ),
        "anchor": "formula-vs-literal-output",
        "evidence": [
            "GENERAL_PATTERN: SMALL(IF(...), ROW(k:k)) array formula static index shifts output rows.",
            "SCOPE_BOUNDARY: live array formulas where ROW/INDEX/MATCH offsets control result positions.",
        ],
    }

    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="",
        created_iteration=4,
        min_relevance=3,
        max_new_units=5,
    )

    assert report["new_unit_count"] == 0
    assert report["reason"] == "no_source_backed_units_found"
    assert not (out_dir / "dynamic_knowledge_index.json").exists()


def test_extract_units_for_target_rejects_row_index_excerpt_for_array_formula_target(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "\n".join(
            [
                "key = (row[1], row[3]) # column index depends on your schema",
                "For array formulas, set ws.formula_attributes['B9:B10']={'t':'array','ref':'B9:B10'} when SMALL(IF(...), ROW(1:1)) drives header mapping.",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "array-formula-header-index-mapping",
        "label": "Array formula maps matching column indices to the wrong header.",
        "anchor": "openpyxl-api-pitfalls",
        "evidence": [
            "GENERAL_PATTERN: conditional array formula computes a column index but INDEX returns the wrong header.",
            "CORRECT_GENERAL_APPROACH: use openpyxl array formula attributes and align SMALL(IF(...), ROW(1:1)) offsets with header mapping.",
            "SCOPE_BOUNDARY: live array formulas where ROW/INDEX/MATCH offsets control displayed headers.",
        ],
    }

    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="",
        created_iteration=4,
        min_relevance=3,
        max_new_units=5,
    )

    assert report["new_unit_count"] == 1
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    assert len(index["units"]) == 1
    unit = index["units"][0]
    assert "formula_attributes" in unit["source_excerpt"]
    assert "row[1]" not in unit["source_excerpt"]


def test_assess_unit_coverage_requires_lookup_operation_disambiguation_terms(
    tmp_path: Path,
) -> None:
    units = [
        {
            "unit_id": "lookup-merge-001",
            "anchor": "lookup-merge",
            "confidence": 0.85,
            "source_excerpt": "Build a dictionary lookup from source keys to destination rows before merging sheets.",
            "decision_rule": "Use stable keys for lookup merge joins.",
        },
        {
            "unit_id": "lookup-merge-002",
            "anchor": "lookup-merge",
            "confidence": 0.8,
            "source_excerpt": "Verify each destination row has one matching source key before writing lookup values.",
            "decision_rule": "Avoid ambiguous duplicate keys in lookup merges.",
        },
    ]
    static_index = _write_index(
        tmp_path / "knowledge_index.json",
        anchor="lookup-merge",
        units=units,
    )
    target = {
        "pattern_id": "lookup-add-vs-assignment-operation",
        "label": "The task says add, but add means lookup-and-place assignment rather than arithmetic addition.",
        "anchor": "lookup-merge",
        "evidence": [
            "GENERAL_PATTERN: disambiguate add as arithmetic addition versus lookup-and-place assignment.",
            "WRONG_APPROACH: the patcher added the looked-up value to the existing cell instead of replacing it.",
            "SCOPE_BOUNDARY: lookup merges where add is colloquial placement, not explicit arithmetic sum.",
        ],
    }

    coverage = assess_unit_coverage(
        static_index_path=static_index,
        dynamic_index_path=tmp_path / "dynamic_knowledge_index.json",
        outcomes_path=None,
        target=target,
        context_text="lookup add arithmetic addition assignment replace lookup-and-place",
        min_units=2,
        min_confidence=0.6,
    )

    assert coverage["sufficient"] is False
    assert coverage["reason"] == "mechanism_mismatch"
    assert "lookup_operation" in coverage["missing_mechanism_families"]


def test_extract_units_for_target_can_create_sanitized_diagnosis_derived_unit(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "If the task asks for final values, compute the value in Python and save the literal result.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "task-51-12-floating-point-threshold",
        "label": "Floating-point threshold off-by-epsilon",
        "anchor": "formula-vs-literal-output",
        "evidence": [
            "LABEL: Floating-point threshold off-by-epsilon",
            "GENERAL_PATTERN: using direct multiplication reference * 1.10 for percentage threshold comparisons without rounding or epsilon tolerance.",
            "WRONG_APPROACH: The code compared C1 and B6 against expected answer=4 from task 51-12.",
            "CORRECT_GENERAL_APPROACH: Use round(reference * factor, 9), Decimal, epsilon tolerance, or integer scaling.",
            "SCOPE_BOUNDARY: percentage threshold comparisons where equality at exact numeric boundaries matters.",
        ],
    }
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="floating point threshold epsilon Decimal round",
        created_iteration=2,
        min_relevance=3,
        max_new_units=5,
    )
    assert report["new_unit_count"] == 1
    assert report["reason"] == "diagnosis_derived_unit_created"
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    unit = index["units"][0]
    assert unit["source_type"] == "diagnosis_derived"
    assert unit["requires_validation"] is True
    assert unit["confidence"] == 0.55
    assert "epsilon" in unit["action_protocol"]
    serialized = json.dumps(unit)
    assert "task-51-12" not in serialized
    assert "C1" not in serialized
    assert "B6" not in serialized
    assert "expected answer=4" not in serialized


def test_assess_unit_coverage_uses_raw_diagnosis_mechanism_evidence(tmp_path: Path) -> None:
    units = [
        {
            "unit_id": "aggregation-order-preservation-001",
            "anchor": "aggregation-order-preservation",
            "confidence": 0.9,
            "source_excerpt": "For sequential restart counts, update the reference and continue with the next ordered value.",
            "scope_boundary": "sequential threshold crossings with restart.",
        },
        {
            "unit_id": "aggregation-order-preservation-002",
            "anchor": "aggregation-order-preservation",
            "confidence": 0.8,
            "source_excerpt": "Avoid manual index double increments when scanning ordered values.",
            "scope_boundary": "sequential threshold crossings with restart.",
        },
    ]
    static_index = _write_index(
        tmp_path / "knowledge_index.json",
        anchor="aggregation-order-preservation",
        units=units,
    )
    iter_dir = tmp_path / "iter_2"
    diagnose_dir = iter_dir / "diagnose_51-12"
    diagnose_dir.mkdir(parents=True)
    (diagnose_dir / "diagnosis.jsonl").write_text(
        "\n".join(
            [
                '{"event":"message","content":{"text":"threshold=110.00000000000001 made C1=110 fail; floating point artifact at equality boundary."}}',
                '{"event":"message","content":{"text":"Correct repair is Decimal arithmetic, epsilon tolerance, rounding, or integer scaling for percentage threshold comparisons."}}',
            ]
        ),
        encoding="utf-8",
    )
    target = {
        "pattern_id": "off-by-one-restart-count",
        "label": "Off-by-one accumulation error",
        "anchor": "aggregation-order-preservation",
        "task_ids": ["51-12"],
        "evidence": [
            "GENERAL_PATTERN: restart loop missed one qualifying cell.",
            "SCOPE_BOUNDARY: sequential threshold crossings with restart.",
        ],
    }
    coverage = assess_unit_coverage(
        static_index_path=static_index,
        dynamic_index_path=tmp_path / "dynamic_knowledge_index.json",
        outcomes_path=None,
        target=target,
        context_text="restart loop off by one",
        diagnosis_evidence_root_path=iter_dir,
        min_units=2,
        min_confidence=0.6,
    )
    assert coverage["sufficient"] is False
    assert coverage["reason"] == "mechanism_mismatch"
    assert coverage["raw_mechanism_evidence_used"] is True
    assert {"floating", "threshold", "decimal", "integer"} <= set(coverage["target_mechanism_terms"])


def test_extract_units_for_target_uses_raw_diagnosis_for_provisional_unit(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "For sequential restart counts, update the reference and continue with the next ordered value.\n",
        encoding="utf-8",
    )
    iter_dir = tmp_path / "iter_2"
    diagnose_dir = iter_dir / "diagnose_51-12"
    diagnose_dir.mkdir(parents=True)
    (diagnose_dir / "diagnosis.jsonl").write_text(
        "\n".join(
            [
                '{"event":"message","content":{"text":"100 * 1.10 = 110.00000000000001; C1=110 fails because of a floating point threshold boundary artifact."}}',
                '{"event":"message","content":{"text":"Use round(reference * factor, 9), Decimal, epsilon tolerance, or integer scaling for percentage threshold comparisons."}}',
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "off-by-one-restart-count",
        "label": "Off-by-one accumulation error",
        "anchor": "aggregation-order-preservation",
        "task_ids": ["51-12"],
        "evidence": [
            "GENERAL_PATTERN: restart loop missed one qualifying cell.",
            "SCOPE_BOUNDARY: sequential threshold crossings with restart.",
        ],
    }
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="restart loop off by one",
        diagnosis_evidence_root_path=iter_dir,
        created_iteration=2,
        min_relevance=3,
        max_new_units=5,
    )
    assert report["new_unit_count"] == 1
    assert report["reason"] == "diagnosis_derived_unit_created"
    assert report["raw_mechanism_evidence_used"] is True
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    unit = index["units"][0]
    assert unit["source_type"] == "diagnosis_derived"
    assert unit["requires_validation"] is True
    assert "Decimal" in unit["action_protocol"]
    serialized = json.dumps(unit)
    assert "51-12" not in serialized
    assert "C1" not in serialized


def test_diagnosis_derived_numeric_unit_preserves_existing_restart_scope(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "For sequential restart counts, update the reference and continue with the next ordered value.\n",
        encoding="utf-8",
    )
    iter_dir = tmp_path / "iter_2"
    diagnose_dir = iter_dir / "diagnose_51-12"
    diagnose_dir.mkdir(parents=True)
    (diagnose_dir / "diagnosis.jsonl").write_text(
        "\n".join(
            [
                '{"event":"message","content":{"text":"100 * 1.10 = 110.00000000000001; C1=110 fails because of a floating point threshold boundary artifact."}}',
                '{"event":"message","content":{"text":"Use round(reference * factor, 9), Decimal, epsilon tolerance, or integer scaling for percentage threshold comparisons."}}',
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "off-by-one-restart-count",
        "label": "Off-by-one accumulation error",
        "anchor": "aggregation-order-preservation",
        "task_ids": ["51-12"],
        "evidence": [
            "GENERAL_PATTERN: restart the reference from the immediately right neighbor after a threshold crossing.",
            "SCOPE_BOUNDARY: sequential threshold crossings with restart and right-neighbor reference updates.",
        ],
    }

    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="restart loop right neighbor reference update",
        diagnosis_evidence_root_path=iter_dir,
        created_iteration=2,
        min_relevance=3,
        max_new_units=5,
    )

    assert report["reason"] == "diagnosis_derived_unit_created"
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    unit = index["units"][0]
    guidance = " ".join(
        [
            unit["action_protocol"],
            unit["scope_boundary"],
            unit["fallback"],
            unit["target_scope_boundary"],
        ]
    ).lower()
    assert "preserve" in guidance
    assert "restart" in guidance
    assert "reference" in guidance
    assert "right-neighbor" in guidance or "right neighbor" in guidance


def test_extract_units_for_target_rejects_generic_sources_when_raw_numeric_evidence_exists(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "When writing values to specific Excel columns, verify the computed index to prevent off-by-one errors.\n",
        encoding="utf-8",
    )
    iter_dir = tmp_path / "iter_2"
    diagnose_dir = iter_dir / "diagnose_51-12"
    diagnose_dir.mkdir(parents=True)
    generic_threshold_lines = [
        '{"event":"message","content":{"text":"if current_reference != 0 and val >= current_reference * 1.10: count += 1"}}'
        for _ in range(40)
    ]
    important_lines = [
        '{"event":"message","content":{"text":"threshold=110.00000000000001 made C1=110 fail; floating point precision artifact at the equality boundary."}}',
        '{"event":"message","content":{"text":"Correct repair is Decimal arithmetic, epsilon tolerance, rounding, or integer scaling for percentage threshold comparisons."}}',
    ]
    (diagnose_dir / "diagnosis.jsonl").write_text(
        "\n".join(generic_threshold_lines + important_lines),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "off-by-one-restart-count",
        "label": "Off-by-one accumulation error",
        "anchor": "aggregation-order-preservation",
        "task_ids": ["51-12"],
        "evidence": [
            "GENERAL_PATTERN: restart loop missed one qualifying cell.",
            "SCOPE_BOUNDARY: sequential threshold crossings with restart.",
        ],
    }
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="restart loop off by one",
        diagnosis_evidence_root_path=iter_dir,
        created_iteration=2,
        min_relevance=3,
        max_new_units=5,
    )
    assert report["reason"] == "diagnosis_derived_unit_created"
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    assert len(index["units"]) == 1
    assert index["units"][0]["source_type"] == "diagnosis_derived"
    assert "column" not in index["units"][0]["source_excerpt"].lower()


def test_extract_units_for_target_can_derive_numeric_unit_from_raw_failure_mechanism_only(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "When writing values to specific Excel columns, verify the computed index to prevent off-by-one errors.\n",
        encoding="utf-8",
    )
    iter_dir = tmp_path / "iter_2"
    diagnose_dir = iter_dir / "diagnose_51-12"
    diagnose_dir.mkdir(parents=True)
    (diagnose_dir / "diagnosis.jsonl").write_text(
        '{"event":"message","content":{"text":"100 * 1.10 = 110.00000000000001; C1=110 fails because of floating point precision at a percentage threshold boundary."}}\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "off-by-one-restart-count",
        "label": "Off-by-one accumulation error",
        "anchor": "aggregation-order-preservation",
        "task_ids": ["51-12"],
        "evidence": ["GENERAL_PATTERN: restart loop missed one qualifying cell."],
    }
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="restart loop off by one",
        diagnosis_evidence_root_path=iter_dir,
        created_iteration=2,
        min_relevance=3,
        max_new_units=5,
    )
    assert report["reason"] == "diagnosis_derived_unit_created"
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    assert index["units"][0]["source_type"] == "diagnosis_derived"
    assert index["units"][0]["requires_validation"] is True
    assert "restart" in index["units"][0]["target_scope_boundary"].lower()
    assert "reference" in index["units"][0]["target_scope_boundary"].lower()


def test_extract_units_for_target_ignores_long_decimal_logs_without_threshold_context(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Spreadsheet workbooks can contain rows, columns, formulas, and saved values.\n",
        encoding="utf-8",
    )
    iter_dir = tmp_path / "iter_4"
    evolve_dir = iter_dir / "evolve_5835"
    evolve_dir.mkdir(parents=True)
    (evolve_dir / "execution_trace_r0.md").write_text(
        "\n".join(
            [
                "lookup row produced score 4.269400429118602 and normalized value 5.447239242456993",
                "assessment accuracy was 0.5384615384615384 after the workbook was saved",
                "pageMargins right=0.511811023622047 left=0.511811023622047 in workbook xml",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "lookup-merge-ambiguous-source-key",
        "label": "Lookup merge used a non-unique source key",
        "anchor": "lookup-merge",
        "task_ids": ["5835"],
        "evidence": [
            "GENERAL_PATTERN: lookup merge chose the wrong source row for a repeated key.",
            "SCOPE_BOUNDARY: source-key lookups where key uniqueness must be checked before merging.",
        ],
    }

    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="lookup merge source key repeated row",
        diagnosis_evidence_root_path=iter_dir,
        created_iteration=4,
        min_relevance=3,
        max_new_units=5,
    )

    assert report["reason"] == "no_source_backed_units_found"
    assert report["new_unit_count"] == 0
    assert report.get("raw_mechanism_evidence_used") is not True
    assert not (out_dir / "dynamic_knowledge_index.json").exists()


def test_extract_units_for_target_prefers_references_over_skill_md(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    skill_dir = corpus / "run" / "skills" / "xlsx"
    ref_dir = skill_dir / "references"
    ref_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "When comparing percentage thresholds, use Decimal or epsilon tolerance to avoid floating point boundary misses.\n",
        encoding="utf-8",
    )
    (ref_dir / "numeric-threshold.md").write_text(
        "When comparing percentage thresholds, use Decimal or epsilon tolerance to avoid floating point boundary misses.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "numeric-threshold-floating-point-precision",
        "label": "Floating point precision in threshold comparison",
        "anchor": "openpyxl-api-pitfalls",
        "evidence": [
            "GENERAL_PATTERN: numeric-threshold-floating-point-precision",
            "SCOPE_BOUNDARY: percentage threshold comparisons where equality at exact numeric boundaries matters.",
        ],
    }
    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="floating point percentage threshold Decimal epsilon",
        created_iteration=1,
        min_relevance=3,
        max_new_units=5,
    )
    assert report["new_unit_count"] == 1
    index = json.loads((out_dir / "dynamic_knowledge_index.json").read_text(encoding="utf-8"))
    assert index["units"][0]["source_path"] == "run/skills/xlsx/references/numeric-threshold.md"


def test_extract_units_for_formula_literal_rejects_output_existence_only_lines(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "merge-sheets.md").write_text(
        "\n".join(
            [
                "You have source data in multiple sheets and need to merge rows into the target sheet.",
                "Output file exists: assert os.path.exists('output.xlsx'), output file missing.",
                "key = (row[1], row[2]) # Target sheet may have different source column positions.",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "external_skills"
    target = {
        "pattern_id": "formula-vs-literal-output",
        "label": "Formula output boundary",
        "anchor": "formula-vs-literal-output",
        "evidence": [
            "GENERAL_PATTERN: formula-vs-literal-output",
            "CORRECT_GENERAL_APPROACH: decide whether final cells need formulas or saved literal values.",
            "SCOPE_BOUNDARY: final answer cells where formula strings, cached values, and literals can be confused.",
        ],
    }

    report = extract_units_for_target(
        corpus_dir=corpus,
        dynamic_index_path=out_dir / "dynamic_knowledge_index.json",
        dynamic_units_path=out_dir / "dynamic_units.jsonl",
        dynamic_anchor_dir=out_dir / "dynamic_anchors",
        log_path=out_dir / "dynamic_extractor_log.jsonl",
        target=target,
        context_text="formula literal output target source file exists",
        created_iteration=1,
        min_relevance=3,
        max_new_units=5,
    )

    assert report["reason"] == "no_source_backed_units_found"
    assert report["new_unit_count"] == 0
    assert not (out_dir / "dynamic_knowledge_index.json").exists()


def test_load_combined_knowledge_index_merges_static_and_dynamic_units(tmp_path: Path) -> None:
    static_units = [{"unit_id": "known-anchor-001", "anchor": "known-anchor", "confidence": 0.8}]
    dynamic_units = [
        {"unit_id": "known-anchor-dyn", "anchor": "known-anchor", "confidence": 0.9, "dynamic": True}
    ]
    static_index = _write_index(tmp_path / "knowledge_index.json", units=static_units)
    dynamic_index = tmp_path / "dynamic_knowledge_index.json"
    dynamic_index.write_text(
        json.dumps(
            {
                "anchors": {
                    "known-anchor": {
                        "title": "Known Anchor Dynamic",
                        "trigger": "dynamic trigger",
                        "decision": "dynamic decision",
                        "verification": "dynamic verification",
                        "fallback": "dynamic fallback",
                        "keywords": "dynamic known anchor",
                        "context_path": str(tmp_path / "dynamic_anchors" / "known-anchor.md"),
                        "unit_ids": ["known-anchor-dyn"],
                    }
                },
                "units": dynamic_units,
            }
        ),
        encoding="utf-8",
    )
    combined = load_combined_knowledge_index(static_index, dynamic_index)
    assert {unit["unit_id"] for unit in combined["units"]} == {
        "known-anchor-001",
        "known-anchor-dyn",
    }
    assert set(combined["anchors"]["known-anchor"]["unit_ids"]) == {
        "known-anchor-001",
        "known-anchor-dyn",
    }

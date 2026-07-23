import json
from pathlib import Path

from external_skills.bootstrap import build_external_bootstrap
from external_skills.retriever import retrieve_external_knowledge
from prompts.patcher import PATCHER_PROMPT


def _build_index(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "formula.md").write_text(
        "\n".join(
            [
                "Compute formula results as concrete literal values because openpyxl will not recalculate formulas.",
                "This unsafe line should not pass expected=42 got=0 gold answer.",
                "Target range writeback should be verified by reading the exact output cells.",
            ]
        ),
        encoding="utf-8",
    )
    report = build_external_bootstrap(corpus_dir=corpus, output_dir=tmp_path / "out")
    return Path(report.knowledge_index_path)


def test_retriever_selects_anchor_supported_by_current_context(tmp_path: Path) -> None:
    index_path = _build_index(tmp_path)
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "Pattern: formula-vs-literal-output. The executor wrote formulas instead of literal values.",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
    )

    assert payload["selected_anchors"][0] == "formula-vs-literal-output"
    assert payload["retrieval_schema_version"] == 2
    assert payload["insufficient_units"] is False
    assert "score_breakdown" in payload["matched"][0]
    assert "score_breakdown" in payload["matched"][0]["units"][0]
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "formula-vs-literal-output" in selected
    assert payload["knowledge_unit_layer"] == "canonical"
    assert payload["canonical_units_available"] > 0
    assert "#### Canonical Distilled Units" in selected
    assert "expected=42" not in selected
    assert "got=0" not in selected
    assert "gold answer" not in selected


def test_retriever_outputs_empty_context_without_supported_pattern(tmp_path: Path) -> None:
    index_path = _build_index(tmp_path)
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text("This batch discusses an unrelated one-off provider timeout.", encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
    )

    assert payload["selected_anchors"] == []
    assert payload["insufficient_units"] is False
    assert payload["selection_status"] == "empty"
    assert "No external knowledge selected" in (tmp_path / "selected.md").read_text(encoding="utf-8")


def test_retriever_defaults_to_canonical_units_and_tracks_source_ids(tmp_path: Path) -> None:
    index_path = _build_index(tmp_path)
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "formula-vs-literal-output residual formulas should become saved literal outputs.",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        preferred_anchor="formula-vs-literal-output",
        max_anchors=1,
        max_units_per_anchor=3,
    )

    assert payload["knowledge_unit_layer"] == "canonical"
    assert payload["raw_units_available"] > 0
    assert payload["canonical_units_available"] > 0
    units = payload["matched"][0]["units"]
    assert units
    assert all(unit["unit_id"].startswith("formula-vs-literal-output.canonical.") for unit in units)
    assert all(unit["source_unit_ids"] for unit in units)
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "#### Canonical Distilled Units" in selected
    assert "decision_boundary" in selected
    assert "action_protocol" in selected
    assert "source_unit_ids" in selected
    assert "This unsafe line should not pass" not in selected


def test_retriever_marks_diagnosis_derived_units_as_current_support(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "formula-vs-literal-output": {
                        "title": "Formula vs Literal Output",
                        "keywords": "formula literal threshold floating epsilon",
                        "trigger": "graded cells may contain formulas",
                        "decision": "compute final values in Python and save the literal result",
                        "verification": "reopen saved workbook",
                        "fallback": "overwrite formulas with literals",
                    }
                },
                "units": [
                    {
                        "unit_id": f"formula-weak-{idx}",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.8,
                        "source_path": "canonical://formula-vs-literal-output",
                        "source_excerpt": "If the task asks for final values, compute the value in Python and save the literal result.",
                    }
                    for idx in range(6)
                ]
                + [
                    {
                        "unit_id": "formula-vs-literal-output-diagnosis-abc",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.55,
                        "unit_quality_score": 1.0,
                        "source_type": "diagnosis_derived",
                        "source_path": "diagnosis://numeric-threshold",
                        "source_excerpt": "Diagnosis-derived mechanism: percentage threshold comparisons using floating-point products need rounded thresholds, epsilon tolerance, Decimal arithmetic, or integer scaling at exact boundaries.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "GENERAL_PATTERN: floating point threshold comparison without epsilon tolerance. "
        "CORRECT_GENERAL_APPROACH: use round Decimal epsilon integer scaling.",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        preferred_anchor="formula-vs-literal-output",
        max_anchors=1,
        max_units_per_anchor=5,
    )

    units = payload["matched"][0]["units"]
    diagnosis_unit = next(
        unit for unit in units if unit["unit_id"] == "formula-vs-literal-output-diagnosis-abc"
    )
    assert diagnosis_unit["unit_relation"] == "supports_current_anchor"
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "formula-vs-literal-output-diagnosis-abc" in selected
    assert "relation: `supports_current_anchor`" in selected


def test_retriever_demotes_stale_diagnosis_derived_unit_for_unrelated_target(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "lookup-merge": {
                        "title": "Lookup Merge",
                        "keywords": "lookup merge add assignment arithmetic",
                        "trigger": "data must be looked up, joined, merged, or mapped across tables or sheets.",
                        "decision": "Build normalized unique keys before joining values.",
                        "verification": "Every destination has exactly one source match.",
                        "fallback": "If joins are ambiguous, add secondary keys.",
                    }
                },
                "units": [
                    {
                        "unit_id": "lookup-merge-diagnosis-stale",
                        "anchor": "lookup-merge",
                        "confidence": 0.55,
                        "unit_quality_score": 1.0,
                        "source_type": "diagnosis_derived",
                        "source_path": "diagnosis://numeric-threshold",
                        "source_excerpt": (
                            "Diagnosis-derived mechanism: percentage threshold comparisons using "
                            "floating-point products need rounded thresholds, epsilon tolerance, "
                            "Decimal arithmetic, or integer scaling at exact boundaries."
                        ),
                    },
                    {
                        "unit_id": "lookup-merge-operation",
                        "anchor": "lookup-merge",
                        "confidence": 0.8,
                        "unit_quality_score": 0.8,
                        "source_path": "external/lookup.md",
                        "source_excerpt": (
                            "When a task says add but workbook evidence indicates lookup-and-place, "
                            "disambiguate arithmetic addition from assignment replacement before writing."
                        ),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "UNRELATED_PATTERN: floating point threshold comparison without epsilon tolerance. "
        "Use Decimal, round, or integer scaling for percentage threshold boundaries.",
        encoding="utf-8",
    )
    target_context = (
        "GENERAL_PATTERN: lookup-merge-operation-confusion. "
        "WRONG_APPROACH: interpreted add as arithmetic addition instead of lookup-and-place assignment. "
        "CORRECT_GENERAL_APPROACH: disambiguate add as replacement or assignment."
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text=target_context,
        preferred_anchor="lookup-merge",
        max_anchors=1,
        max_units_per_anchor=2,
    )

    units = payload["matched"][0]["units"]
    stale = next(unit for unit in units if unit["unit_id"] == "lookup-merge-diagnosis-stale")
    relevant = next(unit for unit in units if unit["unit_id"] == "lookup-merge-operation")
    assert stale["unit_relation"] == "weak_match"
    assert relevant["unit_relation"] == "supports_current_anchor"
    assert units[0]["unit_id"] == "lookup-merge-operation"


def test_retriever_requires_text_formatting_mechanism_for_whitespace_target(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "matching-normalization": {
                        "title": "Matching Normalization",
                        "keywords": "matching normalization whitespace comma delimiter strip",
                        "trigger": "labels, keys, or names must be matched across rows, columns, or sheets.",
                        "decision": "Normalize whitespace and case for semantic matching.",
                        "verification": "Each selected key maps to exactly one source item.",
                        "fallback": "If multiple candidates match, add a secondary key.",
                    }
                },
                "units": [
                    {
                        "unit_id": "matching-normalization-generic",
                        "anchor": "matching-normalization",
                        "confidence": 0.9,
                        "unit_quality_score": 0.9,
                        "source_path": "external/table-row-mapping.md",
                        "source_excerpt": (
                            "Use header matching as the primary key, then content similarity "
                            "as fallback when reordering rows."
                        ),
                    },
                    {
                        "unit_id": "matching-normalization-whitespace",
                        "anchor": "matching-normalization",
                        "confidence": 0.7,
                        "unit_quality_score": 0.7,
                        "source_path": "external/raw-whitespace-join.md",
                        "source_excerpt": (
                            "When joining labels with commas, preserve trailing whitespace and "
                            "do not strip raw header text before delimiter rendering."
                        ),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    target_context = (
        "GENERAL_PATTERN: whitespace format mismatch in comma joins. "
        "WRONG_APPROACH: stripped trailing whitespace before joining labels with a delimiter. "
        "CORRECT_GENERAL_APPROACH: preserve raw header whitespace for display."
    )
    diagnosis.write_text(target_context, encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text=target_context,
        preferred_anchor="matching-normalization",
        max_anchors=1,
        max_units_per_anchor=2,
    )

    units = payload["matched"][0]["units"]
    strong = next(unit for unit in units if unit["unit_id"] == "matching-normalization-whitespace")
    generic = next(unit for unit in units if unit["unit_id"] == "matching-normalization-generic")
    assert strong["unit_relation"] == "supports_current_anchor"
    assert generic["unit_relation"] == "weak_match"
    assert units[0]["unit_id"] == "matching-normalization-whitespace"

    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "Use header matching as the primary key" not in selected
    assert "excerpt hidden for weak_match" in selected


def test_retriever_requires_lookup_operation_terms_for_add_assignment_target(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "lookup-merge": {
                        "title": "Lookup Merge",
                        "keywords": "lookup merge add arithmetic assignment replace",
                        "trigger": "data must be looked up, joined, merged, or mapped across tables or sheets.",
                        "decision": "Build normalized unique keys before joining values.",
                        "verification": "Every destination has exactly one source match.",
                        "fallback": "If joins are ambiguous, add secondary keys.",
                    }
                },
                "units": [
                    {
                        "unit_id": "lookup-merge-generic",
                        "anchor": "lookup-merge",
                        "confidence": 0.9,
                        "unit_quality_score": 0.9,
                        "source_path": "external/merge-keys.md",
                        "source_excerpt": (
                            "Establish row correspondence before attempting any sort "
                            "or join operation."
                        ),
                    },
                    {
                        "unit_id": "lookup-merge-operation",
                        "anchor": "lookup-merge",
                        "confidence": 0.7,
                        "unit_quality_score": 0.7,
                        "source_path": "external/operation-disambiguation.md",
                        "source_excerpt": (
                            "When a task says add, disambiguate arithmetic addition from "
                            "lookup-and-place assignment or replacement before writing."
                        ),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    target_context = (
        "GENERAL_PATTERN: lookup-merge-operation-confusion. "
        "WRONG_APPROACH: interpreted add as arithmetic addition. "
        "CORRECT_GENERAL_APPROACH: disambiguate lookup-and-place assignment or replacement."
    )
    diagnosis.write_text(target_context, encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text=target_context,
        preferred_anchor="lookup-merge",
        max_anchors=1,
        max_units_per_anchor=2,
    )

    units = payload["matched"][0]["units"]
    strong = next(unit for unit in units if unit["unit_id"] == "lookup-merge-operation")
    generic = next(unit for unit in units if unit["unit_id"] == "lookup-merge-generic")
    assert strong["unit_relation"] == "supports_current_anchor"
    assert generic["unit_relation"] == "weak_match"
    assert units[0]["unit_id"] == "lookup-merge-operation"


def test_retriever_falls_back_to_raw_units_for_old_index(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "formula-vs-literal-output": {
                        "title": "Formula vs literal output",
                        "keywords": "formula literal openpyxl",
                        "trigger": "graded cells may contain formulas",
                        "decision": "compute final values in Python and write saved literals",
                        "verification": "reopen and reject residual formulas",
                        "fallback": "overwrite formulas with literals",
                    }
                },
                "units": [
                    {
                        "unit_id": "raw-literal-unit",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.8,
                        "source_path": "external/formula.md",
                        "source_excerpt": "openpyxl stores the formula string and cell value remains empty until recalculation.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text("formula-vs-literal-output openpyxl formula strings", encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        preferred_anchor="formula-vs-literal-output",
        max_anchors=1,
    )

    assert payload["knowledge_unit_layer"] == "raw"
    assert payload["matched"][0]["units"][0]["unit_id"] == "raw-literal-unit"
    assert "#### Source Units" in (tmp_path / "selected.md").read_text(encoding="utf-8")


def test_retriever_respects_limits(tmp_path: Path) -> None:
    index_path = _build_index(tmp_path)
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "formula-vs-literal-output target-range-hygiene workbook-grounded-discovery openpyxl-api-pitfalls",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        max_anchors=1,
        max_units_per_anchor=1,
        max_chars=500,
    )

    assert len(payload["selected_anchors"]) == 1
    assert len(payload["matched"][0]["units"]) <= 1
    assert len((tmp_path / "selected.md").read_text(encoding="utf-8")) <= 600


def test_retriever_prefers_target_anchor_for_candidate_context(tmp_path: Path) -> None:
    index_path = _build_index(tmp_path)
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "formula-vs-literal-output target-range-hygiene workbook-grounded-discovery",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text="Candidate target anchor: target-range-hygiene",
        preferred_anchor="target-range-hygiene",
        max_anchors=1,
    )

    assert payload["target_level"] is True
    assert payload["preferred_anchor"] == "target-range-hygiene"
    assert payload["selected_anchors"] == ["target-range-hygiene"]


def test_retriever_does_not_fallback_to_batch_anchor_for_missing_preferred_anchor(tmp_path: Path) -> None:
    index_path = _build_index(tmp_path)
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "formula-vs-literal-output target-range-hygiene workbook-grounded-discovery",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text="Candidate target anchor: multi-record-lookup-overwrites",
        preferred_anchor="multi-record-lookup-overwrites",
        max_anchors=1,
    )

    assert payload["target_level"] is True
    assert payload["preferred_anchor"] == "multi-record-lookup-overwrites"
    assert payload["selected_anchors"] == []
    assert payload["insufficient_units"] is True
    assert "preferred_anchor_not_in_index" in payload["insufficient_reasons"]
    assert payload["dynamic_extractor_request"]["should_trigger"] is True
    assert "No external knowledge selected" in (tmp_path / "selected.md").read_text(encoding="utf-8")


def test_retriever_marks_target_level_low_unit_count_as_insufficient(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "custom-threshold-anchor": {
                        "title": "Custom Threshold Anchor",
                        "keywords": "threshold tolerance",
                        "trigger": "threshold comparisons need robust tolerance.",
                        "decision": "Use tolerance for boundary checks.",
                        "verification": "Verify boundary rows.",
                        "fallback": "Use integer scaling.",
                    }
                },
                "units": [
                    {
                        "unit_id": "custom-low-confidence",
                        "anchor": "custom-threshold-anchor",
                        "confidence": 0.5,
                        "source_path": "external/custom.md",
                        "source_excerpt": "Threshold comparisons should use tolerance at exact boundaries.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text("custom-threshold-anchor threshold tolerance boundary", encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text="GENERAL_PATTERN: threshold tolerance boundary",
        preferred_anchor="custom-threshold-anchor",
        max_anchors=1,
    )

    assert payload["selected_anchors"] == ["custom-threshold-anchor"]
    assert payload["insufficient_units"] is True
    assert "unit_count_below_minimum" in payload["insufficient_reasons"]
    assert "selected_units_below_confidence_threshold" in payload["insufficient_reasons"]
    assert payload["dynamic_extractor_request"]["target_anchor"] == "custom-threshold-anchor"


def test_retriever_formula_direct_alias_defaults_to_literal_boundary_without_live_signal(tmp_path: Path) -> None:
    index_path = _build_index(tmp_path)
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "formula-vs-direct-assignment write formula with Formula final answer cells",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text="Candidate target anchor: formula-vs-direct-assignment",
        preferred_anchor="formula-vs-direct-assignment",
        max_anchors=2,
    )

    assert payload["target_level"] is True
    assert payload["preferred_anchor"] == "formula-vs-direct-assignment"
    assert "formula-vs-literal-output" in payload["selected_anchors"]
    literal_block = next(block for block in payload["matched"] if block["anchor"] == "formula-vs-literal-output")
    assert literal_block["alias_policy"] == "spreadsheetbench_literal_boundary_default"
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "formula-vs-literal-output" in selected
    assert "alias for: `formula-vs-direct-assignment`" in selected
    assert "Ordinary prompt wording such as" in selected
    assert "'write a formula'" in selected
    assert "compute final values in Python and write saved literals" in selected
    assert "write robust formulas rather than literal values" not in selected


def test_retriever_batch_formula_wording_demotes_live_formula_primary_anchors(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "formula-vs-literal-output": {
                        "title": "Formula vs Literal Output",
                        "keywords": "formula literal openpyxl",
                        "trigger": "graded output may mention formulas but require saved values",
                        "decision": "compute final values in Python and write saved literals",
                        "verification": "reopen and reject residual formulas",
                        "fallback": "overwrite formula strings with literals",
                    },
                    "formula-vs-direct-assignment": {
                        "title": "Formula Direct Assignment",
                        "keywords": "formula direct assignment editable fill down",
                        "trigger": "live formulas are explicitly required",
                        "decision": "write editable formulas only with explicit live-formula evidence",
                        "verification": "reopen and verify formulas",
                        "fallback": "fall back to literals if live-formula evidence is weak",
                    },
                    "live-formula-delivery": {
                        "title": "Live Formula Delivery",
                        "keywords": "formula live editable recalculable",
                        "trigger": "editable or recalculable formulas are required",
                        "decision": "preserve formula text only when explicit",
                        "verification": "verify formula text",
                        "fallback": "fall back to literals if ambiguous",
                    },
                    "formula-delivery-and-cache-safety": {
                        "title": "Formula Delivery Cache Safety",
                        "keywords": "formula cache recalculation",
                        "trigger": "formula cache delivery",
                        "decision": "guard formula cache behavior",
                        "verification": "verify cache behavior",
                        "fallback": "avoid formula delivery when ambiguous",
                    },
                },
                "units": [
                        {
                            "unit_id": "literal-boundary",
                            "anchor": "formula-vs-literal-output",
                            "confidence": 0.8,
                            "source_path": "external/literal.md",
                            "source_excerpt": "openpyxl will not recalculate formulas; write saved literal values.",
                        },
                        {
                            "unit_id": "direct-formula",
                            "anchor": "formula-vs-direct-assignment",
                            "confidence": 0.9,
                            "source_path": "external/direct.md",
                            "source_excerpt": "Use editable formulas and fill down.",
                        },
                        {
                            "unit_id": "live-formula",
                            "anchor": "live-formula-delivery",
                            "confidence": 0.9,
                            "source_path": "external/live.md",
                            "source_excerpt": "Deliver recalculable formulas.",
                        },
                        {
                            "unit_id": "formula-cache",
                            "anchor": "formula-delivery-and-cache-safety",
                            "confidence": 0.9,
                            "source_path": "external/cache.md",
                            "source_excerpt": "Protect formula cache behavior.",
                        },
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "GENERAL_PATTERN: formula-vs-literal-output\n"
        "The executor interpreted the task as an explicit live formula requirement, "
        "but the failure is formula written where literal values required.",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        max_anchors=4,
    )

    assert "formula-vs-literal-output" in payload["selected_anchors"]
    assert "formula-vs-direct-assignment" not in payload["selected_anchors"]
    assert "live-formula-delivery" not in payload["selected_anchors"]
    assert "formula-delivery-and-cache-safety" not in payload["selected_anchors"]


def test_retriever_formula_direct_alias_marks_explicit_live_formula_signal(tmp_path: Path) -> None:
    index_path = _build_index(tmp_path)
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "formula-vs-direct-assignment editable lookup formula must remain a formula and fill down with relative references",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text="Candidate target anchor: formula-vs-direct-assignment; drag/fill behavior is required.",
        preferred_anchor="formula-vs-direct-assignment",
        max_anchors=2,
    )

    literal_block = next(block for block in payload["matched"] if block["anchor"] == "formula-vs-literal-output")
    assert literal_block["alias_policy"] == "explicit_live_formula_boundary"
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "explicit live-formula deliverables" in selected
    assert "Plain 'write formula', drag/fill, or recalculation wording alone is not enough" in selected


def test_retriever_selects_dynamic_units_from_combined_index(tmp_path: Path) -> None:
    index_path = tmp_path / "combined_knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "structural-row-deletion": {
                        "title": "Structural Row Deletion",
                        "trigger": "delete whole rows in workbooks with merged cells",
                        "decision": "Use worksheet delete_rows instead of clearing merged cells.",
                        "verification": "Reopen workbook and verify remaining row order.",
                        "fallback": "If merged cells break clearing, switch to structural row deletion.",
                        "keywords": "structural row deletion merged cells delete_rows",
                        "context_path": "dynamic_anchors/structural-row-deletion.md",
                        "unit_ids": ["structural-row-deletion-dyn"],
                    }
                },
                "units": [
                    {
                        "unit_id": "structural-row-deletion-dyn",
                        "anchor": "structural-row-deletion",
                        "confidence": 0.91,
                        "dynamic": True,
                        "source_path": "skill.md",
                        "source_excerpt": "Use delete_rows for structural row deletion around merged cells.",
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "LIKELY_ANCHOR: structural-row-deletion\nmerged cells delete_rows",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        preferred_anchor="structural-row-deletion",
        max_anchors=1,
    )

    assert payload["selected_anchors"] == ["structural-row-deletion"]
    assert payload["matched"][0]["unit_ids"] == ["structural-row-deletion-dyn"]
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "structural-row-deletion-dyn" in selected
    assert "patch_context_allowed: `true`" in selected


def test_retriever_quarantines_dynamic_units_without_mechanism_phrase_hit(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "combined_knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "formula-vs-literal-output": {
                        "title": "Formula vs Literal Output",
                        "trigger": "final saved output may need computed values",
                        "decision": "Compute final answers in Python when literal output is expected.",
                        "verification": "Reopen workbook and reject residual formulas.",
                        "fallback": "Overwrite formula strings with computed literals.",
                        "keywords": "formula literal output",
                        "context_path": "dynamic_anchors/formula-vs-literal-output.md",
                        "unit_ids": ["formula-vs-literal-output-dyn-unrelated"],
                    }
                },
                "units": [
                    {
                        "unit_id": "formula-vs-literal-output-dyn-unrelated",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.93,
                        "dynamic": True,
                        "source_type": "external_source",
                        "source_path": "external/chart-theme.md",
                        "source_excerpt": "Preserve chart legend colors and workbook theme palettes.",
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "LIKELY_ANCHOR: formula-vs-literal-output\nliteral values required",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text="Target anchor formula-vs-literal-output: literal values required.",
        preferred_anchor="formula-vs-literal-output",
        max_anchors=1,
    )

    block = payload["matched"][0]
    unit = block["units"][0]
    assert block["unit_ids"] == []
    assert block["reference_upgrade_proposal"]["supported_unit_ids"] == []
    assert unit["unit_relation"] == "weak_match"
    assert unit["patch_context_allowed"] is False
    assert unit["dynamic_quarantine_status"] == "evidence_only_quarantined"
    assert unit["dynamic_quarantine"]["reason"] == "no_mechanism_phrase_hits"
    assert payload["insufficient_units"] is True
    assert "no_supporting_units_for_current_pattern" in payload["insufficient_reasons"]
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "dynamic_quarantine_status: `evidence_only_quarantined`" in selected
    assert "patch_context_allowed: `false`" in selected
    assert "supported_unit_ids: `[]`" in selected


def test_retriever_allows_dynamic_formula_literal_unit_with_mechanism_phrase(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "combined_knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "formula-vs-literal-output": {
                        "title": "Formula vs Literal Output",
                        "trigger": "final saved output may need computed values",
                        "decision": "Compute final answers in Python when literal output is expected.",
                        "verification": "Reopen workbook and reject residual formulas.",
                        "fallback": "Overwrite formula strings with computed literals.",
                        "keywords": "formula literal output",
                        "context_path": "dynamic_anchors/formula-vs-literal-output.md",
                        "unit_ids": ["formula-vs-literal-output-dyn-literal"],
                    }
                },
                "units": [
                    {
                        "unit_id": "formula-vs-literal-output-dyn-literal",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.93,
                        "dynamic": True,
                        "source_type": "external_source",
                        "source_path": "external/literal-output.md",
                        "source_excerpt": "Compute final values in Python and write saved literals.",
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "LIKELY_ANCHOR: formula-vs-literal-output\nliteral values required",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text="Target anchor formula-vs-literal-output: literal values required.",
        preferred_anchor="formula-vs-literal-output",
        max_anchors=1,
    )

    block = payload["matched"][0]
    unit = block["units"][0]
    assert block["unit_ids"] == ["formula-vs-literal-output-dyn-literal"]
    assert block["reference_upgrade_proposal"]["supported_unit_ids"] == [
        "formula-vs-literal-output-dyn-literal"
    ]
    assert unit["unit_relation"] == "supports_current_anchor"
    assert unit["patch_context_allowed"] is True
    assert unit["dynamic_quarantine_status"] == "usable_for_patch_context"
    assert "compute_final_values_in_python" in unit["dynamic_quarantine"]["mechanism_phrase_matches"]


def test_retriever_renders_complete_workflow_contract_as_strong_support(tmp_path: Path) -> None:
    index_path = tmp_path / "combined_knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "matching-normalization": {
                        "title": "Matching Normalization",
                        "trigger": "labels or cell texts must be matched or rendered",
                        "decision": "separate semantic matching from raw display rendering",
                        "verification": "verify exact delimiter characters",
                        "fallback": "reread raw source values if delimiter spacing is wrong",
                        "keywords": "matching normalization whitespace comma delimiter strip",
                        "context_path": "dynamic_anchors/matching-normalization.md",
                        "unit_ids": [
                            "matching-normalization-generic",
                            "matching-normalization.workflow.text-formatting",
                            "matching-normalization.workflow.incomplete",
                        ],
                    }
                },
                "units": [
                    {
                        "unit_id": "matching-normalization-generic",
                        "anchor": "matching-normalization",
                        "confidence": 0.95,
                        "unit_quality_score": 0.95,
                        "source_path": "external/table-row-mapping.md",
                        "source_excerpt": "Use header matching as the primary key before row correspondence.",
                    }
                ],
                "workflow_units": [
                    {
                        "unit_id": "matching-normalization.workflow.text-formatting",
                        "workflow_id": "matching-normalization.workflow.text-formatting",
                        "anchor": "matching-normalization",
                        "confidence": 0.9,
                        "unit_quality_score": 0.98,
                        "source_type": "workflow_contract",
                        "source_path": "workflow://matching-normalization/text_formatting",
                        "source_unit_ids": ["raw-whitespace-source"],
                        "mechanism_families": ["text_formatting"],
                        "trigger": "joined output depends on raw cell text whitespace",
                        "ordered_steps": [
                            "read source cells with values_only=False",
                            "use stripped text only for semantic matching",
                            "use raw cell.value for display output",
                        ],
                        "must_do": [
                            "preserve raw whitespace for rendered output text",
                            "verify delimiter characters exactly",
                        ],
                        "must_not_do": [
                            "do not strip values used in rendered output",
                        ],
                        "verification_gates": [
                            "repr('Green ') plus ', ' must yield 'Green , ...'",
                        ],
                        "fallback_on_mismatch": [
                            "reread raw source values and rebuild without strip",
                        ],
                        "scope_boundary": "joined display text where raw whitespace affects delimiter characters",
                        "patcher_contract": "Rewrite the L3 reference with these MUST/FORBID/VERIFY gates.",
                    },
                    {
                        "unit_id": "matching-normalization.workflow.incomplete",
                        "workflow_id": "matching-normalization.workflow.incomplete",
                        "anchor": "matching-normalization",
                        "confidence": 0.99,
                        "unit_quality_score": 0.99,
                        "source_type": "workflow_contract",
                        "source_path": "workflow://matching-normalization/incomplete",
                        "source_unit_ids": ["generic-source"],
                        "mechanism_families": ["text_formatting"],
                        "trigger": "joined output may involve whitespace",
                        "must_do": ["preserve whitespace"],
                        "must_not_do": ["do not strip"],
                        "verification_gates": [],
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    target_context = (
        "GENERAL_PATTERN: whitespace format mismatch in comma joins. "
        "WRONG_APPROACH: stripped trailing whitespace before joining labels with a delimiter. "
        "CORRECT_GENERAL_APPROACH: preserve raw header whitespace for display."
    )
    diagnosis.write_text(target_context, encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text=target_context,
        preferred_anchor="matching-normalization",
        max_anchors=1,
        max_units_per_anchor=3,
    )

    units = payload["matched"][0]["units"]
    complete = next(
        unit for unit in units if unit["unit_id"] == "matching-normalization.workflow.text-formatting"
    )
    incomplete = next(
        unit for unit in units if unit["unit_id"] == "matching-normalization.workflow.incomplete"
    )
    generic = next(unit for unit in units if unit["unit_id"] == "matching-normalization-generic")
    assert complete["unit_relation"] == "supports_current_anchor"
    assert incomplete["unit_relation"] == "weak_match"
    assert generic["unit_relation"] == "weak_match"
    assert units[0]["unit_id"] == "matching-normalization.workflow.text-formatting"

    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "#### Workflow Contract" in selected
    assert "##### MUST" in selected
    assert "##### FORBID" in selected
    assert "##### Verification Gates" in selected
    assert "do not strip values used in rendered output" in selected
    assert "matching-normalization.workflow.incomplete" in selected
    assert "relation: `weak_match`" in selected


def test_retriever_prioritizes_target_matching_dynamic_units_over_canonical(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "combined_knowledge_index.json"
    canonical_units = [
        {
            "unit_id": f"openpyxl-api-pitfalls.canonical.00{idx}",
            "anchor": "openpyxl-api-pitfalls",
            "confidence": 0.92,
            "source_path": "canonical://openpyxl-api-pitfalls",
            "source_excerpt": "Canonical distilled openpyxl iter_rows and values_only workbook pitfall.",
            "trigger": "openpyxl code touches iter_rows results or workbook values.",
            "source_unit_ids": [f"raw-{idx}"],
        }
        for idx in range(1, 7)
    ]
    dynamic_unit = {
        "unit_id": "openpyxl-api-pitfalls-array-dyn",
        "anchor": "openpyxl-api-pitfalls",
        "confidence": 0.7,
        "dynamic": True,
        "source_type": "external_source",
        "source_path": "external/array-formula.md",
        "source_excerpt": (
            "For array formulas, set ws.formula_attributes['B9:B10']={'t':'array','ref':'B9:B10'} "
            "when SMALL(IF(...), ROW(1:1)) drives header column index mapping."
        ),
    }
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "openpyxl-api-pitfalls": {
                        "title": "Openpyxl API Pitfalls",
                        "keywords": "openpyxl array formula header column index mapping",
                        "trigger": "openpyxl code touches formula attributes or iter_rows results.",
                        "decision": "Choose the openpyxl API that matches workbook semantics.",
                        "verification": "Reopen workbook and inspect formulas or values.",
                        "fallback": "Ignore units that do not match current target evidence.",
                    }
                },
                "units": canonical_units + [dynamic_unit],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "openpyxl-api-pitfalls array formula SMALL IF ROW formula_attributes header column index mapping",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        context_text="Target requires array formula formula_attributes SMALL IF ROW header column index mapping.",
        preferred_anchor="openpyxl-api-pitfalls",
        max_anchors=1,
        max_units_per_anchor=5,
    )

    unit_ids = payload["matched"][0]["unit_ids"]
    assert unit_ids[0] == "openpyxl-api-pitfalls-array-dyn"
    assert "openpyxl-api-pitfalls-array-dyn" in unit_ids


def test_retriever_ranks_units_by_current_anchor_relation(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "formula-vs-literal-output": {
                        "title": "Formula vs literal output",
                        "keywords": "formula literal openpyxl",
                        "trigger": "graded cells may contain formulas",
                        "decision": "compute final values in Python and write saved literals",
                        "verification": "reopen and reject residual formulas",
                        "fallback": "overwrite formulas with literals",
                    }
                },
                "units": [
                    {
                        "unit_id": "conflict-preserve-formulas",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.99,
                        "source_path": "external/conflict.md",
                        "source_excerpt": "Preserve formulas and ensure consistent formulas across the range.",
                    },
                    {
                        "unit_id": "support-openpyxl-empty",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.6,
                        "source_path": "external/support.md",
                        "source_excerpt": "openpyxl stores the formula string and the cell value remains empty until Excel recalculates.",
                    },
                    {
                        "unit_id": "weak-inspect",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.8,
                        "source_path": "external/weak.md",
                        "source_excerpt": "Inspect actual workbook data beyond the preview.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text("formula-vs-literal-output openpyxl formula strings returned empty values", encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        preferred_anchor="formula-vs-literal-output",
        max_anchors=1,
        max_units_per_anchor=2,
    )

    units = payload["matched"][0]["units"]
    assert [unit["unit_id"] for unit in units] == ["support-openpyxl-empty", "weak-inspect"]
    assert units[0]["unit_relation"] == "supports_current_anchor"
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "relation: `supports_current_anchor`" in selected
    assert "conflict-preserve-formulas" not in selected


def test_retriever_non_formula_anchor_outputs_upgrade_contract(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "workbook-grounded-discovery": {
                        "title": "Workbook Grounded Discovery",
                        "keywords": "workbook header sheet table discover",
                        "trigger": "headers, sheet names, or table layout must be inferred from the workbook.",
                        "decision": "Inspect actual sheets and locate semantic headers before choosing reads or writes.",
                        "verification": "Check discovered positions against labels and neighboring data shape.",
                        "fallback": "If discovery is ambiguous, add a secondary cue before writing.",
                    }
                },
                "units": [
                    {
                        "unit_id": "support-header-unique",
                        "anchor": "workbook-grounded-discovery",
                        "confidence": 0.7,
                        "source_path": "external/support.md",
                        "source_excerpt": "Require a unique match for workbook headers and use nearby labels when sheet layout is ambiguous.",
                    },
                    {
                        "unit_id": "conflict-print-dimensions",
                        "anchor": "workbook-grounded-discovery",
                        "confidence": 0.99,
                        "source_path": "external/conflict.md",
                        "source_excerpt": "Print dimensions and hardcoded cell coordinates before every task.",
                    },
                    {
                        "unit_id": "weak-general",
                        "anchor": "workbook-grounded-discovery",
                        "confidence": 0.8,
                        "source_path": "external/weak.md",
                        "source_excerpt": "Read the spreadsheet carefully before editing.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "workbook-grounded-discovery header-vs-data-misclassification table layout",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        preferred_anchor="workbook-grounded-discovery",
        max_anchors=1,
        max_units_per_anchor=2,
    )

    units = payload["matched"][0]["units"]
    assert [unit["unit_id"] for unit in units] == ["support-header-unique", "weak-general"]
    assert units[0]["unit_relation"] == "supports_current_anchor"
    proposal = payload["matched"][0]["reference_upgrade_proposal"]
    assert proposal["kind"] == "anchor_level_l3_contract"
    assert proposal["target_reference"] == "references/workbook-grounded-discovery.md"
    assert "Header and table discovery protocol" in proposal["required_l3_sections"]
    assert "classify_header_vs_data_row(row_values, nearby_rows)" in proposal["runnable_pattern_must_include"]

    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "#### Anchor-Level Reference Upgrade Proposal" in selected
    assert "upgrade_action: `rewrite_existing_l3_or_add_missing_sections`" in selected
    assert "required_l3_sections" in selected
    assert "Header and table discovery protocol" in selected
    assert "runnable_pattern_must_include" in selected
    assert "classify_header_vs_data_row" in selected
    assert "must_not_add" in selected
    assert "debug/probe instructions" in selected
    assert "conflict-print-dimensions" not in selected


def test_retriever_non_formula_contracts_cover_target_range_and_openpyxl(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "target-range-hygiene": {
                        "title": "Target Range Hygiene",
                        "keywords": "target range changed cells snapshot",
                        "trigger": "the task gives explicit answer cells.",
                        "decision": "Map computations to allowed cells before writing.",
                        "verification": "Compare changed cells with the intended target set.",
                        "fallback": "Restore extra changed cells from the input copy.",
                    },
                    "openpyxl-api-pitfalls": {
                        "title": "Openpyxl API Pitfalls",
                        "keywords": "openpyxl iter_rows values_only merged cell",
                        "trigger": "openpyxl code touches iter_rows or merged cells.",
                        "decision": "Choose values_only deliberately.",
                        "verification": "The script runs and the workbook opens after save.",
                        "fallback": "Replace failing API calls with supported iterator patterns.",
                    },
                },
                "units": [
                    {
                        "unit_id": "target-snapshot",
                        "anchor": "target-range-hygiene",
                        "confidence": 0.7,
                        "source_path": "external/target.md",
                        "source_excerpt": "Build an allowed write target range, snapshot source cells, and audit changed cells after writeback.",
                    },
                    {
                        "unit_id": "openpyxl-values",
                        "anchor": "openpyxl-api-pitfalls",
                        "confidence": 0.7,
                        "source_path": "external/openpyxl.md",
                        "source_excerpt": "Use iter_rows with values_only=False when Cell object coordinates matter; save and reopen the workbook.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text("target-range-hygiene openpyxl-api-pitfalls changed cells iter_rows", encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        max_anchors=2,
    )

    proposals = {block["anchor"]: block["reference_upgrade_proposal"] for block in payload["matched"]}
    assert "write_allowed_values(ws, values_by_coord, allowed_targets)" in proposals["target-range-hygiene"]["runnable_pattern_must_include"]
    assert "iter_cells_with_coordinates(ws, ..., values_only=False)" in proposals["openpyxl-api-pitfalls"]["runnable_pattern_must_include"]
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "Destination-first allowed-write-set construction" in selected
    assert "Cell object vs raw value decision" in selected


def test_retriever_non_formula_negated_antipatterns_support_anchor(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "workbook-grounded-discovery": {
                        "title": "Workbook Grounded Discovery",
                        "keywords": "workbook header sheet table discover",
                        "trigger": "headers or layout must be discovered.",
                        "decision": "Discover workbook-visible headers before reading or writing.",
                        "verification": "Verify a unique semantic match.",
                        "fallback": "Use secondary labels when ambiguous.",
                    },
                    "target-range-hygiene": {
                        "title": "Target Range Hygiene",
                        "keywords": "target range changed cells snapshot",
                        "trigger": "writes may affect non-target cells.",
                        "decision": "Build allowed targets before writing.",
                        "verification": "Audit changed cells.",
                        "fallback": "Restore extra changed cells.",
                    },
                    "openpyxl-api-pitfalls": {
                        "title": "Openpyxl API Pitfalls",
                        "keywords": "openpyxl iter_rows values_only tuple",
                        "trigger": "iterator or workbook-state API risks are present.",
                        "decision": "Choose Cell-object or raw-value branches deliberately.",
                        "verification": "Save and reopen.",
                        "fallback": "Switch to supported iterator patterns.",
                    },
                },
                "units": [
                    {
                        "unit_id": "warn-hardcoded-cell",
                        "anchor": "workbook-grounded-discovery",
                        "confidence": 0.7,
                        "source_path": "external/workbook.md",
                        "source_excerpt": "Avoid hardcoded cell and exact cell assumptions; require a unique match from workbook-visible headers.",
                    },
                    {
                        "unit_id": "warn-clear-row",
                        "anchor": "target-range-hygiene",
                        "confidence": 0.7,
                        "source_path": "external/target.md",
                        "source_excerpt": "Do not clear whole row; snapshot source cells and audit changed cells after writeback.",
                    },
                    {
                        "unit_id": "warn-row-tuple",
                        "anchor": "openpyxl-api-pitfalls",
                        "confidence": 0.7,
                        "source_path": "external/openpyxl.md",
                        "source_excerpt": "Never treat a row tuple as cell; use iter_rows with values_only=False when coordinates matter.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text(
        "workbook-grounded-discovery target-range-hygiene openpyxl-api-pitfalls",
        encoding="utf-8",
    )

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        max_anchors=3,
        max_units_per_anchor=1,
    )

    relations = {
        block["anchor"]: (
            block["units"][0]["unit_id"],
            block["units"][0]["unit_relation"],
            block["units"][0]["unit_relevance_reason"],
        )
        for block in payload["matched"]
    }
    assert relations["workbook-grounded-discovery"] == (
        "warn-hardcoded-cell",
        "supports_current_anchor",
        "warns against a known anti-pattern for this anchor",
    )
    assert relations["target-range-hygiene"] == (
        "warn-clear-row",
        "supports_current_anchor",
        "warns against a known anti-pattern for this anchor",
    )
    assert relations["openpyxl-api-pitfalls"] == (
        "warn-row-tuple",
        "supports_current_anchor",
        "warns against a known anti-pattern for this anchor",
    )
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "relation: `supports_current_anchor`" in selected
    assert "conflicts_with_current_anchor" not in selected


def test_retriever_upgrade_proposal_support_ids_exclude_weak_and_conflict_units(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "target-range-hygiene": {
                        "title": "Target Range Hygiene",
                        "keywords": "target range changed cells snapshot",
                        "trigger": "writes may affect non-target cells.",
                        "decision": "Build allowed targets before writing.",
                        "verification": "Audit changed cells.",
                        "fallback": "Restore extra changed cells.",
                    }
                },
                "units": [
                    {
                        "unit_id": "support-target-snapshot",
                        "anchor": "target-range-hygiene",
                        "confidence": 0.7,
                        "source_path": "external/support.md",
                        "source_excerpt": "Build a target range, snapshot source cells, and audit changed cells after writeback.",
                    },
                    {
                        "unit_id": "weak-careful-read",
                        "anchor": "target-range-hygiene",
                        "confidence": 0.8,
                        "source_path": "external/weak.md",
                        "source_excerpt": "Read the task carefully before editing the workbook.",
                    },
                    {
                        "unit_id": "conflict-clear-row",
                        "anchor": "target-range-hygiene",
                        "confidence": 0.99,
                        "source_path": "external/conflict.md",
                        "source_excerpt": "Clear whole row regions before writing broad outputs.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text("target-range-hygiene changed cells outside the allowed answer range", encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        preferred_anchor="target-range-hygiene",
        max_anchors=1,
        max_units_per_anchor=3,
    )

    block = payload["matched"][0]
    assert [unit["unit_id"] for unit in block["units"]] == [
        "support-target-snapshot",
        "weak-careful-read",
        "conflict-clear-row",
    ]
    assert block["reference_upgrade_proposal"]["supported_unit_ids"] == ["support-target-snapshot"]
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "supported_unit_ids: `['support-target-snapshot']`" in selected
    assert "supported_unit_ids: `['support-target-snapshot', 'weak-careful-read'" not in selected
    assert "supported_unit_ids: `['support-target-snapshot', 'weak-careful-read', 'conflict-clear-row']`" not in selected


def test_retriever_adds_conflict_guard_knowledge_from_outcome_memory(tmp_path: Path) -> None:
    index_path = tmp_path / "knowledge_index.json"
    index_path.write_text(
        json.dumps(
            {
                "anchors": {
                    "formula-vs-literal-output": {
                        "title": "Formula vs Literal Output",
                        "keywords": "formula literal values",
                        "trigger": "graded cells may contain formulas.",
                        "decision": "Compute final values in Python and write saved literals.",
                        "verification": "Reopen and reject residual formulas.",
                        "fallback": "Overwrite formulas with literal values.",
                    },
                    "openpyxl-api-pitfalls": {
                        "title": "Openpyxl API Pitfalls",
                        "keywords": "openpyxl lookup iter_rows data_only",
                        "trigger": "lookup or API behavior affects correctness.",
                        "decision": "Solve workbook/API semantics before final writeback.",
                        "verification": "Save and reopen; verify API branches.",
                        "fallback": "Switch to supported iterator or lookup patterns.",
                    },
                    "workbook-grounded-discovery": {
                        "title": "Workbook Grounded Discovery",
                        "keywords": "workbook headers lookup key",
                        "trigger": "headers or lookup keys must be discovered.",
                        "decision": "Require unique workbook-visible matches.",
                        "verification": "Check source/target positions against labels.",
                        "fallback": "Use secondary cues or fail closed.",
                    },
                    "target-range-hygiene": {
                        "title": "Target Range Hygiene",
                        "keywords": "target range changed cells",
                        "trigger": "writes may affect target ranges.",
                        "decision": "Build allowed writes before mutation.",
                        "verification": "Audit changed cells.",
                        "fallback": "Restore extra cells from snapshot.",
                    },
                },
                "units": [
                    {
                        "unit_id": "literal-direct",
                        "anchor": "formula-vs-literal-output",
                        "confidence": 0.8,
                        "source_path": "external/formula.md",
                        "source_excerpt": "Never write Excel formulas; compute final values in Python and write results as values.",
                    },
                    {
                        "unit_id": "openpyxl-lookup-guard",
                        "anchor": "openpyxl-api-pitfalls",
                        "confidence": 0.7,
                        "source_path": "external/openpyxl.md",
                        "source_excerpt": "Use iter_rows with values_only=False when coordinates or lookup keys matter; save and reopen.",
                    },
                    {
                        "unit_id": "workbook-key-guard",
                        "anchor": "workbook-grounded-discovery",
                        "confidence": 0.7,
                        "source_path": "external/workbook.md",
                        "source_excerpt": "Require a unique match from workbook-visible headers and nearby labels before lookup.",
                    },
                    {
                        "unit_id": "target-audit-guard",
                        "anchor": "target-range-hygiene",
                        "confidence": 0.7,
                        "source_path": "external/target.md",
                        "source_excerpt": "Build allowed target cells, snapshot sources, and audit changed cells after writeback.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    outcomes = tmp_path / "external_unit_outcomes.jsonl"
    outcomes.write_text(
        json.dumps(
            {
                "unit_id": "literal-direct",
                "anchor": "formula-vs-literal-output",
                "used_in_candidate": True,
                "helped_task_ids": ["36764", "57354"],
                "hurt_task_ids": ["54196"],
                "side_effect": "helped_target_but_hurt_preservation_or_batch",
                "guard_anchors": ["openpyxl-api-pitfalls", "workbook-grounded-discovery"],
                "hurt_reason": "lookup/API semantic matching should be solved before final write/readback",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    diagnosis = tmp_path / "batch_diagnoses.md"
    diagnosis.write_text("formula-vs-literal-output residual formulas harmed final values", encoding="utf-8")

    payload = retrieve_external_knowledge(
        knowledge_index_path=index_path,
        diagnoses_path=diagnosis,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        output_md_path=tmp_path / "selected.md",
        output_json_path=tmp_path / "selected.json",
        external_unit_outcomes_path=outcomes,
        preferred_anchor="formula-vs-literal-output",
        max_anchors=1,
        max_units_per_anchor=1,
    )

    block = payload["matched"][0]
    assert block["anchor"] == "formula-vs-literal-output"
    assert block["units"][0]["outcome_summary"]["hurt_task_ids"] == ["54196"]
    guard_anchors = [guard["anchor"] for guard in block["guard_knowledge"]]
    assert "openpyxl-api-pitfalls" in guard_anchors
    assert "workbook-grounded-discovery" in guard_anchors
    selected = (tmp_path / "selected.md").read_text(encoding="utf-8")
    assert "#### Conflict Guard Knowledge" in selected
    assert "lookup/API semantic matching" in selected
    assert "External Unit Outcome Memory" in selected
    assert "hurt_tasks=['54196']" in selected


def test_patcher_prompt_requires_selected_external_context() -> None:
    assert "external_knowledge_selected.md" in PATCHER_PROMPT
    assert "Use only the selected units" in PATCHER_PROMPT
    assert "No external-knowledge-only patch" in PATCHER_PROMPT
    assert "Do not silently use or silently drop selected" in PATCHER_PROMPT
    assert "supports_current_anchor" in PATCHER_PROMPT
    assert "conflicts_with_current_anchor" in PATCHER_PROMPT
    assert "EXTERNAL_KNOWLEDGE_AUDIT" in PATCHER_PROMPT
    assert "external_units_used" in PATCHER_PROMPT
    assert "external_units_ignored" in PATCHER_PROMPT
    assert "ignore_reason" in PATCHER_PROMPT
    assert "external_knowledge_effect" in PATCHER_PROMPT
    assert "external_scope_boundary" in PATCHER_PROMPT
    assert "Anchor-Level Reference Upgrade Proposal" in PATCHER_PROMPT
    assert "Conflict Guard Knowledge" in PATCHER_PROMPT
    assert "External Unit Outcome Memory" in PATCHER_PROMPT
    assert "workbook-grounded-discovery" in PATCHER_PROMPT
    assert "target-range-hygiene" in PATCHER_PROMPT
    assert "openpyxl-api-pitfalls" in PATCHER_PROMPT
    assert "only improve names or wording" in PATCHER_PROMPT

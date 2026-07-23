import json
from pathlib import Path

from external_skills.outcomes import (
    build_external_unit_outcome_records,
    parse_external_knowledge_decision,
    write_external_unit_outcome_context,
)


def _write_selected(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "matched": [
                    {
                        "anchor": "formula-vs-literal-output",
                        "alias_for": "formula-vs-direct-assignment",
                        "alias_policy": "spreadsheetbench_literal_boundary_default",
                        "score": 71,
                        "decision_rule": "Default to literal output unless explicit live formulas are required.",
                        "units": [
                            {"unit_id": "unit-a", "anchor": "formula-vs-literal-output"},
                            {"unit_id": "unit-b", "anchor": "formula-vs-literal-output"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def _write_selected_with_guard(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "matched": [
                    {
                        "anchor": "formula-vs-literal-output",
                        "score": 88,
                        "decision_rule": "Compute final values and save literals.",
                        "units": [
                            {
                                "unit_id": "literal-verification",
                                "anchor": "formula-vs-literal-output",
                                "verification_check": "reopen and verify no residual formula strings",
                            },
                            {
                                "unit_id": "literal-fallback",
                                "anchor": "formula-vs-literal-output",
                                "fallback_on_mismatch": "overwrite formula strings with computed literals",
                            },
                        ],
                        "guard_knowledge": [
                            {
                                "anchor": "openpyxl-api-pitfalls",
                                "reason": "guard formula/literal changes against API regressions",
                                "decision_rule": "Use the correct workbook load mode.",
                                "units": [
                                    {
                                        "unit_id": "openpyxl-guard",
                                        "anchor": "openpyxl-api-pitfalls",
                                        "verification_check": "save and reopen workbook",
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_parse_external_knowledge_decision_fields(tmp_path: Path) -> None:
    selected = tmp_path / "selected.json"
    _write_selected(selected)
    output = "\n".join(
        [
            "EXTERNAL_KNOWLEDGE_AUDIT",
            "external_units_used: [\"unit-a\"]",
            "external_units_ignored: [\"unit-b\"]",
            "ignore_reason: already_covered",
            "external_knowledge_effect: verification",
            "external_scope_boundary: final write/readback only",
        ]
    )

    decision = parse_external_knowledge_decision(output, selected_json_path=selected)

    assert decision["parse_status"] == "parsed"
    assert decision["audit_block_present"] is True
    assert decision["external_units_used"] == ["unit-a"]
    assert decision["external_units_ignored"] == ["unit-b"]
    assert decision["ignore_reason"] == "already_covered"
    assert decision["external_knowledge_effect"] == "verification"
    assert decision["external_scope_boundary"] == "final write/readback only"


def test_parse_external_knowledge_decision_skips_quarantined_dynamic_units(
    tmp_path: Path,
) -> None:
    selected = tmp_path / "selected.json"
    selected.write_text(
        json.dumps(
            {
                "matched": [
                    {
                        "anchor": "formula-vs-literal-output",
                        "score": 71,
                        "decision_rule": "Compute final values and save literals.",
                        "units": [
                            {
                                "unit_id": "dynamic-evidence-only",
                                "anchor": "formula-vs-literal-output",
                                "dynamic": True,
                                "patch_context_allowed": False,
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    output = "\n".join(
        [
            "EXTERNAL_KNOWLEDGE_AUDIT",
            "external_units_used: []",
            "external_units_ignored: []",
            "ignore_reason: already_covered",
            "external_knowledge_effect: none",
        ]
    )

    decision = parse_external_knowledge_decision(output, selected_json_path=selected)

    assert decision["external_units_selected"] == []
    assert decision["external_units_used"] == []
    assert decision["external_units_ignored"] == []


def test_parse_external_knowledge_decision_accounts_for_guard_units_and_infers_used(
    tmp_path: Path,
) -> None:
    selected = tmp_path / "selected.json"
    _write_selected_with_guard(selected)
    output = "\n".join(
        [
            "EXTERNAL_KNOWLEDGE_AUDIT",
            "external_units_used: []",
            'external_units_ignored: ["literal-verification", "literal-fallback", "openpyxl-guard"]',
            "ignore_reason: already_covered",
            "external_knowledge_effect: verification",
        ]
    )

    decision = parse_external_knowledge_decision(output, selected_json_path=selected)

    assert decision["parse_status"] == "partial_decision"
    assert set(decision["external_units_selected"]) == {
        "literal-verification",
        "literal-fallback",
        "openpyxl-guard",
    }
    assert decision["external_units_used"] == ["literal-verification", "literal-fallback"]
    assert decision["external_units_ignored"] == ["openpyxl-guard"]
    assert not any(issue.startswith("unknown_ignored_units") for issue in decision["decision_issues"])
    assert any(
        issue.startswith("inferred_used_units_from_effect:")
        for issue in decision["decision_issues"]
    )


def test_parse_external_knowledge_decision_missing_audit_defaults_to_ignored(tmp_path: Path) -> None:
    selected = tmp_path / "selected.json"
    _write_selected(selected)

    decision = parse_external_knowledge_decision("patched without audit", selected_json_path=selected)

    assert decision["parse_status"] == "missing_decision"
    assert decision["external_units_used"] == []
    assert decision["external_units_ignored"] == ["unit-a", "unit-b"]
    assert decision["ignore_reason"] == "decision_missing"
    assert decision["external_knowledge_effect"] == "none"
    assert decision["decision_quality"] == "missing"
    assert "missing_external_knowledge_audit" in decision["decision_issues"]


def test_parse_external_knowledge_decision_requires_audit_block(tmp_path: Path) -> None:
    selected = tmp_path / "selected.json"
    _write_selected(selected)
    output = "\n".join(
        [
            "external_units_used: [\"unit-a\"]",
            "external_units_ignored: [\"unit-b\"]",
            "ignore_reason: already_covered",
            "external_knowledge_effect: verification",
        ]
    )

    decision = parse_external_knowledge_decision(output, selected_json_path=selected)

    assert decision["parse_status"] == "partial_decision"
    assert decision["decision_quality"] == "partial"
    assert decision["audit_block_present"] is False
    assert decision["external_units_used"] == ["unit-a"]
    assert decision["external_units_ignored"] == ["unit-b"]
    assert "missing_external_knowledge_audit_block" in decision["decision_issues"]


def test_parse_external_knowledge_decision_marks_partial_and_unknown_units(tmp_path: Path) -> None:
    selected = tmp_path / "selected.json"
    _write_selected(selected)
    output = "\n".join(
        [
            "external_units_used: [\"unit-a\", \"external formula rule\"]",
            "external_units_ignored: []",
            "ignore_reason: already_covered | weak_match | conflicts_with_diagnosis",
            "external_knowledge_effect: none",
        ]
    )

    decision = parse_external_knowledge_decision(output, selected_json_path=selected)

    assert decision["parse_status"] == "partial_decision"
    assert decision["decision_quality"] == "partial"
    assert decision["external_units_used"] == ["unit-a"]
    assert decision["external_units_ignored"] == ["unit-b"]
    assert decision["ignore_reason"] == "not_reported"
    assert "unknown_used_units:external formula rule" in decision["decision_issues"]
    assert any(issue.startswith("invalid_ignore_reason:") for issue in decision["decision_issues"])
    assert "used_units_with_no_effect" in decision["decision_issues"]


def test_parse_external_knowledge_decision_extracts_per_unit_ignore_reasons(tmp_path: Path) -> None:
    selected = tmp_path / "selected.json"
    _write_selected(selected)
    output = "\n".join(
        [
            "EXTERNAL_KNOWLEDGE_AUDIT",
            "external_units_used: [\"unit-a\"]",
            "external_units_ignored: [\"unit-b\"]",
            "- unit-b: conflicts_with_diagnosis because it points toward live formulas.",
            "ignore_reason: conflicts_with_diagnosis",
            "external_knowledge_effect: verification",
        ]
    )

    decision = parse_external_knowledge_decision(output, selected_json_path=selected)

    assert decision["decision_quality"] == "complete"
    assert decision["per_unit_ignore_reasons"] == {"unit-b": "conflicts_with_diagnosis"}


def test_parse_external_knowledge_decision_used_units_win_over_ignore_reasons(tmp_path: Path) -> None:
    selected = tmp_path / "selected.json"
    _write_selected(selected)
    output = "\n".join(
        [
            "EXTERNAL_KNOWLEDGE_AUDIT",
            "external_units_used: [\"unit-a\"]",
            "external_units_ignored: [\"unit-a\", \"unit-b\"]",
            "- unit-a: already_covered but still shaped the L3 structure.",
            "- unit-b: weak_match.",
            "ignore_reason: weak_match",
            "external_knowledge_effect: L3_structure",
        ]
    )

    decision = parse_external_knowledge_decision(output, selected_json_path=selected)

    assert decision["external_units_used"] == ["unit-a"]
    assert decision["external_units_ignored"] == ["unit-b"]
    assert decision["per_unit_ignore_reasons"] == {"unit-b": "weak_match"}
    assert "used_units_removed_from_ignored:unit-a" in decision["decision_issues"]
    assert "used_units_removed_from_per_unit_ignore:unit-a" in decision["decision_issues"]


def test_external_unit_outcome_records_include_alias_and_parent_delta(tmp_path: Path) -> None:
    selected = tmp_path / "selected.json"
    _write_selected(selected)
    decision = {
        "parse_status": "parsed",
        "decision_quality": "complete",
        "decision_issues": [],
        "external_units_used": ["unit-a"],
        "external_units_ignored": ["unit-b"],
        "ignore_reason": "already_covered",
        "external_knowledge_effect": "verification",
        "external_scope_boundary": "final write/readback only",
        "per_unit_ignore_reasons": {},
    }
    candidate = {
        "index": 2,
        "target": {"pattern_id": "p-formula", "anchor": "formula-vs-direct-assignment"},
        "changed_files": ["SKILL.md", "references/formula-vs-literal-output.md"],
        "status": "evaluated",
        "hard": 0.75,
        "soft": 0.8,
        "package_health": {"fatal_count": 0, "warning_count": 1},
        "target_eval": {"task_ids": ["task-a"]},
    }

    rows = build_external_unit_outcome_records(
        iteration=3,
        candidate=candidate,
        selected_json_path=selected,
        decision=decision,
        parent_hard=0.5,
        parent_soft=0.7,
        selected_source="survivor:2",
    )

    assert len(rows) == 2
    used_row = next(row for row in rows if row["unit_id"] == "unit-a")
    ignored_row = next(row for row in rows if row["unit_id"] == "unit-b")
    assert used_row["selected_anchor_alias_for"] == "formula-vs-direct-assignment"
    assert used_row["selected_anchor_alias_policy"] == "spreadsheetbench_literal_boundary_default"
    assert used_row["retrieval_score"] == 71
    assert used_row["semantic_node"] == "operation_decision"
    assert "blank-zero-placeholder" in used_row["related_anchors"]
    assert used_row["composition_issue"] is False
    assert used_row["decision_quality"] == "complete"
    assert used_row["candidate_hard_delta"] == 0.25
    assert used_row["candidate_soft_delta"] == 0.10000000000000009
    assert used_row["used_and_accepted"] is True
    assert used_row["used_and_improved"] is True
    assert used_row["used_and_regressed"] is False
    assert ignored_row["ignored_by_candidate"] is True


def test_external_unit_outcome_records_capture_helped_hurt_and_guards(tmp_path: Path) -> None:
    selected = tmp_path / "selected.json"
    _write_selected(selected)
    decision = {
        "parse_status": "parsed",
        "decision_quality": "complete",
        "decision_issues": [],
        "external_units_used": ["unit-a"],
        "external_units_ignored": ["unit-b"],
        "ignore_reason": "weak_match",
        "external_knowledge_effect": "code_pattern",
        "external_scope_boundary": "formula/literal is final writeback only",
        "per_unit_ignore_reasons": {},
    }
    candidate = {
        "index": 0,
        "target": {
            "pattern_id": "formula-vs-literal-output",
            "label": "literal output should not override lookup key matching",
            "anchor": "formula-vs-literal-output",
        },
        "changed_files": ["references/formula-vs-literal-output.md"],
        "status": "scored",
        "hard": 0.66,
        "soft": 0.69,
        "package_health": {"fatal_count": 0, "warning_count": 0},
        "target_eval": {
            "matched_task_ids": ["36764", "57354"],
            "parent_hard": 0.0,
            "hard": 1.0,
            "parent_soft": 0.0,
            "soft": 1.0,
        },
        "pattern_effect": {
            "pattern_outcome": "resolved_locally_rejected_globally",
            "reuse_role": "local_donor",
            "resolved_task_ids": ["36764", "57354"],
            "broken_task_ids": ["54196"],
            "rejection_reason": "lookup/API semantic matching should be preserved",
        },
    }

    rows = build_external_unit_outcome_records(
        iteration=2,
        candidate=candidate,
        selected_json_path=selected,
        decision=decision,
        parent_hard=0.33,
        parent_soft=0.33,
        selected_source="fallback_survivor:1",
    )

    used_row = next(row for row in rows if row["unit_id"] == "unit-a")
    assert used_row["helped_task_ids"] == ["36764", "57354"]
    assert used_row["hurt_task_ids"] == ["54196"]
    assert used_row["side_effect"] == "helped_target_but_hurt_preservation_or_batch"
    assert "openpyxl-api-pitfalls" in used_row["guard_anchors"]
    assert "lookup/API semantic matching" in used_row["hurt_reason"]
    assert used_row["external_scope_boundary"] == "formula/literal is final writeback only"
    assert used_row["semantic_node"] == "operation_decision"
    assert "blank-zero-placeholder" in used_row["related_anchors"]


def test_write_external_unit_outcome_context_summarizes_unit_effects(tmp_path: Path) -> None:
    rows = [
        {
            "iteration": 1,
            "candidate_index": 0,
            "unit_id": "unit-a",
            "anchor": "formula-vs-literal-output",
            "used_in_candidate": True,
            "accepted": True,
            "used_and_improved": True,
            "used_and_regressed": False,
            "helped_task_ids": ["36764"],
            "hurt_task_ids": [],
            "guard_anchors": ["openpyxl-api-pitfalls"],
            "side_effect": "helped_target",
            "ignored_by_candidate": False,
            "candidate_hard_delta": 0.25,
            "candidate_soft_delta": 0.1,
            "external_knowledge_effect": "verification",
            "decision_quality": "complete",
            "selected_anchor_alias_policy": "spreadsheetbench_literal_boundary_default",
            "semantic_node": "operation_decision",
            "related_anchors": ["blank-zero-placeholder", "aggregation-order-preservation"],
            "composition_issue": False,
        },
        {
            "iteration": 1,
            "candidate_index": 1,
            "unit_id": "unit-b",
            "anchor": "target-range-hygiene",
            "used_in_candidate": False,
            "ignored_by_candidate": True,
            "ignore_reason": "weak_match",
            "external_knowledge_effect": "none",
            "decision_quality": "partial",
            "decision_issues": ["ignored_units_without_reason"],
            "semantic_node": "target_range_binding",
            "related_anchors": ["workbook-grounded-discovery"],
            "composition_issue": False,
        },
    ]
    jsonl = tmp_path / "external_unit_outcomes.jsonl"
    jsonl.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    context_path = write_external_unit_outcome_context(
        jsonl,
        tmp_path / "external_unit_outcome_context.md",
    )
    text = context_path.read_text(encoding="utf-8")

    assert "# External Unit Outcome Memory" in text
    assert "## Node-Aware Composition Summary" in text
    assert "`operation_decision` selected=1 used=1 improved=1 regressed=0" in text
    assert "related_anchors=aggregation-order-preservation,blank-zero-placeholder" in text
    assert "`formula-vs-literal-output` selected=1 used=1 improved=1 regressed=0" in text
    assert "`unit-a` anchor=formula-vs-literal-output" in text
    assert "alias_policies=spreadsheetbench_literal_boundary_default" in text
    assert "helped_tasks=36764" in text
    assert "guard_anchors=openpyxl-api-pitfalls" in text
    assert "ignore_reasons=weak_match" in text
    assert "decision_quality=complete" in text
    assert "decision_issues=ignored_units_without_reason" in text

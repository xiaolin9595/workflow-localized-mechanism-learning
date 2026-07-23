import json
from pathlib import Path

from pipeline.training import (
    _attach_external_unit_outcomes_to_iter_result,
    _record_external_unit_patch_outcomes,
)


def test_attach_external_unit_outcomes_to_iter_result_records_summary() -> None:
    iter_result = {"iteration": 1, "result": "patched"}
    outcome_record = {
        "status": "recorded",
        "rows_appended": 21,
        "decision_parse_status": "partial_decision",
    }

    updated = _attach_external_unit_outcomes_to_iter_result(
        iter_result,
        outcome_record,
    )

    assert updated is iter_result
    assert updated["external_unit_outcomes"] == outcome_record


def test_record_external_unit_patch_outcomes_appends_workflow_binding_rows(tmp_path: Path) -> None:
    selected = tmp_path / "external_knowledge_selected.json"
    selected.write_text(
        json.dumps(
            {
                "selected_anchors": ["matching-normalization"],
                "matched": [
                    {
                        "anchor": "matching-normalization",
                        "score": 91,
                        "workflow_bindings": [
                            {
                                "binding_id": "binding-1",
                                "anchor": "matching-normalization",
                                "workflow_node": "display_normalization",
                                "edit_kind": "guard_clause_update",
                                "patch_edit_hint": "tighten_scope",
                                "patch_section_hint": "Do Not Generalize",
                                "primary_file_hint": "xlsx/references/matching-normalization.md",
                                "claim_refs": [
                                    {
                                        "unit_id": "unit-a",
                                        "claim_type": "do_not",
                                        "claim": "Do not strip display text.",
                                        "source_span": "Do not strip display text.",
                                    }
                                ],
                            }
                        ],
                        "units": [
                            {"unit_id": "unit-a", "anchor": "matching-normalization"},
                            {"unit_id": "unit-b", "anchor": "matching-normalization"},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    patch_output = "\n".join(
        [
            "EXTERNAL_KNOWLEDGE_AUDIT",
            'external_units_used: ["unit-a"]',
            'external_units_ignored: ["unit-b"]',
            "ignore_reason: already_covered",
            "external_knowledge_effect: L3_structure",
        ]
    )
    out = tmp_path / "external_unit_outcomes.jsonl"

    summary = _record_external_unit_patch_outcomes(
        iteration=2,
        patch_output=patch_output,
        selected_external_json_path=selected,
        external_unit_outcomes_path=out,
        patch_workflow_hit={
            "workflow_binding_ids": ["binding-1"],
            "workflow_node": "display_normalization",
            "workflow_edit_kind": "guard_clause_update",
            "workflow_patch_edit_hint": "tighten_scope",
            "workflow_claim_unit_ids": ["unit-a"],
            "workflow_claim_types": ["do_not"],
            "binding_location_hit": True,
            "changed_files": ["xlsx/references/matching-normalization.md"],
            "changed_sections": {
                "xlsx/references/matching-normalization.md": ["Do Not Generalize"]
            },
        },
        changed_files=["xlsx/references/matching-normalization.md"],
        patch_result="patched",
        pre_correct=8,
        batch_size=10,
        pre_soft_accuracy=0.82,
        package_health_after={"fatal_count": 0, "warning_count": 0},
        candidate_hard=0.9,
        candidate_soft=0.91,
    )

    assert summary["status"] == "recorded"
    assert summary["rows_appended"] == 2
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    used_row = next(row for row in rows if row["unit_id"] == "unit-a")
    assert used_row["workflow_binding_ids"] == ["binding-1"]
    assert used_row["binding_location_hit"] is True
    assert used_row["workflow_edit_kind"] == "guard_clause_update"
    assert used_row["candidate_hard_delta"] > 0
    assert used_row["candidate_soft_delta"] > 0
    assert used_row["used_and_improved"] is True


def test_record_external_unit_patch_outcomes_skips_rejected_or_missing_audit(
    tmp_path: Path,
) -> None:
    selected = tmp_path / "external_knowledge_selected.json"
    selected.write_text(
        json.dumps(
            {
                "selected_anchors": ["formula-vs-literal-output"],
                "matched": [
                    {
                        "anchor": "formula-vs-literal-output",
                        "units": [
                            {"unit_id": "unit-a", "anchor": "formula-vs-literal-output"}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "external_unit_outcomes.jsonl"

    rejected = _record_external_unit_patch_outcomes(
        iteration=1,
        patch_output="patched without audit",
        selected_external_json_path=selected,
        external_unit_outcomes_path=out,
        patch_workflow_hit={},
        changed_files=[],
        patch_result="patch_rejected_workflow_guard",
        pre_correct=1,
        batch_size=4,
        pre_soft_accuracy=0.25,
        package_health_after={"fatal_count": 0, "warning_count": 0},
    )

    assert rejected["status"] == "skipped_rejected_patch"
    assert rejected["rows_appended"] == 0
    assert not out.exists()

    missing_audit = _record_external_unit_patch_outcomes(
        iteration=1,
        patch_output="patched without audit",
        selected_external_json_path=selected,
        external_unit_outcomes_path=out,
        patch_workflow_hit={"binding_location_hit": True},
        changed_files=["xlsx/references/formula-vs-literal-output.md"],
        patch_result="patched",
        pre_correct=1,
        batch_size=4,
        pre_soft_accuracy=0.25,
        package_health_after={"fatal_count": 0, "warning_count": 0},
    )

    assert missing_audit["status"] == "skipped_missing_external_audit"
    assert missing_audit["rows_appended"] == 0
    assert missing_audit["decision_parse_status"] == "missing_decision"
    assert not out.exists()

    incomplete = _record_external_unit_patch_outcomes(
        iteration=1,
        patch_output="[PATCH ERROR] executor_tool_call_limit_after_20",
        selected_external_json_path=selected,
        external_unit_outcomes_path=out,
        patch_workflow_hit={"binding_location_hit": True},
        changed_files=["xlsx/references/formula-vs-literal-output.md"],
        patch_result="patched",
        pre_correct=1,
        batch_size=4,
        pre_soft_accuracy=0.25,
        package_health_after={"fatal_count": 0, "warning_count": 0},
    )

    assert incomplete["status"] == "skipped_incomplete_patch_audit"
    assert incomplete["rows_appended"] == 0
    assert incomplete["decision_quality"] == "tool_limit_missing_audit"
    assert incomplete["decision_parse_status"] == "patcher_incomplete"
    assert not out.exists()

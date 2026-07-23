import json
from pathlib import Path

from pipeline.diagnoser import (
    assemble_diagnoses,
    build_workflow_hint_record,
    parse_diagnosis_fields,
    write_workflow_hints_jsonl,
)


def test_parse_diagnosis_fields_includes_workflow_hint_fields() -> None:
    fields = parse_diagnosis_fields(
        "\n".join(
            [
                "LABEL: Lookup placement failure",
                "LIKELY_ANCHOR: lookup-merge",
                "WORKFLOW_NODE_HINT: patch",
                "PATCH_SECTION_HINT: Verification",
                "PATCH_EDIT_HINT: edit_existing_l3",
                "PRIMARY_FILE_HINT: xlsx/references/lookup-merge.md",
                "SECONDARY_FILES_HINT: xlsx/SKILL.md, xlsx/references/target-range-hygiene.md",
                "RELATED_VERIFIER_HINT: verify destination cells after save",
            ]
        )
    )

    assert fields["workflow_node_hint"] == "patch"
    assert fields["patch_section_hint"] == "Verification"
    assert fields["patch_edit_hint"] == "edit_existing_l3"
    assert fields["primary_file_hint"] == "xlsx/references/lookup-merge.md"
    assert fields["secondary_files_hint"] == "xlsx/SKILL.md, xlsx/references/target-range-hygiene.md"
    assert fields["related_verifier_hint"] == "verify destination cells after save"


def test_build_workflow_hint_record_marks_usable_target_facing_hint() -> None:
    diagnosis = {
        "id": "task-1",
        "type": "failure",
        "diagnosis": "\n".join(
            [
                "LABEL: Lookup placement failure",
                "GENERAL_PATTERN: lookup add interpreted as arithmetic",
                "SKILL_CONTROLLABLE: yes",
                "LIKELY_ANCHOR: lookup-merge",
                "SCOPE_BOUNDARY: lookup-and-place assignment tasks",
                "RECOMMENDED_SKILL_LOCATION: L3_reference",
                "CONFIDENCE: high",
                "WORKFLOW_NODE_HINT: patch",
                "PATCH_SECTION_HINT: Verification",
                "PATCH_EDIT_HINT: edit_existing_l3",
                "PRIMARY_FILE_HINT: xlsx/references/lookup-merge.md",
                "SECONDARY_FILES_HINT: xlsx/SKILL.md",
                "RELATED_VERIFIER_HINT: verify destination cells after save",
            ]
        ),
    }

    record = build_workflow_hint_record(diagnosis)

    assert record["schema_version"] == 1
    assert record["task_id"] == "task-1"
    assert record["status"] == "usable"
    assert record["target_facing"] is True
    assert record["anchor"] == "lookup-merge"
    assert record["workflow_node_hint"] == "patch"
    assert record["patch_section_hint"] == "Verification"
    assert record["patch_edit_hint"] == "edit_existing_l3"
    assert record["primary_file_hint"] == "xlsx/references/lookup-merge.md"
    assert record["secondary_files_hint"] == ["xlsx/SKILL.md"]
    assert record["ignore_reasons"] == []


def test_build_workflow_hint_record_infers_minimal_patch_hint_from_anchor() -> None:
    diagnosis = {
        "id": "task-legacy",
        "type": "failure",
        "diagnosis": "\n".join(
            [
                "LABEL: Literal output failure",
                "GENERAL_PATTERN: workbook writes stale cached formula value",
                "SKILL_CONTROLLABLE: yes",
                "LIKELY_ANCHOR: formula-vs-literal-output",
                "SCOPE_BOUNDARY: tasks requiring computed workbook values",
                "RECOMMENDED_SKILL_LOCATION: L3_reference",
                "CONFIDENCE: medium",
            ]
        ),
    }

    record = build_workflow_hint_record(diagnosis)

    assert record["status"] == "partial"
    assert record["target_facing"] is True
    assert record["workflow_node_hint"] == "patch"
    assert record["patch_edit_hint"] == "edit_existing_l3"
    assert record["patch_section_hint"] == "Decision Rule"
    assert record["primary_file_hint"] == "xlsx/references/formula-vs-literal-output.md"
    assert "workflow_hints_inferred" in record["warnings"]
    assert "missing_workflow_hints" not in record["warnings"]


def test_build_workflow_hint_record_drops_invalid_files_and_unknown_edit_kind() -> None:
    record = build_workflow_hint_record(
        {
            "id": 7,
            "type": "failure",
            "diagnosis": "\n".join(
                [
                    "SKILL_CONTROLLABLE: yes",
                    "LIKELY_ANCHOR: lookup-merge",
                    "WORKFLOW_NODE_HINT: patch",
                    "PATCH_EDIT_HINT: rewrite_everything",
                    "PRIMARY_FILE_HINT: ../outside.md",
                    "SECONDARY_FILES_HINT: xlsx/references/ok.md, /tmp/outside.md",
                ]
            ),
        }
    )

    assert record["status"] == "partial"
    assert record["patch_edit_hint"] == ""
    assert record["primary_file_hint"] == ""
    assert record["secondary_files_hint"] == ["xlsx/references/ok.md"]
    assert "unknown_patch_edit_hint" in record["warnings"]
    assert "invalid_primary_file_hint" in record["warnings"]
    assert "invalid_secondary_file_hint" in record["warnings"]


def test_build_workflow_hint_record_ignores_non_target_facing_diagnosis() -> None:
    record = build_workflow_hint_record(
        {
            "id": "infra",
            "type": "failure",
            "diagnosis": "\n".join(
                [
                    "SKILL_CONTROLLABLE: no",
                    "LIKELY_ANCHOR: none",
                    "PATCH_EDIT_HINT: no_target_facing_patch",
                    "WORKFLOW_NODE_HINT: patch",
                ]
            ),
        }
    )

    assert record["status"] == "ignored"
    assert record["target_facing"] is False
    assert "non_target_facing_diagnosis" in record["ignore_reasons"]
    assert "missing_anchor" in record["ignore_reasons"]
    assert "no_target_facing_patch" in record["ignore_reasons"]


def test_write_workflow_hints_jsonl_and_assemble_sidecars(tmp_path: Path) -> None:
    diagnoses = [
        {
            "id": "task-1",
            "type": "failure",
            "diagnosis": "\n".join(
                [
                    "SKILL_CONTROLLABLE: yes",
                    "LIKELY_ANCHOR: lookup-merge",
                    "WORKFLOW_NODE_HINT: patch",
                    "PATCH_EDIT_HINT: edit_existing_l3",
                    "PRIMARY_FILE_HINT: xlsx/references/lookup-merge.md",
                ]
            ),
        }
    ]
    assessments = [
        {
            "id": "task-1",
            "accuracy": {"accuracy": 0.25},
            "task_workdir": "/tmp/work/task-1",
        }
    ]

    sidecar = tmp_path / "workflow_hints.jsonl"
    summary = write_workflow_hints_jsonl(diagnoses, assessments, sidecar)
    rows = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines()]

    assert summary["records"] == 1
    assert summary["status_counts"] == {"usable": 1}
    assert rows[0]["accuracy"] == 0.25

    batch_path = assemble_diagnoses(diagnoses, assessments, tmp_path / "batch_diagnoses.md")
    assert batch_path.exists()
    assert (tmp_path / "workflow_hints.jsonl").exists()
    summary_payload = json.loads((tmp_path / "workflow_hints_summary.json").read_text(encoding="utf-8"))
    assert summary_payload["status_counts"] == {"usable": 1}

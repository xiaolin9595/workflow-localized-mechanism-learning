import json
from pathlib import Path

from pipeline.patcher import (
    _build_workflow_localization_context,
    _compute_patch_workflow_hit,
    _merge_workflow_localization_context,
    _parse_workflow_localization_audit,
    _render_workflow_localization_context,
)


def test_merge_workflow_localization_prefers_diagnosis_and_fills_from_retriever() -> None:
    context = _merge_workflow_localization_context(
        diagnosis_hints=[
            {
                "source": "diagnoser",
                "status": "usable",
                "target_facing": True,
                "task_id": "task-1",
                "anchor": "lookup-merge",
                "primary_file_hint": "xlsx/references/lookup-merge.md",
                "patch_edit_hint": "edit_existing_l3",
            }
        ],
        retriever_hints=[
            {
                "source": "retriever",
                "status": "usable",
                "anchor": "lookup-merge",
                "primary_file_hint": "xlsx/references/other.md",
                "patch_section_hint": "Verification",
            }
        ],
        extractor_hints=[
            {
                "source": "dynamic_extractor",
                "status": "usable",
                "anchor": "lookup-merge",
                "related_verifier_hint": "save/reopen destination cells",
            }
        ],
    )

    assert context["context_status"] == "conflicted"
    target = context["targets"][0]
    assert target["primary_file_hint"] == "xlsx/references/lookup-merge.md"
    assert target["patch_section_hint"] == "Verification"
    assert target["related_verifier_hint"] == "save/reopen destination cells"
    assert target["patch_edit_hint"] == "edit_existing_l3"
    assert target["diagnosis_task_ids"] == ["task-1"]
    assert context["conflicts"][0]["field"] == "primary_file_hint"


def test_build_workflow_localization_context_reads_sidecar_and_external_json(tmp_path: Path) -> None:
    batch = tmp_path / "batch_diagnoses.md"
    batch.write_text("diagnoses", encoding="utf-8")
    (tmp_path / "workflow_hints.jsonl").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": "diagnoser",
                "status": "usable",
                "target_facing": True,
                "task_id": "task-1",
                "anchor": "target-range-hygiene",
                "primary_file_hint": "xlsx/references/target-range-hygiene.md",
                "patch_edit_hint": "edit_existing_l3",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    external_md = tmp_path / "external_knowledge_context.md"
    external_md.write_text("external", encoding="utf-8")
    external_md.with_suffix(".json").write_text(
        json.dumps(
            {
                "matched": [
                    {
                        "anchor": "target-range-hygiene",
                        "reference_upgrade_proposal": {
                            "target_reference": "references/target-range-hygiene.md",
                            "upgrade_action": "rewrite_existing_l3_or_add_missing_sections",
                            "required_l3_sections": ["Changed-cell audit after save"],
                            "verification_must_include": ["changed cells stay inside the allowed target set"],
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    context = _build_workflow_localization_context(
        batch_diagnoses_path=batch,
        external_knowledge_context_path=external_md,
    )

    assert context["context_status"] in {"usable", "partial", "conflicted"}
    target = context["targets"][0]
    assert target["anchor"] == "target-range-hygiene"
    assert target["primary_file_hint"] == "xlsx/references/target-range-hygiene.md"
    assert target["patch_section_hint"] == "Changed-cell audit after save"
    rendered = _render_workflow_localization_context(context)
    assert "target-range-hygiene" in rendered
    assert "xlsx/references/target-range-hygiene.md" in rendered


def test_compute_patch_workflow_hit_detects_file_and_section_hit() -> None:
    before = {
        "xlsx/references/target-range-hygiene.md": "\n".join(
            [
                "# Target Range Hygiene",
                "## Verification",
                "Check target cells.",
                "## Fallback",
                "Restore broad edits.",
            ]
        )
    }
    after = {
        "xlsx/references/target-range-hygiene.md": "\n".join(
            [
                "# Target Range Hygiene",
                "## Verification",
                "Check target cells and changed-cell audit after save.",
                "## Fallback",
                "Restore broad edits.",
            ]
        )
    }
    context = {
        "schema_version": 1,
        "context_status": "usable",
        "targets": [
            {
                "anchor": "target-range-hygiene",
                "primary_file_hint": "xlsx/references/target-range-hygiene.md",
                "patch_section_hint": "Verification",
                "patch_edit_hint": "edit_existing_l3",
            }
        ],
    }

    hit = _compute_patch_workflow_hit(context, before, after, {"edit_kind_used": "edit_existing_l3"})

    assert hit["changed_files"] == ["xlsx/references/target-range-hygiene.md"]
    assert hit["changed_sections"]["xlsx/references/target-range-hygiene.md"] == ["Verification"]
    assert hit["hint_file_hit"] == "yes"
    assert hit["hint_section_hit"] == "yes"
    assert hit["edit_kind_hit"] == "matched"


def test_health_repair_context_is_not_applicable() -> None:
    context = _merge_workflow_localization_context(
        diagnosis_hints=[
            {
                "status": "usable",
                "target_facing": True,
                "anchor": "lookup-merge",
                "primary_file_hint": "xlsx/references/lookup-merge.md",
            }
        ],
        health_repair_only=True,
    )

    assert context["context_status"] == "not_applicable"
    assert context["targets"] == []
    assert context["fallback_reason"] == "health_repair_only"


def test_parse_workflow_localization_audit() -> None:
    audit = _parse_workflow_localization_audit(
        """
        Done.

        WORKFLOW_LOCALIZATION_AUDIT
        workflow_context_used: true
        target_file: xlsx/references/lookup-merge.md
        edit_kind_used: edit_existing_l3
        fallback_reason: none

        EXTERNAL_KNOWLEDGE_AUDIT
        """
    )

    assert audit["workflow_context_used"] == "true"
    assert audit["target_file"] == "xlsx/references/lookup-merge.md"
    assert audit["edit_kind_used"] == "edit_existing_l3"
    assert audit["fallback_reason"] == "none"

from pathlib import Path

from external_skills.bootstrap import build_external_bootstrap
from pipeline.anchor_outcomes import (
    append_jsonl,
    build_evolution_repair_outcome_records,
    build_patch_outcome_records,
    refresh_anchor_outcome_context,
)
from pipeline.diagnoser import classify_batch
from pipeline.package_health import (
    dedupe_l2_reference_pointers,
    package_health_issues,
    repair_l3_common_imports,
)


def _write_skill(root: Path, body: str, refs: dict[str, str] | None = None) -> Path:
    skill_dir = root / "xlsx"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: xlsx\ndescription: Spreadsheet skill.\n---\n\n" + body,
        encoding="utf-8",
    )
    refs_dir = skill_dir / "references"
    for name, content in (refs or {}).items():
        refs_dir.mkdir(exist_ok=True)
        (refs_dir / name).write_text(content, encoding="utf-8")
    return skill_dir


def test_package_health_flags_bad_l2(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        "## Core\n\nPrint `ws.max_row` and compare expected=42 got=0 in A1.\n",
    )
    issue_types = {item["type"] for item in package_health_issues(skill_dir)}
    assert "l2_debug_probe_code" in issue_types
    assert "l2_expected_actual_leakage" in issue_types
    assert "l2_task_specific_coordinates" in issue_types


def test_package_health_rejects_optimizer_memory_leakage(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        "## Core\n\nRead references/diagnosis-time-budget.md when diagnoser_timeout happens.\n",
        {
            "diagnosis-time-budget.md": (
                "# Diagnosis Time Budget\n\n"
                "Trigger: when the diagnoser hits stream_guard or patcher timeout.\n\n"
                "```python\nif timeout:\n    fallback()\nelse:\n    continue_work()\n```\n\n"
                "Verification: check meta-skill outcome.\n\n"
                "Fallback: update optimizer-side memory.\n"
            )
        },
    )
    issue_types = {item["type"] for item in package_health_issues(skill_dir)}
    assert "target_facing_optimizer_memory_leakage" in issue_types
    assert "reference_optimizer_memory_leakage" in issue_types


def test_package_health_rejects_optimizer_audit_sidecar_file(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path, "## Core\n\nUse workbook evidence.\n")
    (skill_dir / ".patch_audit.md").write_text(
        "# Patch Audit\n\nexternal_units_used: []\n",
        encoding="utf-8",
    )

    issues = package_health_issues(skill_dir)
    issue_types = {item["type"] for item in issues}

    assert "target_facing_optimizer_artifact_file" in issue_types


def test_package_health_rejects_append_style_l3_merge(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "## Reference Trigger Index\n"
            "- Read references/formula.md when formulas must be classified. Skip when absent.\n"
        ),
        {
            "formula.md": (
                "# Formula\n\n"
                "Trigger: when formula handling is required.\n\n"
                "```python\n"
                "def verify_formula(value):\n"
                "    if value:\n"
                "        return True\n"
                "    else:\n"
                "        return False\n"
                "```\n\n"
                "Verification: read back target cells.\n\n"
                "Fallback: recompute from workbook evidence.\n\n"
                "## Additional compatible verification branch\n\n"
                "# Formula\n\n"
                "Trigger: duplicate appended branch.\n"
            )
        },
    )

    issue_types = {item["type"] for item in package_health_issues(skill_dir)}

    assert "l3_append_style_merge_artifact" in issue_types


def test_package_health_ignores_markdown_like_comments_inside_code_blocks(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "## Reference Trigger Index\n"
            "- Read references/blank-zero-placeholder.md when time defaults need zeros. Skip when irrelevant.\n"
        ),
        {
            "blank-zero-placeholder.md": (
                "# Blank Zero Placeholder\n\n"
                "Trigger: when fallback rows need a zero value.\n\n"
                "Decision Rule: write numeric zero instead of empty content.\n\n"
                "```python\n"
                "def write_zero(ws):\n"
                "    # OR write a numeric 0 when the format displays time.\n"
                "    ws['A1'] = 0\n"
                "```\n\n"
                "Verification: reopen and check target cells.\n\n"
                "Fallback: re-save with numeric zero.\n"
            )
        },
    )

    issue_types = {item["type"] for item in package_health_issues(skill_dir)}

    assert "l3_append_style_merge_artifact" not in issue_types


def test_package_health_rejects_l3_source_and_diagnosis_leakage(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "## Reference Trigger Index\n"
            "- Read references/join.md when cross-table joins are required. Skip when irrelevant.\n"
        ),
        {
            "join.md": (
                "# Join\n\n"
                "Trigger: when cross-table joins are required.\n\n"
                "```python\n"
                "def join_rows(rows):\n"
                "    if rows:\n"
                "        return rows\n"
                "    else:\n"
                "        return []\n"
                "```\n\n"
                "Verification: compare with the expected result after readback.\n\n"
                "Fallback: on mismatch, rebuild the join keys.\n\n"
                "## Extracted Source Guidance\n"
                "- copied source sentence (source: corpus/foo/SKILL.md)\n"
            )
        },
    )
    issue_types = {item["type"] for item in package_health_issues(skill_dir)}
    assert "l3_expected_actual_diagnosis_leakage" in issue_types
    assert "l3_external_source_excerpt_leakage" in issue_types


def test_package_health_flags_l3_pseudocode_static_errors(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "## Reference Trigger Index\n"
            "- Read references/layout.md when workbook layout must be inferred. Skip when irrelevant.\n"
        ),
        {
            "layout.md": (
                "# Layout\n\n"
                "Trigger: when workbook layout must be inferred.\n\n"
                "```python\n"
                "def discover_layout(ws):\n"
                "    values = []\n"
                "    for cell in ws.iter_rows():\n"
                "        values.append(cell[0].value + col)\n"
                "    if values:\n"
                "        return values\n"
                "    else:\n"
                "        return []\n"
                "```\n\n"
                "Verification: reopen and check discovered positions.\n\n"
                "Fallback: on mismatch, rescan the workbook boundaries.\n"
            )
        },
    )
    issue_types = {item["type"] for item in package_health_issues(skill_dir)}
    assert "l3_code_unresolved_symbol" in issue_types
    assert "l3_openpyxl_iter_rows_cell_confusion" in issue_types


def test_repair_l3_common_imports_adds_safe_imports(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "## Reference Trigger Index\n"
            "- Read references/workbook.md when workbook loading is needed. Skip when irrelevant.\n"
        ),
        {
            "workbook.md": (
                "# Workbook Loading\n\n"
                "Trigger: when workbook loading is needed.\n\n"
                "```python\n"
                "def load_values(path):\n"
                "    if path:\n"
                "        wb = load_workbook(path, data_only=True)\n"
                "        return wb.sheetnames\n"
                "    else:\n"
                "        return []\n"
                "```\n\n"
                "Verification: reopen and read back workbook-visible values.\n\n"
                "Fallback: if loading fails, preserve the original workbook.\n"
            )
        },
    )
    assert any(
        item["type"] == "l3_code_unresolved_symbol"
        and item.get("detail") == "load_workbook"
        for item in package_health_issues(skill_dir)
    )

    report = repair_l3_common_imports(skill_dir, tmp_path / "repair.json")

    assert report["changed"] is True
    assert report["changed_files"] == ["references/workbook.md"]
    text = (skill_dir / "references" / "workbook.md").read_text(encoding="utf-8")
    assert "from openpyxl import load_workbook" in text
    assert not any(item["type"] == "l3_code_unresolved_symbol" for item in package_health_issues(skill_dir))


def test_repair_l3_common_imports_does_not_invent_task_variables(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "## Reference Trigger Index\n"
            "- Read references/formula.md when formula maps are required. Skip when irrelevant.\n"
        ),
        {
            "formula.md": (
                "# Formula Map\n\n"
                "Trigger: when formula maps are required.\n\n"
                "```python\n"
                "def apply_formulas(ws):\n"
                "    if ws:\n"
                "        return formula_map[ws.title]\n"
                "    else:\n"
                "        return None\n"
                "```\n\n"
                "Verification: reopen and read back target cells.\n\n"
                "Fallback: if mismatch remains, preserve original values.\n"
            )
        },
    )

    report = repair_l3_common_imports(skill_dir, tmp_path / "repair.json")

    assert report["changed"] is False
    assert any(
        item["type"] == "l3_code_unresolved_symbol"
        and item.get("detail") == "formula_map"
        for item in package_health_issues(skill_dir)
    )


def test_package_health_flags_l3_placeholder_code(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "## Reference Trigger Index\n"
            "- Read references/fallback.md when a fallback branch is required. Skip when irrelevant.\n"
        ),
        {
            "fallback.md": (
                "# Fallback\n\n"
                "Trigger: when a fallback branch is required.\n\n"
                "```python\n"
                "def apply_fallback(context):\n"
                "    if context.get('applies'):\n"
                "        pass\n"
                "    else:\n"
                "        raise NotImplementedError('TODO')\n"
                "```\n\n"
                "Verification: reopen and check target cells.\n\n"
                "Fallback: on mismatch, use the alternate branch.\n"
            )
        },
    )
    issue_types = {item["type"] for item in package_health_issues(skill_dir)}
    assert "l3_placeholder_code" in issue_types


def test_package_health_allows_zero_placeholder_mechanism_name(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "## Reference Trigger Index\n"
            "- Read references/blank-zero-placeholder.md when time-formatted defaults require zero placeholders. Skip when irrelevant.\n"
        ),
        {
            "blank-zero-placeholder.md": (
                "# Blank Zero Placeholder\n\n"
                "Trigger: when unmatched time-formatted rows require a zero placeholder.\n\n"
                "Decision Rule: write a typed zero rather than an empty string.\n\n"
                "```python\n"
                "from datetime import time\n\n"
                "ZERO_TIME = time(0, 0, 0)\n\n"
                "def write_zero_placeholder(ws, cell_addr):\n"
                "    ws[cell_addr].value = ZERO_TIME\n"
                "```\n\n"
                "Verification: reopen and confirm target cells are not empty strings.\n\n"
                "Fallback: if display is wrong, preserve number format and write numeric 0.\n"
            )
        },
    )
    issue_types = {item["type"] for item in package_health_issues(skill_dir)}
    assert "l3_placeholder_code" not in issue_types


def test_package_health_requires_reference_usage_protocol(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        "## Core\n\nRead references/formula-vs-literal-output.md when formulas may be stale.\n",
        {
            "formula-vs-literal-output.md": (
                "# Formula\n\n"
                "Trigger: when formulas may be stale.\n\n"
                "```python\nif applies:\n    value = compute()\nelse:\n    value = None\n```\n\n"
                "Verification: reopen and check.\n\n"
                "Fallback: on mismatch, recompute literal values.\n"
            )
        },
    )
    issue_types = {item["type"] for item in package_health_issues(skill_dir)}
    assert "missing_reference_usage_protocol" in issue_types


def test_package_health_warns_duplicate_l2_reference_pointer(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "Read references/formula-vs-literal-output.md when formulas may be stale.\n\n"
            "## Reference Trigger Index\n"
            "- Read references/formula-vs-literal-output.md when formulas may be stale.\n"
        ),
        {
            "formula-vs-literal-output.md": (
                "# Formula\n\n"
                "Trigger: when formulas may be stale.\n\n"
                "```python\nif applies:\n    value = compute()\nelse:\n    value = None\n```\n\n"
                "Verification: reopen and check.\n\n"
                "Fallback: on mismatch, recompute literal values.\n"
            )
        },
    )
    issues = package_health_issues(skill_dir)
    duplicate = [item for item in issues if item["type"] == "duplicate_l2_reference_pointer"]
    assert duplicate
    assert duplicate[0]["severity"] == "warning"


def test_dedupe_l2_reference_pointers_keeps_one_clear_entry(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        (
            "## Core Workflow\n\n"
            "- Step 0: Read references/formula-vs-literal-output.md before deciding whether to write formulas.\n\n"
            "## Reference Usage Protocol\n"
            "- Treat every referenced file as part of this skill package.\n"
            "- Before coding, read all applicable references.\n"
            "- Combine multiple references and carry each checklist into solution.py verification.\n"
            "- If reference guidance conflicts with improvisation, prefer the reference.\n\n"
            "## Mandatory Reference Gates\n\n"
            "| Trigger condition | Read |\n"
            "|---|---|\n"
            "- If the task involves final saved values, read references/formula-vs-literal-output.md before coding.\n"
            "| Task gives explicit answer cells | references/target-range-hygiene.md |\n\n"
            "## Common Pitfalls\n\n"
            "- The classification table in references/formula-vs-literal-output.md is authoritative.\n"
        ),
        {
            "formula-vs-literal-output.md": (
                "# Formula\n\n"
                "Trigger: when formulas may be stale.\n\n"
                "```python\nif applies:\n    value = compute()\nelse:\n    value = None\n```\n\n"
                "Verification: reopen and check.\n\n"
                "Fallback: on mismatch, recompute literal values.\n"
            ),
            "target-range-hygiene.md": (
                "# Target\n\n"
                "Trigger: when target cells are explicit.\n\n"
                "```python\nif applies:\n    value = compute()\nelse:\n    value = None\n```\n\n"
                "Verification: reopen and check.\n\n"
                "Fallback: on mismatch, restore non-target cells.\n"
            ),
        },
    )
    report = dedupe_l2_reference_pointers(skill_dir, tmp_path / "dedupe.json")
    text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")

    assert report["changed"] is True
    assert report["after_counts"]["references/formula-vs-literal-output.md"] == 1
    assert text.count("references/formula-vs-literal-output.md") == 1
    assert "| The task involves final saved values | references/formula-vs-literal-output.md |" in text
    assert "- If the task involves final saved values" not in text
    assert "the formula-vs-literal-output reference is authoritative" in text
    assert not [
        item
        for item in package_health_issues(skill_dir)
        if item["type"] == "duplicate_l2_reference_pointer"
    ]


def test_external_bootstrap_builds_package(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus" / "skill_a"
    corpus.mkdir(parents=True)
    (corpus / "SKILL.md").write_text(
        "Use concrete literal values instead of formulas when openpyxl cannot recalculate. "
        "Verify by reopening and reading back target cells.",
        encoding="utf-8",
    )
    report = build_external_bootstrap(corpus_dir=tmp_path / "corpus", output_dir=tmp_path / "out")
    skill_dir = Path(report.initial_skill_dir)
    assert (skill_dir / "SKILL.md").exists()
    assert (skill_dir / "references").exists()
    assert "formula-vs-literal-output" in report.selected_anchors
    issue_types = {item["type"] for item in package_health_issues(skill_dir)}
    assert "l3_external_source_excerpt_leakage" not in issue_types


def test_anchor_outcome_context(tmp_path: Path) -> None:
    records = build_patch_outcome_records(
        iteration=1,
        overlay_path=None,
        diagnoses_path=None,
        changed_files=["SKILL.md"],
        pre_correct=1,
        batch_size=4,
        pre_soft_accuracy=0.5,
        health_before={"fatal_count": 0, "warning_count": 0},
        health_after={"fatal_count": 0, "warning_count": 1},
        patch_output="updated formula anchor",
    )
    memory = tmp_path / "anchor_outcomes.jsonl"
    append_jsonl(memory, records)
    context = refresh_anchor_outcome_context(memory, tmp_path / "context.md")
    assert "Anchor Outcome Memory" in context
    assert "batch-patch" in context


def test_anchor_outcome_records_reverted_patch_with_health_reasons(tmp_path: Path) -> None:
    records = build_patch_outcome_records(
        iteration=2,
        overlay_path=None,
        diagnoses_path=None,
        changed_files=[],
        attempted_files=["SKILL.md", "references/foo.md"],
        patch_reverted=True,
        rejected_health={
            "fatal_count": 2,
            "issues": [
                {
                    "type": "l3_code_unresolved_symbol",
                    "path": "references/foo.md",
                    "detail": "compute_value",
                }
            ],
        },
        pre_correct=0,
        batch_size=2,
        pre_soft_accuracy=0.1,
        health_before={"fatal_count": 0, "warning_count": 0},
        health_after={"fatal_count": 0, "warning_count": 0},
        patch_output="final read-back self check",
    )

    assert records[0]["event"] == "patch_reverted"
    assert records[0]["files_changed"] == []
    assert records[0]["attempted_files"] == ["SKILL.md", "references/foo.md"]
    assert records[0]["health_rejected_fatal"] == 2
    memory = tmp_path / "anchor_outcomes.jsonl"
    append_jsonl(memory, records)
    context = refresh_anchor_outcome_context(memory, tmp_path / "context.md")
    assert "patch_reverted" in context
    assert "attempted=SKILL.md,references/foo.md" in context
    assert "l3_code_unresolved_symbol@references/foo.md(compute_value)" in context
    assert "files=(none)" in context


def test_anchor_outcome_records_kept_health_regression_with_reasons(tmp_path: Path) -> None:
    records = build_patch_outcome_records(
        iteration=3,
        overlay_path=None,
        diagnoses_path=None,
        changed_files=["SKILL.md", "references/foo.md"],
        attempted_files=["SKILL.md", "references/foo.md"],
        patch_reverted=False,
        rejected_health={
            "fatal_count": 1,
            "issues": [
                {
                    "type": "l3_expected_actual_diagnosis_leakage",
                    "path": "references/foo.md",
                    "detail": "expected/got evidence",
                }
            ],
        },
        pre_correct=1,
        batch_size=2,
        pre_soft_accuracy=0.6,
        health_before={"fatal_count": 0, "warning_count": 0},
        health_after={"fatal_count": 1, "warning_count": 0},
        patch_output="candidate improves aggregation scope",
    )

    assert records[0]["event"] == "patch_applied"
    assert records[0]["files_changed"] == ["SKILL.md", "references/foo.md"]
    assert records[0]["health_rejected_fatal"] == 1
    memory = tmp_path / "anchor_outcomes.jsonl"
    append_jsonl(memory, records)
    context = refresh_anchor_outcome_context(memory, tmp_path / "context.md")
    assert "kept_health_fatal=1" in context
    assert "l3_expected_actual_diagnosis_leakage@references/foo.md" in context


def test_anchor_outcome_context_records_evolution_repair_without_donor_merge(tmp_path: Path) -> None:
    record = {
        "candidates": [
            {
                "index": 0,
                "target": {"pattern_id": "pattern-a", "anchor": "references/pattern-a.md"},
                "score_repair_attempted": True,
                "score_repair_applied": False,
                "score_repair": {
                    "status": "health_rejected",
                    "parent_floor_met": False,
                    "changed_files": ["references/pattern-a.md"],
                    "package_health": {
                        "fatal_count": 1,
                        "issues": [
                            {
                                "type": "l3_expected_actual_diagnosis_leakage",
                                "path": "references/pattern-a.md",
                            }
                        ],
                    },
                    "parent_hard": 0.5,
                    "parent_soft": 0.7,
                    "original_candidate_hard": 0.25,
                    "original_candidate_soft": 0.4,
                    "hard": None,
                    "soft": None,
                    "target_eval": {
                        "matched_task_ids": ["task_1"],
                        "parent_hard": 0.0,
                        "parent_soft": 0.0,
                        "hard": 1.0,
                        "soft": 1.0,
                    },
                    "patch_output": "tried to copy task evidence",
                },
            }
        ],
    }
    rows = build_evolution_repair_outcome_records(iteration=4, evolution_record=record)
    memory = tmp_path / "anchor_outcomes.jsonl"
    append_jsonl(memory, rows)
    context = refresh_anchor_outcome_context(memory, tmp_path / "context.md")

    assert "candidate_score_repair" in context
    assert "status=health_rejected" in context
    assert "l3_expected_actual_diagnosis_leakage" in context
    assert "local_donor" not in context


def test_classify_batch_skips_non_skill_failures() -> None:
    failed, contrastive = classify_batch(
        [
            {"is_correct": False, "skill_controllable_failure": False},
            {"is_correct": False, "skill_controllable_failure": True},
            {"is_correct": True},
        ]
    )
    assert len(failed) == 1
    assert len(contrastive) == 1

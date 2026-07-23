import json
from pathlib import Path

from external_skills.bootstrap import build_external_bootstrap


def test_external_bootstrap_writes_run_local_knowledge_files(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "\n".join(
            [
                "Use concrete literal values instead of formulas when openpyxl cannot recalculate.",
                "Map the computation to the explicit target range and read back target cells.",
                "Inspect workbook headers and sheet layout before choosing a write path.",
            ]
        ),
        encoding="utf-8",
    )

    report = build_external_bootstrap(corpus_dir=corpus, output_dir=tmp_path / "out")

    assert Path(report.knowledge_index_path).exists()
    assert Path(report.anchor_context_dir).is_dir()
    assert Path(report.sources_manifest_path).exists()
    assert Path(report.external_meta_supplement_path).exists()
    assert report.selected_anchor_count == len(report.selected_anchors)
    assert report.knowledge_unit_count > 0

    index = json.loads(Path(report.knowledge_index_path).read_text(encoding="utf-8"))
    assert index["units"]
    assert index["canonical_units"]
    assert Path(index["canonical_units_path"]).exists()
    assert Path(report.canonical_units_path).exists()
    assert report.canonical_unit_count == len(index["canonical_units"])
    for anchor, meta in index["anchors"].items():
        assert Path(meta["context_path"]).exists()
        assert "canonical_unit_ids" in meta


def test_external_bootstrap_writes_canonical_distilled_units_schema(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "\n".join(
            [
                "Compute final values in Python and save literal results because openpyxl will not recalculate formulas.",
                "Reopen with data_only=True and data_only=False to verify no residual formula strings remain.",
                "Do not clear entire rows; build an allowed target range and audit changed cells.",
                "Print ws.max_row should stay out of target-facing skill text.",
            ]
        ),
        encoding="utf-8",
    )

    report = build_external_bootstrap(
        corpus_dir=corpus,
        output_dir=tmp_path / "out",
        max_references=2,
        max_knowledge_anchors=8,
        max_units_per_anchor=32,
    )
    index = json.loads(Path(report.knowledge_index_path).read_text(encoding="utf-8"))
    canonical_payload = json.loads(Path(report.canonical_units_path).read_text(encoding="utf-8"))
    canonical_units = canonical_payload["canonical_units"]

    assert report.selected_anchor_count == 2
    assert len(index["anchors"]) >= report.selected_anchor_count
    assert report.knowledge_unit_count >= report.selected_anchor_count
    assert report.canonical_unit_count == len(canonical_units)
    assert canonical_units
    unit = canonical_units[0]
    assert unit["unit_id"].startswith(f"{unit['anchor']}.canonical.")
    assert unit["source_path"].startswith("canonical://")
    assert unit["source_unit_ids"]
    assert "decision_boundary" in unit
    assert "action_protocol" in unit
    assert "verification_check" in unit
    assert "fallback_on_mismatch" in unit
    assert "scope_boundary" in unit
    assert "do_not_generalize_to" in unit
    assert unit["unit_quality_score"] >= 0.74
    assert not unit["risk_flags"]
    assert "expected=" not in json.dumps(canonical_units, ensure_ascii=False)
    assert "got=" not in json.dumps(canonical_units, ensure_ascii=False)
    assert "print(ws.max_row)" not in json.dumps(canonical_units, ensure_ascii=False)


def test_external_bootstrap_raw_units_carry_quality_metadata(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Target range edits should snapshot source cells, write allowed cells, and verify changed cells after save.",
        encoding="utf-8",
    )

    report = build_external_bootstrap(corpus_dir=corpus, output_dir=tmp_path / "out")
    index = json.loads(Path(report.knowledge_index_path).read_text(encoding="utf-8"))
    raw_unit = index["units"][0]

    assert "unit_quality_score" in raw_unit
    assert "unit_quality_reasons" in raw_unit
    assert "risk_flags" in raw_unit
    assert raw_unit["unit_quality_score"] > 0


def test_external_context_uses_readable_run_local_paths(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Openpyxl formulas need concrete literal output values and readback verification.",
        encoding="utf-8",
    )

    report = build_external_bootstrap(corpus_dir=corpus, output_dir=tmp_path / "out")
    context = (tmp_path / "out" / "external_knowledge_context.md").read_text(encoding="utf-8")

    assert "## Source Files" not in context
    assert "knowledge_index.json" in context
    assert "sources_manifest.json" in context
    assert "Do not try to read source files from this directory" in context
    assert Path(report.knowledge_index_path).exists()
    assert Path(report.sources_manifest_path).exists()


def test_external_bootstrap_initial_skill_stays_structured(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Inspect workbook sheets and headers. Verify formulas by reopening output cells.",
        encoding="utf-8",
    )

    report = build_external_bootstrap(corpus_dir=corpus, output_dir=tmp_path / "out")
    skill_yaml = Path(report.initial_skill_dir, "skill.yaml")
    skill_md = Path(report.initial_skill_dir, "SKILL.md").read_text(encoding="utf-8")

    assert skill_yaml.exists()
    assert "name: xlsx" in skill_yaml.read_text(encoding="utf-8")
    core_workflow = skill_md.split("## Core Workflow", 1)[1].split(
        "## Reference Usage Protocol",
        1,
    )[0]
    node_names = [
        "workbook_grounded_discovery",
        "target_range_binding",
        "operation_decision",
        "compute_or_transform",
        "writeback",
        "verification",
    ]
    core_positions = [core_workflow.index(f"**{name}**") for name in node_names]
    assert core_positions == sorted(core_positions)
    assert "references/" not in core_workflow
    assert "## Reference Usage Protocol" in skill_md
    assert "## Mechanism Composition Protocol" in skill_md
    assert "## Reference Trigger Index" in skill_md
    assert "scope boundary" in skill_md.lower()
    assert "conflict" in skill_md.lower()
    assert "preserve" in skill_md.lower()
    present_nodes = [name for name in node_names if f"### {name}" in skill_md]
    assert len(present_nodes) >= 3
    assert "Coordinate:" in skill_md
    assert "Protocol:" in skill_md
    operation_decision = skill_md.split("### operation_decision", 1)[1].split(
        "\n### ",
        1,
    )[0]
    assert "- references/matching-normalization.md - key/text matching boundary" in operation_decision
    assert "1. Decide the output contract first:" in operation_decision
    assert "3. Normalize matching keys before lookup or grouping:" in operation_decision
    assert "5. Emit an operation plan:" in operation_decision
    assert "Extracted Source Guidance" not in skill_md
    refs_dir = Path(report.initial_skill_dir) / "references"
    for line in skill_md.splitlines():
        stripped = line.strip()
        if not stripped.startswith("- references/") or ".md" not in stripped:
            continue
        ref = stripped.removeprefix("- ").split(" - ", 1)[0].strip()
        assert (refs_dir.parent / ref).exists(), ref

    trigger_index = skill_md.split("## Reference Trigger Index", 1)[1].split(
        "## Common Pitfalls",
        1,
    )[0]
    trigger_reference_lines = [
        line.strip() for line in trigger_index.splitlines() if line.strip().startswith("- Read references/")
    ]
    assert trigger_reference_lines
    assert len(trigger_reference_lines) == len(set(trigger_reference_lines))
    common_pitfalls = skill_md.split("## Common Pitfalls", 1)[1]
    assert "- **Cell indices are 1-based**: `ws.cell(row=1, column=1)` is A1." in common_pitfalls
    assert "- **`data_only=True` destroys formulas on save**: Use a separate workbook object for reading calculated values." in common_pitfalls
    assert "- **`ws.max_row` overcounts**: May include formatted-but-empty rows. Scan the column to find the last non-empty cell when you need the true data range." in common_pitfalls


def test_external_bootstrap_reuse_upgrades_stale_initial_skill_composition(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Inspect workbook sheets and headers. Verify formulas by reopening output cells.",
        encoding="utf-8",
    )

    out = tmp_path / "out"
    first = build_external_bootstrap(corpus_dir=corpus, output_dir=out)
    skill_path = Path(first.initial_skill_dir, "SKILL.md")
    stale_text = skill_path.read_text(encoding="utf-8")
    stale_text = stale_text.split("## Reference Trigger Index", 1)[0].split(
        "## Mechanism Composition Protocol",
        1,
    )[0] + "\n## Mechanism Composition Protocol\n\n- Preserve matched reference boundaries.\n\n## Reference Trigger Index\n" + stale_text.split(
        "## Reference Trigger Index",
        1,
    )[1]
    skill_path.write_text(stale_text, encoding="utf-8")

    second = build_external_bootstrap(corpus_dir=corpus, output_dir=out)
    reused_text = skill_path.read_text(encoding="utf-8")

    assert second.reused_existing is True
    assert "## Mechanism Composition Protocol" in reused_text
    assert "### workbook_grounded_discovery" in reused_text
    assert "### operation_decision" in reused_text
    assert "Coordinate:" in reused_text
    assert "Protocol:" in reused_text


def test_external_bootstrap_reuse_upgrades_stale_core_workflow_nodes(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Inspect workbook sheets and headers. Verify formulas by reopening output cells.",
        encoding="utf-8",
    )

    out = tmp_path / "out"
    first = build_external_bootstrap(corpus_dir=corpus, output_dir=out)
    skill_path = Path(first.initial_skill_dir, "SKILL.md")
    stale_text = skill_path.read_text(encoding="utf-8")
    stale_text = (
        stale_text.split("## Core Workflow", 1)[0]
        + "## Core Workflow\n\n"
        + "- Inspect workbook and save output.xlsx.\n\n"
        + "## Reference Usage Protocol"
        + stale_text.split("## Reference Usage Protocol", 1)[1]
    )
    skill_path.write_text(stale_text, encoding="utf-8")

    second = build_external_bootstrap(corpus_dir=corpus, output_dir=out)
    reused_text = skill_path.read_text(encoding="utf-8")
    core_workflow = reused_text.split("## Core Workflow", 1)[1].split(
        "## Reference Usage Protocol",
        1,
    )[0]

    assert second.reused_existing is True
    assert "reused_initial_skill_node_core_workflow_upgraded" in second.issues
    assert "**workbook_grounded_discovery**" in core_workflow
    assert "**operation_decision**" in core_workflow
    assert "**verification**" in core_workflow
    assert "references/" not in core_workflow


def test_external_bootstrap_reuse_restores_seed_common_pitfalls(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Inspect workbook sheets and headers. Verify formulas by reopening output cells.",
        encoding="utf-8",
    )

    out = tmp_path / "out"
    first = build_external_bootstrap(corpus_dir=corpus, output_dir=out)
    skill_path = Path(first.initial_skill_dir, "SKILL.md")
    stale_text = skill_path.read_text(encoding="utf-8")
    stale_text = stale_text.replace(
        "- **Cell indices are 1-based**: `ws.cell(row=1, column=1)` is A1.\n",
        "",
    ).replace(
        "- **`data_only=True` destroys formulas on save**: Use a separate workbook object for reading calculated values.\n",
        "",
    ).replace(
        "- **`ws.max_row` overcounts**: May include formatted-but-empty rows. Scan the column to find the last non-empty cell when you need the true data range.\n",
        "",
    )
    skill_path.write_text(stale_text, encoding="utf-8")

    second = build_external_bootstrap(corpus_dir=corpus, output_dir=out)
    reused_text = skill_path.read_text(encoding="utf-8")

    assert second.reused_existing is True
    assert "reused_initial_skill_seed_common_pitfalls_restored" in second.issues
    assert "- **Cell indices are 1-based**: `ws.cell(row=1, column=1)` is A1." in reused_text
    assert "- **`data_only=True` destroys formulas on save**: Use a separate workbook object for reading calculated values." in reused_text
    assert "- **`ws.max_row` overcounts**: May include formatted-but-empty rows. Scan the column to find the last non-empty cell when you need the true data range." in reused_text


def test_external_bootstrap_initial_meta_skill_includes_external_rules(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "\n".join(
            [
                "Use concrete literal values instead of formulas when cached formula calculation is unsafe.",
                "Openpyxl target range edits should read back output cells after saving.",
                "Inspect workbook headers and sheet layout before selecting source columns.",
            ]
        ),
        encoding="utf-8",
    )

    report = build_external_bootstrap(corpus_dir=corpus, output_dir=tmp_path / "out")
    meta = Path(report.initial_meta_skill_path).read_text(encoding="utf-8")
    external_section = meta.split("## External Skill-Derived Task-Family Rules", 1)[1]
    external_section = external_section.split("## External Bootstrap Notes", 1)[0]

    assert "## External Skill-Derived Task-Family Rules" in meta
    assert "### Recurring Skill Mechanisms" in meta
    assert "### Cross-Cutting SpreadsheetBench Skill Shape" in meta
    assert "formula-vs-literal-output" in meta
    assert "source_units=" in meta
    assert "what a strong SpreadsheetBench skill should cover" in meta
    assert "skill rule:" in meta
    assert "closed-loop check:" in meta
    assert "Diagnoser:" not in external_section
    assert "Momentum:" not in external_section
    assert "Patcher:" not in external_section


def test_external_bootstrap_uses_llm_meta_synthesis_when_available(
    tmp_path: Path,
    monkeypatch,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Inspect workbook headers and verify saved literal output cells.",
        encoding="utf-8",
    )

    llm_supplement = """\
## External Skill-Derived Task-Family Rules

### Recurring Skill Mechanisms

- LLM synthesized task-family prior: bind workbook evidence before writing.

### Cross-Cutting SpreadsheetBench Skill Shape

- L2 stays compact; L3 carries closed-loop workbook procedures.

### Do Not Absorb From External Skills

- Do not absorb one-off workbook tricks.
"""

    def fake_synthesis(**kwargs):
        kwargs["output_path"].write_text(llm_supplement, encoding="utf-8")
        kwargs["report_path"].write_text(
            json.dumps(
                {
                    "enabled": True,
                    "status": "success",
                    "model": kwargs["model"],
                    "fallback_used": False,
                    "output_path": str(kwargs["output_path"]),
                    "rejected_path": "",
                    "error": "",
                    "issues": [],
                }
            ),
            encoding="utf-8",
        )
        return {"status": "success", "fallback_used": False}

    monkeypatch.setattr(
        "external_skills.bootstrap.run_external_meta_synthesis_sync",
        fake_synthesis,
    )

    report = build_external_bootstrap(
        corpus_dir=corpus,
        output_dir=tmp_path / "out",
        meta_synthesis_model="fake-model",
        project_root=tmp_path,
    )
    meta = Path(report.initial_meta_skill_path).read_text(encoding="utf-8")
    synthesis_report = json.loads(
        Path(report.external_meta_synthesis_report_path).read_text(encoding="utf-8")
    )

    assert "LLM synthesized task-family prior" in meta
    assert report.external_meta_synthesis_status == "success"
    assert report.external_meta_fallback_used is False
    assert Path(report.external_meta_supplement_path).name == "external_meta_skill_supplement.md"
    assert Path(report.external_meta_supplement_path).exists()
    assert synthesis_report["fallback_used"] is False
    assert Path(synthesis_report["output_path"]).exists()


def test_external_bootstrap_records_external_meta_synthesis_cost(
    tmp_path: Path,
    monkeypatch,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Inspect workbook headers and verify saved literal output cells.",
        encoding="utf-8",
    )

    class DummyCostTracker:
        def __init__(self) -> None:
            self.labels: list[str] = []

        def update(self, result):
            return {
                "input_tokens": 123,
                "cached_tokens": 45,
                "output_tokens": 67,
                "reasoning_tokens": 0,
                "requests": 2,
                "cost": 0.0,
            }

        def print_step(self, label, delta):
            self.labels.append(label)

    tracker = DummyCostTracker()

    def fake_synthesis(**kwargs):
        assert kwargs["cost_tracker"] is tracker
        kwargs["output_path"].write_text(
            "## External Skill-Derived Task-Family Rules\n\n"
            "### Recurring Skill Mechanisms\n\n"
            "- LLM synthesized prior.\n\n"
            "### Cross-Cutting SpreadsheetBench Skill Shape\n\n"
            "- Keep L2 compact.\n\n"
            "### Do Not Absorb From External Skills\n\n"
            "- No answer keys.\n",
            encoding="utf-8",
        )
        return {
            "enabled": True,
            "status": "success",
            "model": kwargs["model"],
            "fallback_used": False,
            "output_path": str(kwargs["output_path"]),
            "cost": tracker.update(object()),
        }

    monkeypatch.setattr(
        "external_skills.bootstrap.run_external_meta_synthesis_sync",
        fake_synthesis,
    )

    report = build_external_bootstrap(
        corpus_dir=corpus,
        output_dir=tmp_path / "out",
        meta_synthesis_model="fake-model",
        project_root=tmp_path,
        cost_tracker=tracker,
    )
    synthesis_report = json.loads(
        Path(report.external_meta_synthesis_report_path).read_text(encoding="utf-8")
    )

    assert synthesis_report["cost"]["input_tokens"] == 123
    assert report.external_meta_synthesis_cost["requests"] == 2
    assert report.to_dict()["external_meta_synthesis_cost"]["output_tokens"] == 67


def test_external_bootstrap_falls_back_when_meta_synthesis_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Openpyxl formulas need literal output values and readback verification.",
        encoding="utf-8",
    )

    def failing_synthesis(**kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(
        "external_skills.bootstrap.run_external_meta_synthesis_sync",
        failing_synthesis,
    )

    report = build_external_bootstrap(
        corpus_dir=corpus,
        output_dir=tmp_path / "out",
        meta_synthesis_model="fake-model",
        project_root=tmp_path,
    )
    meta = Path(report.initial_meta_skill_path).read_text(encoding="utf-8")
    synthesis_report = json.loads(
        Path(report.external_meta_synthesis_report_path).read_text(encoding="utf-8")
    )

    assert "### Recurring Skill Mechanisms" in meta
    assert "provider unavailable" in synthesis_report["error"]
    assert synthesis_report["fallback_used"] is True
    assert Path(synthesis_report["output_path"]).exists()
    assert Path(report.external_meta_supplement_path).name == "external_meta_skill_fallback.md"
    assert Path(report.external_meta_supplement_path).exists()
    assert report.external_meta_synthesis_status == "error"
    assert report.external_meta_fallback_used is True


def test_external_bootstrap_reuse_preserves_active_meta_supplement_path(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "Openpyxl formulas need literal output values and readback verification.",
        encoding="utf-8",
    )

    first = build_external_bootstrap(corpus_dir=corpus, output_dir=tmp_path / "out")
    second = build_external_bootstrap(corpus_dir=corpus, output_dir=tmp_path / "out")

    assert first.reused_existing is False
    assert second.reused_existing is True
    assert Path(second.external_meta_supplement_path).name == "external_meta_skill_fallback.md"
    assert Path(second.external_meta_supplement_path).exists()


def test_external_bootstrap_writes_mature_core_l3_references(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "skill.md").write_text(
        "\n".join(
            [
                "Formula literal output values require readback verification.",
                "Target range bounds preserve answer cells and source rows.",
                "Workbook headers and sheet layout must be discovered.",
                "Openpyxl iter_rows Cell objects avoid tuple value mistakes.",
                "Aggregate group count sum output must preserve order.",
            ]
        ),
        encoding="utf-8",
    )

    report = build_external_bootstrap(
        corpus_dir=corpus,
        output_dir=tmp_path / "out",
        max_references=6,
    )
    refs_dir = Path(report.initial_skill_dir) / "references"
    for name in [
        "workbook-grounded-discovery.md",
        "target-range-hygiene.md",
        "openpyxl-api-pitfalls.md",
        "aggregation-order-preservation.md",
    ]:
        text = (refs_dir / name).read_text(encoding="utf-8")
        assert "## Trigger" in text
        assert "## Decision Rule" in text
        assert "## Runnable Pattern" in text
        assert "## Verification" in text
        assert "## Fallback On Mismatch" in text
        assert "## Scope Boundary" in text
        assert len(text) > 1800

    openpyxl_ref = (refs_dir / "openpyxl-api-pitfalls.md").read_text(encoding="utf-8")
    assert "## Inline Rich Text Branch" in openpyxl_ref
    assert "CellRichText" in openpyxl_ref
    assert "xml.etree.ElementTree" in openpyxl_ref
    assert "zipfile" in openpyxl_ref


def test_external_bootstrap_mature_l3_uses_corpus_themes_without_raw_excerpts(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    raw_line = (
        "Workbook headers and sheet layout must be discovered with nearby context "
        "before selecting a source column."
    )
    (corpus / "skill.md").write_text(raw_line, encoding="utf-8")

    report = build_external_bootstrap(
        corpus_dir=corpus,
        output_dir=tmp_path / "out",
        max_references=6,
    )
    ref = (
        Path(report.initial_skill_dir)
        / "references"
        / "workbook-grounded-discovery.md"
    ).read_text(encoding="utf-8")

    assert "## Corpus-Derived Emphasis" in ref
    assert "header, sheet, and table-boundary discovery" in ref
    assert raw_line not in ref
    assert "skill.md" not in ref

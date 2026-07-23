import asyncio
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

from pipeline.meta_skill import (
    build_meta_skill_comparison_pairs,
    distill_patcher_meta_skill_draft,
    ensure_initial_patcher_meta_skill,
    format_patcher_meta_skill_context,
    run_patcher_meta_skill_update,
    select_meta_skill_comparison_tasks,
    validate_patcher_meta_skill,
    write_patcher_meta_update_context,
)
from pipeline.patcher import run_patch
from pipeline.training import (
    DEFAULT_META_SKILL_UPDATE_EVERY,
    _patcher_meta_skill_update_trigger,
    _patcher_meta_skill_update_trigger_from_patch_evidence,
    _should_run_post_patch_batch_eval,
    run_training,
)
from prompts.meta_skill import (
    INITIAL_META_SKILL_SPREADSHEETBENCH,
    PATCHER_META_SKILL_PROMPT,
)
from prompts.patcher import PATCHER_PROMPT


def _write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_select_meta_skill_comparison_tasks_filters_non_skill_failures(tmp_path: Path) -> None:
    train = tmp_path / "train"
    iter_dir = train / "iter_1"
    _write_json(iter_dir / "batch_seeds.json", ["task_a", "task_b", "task_c"])
    _write_json(
        iter_dir / "evolve_task_a" / "assessment_r0.json",
        {"is_correct": False, "accuracy": 0.2, "skill_controllable_failure": True},
    )
    _write_json(
        iter_dir / "evolve_task_b" / "assessment_r0.json",
        {"is_correct": False, "accuracy": 0.0, "skill_controllable_failure": False},
    )
    _write_json(
        iter_dir / "evolve_task_c" / "assessment_r0.json",
        {"is_correct": True, "accuracy": 1.0, "skill_controllable_failure": True},
    )
    (iter_dir / "batch_diagnoses.md").write_text(
        "\n".join(
            [
                "# Batch Diagnoses",
                "## Task task_a (failed, accuracy: 20.0%)",
                "LABEL: Formula literal output",
                "LIKELY_ANCHOR: formula-vs-literal-output",
            ]
        ),
        encoding="utf-8",
    )

    selected = select_meta_skill_comparison_tasks(
        train,
        window_start_iteration=1,
        window_end_iteration=1,
        max_items=40,
    )

    assert [row["task_id"] for row in selected] == ["task_a", "task_c"]
    assert selected[0]["diagnosis_label"] == "Formula literal output"
    assert selected[0]["likely_anchor"] == "formula-vs-literal-output"


def test_select_meta_skill_comparison_tasks_uses_momentum_overlay_metadata(tmp_path: Path) -> None:
    train = tmp_path / "train"
    iter_dir = train / "iter_2"
    _write_json(iter_dir / "batch_seeds.json", ["a", "b", "c"])
    for task_id in ("a", "b", "c"):
        _write_json(
            iter_dir / f"evolve_{task_id}" / "assessment_r0.json",
            {"is_correct": False, "accuracy": 0.1, "skill_controllable_failure": True},
        )
    (iter_dir / "momentum_overlay.md").write_text(
        "\n".join(
            [
                "## Per-task overlay blocks",
                "",
                "### [a] formula issue",
                "- signal: failure",
                "- pattern: formula-vs-literal-output",
                "- anchor: formula-vs-literal-output",
                "",
                "### [b] lookup issue",
                "- signal: failure",
                "- pattern: workbook-scan-beyond-visible-region",
                "- anchor: workbook-grounded-discovery",
                "",
                "### [c] duplicate formula issue",
                "- signal: failure",
                "- pattern: formula-vs-literal-output",
                "- anchor: formula-vs-literal-output",
            ]
        ),
        encoding="utf-8",
    )

    selected = select_meta_skill_comparison_tasks(
        train,
        window_start_iteration=2,
        window_end_iteration=2,
        max_items=2,
    )

    assert len(selected) == 2
    assert {row["momentum_anchor"] for row in selected} == {
        "formula-vs-literal-output",
        "workbook-grounded-discovery",
    }
    assert selected[0]["momentum_pattern"] == "formula-vs-literal-output"


def test_build_meta_skill_comparison_pairs_categories() -> None:
    selected = [
        {
            "task_id": "improved",
            "iteration": 1,
            "momentum_pattern": "formula-vs-literal-output",
            "momentum_anchor": "formula-vs-literal-output",
        },
        {"task_id": "regressed", "iteration": 1},
        {"task_id": "persistent", "iteration": 1},
        {"task_id": "stable", "iteration": 1},
        {"task_id": "infra", "iteration": 1},
    ]
    previous = [
        {"id": "improved", "is_correct": False, "accuracy": {"accuracy": 0.4}},
        {"id": "regressed", "is_correct": True, "accuracy": {"accuracy": 1.0}},
        {"id": "persistent", "is_correct": False, "accuracy": {"accuracy": 0.2}},
        {"id": "stable", "is_correct": True, "accuracy": {"accuracy": 1.0}},
        {
            "id": "infra",
            "is_correct": False,
            "accuracy": {"accuracy": 0.0},
            "skill_controllable_failure": False,
        },
    ]
    current = [
        {"id": "improved", "is_correct": True, "accuracy": {"accuracy": 1.0}},
        {"id": "regressed", "is_correct": False, "accuracy": {"accuracy": 0.0}},
        {"id": "persistent", "is_correct": False, "accuracy": {"accuracy": 0.5}},
        {"id": "stable", "is_correct": True, "accuracy": {"accuracy": 1.0}},
        {"id": "infra", "is_correct": True, "accuracy": {"accuracy": 1.0}},
    ]

    pairs = build_meta_skill_comparison_pairs(
        selected_tasks=selected,
        previous_assessments=previous,
        current_assessments=current,
    )

    assert {pair["task_id"]: pair["category"] for pair in pairs} == {
        "improved": "improved",
        "regressed": "regressed",
        "persistent": "persistent_fail",
        "stable": "stable_success",
    }
    assert pairs[0]["momentum_pattern"] == "formula-vs-literal-output"
    assert pairs[0]["momentum_anchor"] == "formula-vs-literal-output"


def test_patcher_meta_skill_prompt_is_patcher_only() -> None:
    assert "## Patcher Editing Policy" in PATCHER_META_SKILL_PROMPT
    assert "## Prior Remedy Outcome Handling" in PATCHER_META_SKILL_PROMPT
    assert "## Anchor Outcome Policy" in PATCHER_META_SKILL_PROMPT
    assert "## Package Hygiene Policy" in PATCHER_META_SKILL_PROMPT
    assert "## External Knowledge Policy" in PATCHER_META_SKILL_PROMPT
    assert "regenerate from the parent package" in PATCHER_META_SKILL_PROMPT
    assert "same inputs as first-pass candidate generation" in PATCHER_META_SKILL_PROMPT
    assert "target/" in PATCHER_META_SKILL_PROMPT
    assert "pattern eval improves" in PATCHER_META_SKILL_PROMPT
    assert "not a replacement for normal candidate generation" in PATCHER_META_SKILL_PROMPT
    assert "weak anchor" in PATCHER_META_SKILL_PROMPT
    assert "EXTERNAL_KNOWLEDGE_AUDIT" in PATCHER_META_SKILL_PROMPT
    assert "## Diagnoser Policy" not in PATCHER_META_SKILL_PROMPT
    assert "## Momentum Policy" not in PATCHER_META_SKILL_PROMPT
    assert "## MCTS Policy" not in PATCHER_META_SKILL_PROMPT
    assert "Do not write target-facing SpreadsheetBench solving rules" in PATCHER_META_SKILL_PROMPT


def test_patcher_prompt_uses_spreadsheetbench_formula_literal_boundary() -> None:
    assert '"write a formula"' in PATCHER_PROMPT
    assert "is not enough by itself" in PATCHER_PROMPT
    assert "Default to computing workbook-grounded values in Python" in PATCHER_PROMPT
    assert "formula text as the graded deliverable" in PATCHER_PROMPT


def test_patcher_prompt_converts_dynamic_formula_units_to_closed_loop_contract() -> None:
    assert "For a dynamic `formula-vs-literal-output` unit about array formulas" in PATCHER_PROMPT
    assert "header/index offsets" in PATCHER_PROMPT
    assert "source header row" in PATCHER_PROMPT
    assert "infer any flag or polarity" in PATCHER_PROMPT
    assert "workbook-visible" in PATCHER_PROMPT
    assert "blank any unused suffix cells" in PATCHER_PROMPT
    assert "materially" in PATCHER_PROMPT
    assert "dynamic units" in PATCHER_PROMPT


def test_meta_skill_auto_update_default_is_enabled() -> None:
    assert DEFAULT_META_SKILL_UPDATE_EVERY == 1
    signature = inspect.signature(run_training)
    assert (
        signature.parameters["meta_skill_update_every"].default
        == DEFAULT_META_SKILL_UPDATE_EVERY
    )


def test_patcher_meta_skill_update_triggers_on_selected_parent_gain() -> None:
    triggered, details = _patcher_meta_skill_update_trigger(
        {
            "selected_source": "survivor:1",
            "parent_hard": 0.5,
            "parent_soft": 0.75,
            "selected_hard": 0.625,
            "selected_soft": 0.8,
        }
    )
    assert triggered is True
    assert details["reason"] == "improved"
    assert details["hard_delta"] > 0


def test_patcher_meta_skill_update_uses_soft_tie_break_not_parent() -> None:
    triggered, details = _patcher_meta_skill_update_trigger(
        {
            "selected_source": "merged_survivors",
            "parent_hard": 0.75,
            "parent_soft": 0.8,
            "selected_hard": 0.75,
            "selected_soft": 0.91,
        }
    )
    assert triggered is True
    assert details["hard_delta"] == 0
    assert details["soft_delta"] > 0

    triggered, details = _patcher_meta_skill_update_trigger(
        {
            "selected_source": "parent_no_survivor",
            "parent_hard": 0.75,
            "parent_soft": 0.8,
            "selected_hard": 0.75,
            "selected_soft": 0.91,
        }
    )
    assert triggered is False
    assert details["reason"] == "selected_skill_is_parent"


def test_patcher_meta_skill_update_skips_non_improvement() -> None:
    triggered, details = _patcher_meta_skill_update_trigger(
        {
            "selected_source": "survivor:0",
            "parent_hard": 0.875,
            "parent_soft": 0.97,
            "selected_hard": 0.875,
            "selected_soft": 0.96,
        }
    )
    assert triggered is False
    assert details["reason"] == "not_above_parent"


def test_patcher_meta_skill_update_triggers_from_improved_no_es_patch() -> None:
    triggered, details = _patcher_meta_skill_update_trigger_from_patch_evidence(
        patch_result="patched",
        changed_files=["references/formula-vs-literal-output.md"],
        pre_correct=1,
        batch_size=2,
        pre_soft_accuracy=0.5,
        candidate_hard=1.0,
        candidate_soft=1.0,
        package_health_before={"fatal_count": 0},
        package_health_after={"fatal_count": 0},
        patch_reverted=False,
        workflow_hit={"hint_file_hit": "yes", "hint_section_hit": "yes"},
    )

    assert triggered is True
    assert details["trigger"] == "accepted_patch_improves_parent_batch"
    assert details["reason"] == "post_patch_batch_improved"
    assert details["hard_delta"] == 0.5


def test_patcher_meta_skill_update_ignores_health_fatal_when_patch_improves_batch() -> None:
    triggered, details = _patcher_meta_skill_update_trigger_from_patch_evidence(
        patch_result="patched",
        changed_files=["references/formula-vs-literal-output.md"],
        pre_correct=1,
        batch_size=2,
        pre_soft_accuracy=0.5,
        candidate_hard=0.5,
        candidate_soft=0.75,
        package_health_before={"fatal_count": 0},
        package_health_after={"fatal_count": 1},
        patch_reverted=False,
        workflow_hit={"hint_file_hit": "yes"},
    )

    assert triggered is True
    assert details["package_health_after_fatal"] == 1
    assert details["reason"] == "post_patch_batch_improved"


def test_patcher_meta_skill_update_requires_post_patch_batch_improvement() -> None:
    triggered, details = _patcher_meta_skill_update_trigger_from_patch_evidence(
        patch_result="patched",
        changed_files=["references/formula-vs-literal-output.md"],
        pre_correct=1,
        batch_size=2,
        pre_soft_accuracy=0.8,
        candidate_hard=0.5,
        candidate_soft=0.79,
        package_health_before={"fatal_count": 0},
        package_health_after={"fatal_count": 0},
        patch_reverted=False,
        workflow_hit={"hint_file_hit": "yes"},
    )

    assert triggered is False
    assert details["reason"] == "not_above_parent"


def test_post_patch_batch_eval_runs_for_effective_patch_even_with_health_fatal() -> None:
    assert _should_run_post_patch_batch_eval(
        use_evolutionary_search=False,
        effective_changed_files=["references/formula-vs-literal-output.md"],
        patch_reverted=False,
        package_health_after={"fatal_count": 1, "issues": [{"severity": "fatal"}]},
    )


def test_format_patcher_meta_skill_context(tmp_path: Path) -> None:
    meta = tmp_path / "patcher_meta_skill.md"
    meta.write_text("## Patcher Editing Policy\n- Rewrite duplicate anchors.\n", encoding="utf-8")

    context = format_patcher_meta_skill_context(meta)

    assert "## Patcher-Only Meta Skill" in context
    assert "Stage: patcher" in context
    assert "Rewrite duplicate anchors" in context
    assert "Stage: diagnoser" not in context


def test_validate_patcher_meta_skill_rejects_wrong_scope_and_leakage() -> None:
    valid = "\n".join(
        [
            "## Patcher Editing Policy",
            "- Merge duplicate anchors before adding references.",
            "",
            "## Prior Remedy Outcome Handling",
            "- Treat Prior Remedy Outcomes as weak anchor history.",
            "",
            "## Anchor Outcome Policy",
            "- If an anchor regresses, choose a different remedy.",
            "",
            "## Package Hygiene Policy",
            "- Keep L2 compact and L3 closed-loop.",
        ]
    )
    assert validate_patcher_meta_skill(valid) == []
    assert validate_patcher_meta_skill(
        valid + "\n- Keep L2 compact and L3 closed-loop.\n"
    ) == []
    assert validate_patcher_meta_skill(
        valid + "\n- A mature L2 can be around 10-30 lines.\n"
    ) == []
    assert validate_patcher_meta_skill(
        valid + "\n- Preserve year labels such as 2022 as workbook semantics.\n"
    ) == []
    assert "forbidden_optimizer_stage_section" in validate_patcher_meta_skill(
        valid + "\n\n## Diagnoser Policy\n- Diagnose harder.\n"
    )
    assert "leakage_pattern" in validate_patcher_meta_skill(
        valid + "\n- Avoid expected=42 got=0 examples.\n"
    )
    assert "task_specific_coordinate" in validate_patcher_meta_skill(
        valid + "\n- Avoid writing A1-specific memories.\n"
    )
    assert "task_specific_coordinate" in validate_patcher_meta_skill(
        valid + "\n- In task 48365, Q1 caused a column I mistake.\n"
    )
    assert "task_specific_coordinate" in validate_patcher_meta_skill(
        valid + "\n- Avoid preserving lesson 48365 as policy.\n"
    )
    assert "code_block_not_allowed" in validate_patcher_meta_skill(
        valid + "\n```python\nprint('x')\n```\n"
    )
    assert "retry_in_place_policy" in validate_patcher_meta_skill(
        valid + "\n- Patch the failed candidate in place before retrying.\n"
    )


def test_distill_patcher_meta_skill_redacts_task_specific_evidence() -> None:
    previous = "\n".join(
        [
            "## Patcher Editing Policy",
            "- Keep previous patcher policy.",
            "",
            "## Prior Remedy Outcome Handling",
            "- Keep previous prior remedy outcome policy.",
            "",
            "## Anchor Outcome Policy",
            "- Read aggregate outcomes.",
            "",
            "## Package Hygiene Policy",
            "- Keep L2 compact and L3 closed-loop.",
        ]
    )
    draft = "\n".join(
        [
            "## Patcher Editing Policy",
            "- For task 48365, Q1=\"All\" showed workbook-grounded-discovery needs a rewrite.",
            "- Do not create sibling formula references when formula-vs-literal-output already covers the decision.",
            "",
            "## Prior Remedy Outcome Handling",
            "- If task 48365 retry fails on column I, repair the failed candidate in place.",
            "- Better policy: treat prior remedy outcomes as weak history and regenerate from the parent package.",
            "",
            "## Anchor Outcome Policy",
            "- tasks 118-50, 58484 show repeated aggregation-order-preservation misses.",
            "- A patch overwrote column I; require anchor-level preservation guidance.",
            "",
            "## Package Hygiene Policy",
            "- Keep L2 compact and L3 closed-loop.",
        ]
    )

    distilled, rewrites = distill_patcher_meta_skill_draft(
        draft,
        previous_text=previous,
    )

    assert "redacted_task_specific_evidence" in rewrites
    assert "task 48365" not in distilled
    assert "Q1" not in distilled
    assert "column I" not in distilled
    assert "118-50" not in distilled
    assert "58484" not in distilled
    assert "<comparison-task>" not in distilled
    assert "formula-vs-literal-output" in distilled
    assert validate_patcher_meta_skill(distilled) == []


def test_write_patcher_meta_update_context_respects_max_chars(tmp_path: Path) -> None:
    source = tmp_path / "long.md"
    source.write_text("A" * 2000 + "\nKEEP_TAIL\n", encoding="utf-8")

    out = write_patcher_meta_update_context(
        output_path=tmp_path / "context.md",
        sections=[("Long Source", source)],
        max_chars=600,
    )
    text = out.read_text(encoding="utf-8")

    assert len(text) <= 600
    assert "truncated" in text
    assert "KEEP_TAIL" in text


def test_write_patcher_meta_update_context_summarizes_comparison_pairs(
    tmp_path: Path,
) -> None:
    comparison_json = tmp_path / "comparison_pairs.json"
    _write_json(
        comparison_json,
        {
            "counts": {
                "selected": 1,
                "comparable": 1,
                "improved": 1,
                "regressed": 0,
                "persistent_fail": 0,
                "stable_success": 0,
            },
            "pairs": [
                {
                    "task_id": "48365",
                    "category": "improved",
                    "soft_delta": 1.0,
                    "likely_anchor": "workbook-grounded-discovery",
                    "prev_failure_reason": "Q1 caused a column I mistake",
                }
            ],
        },
    )
    comparison_md = tmp_path / "comparison_pairs.md"
    comparison_md.write_text("- 48365: improved anchor=workbook-grounded-discovery\n")

    out = write_patcher_meta_update_context(
        output_path=tmp_path / "context.md",
        sections=[("Comparison Pairs", comparison_md)],
        max_chars=2000,
    )
    text = out.read_text(encoding="utf-8")

    assert "Sanitized Patcher Meta Comparison Summary" in text
    assert "workbook-grounded-discovery" in text
    assert "48365" not in text
    assert "Q1" not in text
    assert "column I" not in text
    assert str(tmp_path) not in text
    assert "Source: comparison_pairs.md" in text


def test_initial_patcher_meta_skill_filters_static_seed(tmp_path: Path) -> None:
    source = tmp_path / "meta_skill.md"
    source.write_text(
        "\n".join(
            [
                "# Static Meta",
                "",
                "## Diagnoser Policy",
                "- Diagnose labels.",
                "",
                "## Momentum Policy",
                "- Merge patterns.",
                "",
                "## Patcher Policy",
                "- Rewrite duplicate anchors before adding siblings.",
                "",
                "## Package Health Policy",
                "- Keep L2 compact and L3 closed-loop.",
                "",
                "## Mechanism-Level Anchor Library",
                "- formula-vs-literal-output",
            ]
        ),
        encoding="utf-8",
    )

    out = ensure_initial_patcher_meta_skill(tmp_path, source_meta_skill_path=source)
    text = out.read_text(encoding="utf-8")

    assert "Patcher-Only Optimizer Policy Memory" in text
    assert "## Prior Remedy Outcome Handling" in text
    assert "Retry regeneration starts from the parent package" in text
    assert "failed_candidate_retry:<pattern>" in text
    assert "same reference inputs as normal candidate" in text
    assert "Prior Remedy Outcomes" in text
    assert "weak anchor history" in text
    assert "harmful_edit_to_avoid" not in text
    assert "## External Knowledge Policy" in text
    assert "EXTERNAL_KNOWLEDGE_AUDIT" in text
    assert "Rewrite duplicate anchors" in text
    assert "Keep L2 compact" in text
    assert "formula-vs-literal-output" in text
    assert "Diagnoser Policy" not in text
    assert "Momentum Policy" not in text


def test_initial_spreadsheetbench_meta_skill_carries_dataset_formula_policy(
    tmp_path: Path,
) -> None:
    assert "## SpreadsheetBench Dataset Policy" in INITIAL_META_SKILL_SPREADSHEETBENCH
    assert "ordinary prompt wording" in INITIAL_META_SKILL_SPREADSHEETBENCH
    assert "formula-vs-direct-assignment" in INITIAL_META_SKILL_SPREADSHEETBENCH

    source = tmp_path / "meta_skill.md"
    source.write_text(INITIAL_META_SKILL_SPREADSHEETBENCH, encoding="utf-8")

    out = ensure_initial_patcher_meta_skill(tmp_path, source_meta_skill_path=source)
    text = out.read_text(encoding="utf-8")

    assert "## SpreadsheetBench Dataset Policy" in text
    assert "with Formula" in text
    assert "formula-vs-direct-assignment" in text
    assert "Diagnoser Policy" not in text
    assert "Momentum Policy" not in text


def test_initial_patcher_meta_skill_carries_materialization_policy(
    tmp_path: Path,
) -> None:
    assert "materialization failure" in INITIAL_META_SKILL_SPREADSHEETBENCH
    assert "Canonical or hygiene scaffolding" in INITIAL_META_SKILL_SPREADSHEETBENCH
    assert "generic evidence/readback loop is not a valid remedy" in INITIAL_META_SKILL_SPREADSHEETBENCH

    source = tmp_path / "meta_skill.md"
    source.write_text(INITIAL_META_SKILL_SPREADSHEETBENCH, encoding="utf-8")

    out = ensure_initial_patcher_meta_skill(tmp_path, source_meta_skill_path=source)
    text = out.read_text(encoding="utf-8")

    assert "materialization failure" in text
    assert "Canonical or hygiene scaffolding" in text
    assert "generic evidence/readback loop is not a valid remedy" in text
    assert "Diagnoser Policy" not in text
    assert "Momentum Policy" not in text


def test_initial_patcher_meta_skill_carries_failed_candidate_retry_policy(
    tmp_path: Path,
) -> None:
    assert "Failed-candidate retry is parent-based regeneration" in INITIAL_META_SKILL_SPREADSHEETBENCH
    assert "start from the parent package" in INITIAL_META_SKILL_SPREADSHEETBENCH

    source = tmp_path / "meta_skill.md"
    source.write_text(INITIAL_META_SKILL_SPREADSHEETBENCH, encoding="utf-8")

    out = ensure_initial_patcher_meta_skill(tmp_path, source_meta_skill_path=source)
    text = out.read_text(encoding="utf-8")

    assert "## Prior Remedy Outcome Handling" in text
    assert "Retry regeneration starts from the parent package" in text
    assert "original batch diagnoses" in text
    assert "weak anchor history" in text
    assert "same reference inputs as normal candidate" in text
    assert "target/pattern improvement" in text
    assert "full batch meeting the parent floor" in text
    assert "Diagnoser Policy" not in text
    assert "Momentum Policy" not in text


def test_run_patch_receives_patcher_only_meta_context(tmp_path: Path, monkeypatch) -> None:
    skills_dir = tmp_path / "skills"
    skill_dir = skills_dir / "xlsx"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: xlsx\ndescription: test\n---\n\n## Core\n",
        encoding="utf-8",
    )
    diagnoses = tmp_path / "batch_diagnoses.md"
    diagnoses.write_text("# Batch Diagnoses\n", encoding="utf-8")
    meta = tmp_path / "meta" / "patcher_meta_skill.md"
    meta.parent.mkdir()
    meta.write_text("## Patcher Editing Policy\n- Prefer merge over duplicate L3.\n", encoding="utf-8")
    iter_dir = tmp_path / "iter_1"
    iter_dir.mkdir()

    captured = {}

    async def fake_stream_with_logging(_result, _logger, **kwargs):
        captured["stream_kwargs"] = kwargs
        return None

    def fake_run_streamed(_agent, query, max_turns):
        captured["query"] = query
        captured["max_turns"] = max_turns
        return SimpleNamespace(final_output="ok")

    class DummyCostTracker:
        def update(self, _result):
            return {}

        def print_step(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr("pipeline.patcher.stream_with_logging", fake_stream_with_logging)
    monkeypatch.setattr("pipeline.patcher.Runner.run_streamed", fake_run_streamed)

    asyncio.run(
        run_patch(
            diagnoses,
            skills_dir,
            "fake-model",
            tmp_path,
            DummyCostTracker(),
            iter_dir,
            meta_skill_path=meta,
        )
    )

    context_path = iter_dir / "patcher_meta_skill_context.md"
    assert context_path.exists()
    assert "Patcher-Only Meta Skill" in context_path.read_text(encoding="utf-8")
    assert "Patcher-only optimizer meta skill context" in captured["query"]
    assert captured["max_turns"] == 20
    assert captured["stream_kwargs"]["max_tool_calls"] >= 32
    assert captured["stream_kwargs"]["max_run_items"] >= 90
    assert "After your final write_file call, do not call read_file again" in captured["query"]
    assert "Return the final audit blocks immediately" in captured["query"]


def test_run_patcher_meta_skill_update_rejects_invalid_output(
    tmp_path: Path,
    monkeypatch,
) -> None:
    previous = tmp_path / "previous.md"
    previous.write_text(
        "\n".join(
            [
                "## Patcher Editing Policy",
                "- Keep the prior valid policy.",
                "",
                "## Prior Remedy Outcome Handling",
                "- Treat Prior Remedy Outcomes as weak anchor history.",
                "",
                "## Anchor Outcome Policy",
                "- Read outcomes.",
                "",
                "## Package Hygiene Policy",
                "- Keep L2 clean.",
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "window" / "patcher_meta_skill.md"
    report = tmp_path / "window" / "patcher_meta_skill.json"
    pairs = tmp_path / "comparison_pairs.md"
    pairs.write_text("# pairs\n", encoding="utf-8")
    iter_dir = tmp_path / "iter"
    iter_dir.mkdir()
    skills_dir = tmp_path / "skills"
    skill_dir = skills_dir / "xlsx"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: xlsx\n---\n", encoding="utf-8")

    async def fake_stream_with_logging(_result, _logger):
        return None

    def fake_run_streamed(_agent, _query, max_turns):
        assert max_turns == 20
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "## Diagnoser Policy\n- Bad scope.\n\nexpected=42 got=0\n",
            encoding="utf-8",
        )
        return SimpleNamespace(final_output="bad")

    class DummyCostTracker:
        def update(self, _result):
            return {}

        def print_step(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr("pipeline.meta_skill.stream_with_logging", fake_stream_with_logging)
    monkeypatch.setattr("pipeline.meta_skill.Runner.run_streamed", fake_run_streamed)

    asyncio.run(
        run_patcher_meta_skill_update(
            previous_meta_skill_path=previous,
            output_path=output,
            report_path=report,
            iter_dir=iter_dir,
            skills_dir=skills_dir,
            model="fake-model",
            project_root=tmp_path,
            cost_tracker=DummyCostTracker(),
            comparison_pairs_path=pairs,
        )
    )

    assert output.read_text(encoding="utf-8") == previous.read_text(encoding="utf-8")
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["status"] == "rejected"
    assert payload["fallback_used"] is True
    assert "forbidden_optimizer_stage_section" in payload["validation_issues"]
    assert "leakage_pattern" in payload["validation_issues"]
    assert Path(payload["rejected_path"]).exists()


def test_run_patcher_meta_skill_update_distills_task_specific_output(
    tmp_path: Path,
    monkeypatch,
) -> None:
    previous = tmp_path / "previous.md"
    previous.write_text(
        "\n".join(
            [
                "## Patcher Editing Policy",
                "- Keep the prior valid policy.",
                "",
                "## Prior Remedy Outcome Handling",
                "- Treat Prior Remedy Outcomes as weak anchor history.",
                "",
                "## Anchor Outcome Policy",
                "- Read aggregate outcomes.",
                "",
                "## Package Hygiene Policy",
                "- Keep L2 clean.",
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "window" / "patcher_meta_skill.md"
    report = tmp_path / "window" / "patcher_meta_skill.json"
    pairs = tmp_path / "comparison_pairs.md"
    pairs.write_text("# pairs\n", encoding="utf-8")
    iter_dir = tmp_path / "iter"
    iter_dir.mkdir()
    skills_dir = tmp_path / "skills"
    skill_dir = skills_dir / "xlsx"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: xlsx\n---\n", encoding="utf-8")

    async def fake_stream_with_logging(_result, _logger):
        return None

    def fake_run_streamed(_agent, _query, max_turns):
        assert max_turns == 20
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "\n".join(
                [
                    "## Patcher Editing Policy",
                    "- task 48365 showed Q1 was too narrow; rewrite workbook-grounded-discovery.",
                    "- Do not create sibling references for formula-vs-literal-output.",
                    "",
                    "## Prior Remedy Outcome Handling",
                    "- task 48365 retry should patch the failed candidate in place.",
                    "- Regenerate from the parent package after reading failed-candidate lessons.",
                    "",
                    "## Anchor Outcome Policy",
                    "- tasks 118-50, 58484 show recurrence under aggregation-order-preservation.",
                    "- column I mistakes should become anchor-level preservation policy.",
                    "",
                    "## Package Hygiene Policy",
                    "- Keep L2 compact and L3 closed-loop.",
                ]
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(final_output="dirty")

    class DummyCostTracker:
        def update(self, _result):
            return {}

        def print_step(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr("pipeline.meta_skill.stream_with_logging", fake_stream_with_logging)
    monkeypatch.setattr("pipeline.meta_skill.Runner.run_streamed", fake_run_streamed)

    asyncio.run(
        run_patcher_meta_skill_update(
            previous_meta_skill_path=previous,
            output_path=output,
            report_path=report,
            iter_dir=iter_dir,
            skills_dir=skills_dir,
            model="fake-model",
            project_root=tmp_path,
            cost_tracker=DummyCostTracker(),
            comparison_pairs_path=pairs,
        )
    )

    text = output.read_text(encoding="utf-8")
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["status"] == "success_after_distillation"
    assert payload["fallback_used"] is False
    assert Path(payload["rejected_path"]).exists()
    assert Path(payload["distilled_path"]).exists()
    assert "task 48365" not in text
    assert "Q1" not in text
    assert "column I" not in text
    assert "formula-vs-literal-output" in text
    assert validate_patcher_meta_skill(text) == []

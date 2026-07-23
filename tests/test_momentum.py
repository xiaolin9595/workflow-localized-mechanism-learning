import asyncio
import inspect
from pathlib import Path
from types import SimpleNamespace

import pipeline.momentum as momentum
from runners.cost_tracker import CostTracker


def test_momentum_fallback_preserves_structured_diagnosis_signal(tmp_path: Path) -> None:
    diagnoses = tmp_path / "batch_diagnoses.md"
    previous = tmp_path / "previous_momentum.md"
    record = tmp_path / "momentum_memory.md"
    overlay = tmp_path / "momentum_overlay.md"

    diagnoses.write_text(
        "\n".join(
            [
                "# Batch Diagnoses",
                "",
                "## Task task_a (failed, accuracy: 0.0%)",
                "LABEL: Formula literal output",
                "GENERAL_PATTERN: Formula literal output",
                "LIKELY_ANCHOR: formula-vs-literal-output",
                "SKILL_CONTROLLABLE: true",
                "WRONG_APPROACH: The executor wrote a live formula.",
                "CORRECT_GENERAL_APPROACH: Write literal workbook-grounded values.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    previous.write_text("# Previous\n\nprior pattern text\n", encoding="utf-8")

    assert hasattr(momentum, "_write_fallback_outputs")
    momentum._write_fallback_outputs(
        reason="test_failure",
        diagnoses_path=diagnoses,
        previous_record_path=previous,
        record_output_path=record,
        overlay_output_path=overlay,
        iter_num=3,
    )

    record_text = record.read_text(encoding="utf-8")
    overlay_text = overlay.read_text(encoding="utf-8")

    assert "Formula literal output" in overlay_text
    assert "- pattern: formula-literal-output" in overlay_text
    assert "- anchor: formula-vs-literal-output" in overlay_text
    assert "Write literal workbook-grounded values." in overlay_text
    assert "Previous Pattern Record Snapshot" in record_text
    assert "outcome_log" in record_text


def test_momentum_fallback_preserves_already_written_outputs(tmp_path: Path) -> None:
    diagnoses = tmp_path / "batch_diagnoses.md"
    previous = tmp_path / "previous_momentum.md"
    record = tmp_path / "momentum_memory.md"
    overlay = tmp_path / "momentum_overlay.md"

    diagnoses.write_text(
        "\n".join(
            [
                "# Batch Diagnoses",
                "",
                "## Task task_a (failed, accuracy: 0.0%)",
                "LABEL: Later guard error",
                "GENERAL_PATTERN: Later guard error",
                "LIKELY_ANCHOR: target-range-hygiene",
                "WRONG_APPROACH: The writer did extra work after writing outputs.",
                "CORRECT_GENERAL_APPROACH: Keep the already-written outputs.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    previous.write_text("# Previous\n", encoding="utf-8")
    record.write_text("# Agent record\n\nrich synthesized memory\n", encoding="utf-8")
    overlay.write_text("# Agent overlay\n\nrich synthesized overlay\n", encoding="utf-8")

    fallback_written = momentum._write_fallback_unless_outputs_ready(
        reason="executor_tool_call_limit_after_15",
        diagnoses_path=diagnoses,
        previous_record_path=previous,
        record_output_path=record,
        overlay_output_path=overlay,
        iter_num=2,
    )

    assert fallback_written is False
    assert record.read_text(encoding="utf-8") == "# Agent record\n\nrich synthesized memory\n"
    assert overlay.read_text(encoding="utf-8") == "# Agent overlay\n\nrich synthesized overlay\n"


def test_run_momentum_accepts_optimizer_context_inputs() -> None:
    params = inspect.signature(momentum.run_momentum).parameters

    assert "meta_skill_path" in params
    assert "package_health_report_path" in params
    assert "anchor_outcome_context_path" in params


def test_run_momentum_records_cost_when_stream_guard_raises(
    tmp_path: Path,
    monkeypatch,
) -> None:
    diagnoses = tmp_path / "batch_diagnoses.md"
    previous = tmp_path / "previous_momentum.md"
    record = tmp_path / "momentum_memory.md"
    overlay = tmp_path / "momentum_overlay.md"
    skills_dir = tmp_path / "skills"
    skill_dir = skills_dir / "xlsx"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: xlsx\n---\n", encoding="utf-8")
    diagnoses.write_text("# Batch Diagnoses\n", encoding="utf-8")
    previous.write_text("# Previous\n", encoding="utf-8")
    iter_dir = tmp_path / "iter_2"
    iter_dir.mkdir()

    async def fake_stream_with_logging(_result, _logger, **_kwargs):
        record.write_text("# Agent record\n", encoding="utf-8")
        overlay.write_text("# Agent overlay\n", encoding="utf-8")
        raise RuntimeError("executor_tool_call_limit_after_15")

    def fake_run_streamed(_agent, _query, max_turns):
        assert max_turns == 15
        return SimpleNamespace(final_output="")

    class DummyCostTracker:
        def __init__(self):
            self.updated = 0
            self.labels: list[str] = []

        def update(self, result):
            assert result is not None
            self.updated += 1
            return {"input_tokens": 123, "output_tokens": 45, "cost": 0.0}

        def print_step(self, label, _delta):
            self.labels.append(label)

    tracker = DummyCostTracker()
    monkeypatch.setattr("pipeline.momentum.stream_with_logging", fake_stream_with_logging)
    monkeypatch.setattr("pipeline.momentum.Runner.run_streamed", fake_run_streamed)

    asyncio.run(
        momentum.run_momentum(
            diagnoses_path=diagnoses,
            previous_record_path=previous,
            skills_dir=skills_dir,
            record_output_path=record,
            overlay_output_path=overlay,
            model="fake-model",
            project_root=tmp_path,
            cost_tracker=tracker,
            iter_dir=iter_dir,
            iter_num=2,
        )
    )

    assert tracker.updated == 1
    assert tracker.labels == ["MOMENTUM"]
    assert record.read_text(encoding="utf-8") == "# Agent record\n"
    assert overlay.read_text(encoding="utf-8") == "# Agent overlay\n"


def test_cost_tracker_groups_momentum_component() -> None:
    tracker = CostTracker("unknown-test-model")
    tracker.steps.append(
        (
            "MOMENTUM",
            {
                "input_tokens": 10,
                "cached_tokens": 2,
                "output_tokens": 3,
                "reasoning_tokens": 0,
                "requests": 1,
                "cost": 0.0,
            },
        )
    )

    assert tracker.cost_by_component()["momentum"]["input_tokens"] == 10


def test_cost_tracker_groups_meta_and_extractor_components() -> None:
    tracker = CostTracker("unknown-test-model")
    delta = {
        "input_tokens": 10,
        "cached_tokens": 2,
        "output_tokens": 3,
        "reasoning_tokens": 0,
        "requests": 1,
        "cost": 0.0,
    }
    tracker.steps.extend(
        [
            ("PATCHER_META_SKILL", delta),
            ("EXTERNAL_META_SYNTHESIS", delta),
            ("DYNAMIC_EXTRACTOR", delta),
        ]
    )

    by_component = tracker.cost_by_component()

    assert by_component["patcher_meta_skill"]["requests"] == 1
    assert by_component["external_meta_synthesis"]["requests"] == 1
    assert by_component["dynamic_extractor"]["requests"] == 1
    assert "other" not in by_component

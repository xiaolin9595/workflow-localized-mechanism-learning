import json
from pathlib import Path

from pipeline.regression_bank import (
    append_regression_records,
    build_regression_records,
    write_regression_bank_context,
)


def _write_eval_summary(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        json.dumps({"results": rows}, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def test_regression_bank_extracts_pass_to_fail_records(tmp_path: Path) -> None:
    previous = _write_eval_summary(
        tmp_path / "previous.json",
        [
            {"id": "keep_pass", "hard_score": 1.0, "cell_accuracy": 1.0},
            {"id": "regress", "hard_score": 1.0, "cell_accuracy": 1.0},
            {"id": "still_fail", "hard_score": 0.0, "cell_accuracy": 0.3},
        ],
    )
    current = _write_eval_summary(
        tmp_path / "current.json",
        [
            {"id": "keep_pass", "hard_score": 1.0, "cell_accuracy": 1.0},
            {
                "id": "regress",
                "instruction": "Group and sum records while preserving output order.",
                "hard_score": 0.0,
                "cell_accuracy": 0.25,
            },
            {"id": "still_fail", "hard_score": 0.0, "cell_accuracy": 0.2},
        ],
    )

    rows = build_regression_records(
        previous_eval_summary_path=previous,
        current_eval_summary_path=current,
        source="unit-test",
    )
    assert [row["task_id"] for row in rows] == ["regress"]
    assert rows[0]["anchor"] == "aggregation-order-preservation"

    bank = tmp_path / "regression_bank.jsonl"
    assert append_regression_records(bank, rows) == 1
    assert append_regression_records(bank, rows) == 0

    context = write_regression_bank_context(bank, tmp_path / "regression_bank.md")
    text = context.read_text(encoding="utf-8")
    assert "Final/Heldout Regression Bank" in text
    assert "aggregation-order-preservation" in text
    assert "regressions=1" in text


def test_regression_bank_records_compact_skill_diff(tmp_path: Path) -> None:
    previous = _write_eval_summary(
        tmp_path / "previous.json",
        [{"id": "regress", "hard_score": 1.0, "cell_accuracy": 1.0}],
    )
    current = _write_eval_summary(
        tmp_path / "current.json",
        [{"id": "regress", "instruction": "target cells changed", "hard_score": 0.0, "cell_accuracy": 0.4}],
    )
    prev_skill = tmp_path / "prev_skill" / "xlsx"
    curr_skill = tmp_path / "curr_skill" / "xlsx"
    prev_skill.mkdir(parents=True)
    curr_skill.mkdir(parents=True)
    (prev_skill / "SKILL.md").write_text("# Skill\n\n- Preserve target cells.\n", encoding="utf-8")
    (curr_skill / "SKILL.md").write_text("# Skill\n\n- Preserve target cells.\n- Add a bounded write audit.\n", encoding="utf-8")

    rows = build_regression_records(
        previous_eval_summary_path=previous,
        current_eval_summary_path=current,
        source="diff-test",
        previous_skill_dir=tmp_path / "prev_skill",
        current_skill_dir=tmp_path / "curr_skill",
    )

    assert rows[0]["skill_diff"]["changed_files"] == ["SKILL.md"]
    assert "Add a bounded write audit" in rows[0]["skill_diff"]["diff_excerpt"]

    bank = tmp_path / "regression_bank.jsonl"
    append_regression_records(bank, rows)
    context = write_regression_bank_context(bank, tmp_path / "regression_bank.md")
    text = context.read_text(encoding="utf-8")
    assert "changed_files=SKILL.md" in text
    assert "```diff" in text

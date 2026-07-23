from pathlib import Path

from pipeline.training import _batch_provider_blocked_reason, _save_final_skill_snapshot


def _write_skill(root: Path, marker: str) -> None:
    xlsx = root / "xlsx"
    xlsx.mkdir(parents=True)
    (xlsx / "SKILL.md").write_text(
        f"---\nname: xlsx\ndescription: test\n---\n\n# Skill\n\n{marker}\n",
        encoding="utf-8",
    )


def test_final_skill_snapshot_uses_last_live_skill_not_best(tmp_path: Path) -> None:
    live_root = tmp_path / "skills"
    output_dir = tmp_path / "train"
    best_record_path = output_dir / "best_skill" / "record.json"
    _write_skill(live_root, "LIVE_LAST_ITERATION")
    _write_skill(output_dir / "best_skill", "OLDER_BEST")

    record = {"iteration": 1, "hard": 1.0, "soft": 1.0}
    final_record = _save_final_skill_snapshot(
        skills_dir=live_root,
        output_dir=output_dir,
        best_skill_record_path=best_record_path,
        best_skill_record=record,
    )

    final_skill = output_dir / "final_skill" / "xlsx" / "SKILL.md"
    text = final_skill.read_text(encoding="utf-8")
    assert "LIVE_LAST_ITERATION" in text
    assert "OLDER_BEST" not in text
    assert final_record["source"] == "live_skill"
    assert final_record["best_record"] == record


def test_batch_provider_blocked_reason_detects_all_quota_missing_outputs() -> None:
    assessments = [
        {
            "id": "a",
            "is_correct": False,
            "failure_reason": "missing_output",
            "skill_controllable_failure": False,
            "executor_output": (
                "[EXECUTION ERROR] Error code: 429 - "
                "rate_limit_reached_error: usage limit reached"
            ),
        },
        {
            "id": "b",
            "is_correct": False,
            "failure_reason": "missing_output",
            "skill_controllable_failure": False,
            "executor_output": (
                "[EXECUTION ERROR] You've reached your usage limit for this period."
            ),
        },
    ]

    assert _batch_provider_blocked_reason(assessments) == "provider_quota_exhausted"

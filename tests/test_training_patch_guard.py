from pipeline.training import (
    _assessment_accuracy,
    _merge_retry_assessments,
    _package_health_repair_decision,
    _patch_guard_decision,
    _post_patch_regression_decision,
    _score_assessment_batch,
    _unstable_executor_task_ids,
)


def test_patch_guard_keeps_new_fatal_package_health_as_diagnostic_only() -> None:
    changed_files = ["xlsx/references/formula-vs-literal-output.md"]
    decision = _patch_guard_decision(
        changed_files=changed_files,
        patch_output="patched reference",
        package_health_before={"fatal_count": 0, "issues": []},
        package_health_after={
            "fatal_count": 1,
            "issues": [
                {
                    "type": "l3_code_syntax_error",
                    "severity": "fatal",
                    "path": "references/formula-vs-literal-output.md",
                }
            ],
        },
        patch_workflow_hit={
            "context_status": "usable",
            "binding_location_hit": True,
            "edit_kind_hit": "matched",
            "hint_file_hit": "yes",
            "hint_section_hit": "yes",
        },
    )

    assert decision["accepted"] is True
    assert decision["requires_repair"] is False
    assert decision["reason"] == "accepted"
    assert decision["status"] == "patched"
    assert decision["effective_changed_files"] == changed_files


def test_package_health_repair_decision_accepts_repaired_patch() -> None:
    decision = _package_health_repair_decision(
        changed_files=["xlsx/references/formula-vs-literal-output.md"],
        repair_output="fixed orphan reference",
        package_health_before={"fatal_count": 0, "issues": []},
        package_health_repaired={"fatal_count": 0, "issues": []},
    )

    assert decision["accepted"] is True
    assert decision["reason"] == "package_health_repaired"
    assert decision["status"] == "patched_after_health_repair"
    assert decision["effective_changed_files"] == [
        "xlsx/references/formula-vs-literal-output.md"
    ]


def test_package_health_repair_decision_rejects_unrepaired_fatal() -> None:
    decision = _package_health_repair_decision(
        changed_files=["xlsx/references/formula-vs-literal-output.md"],
        repair_output="tried but still broken",
        package_health_before={"fatal_count": 0, "issues": []},
        package_health_repaired={
            "fatal_count": 1,
            "issues": [
                {
                    "type": "orphan_reference",
                    "severity": "fatal",
                    "path": "references/formula-vs-literal-output.md",
                }
            ],
        },
    )

    assert decision["accepted"] is False
    assert decision["reason"] == "package_health_repair_failed"
    assert decision["status"] == "patch_rejected_package_health"
    assert decision["effective_changed_files"] == []


def test_patch_guard_keeps_workflow_audit_miss_as_nonblocking_metadata() -> None:
    changed_files = ["xlsx/SKILL.md"]

    decision = _patch_guard_decision(
        changed_files=changed_files,
        patch_output="patched SKILL.md",
        package_health_before={"fatal_count": 0, "issues": []},
        package_health_after={"fatal_count": 0, "issues": []},
        patch_workflow_hit={
            "context_status": "conflicted",
            "binding_location_hit": False,
            "edit_kind_hit": "mismatch",
            "hint_file_hit": "yes",
            "hint_section_hit": "yes",
        },
    )

    assert decision["accepted"] is True
    assert decision["reason"] == "accepted"
    assert decision["status"] == "patched"
    assert decision["effective_changed_files"] == changed_files


def test_patch_guard_rejects_tool_call_limit_patch_error() -> None:
    decision = _patch_guard_decision(
        changed_files=["xlsx/references/target-range-hygiene.md"],
        patch_output="[PATCH ERROR] executor_tool_call_limit_after_20",
        package_health_before={"fatal_count": 0, "issues": []},
        package_health_after={"fatal_count": 0, "issues": []},
        patch_workflow_hit={
            "context_status": "usable",
            "binding_location_hit": True,
            "edit_kind_hit": "matched",
            "hint_file_hit": "yes",
            "hint_section_hit": "yes",
        },
    )

    assert decision["accepted"] is False
    assert decision["reason"] == "patcher_incomplete"
    assert decision["status"] == "patch_rejected_incomplete"
    assert decision["effective_changed_files"] == []


def test_patch_guard_accepts_clean_workflow_bound_patch() -> None:
    changed_files = ["xlsx/references/target-range-hygiene.md"]

    decision = _patch_guard_decision(
        changed_files=changed_files,
        patch_output="patched reference",
        package_health_before={"fatal_count": 0, "issues": []},
        package_health_after={"fatal_count": 0, "issues": []},
        patch_workflow_hit={
            "context_status": "usable",
            "binding_location_hit": True,
            "edit_kind_hit": "matched",
            "hint_file_hit": "yes",
            "hint_section_hit": "yes",
        },
    )

    assert decision["accepted"] is True
    assert decision["reason"] == "accepted"
    assert decision["status"] == "patched"
    assert decision["effective_changed_files"] == changed_files


def test_post_patch_regression_decision_rejects_hard_regression() -> None:
    decision = _post_patch_regression_decision(
        parent_hard=0.5,
        parent_soft=0.5,
        candidate_hard=0.0,
        candidate_soft=0.9,
        changed_files=["xlsx/references/formula-vs-literal-output.md"],
    )

    assert decision["accepted"] is False
    assert decision["reason"] == "post_patch_batch_regression"
    assert decision["status"] == "rejected_post_patch_regression"
    assert decision["effective_changed_files"] == []
    assert decision["hard_delta"] == -0.5


def test_post_patch_regression_decision_accepts_hard_gain_even_with_soft_drop() -> None:
    changed_files = ["xlsx/references/formula-vs-literal-output.md"]
    decision = _post_patch_regression_decision(
        parent_hard=0.5,
        parent_soft=0.95,
        candidate_hard=0.75,
        candidate_soft=0.7,
        changed_files=changed_files,
    )

    assert decision["accepted"] is True
    assert decision["reason"] == "post_patch_batch_non_regression"
    assert decision["effective_changed_files"] == changed_files


def test_post_patch_regression_decision_rejects_soft_drop_on_hard_tie() -> None:
    decision = _post_patch_regression_decision(
        parent_hard=0.5,
        parent_soft=0.8,
        candidate_hard=0.5,
        candidate_soft=0.79,
        changed_files=["xlsx/references/formula-vs-literal-output.md"],
    )

    assert decision["accepted"] is False
    assert decision["reason"] == "post_patch_batch_regression"
    assert decision["hard_delta"] == 0
    assert decision["soft_delta"] < 0


def test_post_patch_regression_decision_accepts_non_regression() -> None:
    changed_files = ["xlsx/references/formula-vs-literal-output.md"]
    decision = _post_patch_regression_decision(
        parent_hard=0.5,
        parent_soft=0.5,
        candidate_hard=0.5,
        candidate_soft=0.7,
        changed_files=changed_files,
    )

    assert decision["accepted"] is True
    assert decision["reason"] == "post_patch_batch_non_regression"
    assert decision["status"] == "patched"
    assert decision["effective_changed_files"] == changed_files


def test_assessment_accuracy_accepts_runtime_and_saved_shapes() -> None:
    assert _assessment_accuracy({"accuracy": {"accuracy": 0.75}}) == 0.75
    assert _assessment_accuracy({"accuracy": 0.5}) == 0.5
    assert _assessment_accuracy({"accuracy": None}) == 0.0


def test_unstable_executor_task_ids_detects_missing_output_and_tool_limits() -> None:
    task_ids = _unstable_executor_task_ids(
        [
            {
                "id": "missing",
                "is_correct": False,
                "failure_reason": "missing_output",
                "skill_controllable_failure": False,
            },
            {
                "id": "turns",
                "is_correct": False,
                "executor_output": "[EXECUTION ERROR] Max turns (30) exceeded",
                "skill_controllable_failure": True,
            },
            {
                "id": "semantic",
                "is_correct": False,
                "failure_reason": "",
                "skill_controllable_failure": True,
                "accuracy": {"accuracy": 0.25},
            },
            {
                "id": "pass-with-noise",
                "is_correct": True,
                "failure_reason": "[EXECUTION ERROR] Max turns (30) exceeded",
            },
        ]
    )

    assert task_ids == ["missing", "turns"]


def test_merge_retry_assessments_replaces_only_unstable_tasks() -> None:
    original = [
        {"id": "a", "is_correct": False, "accuracy": {"accuracy": 0.0}},
        {"id": "b", "is_correct": True, "accuracy": {"accuracy": 1.0}},
    ]
    retry = [{"id": "a", "is_correct": True, "accuracy": {"accuracy": 1.0}}]

    merged = _merge_retry_assessments(original, retry)

    assert [row["id"] for row in merged] == ["a", "b"]
    assert merged[0]["is_correct"] is True
    assert merged[1]["is_correct"] is True
    assert _score_assessment_batch(merged) == {
        "hard": 1.0,
        "soft": 1.0,
        "correct": 2,
        "total": 2,
    }

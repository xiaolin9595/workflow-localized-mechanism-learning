import asyncio
import json
from pathlib import Path

from pipeline.provider_errors import provider_blocked_reason
from runners import stream_runner


def test_provider_errors_classifies_xunfei_capacity_exhaustion() -> None:
    message = (
        "Xunfei request failed with Sid: cht000d8eb9@dx19 "
        "code: 11210, msg: NotEnoughCvError"
    )

    assert provider_blocked_reason(message) == "provider_capacity_exhausted"


def test_eval_max_samples_limits_indices_without_changing_test_case_count() -> None:
    indices = [10, 11, 12, 13]

    assert stream_runner._limit_indices(indices, max_samples=2) == [10, 11]
    assert stream_runner._limit_indices(indices, max_samples=None) == indices
    assert stream_runner._limit_indices(indices, max_samples=0) == indices


def test_stream_runner_stops_eval_after_provider_quota_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[int] = []

    async def fake_execute_record(
        _dataset,
        idx,
        *_args,
        **_kwargs,
    ):
        calls.append(idx)
        return {
            "index": idx,
            "id": str(idx),
            "status": "retry_needed",
            "retry_reason": "exec_error_no_output",
            "exec_errors": [
                "Error code: 429 - {'error': {'message': "
                "\"You've reached your usage limit for this period.\", "
                "'type': 'rate_limit_reached_error'}}"
            ],
            "cell_accuracy": 0.0,
            "hard_score": 0.0,
            "match_count": 0,
            "total_count": 0,
            "elapsed": 0,
            "cost": {},
        }

    monkeypatch.setattr(stream_runner, "_execute_record", fake_execute_record)
    monkeypatch.setattr(stream_runner, "get_client_for_model", lambda _model: object())

    dataset = [{"id": str(i), "instruction": "task", "answer_position": "A1"} for i in range(3)]
    summary = asyncio.run(
        stream_runner.run_stream(
            indices=[0, 1, 2],
            dataset=dataset,
            skill_dir=tmp_path / "skills",
            model="kimi-for-coding",
            workdir=tmp_path / "eval",
            data_dir=tmp_path / "data",
            project_root=tmp_path,
            executor_concurrency=1,
            grader_concurrency=1,
            use_soffice_wrapper=False,
        )
    )

    assert calls == [0]
    assert summary["status"] == "provider_blocked"
    assert summary["aggregate"]["retry_needed"] == 1
    assert summary["aggregate"]["stopped_early"] == 2
    assert summary["provider_blocked_reason"] == "provider_quota_exhausted"


def test_stream_runner_stops_eval_after_xunfei_capacity_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[int] = []

    async def fake_execute_record(
        _dataset,
        idx,
        *_args,
        **_kwargs,
    ):
        calls.append(idx)
        return {
            "index": idx,
            "id": str(idx),
            "status": "retry_needed",
            "retry_reason": "exec_error_no_output",
            "exec_errors": [
                "Xunfei request failed with Sid: cht000d8eb9@dx19 "
                "code: 11210, msg: NotEnoughCvError"
            ],
            "cell_accuracy": 0.0,
            "hard_score": 0.0,
            "match_count": 0,
            "total_count": 0,
            "elapsed": 0,
            "cost": {},
        }

    monkeypatch.setattr(stream_runner, "_execute_record", fake_execute_record)
    monkeypatch.setattr(stream_runner, "get_client_for_model", lambda _model: object())

    dataset = [{"id": str(i), "instruction": "task", "answer_position": "A1"} for i in range(4)]
    summary = asyncio.run(
        stream_runner.run_stream(
            indices=[0, 1, 2, 3],
            dataset=dataset,
            skill_dir=tmp_path / "skills",
            model="astron-code-latest",
            workdir=tmp_path / "eval",
            data_dir=tmp_path / "data",
            project_root=tmp_path,
            executor_concurrency=1,
            grader_concurrency=1,
            use_soffice_wrapper=False,
        )
    )

    assert calls == [0]
    assert summary["status"] == "provider_blocked"
    assert summary["aggregate"]["retry_needed"] == 1
    assert summary["aggregate"]["stopped_early"] == 3
    assert summary["provider_blocked_reason"] == "provider_capacity_exhausted"


def test_nested_eval_metrics_update_uses_conservative_scores(
    tmp_path: Path,
    monkeypatch,
) -> None:
    results_root = tmp_path / "results"
    run_dir = results_root / "runs" / "run-a"
    workdir = run_dir / "eval" / "eval100_final_skill"
    workdir.mkdir(parents=True)
    config_path = run_dir / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "run_id": "run-a",
                "status": "completed",
                "metrics": {"test_hard": None, "test_cell_acc": None},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(stream_runner, "manifest_upsert", lambda *_args, **_kwargs: None)

    stream_runner._maybe_update_run_metrics(
        workdir,
        {
            "status": "completed",
            "total": 100,
            "aggregate": {
                "conservative_hard_if_pending_zero": 0.16,
                "mean_hard": 0.16,
                "mean_cell_accuracy": 0.2131,
                "mean_hard_graded": 0.5926,
                "mean_cell_graded": 0.7892,
                "n_graded": 27,
                "retry_needed": 73,
                "best_possible_hard": 0.16,
            },
        },
        results_root,
    )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = config["metrics"]
    assert metrics["eval_status"] == "completed"
    assert metrics["test_hard"] == 0.16
    assert metrics["test_cell_acc"] == 0.2131
    assert metrics["eval_hard_graded"] == 0.5926
    assert metrics["eval_cell_acc_graded"] == 0.7892
    assert metrics["eval_retry_needed"] == 73
    assert metrics["eval_best_possible_hard"] == 0.16
    assert metrics["eval_n_graded"] == 27
    assert metrics["eval_n_total"] == 100

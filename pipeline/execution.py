"""Executor-side data preparation and assessment helpers."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path

from agents import Runner

from evaluators.xlsx_compare import (
    cells_to_text,
    compute_accuracy,
    extract_cells,
    format_comparison,
)
from pipeline.executor import SkillAgent
from prompts.executor import EXECUTOR_PROMPT
from runners.cost_tracker import CostTracker
from runners.model_settings import get_model_kwargs
from runners.trajectory_logger import (
    TrajectoryLogger,
    build_execution_trace,
    set_phase,
    stream_with_logging,
)

def _write_workspace(path: Path, data: dict | str) -> None:
    """Write a JSON or text artifact to the shared workspace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_dataset(data_dir: Path) -> list[dict]:
    """Load SpreadSheetBench dataset.json."""
    dataset_path = data_dir / "dataset.json"
    with open(dataset_path, encoding="utf-8") as f:
        return json.load(f)


def build_task_string(
    example: dict,
    input_xlsx_path: Path,
    output_xlsx_path: Path,
) -> str:
    """Construct the task string for the executor agent."""
    input_xlsx_path = input_xlsx_path.resolve()
    output_xlsx_path = output_xlsx_path.resolve()
    task_workdir = input_xlsx_path.parent
    return (
        f"A user needs help with a spreadsheet task.\n\n"
        f"## User's Request\n"
        f"{example['instruction']}\n\n"
        f"## Input File\n"
        f"The spreadsheet is at: {input_xlsx_path}\n\n"
        f"## Current Task Workdir\n"
        f"{task_workdir}\n\n"
        f"## Instructions\n"
        f"1. Read the input spreadsheet\n"
        f"2. Write Python code to accomplish the user's request\n"
        f"3. Save the result to: {output_xlsx_path}\n"
        f"4. The answer should appear in cells: {example['answer_position']}\n\n"
        f"Execution budget: use at most one short workbook probe, then write "
        f"`solution.py` in the current task workdir, run it once, and perform "
        f"at most one repair run if it fails. Once `{output_xlsx_path.name}` "
        f"exists and the declared target cells have been read back, finish "
        f"immediately. You are graded only by the saved workbook.\n\n"
        f"Use openpyxl to read and write the Excel file. "
        f"Make sure to save the workbook after making changes."
    )


def build_ground_truth_text(
    example: dict,
    answer_xlsx_path: Path,
) -> str:
    """Pre-extract ground truth cells as text."""
    cells = extract_cells(answer_xlsx_path, example["answer_position"])
    return (
        f"Expected cell values at {example['answer_position']}:\n"
        + cells_to_text(cells)
    )


def prepare_seed_data(
    dataset: list[dict],
    idx: int,
    data_dir: Path,
    workdir: Path,
) -> dict:
    """Set up per-seed working directory and build task/ground-truth strings."""
    example = dataset[idx]
    ex_id = example["id"]

    spreadsheet_dir = data_dir / "spreadsheet" / str(ex_id)
    input_path = spreadsheet_dir / f"1_{ex_id}_input.xlsx"
    answer_path = spreadsheet_dir / f"1_{ex_id}_answer.xlsx"

    task_workdir = workdir / f"evolve_{ex_id}"
    task_workdir.mkdir(parents=True, exist_ok=True)
    task_input = task_workdir / "input.xlsx"
    shutil.copy2(input_path, task_input)
    task_output = task_workdir / "output.xlsx"
    for stale_name in ("output.xlsx", "solution.py", "code.py"):
        stale_path = task_workdir / stale_name
        if stale_path.exists():
            try:
                stale_path.unlink()
            except OSError:
                pass

    task_str = build_task_string(example, task_input, task_output)
    ground_truth = build_ground_truth_text(example, answer_path)

    return {
        "index": idx,
        "id": ex_id,
        "example": example,
        "task_str": task_str,
        "ground_truth": ground_truth,
        "task_output": task_output,
        "answer_path": answer_path,
        "task_workdir": task_workdir,
    }


async def run_execute(
    seed_data: dict,
    semaphore: asyncio.Semaphore,
    skills_dir: Path,
    model: str,
    project_root: Path,
    max_turns: int,
    executor_timeout: int,
    round_num: int,
    cost_tracker: CostTracker,
    openai_client=None,
) -> dict:
    """Execute ONE seed with SkillAgent."""
    async with semaphore:
        idx = seed_data["index"]
        ex_id = seed_data["id"]
        task_str = seed_data["task_str"]
        task_workdir = seed_data["task_workdir"]

        print(f"\n  [exec] Starting seed {idx} (id={ex_id}) round={round_num}")
        model_kwargs = get_model_kwargs(model, openai_client=openai_client)

        log_path = task_workdir / f"exec_r{round_num}.jsonl"
        logger = TrajectoryLogger(log_path)
        set_phase("EXECUTE", logger)

        executor = SkillAgent(
            skills_dir=skills_dir,
            model=model,
            max_turns=max_turns,
            system_prompt=EXECUTOR_PROMPT,
            model_kwargs=model_kwargs,
            include_skills=["xlsx"],
            project_root=project_root,
            writable_roots=[task_workdir],
        )

        t0 = time.time()
        executor_output = ""
        try:
            result = Runner.run_streamed(
                executor.agent, task_str, max_turns=max_turns,
            )
            await asyncio.wait_for(
                stream_with_logging(
                    result,
                    logger,
                    max_run_items=max(90, max_turns * 6),
                    max_tool_calls=max(30, max_turns + 12),
                ),
                timeout=executor_timeout,
            )
            executor_output = result.final_output or ""
            delta = cost_tracker.update(result)
            cost_tracker.print_step(f"EXEC seed={idx} r{round_num}", delta)
        except asyncio.TimeoutError:
            error_msg = f"executor_timeout_after_{executor_timeout}s"
            print(f"  [exec] Seed {idx} EXECUTE error: {error_msg}")
            logger.log_meta("error", {"message": error_msg})
            executor_output = f"[EXECUTION ERROR] {error_msg}"
        except Exception as e:
            print(f"  [exec] Seed {idx} EXECUTE error: {e}")
            logger.log_meta("error", {"message": str(e)})
            executor_output = f"[EXECUTION ERROR] {e}"

        logger.flush()
        elapsed = round(time.time() - t0, 2)

        return {
            "index": idx,
            "id": ex_id,
            "executor_output": executor_output,
            "elapsed": elapsed,
            "trajectory_path": str(log_path),
            "logger": logger,
            "task_workdir": str(task_workdir),
        }


def assess_seed(seed_data: dict, exec_result: dict, round_num: int = 0) -> dict:
    """Programmatic evaluation — no LLM. Computes accuracy + cell diff.

    Also writes execution trace and assessment to workspace, named by round
    to avoid overwrites across rounds.
    """
    idx = seed_data["index"]
    ex_id = seed_data["id"]
    example = seed_data["example"]
    task_output = seed_data["task_output"]
    answer_path = seed_data["answer_path"]

    raw_error = str(exec_result.get("executor_output", ""))
    if not task_output.exists():
        acc = {"accuracy": 0.0, "match_count": 0, "total_count": 0}
        trace_path = Path(exec_result["task_workdir"]) / f"execution_trace_r{round_num}.md"
        try:
            trace_text = build_execution_trace(exec_result["trajectory_path"])
            _write_workspace(trace_path, trace_text)
        except Exception:
            _write_workspace(trace_path, "(trace unavailable; output file missing)")
        assessment_path = Path(exec_result["task_workdir"]) / f"assessment_r{round_num}.json"
        _write_workspace(assessment_path, {
            "accuracy": acc["accuracy"],
            "match_count": acc["match_count"],
            "total_count": acc["total_count"],
            "is_correct": False,
            "failure_reason": "missing_output",
            "skill_controllable_failure": False,
        })
        print(f"  [assess] Seed {idx} (id={ex_id}): missing output.xlsx")
        return {
            "index": idx,
            "id": ex_id,
            "example": example,
            "task_str": seed_data["task_str"],
            "ground_truth": seed_data["ground_truth"],
            "executor_output": exec_result["executor_output"],
            "is_correct": False,
            "accuracy": acc,
            "cell_comparison": "(output.xlsx missing; no cell comparison available)",
            "elapsed": exec_result["elapsed"],
            "trajectory_path": exec_result["trajectory_path"],
            "execution_trace_path": str(trace_path),
            "task_workdir": exec_result["task_workdir"],
            "failure_reason": "missing_output",
            "skill_controllable_failure": False,
        }

    # format_comparison recalculates the output file (soffice) once,
    # then compute_accuracy skips recalculation to avoid double work.
    try:
        cell_comp = format_comparison(
            task_output, answer_path, example["answer_position"],
        )
        acc = compute_accuracy(
            task_output, answer_path, example["answer_position"],
            recalculate=False,
        )
        failure_reason = ""
        skill_controllable_failure = True
    except Exception as exc:  # noqa: BLE001
        cell_comp = f"(grading failed before cell comparison: {exc})"
        acc = {"accuracy": 0.0, "match_count": 0, "total_count": 0}
        failure_reason = f"grading_exception: {exc}"
        skill_controllable_failure = False
    is_correct = acc["accuracy"] == 1.0

    print(
        f"  [assess] Seed {idx} (id={ex_id}): "
        f"acc={acc['match_count']}/{acc['total_count']} "
        f"({acc['accuracy']:.1%}){' PASS' if is_correct else ''}"
    )

    # Write execution trace to workspace (round-numbered to avoid overwrites)
    trace_path = Path(exec_result["task_workdir"]) / f"execution_trace_r{round_num}.md"
    try:
        trace_text = build_execution_trace(exec_result["trajectory_path"])
        _write_workspace(trace_path, trace_text)
    except Exception as e:
        print(f"  [assess] Seed {idx}: trace extraction failed: {e}")
        _write_workspace(trace_path, "(trace extraction failed)")

    # Write assessment to workspace (round-numbered to avoid overwrites)
    assessment_path = Path(exec_result["task_workdir"]) / f"assessment_r{round_num}.json"
    _write_workspace(assessment_path, {
        "accuracy": acc["accuracy"],
        "match_count": acc["match_count"],
        "total_count": acc["total_count"],
        "is_correct": is_correct,
        "failure_reason": failure_reason,
        "skill_controllable_failure": skill_controllable_failure,
    })

    return {
        "index": idx,
        "id": ex_id,
        "example": example,
        "task_str": seed_data["task_str"],
        "ground_truth": seed_data["ground_truth"],
        "executor_output": exec_result["executor_output"],
        "is_correct": is_correct,
        "accuracy": acc,
        "cell_comparison": cell_comp,
        "elapsed": exec_result["elapsed"],
        "trajectory_path": exec_result["trajectory_path"],
        "execution_trace_path": str(trace_path),
        "task_workdir": exec_result["task_workdir"],
        "failure_reason": failure_reason or raw_error[:300],
        "skill_controllable_failure": skill_controllable_failure,
    }

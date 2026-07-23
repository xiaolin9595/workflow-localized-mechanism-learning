import asyncio
import os
import time
from pathlib import Path

from pipeline.helpers import _write_allowed
from pipeline.execution import build_task_string
from pipeline.executor import (
    SkillAgent,
    build_read_reference_tool,
    _create_shell_subprocess,
    _normalize_shell_commands,
    _prepare_task_runtime_links,
    _resolve_executor_write_path,
    _shell_command_allowed,
    _shell_commands_from_args,
    _terminate_shell_process_tree,
)


def test_write_file_can_be_restricted(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed.md"
    blocked = tmp_path / "blocked.md"
    allowed_set = {allowed.resolve()}

    assert _write_allowed(allowed, allowed_set)
    assert not _write_allowed(blocked, allowed_set)
    assert _write_allowed(blocked, None)


def test_skill_agent_records_writable_roots(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    xlsx = skills / "xlsx"
    xlsx.mkdir(parents=True)
    (xlsx / "SKILL.md").write_text(
        "---\nname: xlsx\ndescription: test skill\n---\n# Test\n",
        encoding="utf-8",
    )
    workdir = tmp_path / "task"
    workdir.mkdir()

    agent = SkillAgent(
        skills_dir=skills,
        project_root=tmp_path,
        writable_roots=[workdir],
        include_skills=["xlsx"],
    )

    assert agent.writable_roots == [workdir.resolve()]
    assert "edit_file" in agent.tool_names
    assert "write_file" in agent.tool_names


def test_read_reference_allows_omitted_skill_name_for_single_skill(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    xlsx = skills / "xlsx"
    refs = xlsx / "references"
    refs.mkdir(parents=True)
    (xlsx / "SKILL.md").write_text(
        "---\nname: xlsx\ndescription: test skill\n---\n# Test\n",
        encoding="utf-8",
    )
    (refs / "topic.md").write_text("reference body", encoding="utf-8")

    agent = SkillAgent(
        skills_dir=skills,
        project_root=tmp_path,
        include_skills=["xlsx"],
    )
    tool = build_read_reference_tool(agent.skill_manager)

    assert "skill_name" not in tool.params_json_schema["required"]


def test_build_task_string_uses_absolute_input_output_paths(tmp_path: Path) -> None:
    example = {
        "instruction": "update the workbook",
        "answer_position": "A1",
    }
    task = build_task_string(
        example,
        tmp_path / "work" / "input.xlsx",
        tmp_path / "work" / "output.xlsx",
    )

    assert str((tmp_path / "work" / "input.xlsx").resolve()) in task
    assert str((tmp_path / "work" / "output.xlsx").resolve()) in task
    assert "The spreadsheet is at: work/input.xlsx" not in task


def test_normalize_shell_commands_accepts_string_or_list() -> None:
    assert _normalize_shell_commands("ls -la") == ["ls -la"]
    assert _normalize_shell_commands(["pwd", "ls"]) == ["pwd", "ls"]


def test_shell_commands_from_args_accepts_command_alias() -> None:
    assert _shell_commands_from_args({"command": "pwd"}) == ["pwd"]
    assert _shell_commands_from_args({"commands": ["pwd", "ls"]}) == ["pwd", "ls"]


def test_executor_write_path_resolves_simple_relative_to_task_root(tmp_path: Path) -> None:
    project = tmp_path / "project"
    task = project / "results" / "run" / "task"
    project.mkdir()
    task.mkdir(parents=True)

    assert _resolve_executor_write_path(
        "solution.py",
        project_root=project,
        writable_roots=[task],
    ) == (task / "solution.py").resolve()
    assert _resolve_executor_write_path(
        "results/run/task/solution.py",
        project_root=project,
        writable_roots=[task],
    ) == (task / "solution.py").resolve()


def test_prepare_task_runtime_links_adds_results_symlink(tmp_path: Path) -> None:
    project = tmp_path / "project"
    results = project / "results"
    task = project / "work" / "task"
    results.mkdir(parents=True)
    task.mkdir(parents=True)

    _prepare_task_runtime_links(project, [task])

    link = task / "results"
    assert link.is_symlink()
    assert link.resolve() == results.resolve()


def test_shell_command_allowed_blocks_file_mutation() -> None:
    assert _shell_command_allowed("python3 task/inspect.py")[0]
    assert not _shell_command_allowed("cat > inspect.py <<'PY'")[0]
    assert not _shell_command_allowed("rm task/inspect.py")[0]


def test_shell_process_timeout_cleanup_kills_child_process(tmp_path: Path) -> None:
    async def run_case() -> None:
        child_pid_path = tmp_path / "child.pid"
        cmd = (
            "python3 -c "
            + repr(
                "import os, pathlib, time; "
                f"pathlib.Path({str(child_pid_path)!r}).write_text(str(os.getpid())); "
                "time.sleep(60)"
            )
        )
        proc = await _create_shell_subprocess(
            cmd,
            cwd=tmp_path,
            env={**os.environ, "PYTHONSAFEPATH": "1"},
        )
        deadline = time.time() + 5
        while not child_pid_path.exists() and time.time() < deadline:
            await asyncio.sleep(0.05)
        assert child_pid_path.exists()
        child_pid = int(child_pid_path.read_text(encoding="utf-8"))
        os.kill(child_pid, 0)

        await _terminate_shell_process_tree(proc)

        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                return
            await asyncio.sleep(0.05)
        raise AssertionError(f"child process {child_pid} survived shell cleanup")

    asyncio.run(run_case())

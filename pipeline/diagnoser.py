"""Per-task diagnose stage.

Two diagnoser flavors run in parallel inside the training loop:
  - "failure": a task in the current batch failed. Diagnose what the agent
    got wrong by reading the trace + cell comparison + answer.
  - "contrastive": a task that previously failed (in the base trajectory)
    now succeeds. Diagnose what changed — what knowledge in the evolved
    skill produced the success.

`classify_batch` is the trivial post-execute splitter that tells the
training loop which assessments go to which diagnoser flavor.
"""

import asyncio
import json
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any, Optional

from agents import Agent, FunctionTool, Runner, function_tool
from agents.tool_context import ToolContext

from external_skills.formula_policy import has_explicit_live_formula_signal
from pipeline.executor import _shell_commands_from_args
from pipeline.helpers import _build_file_tools, _resolve_model
from pipeline.meta_skill import format_meta_skill_context
from pipeline.execution import _write_workspace
from prompts.diagnoser import (
    CANDIDATE_FAILURE_DIAGNOSER_PROMPT,
    COMPACT_DIAGNOSER_PROMPT,
    CONTRASTIVE_DIAGNOSER_PROMPT,
    FAILURE_DIAGNOSER_PROMPT,
)
from runners.cost_tracker import CostTracker
from runners.model_settings import get_model_settings
from runners.trajectory_logger import (
    TrajectoryLogger,
    save_merged_trace,
    stream_with_logging,
)


def _build_diagnoser_shell_tool(project_root: Path) -> FunctionTool:
    """Build a shell tool for diagnoser-side evidence inspection."""
    root = project_root.resolve()

    def _is_read_only_command(cmd: str) -> tuple[bool, str]:
        try:
            parts = shlex.split(cmd)
        except ValueError as exc:
            return False, f"could not parse command safely: {exc}"
        if not parts:
            return True, ""
        # `python3 script.py` is allowed for read-only inspection scripts, but
        # shell redirection and common destructive commands are blocked.
        if re.search(r"(^|\s)(\d?>|>>|&>)", cmd):
            return False, "shell redirection is not allowed in diagnoser shell"
        if re.search(r"(^|[;&|]\s*)(rm|rmdir|mv|cp|touch|mkdir|chmod|chown|truncate|tee|dd)\b", cmd):
            return False, "destructive or file-mutating shell command is not allowed"
        if re.search(r"\b(sed\s+-i|perl\s+-pi)\b", cmd):
            return False, "in-place editing is not allowed"
        return True, ""

    async def shell_handler(_ctx: ToolContext[Any], args_json: str) -> str:
        try:
            args = json.loads(args_json)
            commands = _shell_commands_from_args(args)
        except Exception as exc:
            return f"Error: invalid shell tool arguments: {exc}"
        timeout_ms = args.get("timeout_ms")
        timeout_sec = (timeout_ms / 1000.0) if timeout_ms else 60

        outputs = []
        for cmd in commands:
            ok, reason = _is_read_only_command(cmd)
            if not ok:
                outputs.append(f"Command: {cmd}\nError: {reason}")
                break
            try:
                proc = await asyncio.create_subprocess_shell(
                    cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(root),
                    env={**os.environ},
                )
                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(), timeout=timeout_sec,
                    )
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    outputs.append(f"Command: {cmd}\nError: timed out after {timeout_sec}s")
                    break
                text = f"Command: {cmd}\n"
                if stdout:
                    text += f"stdout:\n{stdout.decode()}\n"
                if stderr:
                    text += f"stderr:\n{stderr.decode()}\n"
                text += f"exit_code: {proc.returncode}"
                outputs.append(text)
            except Exception as exc:
                outputs.append(f"Command: {cmd}\nError: {exc}")
                break
        return "\n\n".join(outputs) if outputs else "No output"

    return FunctionTool(
        name="shell",
        description=(
            "Run short read-only shell commands for diagnosis, such as listing "
            "task files or printing workbook metadata. Do not modify files."
        ),
        params_json_schema={
            "type": "object",
            "properties": {
                "commands": {
                    "type": ["array", "string"],
                    "items": {"type": "string"},
                    "description": "A shell command string, or a list of shell command strings.",
                },
                "command": {
                    "type": "string",
                    "description": "Compatibility alias for a single shell command. Prefer `commands`.",
                },
                "timeout_ms": {
                    "type": "integer",
                    "description": "Optional timeout in milliseconds (default: 60000).",
                },
            },
            "required": [],
        },
        on_invoke_tool=shell_handler,
        strict_json_schema=False,
    )


def _build_diagnoser_write_tool(diagnosis_dir: Path):
    """Build a write_file tool scoped to the diagnosis artifact directory."""
    allowed_root = diagnosis_dir.resolve()

    @function_tool
    def write_file(file_path: str, content: str) -> str:
        """Write a temporary diagnosis helper file inside the diagnosis directory.

        Args:
            file_path: Relative path or absolute path under the diagnosis directory.
            content: Text content to write.
        """
        p = Path(file_path)
        if not p.is_absolute():
            p = allowed_root / p
        p = p.resolve()
        try:
            p.relative_to(allowed_root)
        except ValueError:
            return (
                "Error: diagnoser write_file is restricted to "
                f"{allowed_root}. Write temporary inspection scripts there."
            )
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return f"Successfully wrote {len(content)} characters to {p}"
        except Exception as exc:
            return f"Error writing file: {exc}"

    return write_file


# ═══════════════════════════════════════════════════════════════════════════
# CLASSIFY — split batch results into failed vs contrastive
# ═══════════════════════════════════════════════════════════════════════════

def classify_batch(assessments: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split assessed seeds into complete failures and contrastive (now correct).

    All seeds in the training set failed with the base skill. If a seed
    now succeeds with the evolved skill, it provides a contrastive signal.

    Returns:
        (failed, contrastive) — two lists of assessment dicts.
    """
    failed = [
        a for a in assessments
        if not a["is_correct"] and a.get("skill_controllable_failure", True)
    ]
    contrastive = [a for a in assessments if a["is_correct"]]
    return failed, contrastive


# ═══════════════════════════════════════════════════════════════════════════
# DIAGNOSE — per-task diagnosis (parallel)
# ═══════════════════════════════════════════════════════════════════════════

def _build_failure_diagnosis_query(
    assessment: dict,
    merged_trace_path: Path,
    skill_dir: Path,
    meta_skill_path: Optional[Path] = None,
) -> str:
    """Build the query for the complete failure diagnoser."""
    task_desc = assessment["example"]["instruction"]
    cell_comp = assessment["cell_comparison"]
    acc = assessment["accuracy"]

    meta_context = format_meta_skill_context(meta_skill_path, stage="diagnoser")
    meta_section = f"\n\n## Optimizer Meta Skill Context\n{meta_context}" if meta_context else ""
    return (
        f"## Task\n{task_desc}\n\n"
        f"## Cell Comparison (expected vs actual)\n"
        f"Accuracy: {acc['match_count']}/{acc['total_count']} "
        f"({acc['accuracy']:.1%})\n\n"
        f"{cell_comp}\n\n"
        f"## Files (read text files with read_file; use shell only for read-only inspection)\n"
        f"- Execution trace: {merged_trace_path}\n"
        f"- Generated solution/script files are in: {assessment['task_workdir']}\n"
        f"- Workbook files are in: {assessment['task_workdir']}\n"
        f"- Do not modify files. If workbook inspection is necessary, use "
        f"short read-only Python commands through shell. If the command is "
        f"too complex for python -c, write a helper script under this diagnosis "
        f"directory only: {merged_trace_path.parent.parent / ('diagnose_' + str(assessment['id']))}\n"
        f"- Skill directory: {skill_dir}\n"
        f"{meta_section}"
    )


def _build_contrastive_diagnosis_query(
    assessment: dict,
    merged_trace_path: Path,
    base_trace_path: Path,
    base_cell_comparison: str,
    skill_dir: Path,
    meta_skill_path: Optional[Path] = None,
) -> str:
    """Build the query for the contrastive diagnoser."""
    task_desc = assessment["example"]["instruction"]

    meta_context = format_meta_skill_context(meta_skill_path, stage="diagnoser")
    meta_section = f"\n\n## Optimizer Meta Skill Context\n{meta_context}" if meta_context else ""
    return (
        f"## Task\n{task_desc}\n\n"
        f"## What was wrong in the first attempt\n"
        f"{base_cell_comparison}\n\n"
        f"## Files (read text files with read_file; use shell only for read-only inspection)\n"
        f"- First attempt trace (failed): {base_trace_path}\n"
        f"- Second attempt trace (succeeded): {merged_trace_path}\n"
        f"- Generated solution/script files are in: {assessment['task_workdir']}\n"
        f"- Workbook files are in: {assessment['task_workdir']}\n"
        f"- Do not modify files. If workbook inspection is necessary, use "
        f"short read-only Python commands through shell. If the command is "
        f"too complex for python -c, write a helper script under this diagnosis "
        f"directory only: {merged_trace_path.parent.parent / ('diagnose_' + str(assessment['id']))}\n"
        f"- Skill directory: {skill_dir}\n"
        f"{meta_section}"
    )


def _extract_diagnosis(agent_output: str) -> str:
    """Extract the <diagnosis> block from agent output."""
    match = re.search(r"<diagnosis>(.*?)</diagnosis>", agent_output, re.DOTALL)
    if match:
        return match.group(1).strip()
    return agent_output.strip()


DIAGNOSIS_FIELD_NAMES = {
    "LABEL",
    "GENERAL_PATTERN",
    "WRONG_APPROACH",
    "OBSERVABLE_EVIDENCE",
    "MISSING_REASONING_STEP",
    "CORRECT_GENERAL_APPROACH",
    "SKILL_CONTROLLABLE",
    "LIKELY_ANCHOR",
    "SCOPE_BOUNDARY",
    "DO_NOT_GENERALIZE_TO",
    "RECOMMENDED_SKILL_LOCATION",
    "CONFIDENCE",
    "HARMFUL_EDIT_TO_AVOID",
    "USEFUL_REMEDY_TO_PRESERVE",
    "RETRY_GUIDANCE",
    "WORKFLOW_NODE_HINT",
    "PATCH_SECTION_HINT",
    "PATCH_EDIT_HINT",
    "PRIMARY_FILE_HINT",
    "SECONDARY_FILES_HINT",
    "RELATED_VERIFIER_HINT",
}

WORKFLOW_HINT_FIELDS = {
    "WORKFLOW_NODE_HINT",
    "PATCH_SECTION_HINT",
    "PATCH_EDIT_HINT",
    "PRIMARY_FILE_HINT",
    "SECONDARY_FILES_HINT",
    "RELATED_VERIFIER_HINT",
}

EMPTY_HINT_VALUES = {
    "",
    "-",
    "none",
    "(none)",
    "n/a",
    "na",
    "unknown",
    "(unknown)",
    "not applicable",
}

KNOWN_WORKFLOW_NODES = {
    "diagnose",
    "retrieve",
    "extract",
    "patch",
    "verify",
    "fallback",
    "package_health",
    "meta_skill",
}

KNOWN_PATCH_EDIT_HINTS = {
    "edit_existing_l2",
    "edit_existing_l3",
    "add_new_l3",
    "split_l3",
    "add_verifier_gate",
    "add_fallback",
    "tighten_scope",
    "no_target_facing_patch",
}

KNOWN_PATCH_SECTIONS = {
    "trigger",
    "decision",
    "decision rule",
    "procedure",
    "runnable pattern",
    "checklist",
    "verification",
    "fallback",
    "fallback on mismatch",
    "scope boundary",
    "do not generalize",
}


def parse_diagnosis_fields(diagnosis_text: str) -> dict[str, str]:
    """Parse the diagnoser's KEY: value lines into a compact JSON map."""
    fields: dict[str, str] = {}
    current_key = ""
    for raw_line in str(diagnosis_text or "").splitlines():
        line = raw_line.rstrip()
        match = re.match(r"^([A-Z][A-Z0-9_]{2,})\s*:\s*(.*)$", line)
        if match and match.group(1) in DIAGNOSIS_FIELD_NAMES:
            current_key = match.group(1).lower()
            fields[current_key] = match.group(2).strip()
            continue
        if current_key and line.startswith((" ", "\t")) and line.strip():
            fields[current_key] = (fields[current_key] + " " + line.strip()).strip()
    return fields


def _normalize_hint_value(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower() in EMPTY_HINT_VALUES:
        return ""
    return text


def _normalize_token_hint(value: Any) -> str:
    return _normalize_hint_value(value).strip().lower().replace(" ", "_")


def _split_hint_list(value: Any) -> list[str]:
    text = _normalize_hint_value(value)
    if not text:
        return []
    parts = re.split(r"[,;\n]+", text)
    return [_normalize_hint_value(part) for part in parts if _normalize_hint_value(part)]


def _is_empty_anchor(anchor: str) -> bool:
    return not anchor or anchor.lower() in {"none", "(none)", "unknown", "(unknown)", "no_anchor"}


def _normalize_skill_file_hint(value: Any) -> tuple[str, str]:
    """Return a safe target-facing skill package path and an optional warning."""
    text = _normalize_hint_value(value)
    if not text:
        return "", ""
    text = text.replace("\\", "/").strip()
    text = text.removeprefix("./")
    if text.startswith("/"):
        return "", "absolute_file_hint"
    parts = [part for part in text.split("/") if part]
    if not parts or any(part in {".", ".."} for part in parts):
        return "", "path_traversal_file_hint"
    normalized = "/".join(parts)
    if normalized == "xlsx/SKILL.md":
        return normalized, ""
    if re.fullmatch(r"xlsx/references/[A-Za-z0-9_.\-/]+\.md", normalized):
        if any(part.startswith(".") for part in parts):
            return "", "hidden_file_hint"
        return normalized, ""
    return "", "unsupported_skill_file_hint"


def _normalize_secondary_file_hints(value: Any) -> tuple[list[str], list[str]]:
    files: list[str] = []
    warnings: list[str] = []
    for item in _split_hint_list(value):
        normalized, warning = _normalize_skill_file_hint(item)
        if normalized and normalized not in files:
            files.append(normalized)
        if warning and "invalid_secondary_file_hint" not in warnings:
            warnings.append("invalid_secondary_file_hint")
    return files, warnings


def _reference_path_for_anchor(anchor: str) -> str:
    slug = _normalize_hint_value(anchor).strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", slug):
        return ""
    return f"xlsx/references/{slug}.md"


def _infer_workflow_hint_defaults(fields: dict[str, str], anchor: str) -> dict[str, str]:
    """Infer the smallest patcher-readable hint set from legacy diagnosis fields."""
    location = _normalize_hint_value(fields.get("recommended_skill_location")).lower()
    if "l2" in location:
        return {
            "workflow_node_hint": "patch",
            "patch_edit_hint": "edit_existing_l2",
            "patch_section_hint": "Decision Rule",
            "primary_file_hint": "xlsx/SKILL.md",
        }

    reference_path = _reference_path_for_anchor(anchor)
    if not reference_path:
        return {}
    return {
        "workflow_node_hint": "patch",
        "patch_edit_hint": "edit_existing_l3",
        "patch_section_hint": "Decision Rule",
        "primary_file_hint": reference_path,
    }


def _raw_workflow_fields(fields: dict[str, str]) -> dict[str, str]:
    raw: dict[str, str] = {}
    for name in sorted(WORKFLOW_HINT_FIELDS | {"LIKELY_ANCHOR", "SKILL_CONTROLLABLE", "SCOPE_BOUNDARY"}):
        value = fields.get(name.lower(), "")
        if _normalize_hint_value(value):
            raw[name] = value
    return raw


def build_workflow_hint_record(
    diagnosis: dict[str, Any],
    assessment: Optional[dict[str, Any]] = None,
    *,
    source: str = "diagnoser",
    diagnosis_type: Optional[str] = None,
) -> dict[str, Any]:
    """Normalize a diagnoser text block into a patcher-readable workflow hint.

    The record is intentionally additive: callers can ignore this sidecar and
    continue reading the legacy batch diagnosis markdown.
    """
    fields = parse_diagnosis_fields(str(diagnosis.get("diagnosis") or ""))
    warnings: list[str] = []
    ignore_reasons: list[str] = []

    workflow_node = _normalize_token_hint(fields.get("workflow_node_hint"))
    if workflow_node and workflow_node not in KNOWN_WORKFLOW_NODES:
        workflow_node = ""
        warnings.append("unknown_workflow_node_hint")

    patch_edit = _normalize_token_hint(fields.get("patch_edit_hint"))
    if patch_edit and patch_edit not in KNOWN_PATCH_EDIT_HINTS:
        patch_edit = ""
        warnings.append("unknown_patch_edit_hint")

    patch_section = _normalize_hint_value(fields.get("patch_section_hint"))
    if patch_section and patch_section.strip().lower() not in KNOWN_PATCH_SECTIONS:
        warnings.append("unknown_patch_section_hint")

    primary_file, primary_warning = _normalize_skill_file_hint(fields.get("primary_file_hint"))
    if primary_warning:
        warnings.append("invalid_primary_file_hint")
    secondary_files, secondary_warnings = _normalize_secondary_file_hints(
        fields.get("secondary_files_hint")
    )
    warnings.extend(w for w in secondary_warnings if w not in warnings)
    related_verifier = _normalize_hint_value(fields.get("related_verifier_hint"))

    skill_controllable = _normalize_hint_value(fields.get("skill_controllable"))
    anchor = _normalize_hint_value(fields.get("likely_anchor") or fields.get("general_pattern"))
    if skill_controllable.lower().startswith("no"):
        ignore_reasons.append("non_target_facing_diagnosis")
    if _is_empty_anchor(anchor):
        ignore_reasons.append("missing_anchor")
        anchor = ""
    if patch_edit == "no_target_facing_patch":
        ignore_reasons.append("no_target_facing_patch")

    has_explicit_workflow_hint = any(
        [
            workflow_node,
            patch_section,
            patch_edit,
            primary_file,
            secondary_files,
            related_verifier,
        ]
    )
    if not has_explicit_workflow_hint and not ignore_reasons:
        inferred = _infer_workflow_hint_defaults(fields, anchor)
        if inferred:
            workflow_node = workflow_node or inferred.get("workflow_node_hint", "")
            patch_edit = patch_edit or inferred.get("patch_edit_hint", "")
            patch_section = patch_section or inferred.get("patch_section_hint", "")
            primary_file = primary_file or inferred.get("primary_file_hint", "")
            warnings.append("workflow_hints_inferred")

    has_any_workflow_hint = any(
        [
            workflow_node,
            patch_section,
            patch_edit,
            primary_file,
            secondary_files,
            related_verifier,
        ]
    )
    if not has_any_workflow_hint and "missing_workflow_hints" not in warnings:
        warnings.append("missing_workflow_hints")

    if ignore_reasons:
        status = "ignored"
    elif warnings:
        status = "partial"
    else:
        status = "usable"

    acc = (assessment or {}).get("accuracy", {}) if assessment else {}
    accuracy_value = None
    if isinstance(acc, dict) and "accuracy" in acc:
        try:
            accuracy_value = float(acc.get("accuracy"))
        except (TypeError, ValueError):
            accuracy_value = None

    return {
        "schema_version": 1,
        "task_id": str(diagnosis.get("id") or (assessment or {}).get("id") or ""),
        "diagnosis_type": str(diagnosis_type or diagnosis.get("type") or ""),
        "source": source,
        "status": status,
        "target_facing": not ignore_reasons,
        "ignore_reasons": ignore_reasons,
        "warnings": warnings,
        "accuracy": accuracy_value,
        "pattern_id": _normalize_hint_value(fields.get("general_pattern")),
        "anchor": anchor,
        "skill_controllable": skill_controllable,
        "scope_boundary": _normalize_hint_value(fields.get("scope_boundary")),
        "recommended_skill_location": _normalize_hint_value(fields.get("recommended_skill_location")),
        "diagnosis_confidence": _normalize_hint_value(fields.get("confidence")),
        "workflow_node_hint": workflow_node,
        "patch_section_hint": patch_section,
        "patch_edit_hint": patch_edit,
        "related_verifier_hint": related_verifier,
        "primary_file_hint": primary_file,
        "secondary_files_hint": secondary_files,
        "raw_fields": _raw_workflow_fields(fields),
    }


def _workflow_hint_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    warning_counts: dict[str, int] = {}
    ignore_counts: dict[str, int] = {}
    anchors: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
        anchor = str(row.get("anchor") or "")
        if anchor:
            anchors[anchor] = anchors.get(anchor, 0) + 1
        for warning in row.get("warnings") or []:
            warning_counts[str(warning)] = warning_counts.get(str(warning), 0) + 1
        for reason in row.get("ignore_reasons") or []:
            ignore_counts[str(reason)] = ignore_counts.get(str(reason), 0) + 1
    return {
        "schema_version": 1,
        "records": len(rows),
        "status_counts": status_counts,
        "warning_counts": warning_counts,
        "ignore_counts": ignore_counts,
        "anchors": anchors,
    }


def write_workflow_hints_jsonl(
    diagnoses: list[dict],
    assessments: list[dict],
    output_path: Path,
) -> dict[str, Any]:
    """Write normalized workflow hints beside batch_diagnoses.md."""
    acc_by_id = {str(a.get("id")): a for a in assessments}
    rows = [
        build_workflow_hint_record(diag, acc_by_id.get(str(diag.get("id"))))
        for diag in diagnoses
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows)
        + ("\n" if rows else ""),
        encoding="utf-8",
    )
    summary = _workflow_hint_summary(rows)
    output_path.with_name("workflow_hints_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def _truncate_middle(text: str, max_chars: int) -> str:
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n...[compact fallback truncated]...\n" + text[-tail:]


def _read_limited(path: Path, max_chars: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(unavailable)"
    return _truncate_middle(text, max_chars)


def _compact_diagnosis_query(
    *,
    assessment: dict,
    diagnosis_type: str,
    merged_trace_path: Path,
    base_trace_path: Path | None = None,
    base_cell_comparison: str = "",
) -> str:
    """Build a short no-tool fallback query for models that fail on long traces."""
    task_workdir = Path(str(assessment.get("task_workdir", "")))
    solution_path = task_workdir / "solution.py"
    code_path = task_workdir / "code.py"
    script_excerpt = "(no generated script found)"
    if solution_path.exists():
        script_excerpt = _read_limited(solution_path, 2500)
    elif code_path.exists():
        script_excerpt = _read_limited(code_path, 2500)

    acc = assessment.get("accuracy", {}) or {}
    acc_line = (
        f"{acc.get('match_count', 0)}/{acc.get('total_count', 0)} "
        f"({float(acc.get('accuracy', 0.0)):.1%})"
    )
    cell_comp = _truncate_middle(str(assessment.get("cell_comparison", "")), 2500)
    trace_excerpt = _read_limited(merged_trace_path, 3500)
    base_section = ""
    if diagnosis_type == "contrastive":
        base_section = (
            "\n\n## Base Failure Evidence\n"
            f"{_truncate_middle(base_cell_comparison, 1800)}\n\n"
            "## Base Trace Excerpt\n"
            f"{_read_limited(base_trace_path, 2500) if base_trace_path else '(unavailable)'}"
        )

    return (
        "The normal diagnoser failed. Produce a compact diagnosis from this "
        "bounded evidence only.\n\n"
        f"## Diagnosis Type\n{diagnosis_type}\n\n"
        f"## Task\n{assessment['example']['instruction']}\n\n"
        f"## Accuracy\n{acc_line}\n\n"
        "## Cell Comparison Excerpt\n"
        f"{cell_comp}\n\n"
        "## Generated Script Excerpt\n"
        f"{script_excerpt}\n\n"
        "## Execution Trace Excerpt\n"
        f"{trace_excerpt}"
        f"{base_section}\n\n"
        "If total_count is 0, output missing, or evidence is mostly provider/API "
        "failure, mark SKILL_CONTROLLABLE: no. Otherwise infer the most likely "
        "general pattern with low/medium confidence."
    )


def _heuristic_compact_diagnosis(
    *,
    assessment: dict,
    diagnosis_type: str,
    primary_error: str,
) -> str:
    """Last-resort bounded diagnosis when both diagnoser agents fail.

    This intentionally uses only non-gold metadata, task wording, artifact
    status, and aggregate accuracy. It gives later optimizer stages a stable
    low/medium-confidence signal without copying hidden expected values.
    """
    acc = assessment.get("accuracy", {}) or {}
    total = int(acc.get("total_count") or 0)
    match = int(acc.get("match_count") or 0)
    accuracy = float(acc.get("accuracy") or 0.0)
    task_text = str((assessment.get("example") or {}).get("instruction") or "")
    workdir = Path(str(assessment.get("task_workdir") or ""))
    reason_text = " ".join(
        str(x or "")
        for x in [
            primary_error,
            assessment.get("fail_reason"),
            assessment.get("error"),
            assessment.get("status"),
        ]
    ).lower()

    output_exists = (workdir / "output.xlsx").exists() if workdir else False
    script_exists = any((workdir / name).exists() for name in ("solution.py", "code.py"))
    infra_markers = (
        "timeout",
        "provider",
        "api",
        "empty response",
        "not enough choices",
        "network",
        "missing output",
        "output_not_found",
        "no test cases",
    )
    if (
        total <= 0
        or not output_exists
        or not script_exists
        or any(marker in reason_text for marker in infra_markers)
        or not assessment.get("skill_controllable_failure", True)
    ):
        return (
            "DIAGNOSIS:\n"
            "LABEL: Execution artifact failure\n"
            "GENERAL_PATTERN: optimizer-or-execution-artifact-failure\n"
            "WRONG_APPROACH: The compact evidence is dominated by missing or incomplete execution artifacts.\n"
            "OBSERVABLE_EVIDENCE: The run did not provide enough valid output evidence for a target-facing skill diagnosis.\n"
            "MISSING_REASONING_STEP: None established from bounded evidence.\n"
            "CORRECT_GENERAL_APPROACH: Do not edit the target-facing skill from provider, timeout, or artifact-only evidence.\n"
            "SKILL_CONTROLLABLE: no\n"
            "LIKELY_ANCHOR: none\n"
            "SCOPE_BOUNDARY: Optimizer, provider, timeout, or missing-output failures.\n"
            "DO_NOT_GENERALIZE_TO: Evaluated spreadsheet outputs with meaningful semantic mismatches.\n"
            "RECOMMENDED_SKILL_LOCATION: meta_only\n"
            "CONFIDENCE: low\n"
        )

    text_lower = task_text.lower()
    if has_explicit_live_formula_signal(text_lower):
        label = "Live formula delivery"
        pattern = "live-formula-delivery"
        anchor = "formula-vs-direct-assignment"
        location = "L3_reference"
        approach = "Write robust workbook formulas with stable references and verify the saved formula text and target range shape."
        scope = "Spreadsheet tasks that explicitly require formulas, drag/fill behavior, or editable workbook references."
        avoid = "Final-value tasks where the grader expects computed literals rather than live formulas."
    elif any(term in text_lower for term in ("formula", "formulas", "calculate", "computed", "computed value")):
        label = "Formula output boundary"
        pattern = "formula-vs-literal-output"
        anchor = "formula-vs-literal-output"
        location = "L3_reference"
        approach = "Decide whether the grader needs live formulas or saved literal values, then verify target cells after saving."
        scope = "Spreadsheet tasks where computed final cells may be confused with formula-delivery requirements."
        avoid = "Tasks that explicitly require editable formulas to remain in the output workbook."
    elif any(term in text_lower for term in ("count", "sum", "average", "group", "aggregate", "subtotal", "total")):
        label = "Aggregation scope mismatch"
        pattern = "aggregation-scope-verification"
        anchor = "aggregation-order-preservation"
        location = "L3_pitfall"
        approach = "Bind the grouping scope from workbook evidence, compute over that exact scope, and verify target-cell coverage."
        scope = "Counting, summing, or grouping tasks where row scope or category binding is ambiguous."
        avoid = "Pure formatting, copying, or structural-edit tasks without aggregation logic."
    elif accuracy >= 0.8 and match < total:
        label = "Target boundary mismatch"
        pattern = "target-range-hygiene"
        anchor = "target-range-hygiene"
        location = "L3_pitfall"
        approach = "Identify the complete target range, preserve non-target cells, and verify all boundary rows or columns after saving."
        scope = "Near-complete outputs with residual boundary, header, blank, or off-by-one mismatches."
        avoid = "Broad algorithm failures where most target cells are incorrect."
    else:
        label = "Workbook semantic mismatch"
        pattern = "workbook-grounded-discovery"
        anchor = "workbook-grounded-discovery"
        location = "L3_pitfall"
        approach = "Inspect workbook layout and headers before coding, bind source and target semantics, then verify the saved target cells."
        scope = "Spreadsheet tasks where prompt wording alone is insufficient to bind the correct workbook structure."
        avoid = "Provider, timeout, or missing-output failures."

    confidence = "medium" if accuracy >= 0.5 or total > 0 else "low"
    return (
        "DIAGNOSIS:\n"
        f"LABEL: {label}\n"
        f"GENERAL_PATTERN: {pattern}\n"
        "WRONG_APPROACH: The normal diagnosis agent failed, but aggregate evidence indicates a semantic spreadsheet mismatch.\n"
        f"OBSERVABLE_EVIDENCE: The evaluated workbook matched {match} of {total} checked cells; exact answer values are intentionally omitted.\n"
        "MISSING_REASONING_STEP: Bounded fallback infers missing workbook binding or verification from the residual mismatch.\n"
        f"CORRECT_GENERAL_APPROACH: {approach}\n"
        "SKILL_CONTROLLABLE: yes\n"
        f"LIKELY_ANCHOR: {anchor}\n"
        f"SCOPE_BOUNDARY: {scope}\n"
        f"DO_NOT_GENERALIZE_TO: {avoid}\n"
        f"RECOMMENDED_SKILL_LOCATION: {location}\n"
        f"CONFIDENCE: {confidence}\n"
        f"\nThis is a fallback {diagnosis_type} diagnosis produced after `{primary_error or 'diagnoser_error'}`. Treat it as weaker than a trace-grounded diagnosis.\n"
    )


async def _run_compact_diagnoser(
    *,
    assessment: dict,
    diagnosis_type: str,
    merged_trace_path: Path,
    base_trace_path: Path | None,
    base_cell_comparison: str,
    model: str,
    logger: TrajectoryLogger,
    cost_tracker: CostTracker,
) -> str:
    """Run a bounded no-tool fallback diagnosis and return text or empty."""
    compact_query = _compact_diagnosis_query(
        assessment=assessment,
        diagnosis_type=diagnosis_type,
        merged_trace_path=merged_trace_path,
        base_trace_path=base_trace_path,
        base_cell_comparison=base_cell_comparison,
    )
    agent = Agent(
        name=f"CompactDiagnoser-{assessment['id']}",
        instructions=COMPACT_DIAGNOSER_PROMPT,
        model=_resolve_model(model),
        model_settings=get_model_settings(model),
        tools=[],
    )
    compact_logger = TrajectoryLogger(logger.log_path.parent / "compact_diagnosis.jsonl")
    try:
        result = Runner.run_streamed(agent, compact_query, max_turns=8)
        await asyncio.wait_for(
            stream_with_logging(
                result,
                compact_logger,
                max_run_items=30,
                max_tool_calls=0,
            ),
            timeout=120,
        )
        output = _extract_diagnosis(result.final_output or "")
        if output:
            delta = cost_tracker.update(result)
            cost_tracker.print_step(f"COMPACT_DIAGNOSE {assessment['id']}", delta)
            compact_logger.flush()
            return "[COMPACT FALLBACK]\n" + output
    except Exception as exc:  # noqa: BLE001
        compact_logger.log_meta(
            "error",
            {
                "type": type(exc).__name__,
                "message": str(exc) or repr(exc),
            },
        )
    compact_logger.flush()
    return ""


def _heuristic_candidate_failure_diagnosis(context_text: str, primary_error: str = "") -> str:
    lower = context_text.lower()
    if "matched target ids: `[]`" in lower or "matched_task_ids': []" in lower:
        label = "Unverifiable candidate edit"
        pattern = "unverifiable-candidate-target"
        harmful = "The candidate changed package files without a matched target task proving the edit repaired its pattern."
        guidance = "Do not regenerate this candidate unless a target task is available; keep it as backlog/negative outcome evidence."
        location = "meta_only"
        confidence = "high"
    elif "regressed_task_ids" in lower or "regressed" in lower:
        label = "Overbroad candidate edit"
        pattern = "overbroad-candidate-regression"
        harmful = "The candidate edit appears broader than the target pattern and regressed non-target behavior."
        guidance = "Regenerate from the parent package with a narrower anchor-local L3 change and explicit preservation checks."
        location = "L3_reference"
        confidence = "medium"
    else:
        label = "Ineffective candidate edit"
        pattern = "ineffective-candidate-remedy"
        harmful = "The candidate did not improve the target pattern enough to justify adoption."
        guidance = "Regenerate from the parent package, preserve only target-supported remedy fragments, and avoid repeating the same edit shape."
        location = "L3_reference"
        confidence = "medium"
    error_note = f" after `{primary_error}`" if primary_error else ""
    return (
        "DIAGNOSIS:\n"
        f"LABEL: {label}\n"
        f"GENERAL_PATTERN: {pattern}\n"
        f"WRONG_APPROACH: {harmful}\n"
        "OBSERVABLE_EVIDENCE: Candidate-vs-parent optimizer evidence showed the candidate did not meet the retry acceptance target; exact task values are omitted.\n"
        "MISSING_REASONING_STEP: The candidate patcher did not sufficiently separate target-local remedy from broader package risk.\n"
        f"CORRECT_GENERAL_APPROACH: {guidance}\n"
        "SKILL_CONTROLLABLE: yes\n"
        "LIKELY_ANCHOR: (use candidate target anchor)\n"
        "SCOPE_BOUNDARY: Evolutionary candidate retries with score or target evidence against a parent package.\n"
        "DO_NOT_GENERALIZE_TO: Provider failures, no-op candidates, or candidates without matched target evidence.\n"
        f"RECOMMENDED_SKILL_LOCATION: {location}\n"
        f"CONFIDENCE: {confidence}\n"
        f"HARMFUL_EDIT_TO_AVOID: {harmful}\n"
        "USEFUL_REMEDY_TO_PRESERVE: Preserve only edits supported by target_eval improvement; otherwise preserve none.\n"
        f"RETRY_GUIDANCE: {guidance}\n"
        f"\nThis fallback candidate-failure diagnosis was produced{error_note}.\n"
    )


async def run_candidate_failure_diagnose(
    *,
    candidate_context_path: Path,
    skills_dir: Path,
    model: str,
    project_root: Path,
    cost_tracker: CostTracker,
    output_dir: Path,
    meta_skill_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Diagnose why an evolutionary candidate failed.

    This reuses the normal diagnoser agent/tooling. The diagnosis is
    optimizer-side evidence for a retry candidate; it does not patch skills.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    context_text = candidate_context_path.read_text(encoding="utf-8", errors="replace")
    if str(model).startswith("fake"):
        diagnosis_text = _heuristic_candidate_failure_diagnosis(context_text, "")
        fields = parse_diagnosis_fields(diagnosis_text)
        workflow_hint = build_workflow_hint_record(
            {"id": "candidate_failure", "type": "candidate_failure", "diagnosis": diagnosis_text},
            source="candidate_failure_diagnoser",
            diagnosis_type="candidate_failure",
        )
        _write_workspace(output_dir / "failed_candidate_diagnosis.md", diagnosis_text)
        payload = {
            "diagnosis_mode": "candidate_failure",
            "diagnosis": diagnosis_text,
            "fields": fields,
            "workflow_hint": workflow_hint,
            "context_path": str(candidate_context_path),
            "status": "fallback",
            "error": "",
            "elapsed": 0.0,
        }
        _write_workspace(output_dir / "failed_candidate_diagnosis.json", payload)
        return payload
    meta_context = format_meta_skill_context(meta_skill_path, stage="diagnoser")
    meta_section = f"\n\n## Optimizer Meta Skill Context\n{meta_context}" if meta_context else ""
    query = (
        "## Diagnosis Mode\ncandidate_failure\n\n"
        "## Candidate Failure Evidence\n"
        f"Read this evidence file first: {candidate_context_path}\n\n"
        f"{context_text[:12000]}\n"
        f"{meta_section}\n\n"
        f"## Skill Directory\n{skills_dir / 'xlsx'}\n"
    )
    logger = TrajectoryLogger(output_dir / "diagnosis.jsonl")
    read_file, _ = _build_file_tools(project_root)
    write_file = _build_diagnoser_write_tool(output_dir)
    shell_tool = _build_diagnoser_shell_tool(project_root)
    agent = Agent(
        name="CandidateFailureDiagnoser",
        instructions=CANDIDATE_FAILURE_DIAGNOSER_PROMPT,
        model=_resolve_model(model),
        model_settings=get_model_settings(model),
        tools=[read_file, write_file, shell_tool],
    )
    t0 = time.time()
    primary_error = ""
    try:
        result = Runner.run_streamed(agent, query, max_turns=24)
        await asyncio.wait_for(
            stream_with_logging(
                result,
                logger,
                max_run_items=45,
                max_tool_calls=24,
            ),
            timeout=240,
        )
        output = result.final_output or ""
        delta = cost_tracker.update(result)
        cost_tracker.print_step("CANDIDATE_FAILURE_DIAGNOSE", delta)
    except asyncio.TimeoutError:
        primary_error = "candidate_failure_diagnoser_timeout_after_240s"
        logger.log_meta("error", {"message": primary_error})
        output = _heuristic_candidate_failure_diagnosis(context_text, primary_error)
    except Exception as exc:  # noqa: BLE001
        primary_error = str(exc)
        logger.log_meta("error", {"message": primary_error})
        output = _heuristic_candidate_failure_diagnosis(context_text, primary_error)
    logger.flush()
    diagnosis_text = _extract_diagnosis(output)
    fields = parse_diagnosis_fields(diagnosis_text)
    workflow_hint = build_workflow_hint_record(
        {"id": "candidate_failure", "type": "candidate_failure", "diagnosis": diagnosis_text},
        source="candidate_failure_diagnoser",
        diagnosis_type="candidate_failure",
    )
    _write_workspace(output_dir / "failed_candidate_diagnosis.md", diagnosis_text)
    payload = {
        "diagnosis_mode": "candidate_failure",
        "diagnosis": diagnosis_text,
        "fields": fields,
        "workflow_hint": workflow_hint,
        "context_path": str(candidate_context_path),
        "status": "fallback" if primary_error else "success",
        "error": primary_error,
        "elapsed": round(time.time() - t0, 2),
    }
    _write_workspace(output_dir / "failed_candidate_diagnosis.json", payload)
    return payload


async def run_diagnose(
    assessment: dict,
    diagnosis_type: str,  # "failure" or "contrastive"
    iter_dir: Path,
    skills_dir: Path,
    base_trajectories_dir: Path,
    model: str,
    project_root: Path,
    semaphore: asyncio.Semaphore,
    cost_tracker: CostTracker,
    meta_skill_path: Optional[Path] = None,
) -> dict:
    """Run diagnosis for one seed."""
    async with semaphore:
        ex_id = assessment["id"]
        task_workdir = Path(assessment["task_workdir"])

        # Build merged trace from raw JSONL
        raw_trace = task_workdir / "exec_r0.jsonl"
        merged_trace = task_workdir / "trace.jsonl"
        if raw_trace.exists():
            save_merged_trace(raw_trace, merged_trace)

        # Select prompt and build query
        base_trace: Path | None = None
        base_cell_comp = ""
        if diagnosis_type == "failure":
            system_prompt = FAILURE_DIAGNOSER_PROMPT
            query = _build_failure_diagnosis_query(
                assessment, merged_trace, skills_dir / "xlsx", meta_skill_path,
            )
        else:
            # Contrastive: need base trajectory and base cell comparison
            base_trace = base_trajectories_dir / str(ex_id) / "trace.jsonl"
            base_assessment_path = base_trajectories_dir / str(ex_id) / "assessment.json"
            base_cell_comp_path = base_trajectories_dir / str(ex_id) / "cell_comparison.txt"

            base_cell_comp = "(base cell comparison not available)"
            if base_cell_comp_path.exists():
                base_cell_comp = base_cell_comp_path.read_text(encoding="utf-8")

            system_prompt = CONTRASTIVE_DIAGNOSER_PROMPT
            query = _build_contrastive_diagnosis_query(
                assessment, merged_trace, base_trace,
                base_cell_comp, skills_dir / "xlsx", meta_skill_path,
            )

        # Run
        diag_dir = iter_dir / f"diagnose_{ex_id}"
        diag_dir.mkdir(parents=True, exist_ok=True)
        logger = TrajectoryLogger(diag_dir / "diagnosis.jsonl")

        # Build diagnoser agent after diag_dir exists so write_file can be
        # scoped to this artifact directory.
        read_file, _ = _build_file_tools(project_root)
        write_file = _build_diagnoser_write_tool(diag_dir)
        shell_tool = _build_diagnoser_shell_tool(project_root)
        agent = Agent(
            name=f"Diagnoser-{ex_id}",
            instructions=system_prompt,
            model=_resolve_model(model),
            model_settings=get_model_settings(model),
            tools=[read_file, write_file, shell_tool],
        )

        print(f"  [diagnose] {diagnosis_type} for {ex_id}")
        t0 = time.time()
        primary_error = ""
        try:
            result = Runner.run_streamed(agent, query, max_turns=40)
            await asyncio.wait_for(
                stream_with_logging(
                    result,
                    logger,
                    max_run_items=60,
                    max_tool_calls=40,
                ),
                timeout=360,
            )
            output = result.final_output or ""
            delta = cost_tracker.update(result)
            cost_tracker.print_step(f"DIAGNOSE {ex_id}", delta)
        except asyncio.TimeoutError:
            error_msg = "diagnoser_timeout_after_360s"
            print(f"  [diagnose] {ex_id} error: {error_msg}")
            logger.log_meta("error", {"message": error_msg})
            primary_error = error_msg
            output = f"[DIAGNOSIS ERROR] {error_msg}"
        except Exception as e:
            print(f"  [diagnose] {ex_id} error: {e}")
            logger.log_meta("error", {"message": str(e)})
            primary_error = str(e)
            output = f"[DIAGNOSIS ERROR] {e}"

        if primary_error:
            compact_output = await _run_compact_diagnoser(
                assessment=assessment,
                diagnosis_type=diagnosis_type,
                merged_trace_path=merged_trace,
                base_trace_path=base_trace,
                base_cell_comparison=base_cell_comp,
                model=model,
                logger=logger,
                cost_tracker=cost_tracker,
            )
            if compact_output:
                output = compact_output
            else:
                output = "[COMPACT HEURISTIC FALLBACK]\n" + _heuristic_compact_diagnosis(
                    assessment=assessment,
                    diagnosis_type=diagnosis_type,
                    primary_error=primary_error,
                )

        logger.flush()

        # Extract and save diagnosis text
        diagnosis_text = _extract_diagnosis(output)
        fields = parse_diagnosis_fields(diagnosis_text)
        workflow_hint = build_workflow_hint_record(
            {"id": ex_id, "type": diagnosis_type, "diagnosis": diagnosis_text},
            assessment,
        )
        _write_workspace(diag_dir / "diagnosis.txt", diagnosis_text)
        _write_workspace(diag_dir / "diagnosis_fields.json", fields)
        _write_workspace(diag_dir / "workflow_hint.json", workflow_hint)

        return {
            "id": ex_id,
            "type": diagnosis_type,
            "diagnosis": diagnosis_text,
            "fields": fields,
            "workflow_hint": workflow_hint,
            "elapsed": round(time.time() - t0, 2),
        }


# ═══════════════════════════════════════════════════════════════════════════
# ASSEMBLE — collect all diagnoses into one file
# ═══════════════════════════════════════════════════════════════════════════

def assemble_diagnoses(
    diagnoses: list[dict],
    assessments: list[dict],
    output_path: Path,
) -> Path:
    """Write all diagnoses into a single batch_diagnoses.md file."""
    acc_by_id = {a["id"]: a for a in assessments}
    lines = [f"# Batch Diagnoses\n"]

    for diag in diagnoses:
        ex_id = diag["id"]
        dtype = diag["type"]
        assessment = acc_by_id.get(ex_id, {})
        acc = assessment.get("accuracy", {})

        if dtype == "failure":
            acc_str = f"{acc.get('accuracy', 0):.1%}" if acc else "N/A"
            header = f"## Task {ex_id} (failed, accuracy: {acc_str})"
        else:
            header = f"## Task {ex_id} (previously failed, now succeeds)"

        lines.append(f"\n{header}\n")
        lines.append(diag["diagnosis"])
        lines.append("")

        # Include evidence paths
        task_workdir = assessment.get("task_workdir", "")
        lines.append(f"Evidence:")
        lines.append(f"  - trace: {task_workdir}/trace.jsonl")
        if dtype == "contrastive":
            lines.append(f"  - base trace: (see base_trajectories/{ex_id}/trace.jsonl)")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    try:
        summary = write_workflow_hints_jsonl(
            diagnoses,
            assessments,
            output_path.with_name("workflow_hints.jsonl"),
        )
        print(
            "  [assemble] Wrote workflow hints "
            f"({summary.get('status_counts', {})}) to {output_path.with_name('workflow_hints.jsonl')}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [assemble] Warning: workflow hint sidecar failed: {exc}")
    print(f"  [assemble] Wrote {len(diagnoses)} diagnoses to {output_path}")
    return output_path

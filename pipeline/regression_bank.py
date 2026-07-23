"""Optimizer-side memory for heldout/final-test regressions.

The bank records tasks that previously passed on a heldout/final eval slice but
fail after a later skill update.  It is never target-facing skill content; it is
used as preservation evidence for patcher/meta-skill decisions.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _result_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or row.get("task_id") or "").strip()


def _hard(row: dict[str, Any]) -> float:
    try:
        return float(row.get("hard_score") if row.get("hard_score") is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0


def _soft(row: dict[str, Any]) -> float:
    for key in ("cell_accuracy", "soft_score"):
        if row.get(key) is not None:
            try:
                return float(row.get(key) or 0.0)
            except (TypeError, ValueError):
                return 0.0
    try:
        return float(((row.get("accuracy") or {}).get("accuracy")) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _infer_anchor(row: dict[str, Any]) -> str:
    text = " ".join(
        str(row.get(key) or "")
        for key in (
            "instruction",
            "instruction_type",
            "retry_reason",
            "status",
            "answer_position",
        )
    ).lower()
    if re.search(r"\bformula|data_only|recalc|calculation\b", text):
        return "formula-vs-literal-output"
    if re.search(r"\btarget|answer position|cell|range|writeback|bounded\b", text):
        return "target-range-hygiene"
    if re.search(r"\bheader|sheet|table|layout|discover|locate\b", text):
        return "workbook-grounded-discovery"
    if re.search(r"\baggregate|group|sum|count|rank|order|sort\b", text):
        return "aggregation-order-preservation"
    if re.search(r"\bopenpyxl|iter_rows|merged|worksheet|api\b", text):
        return "openpyxl-api-pitfalls"
    if re.search(r"\bblank|zero|empty|placeholder|missing\b", text):
        return "blank-zero-placeholder"
    if re.search(r"\bformat|style|font|fill|border|color\b", text):
        return "formatting-preservation"
    return "unknown"


def _load_results(summary_path: Path) -> dict[str, dict[str, Any]]:
    payload = _read_json(summary_path)
    rows = payload.get("results") or []
    if not isinstance(rows, list):
        return {}
    return {
        task_id: row
        for row in rows
        if isinstance(row, dict) and (task_id := _result_id(row))
    }


def _skill_package_root(path: Path | None) -> Path | None:
    if path is None:
        return None
    if (path / "SKILL.md").exists() or (path / "skill.yaml").exists():
        return path
    if (path / "xlsx" / "SKILL.md").exists() or (path / "xlsx" / "skill.yaml").exists():
        return path / "xlsx"
    return path if path.exists() else None


def _skill_text_files(skill_dir: Path | None) -> dict[str, Path]:
    root = _skill_package_root(skill_dir)
    if root is None:
        return {}
    files: dict[str, Path] = {}
    for name in ("skill.yaml", "SKILL.md"):
        path = root / name
        if path.exists():
            files[name] = path
    refs = root / "references"
    if refs.exists():
        for path in sorted(refs.glob("*.md")):
            files[str(path.relative_to(root))] = path
    return files


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _bounded_diff_excerpt(
    previous_skill_dir: Path | None,
    current_skill_dir: Path | None,
    *,
    max_chars: int = 1600,
) -> dict[str, Any]:
    previous_files = _skill_text_files(previous_skill_dir)
    current_files = _skill_text_files(current_skill_dir)
    if not previous_files and not current_files:
        return {}

    all_names = sorted(set(previous_files) | set(current_files))
    changed_files: list[str] = []
    chunks: list[str] = []
    remaining = max_chars
    for name in all_names:
        prev_path = previous_files.get(name)
        curr_path = current_files.get(name)
        prev_text = _read_text(prev_path) if prev_path else ""
        curr_text = _read_text(curr_path) if curr_path else ""
        if prev_text == curr_text:
            continue
        changed_files.append(name)
        if remaining <= 0:
            continue
        diff = "\n".join(
            difflib.unified_diff(
                prev_text.splitlines(),
                curr_text.splitlines(),
                fromfile=f"previous/{name}",
                tofile=f"current/{name}",
                lineterm="",
                n=2,
            )
        )
        if len(diff) > remaining:
            diff = diff[: max(0, remaining - 20)].rstrip() + "\n...[truncated]"
        chunks.append(diff)
        remaining -= len(diff) + 2

    if not changed_files:
        return {"changed_files": [], "diff_excerpt": ""}
    return {
        "previous_skill_dir": str(_skill_package_root(previous_skill_dir) or previous_skill_dir or ""),
        "current_skill_dir": str(_skill_package_root(current_skill_dir) or current_skill_dir or ""),
        "changed_files": changed_files,
        "diff_excerpt": "\n\n".join(chunks).strip(),
    }


def build_regression_records(
    *,
    previous_eval_summary_path: Path,
    current_eval_summary_path: Path,
    source: str = "",
    previous_skill_dir: Path | None = None,
    current_skill_dir: Path | None = None,
    skill_diff_max_chars: int = 1600,
) -> list[dict[str, Any]]:
    """Return pass-to-fail regression records for two eval summaries."""
    previous = _load_results(previous_eval_summary_path)
    current = _load_results(current_eval_summary_path)
    skill_diff = _bounded_diff_excerpt(
        previous_skill_dir,
        current_skill_dir,
        max_chars=skill_diff_max_chars,
    )
    records: list[dict[str, Any]] = []
    for task_id, prev in sorted(previous.items()):
        curr = current.get(task_id)
        if not curr:
            continue
        prev_hard = _hard(prev)
        curr_hard = _hard(curr)
        if prev_hard < 1.0 or curr_hard >= 1.0:
            continue
        records.append(
            {
                "event": "heldout_regression",
                "task_id": task_id,
                "anchor": _infer_anchor(curr),
                "source": source,
                "previous_eval_summary": str(previous_eval_summary_path),
                "current_eval_summary": str(current_eval_summary_path),
                "prev_hard": prev_hard,
                "curr_hard": curr_hard,
                "prev_soft": round(_soft(prev), 6),
                "curr_soft": round(_soft(curr), 6),
                "soft_delta": round(_soft(curr) - _soft(prev), 6),
                "instruction_type": str(curr.get("instruction_type") or ""),
                "status": str(curr.get("status") or ""),
                "retry_reason": str(curr.get("retry_reason") or ""),
                "skill_diff": skill_diff,
            }
        )
    return records


def append_regression_records(path: Path, records: list[dict[str, Any]]) -> int:
    if not records:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_keys: set[tuple[str, str, str]] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            existing_keys.add(
                (
                    str(row.get("task_id") or ""),
                    str(row.get("current_eval_summary") or ""),
                    str(row.get("source") or ""),
                )
            )
    added = 0
    with path.open("a", encoding="utf-8") as f:
        for row in records:
            key = (
                str(row.get("task_id") or ""),
                str(row.get("current_eval_summary") or ""),
                str(row.get("source") or ""),
            )
            if key in existing_keys:
                continue
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            existing_keys.add(key)
            added += 1
    return added


def write_regression_bank_context(
    jsonl_path: Path,
    output_path: Path,
    *,
    max_rows: int = 80,
) -> Path:
    rows: list[dict[str, Any]] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    if max_rows and len(rows) > max_rows:
        rows = rows[-max_rows:]

    by_anchor: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_anchor.setdefault(str(row.get("anchor") or "unknown"), []).append(row)

    lines = [
        "# Final/Heldout Regression Bank",
        "",
        f"Source: {jsonl_path}",
        f"Rows summarized: {len(rows)}",
        "",
        "This is optimizer-side preservation memory. It records heldout/final tasks that passed under an earlier skill and failed under a later skill. Use it to avoid repeating anchor edits that caused regressions; do not copy task ids or eval anecdotes into target-facing SKILL.md.",
        "",
        "## By Anchor",
    ]
    if not by_anchor:
        lines.append("- No heldout/final regressions recorded yet.")
    for anchor, anchor_rows in sorted(by_anchor.items()):
        avg_delta = sum(float(row.get("soft_delta") or 0.0) for row in anchor_rows) / max(1, len(anchor_rows))
        lines.append(
            f"- `{anchor}` regressions={len(anchor_rows)} avg_soft_delta={avg_delta:.4f}"
        )

    lines.extend(["", "## Recent Regressions"])
    for row in rows[-30:]:
        skill_diff = row.get("skill_diff") if isinstance(row.get("skill_diff"), dict) else {}
        changed = ", ".join(skill_diff.get("changed_files") or []) if skill_diff else ""
        lines.append(
            "- task={task_id} anchor={anchor} prev={prev_hard}/{prev_soft} "
            "curr={curr_hard}/{curr_soft} source={source}{changed}".format(
                task_id=row.get("task_id"),
                anchor=row.get("anchor"),
                prev_hard=row.get("prev_hard"),
                prev_soft=row.get("prev_soft"),
                curr_hard=row.get("curr_hard"),
                curr_soft=row.get("curr_soft"),
                source=row.get("source") or "",
                changed=f" changed_files={changed}" if changed else "",
            )
        )
        excerpt = str(skill_diff.get("diff_excerpt") or "").strip() if skill_diff else ""
        if excerpt:
            excerpt = excerpt[:1200].rstrip()
            lines.extend(
                [
                    "",
                    "```diff",
                    excerpt,
                    "```",
                    "",
                ]
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/update a heldout regression bank from two eval summaries.")
    parser.add_argument("--previous-eval-summary", required=True)
    parser.add_argument("--current-eval-summary", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-md")
    parser.add_argument("--source", default="")
    parser.add_argument("--previous-skill-dir")
    parser.add_argument("--current-skill-dir")
    parser.add_argument("--skill-diff-max-chars", type=int, default=1600)
    args = parser.parse_args()
    output_jsonl = Path(args.output_jsonl)
    records = build_regression_records(
        previous_eval_summary_path=Path(args.previous_eval_summary),
        current_eval_summary_path=Path(args.current_eval_summary),
        source=args.source,
        previous_skill_dir=Path(args.previous_skill_dir) if args.previous_skill_dir else None,
        current_skill_dir=Path(args.current_skill_dir) if args.current_skill_dir else None,
        skill_diff_max_chars=args.skill_diff_max_chars,
    )
    added = append_regression_records(output_jsonl, records)
    report = {
        "records": len(records),
        "added": added,
        "output_jsonl": str(output_jsonl),
    }
    if args.output_md:
        context_path = write_regression_bank_context(output_jsonl, Path(args.output_md))
        report["output_md"] = str(context_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

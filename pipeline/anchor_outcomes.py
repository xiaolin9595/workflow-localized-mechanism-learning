"""Anchor-level patch outcome memory.

SkillGrad's momentum tells the patcher what pattern recurred and where it
belongs.  Anchor outcome memory adds the missing evaluator-facing history:
what changed at that anchor, whether the package stayed healthy, and how the
next observed rollout behaved.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


OVERLAY_PATTERN_RE = re.compile(r"^-\s*pattern:\s*(.+?)\s*$", re.MULTILINE)
OVERLAY_ANCHOR_RE = re.compile(r"^-\s*anchor:\s*(.+?)\s*$", re.MULTILINE)
DIAG_LABEL_RE = re.compile(r"^LABEL:\s*(.+?)\s*$", re.MULTILINE)


def _read_text(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def skill_file_fingerprints(skill_dir: Path) -> dict[str, str]:
    files = [skill_dir / "SKILL.md"]
    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        files.extend(sorted(refs_dir.glob("*.md")))
    result: dict[str, str] = {}
    for path in files:
        if path.exists():
            result[str(path.relative_to(skill_dir))] = _file_hash(path)
    return result


def changed_skill_files(before: dict[str, str], after: dict[str, str]) -> list[str]:
    keys = sorted(set(before) | set(after))
    return [key for key in keys if before.get(key) != after.get(key)]


def _extract_overlay_pairs(overlay_path: Path | None) -> list[dict[str, str]]:
    text = _read_text(overlay_path)
    if not text:
        return []
    blocks = re.split(r"(?=^###\s+)", text, flags=re.MULTILINE)
    rows: list[dict[str, str]] = []
    for block in blocks:
        if not block.strip().startswith("###"):
            continue
        pattern_match = OVERLAY_PATTERN_RE.search(block)
        anchor_match = OVERLAY_ANCHOR_RE.search(block)
        if not pattern_match:
            continue
        pattern = pattern_match.group(1).strip()
        if pattern in {"no-actionable-signal", "new"}:
            continue
        rows.append(
            {
                "pattern_id": pattern,
                "anchor": anchor_match.group(1).strip() if anchor_match else "(none)",
            }
        )
    return rows


def _fallback_pairs_from_diagnoses(diagnoses_path: Path | None) -> list[dict[str, str]]:
    text = _read_text(diagnoses_path)
    labels = []
    for match in DIAG_LABEL_RE.finditer(text):
        label = match.group(1).strip()
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        if slug:
            labels.append({"pattern_id": slug, "anchor": "(none yet)"})
    return labels


def unique_pattern_anchor_pairs(
    overlay_path: Path | None,
    diagnoses_path: Path | None = None,
) -> list[dict[str, str]]:
    rows = _extract_overlay_pairs(overlay_path) or _fallback_pairs_from_diagnoses(diagnoses_path)
    seen = set()
    unique: list[dict[str, str]] = []
    for row in rows:
        key = (row["pattern_id"], row["anchor"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    if not unique:
        unique.append({"pattern_id": "batch-patch", "anchor": "(unknown)"})
    return unique


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return len(rows)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def build_patch_outcome_records(
    *,
    iteration: int,
    overlay_path: Path | None,
    diagnoses_path: Path | None,
    changed_files: list[str],
    pre_correct: int,
    batch_size: int,
    pre_soft_accuracy: float,
    health_before: dict[str, Any],
    health_after: dict[str, Any],
    patch_output: str,
    patch_reverted: bool = False,
    attempted_files: list[str] | None = None,
    rejected_health: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    pairs = unique_pattern_anchor_pairs(overlay_path, diagnoses_path)
    attempted = list(attempted_files or changed_files or [])
    effective_files = [] if patch_reverted else list(changed_files or [])
    patch_summary = _compact_patch_summary(
        patch_output,
        effective_files,
        attempted_files=attempted,
    )
    rows: list[dict[str, Any]] = []
    if patch_reverted:
        event = "patch_reverted"
    else:
        event = "patch_applied" if effective_files else "no_skill_edit"
    rejected_issues = []
    if rejected_health:
        for item in rejected_health.get("issues", [])[:8]:
            rejected_issues.append(
                {
                    "type": item.get("type", ""),
                    "path": item.get("path", ""),
                    "detail": item.get("detail", ""),
                }
            )
    for pair in pairs:
        rows.append(
            {
                "iteration": iteration,
                "event": event,
                "pattern_id": pair["pattern_id"],
                "anchor": pair["anchor"],
                "files_changed": effective_files,
                "attempted_files": attempted,
                "patch_reverted": patch_reverted,
                "batch_pre_correct": pre_correct,
                "batch_size": batch_size,
                "batch_pre_hard": round(pre_correct / batch_size, 4) if batch_size else 0.0,
                "batch_pre_soft_accuracy": round(float(pre_soft_accuracy or 0.0), 4),
                "health_before_fatal": health_before.get("fatal_count", 0),
                "health_after_fatal": health_after.get("fatal_count", 0),
                "health_rejected_fatal": (rejected_health or {}).get("fatal_count", 0),
                "health_before_warning": health_before.get("warning_count", 0),
                "health_after_warning": health_after.get("warning_count", 0),
                "rejected_health_issues": rejected_issues,
                "patch_summary": patch_summary,
            }
        )
    return rows


def build_next_batch_feedback_records(
    *,
    iteration: int,
    previous_iteration: int,
    pre_correct: int,
    batch_size: int,
    pre_soft_accuracy: float,
) -> list[dict[str, Any]]:
    return [
        {
            "iteration": iteration,
            "event": "next_batch_feedback",
            "previous_iteration": previous_iteration,
            "batch_pre_correct": pre_correct,
            "batch_size": batch_size,
            "batch_pre_hard": round(pre_correct / batch_size, 4) if batch_size else 0.0,
            "batch_pre_soft_accuracy": round(float(pre_soft_accuracy or 0.0), 4),
        }
    ]


def _record_float(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None:
        return None
    try:
        return round(float(value), 6)
    except Exception:
        return None


def _compact_health_issues(package_health: dict[str, Any] | None) -> list[dict[str, str]]:
    package_health = package_health or {}
    issues = package_health.get("issues")
    if issues is None and package_health.get("path"):
        try:
            payload = json.loads(Path(str(package_health.get("path"))).read_text(encoding="utf-8"))
            issues = payload.get("issues") or []
        except Exception:
            issues = []
    compact: list[dict[str, str]] = []
    for item in list(issues or [])[:8]:
        compact.append(
            {
                "type": str(item.get("type") or ""),
                "path": str(item.get("path") or ""),
            }
        )
    return compact


def _count_items(record: dict[str, Any], key: str) -> int:
    value = record.get(key)
    return len(value) if isinstance(value, list) else 0


def _score_repair_row(
    *,
    iteration: int,
    candidate: dict[str, Any],
) -> dict[str, Any] | None:
    if not candidate.get("score_repair_attempted"):
        return None
    target = candidate.get("target") or {}
    repair = candidate.get("score_repair") or {}
    target_eval = repair.get("target_eval") or {}
    full_effect = repair.get("full_eval_effect") or {}
    external_decision = repair.get("external_knowledge_decision") or {}
    prior_outcome = repair.get("prior_remedy_outcome") or {}
    return {
        "iteration": iteration,
        "event": "failed_candidate_retry",
        "compatibility_event": "candidate_score_repair",
        "pattern_id": target.get("pattern_id") or "",
        "anchor": target.get("anchor") or "(none yet)",
        "candidate_index": int(candidate.get("index", 0) or 0),
        "retry_candidate_index": repair.get("retry_candidate_index"),
        "retry_source_candidate_index": repair.get("retry_source_candidate_index"),
        "retry_outcome": repair.get("retry_outcome") or "",
        "repair_status": repair.get("status") or "",
        "repair_applied": bool(candidate.get("score_repair_applied")),
        "parent_floor_met": bool(repair.get("parent_floor_met")),
        "files_changed": repair.get("changed_files") or [],
        "health_fatal": (repair.get("package_health") or {}).get("fatal_count", 0),
        "health_warning": (repair.get("package_health") or {}).get("warning_count", 0),
        "health_issue_types": _compact_health_issues(repair.get("package_health") or {}),
        "parent_hard": _record_float(repair, "parent_hard"),
        "parent_soft": _record_float(repair, "parent_soft"),
        "original_candidate_hard": _record_float(repair, "original_candidate_hard"),
        "original_candidate_soft": _record_float(repair, "original_candidate_soft"),
        "repair_hard": _record_float(repair, "hard"),
        "repair_soft": _record_float(repair, "soft"),
        "target_parent_hard": _record_float(target_eval, "parent_hard"),
        "target_parent_soft": _record_float(target_eval, "parent_soft"),
        "target_repair_hard": _record_float(target_eval, "hard"),
        "target_repair_soft": _record_float(target_eval, "soft"),
        "target_matched_count": _count_items(target_eval, "matched_task_ids"),
        "improved_count": _count_items(full_effect, "improved_task_ids"),
        "regressed_count": _count_items(full_effect, "regressed_task_ids"),
        "external_units_used": external_decision.get("external_units_used") or [],
        "external_units_ignored": external_decision.get("external_units_ignored") or [],
        "external_knowledge_effect": external_decision.get("external_knowledge_effect") or "",
        "external_decision_quality": external_decision.get("decision_quality") or "",
        "prior_remedy_outcome": prior_outcome,
        "outcome_role": prior_outcome.get("outcome_role") or "",
        "patcher_use_policy": prior_outcome.get("patcher_use_policy") or "",
        "negative_lesson": str(
            prior_outcome.get("do_not_repeat")
            or prior_outcome.get("attempted_remedy")
            or ""
        )[:600],
        "error": str(repair.get("error") or ""),
        "repair_summary": _compact_patch_summary(
            str(repair.get("patch_output") or ""),
            list(repair.get("changed_files") or []),
        ),
    }


def _survivor_merge_repair_rows(
    *,
    iteration: int,
    evolution_record: dict[str, Any],
) -> list[dict[str, Any]]:
    merge = evolution_record.get("merge") or {}
    repair = merge.get("underperforming_repair") or {}
    if not repair:
        return []
    survivors_by_index = {
        int(candidate.get("index", 0) or 0): candidate
        for candidate in evolution_record.get("survivors") or []
    }
    rows: list[dict[str, Any]] = []
    for index in merge.get("survivor_indices") or []:
        try:
            idx = int(index)
        except Exception:
            continue
        survivor = survivors_by_index.get(idx, {})
        target = survivor.get("target") or {}
        rows.append(
            {
                "iteration": iteration,
                "event": "survivor_merge_repair",
                "pattern_id": target.get("pattern_id") or f"survivor_{idx}",
                "anchor": target.get("anchor") or "(none yet)",
                "candidate_index": idx,
                "repair_status": repair.get("status") or "",
                "repair_accepted": bool(repair.get("accepted")),
                "files_changed": repair.get("changed_files") or [],
                "health_fatal": (repair.get("package_health") or {}).get("fatal_count", 0),
                "health_warning": (repair.get("package_health") or {}).get("warning_count", 0),
                "health_issue_types": _compact_health_issues(repair.get("package_health") or {}),
                "parent_hard": _record_float(repair, "parent_hard"),
                "parent_soft": _record_float(repair, "parent_soft"),
                "original_merge_hard": _record_float(repair, "original_merge_hard"),
                "original_merge_soft": _record_float(repair, "original_merge_soft"),
                "repair_hard": _record_float(repair, "hard"),
                "repair_soft": _record_float(repair, "soft"),
                "error": str(repair.get("error") or ""),
                "repair_summary": _compact_patch_summary(
                    str(repair.get("patch_output") or ""),
                    list(repair.get("changed_files") or []),
                ),
            }
        )
    return rows


def build_evolution_repair_outcome_records(
    *,
    iteration: int,
    evolution_record: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Create anchor-memory rows for score repair and survivor merge outcomes."""
    if not evolution_record:
        return []
    rows: list[dict[str, Any]] = []
    for candidate in evolution_record.get("candidates") or []:
        row = _score_repair_row(iteration=iteration, candidate=candidate)
        if row:
            rows.append(row)
    rows.extend(_survivor_merge_repair_rows(iteration=iteration, evolution_record=evolution_record))
    return rows


def _compact_patch_summary(
    patch_output: str,
    changed_files: list[str],
    *,
    attempted_files: list[str] | None = None,
) -> str:
    """Keep anchor outcome memory about edits, not agent self-narration."""
    text = " ".join(str(patch_output or "").split())
    files = ",".join(changed_files or []) or "(none)"
    attempted = ",".join(attempted_files or []) or "(none)"
    prefix = f"files changed: {files}"
    if attempted_files is not None and list(attempted_files or []) != list(changed_files or []):
        prefix += f"; attempted files: {attempted}"
    if not text:
        return prefix

    lowered = text.lower()
    noisy_markers = (
        "final read-back",
        "final readback",
        "now let me do the final",
        "structural quality targets",
        "let me write the updated",
    )
    if any(marker in lowered for marker in noisy_markers):
        return f"{prefix}; patcher output was final read-back/self-check text"

    audit_bits: list[str] = []
    for key in ("external_units_used", "external_units_ignored", "reason"):
        match = re.search(rf"{key}\s*[:=]\s*([^;]+)", text, flags=re.IGNORECASE)
        if match:
            audit_bits.append(f"{key}={match.group(1).strip()[:120]}")
    if audit_bits:
        return f"{prefix}; " + "; ".join(audit_bits)[:420]

    return f"{prefix}; patch={text[:360]}"


def refresh_anchor_outcome_context(memory_path: Path, output_path: Path, *, max_chars: int = 12000) -> str:
    rows = read_jsonl(memory_path)
    by_anchor: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        anchor = str(row.get("anchor") or f"iter_{row.get('previous_iteration', '?')}")
        by_anchor.setdefault(anchor, []).append(row)

    lines = ["# Anchor Outcome Memory", ""]
    if not rows:
        lines.append("(No anchor outcomes recorded yet.)")
    else:
        for anchor, anchor_rows in sorted(by_anchor.items()):
            lines.append(f"## {anchor}")
            for row in anchor_rows[-8:]:
                if row.get("event") in {"patch_applied", "no_skill_edit", "patch_reverted"}:
                    if row.get("event") == "patch_applied":
                        event_label = "patch"
                    else:
                        event_label = str(row.get("event"))
                    rejected_text = ""
                    if row.get("health_rejected_fatal", 0):
                        attempted = ",".join(row.get("attempted_files") or []) or "(none)"
                        issue_bits: list[str] = []
                        for item in (row.get("rejected_health_issues") or [])[:4]:
                            bit = str(item.get("type") or "")
                            if item.get("path"):
                                bit += f"@{item.get('path')}"
                            if item.get("detail"):
                                bit += f"({item.get('detail')})"
                            if bit:
                                issue_bits.append(bit)
                        label = "rejected_fatal"
                        if row.get("event") != "patch_reverted":
                            label = "kept_health_fatal"
                        rejected_text = f" attempted={attempted} {label}={row.get('health_rejected_fatal', 0)}"
                        if issue_bits:
                            rejected_text += f" reasons={'; '.join(issue_bits)}"
                    lines.append(
                        "- iter_{iteration} {event} pattern={pattern} files={files} "
                        "batch_hard={hard} health={before}->{after}{rejected} patch={summary}".format(
                            iteration=row.get("iteration"),
                            event=event_label,
                            pattern=row.get("pattern_id"),
                            files=",".join(row.get("files_changed") or []) or "(none)",
                            hard=row.get("batch_pre_hard"),
                            before=row.get("health_before_fatal"),
                            after=row.get("health_after_fatal"),
                            rejected=rejected_text,
                            summary=row.get("patch_summary", "")[:180],
                        )
                    )
                elif row.get("event") in {"candidate_score_repair", "failed_candidate_retry"}:
                    issue_bits = ",".join(
                        item.get("type", "")
                        for item in (row.get("health_issue_types") or [])[:4]
                        if item.get("type")
                    )
                    issue_text = f" health_issues={issue_bits}" if issue_bits else ""
                    lines.append(
                        "- iter_{iteration} {event} pattern={pattern} "
                        "compat={compat} candidate={candidate} retry={retry_candidate} outcome={retry_outcome} status={status} applied={applied} "
                        "parent_floor={floor} original={orig_hard}/{orig_soft} "
                        "repair={repair_hard}/{repair_soft} target={target_hard}/{target_soft} "
                        "matched={matched} changed={files}{issues} external={external} summary={summary}".format(
                            iteration=row.get("iteration"),
                            event=row.get("event"),
                            pattern=row.get("pattern_id"),
                            compat=row.get("compatibility_event") or "",
                            candidate=row.get("candidate_index"),
                            retry_candidate=row.get("retry_candidate_index"),
                            retry_outcome=row.get("retry_outcome") or "",
                            status=row.get("repair_status"),
                            applied=row.get("repair_applied"),
                            floor=row.get("parent_floor_met"),
                            orig_hard=row.get("original_candidate_hard"),
                            orig_soft=row.get("original_candidate_soft"),
                            repair_hard=row.get("repair_hard"),
                            repair_soft=row.get("repair_soft"),
                            target_hard=row.get("target_repair_hard"),
                            target_soft=row.get("target_repair_soft"),
                            matched=row.get("target_matched_count"),
                            files=",".join(row.get("files_changed") or []) or "(none)",
                            issues=issue_text,
                            external=row.get("external_knowledge_effect") or "",
                            summary=str(row.get("repair_summary") or "")[:180],
                        )
                    )
                elif row.get("event") == "survivor_merge_repair":
                    lines.append(
                        "- iter_{iteration} survivor_merge_repair pattern={pattern} "
                        "candidate={candidate} status={status} accepted={accepted} "
                        "merge={orig_hard}/{orig_soft} repair={repair_hard}/{repair_soft} "
                        "changed={files} summary={summary}".format(
                            iteration=row.get("iteration"),
                            pattern=row.get("pattern_id"),
                            candidate=row.get("candidate_index"),
                            status=row.get("repair_status"),
                            accepted=row.get("repair_accepted"),
                            orig_hard=row.get("original_merge_hard"),
                            orig_soft=row.get("original_merge_soft"),
                            repair_hard=row.get("repair_hard"),
                            repair_soft=row.get("repair_soft"),
                            files=",".join(row.get("files_changed") or []) or "(none)",
                            summary=str(row.get("repair_summary") or "")[:180],
                        )
                    )
    text = "\n".join(lines).rstrip() + "\n"
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return text

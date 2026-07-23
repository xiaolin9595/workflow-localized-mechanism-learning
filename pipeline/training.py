"""SkillGrad training loop.

One iteration:

    EXECUTE  →  CLASSIFY (failed vs contrastive successes)
             →  DIAGNOSE (per task, in parallel)
             →  MOMENTUM (cross-iteration pattern record + overlay)
             →  PATCH    (layer-aware in-place edit of the skill)

The optimization analogy:

    parameter         = the structured skill package S = (H, B, Q)
    loss evidence     = task outcomes + trajectory traces
    gradient          = per-task textual diagnoses
    momentum          = pattern memory M_t and overlay O_t
    parameter update  = layer-aware skill patch
"""

import argparse
import asyncio
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data.layout import (
    base_trajectories_dir_for,
    normalized_dir_for,
    run_dir_for,
    run_id_for,
    splits_dir_for,
)
from data.split import (
    build_fixed_update_training_set,
    build_training_set,
    create_split,
    identify_failures,
    load_split,
)
from external_skills.bootstrap import build_external_bootstrap
from external_skills.dynamic_extractor import (
    extract_units_for_target,
    load_combined_knowledge_index,
)
from external_skills.outcomes import (
    append_external_unit_outcomes,
    build_external_unit_outcome_records,
    parse_external_knowledge_decision,
    write_external_unit_outcome_context,
)
from external_skills.retriever import retrieve_external_knowledge
from pipeline.anchor_outcomes import (
    append_jsonl,
    build_evolution_repair_outcome_records,
    build_next_batch_feedback_records,
    build_patch_outcome_records,
    changed_skill_files,
    refresh_anchor_outcome_context,
    skill_file_fingerprints,
)
from pipeline.diagnoser import assemble_diagnoses, classify_batch, run_diagnose
from pipeline.evolutionary_search import run_evolutionary_search
from pipeline.execution import (
    _write_workspace,
    load_dataset,
    prepare_seed_data,
    run_execute,
    assess_seed,
)
from pipeline.meta_skill import (
    build_meta_skill_comparison_pairs,
    ensure_initial_meta_skill,
    ensure_initial_patcher_meta_skill,
    run_patcher_meta_skill_update,
    select_meta_skill_comparison_tasks,
    write_patcher_meta_update_context,
    write_meta_skill_comparison_artifacts,
)
from pipeline.momentum import run_momentum
from pipeline.package_health import (
    dedupe_l2_reference_pointers,
    has_fatal_health_issues,
    repair_l3_common_imports,
    write_package_health_report,
)
from pipeline.patcher import run_patch
from pipeline.provider_errors import provider_blocked_reason
from pipeline.regression_bank import write_regression_bank_context
from runners.cost_tracker import CostTracker
from runners.model_dispatch import get_client_for_model
from scripts.manifest_update import upsert as manifest_upsert


DEFAULT_META_SKILL_UPDATE_EVERY = 1


def _zero_token_cost(reason: str | None = None) -> dict[str, Any]:
    cost: dict[str, Any] = {
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "requests": 0,
        "cost": 0.0,
    }
    if reason:
        cost["reason"] = reason
    return cost


def _batch_provider_blocked_reason(assessments: list[dict[str, Any]]) -> str:
    """Return a provider-blocked reason when a whole batch failed outside skill control."""
    if not assessments:
        return ""
    blocked_reasons: list[str] = []
    for assessment in assessments:
        if assessment.get("is_correct"):
            return ""
        if assessment.get("skill_controllable_failure", True):
            return ""
        text = "\n".join(
            str(assessment.get(key) or "")
            for key in ("failure_reason", "executor_output", "cell_comparison")
        )
        reason = provider_blocked_reason(text)
        if not reason:
            return ""
        blocked_reasons.append(reason)
    if "provider_quota_exhausted" in blocked_reasons:
        return "provider_quota_exhausted"
    return blocked_reasons[0] if blocked_reasons else ""


# ═══════════════════════════════════════════════════════════════════════════
# Skill snapshot (orchestrator-private, kept for forensic inspection)
# ═══════════════════════════════════════════════════════════════════════════

def _snapshot_skill(skills_dir: Path, dest: Path):
    """Copy the skill folder to dest (per-iteration snapshot)."""
    skill_dir = skills_dir / "xlsx"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "xlsx").exists():
        shutil.rmtree(dest / "xlsx")
    shutil.copytree(skill_dir, dest / "xlsx")


def _copy_skill_package(src_root: Path, dest_root: Path) -> None:
    """Copy a skill root that contains xlsx/ into another skill root."""
    src_xlsx = src_root / "xlsx"
    dest_xlsx = dest_root / "xlsx"
    if not src_xlsx.exists():
        return
    dest_xlsx.parent.mkdir(parents=True, exist_ok=True)
    if dest_xlsx.exists():
        shutil.rmtree(dest_xlsx)
    shutil.copytree(src_xlsx, dest_xlsx)


def _score_tuple(hard: float | int | None, soft: float | int | None) -> tuple[float, float]:
    return (float(hard if hard is not None else -1.0), float(soft if soft is not None else -1.0))


def _load_best_skill_record(record_path: Path) -> dict:
    if not record_path.exists():
        return {}
    try:
        return json.loads(record_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - corrupted state should not block training
        return {}


def _maybe_update_best_skill(
    *,
    skills_dir: Path,
    best_root: Path,
    record_path: Path,
    current_record: dict,
    iteration: int,
    hard: float | int | None,
    soft: float | int | None,
    source: str,
    batch_ids: list[str],
    package_health_path: Path | None = None,
) -> tuple[dict, bool]:
    """Persist the highest-scoring skill separately from the live parent skill."""
    current_score = _score_tuple(hard, soft)
    best_score = _score_tuple(current_record.get("hard"), current_record.get("soft"))
    if current_score <= best_score:
        return current_record, False

    _copy_skill_package(skills_dir, best_root)
    next_record = {
        "iteration": iteration,
        "hard": current_score[0],
        "soft": current_score[1],
        "source": source,
        "batch": batch_ids,
        "skill_dir": str(best_root / "xlsx"),
        "package_health_path": str(package_health_path) if package_health_path else "",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_workspace(record_path, next_record)
    return next_record, True


def _save_final_skill_snapshot(
    *,
    skills_dir: Path,
    output_dir: Path,
    best_skill_record_path: Path,
    best_skill_record: dict,
) -> dict:
    """Persist the final-test skill as the last live/current skill package.

    `best_skill` remains a separate diagnostic record. Final test should reflect
    the final iteration's skill, even when an earlier best scored higher.
    """
    final_root = output_dir / "final_skill"
    final_dir = final_root / "xlsx"
    live_skill_xlsx = skills_dir / "xlsx"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    if live_skill_xlsx.exists():
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(live_skill_xlsx, final_dir)
        source = "live_skill"
    else:
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        source = "missing_live_skill"

    return {
        "path": str(final_dir),
        "source": source,
        "live_skill_dir": str(live_skill_xlsx),
        "best_record_path": str(best_skill_record_path),
        "best_record": best_skill_record,
    }


def _ensure_window_start_skill(
    *,
    train_dir: Path,
    skills_dir: Path,
    window_dir: Path,
    window_start_iteration: int,
    current_iteration: int,
) -> Path:
    """Ensure a stable skill snapshot for the start of a meta update window."""
    dest = window_dir / "window_start_skill"
    if (dest / "xlsx" / "SKILL.md").exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    source_snapshot = train_dir / f"snapshot_iter_{window_start_iteration}"
    if (source_snapshot / "xlsx" / "SKILL.md").exists():
        shutil.copytree(source_snapshot / "xlsx", dest / "xlsx")
        return dest
    if current_iteration == window_start_iteration:
        _snapshot_skill(skills_dir, dest)
        return dest
    # Best-effort resume fallback: use the current skill if the original
    # start snapshot predates this implementation and is unavailable.
    _snapshot_skill(skills_dir, dest)
    (window_dir / "window_start_snapshot_warning.txt").write_text(
        "Original window-start snapshot was unavailable during resume; "
        "current skill was used as fallback.\n",
        encoding="utf-8",
    )
    return dest


def _score_value(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _score_improves_parent(
    *,
    parent_hard: float,
    parent_soft: float,
    candidate_hard: float,
    candidate_soft: float,
) -> tuple[bool, float, float]:
    hard_delta = candidate_hard - parent_hard
    soft_delta = candidate_soft - parent_soft
    improved = (
        hard_delta > 1e-9
        or (abs(hard_delta) <= 1e-9 and soft_delta > 1e-9)
    )
    return improved, hard_delta, soft_delta


def _should_run_post_patch_batch_eval(
    *,
    use_evolutionary_search: bool,
    effective_changed_files: list[str],
    patch_reverted: bool,
    package_health_after: dict[str, Any] | None,
) -> bool:
    del package_health_after
    return (
        not use_evolutionary_search
        and bool(effective_changed_files)
        and not patch_reverted
    )


def _patcher_meta_skill_update_trigger(
    evolutionary_search_record: dict[str, Any] | None,
) -> tuple[bool, dict[str, Any]]:
    """Return whether this iteration produced a scored skill better than parent.

    Patcher meta skill should learn from proven editing events, not a fixed
    iteration cadence. Hard score is primary; soft score only breaks hard ties.
    """
    record = evolutionary_search_record or {}
    parent_hard = _score_value(record.get("parent_hard"))
    parent_soft = _score_value(record.get("parent_soft"))
    selected_hard = _score_value(record.get("selected_hard"))
    selected_soft = _score_value(record.get("selected_soft"))
    selected_source = str(record.get("selected_source") or "")
    trigger: dict[str, Any] = {
        "trigger": "selected_improves_parent",
        "selected_source": selected_source,
        "parent_hard": parent_hard,
        "parent_soft": parent_soft,
        "selected_hard": selected_hard,
        "selected_soft": selected_soft,
    }
    if (
        parent_hard is None
        or parent_soft is None
        or selected_hard is None
        or selected_soft is None
    ):
        trigger["reason"] = "missing_parent_or_selected_score"
        return False, trigger
    if selected_source.startswith("parent"):
        trigger["reason"] = "selected_skill_is_parent"
        return False, trigger
    improved, hard_delta, soft_delta = _score_improves_parent(
        parent_hard=parent_hard,
        parent_soft=parent_soft,
        candidate_hard=selected_hard,
        candidate_soft=selected_soft,
    )
    trigger["hard_delta"] = round(hard_delta, 6)
    trigger["soft_delta"] = round(soft_delta, 6)
    trigger["reason"] = "improved" if improved else "not_above_parent"
    return improved, trigger


def _patcher_meta_skill_update_trigger_from_patch_evidence(
    *,
    patch_result: str,
    changed_files: list[str],
    pre_correct: int,
    batch_size: int,
    pre_soft_accuracy: float,
    candidate_hard: float | None,
    candidate_soft: float | None,
    package_health_before: dict[str, Any],
    package_health_after: dict[str, Any],
    patch_reverted: bool,
    workflow_hit: dict[str, Any] | None,
) -> tuple[bool, dict[str, Any]]:
    """Allow no-ES runs to learn from accepted patch evidence.

    ES records parent/selected scores. No-ES mode uses the post-patch batch
    eval on the same task batch. Package-health fatal status remains diagnostic
    metadata here; the trigger is whether the live patch improved the parent
    score on that same batch.
    """
    before_fatal = int(package_health_before.get("fatal_count") or 0)
    after_fatal = int(package_health_after.get("fatal_count") or 0)
    parent_hard = (
        float(pre_correct) / float(batch_size)
        if int(batch_size or 0) > 0
        else None
    )
    parent_soft = _score_value(pre_soft_accuracy)
    candidate_hard_value = _score_value(candidate_hard)
    candidate_soft_value = _score_value(candidate_soft)
    workflow_hit = workflow_hit or {}
    trigger: dict[str, Any] = {
        "trigger": "accepted_patch_improves_parent_batch",
        "patch_result": patch_result,
        "changed_file_count": len(changed_files),
        "pre_correct": pre_correct,
        "batch_size": batch_size,
        "pre_soft_accuracy": round(float(pre_soft_accuracy or 0.0), 4),
        "parent_hard": parent_hard,
        "parent_soft": parent_soft,
        "candidate_hard": candidate_hard_value,
        "candidate_soft": candidate_soft_value,
        "package_health_before_fatal": before_fatal,
        "package_health_after_fatal": after_fatal,
        "patch_reverted": bool(patch_reverted),
        "hint_file_hit": workflow_hit.get("hint_file_hit", ""),
        "hint_section_hit": workflow_hit.get("hint_section_hit", ""),
        "edit_kind_hit": workflow_hit.get("edit_kind_hit", ""),
    }
    if patch_reverted:
        trigger["reason"] = "patch_reverted"
        return False, trigger
    if patch_result not in {"patched", "patched_after_health_repair", "patched_health_warning"}:
        trigger["reason"] = "patch_not_accepted"
        return False, trigger
    if not changed_files:
        trigger["reason"] = "no_changed_files"
        return False, trigger
    if (
        parent_hard is None
        or parent_soft is None
        or candidate_hard_value is None
        or candidate_soft_value is None
    ):
        trigger["reason"] = "missing_post_patch_batch_score"
        return False, trigger
    improved, hard_delta, soft_delta = _score_improves_parent(
        parent_hard=parent_hard,
        parent_soft=parent_soft,
        candidate_hard=candidate_hard_value,
        candidate_soft=candidate_soft_value,
    )
    trigger["hard_delta"] = round(hard_delta, 6)
    trigger["soft_delta"] = round(soft_delta, 6)
    trigger["reason"] = (
        "post_patch_batch_improved" if improved else "not_above_parent"
    )
    return improved, trigger


def _load_optional_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_optional_text(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _external_unit_count(selection: dict[str, Any] | None) -> int:
    if not isinstance(selection, dict):
        return 0
    unit_ids: set[str] = set()
    for match in selection.get("matched") or []:
        if not isinstance(match, dict):
            continue
        for unit_id in match.get("unit_ids") or []:
            if unit_id:
                unit_ids.add(str(unit_id))
        for unit in match.get("units") or []:
            if isinstance(unit, dict) and unit.get("unit_id"):
                unit_ids.add(str(unit.get("unit_id")))
        for guard in match.get("guard_knowledge") or []:
            if not isinstance(guard, dict):
                continue
            for unit_id in guard.get("unit_ids") or []:
                if unit_id:
                    unit_ids.add(str(unit_id))
            for unit in guard.get("units") or []:
                if isinstance(unit, dict) and unit.get("unit_id"):
                    unit_ids.add(str(unit.get("unit_id")))
    return len(unit_ids)


def _first_external_anchor(selection: dict[str, Any] | None) -> str:
    if not isinstance(selection, dict):
        return ""
    for anchor in selection.get("selected_anchors") or []:
        text = str(anchor or "").strip()
        if text:
            return text
    for match in selection.get("matched") or []:
        if isinstance(match, dict) and match.get("anchor"):
            return str(match.get("anchor") or "").strip()
    return ""


def _dynamic_extractor_requests(
    external_payload: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not isinstance(external_payload, dict):
        return []
    raw_requests = external_payload.get("dynamic_extractor_requests")
    if not isinstance(raw_requests, list) or not raw_requests:
        raw_requests = [external_payload.get("dynamic_extractor_request") or {}]
    requests: list[dict[str, Any]] = []
    seen: set[str] = set()
    for request in raw_requests:
        if not isinstance(request, dict) or not request.get("should_trigger"):
            continue
        anchor = str(request.get("target_anchor") or "").strip()
        if not anchor or anchor in seen:
            continue
        seen.add(anchor)
        requests.append(dict(request))
    return requests


def _preferred_workflow_external_target(iter_dir: Path) -> tuple[str, str]:
    """Choose a failure-localized workflow anchor for target-level retrieval."""
    hints_path = iter_dir / "workflow_hints.jsonl"
    if not hints_path.exists():
        return "", ""
    rows: list[dict[str, Any]] = []
    for line in hints_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    if not rows:
        return "", ""

    def _rank(row: dict[str, Any]) -> tuple[int, int, float]:
        diagnosis_type = str(row.get("diagnosis_type") or "").lower()
        confidence = str(row.get("diagnosis_confidence") or "").lower()
        accuracy = row.get("accuracy")
        try:
            acc = float(accuracy)
        except (TypeError, ValueError):
            acc = 1.0
        return (
            0 if diagnosis_type == "failure" else 1,
            0 if confidence == "high" else (1 if confidence == "medium" else 2),
            acc,
        )

    rows.sort(key=_rank)
    for row in rows:
        anchor = str(row.get("anchor") or row.get("raw_fields", {}).get("LIKELY_ANCHOR") or "").strip()
        if not anchor:
            continue
        context = {
            "task_id": row.get("task_id", ""),
            "anchor": anchor,
            "diagnosis_type": row.get("diagnosis_type", ""),
            "diagnosis_confidence": row.get("diagnosis_confidence", ""),
            "pattern_id": row.get("pattern_id", ""),
            "scope_boundary": row.get("scope_boundary", ""),
            "workflow_node_hint": row.get("workflow_node_hint", ""),
            "patch_edit_hint": row.get("patch_edit_hint", ""),
            "patch_section_hint": row.get("patch_section_hint", ""),
            "primary_file_hint": row.get("primary_file_hint", ""),
        }
        return anchor, json.dumps(context, ensure_ascii=False, indent=2)
    return "", ""


def _dynamic_request_target(request: dict[str, Any], iter_num: int) -> dict[str, Any]:
    anchor = str(request.get("target_anchor") or "").strip()
    return {
        "anchor": anchor,
        "pattern_id": anchor,
        "label": request.get("reason") or "dynamic external unit request",
        "target_features": request.get("target_features") or {},
        "created_iteration": iter_num,
    }


def _write_combined_external_index(
    *,
    static_knowledge_index_path: Path,
    dynamic_index_path: Path,
    combined_index_path: Path,
) -> Path:
    payload = load_combined_knowledge_index(
        static_knowledge_index_path,
        dynamic_index_path,
    )
    combined_index_path.parent.mkdir(parents=True, exist_ok=True)
    combined_index_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return combined_index_path


def _mark_dynamic_consumption(
    *,
    selected_external_json_path: Path,
    external_payload: dict[str, Any],
    consumption: dict[str, Any],
) -> dict[str, Any]:
    payload = dict(external_payload or {})
    payload["dynamic_extractor_consumption"] = consumption
    selected_external_json_path.parent.mkdir(parents=True, exist_ok=True)
    selected_external_json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def _maybe_refresh_external_knowledge_with_dynamic_units(
    *,
    external_payload: dict[str, Any] | None,
    static_knowledge_index_path: Path,
    diagnoses_path: Path,
    momentum_overlay_path: Path | None,
    momentum_memory_path: Path | None,
    selected_external_context_path: Path,
    selected_external_json_path: Path,
    external_unit_outcomes_path: Path,
    external_skill_corpus_path: Path | None,
    output_dir: Path,
    iter_dir: Path,
    iter_num: int,
    dynamic_external_units: bool,
    dynamic_external_min_relevance: int,
    dynamic_external_max_new_units_per_target: int,
) -> dict[str, Any]:
    """Consume retriever dynamic requests and re-run retrieval on combined units."""
    requests = _dynamic_extractor_requests(external_payload)
    if not dynamic_external_units:
        return {
            "status": "disabled",
            "triggered": False,
            "cost": _zero_token_cost("dynamic_external_units_disabled"),
        }
    if not requests:
        return {
            "status": "not_requested",
            "triggered": False,
            "cost": _zero_token_cost("dynamic_extractor_not_requested"),
        }
    if external_skill_corpus_path is None:
        consumption = {
            "status": "skipped_missing_corpus",
            "triggered": True,
            "target_anchors": [str(req.get("target_anchor") or "") for req in requests],
            "cost": _zero_token_cost("dynamic_extractor_skipped_missing_corpus"),
        }
        _mark_dynamic_consumption(
            selected_external_json_path=selected_external_json_path,
            external_payload=external_payload or {},
            consumption=consumption,
        )
        return consumption

    iter_dir.mkdir(parents=True, exist_ok=True)
    dynamic_root = output_dir / "dynamic_external"
    dynamic_root.mkdir(parents=True, exist_ok=True)
    dynamic_index_path = dynamic_root / "dynamic_knowledge_index.json"
    dynamic_units_path = dynamic_root / "dynamic_units.jsonl"
    dynamic_anchor_dir = dynamic_root / "dynamic_anchors"
    dynamic_log_path = dynamic_root / "dynamic_extractor_log.jsonl"
    combined_index_path = iter_dir / "external_knowledge_combined_index.json"
    report_path = iter_dir / "dynamic_extractor_report.json"
    context_text = "\n\n".join(
        part
        for part in (
            _read_optional_text(diagnoses_path),
            _read_optional_text(momentum_overlay_path),
            _read_optional_text(momentum_memory_path),
        )
        if part
    )

    target_anchors: list[str] = []
    extraction_reports: list[dict[str, Any]] = []
    total_new_units = 0
    successful_anchor = ""
    try:
        for request in requests:
            target = _dynamic_request_target(request, iter_num)
            anchor = str(target.get("anchor") or "")
            target_anchors.append(anchor)
            report = extract_units_for_target(
                corpus_dir=external_skill_corpus_path,
                dynamic_index_path=dynamic_index_path,
                dynamic_units_path=dynamic_units_path,
                dynamic_anchor_dir=dynamic_anchor_dir,
                log_path=dynamic_log_path,
                target=target,
                context_text=context_text,
                diagnosis_evidence_root_path=output_dir,
                created_iteration=iter_num,
                min_relevance=dynamic_external_min_relevance,
                max_new_units=dynamic_external_max_new_units_per_target,
            )
            extraction_reports.append(report)
            new_units = int(report.get("new_unit_count", 0) or 0)
            total_new_units += new_units
            if new_units > 0:
                successful_anchor = anchor
                break
    except Exception as exc:  # noqa: BLE001 - keep static retrieval usable
        consumption = {
            "status": "failed",
            "triggered": True,
            "target_anchors": target_anchors
            or [str(req.get("target_anchor") or "") for req in requests],
            "error": str(exc),
            "reports": extraction_reports,
            "cost": _zero_token_cost("dynamic_extractor_failed_before_llm_usage"),
        }
        _write_workspace(report_path, consumption)
        _mark_dynamic_consumption(
            selected_external_json_path=selected_external_json_path,
            external_payload=external_payload or {},
            consumption=consumption,
        )
        return consumption

    if total_new_units <= 0:
        consumption = {
            "status": "no_new_units",
            "triggered": True,
            "target_anchors": target_anchors,
            "new_unit_count": 0,
            "reports": extraction_reports,
            "cost": _zero_token_cost("local_source_backed_no_llm_calls"),
        }
        _write_workspace(report_path, consumption)
        _mark_dynamic_consumption(
            selected_external_json_path=selected_external_json_path,
            external_payload=external_payload or {},
            consumption=consumption,
        )
        return consumption

    combined_path = _write_combined_external_index(
        static_knowledge_index_path=static_knowledge_index_path,
        dynamic_index_path=dynamic_index_path,
        combined_index_path=combined_index_path,
    )
    preferred_anchor = successful_anchor if len(requests) == 1 else ""
    refreshed_payload = retrieve_external_knowledge(
        knowledge_index_path=combined_path,
        diagnoses_path=diagnoses_path,
        momentum_overlay_path=momentum_overlay_path,
        momentum_memory_path=momentum_memory_path,
        output_md_path=selected_external_context_path,
        output_json_path=selected_external_json_path,
        external_unit_outcomes_path=external_unit_outcomes_path,
        preferred_anchor=preferred_anchor,
    )
    consumption = {
        "status": "extracted_and_reretrieved",
        "triggered": True,
        "target_anchors": target_anchors,
        "selected_anchor": successful_anchor,
        "new_unit_count": total_new_units,
        "reports": extraction_reports,
        "combined_knowledge_index_path": str(combined_path),
        "cost": _zero_token_cost("local_source_backed_no_llm_calls"),
    }
    refreshed_payload["dynamic_extractor_consumption"] = consumption
    selected_external_json_path.write_text(
        json.dumps(refreshed_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_workspace(report_path, consumption)
    return consumption


def _knowledge_index_for_iteration(
    *,
    static_knowledge_index_path: Path,
    output_dir: Path,
    iter_dir: Path,
) -> Path:
    """Return static+run-local dynamic index when prior dynamic units exist."""
    dynamic_index_path = output_dir / "dynamic_external" / "dynamic_knowledge_index.json"
    if not dynamic_index_path.exists():
        return static_knowledge_index_path
    combined_index_path = iter_dir / "external_knowledge_combined_index_before_retrieval.json"
    return _write_combined_external_index(
        static_knowledge_index_path=static_knowledge_index_path,
        dynamic_index_path=dynamic_index_path,
        combined_index_path=combined_index_path,
    )


def _patch_guard_decision(
    *,
    changed_files: list[str],
    patch_output: str,
    package_health_before: dict[str, Any],
    package_health_after: dict[str, Any],
    patch_workflow_hit: dict[str, Any] | None,
) -> dict[str, Any]:
    del patch_workflow_hit  # workflow miss is diagnostic metadata, not a gate.
    del package_health_before, package_health_after
    if not changed_files:
        return {
            "accepted": True,
            "requires_repair": False,
            "reason": "no_skill_edit",
            "status": "no_skill_edit",
            "effective_changed_files": [],
        }
    output = str(patch_output or "")
    if "[PATCH ERROR]" in output or "executor_tool_call_limit" in output:
        return {
            "accepted": False,
            "requires_repair": False,
            "reason": "patcher_incomplete",
            "status": "patch_rejected_incomplete",
            "effective_changed_files": [],
        }
    return {
        "accepted": True,
        "requires_repair": False,
        "reason": "accepted",
        "status": "patched",
        "effective_changed_files": changed_files,
    }


def _assessment_task_id(assessment: dict[str, Any]) -> str:
    example = assessment.get("example") if isinstance(assessment, dict) else {}
    if not isinstance(example, dict):
        example = {}
    return str(
        assessment.get("id")
        or assessment.get("task_id")
        or example.get("id")
        or ""
    )


def _assessment_accuracy(assessment: dict[str, Any]) -> float:
    raw_accuracy = assessment.get("accuracy") if isinstance(assessment, dict) else 0.0
    if isinstance(raw_accuracy, dict):
        raw_accuracy = raw_accuracy.get("accuracy")
    try:
        return float(raw_accuracy or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _score_assessment_batch(assessments: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(assessments)
    correct = sum(1 for item in assessments if item.get("is_correct"))
    soft = sum(_assessment_accuracy(item) for item in assessments)
    return {
        "hard": correct / total if total else 0.0,
        "soft": soft / total if total else 0.0,
        "correct": correct,
        "total": total,
    }


_EXECUTOR_INSTABILITY_PATTERNS = (
    "missing_output",
    "output.xlsx missing",
    "no output workbook",
    "executor_timeout",
    "max turns",
    "tool_call_limit",
    "tool-call limit",
    "shell tool arguments were not valid json",
    "tool arguments were not valid json",
    "shell redirection/heredoc is not allowed",
    "destructive or file-mutating shell command is not allowed",
    "blocked command",
)


def _executor_instability_reason(assessment: dict[str, Any]) -> str:
    if assessment.get("is_correct"):
        return ""
    text = "\n".join(
        str(assessment.get(key) or "")
        for key in (
            "failure_reason",
            "executor_output",
            "cell_comparison",
            "retry_reason",
        )
    ).lower()
    for pattern in _EXECUTOR_INSTABILITY_PATTERNS:
        if pattern in text:
            return pattern
    if assessment.get("skill_controllable_failure") is False and not _assessment_accuracy(assessment):
        return "non_skill_controllable_execution_failure"
    return ""


def _unstable_executor_task_ids(assessments: list[dict[str, Any]]) -> list[str]:
    task_ids: list[str] = []
    seen: set[str] = set()
    for assessment in assessments:
        task_id = _assessment_task_id(assessment)
        if not task_id or task_id in seen:
            continue
        if _executor_instability_reason(assessment):
            task_ids.append(task_id)
            seen.add(task_id)
    return task_ids


def _merge_retry_assessments(
    original: list[dict[str, Any]],
    retry: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    retry_by_id = {
        _assessment_task_id(item): item
        for item in retry
        if _assessment_task_id(item)
    }
    return [
        retry_by_id.get(_assessment_task_id(item), item)
        for item in original
    ]


def _post_patch_regression_decision(
    *,
    parent_hard: float,
    parent_soft: float,
    candidate_hard: float,
    candidate_soft: float,
    changed_files: list[str],
    executor_instability: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hard_delta = candidate_hard - parent_hard
    soft_delta = candidate_soft - parent_soft
    instability_payload = executor_instability or {}
    regressed = hard_delta < -1e-9 or (
        abs(hard_delta) <= 1e-9 and soft_delta < -1e-6
    )
    if regressed:
        return {
            "accepted": False,
            "requires_repair": False,
            "reason": "post_patch_batch_regression",
            "status": "rejected_post_patch_regression",
            "effective_changed_files": [],
            "attempted_changed_files": changed_files,
            "parent_hard": round(parent_hard, 4),
            "candidate_hard": round(candidate_hard, 4),
            "hard_delta": round(hard_delta, 4),
            "parent_soft": round(parent_soft, 4),
            "candidate_soft": round(candidate_soft, 4),
            "soft_delta": round(soft_delta, 4),
            "executor_instability": instability_payload,
        }
    return {
        "accepted": True,
        "requires_repair": False,
        "reason": "post_patch_batch_non_regression",
        "status": "patched",
        "effective_changed_files": changed_files,
        "parent_hard": round(parent_hard, 4),
        "candidate_hard": round(candidate_hard, 4),
        "hard_delta": round(hard_delta, 4),
        "parent_soft": round(parent_soft, 4),
        "candidate_soft": round(candidate_soft, 4),
        "soft_delta": round(soft_delta, 4),
        "executor_instability": instability_payload,
    }


def _package_health_repair_decision(
    *,
    changed_files: list[str],
    repair_output: str,
    package_health_before: dict[str, Any],
    package_health_repaired: dict[str, Any],
) -> dict[str, Any]:
    del repair_output
    before_fatal = int(package_health_before.get("fatal_count", 0) or 0)
    repaired_fatal = int(package_health_repaired.get("fatal_count", 0) or 0)
    if repaired_fatal <= before_fatal and not has_fatal_health_issues(
        package_health_repaired.get("issues", [])
    ):
        return {
            "accepted": True,
            "reason": "package_health_repaired",
            "status": "patched_after_health_repair",
            "effective_changed_files": changed_files,
        }
    return {
        "accepted": False,
        "reason": "package_health_repair_failed",
        "status": "patch_rejected_package_health",
        "effective_changed_files": [],
    }


def _record_external_unit_patch_outcomes(
    *,
    iteration: int,
    patch_output: str,
    selected_external_json_path: Path | None,
    external_unit_outcomes_path: Path,
    patch_workflow_hit: dict[str, Any] | None,
    changed_files: list[str],
    patch_result: str,
    pre_correct: int,
    batch_size: int,
    pre_soft_accuracy: float,
    package_health_after: dict[str, Any],
    candidate_hard: float | None = None,
    candidate_soft: float | None = None,
) -> dict[str, Any]:
    if not changed_files or str(patch_result or "").startswith("patch_rejected"):
        return {"status": "skipped_rejected_patch", "rows_appended": 0}
    selection = _load_optional_json(selected_external_json_path)
    if _external_unit_count(selection) == 0:
        return {"status": "skipped_no_external_units", "rows_appended": 0}
    output = str(patch_output or "")
    if "[PATCH ERROR]" in output or "executor_tool_call_limit" in output:
        return {
            "status": "skipped_incomplete_patch_audit",
            "rows_appended": 0,
            "decision_quality": "tool_limit_missing_audit",
            "decision_parse_status": "patcher_incomplete",
        }

    decision = parse_external_knowledge_decision(
        patch_output,
        selected_json_path=selected_external_json_path,
    )
    if decision.get("parse_status") == "missing_decision":
        return {
            "status": "skipped_missing_external_audit",
            "rows_appended": 0,
            "decision_quality": decision.get("decision_quality", ""),
            "decision_parse_status": decision.get("parse_status", ""),
        }

    parent_hard = (pre_correct / batch_size) if batch_size else 0.0
    hard = parent_hard if candidate_hard is None else float(candidate_hard)
    soft = pre_soft_accuracy if candidate_soft is None else float(candidate_soft)
    patch_workflow_hit = patch_workflow_hit or {}
    candidate = {
        "index": 0,
        "changed_files": changed_files,
        "status": patch_result,
        "hard": hard,
        "soft": soft,
        "target": {"anchor": _first_external_anchor(selection)},
        "package_health": package_health_after,
        "patch_workflow_hit": patch_workflow_hit,
    }
    rows = build_external_unit_outcome_records(
        iteration=iteration,
        candidate=candidate,
        selected_json_path=selected_external_json_path,
        decision=decision,
        parent_hard=parent_hard,
        parent_soft=pre_soft_accuracy,
        selected_source="survivor:0",
    )
    for row in rows:
        row["workflow_binding_ids"] = [
            str(item)
            for item in patch_workflow_hit.get("workflow_binding_ids", [])
            if str(item or "").strip()
        ]
        row["workflow_node"] = str(patch_workflow_hit.get("workflow_node") or "")
        row["workflow_edit_kind"] = str(
            patch_workflow_hit.get("workflow_edit_kind")
            or patch_workflow_hit.get("edit_kind_used")
            or ""
        )
        row["workflow_patch_edit_hint"] = str(
            patch_workflow_hit.get("workflow_patch_edit_hint")
            or patch_workflow_hit.get("patch_edit_hint")
            or ""
        )
        row["workflow_claim_unit_ids"] = [
            str(item)
            for item in patch_workflow_hit.get("workflow_claim_unit_ids", [])
            if str(item or "").strip()
        ]
        row["workflow_claim_types"] = [
            str(item)
            for item in patch_workflow_hit.get("workflow_claim_types", [])
            if str(item or "").strip()
        ]
        row["binding_location_hit"] = bool(
            patch_workflow_hit.get("binding_location_hit")
        )
        row["binding_touched_files"] = list(
            (patch_workflow_hit.get("changed_sections") or {}).keys()
        )
        row["binding_touched_headings"] = [
            str(heading)
            for headings in (patch_workflow_hit.get("changed_sections") or {}).values()
            for heading in (headings or [])
        ]
    rows_appended = append_external_unit_outcomes(external_unit_outcomes_path, rows)
    return {
        "status": "recorded",
        "rows_appended": rows_appended,
        "decision_quality": decision.get("decision_quality", ""),
        "decision_parse_status": decision.get("parse_status", ""),
    }


def _attach_external_unit_outcomes_to_iter_result(
    iter_result: dict[str, Any],
    outcome_record: dict[str, Any] | None,
) -> dict[str, Any]:
    iter_result["external_unit_outcomes"] = outcome_record or {}
    return iter_result


async def _evaluate_skill_on_tasks(
    *,
    task_records: list[dict],
    skill_root: Path,
    dataset: list[dict],
    data_dir: Path,
    id_to_idx: dict[str, int],
    workdir: Path,
    model: str,
    project_root: Path,
    max_turns: int,
    executor_timeout: int,
    semaphore: asyncio.Semaphore,
    cost_tracker: CostTracker,
    openai_client,
    round_num: int,
) -> list[dict]:
    """Run one skill snapshot on selected task IDs and return assessments."""
    seed_data_list = []
    for record in task_records:
        task_id = str(record["task_id"])
        if task_id not in id_to_idx:
            continue
        seed_data_list.append(
            prepare_seed_data(dataset, id_to_idx[task_id], data_dir, workdir)
        )
    exec_results = await asyncio.gather(*[
        run_execute(
            sd, semaphore, skill_root, model, project_root,
            max_turns, executor_timeout, round_num, cost_tracker, openai_client,
        )
        for sd in seed_data_list
    ])
    return await asyncio.gather(*[
        asyncio.to_thread(assess_seed, sd, er, round_num)
        for sd, er in zip(seed_data_list, exec_results)
    ])


# ═══════════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════════

async def run_training(
    data_dir: Path,
    skills_dir: Path,
    model: str,
    project_root: Path,
    output_dir: Path,
    base_trajectories_dir: Path,
    training_config: dict,
    max_turns: int = 30,
    executor_timeout: int = 600,
    concurrency: int = 4,
    interactive: bool = False,
    start_iteration: int = 1,
    meta_skill_path: Path | None = None,
    meta_skill_update_every: int = DEFAULT_META_SKILL_UPDATE_EVERY,
    meta_skill_comparison_max_items: int = 40,
    meta_skill_trace_max_chars: int = 12000,
    use_anchor_outcomes: bool = True,
    external_knowledge_context_path: Path | None = None,
    external_knowledge_index_path: Path | None = None,
    use_evolutionary_search: bool = False,
    evolutionary_max_patterns: int = 0,
    evolutionary_survivor_top_k: int = 2,
    evolutionary_survivor_min_parent_delta: float = 0.0,
    external_skill_corpus_path: Path | None = None,
    dynamic_external_units: bool = False,
    dynamic_external_min_units: int = 2,
    dynamic_external_min_confidence: float = 0.6,
    dynamic_external_max_new_units_per_target: int = 5,
    dynamic_external_min_relevance: int = 3,
):
    """Run the SkillGrad training loop.

    Args:
        data_dir: Path to normalized dataset.
        skills_dir: Path to skill directory (modified in-place).
        model: Model name (e.g., "gpt-5.4").
        project_root: Project root for file path resolution.
        output_dir: Where to save iteration artifacts.
        base_trajectories_dir: Directory with base skill trajectories.
        training_config: From build_training_set() — contains batches.
        max_turns: Max agent-loop iterations per execution.
        executor_timeout: Wall-clock timeout in seconds per executor run.
        concurrency: Max parallel executions.
        interactive: If True, pause after each iteration for human review.
        start_iteration: Resume from this iteration (1-indexed).
    """
    dataset = load_dataset(data_dir)
    batches = training_config["batches"]
    n_iterations = len(batches)

    cost_tracker = CostTracker(model)
    semaphore = asyncio.Semaphore(concurrency)
    openai_client = get_client_for_model(model)

    # Map task IDs to dataset indices
    id_to_idx = {str(s["id"]): i for i, s in enumerate(dataset)}

    # Training state — load prior results if resuming
    results_path = output_dir / "training_results.json"
    if start_iteration > 1 and results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        print(f"  Loaded {len(results.get('iterations', []))} prior iterations")
    else:
        results = {
            "config": training_config,
            "model": model,
            "skill_name": "xlsx",
            "early_stop": {"all_correct": 4},
            "status": "running",
            "iterations": [],
        }

    consecutive_all_correct = 0

    # Reconstruct streak counter from prior iterations
    for prior in results.get("iterations", []):
        if prior.get("result") == "all_correct":
            consecutive_all_correct += 1
        else:
            consecutive_all_correct = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    anchor_outcomes_path = output_dir / "anchor_outcomes.jsonl"
    anchor_context_path = output_dir / "anchor_outcome_context.md"
    external_unit_outcomes_path = output_dir / "external_unit_outcomes.jsonl"
    pattern_backlog_path = output_dir / "pattern_backlog.jsonl"
    if use_anchor_outcomes:
        refresh_anchor_outcome_context(anchor_outcomes_path, anchor_context_path)

    meta_root = output_dir.parent / "meta_skill"
    regression_bank_path = meta_root / "regression_bank.jsonl"
    regression_bank_context_path = meta_root / "regression_bank_context.md"
    active_regression_context_path = None
    if regression_bank_path.exists():
        active_regression_context_path = write_regression_bank_context(
            regression_bank_path,
            regression_bank_context_path,
        )
    patcher_meta_skill_path = None
    if meta_skill_path is not None:
        patcher_meta_skill_path = ensure_initial_patcher_meta_skill(
            output_dir.parent,
            source_meta_skill_path=meta_skill_path,
        )

    # Empty pattern-record placeholder for iter_1's bootstrap momentum call.
    # iter_2+ momentum reads the previous iter's momentum_memory.md instead.
    momentum_initial_path = output_dir / "momentum_memory_initial.md"
    if not momentum_initial_path.exists():
        momentum_initial_path.write_text(
            "# Pattern record (initial)\n\n",
            encoding="utf-8",
        )

    print(f"\n{'=' * 60}")
    print(f"  SkillGrad: {n_iterations} iterations, batch_size={training_config['batch_size']}, "
          f"schedule={training_config.get('batch_schedule', 'epoch')}")
    print(f"  Model: {model}")
    print(f"  Skills: {skills_dir}")
    if start_iteration > 1:
        print(f"  Resuming from iteration {start_iteration}")
    if interactive:
        print(f"  Interactive mode: pause after each iteration")
    print(f"{'=' * 60}\n")

    best_skill_root = output_dir / "best_skill"
    best_skill_record_path = best_skill_root / "record.json"
    best_skill_record = _load_best_skill_record(best_skill_record_path)
    if not (best_skill_root / "xlsx" / "SKILL.md").exists():
        _copy_skill_package(skills_dir, best_skill_root)
    if not best_skill_record:
        best_skill_record = {
            "iteration": 0,
            "hard": -1.0,
            "soft": -1.0,
            "source": "initial_unscored",
            "batch": [],
            "skill_dir": str(best_skill_root / "xlsx"),
            "package_health_path": "",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _write_workspace(best_skill_record_path, best_skill_record)

    def _cost_snapshot(ct: CostTracker) -> dict:
        """Capture current cumulative cost state for computing deltas."""
        return {
            "input_tokens": ct.input_tokens,
            "cached_tokens": ct.cached_tokens,
            "output_tokens": ct.output_tokens,
            "reasoning_tokens": ct.reasoning_tokens,
            "requests": ct.requests,
            "cost": ct.total_cost,
        }

    def _cost_delta(before: dict, after: dict) -> dict:
        """Compute the difference between two cost snapshots."""
        return {
            k: round(after[k] - before[k], 6) if isinstance(after[k], float)
               else after[k] - before[k]
            for k in before
        }

    for iter_num in range(start_iteration, n_iterations + 1):
        batch_ids = batches[iter_num - 1]
        iter_dir = output_dir / f"iter_{iter_num}"
        iter_dir.mkdir(parents=True, exist_ok=True)

        t_iter = time.time()
        iter_cost_before = _cost_snapshot(cost_tracker)
        stage_timing = {}
        stage_costs = {}
        patcher_meta_update_record = None
        evolutionary_search_record = None

        print(f"\n{'━' * 60}")
        print(f"  ITERATION {iter_num}/{n_iterations} — batch: {batch_ids}")
        print(f"{'━' * 60}")

        _write_workspace(iter_dir / "batch_seeds.json", batch_ids)

        # ── Snapshot skill before patching ──
        snapshot_dir = output_dir / f"snapshot_iter_{iter_num}"
        _snapshot_skill(skills_dir, snapshot_dir)

        if (
            patcher_meta_skill_path is not None
            and meta_skill_update_every
            and int(meta_skill_update_every) > 0
        ):
            meta_window_start_iteration = iter_num
            meta_window_dir = meta_root / f"window_{iter_num:04d}"
            _ensure_window_start_skill(
                train_dir=output_dir,
                skills_dir=skills_dir,
                window_dir=meta_window_dir,
                window_start_iteration=meta_window_start_iteration,
                current_iteration=iter_num,
            )

        # Also save SKILL.md text snapshot
        skill_md_path = skills_dir / "xlsx" / "SKILL.md"
        if skill_md_path.exists():
            shutil.copy2(skill_md_path, output_dir / f"SKILL.md.iter_{iter_num - 1}")

        # ── EXECUTE ──
        print(f"\n  ── EXECUTE ──")
        t_stage = time.time()
        cost_before_stage = _cost_snapshot(cost_tracker)

        seed_data_list = []
        for task_id in batch_ids:
            idx = id_to_idx[task_id]
            sd = prepare_seed_data(dataset, idx, data_dir, iter_dir)
            seed_data_list.append(sd)

        exec_tasks = [
            run_execute(
                sd, semaphore, skills_dir, model, project_root,
                max_turns, executor_timeout, 0, cost_tracker, openai_client,
            )
            for sd in seed_data_list
        ]
        exec_results = await asyncio.gather(*exec_tasks)

        # ── ASSESS (threaded — soffice recalculation is blocking) ──
        assessments = await asyncio.gather(*[
            asyncio.to_thread(assess_seed, sd, er, 0)
            for sd, er in zip(seed_data_list, exec_results)
        ])

        stage_timing["execute"] = round(time.time() - t_stage, 2)
        stage_costs["execute"] = _cost_delta(cost_before_stage, _cost_snapshot(cost_tracker))

        # ── CLASSIFY ──
        failed, contrastive = classify_batch(assessments)
        n_failed = len(failed)
        n_contrastive = len(contrastive)
        n_non_skill_failures = sum(
            1 for a in assessments
            if not a["is_correct"] and not a.get("skill_controllable_failure", True)
        )
        provider_blocked = _batch_provider_blocked_reason(assessments)
        print(
            f"\n  ── CLASSIFY: {n_failed} skill-controllable failed, "
            f"{n_contrastive} contrastive, {n_non_skill_failures} non-skill failures ──"
        )

        if provider_blocked:
            print(f"  Provider blocked batch: {provider_blocked}; stopping training")
            results["status"] = "provider_blocked"
            results["provider_blocked_reason"] = provider_blocked
            results["iterations"].append({
                "iteration": iter_num,
                "batch": batch_ids,
                "result": "provider_blocked",
                "provider_blocked_reason": provider_blocked,
                "n_failed": 0,
                "n_contrastive": 0,
                "n_non_skill_failures": n_non_skill_failures,
                "duration_s": round(time.time() - t_iter, 2),
                "cost": _cost_delta(iter_cost_before, _cost_snapshot(cost_tracker)),
                "stage_timing": stage_timing,
                "stage_costs": stage_costs,
            })
            _write_workspace(output_dir / "training_results.json", results)
            break

        # Check early stopping: all correct
        batch_all_correct = all(a["is_correct"] for a in assessments)
        if batch_all_correct:
            consecutive_all_correct += 1
            print(f"  All seeds correct (streak: {consecutive_all_correct})")
            results["iterations"].append({
                "iteration": iter_num,
                "batch": batch_ids,
                "result": "all_correct",
                "n_failed": 0,
                "n_contrastive": n_contrastive,
                "duration_s": round(time.time() - t_iter, 2),
                "cost": _cost_delta(iter_cost_before, _cost_snapshot(cost_tracker)),
                "stage_timing": stage_timing,
                "stage_costs": stage_costs,
            })
            _write_workspace(output_dir / "training_results.json", results)
            if consecutive_all_correct >= 4:
                print(f"\n  EARLY STOP: 4 consecutive all-correct iterations")
                break
            # All tasks correct and no contrastive evidence to learn from.
            if n_contrastive == 0:
                continue

        consecutive_all_correct = consecutive_all_correct if batch_all_correct else 0

        if n_failed == 0 and n_contrastive == 0:
            print("  No skill-controllable or contrastive signal; skipping patch")
            results["iterations"].append({
                "iteration": iter_num,
                "batch": batch_ids,
                "result": "no_actionable_signal",
                "n_failed": 0,
                "n_contrastive": 0,
                "n_non_skill_failures": n_non_skill_failures,
                "duration_s": round(time.time() - t_iter, 2),
                "cost": _cost_delta(iter_cost_before, _cost_snapshot(cost_tracker)),
                "stage_timing": stage_timing,
                "stage_costs": stage_costs,
            })
            _write_workspace(output_dir / "training_results.json", results)
            continue

        # ── DIAGNOSE (parallel) ──
        print(f"\n  ── DIAGNOSE ──")
        t_stage = time.time()
        cost_before_stage = _cost_snapshot(cost_tracker)

        diag_tasks = []
        for a in failed:
            diag_tasks.append(run_diagnose(
                a, "failure", iter_dir, skills_dir,
                base_trajectories_dir, model, project_root,
                semaphore, cost_tracker,
                meta_skill_path=meta_skill_path,
            ))
        for a in contrastive:
            diag_tasks.append(run_diagnose(
                a, "contrastive", iter_dir, skills_dir,
                base_trajectories_dir, model, project_root,
                semaphore, cost_tracker,
                meta_skill_path=meta_skill_path,
            ))

        diagnoses = await asyncio.gather(*diag_tasks)

        stage_timing["diagnose"] = round(time.time() - t_stage, 2)
        stage_costs["diagnose"] = _cost_delta(cost_before_stage, _cost_snapshot(cost_tracker))

        # ── ASSEMBLE ──
        batch_diagnoses_path = iter_dir / "batch_diagnoses.md"
        assemble_diagnoses(diagnoses, assessments, batch_diagnoses_path)

        # ── PACKAGE HEALTH / ANCHOR OUTCOME CONTEXT (pre-patch) ──
        package_health_before_path = iter_dir / "package_health_before_patch.json"
        package_health_before = write_package_health_report(
            skills_dir / "xlsx", package_health_before_path,
        )
        package_health_before_md = package_health_before_path.with_suffix(".md")

        pre_correct = sum(1 for a in assessments if a["is_correct"])
        pre_soft = sum(a["accuracy"]["accuracy"] for a in assessments) / len(assessments)
        if use_anchor_outcomes and iter_num > 1:
            feedback_rows = build_next_batch_feedback_records(
                iteration=iter_num,
                previous_iteration=iter_num - 1,
                pre_correct=pre_correct,
                batch_size=len(assessments),
                pre_soft_accuracy=pre_soft,
            )
            append_jsonl(anchor_outcomes_path, feedback_rows)
        anchor_context_for_iter = None
        if use_anchor_outcomes:
            refresh_anchor_outcome_context(anchor_outcomes_path, anchor_context_path)
            anchor_context_for_iter = anchor_context_path

        # ── MOMENTUM (pre-patch, iter_num >= 2 only) ──
        # iter_1 has no prior pattern record; we run momentum AFTER iter_1's
        # patch as a bootstrap call so iter_2 has a non-empty record to read.
        patcher_overlay_path = None
        patcher_memory_path = None
        if iter_num >= 2:
            print(f"\n  ── MOMENTUM ──")
            t_stage = time.time()
            cost_before_stage = _cost_snapshot(cost_tracker)

            previous_record = output_dir / f"iter_{iter_num - 1}" / "momentum_memory.md"
            momentum_record_path = iter_dir / "momentum_memory.md"
            momentum_overlay_path = iter_dir / "momentum_overlay.md"
            await run_momentum(
                diagnoses_path=batch_diagnoses_path,
                previous_record_path=previous_record,
                skills_dir=skills_dir,
                record_output_path=momentum_record_path,
                overlay_output_path=momentum_overlay_path,
                model=model,
                project_root=project_root,
                cost_tracker=cost_tracker,
                iter_dir=iter_dir,
                iter_num=iter_num,
                meta_skill_path=meta_skill_path,
                package_health_report_path=package_health_before_md,
                anchor_outcome_context_path=anchor_context_for_iter,
            )
            patcher_overlay_path = momentum_overlay_path
            patcher_memory_path = momentum_record_path

            stage_timing["momentum"] = round(time.time() - t_stage, 2)
            stage_costs["momentum"] = _cost_delta(cost_before_stage, _cost_snapshot(cost_tracker))

        # ── EXTERNAL KNOWLEDGE RETRIEVAL ──
        selected_external_context_path = None
        selected_external_json_path = None
        if external_knowledge_index_path is not None and external_knowledge_index_path.exists():
            print(f"\n  ── EXTERNAL KNOWLEDGE ──")
            t_stage = time.time()
            selected_external_context_path = iter_dir / "external_knowledge_selected.md"
            selected_external_json_path = iter_dir / "external_knowledge_selected.json"
            preferred_external_anchor, preferred_external_context = (
                _preferred_workflow_external_target(iter_dir)
            )
            retrieval_knowledge_index_path = _knowledge_index_for_iteration(
                static_knowledge_index_path=external_knowledge_index_path,
                output_dir=output_dir,
                iter_dir=iter_dir,
            )
            external_payload = retrieve_external_knowledge(
                knowledge_index_path=retrieval_knowledge_index_path,
                diagnoses_path=batch_diagnoses_path,
                momentum_overlay_path=patcher_overlay_path,
                momentum_memory_path=patcher_memory_path,
                output_md_path=selected_external_context_path,
                output_json_path=selected_external_json_path,
                external_unit_outcomes_path=external_unit_outcomes_path,
                context_text=preferred_external_context,
                preferred_anchor=preferred_external_anchor,
            )
            print(
                "  [external] selected anchors: "
                f"{external_payload.get('selected_anchors', [])}"
            )
            cost_before_dynamic = _cost_snapshot(cost_tracker)
            dynamic_consumption = _maybe_refresh_external_knowledge_with_dynamic_units(
                external_payload=external_payload,
                static_knowledge_index_path=external_knowledge_index_path,
                diagnoses_path=batch_diagnoses_path,
                momentum_overlay_path=patcher_overlay_path,
                momentum_memory_path=patcher_memory_path,
                selected_external_context_path=selected_external_context_path,
                selected_external_json_path=selected_external_json_path,
                external_unit_outcomes_path=external_unit_outcomes_path,
                external_skill_corpus_path=external_skill_corpus_path,
                output_dir=output_dir,
                iter_dir=iter_dir,
                iter_num=iter_num,
                dynamic_external_units=(
                    dynamic_external_units
                    and external_skill_corpus_path is not None
                ),
                dynamic_external_min_relevance=dynamic_external_min_relevance,
                dynamic_external_max_new_units_per_target=dynamic_external_max_new_units_per_target,
            )
            if dynamic_consumption.get("triggered"):
                dynamic_cost = _cost_delta(cost_before_dynamic, _cost_snapshot(cost_tracker))
                stage_costs["dynamic_extractor"] = dynamic_cost
                cost_tracker.print_step("DYNAMIC_EXTRACTOR", dynamic_cost)
                print(
                    "  [external] dynamic extractor: "
                    f"{dynamic_consumption.get('status')} "
                    f"new_units={dynamic_consumption.get('new_unit_count', 0)}"
                )
            stage_timing["external_retrieval"] = round(time.time() - t_stage, 2)

        # ── PATCH ──
        print(f"\n  ── PATCH ──")
        t_stage = time.time()
        cost_before_stage = _cost_snapshot(cost_tracker)
        skill_fingerprints_before = skill_file_fingerprints(skills_dir / "xlsx")
        pre_patch_snapshot_dir = iter_dir / "pre_patch_skill"
        _snapshot_skill(skills_dir, pre_patch_snapshot_dir)

        if use_evolutionary_search:
            print("  [evolution] Pattern-based candidate search enabled")

            async def _eval_candidate(
                candidate_skill_root: Path,
                candidate_workdir: Path,
                round_num: int,
                task_ids: list[str] | None = None,
            ) -> list[dict]:
                eval_ids = [str(task_id) for task_id in (task_ids or batch_ids)]
                return await _evaluate_skill_on_tasks(
                    task_records=[{"task_id": str(task_id)} for task_id in eval_ids],
                    skill_root=candidate_skill_root,
                    dataset=dataset,
                    data_dir=data_dir,
                    id_to_idx=id_to_idx,
                    workdir=candidate_workdir,
                    model=model,
                    project_root=project_root,
                    max_turns=max_turns,
                    executor_timeout=executor_timeout,
                    semaphore=semaphore,
                    cost_tracker=cost_tracker,
                    openai_client=openai_client,
                    round_num=round_num,
                )

            evolutionary_search_record = await run_evolutionary_search(
                batch_diagnoses_path=batch_diagnoses_path,
                parent_skills_dir=skills_dir,
                parent_assessments=assessments,
                evaluate_candidate_fn=_eval_candidate,
                model=model,
                project_root=project_root,
                cost_tracker=cost_tracker,
                output_dir=iter_dir / "evolutionary_search",
                overlay_path=patcher_overlay_path,
                momentum_memory_path=patcher_memory_path,
                meta_skill_path=patcher_meta_skill_path or meta_skill_path,
                package_health_report_path=package_health_before_md,
                anchor_outcome_context_path=anchor_context_for_iter,
                regression_bank_context_path=active_regression_context_path,
                external_knowledge_context_path=selected_external_context_path,
                external_knowledge_index_path=external_knowledge_index_path,
                external_skill_corpus_path=external_skill_corpus_path,
                external_unit_outcomes_path=external_unit_outcomes_path,
                pattern_backlog_path=pattern_backlog_path,
                regression_bank_path=regression_bank_path if regression_bank_path.exists() else None,
                iteration=iter_num,
                max_patterns=evolutionary_max_patterns,
                survivor_top_k=evolutionary_survivor_top_k,
                survivor_min_parent_delta=evolutionary_survivor_min_parent_delta,
                dynamic_external_units=(
                    dynamic_external_units
                    and external_knowledge_index_path is not None
                    and external_skill_corpus_path is not None
                ),
                dynamic_external_min_units=dynamic_external_min_units,
                dynamic_external_min_confidence=dynamic_external_min_confidence,
                dynamic_external_max_new_units_per_target=dynamic_external_max_new_units_per_target,
                dynamic_external_min_relevance=dynamic_external_min_relevance,
            )
            patch_output = json.dumps(
                {
                    "evolutionary_search": {
                        "selected_source": evolutionary_search_record.get("selected_source"),
                        "selected_hard": evolutionary_search_record.get("selected_hard"),
                        "selected_soft": evolutionary_search_record.get("selected_soft"),
                        "accepted_candidate": evolutionary_search_record.get("accepted_candidate"),
                        "summary_path": str(iter_dir / "evolutionary_search" / "summary.json"),
                    }
                },
                ensure_ascii=False,
            )
        else:
            patch_output = await run_patch(
                batch_diagnoses_path, skills_dir,
                model, project_root, cost_tracker, iter_dir,
                overlay_path=patcher_overlay_path,
                momentum_memory_path=patcher_memory_path,
                meta_skill_path=patcher_meta_skill_path or meta_skill_path,
                package_health_report_path=package_health_before_md,
                anchor_outcome_context_path=anchor_context_for_iter,
                regression_bank_context_path=active_regression_context_path,
                external_knowledge_context_path=selected_external_context_path,
            )

        skill_fingerprints_after = skill_file_fingerprints(skills_dir / "xlsx")
        changed_files = changed_skill_files(
            skill_fingerprints_before, skill_fingerprints_after,
        )
        dedupe_report = dedupe_l2_reference_pointers(
            skills_dir / "xlsx",
            iter_dir / "l2_pointer_dedupe.json",
        )
        if dedupe_report.get("changed"):
            skill_fingerprints_after = skill_file_fingerprints(skills_dir / "xlsx")
            changed_files = changed_skill_files(
                skill_fingerprints_before, skill_fingerprints_after,
            )
            patch_output = patch_output.rstrip() + "\n\n[L2 POINTER DEDUPE] SKILL.md"
        import_repair_report = repair_l3_common_imports(
            skills_dir / "xlsx",
            iter_dir / "l3_common_import_repair.json",
        )
        if import_repair_report.get("changed"):
            skill_fingerprints_after = skill_file_fingerprints(skills_dir / "xlsx")
            changed_files = changed_skill_files(
                skill_fingerprints_before, skill_fingerprints_after,
            )
            patch_output = (
                patch_output.rstrip()
                + "\n\n[L3 COMMON IMPORT REPAIR] "
                + ", ".join(import_repair_report.get("changed_files") or [])
            )
        package_health_after_path = iter_dir / "package_health_after_patch.json"
        package_health_after = write_package_health_report(
            skills_dir / "xlsx", package_health_after_path,
        )
        package_health_rejected = None
        package_health_after_effective_path = package_health_after_path
        package_health_after_effective = package_health_after
        package_health_repair_result = None
        patch_reverted = False
        package_health_regression_kept = False
        patch_workflow_hit_path = iter_dir / "patch_workflow_hit.json"
        patch_workflow_hit_payload = _load_optional_json(patch_workflow_hit_path)
        guard_decision = _patch_guard_decision(
            changed_files=changed_files,
            patch_output=patch_output,
            package_health_before=package_health_before,
            package_health_after=package_health_after,
            patch_workflow_hit=patch_workflow_hit_payload,
        )
        primary_changed_files = list(changed_files)
        if guard_decision.get("requires_repair"):
            print(
                "  [package-health] fatal regression after patch; "
                "running repair-only patch"
            )
            repair_dir = iter_dir / "health_repair"
            repair_output = await run_patch(
                batch_diagnoses_path,
                skills_dir,
                model,
                project_root,
                cost_tracker,
                repair_dir,
                package_health_report_path=package_health_after_path.with_suffix(".md"),
                health_repair_only=True,
            )
            patch_output = (
                patch_output.rstrip()
                + "\n\n[PACKAGE HEALTH REPAIR]\n"
                + repair_output.strip()
            )
            skill_fingerprints_after = skill_file_fingerprints(skills_dir / "xlsx")
            changed_files = changed_skill_files(
                skill_fingerprints_before, skill_fingerprints_after,
            )
            repair_dedupe_report = dedupe_l2_reference_pointers(
                skills_dir / "xlsx",
                repair_dir / "l2_pointer_dedupe.json",
            )
            if repair_dedupe_report.get("changed"):
                skill_fingerprints_after = skill_file_fingerprints(skills_dir / "xlsx")
                changed_files = changed_skill_files(
                    skill_fingerprints_before, skill_fingerprints_after,
                )
                patch_output = (
                    patch_output.rstrip()
                    + "\n\n[REPAIR L2 POINTER DEDUPE] SKILL.md"
                )
            repair_import_report = repair_l3_common_imports(
                skills_dir / "xlsx",
                repair_dir / "l3_common_import_repair.json",
            )
            if repair_import_report.get("changed"):
                skill_fingerprints_after = skill_file_fingerprints(skills_dir / "xlsx")
                changed_files = changed_skill_files(
                    skill_fingerprints_before, skill_fingerprints_after,
                )
                patch_output = (
                    patch_output.rstrip()
                    + "\n\n[REPAIR L3 COMMON IMPORT REPAIR] "
                    + ", ".join(repair_import_report.get("changed_files") or [])
                )
            package_health_after_effective_path = iter_dir / "package_health_after_repair.json"
            package_health_after_effective = write_package_health_report(
                skills_dir / "xlsx",
                package_health_after_effective_path,
            )
            repair_decision = _package_health_repair_decision(
                changed_files=changed_files,
                repair_output=repair_output,
                package_health_before=package_health_before,
                package_health_repaired=package_health_after_effective,
            )
            package_health_repair_result = {
                **repair_decision,
                "repair_dir": str(repair_dir),
                "primary_changed_files": primary_changed_files,
                "changed_files_after_repair": changed_files,
                "package_health_attempted_after_fatal": package_health_after.get("fatal_count", 0),
                "package_health_after_repair_fatal": package_health_after_effective.get("fatal_count", 0),
                "dedupe_report": repair_dedupe_report,
                "import_repair_report": repair_import_report,
            }
            if repair_decision.get("accepted"):
                post_repair_guard = _patch_guard_decision(
                    changed_files=changed_files,
                    patch_output=patch_output,
                    package_health_before=package_health_before,
                    package_health_after=package_health_after_effective,
                    patch_workflow_hit=patch_workflow_hit_payload,
                )
                guard_decision = {
                    **post_repair_guard,
                    "reason": "package_health_repaired" if post_repair_guard.get("accepted") else post_repair_guard.get("reason"),
                    "status": "patched_after_health_repair" if post_repair_guard.get("accepted") else post_repair_guard.get("status"),
                    "repair": repair_decision,
                }
                package_health_repair_result["post_repair_guard"] = post_repair_guard
            else:
                guard_decision = {
                    **repair_decision,
                    "original_reason": "package_health_fatal_regression",
                    "repair": repair_decision,
                }
            _write_workspace(
                iter_dir / "package_health_repair_result.json",
                package_health_repair_result,
            )

        if not guard_decision.get("accepted"):
            print(
                "  [patch-guard] rejecting patch; restoring previous skill "
                f"({guard_decision.get('reason')})"
            )
            package_health_rejected = package_health_after_effective
            _write_workspace(
                iter_dir / "patch_guard_rejection.json",
                {
                    **guard_decision,
                    "attempted_changed_files": changed_files,
                    "primary_changed_files": primary_changed_files,
                    "package_health_before_fatal": package_health_before.get("fatal_count", 0),
                    "package_health_after_fatal": package_health_after.get("fatal_count", 0),
                    "package_health_effective_after_fatal": package_health_after_effective.get("fatal_count", 0),
                    "patch_workflow_hit": patch_workflow_hit_payload,
                    "package_health_repair_result": package_health_repair_result,
                },
            )
            _copy_skill_package(pre_patch_snapshot_dir, skills_dir)
            patch_reverted = True
            skill_fingerprints_after = skill_file_fingerprints(skills_dir / "xlsx")
            package_health_after_effective_path = iter_dir / "package_health_after_rollback.json"
            package_health_after_effective = write_package_health_report(
                skills_dir / "xlsx",
                package_health_after_effective_path,
            )
            patch_output = (
                patch_output.rstrip()
                + "\n\n[PATCH REJECTED] "
                + str(guard_decision.get("reason") or "patch_guard_rejected")
                + "; previous live skill restored."
            )

        if use_anchor_outcomes:
            outcome_rows = build_patch_outcome_records(
                iteration=iter_num,
                overlay_path=patcher_overlay_path,
                diagnoses_path=batch_diagnoses_path,
                changed_files=[] if patch_reverted else changed_files,
                attempted_files=changed_files,
                patch_reverted=patch_reverted,
                rejected_health=package_health_rejected,
                pre_correct=pre_correct,
                batch_size=len(assessments),
                pre_soft_accuracy=pre_soft,
                health_before=package_health_before,
                health_after=package_health_after_effective,
                patch_output=patch_output,
            )
            append_jsonl(anchor_outcomes_path, outcome_rows)
            if evolutionary_search_record:
                repair_outcome_rows = build_evolution_repair_outcome_records(
                    iteration=iter_num,
                    evolution_record=evolutionary_search_record,
                )
                if repair_outcome_rows:
                    append_jsonl(anchor_outcomes_path, repair_outcome_rows)
            refresh_anchor_outcome_context(anchor_outcomes_path, anchor_context_path)

        stage_timing["patch"] = round(time.time() - t_stage, 2)
        stage_costs["patch"] = _cost_delta(cost_before_stage, _cost_snapshot(cost_tracker))
        effective_changed_files = list(guard_decision.get("effective_changed_files") or [])
        patch_result = str(guard_decision.get("status") or "patched")
        external_knowledge_selection_payload = _load_optional_json(
            selected_external_json_path,
        )
        iteration_patch_evidence = {
            "status": patch_result,
            "changed_files": effective_changed_files,
            "attempted_changed_files": changed_files,
            "patch_guard": guard_decision,
            "pre_correct": pre_correct,
            "batch_size": len(assessments),
            "pre_soft_accuracy": round(pre_soft, 4),
            "package_health_before_fatal": package_health_before.get("fatal_count", 0),
            "package_health_attempted_after_fatal": package_health_after.get("fatal_count", 0),
            "package_health_after_fatal": package_health_after_effective.get("fatal_count", 0),
            "package_health_after_warning": package_health_after_effective.get("warning_count", 0),
            "package_health_repair": package_health_repair_result,
        }
        post_patch_batch_hard = None
        post_patch_batch_soft = None
        post_patch_assessments: list[dict[str, Any]] = []
        if _should_run_post_patch_batch_eval(
            use_evolutionary_search=use_evolutionary_search,
            effective_changed_files=effective_changed_files,
            patch_reverted=patch_reverted,
            package_health_after=package_health_after_effective,
        ):
            print(f"\n  ── POST-PATCH BATCH EVAL ──")
            t_post_eval = time.time()
            cost_before_post_eval = _cost_snapshot(cost_tracker)
            post_patch_assessments = await _evaluate_skill_on_tasks(
                task_records=[{"task_id": str(task_id)} for task_id in batch_ids],
                skill_root=skills_dir,
                dataset=dataset,
                data_dir=data_dir,
                id_to_idx=id_to_idx,
                workdir=iter_dir / "post_patch_batch_eval",
                model=model,
                project_root=project_root,
                max_turns=max_turns,
                executor_timeout=executor_timeout,
                semaphore=semaphore,
                cost_tracker=cost_tracker,
                openai_client=openai_client,
                round_num=80 + iter_num,
            )
            if post_patch_assessments:
                parent_hard = (pre_correct / len(assessments)) if assessments else 0.0
                executor_instability: dict[str, Any] = {
                    "initial_unstable_task_ids": _unstable_executor_task_ids(
                        post_patch_assessments,
                    ),
                    "retry_attempted": False,
                    "retry_unstable_task_ids": [],
                    "paired_rerun_attempted": False,
                }
                if executor_instability["initial_unstable_task_ids"]:
                    print(
                        "  [post-patch-guard] retrying unstable executor tasks: "
                        + ", ".join(executor_instability["initial_unstable_task_ids"])
                    )
                    retry_assessments = await _evaluate_skill_on_tasks(
                        task_records=[
                            {"task_id": str(task_id)}
                            for task_id in executor_instability["initial_unstable_task_ids"]
                        ],
                        skill_root=skills_dir,
                        dataset=dataset,
                        data_dir=data_dir,
                        id_to_idx=id_to_idx,
                        workdir=iter_dir / "post_patch_batch_eval_retry",
                        model=model,
                        project_root=project_root,
                        max_turns=max_turns,
                        executor_timeout=executor_timeout,
                        semaphore=semaphore,
                        cost_tracker=cost_tracker,
                        openai_client=openai_client,
                        round_num=90 + iter_num,
                    )
                    executor_instability["retry_attempted"] = True
                    executor_instability["retry_task_ids"] = list(
                        executor_instability["initial_unstable_task_ids"],
                    )
                    executor_instability["retry_result_task_ids"] = [
                        _assessment_task_id(item) for item in retry_assessments
                    ]
                    post_patch_assessments = _merge_retry_assessments(
                        post_patch_assessments,
                        retry_assessments,
                    )
                    executor_instability["retry_unstable_task_ids"] = (
                        _unstable_executor_task_ids(post_patch_assessments)
                    )
                post_patch_score = _score_assessment_batch(post_patch_assessments)
                post_patch_batch_hard = float(post_patch_score["hard"])
                post_patch_batch_soft = float(post_patch_score["soft"])
                iteration_patch_evidence["post_patch_batch_eval"] = {
                    "hard": round(post_patch_batch_hard, 4),
                    "soft": round(post_patch_batch_soft, 4),
                    "correct": post_patch_score["correct"],
                    "total": post_patch_score["total"],
                    "hard_delta": round(
                        post_patch_batch_hard
                        - parent_hard,
                        4,
                    ),
                    "soft_delta": round(post_patch_batch_soft - pre_soft, 4),
                    "executor_instability": executor_instability,
                }
                regression_decision = _post_patch_regression_decision(
                    parent_hard=parent_hard,
                    parent_soft=pre_soft,
                    candidate_hard=post_patch_batch_hard,
                    candidate_soft=post_patch_batch_soft,
                    changed_files=changed_files,
                    executor_instability=executor_instability,
                )
                if (
                    not regression_decision.get("accepted")
                    and (
                        executor_instability["initial_unstable_task_ids"]
                        or executor_instability["retry_unstable_task_ids"]
                    )
                ):
                    print(
                        "  [post-patch-guard] regression overlaps executor "
                        "instability; running paired rerun"
                    )
                    parent_pair_assessments = await _evaluate_skill_on_tasks(
                        task_records=[{"task_id": str(task_id)} for task_id in batch_ids],
                        skill_root=pre_patch_snapshot_dir,
                        dataset=dataset,
                        data_dir=data_dir,
                        id_to_idx=id_to_idx,
                        workdir=iter_dir / "post_patch_parent_paired_rerun",
                        model=model,
                        project_root=project_root,
                        max_turns=max_turns,
                        executor_timeout=executor_timeout,
                        semaphore=semaphore,
                        cost_tracker=cost_tracker,
                        openai_client=openai_client,
                        round_num=100 + iter_num,
                    )
                    candidate_pair_assessments = await _evaluate_skill_on_tasks(
                        task_records=[{"task_id": str(task_id)} for task_id in batch_ids],
                        skill_root=skills_dir,
                        dataset=dataset,
                        data_dir=data_dir,
                        id_to_idx=id_to_idx,
                        workdir=iter_dir / "post_patch_candidate_paired_rerun",
                        model=model,
                        project_root=project_root,
                        max_turns=max_turns,
                        executor_timeout=executor_timeout,
                        semaphore=semaphore,
                        cost_tracker=cost_tracker,
                        openai_client=openai_client,
                        round_num=110 + iter_num,
                    )
                    parent_pair_score = _score_assessment_batch(parent_pair_assessments)
                    candidate_pair_score = _score_assessment_batch(candidate_pair_assessments)
                    parent_primary_score = {
                        "hard": parent_hard,
                        "soft": pre_soft,
                        "correct": pre_correct,
                        "total": len(assessments),
                    }

                    def _score_key(score: dict[str, Any]) -> tuple[float, float]:
                        return (
                            float(score.get("hard") or 0.0),
                            float(score.get("soft") or 0.0),
                        )

                    parent_compare_score = max(
                        [parent_primary_score, parent_pair_score],
                        key=_score_key,
                    )
                    candidate_compare_score = max(
                        [post_patch_score, candidate_pair_score],
                        key=_score_key,
                    )
                    paired_payload = {
                        "parent_primary": parent_primary_score,
                        "candidate_primary": post_patch_score,
                        "parent": parent_pair_score,
                        "candidate": candidate_pair_score,
                        "parent_comparison_score": parent_compare_score,
                        "candidate_comparison_score": candidate_compare_score,
                        "parent_unstable_task_ids": _unstable_executor_task_ids(
                            parent_pair_assessments,
                        ),
                        "candidate_unstable_task_ids": _unstable_executor_task_ids(
                            candidate_pair_assessments,
                        ),
                        "comparison_policy": (
                            "best_observed_parent_vs_best_observed_candidate"
                        ),
                    }
                    executor_instability["paired_rerun_attempted"] = True
                    executor_instability["paired_rerun"] = paired_payload
                    parent_compare_hard = float(parent_compare_score["hard"])
                    parent_compare_soft = float(parent_compare_score["soft"])
                    candidate_compare_hard = float(candidate_compare_score["hard"])
                    candidate_compare_soft = float(candidate_compare_score["soft"])
                    paired_decision = _post_patch_regression_decision(
                        parent_hard=parent_compare_hard,
                        parent_soft=parent_compare_soft,
                        candidate_hard=candidate_compare_hard,
                        candidate_soft=candidate_compare_soft,
                        changed_files=changed_files,
                        executor_instability=executor_instability,
                    )
                    regression_decision = {
                        **paired_decision,
                        "primary_regression_decision": regression_decision,
                        "paired_regression_check": paired_payload,
                    }
                    post_patch_score = candidate_compare_score
                    post_patch_batch_hard = candidate_compare_hard
                    post_patch_batch_soft = candidate_compare_soft
                    iteration_patch_evidence["post_patch_batch_eval"].update(
                        {
                            "hard": round(post_patch_batch_hard, 4),
                            "soft": round(post_patch_batch_soft, 4),
                            "correct": post_patch_score["correct"],
                            "total": post_patch_score["total"],
                            "hard_delta": round(
                                post_patch_batch_hard - parent_compare_hard,
                                4,
                            ),
                            "soft_delta": round(
                                post_patch_batch_soft - parent_compare_soft,
                                4,
                            ),
                            "paired_regression_check": paired_payload,
                            "executor_instability": executor_instability,
                        }
                    )
                if not regression_decision.get("accepted"):
                    print(
                        "  [post-patch-guard] rejecting patch; restoring previous skill "
                        f"(hard_delta={regression_decision['hard_delta']:.4f}, "
                        f"soft_delta={regression_decision['soft_delta']:.4f})"
                    )
                    _write_workspace(
                        iter_dir / "post_patch_regression_rejection.json",
                        regression_decision,
                    )
                    _copy_skill_package(pre_patch_snapshot_dir, skills_dir)
                    patch_reverted = True
                    package_health_rejected = package_health_after_effective
                    package_health_after_effective_path = iter_dir / "package_health_after_post_eval_rollback.json"
                    package_health_after_effective = write_package_health_report(
                        skills_dir / "xlsx",
                        package_health_after_effective_path,
                    )
                    guard_decision = {
                        **guard_decision,
                        **regression_decision,
                        "original_reason": guard_decision.get("reason"),
                        "post_patch_regression": regression_decision,
                    }
                    effective_changed_files = []
                    patch_result = "rejected_post_patch_regression"
                    patch_output = (
                        patch_output.rstrip()
                        + "\n\n[POST-PATCH REGRESSION REJECTED] "
                        + "post-patch batch eval regressed; previous live skill restored."
                    )
                    if use_anchor_outcomes:
                        regression_outcome_rows = build_patch_outcome_records(
                            iteration=iter_num,
                            overlay_path=patcher_overlay_path,
                            diagnoses_path=batch_diagnoses_path,
                            changed_files=[],
                            attempted_files=changed_files,
                            patch_reverted=True,
                            rejected_health=package_health_rejected,
                            pre_correct=pre_correct,
                            batch_size=len(assessments),
                            pre_soft_accuracy=pre_soft,
                            health_before=package_health_before,
                            health_after=package_health_after_effective,
                            patch_output=patch_output,
                        )
                        append_jsonl(anchor_outcomes_path, regression_outcome_rows)
                        refresh_anchor_outcome_context(anchor_outcomes_path, anchor_context_path)
            stage_timing["post_patch_batch_eval"] = round(time.time() - t_post_eval, 2)
            stage_costs["post_patch_batch_eval"] = _cost_delta(
                cost_before_post_eval,
                _cost_snapshot(cost_tracker),
            )
        package_health_regression_kept = bool(
            not patch_reverted
            and int(package_health_after.get("fatal_count", 0) or 0)
            > int(package_health_before.get("fatal_count", 0) or 0)
            and has_fatal_health_issues(package_health_after.get("issues", []))
        )
        external_unit_outcome_record = _record_external_unit_patch_outcomes(
            iteration=iter_num,
            patch_output=patch_output,
            selected_external_json_path=selected_external_json_path,
            external_unit_outcomes_path=external_unit_outcomes_path,
            patch_workflow_hit=patch_workflow_hit_payload,
            changed_files=effective_changed_files,
            patch_result=patch_result,
            pre_correct=pre_correct,
            batch_size=len(assessments),
            pre_soft_accuracy=round(pre_soft, 4),
            package_health_after=package_health_after if patch_reverted else package_health_after_effective,
            candidate_hard=post_patch_batch_hard,
            candidate_soft=post_patch_batch_soft,
        )
        _write_workspace(
            iter_dir / "external_unit_outcome_record.json",
            external_unit_outcome_record,
        )

        current_skill_hard = pre_correct / len(assessments) if assessments else 0.0
        current_skill_soft = pre_soft
        current_skill_score_source = "pre_patch_batch_unscored_after_patch"
        current_skill_score_is_comparable = False
        if evolutionary_search_record:
            current_skill_hard = float(
                evolutionary_search_record.get("selected_hard")
                if evolutionary_search_record.get("selected_hard") is not None
                else current_skill_hard
            )
            current_skill_soft = float(
                evolutionary_search_record.get("selected_soft")
                if evolutionary_search_record.get("selected_soft") is not None
                else current_skill_soft
            )
            current_skill_score_source = (
                "evolutionary_search:"
                f"{evolutionary_search_record.get('selected_source', 'unknown')}"
            )
            current_skill_score_is_comparable = True
        elif not effective_changed_files:
            current_skill_score_source = "unchanged_pre_patch_batch"
            current_skill_score_is_comparable = True
        elif post_patch_batch_hard is not None and post_patch_batch_soft is not None:
            current_skill_hard = float(post_patch_batch_hard)
            current_skill_soft = float(post_patch_batch_soft)
            current_skill_score_source = "post_patch_batch_eval"
            current_skill_score_is_comparable = True
        best_skill_updated = False
        if current_skill_score_is_comparable:
            best_skill_record, best_skill_updated = _maybe_update_best_skill(
                skills_dir=skills_dir,
                best_root=best_skill_root,
                record_path=best_skill_record_path,
                current_record=best_skill_record,
                iteration=iter_num,
                hard=current_skill_hard,
                soft=current_skill_soft,
                source=current_skill_score_source,
                batch_ids=batch_ids,
                package_health_path=package_health_after_effective_path,
            )

        # ── MOMENTUM bootstrap (post-patch, iter_1 only) ──
        # Initializes momentum_memory.md so iter_2's pre-patch momentum has
        # a non-empty pattern record to read. The agent reads the post-patch
        # skill so it can label skill coverage for iter_1's patches.
        if iter_num == 1:
            print(f"\n  ── MOMENTUM bootstrap ──")
            t_stage = time.time()
            cost_before_stage = _cost_snapshot(cost_tracker)

            momentum_record_path = iter_dir / "momentum_memory.md"
            momentum_overlay_path = iter_dir / "momentum_overlay.md"
            await run_momentum(
                diagnoses_path=batch_diagnoses_path,
                previous_record_path=momentum_initial_path,
                skills_dir=skills_dir,
                record_output_path=momentum_record_path,
                overlay_output_path=momentum_overlay_path,
                model=model,
                project_root=project_root,
                cost_tracker=cost_tracker,
                iter_dir=iter_dir,
                iter_num=iter_num,
                meta_skill_path=meta_skill_path,
                package_health_report_path=package_health_after_effective_path.with_suffix(".md"),
                anchor_outcome_context_path=anchor_context_path if use_anchor_outcomes else None,
            )

            stage_timing["momentum_bootstrap"] = round(time.time() - t_stage, 2)
            stage_costs["momentum_bootstrap"] = _cost_delta(cost_before_stage, _cost_snapshot(cost_tracker))
            patcher_memory_path = momentum_record_path
            patcher_overlay_path = momentum_overlay_path

        # ── PATCHER-ONLY META SKILL UPDATE (optional, optimizer-side only) ──
        meta_update_enabled = (
            patcher_meta_skill_path is not None
            and meta_skill_update_every
            and int(meta_skill_update_every) > 0
        )
        meta_update_triggered, meta_update_trigger = (
            _patcher_meta_skill_update_trigger(evolutionary_search_record)
        )
        if evolutionary_search_record and patch_reverted:
            meta_update_triggered = False
            meta_update_trigger = {
                **meta_update_trigger,
                "patch_reverted": True,
                "reason": "patch_reverted",
            }
        elif evolutionary_search_record and not effective_changed_files:
            meta_update_triggered = False
            meta_update_trigger = {
                **meta_update_trigger,
                "changed_file_count": 0,
                "reason": "no_changed_files",
            }
        if (
            meta_update_enabled
            and not meta_update_triggered
            and not evolutionary_search_record
        ):
            meta_update_triggered, meta_update_trigger = (
                _patcher_meta_skill_update_trigger_from_patch_evidence(
                    patch_result=patch_result,
                    changed_files=effective_changed_files,
                    pre_correct=pre_correct,
                    batch_size=len(assessments),
                    pre_soft_accuracy=pre_soft,
                    candidate_hard=post_patch_batch_hard,
                    candidate_soft=post_patch_batch_soft,
                    package_health_before=package_health_before,
                    package_health_after=package_health_after_effective,
                    patch_reverted=patch_reverted,
                    workflow_hit=patch_workflow_hit_payload,
                )
            )
        if meta_update_enabled and not meta_update_triggered:
            patcher_meta_update_record = {
                "status": "skipped_no_parent_improvement",
                **meta_update_trigger,
            }
        if meta_update_enabled and meta_update_triggered:
            print(f"\n  ── PATCHER META SKILL ──")
            t_stage = time.time()
            cost_before_stage = _cost_snapshot(cost_tracker)
            window_start = iter_num
            window_dir = meta_root / f"window_{window_start:04d}"
            window_start_skill = _ensure_window_start_skill(
                train_dir=output_dir,
                skills_dir=skills_dir,
                window_dir=window_dir,
                window_start_iteration=window_start,
                current_iteration=iter_num,
            )
            window_output = window_dir / "patcher_meta_skill.md"
            window_report = window_dir / "patcher_meta_skill.json"
            comparison_json = window_dir / "comparison_pairs.json"
            comparison_md = window_dir / "comparison_pairs.md"
            canonical_patcher_meta = meta_root / "patcher_meta_skill.md"

            if window_output.exists() and window_report.exists():
                shutil.copy2(window_output, canonical_patcher_meta)
                patcher_meta_skill_path = canonical_patcher_meta
                patcher_meta_update_record = {
                    "status": "skipped_existing",
                    "window": str(window_dir),
                    "output_path": str(window_output),
                    "canonical_path": str(canonical_patcher_meta),
                    **meta_update_trigger,
                }
            else:
                selected_tasks = select_meta_skill_comparison_tasks(
                    output_dir,
                    window_start_iteration=window_start,
                    window_end_iteration=iter_num,
                    max_items=meta_skill_comparison_max_items,
                )
                (window_dir / "selected_comparison_tasks.json").write_text(
                    json.dumps(selected_tasks, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                if selected_tasks:
                    print(
                        "  [patcher-meta] comparing window-start/current skill "
                        f"on {len(selected_tasks)} tasks"
                    )
                    prev_assessments = await _evaluate_skill_on_tasks(
                        task_records=selected_tasks,
                        skill_root=window_start_skill,
                        dataset=dataset,
                        data_dir=data_dir,
                        id_to_idx=id_to_idx,
                        workdir=window_dir / "comparison_prev",
                        model=model,
                        project_root=project_root,
                        max_turns=max_turns,
                        executor_timeout=executor_timeout,
                        semaphore=semaphore,
                        cost_tracker=cost_tracker,
                        openai_client=openai_client,
                        round_num=90,
                    )
                    curr_assessments = await _evaluate_skill_on_tasks(
                        task_records=selected_tasks,
                        skill_root=skills_dir,
                        dataset=dataset,
                        data_dir=data_dir,
                        id_to_idx=id_to_idx,
                        workdir=window_dir / "comparison_curr",
                        model=model,
                        project_root=project_root,
                        max_turns=max_turns,
                        executor_timeout=executor_timeout,
                        semaphore=semaphore,
                        cost_tracker=cost_tracker,
                        openai_client=openai_client,
                        round_num=91,
                    )
                    pairs = build_meta_skill_comparison_pairs(
                        selected_tasks=selected_tasks,
                        previous_assessments=prev_assessments,
                        current_assessments=curr_assessments,
                    )
                else:
                    pairs = []
                write_meta_skill_comparison_artifacts(
                    selected_tasks=selected_tasks,
                    pairs=pairs,
                    json_path=comparison_json,
                    md_path=comparison_md,
                )
                external_unit_context_path = None
                if external_unit_outcomes_path.exists():
                    external_unit_context_path = write_external_unit_outcome_context(
                        external_unit_outcomes_path,
                        window_dir / "external_unit_outcome_context.md",
                    )
                compact_update_context = write_patcher_meta_update_context(
                    output_path=window_dir / "patcher_meta_update_context.md",
                    max_chars=meta_skill_trace_max_chars,
                    sections=[
                        ("Comparison Pairs", comparison_md),
                        ("Comparison Pairs JSON", comparison_json),
                        ("Recent Batch Diagnoses", batch_diagnoses_path),
                        ("Momentum Memory", patcher_memory_path),
                        ("Momentum Overlay", patcher_overlay_path),
                        ("Package Health", package_health_after_effective_path.with_suffix(".md")),
                        ("Anchor Outcome Context", anchor_context_path if use_anchor_outcomes else None),
                        ("Final/Heldout Regression Bank", active_regression_context_path),
                        ("External Unit Outcome Memory", external_unit_context_path),
                    ],
                )
                if pairs:
                    updated_path = await run_patcher_meta_skill_update(
                        previous_meta_skill_path=patcher_meta_skill_path,
                        output_path=window_output,
                        report_path=window_report,
                        iter_dir=iter_dir,
                        skills_dir=skills_dir,
                        model=model,
                        project_root=project_root,
                        cost_tracker=cost_tracker,
                        comparison_pairs_path=comparison_md,
                        comparison_pairs_json_path=comparison_json,
                        compact_update_context_path=compact_update_context,
                        batch_diagnoses_path=batch_diagnoses_path,
                        momentum_memory_path=patcher_memory_path,
                        momentum_overlay_path=patcher_overlay_path,
                        package_health_report_path=package_health_after_effective_path.with_suffix(".md"),
                        anchor_outcome_context_path=anchor_context_path if use_anchor_outcomes else None,
                        regression_bank_context_path=active_regression_context_path,
                        external_unit_outcome_context_path=external_unit_context_path,
                    )
                    canonical_patcher_meta.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(updated_path, canonical_patcher_meta)
                    patcher_meta_skill_path = canonical_patcher_meta
                    update_status = "updated"
                else:
                    canonical_patcher_meta.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(patcher_meta_skill_path, window_output)
                    if not canonical_patcher_meta.exists():
                        shutil.copy2(window_output, canonical_patcher_meta)
                    window_report.write_text(
                        json.dumps(
                            {
                                "status": "skipped_no_comparable_pairs",
                                "fallback_used": True,
                                "model": model,
                                "output_path": str(window_output),
                                "previous_meta_skill_path": str(patcher_meta_skill_path),
                                "comparison_pairs_path": str(comparison_md),
                                "error": "",
                            },
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                    update_status = "skipped_no_comparable_pairs"

                patcher_meta_update_record = {
                    "status": update_status,
                    "window": str(window_dir),
                    **meta_update_trigger,
                    "selected_task_count": len(selected_tasks),
                    "comparison_pair_count": len(pairs),
                    "comparison_pairs_path": str(comparison_json),
                    "compact_update_context_path": str(compact_update_context),
                    "output_path": str(window_output if window_output.exists() else canonical_patcher_meta),
                    "canonical_path": str(canonical_patcher_meta),
                    "trace_max_chars": meta_skill_trace_max_chars,
                }

            stage_timing["patcher_meta_skill"] = round(time.time() - t_stage, 2)
            stage_costs["patcher_meta_skill"] = _cost_delta(cost_before_stage, _cost_snapshot(cost_tracker))

        # ── Record the patched outcome (pre-execution accuracy) ──
        print(f"\n  ── PATCHED (pre correct: {pre_correct}/{len(assessments)}, "
              f"soft: {pre_soft:.1%}) ──")

        # Record iteration result with full cost/timing details
        iter_duration = round(time.time() - t_iter, 2)
        iter_cost = _cost_delta(iter_cost_before, _cost_snapshot(cost_tracker))

        iter_result = {
            "iteration": iter_num,
            "batch": batch_ids,
            "result": patch_result,
            "changed_files": effective_changed_files,
            "attempted_changed_files": changed_files,
            "n_failed": n_failed,
            "n_contrastive": n_contrastive,
            "pre_correct": pre_correct,
            "pre_soft_accuracy": round(pre_soft, 4),
            "seed_outcomes": {
                a["id"]: {
                    "pre_correct": a["is_correct"],
                    "pre_accuracy": a["accuracy"]["accuracy"],
                    "pre_match_count": a["accuracy"]["match_count"],
                    "pre_total_count": a["accuracy"]["total_count"],
                }
                for a in assessments
            },
            "duration_s": iter_duration,
            "cost": iter_cost,
            "stage_timing": stage_timing,
            "stage_costs": stage_costs,
            "package_health": {
                "before": str(package_health_before_path),
                "after": str(package_health_after_effective_path),
                "before_fatal": package_health_before.get("fatal_count", 0),
                "after_fatal": package_health_after_effective.get("fatal_count", 0),
                "attempted_after": str(package_health_after_path),
                "attempted_after_fatal": package_health_after.get("fatal_count", 0),
                "patch_reverted": patch_reverted,
                "fatal_regression_kept": package_health_regression_kept,
                "patch_guard": guard_decision,
                "repair": package_health_repair_result,
            },
            "current_skill_score": {
                "hard": round(float(current_skill_hard), 4),
                "soft": round(float(current_skill_soft), 4),
                "source": current_skill_score_source,
                "comparable_for_best": current_skill_score_is_comparable,
            },
            "best_skill": {
                "updated": best_skill_updated,
                "record_path": str(best_skill_record_path),
                "skill_dir": str(best_skill_root / "xlsx"),
                "hard": best_skill_record.get("hard"),
                "soft": best_skill_record.get("soft"),
                "source": best_skill_record.get("source", ""),
                "iteration": best_skill_record.get("iteration"),
            },
            "anchor_outcome_memory": {
                "path": str(anchor_outcomes_path) if use_anchor_outcomes else "",
                "context_path": str(anchor_context_path) if use_anchor_outcomes else "",
            },
            "meta_skill_path": str(meta_skill_path) if meta_skill_path else "",
            "patcher_meta_skill_path": str(patcher_meta_skill_path) if patcher_meta_skill_path else "",
            "patcher_meta_skill_update": patcher_meta_update_record or {},
            "evolutionary_search": evolutionary_search_record or {},
            "pattern_backlog": {
                "path": str(pattern_backlog_path),
                "context_path": str(
                    iter_dir / "evolutionary_search" / "pattern_backlog.md"
                ),
            },
        }
        _attach_external_unit_outcomes_to_iter_result(
            iter_result,
            external_unit_outcome_record,
        )
        results["iterations"].append(iter_result)
        results["cumulative_cost"] = _cost_snapshot(cost_tracker)
        _write_workspace(output_dir / "training_results.json", results)

        # Log iteration summary
        _log_iteration(output_dir / "iteration_log.md", iter_num, iter_result, assessments, diagnoses)

        # Per-iteration markdown one-pager for quick eyeballing
        _write_iter_summary(iter_dir / "summary.md", iter_num, iter_result, diagnoses)

        # Interactive pause
        if interactive:
            try:
                user_input = input(
                    "\n  Press Enter to continue, or type 'stop' to stop training: "
                ).strip().lower()
                if user_input == "stop":
                    print("  Stopping training (user requested).")
                    break
            except EOFError:
                break

    # Save final skill
    if results.get("status") != "provider_blocked":
        results["status"] = "completed"
    results["cost"] = cost_tracker.to_dict()
    _write_workspace(output_dir / "training_results.json", results)

    # Final test uses the last live/current skill. The highest-scoring historical
    # best remains recorded separately for analysis and possible manual compare.
    results["final_skill"] = _save_final_skill_snapshot(
        skills_dir=skills_dir,
        output_dir=output_dir,
        best_skill_record_path=best_skill_record_path,
        best_skill_record=best_skill_record,
    )
    _write_workspace(output_dir / "training_results.json", results)

    print(f"\n{'=' * 60}")
    print(f"  Training complete")
    print(f"  Final skill: {results['final_skill']['path']}")
    print(f"  Best skill record: {best_skill_record_path}")
    print(f"  Cost:\n{cost_tracker.summary()}")
    print(f"{'=' * 60}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Iteration log
# ═══════════════════════════════════════════════════════════════════════════

def _log_iteration(
    log_path: Path,
    iter_num: int,
    iter_result: dict,
    assessments: list[dict],
    diagnoses: list[dict],
):
    """Append an iteration summary to the human-readable iteration log."""
    lines = []
    if iter_num == 1:
        lines.append("# Iteration Log\n")

    lines.append(f"\n## Iteration {iter_num}\n")
    lines.append(f"**Batch**: {iter_result['batch']}")
    lines.append(f"**Result**: {iter_result['result']} "
                 f"(correct: {iter_result.get('pre_correct', '?')}, "
                 f"soft: {iter_result.get('pre_soft_accuracy', '?')})\n")

    if diagnoses:
        lines.append("### Diagnoses")
        for d in diagnoses:
            label = ""
            for line in d["diagnosis"].split("\n"):
                if line.strip().startswith("LABEL:"):
                    label = line.strip().replace("LABEL:", "").strip()
                    break
            lines.append(f"- **{d['id']}** ({d['type']}): {label}")
        lines.append("")

    lines.append("### Seed Outcomes")
    for a in assessments:
        acc = a["accuracy"]
        lines.append(
            f"- {a['id']}: "
            f"{acc['accuracy']:.1%} ({acc['match_count']}/{acc['total_count']}) "
            f"[{iter_result['result'].lower()}]"
        )
    lines.append("")

    mode = "a" if iter_num > 1 else "w"
    with open(log_path, mode, encoding="utf-8") as f:
        f.write("\n".join(lines))


# ═══════════════════════════════════════════════════════════════════════════
# Per-iteration summary (markdown one-pager)
# ═══════════════════════════════════════════════════════════════════════════

def _extract_label(diagnosis_text: str) -> str:
    for line in diagnosis_text.split("\n"):
        if line.strip().startswith("LABEL:"):
            return line.strip().replace("LABEL:", "").strip()
    return ""


def _write_iter_summary(
    summary_path: Path,
    iter_num: int,
    iter_result: dict,
    diagnoses: list[dict],
) -> None:
    """Per-iteration one-pager for fast eyeballing."""
    timings = iter_result.get("stage_timing", {})
    costs = iter_result.get("stage_costs", {})
    lines = [
        f"# Iteration {iter_num}\n",
        f"- Batch: `{iter_result['batch']}`",
        f"- Result: **{iter_result['result']}**",
        f"- Correct: {iter_result.get('pre_correct', '?')}",
        f"- Soft acc: {iter_result.get('pre_soft_accuracy', '?')}",
        f"- Duration: {iter_result.get('duration_s', '?')}s",
        "",
        "## Stage timing (s)",
    ]
    for k, v in timings.items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Stage cost")
    for k, v in costs.items():
        c = v.get("cost") if isinstance(v, dict) else None
        lines.append(f"- {k}: ${c}")
    lines.append("")
    if diagnoses:
        lines.append("## Diagnosis labels")
        for d in diagnoses:
            lines.append(f"- {d['id']} ({d['type']}): {_extract_label(d['diagnosis'])}")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="SkillGrad training loop: executor -> diagnoser -> momentum -> patcher.")
    parser.add_argument("--data-dir", required=True, help="Path to SpreadsheetBench dataset")
    parser.add_argument("--skills-dir", default="seeds", help="Directory containing the bootstrap skill (expects <skills-dir>/xlsx/SKILL.md).")
    parser.add_argument("--results-root", default="results",
                        help="Root for splits/, base_trajectories/, runs/, manifest.json")
    parser.add_argument("--base-trajectories-dir", default=None,
                        help="Override for the base-trajectories cache directory. "
                             "Default: layout-derived "
                             "results/base_trajectories/master_<M>_heldout_<H>/<model>/. "
                             "Use this when the same --model was used to collect "
                             "multiple base runs (e.g. different initial skills) "
                             "and you need to point training at a specific one.")
    # Identity
    parser.add_argument("--method", default="skillgrad",
                        help="Tag used as the run_id prefix. Default: skillgrad.")
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--config-tag", default=None,
                        help="Optional suffix appended to run_id so multiple "
                             "runs with the same method+model do not collide.")
    # Seeds
    parser.add_argument("--master-seed", type=int, default=0)
    parser.add_argument("--heldout-seed", type=int, default=42)
    parser.add_argument("--training-seed", type=int, default=0)
    # Hyperparams
    parser.add_argument("--n-train", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-schedule",
                        choices=["epoch", "fixed-updates"],
                        default="epoch",
                        help="'epoch' (default) chunks the selected train set "
                             "once. 'fixed-updates' keeps the selected "
                             "n_train pool fixed, cycles through reshuffled "
                             "epochs as needed, and emits exactly "
                             "--n-iterations full batches.")
    parser.add_argument("--n-iterations", type=int, default=None,
                        help="Required with --batch-schedule fixed-updates. "
                             "Useful for fixed update-budget ablations.")
    parser.add_argument("--batch-seed", type=int, default=None,
                        help="Optional seed for reshuffling later epochs in "
                             "fixed-updates. Defaults to --training-seed.")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument(
        "--executor-timeout",
        type=int,
        default=600,
        help="Wall-clock timeout in seconds for each executor rollout.",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--start-iteration", type=int, default=1)
    parser.add_argument("--use-external-bootstrap", action="store_true",
                        help="Build the run's initial skill/meta skill from an external high-quality skill corpus.")
    parser.add_argument("--external-skill-corpus",
                        default=None,
                        help="Directory containing downloaded high-quality skills for bootstrap. "
                             "Required with --use-external-bootstrap.")
    parser.add_argument("--external-bootstrap-force", action="store_true",
                        help="Rebuild run-local external bootstrap artifacts even if they already exist.")
    parser.add_argument("--external-bootstrap-max-references", type=int, default=6)
    parser.add_argument("--external-bootstrap-max-knowledge-anchors", type=int, default=32)
    parser.add_argument("--external-bootstrap-max-units-per-anchor", type=int, default=32)
    parser.add_argument("--no-external-meta-synthesis", action="store_true",
                        help="Disable the LLM meta-skill synthesis stage inside external bootstrap.")
    parser.add_argument("--external-meta-synthesis-model", default=None,
                        help="Optional model override for external meta-skill synthesis. Defaults to --model.")
    parser.add_argument("--dynamic-external-units", action="store_true",
                        help="Dynamically extract source-backed external units for missing pattern anchors. Requires --use-external-bootstrap.")
    parser.add_argument("--dynamic-external-min-units", type=int, default=2,
                        help="Minimum selected external units before dynamic extraction is skipped.")
    parser.add_argument("--dynamic-external-min-confidence", type=float, default=0.6,
                        help="Minimum selected unit confidence before dynamic extraction is triggered.")
    parser.add_argument("--dynamic-external-max-new-units-per-target", type=int, default=5,
                        help="Maximum dynamic external units to extract for one ES target.")
    parser.add_argument("--dynamic-external-min-relevance", type=int, default=3,
                        help="Minimum weighted query-term hits required for a dynamic unit candidate.")
    parser.add_argument("--no-meta-skill", action="store_true",
                        help="Disable optimizer-side meta skill context.")
    parser.add_argument("--initial-meta-skill", default="spreadsheetbench",
                        help="Initial meta skill seed name or path.")
    parser.add_argument("--meta-skill-update-every", type=int, default=DEFAULT_META_SKILL_UPDATE_EVERY,
                        help="Compatibility switch for patcher-only meta skill auto-update. Positive values enable event-triggered updates when the selected skill beats the parent; 0 keeps only the initial policy context.")
    parser.add_argument("--meta-skill-comparison-max-items", type=int, default=40,
                        help="Maximum rollout tasks from an update window to use for patcher meta-skill comparison.")
    parser.add_argument("--meta-skill-trace-max-chars", type=int, default=12000,
                        help="Character budget for compact meta-skill update trace/context artifacts.")
    parser.add_argument("--no-anchor-outcomes", action="store_true",
                        help="Disable anchor-level patch outcome memory.")
    parser.add_argument("--use-evolutionary-search", dest="use_evolutionary_search",
                        action="store_true", default=False,
                        help="Enable SkillOptES-style pattern candidate search before accepting a patch. Disabled by default.")
    parser.add_argument("--no-evolutionary-search", dest="use_evolutionary_search",
                        action="store_false",
                        help="Use the default single in-place patcher update without evolutionary candidate search.")
    parser.add_argument("--evolutionary-max-patterns", type=int, default=0,
                        help=(
                            "Deprecated compatibility flag. Evolutionary search now "
                            "generates one sequential candidate for every extracted "
                            "diagnosis pattern."
                        ))
    parser.add_argument("--evolutionary-survivor-top-k", type=int, default=2,
                        help="Number of scored candidates kept for survivor merge.")
    parser.add_argument("--evolutionary-survivor-min-parent-delta", type=float, default=0.0,
                        help="Minimum hard-score delta over the parent batch score for candidate survival.")
    args = parser.parse_args()
    if args.use_external_bootstrap and not args.external_skill_corpus:
        parser.error(
            "--external-skill-corpus is required with --use-external-bootstrap"
        )

    results_root = Path(args.results_root)
    data_dir = Path(args.data_dir)

    # ── Resolve canonical paths via data/layout.py ────────────────────────
    split_dir = splits_dir_for(results_root, args.master_seed, args.heldout_seed)
    normalized_dir = normalized_dir_for(results_root)
    base_traj_dir = base_trajectories_dir_for(
        results_root, args.master_seed, args.heldout_seed, args.model,
    )
    if args.base_trajectories_dir:
        base_traj_dir = Path(args.base_trajectories_dir).resolve()
        print(f"Base-trajectories override: {base_traj_dir}")

    # ── Ensure split exists (master+heldout-seed-keyed, shared) ───────────
    split_path = split_dir / "split.json"
    if not split_path.exists():
        print(f"Creating canonical split at {split_dir}...")
        create_split(
            data_dir, split_dir,
            master_seed=args.master_seed,
            heldout_seed=args.heldout_seed,
            normalized_dir=normalized_dir,
        )
    split = load_split(split_dir)
    print(f"Split (master={args.master_seed}, heldout={args.heldout_seed}): "
          f"{split['n_evolution']} evolution, {split['n_test']} test")

    # ── Failure ids (depends on master+heldout+model — base trajectories) ─
    failures_path = base_traj_dir / "failure_ids.json"
    if not failures_path.exists():
        if not base_traj_dir.exists():
            raise FileNotFoundError(
                f"Base trajectories not found at {base_traj_dir}. "
                "Run scripts/base_traj.sh first with the same "
                f"--master-seed {args.master_seed} --heldout-seed "
                f"{args.heldout_seed} --model {args.model}."
            )
        missing_assessments = [
            str(task_id)
            for task_id in split["evolution_ids"]
            if not (base_traj_dir / str(task_id) / "assessment.json").exists()
        ]
        if missing_assessments:
            raise RuntimeError(
                "Base trajectories are incomplete; refusing to build a failure "
                "pool from missing assessments because provider/runtime misses "
                "would be treated as skill failures. Resume base-trajectories "
                f"first. Missing count={len(missing_assessments)}; first="
                f"{missing_assessments[:10]}"
            )
        failure_ids, success_ids = identify_failures(base_traj_dir, split["evolution_ids"])
        _write_workspace(failures_path, {"failure_ids": failure_ids, "success_ids": success_ids})
    else:
        failure_ids = json.loads(failures_path.read_text(encoding="utf-8"))["failure_ids"]
    print(f"Loaded {len(failure_ids)} failure IDs from {base_traj_dir}")

    # ── Build training set (training-seed varies; selects 40 of failures) ─
    if args.batch_schedule == "fixed-updates":
        if args.n_iterations is None:
            parser.error("--n-iterations is required for --batch-schedule fixed-updates")
        training_config = build_fixed_update_training_set(
            failure_ids=failure_ids,
            training_seed=args.training_seed,
            n_train=args.n_train,
            batch_size=args.batch_size,
            n_iterations=args.n_iterations,
            batch_seed=args.batch_seed,
        )
    else:
        if args.n_iterations is not None:
            parser.error("--n-iterations requires --batch-schedule fixed-updates")
        if args.batch_seed is not None:
            parser.error("--batch-seed requires --batch-schedule fixed-updates")
        training_config = build_training_set(
            failure_ids, args.training_seed, args.n_train, args.batch_size,
        )
    training_config.update({
        "model": args.model,
        "max_turns": args.max_turns,
        "executor_timeout": args.executor_timeout,
        "concurrency": args.concurrency,
    })

    # ── Construct run identity & run directory ────────────────────────────
    run_id = run_id_for(
        method=args.method,
        model=args.model,
        config_tag=args.config_tag,
    )
    run_dir = run_dir_for(results_root, run_id)
    train_dir = run_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    _write_workspace(train_dir / "train_set.json", training_config)
    print(f"Run id: {run_id}")
    print(f"Run dir: {run_dir}")

    # ── Write run config.json (full source of truth) ──────────────────────
    started_at = datetime.now(timezone.utc).isoformat()
    config_payload = {
        "run_id": run_id,
        "method": args.method,
        "model": args.model,
        "config_tag": args.config_tag,
        "seeds": {
            "master_seed": args.master_seed,
            "heldout_seed": args.heldout_seed,
            "training_seed": args.training_seed,
        },
        "split_path": str(split_path),
        "base_trajectories_path": str(base_traj_dir),
        "training_config": {
            "n_train": args.n_train,
            "batch_size": args.batch_size,
            "batch_schedule": args.batch_schedule,
            "n_iterations": args.n_iterations,
            "batch_seed": args.batch_seed,
            "max_turns": args.max_turns,
            "executor_timeout": args.executor_timeout,
            "concurrency": args.concurrency,
            "use_external_bootstrap": args.use_external_bootstrap,
            "external_skill_corpus": args.external_skill_corpus,
            "external_bootstrap_max_references": args.external_bootstrap_max_references,
            "external_bootstrap_max_knowledge_anchors": args.external_bootstrap_max_knowledge_anchors,
            "external_bootstrap_max_units_per_anchor": args.external_bootstrap_max_units_per_anchor,
            "use_external_meta_synthesis": (
                args.use_external_bootstrap
                and not args.no_meta_skill
                and not args.no_external_meta_synthesis
            ),
            "external_meta_synthesis_model": args.external_meta_synthesis_model or args.model,
            "dynamic_external_units": bool(
                args.dynamic_external_units and args.use_external_bootstrap
            ),
            "dynamic_external_min_units": args.dynamic_external_min_units,
            "dynamic_external_min_confidence": args.dynamic_external_min_confidence,
            "dynamic_external_max_new_units_per_target": args.dynamic_external_max_new_units_per_target,
            "dynamic_external_min_relevance": args.dynamic_external_min_relevance,
            "use_meta_skill": not args.no_meta_skill,
            "initial_meta_skill": args.initial_meta_skill,
            "meta_skill_update_every": args.meta_skill_update_every,
            "meta_skill_update_scope": "patcher_only",
            "meta_skill_update_trigger": "effective_patch_improves_parent_batch",
            "meta_skill_comparison_max_items": args.meta_skill_comparison_max_items,
            "meta_skill_trace_max_chars": args.meta_skill_trace_max_chars,
            "use_anchor_outcomes": not args.no_anchor_outcomes,
            "use_evolutionary_search": args.use_evolutionary_search,
            "evolutionary_candidate_generation_mode": "one_candidate_per_pattern_sequential",
            "evolutionary_pattern_backlog": {
                "enabled": args.use_evolutionary_search,
                "min_total_targets": 3,
                "max_added_targets": 3,
                "scope": "cross_step_failure_success_package_patterns",
            },
            "evolutionary_max_patterns": 0,
            "evolutionary_max_patterns_requested": args.evolutionary_max_patterns,
            "evolutionary_survivor_top_k": args.evolutionary_survivor_top_k,
            "evolutionary_survivor_min_parent_delta": args.evolutionary_survivor_min_parent_delta,
        },
        "started": started_at,
        "status": "running",
    }
    _write_workspace(run_dir / "config.json", config_payload)
    manifest_upsert(results_root, run_dir)

    # ── Optional external-skill bootstrap ────────────────────────────────
    bootstrap_skill_source = Path(args.skills_dir)
    external_context_path = None
    external_knowledge_index_path = None
    external_meta_seed_path = None
    if args.use_external_bootstrap:
        external_dir = run_dir / "external_skills"
        external_meta_synthesis_model = None
        if not args.no_meta_skill and not args.no_external_meta_synthesis:
            external_meta_synthesis_model = args.external_meta_synthesis_model or args.model
        external_meta_cost_tracker = (
            CostTracker(external_meta_synthesis_model)
            if external_meta_synthesis_model
            else None
        )
        report = build_external_bootstrap(
            corpus_dir=Path(args.external_skill_corpus),
            output_dir=external_dir,
            max_references=args.external_bootstrap_max_references,
            max_knowledge_anchors=args.external_bootstrap_max_knowledge_anchors,
            max_units_per_anchor=args.external_bootstrap_max_units_per_anchor,
            force=args.external_bootstrap_force,
            meta_synthesis_model=external_meta_synthesis_model,
            project_root=Path(".").resolve(),
            cost_tracker=external_meta_cost_tracker,
        )
        bootstrap_skill_source = external_dir / "initial_skill"
        external_context_path = external_dir / "external_knowledge_context.md"
        external_knowledge_index_path = external_dir / "knowledge_index.json"
        external_meta_seed_path = external_dir / "initial_meta_skill.md"
        config_payload["external_bootstrap"] = report.to_dict()
        _write_workspace(run_dir / "config.json", config_payload)
        print(f"External bootstrap skill: {bootstrap_skill_source}")

    # ── Stage the bootstrap skill into run_dir/skills/xlsx/ ───────────────
    skills_work_dir = run_dir / "skills"
    if not (skills_work_dir / "xlsx" / "SKILL.md").exists():
        base_skill_dir = bootstrap_skill_source
        skill_dest = skills_work_dir / "xlsx"
        if skill_dest.exists():
            shutil.rmtree(skill_dest)
        shutil.copytree(base_skill_dir / "xlsx", skill_dest)
        print(f"Copied base skill to {skills_work_dir}")

    # ── Optimizer-side meta skill seed ───────────────────────────────────
    meta_skill_path = None
    if not args.no_meta_skill:
        canonical_meta = run_dir / "meta_skill" / "meta_skill.md"
        if canonical_meta.exists():
            meta_skill_path = canonical_meta
        elif external_meta_seed_path is not None and external_meta_seed_path.exists():
            canonical_meta.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(external_meta_seed_path, canonical_meta)
            meta_skill_path = canonical_meta
        else:
            meta_skill_path = ensure_initial_meta_skill(
                run_dir,
                seed_name=args.initial_meta_skill,
            )
        if meta_skill_path:
            print(f"Meta skill: {meta_skill_path}")

    # ── Run training; write artifacts under run_dir/train/ ────────────────
    t_start = time.time()
    results = None
    final_status = "interrupted"
    try:
        results = asyncio.run(run_training(
            data_dir=normalized_dir,
            skills_dir=skills_work_dir,
            model=args.model,
            project_root=Path(".").resolve(),
            output_dir=train_dir,
            base_trajectories_dir=base_traj_dir,
            training_config=training_config,
            max_turns=args.max_turns,
            executor_timeout=args.executor_timeout,
            concurrency=args.concurrency,
            interactive=args.interactive,
            start_iteration=args.start_iteration,
            meta_skill_path=meta_skill_path,
            meta_skill_update_every=args.meta_skill_update_every,
            meta_skill_comparison_max_items=args.meta_skill_comparison_max_items,
            meta_skill_trace_max_chars=args.meta_skill_trace_max_chars,
            use_anchor_outcomes=not args.no_anchor_outcomes,
            external_knowledge_context_path=external_context_path if external_context_path and external_context_path.exists() else None,
            external_knowledge_index_path=external_knowledge_index_path if external_knowledge_index_path and external_knowledge_index_path.exists() else None,
            use_evolutionary_search=args.use_evolutionary_search,
            evolutionary_max_patterns=args.evolutionary_max_patterns,
            evolutionary_survivor_top_k=args.evolutionary_survivor_top_k,
            evolutionary_survivor_min_parent_delta=args.evolutionary_survivor_min_parent_delta,
            external_skill_corpus_path=(
                Path(args.external_skill_corpus)
                if args.dynamic_external_units and args.use_external_bootstrap
                else None
            ),
            dynamic_external_units=bool(
                args.dynamic_external_units and args.use_external_bootstrap
            ),
            dynamic_external_min_units=args.dynamic_external_min_units,
            dynamic_external_min_confidence=args.dynamic_external_min_confidence,
            dynamic_external_max_new_units_per_target=args.dynamic_external_max_new_units_per_target,
            dynamic_external_min_relevance=args.dynamic_external_min_relevance,
        ))
        final_status = str(results.get("status") or "completed")
    except KeyboardInterrupt:
        final_status = "interrupted"
        raise
    except Exception as exc:
        final_status = f"failed: {exc}"
        raise
    finally:
        # ── Update config.json + manifest with metrics ────────────────────
        config_payload = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        config_payload["status"] = final_status
        config_payload["completed"] = datetime.now(timezone.utc).isoformat()
        config_payload["elapsed_s"] = round(time.time() - t_start, 1)

        if results is not None:
            iters = results.get("iterations", [])
            n_patched = sum(
                1 for it in iters
                if str(it.get("result") or "").startswith("patched")
            )
            n_all_correct = sum(1 for it in iters if it.get("result") == "all_correct")
            config_payload["metrics"] = {
                "n_iterations": len(iters),
                "n_patched": n_patched,
                "n_all_correct": n_all_correct,
                # test_hard / test_cell_acc filled in later by the eval step
                "test_hard": None,
                "test_cell_acc": None,
            }
            config_payload["cost"] = results.get("cost") or results.get("cumulative_cost")
        _write_workspace(run_dir / "config.json", config_payload)
        manifest_upsert(results_root, run_dir)

    print(f"\nTraining results: {train_dir / 'training_results.json'}")
    print(f"Final skill:      {train_dir / 'final_skill' / 'xlsx' / 'SKILL.md'}")
    print(f"Run config:       {run_dir / 'config.json'}")
    if final_status == "provider_blocked":
        raise SystemExit(75)


if __name__ == "__main__":
    main()

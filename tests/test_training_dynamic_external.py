import json
from pathlib import Path

from pipeline import training as training_mod
from pipeline.training import (
    _maybe_refresh_external_knowledge_with_dynamic_units,
    _preferred_workflow_external_target,
)


def test_dynamic_external_request_extracts_merges_and_reretrieves(
    tmp_path: Path,
    monkeypatch,
) -> None:
    static_index = tmp_path / "knowledge_index.json"
    static_index.write_text(
        json.dumps({"anchors": {}, "units": [], "workflow_units": []}),
        encoding="utf-8",
    )
    diagnoses = tmp_path / "batch_diagnoses.md"
    diagnoses.write_text(
        "GENERAL_PATTERN: formula-vs-literal-output. Residual formulas were saved "
        "where literal output values were expected.",
        encoding="utf-8",
    )
    selected_md = tmp_path / "iter_1" / "external_knowledge_selected.md"
    selected_json = tmp_path / "iter_1" / "external_knowledge_selected.json"
    selected_json.parent.mkdir(parents=True)
    selected_json.write_text(
        json.dumps(
            {
                "selected_anchors": ["formula-vs-literal-output"],
                "matched": [],
                "dynamic_extractor_request": {
                    "should_trigger": True,
                    "target_anchor": "formula-vs-literal-output",
                    "reason": "no_supporting_units_for_current_pattern",
                    "target_features": {
                        "mechanism_tokens": ["formula", "literal"],
                        "required_mechanism_families": ["literal_formula_boundary"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    calls: dict[str, object] = {}

    def fake_extract_units_for_target(**kwargs):
        target = kwargs["target"]
        calls["extract_target"] = target
        calls["extract_context_text"] = kwargs["context_text"]
        dynamic_index_path = kwargs["dynamic_index_path"]
        dynamic_index_path.write_text(
            json.dumps(
                {
                    "anchors": {
                        "formula-vs-literal-output": {"unit_ids": ["dyn-unit"]}
                    },
                    "units": [
                        {
                            "unit_id": "dyn-unit",
                            "anchor": "formula-vs-literal-output",
                            "confidence": 0.9,
                        }
                    ],
                    "workflow_units": [],
                }
            ),
            encoding="utf-8",
        )
        return {
            "anchor": "formula-vs-literal-output",
            "new_unit_count": 1,
            "new_unit_ids": ["dyn-unit"],
            "reason": "source_backed_units_extracted",
        }

    def fake_load_combined_knowledge_index(static_path, dynamic_path):
        calls["combined_paths"] = (static_path, dynamic_path)
        return {
            "anchors": {"formula-vs-literal-output": {"unit_ids": ["dyn-unit"]}},
            "units": [
                {
                    "unit_id": "dyn-unit",
                    "anchor": "formula-vs-literal-output",
                    "confidence": 0.9,
                }
            ],
            "workflow_units": [],
        }

    def fake_retrieve_external_knowledge(**kwargs):
        calls["reretrieve_index"] = kwargs["knowledge_index_path"]
        calls["preferred_anchor"] = kwargs["preferred_anchor"]
        kwargs["output_md_path"].write_text("# Selected\n", encoding="utf-8")
        payload = {
            "selected_anchors": ["formula-vs-literal-output"],
            "matched": [
                {
                    "anchor": "formula-vs-literal-output",
                    "unit_ids": ["dyn-unit"],
                    "units": [{"unit_id": "dyn-unit"}],
                }
            ],
            "dynamic_extractor_request": {"should_trigger": False},
        }
        kwargs["output_json_path"].write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return payload

    monkeypatch.setattr(
        training_mod, "extract_units_for_target", fake_extract_units_for_target
    )
    monkeypatch.setattr(
        training_mod, "load_combined_knowledge_index", fake_load_combined_knowledge_index
    )
    monkeypatch.setattr(
        training_mod, "retrieve_external_knowledge", fake_retrieve_external_knowledge
    )

    result = _maybe_refresh_external_knowledge_with_dynamic_units(
        external_payload=json.loads(selected_json.read_text(encoding="utf-8")),
        static_knowledge_index_path=static_index,
        diagnoses_path=diagnoses,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        selected_external_context_path=selected_md,
        selected_external_json_path=selected_json,
        external_unit_outcomes_path=tmp_path / "external_unit_outcomes.jsonl",
        external_skill_corpus_path=tmp_path / "corpus",
        output_dir=tmp_path / "train",
        iter_dir=tmp_path / "iter_1",
        iter_num=1,
        dynamic_external_units=True,
        dynamic_external_min_relevance=3,
        dynamic_external_max_new_units_per_target=5,
    )

    assert result["status"] == "extracted_and_reretrieved"
    assert result["cost"]["requests"] == 0
    assert result["cost"]["reason"] == "local_source_backed_no_llm_calls"
    assert calls["preferred_anchor"] == "formula-vs-literal-output"
    assert calls["reretrieve_index"] == tmp_path / "iter_1" / "external_knowledge_combined_index.json"
    assert calls["extract_target"]["anchor"] == "formula-vs-literal-output"
    assert "literal output values" in calls["extract_context_text"]
    assert (tmp_path / "iter_1" / "dynamic_extractor_report.json").exists()
    report_payload = json.loads(
        (tmp_path / "iter_1" / "dynamic_extractor_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report_payload["cost"]["requests"] == 0
    selected_payload = json.loads(selected_json.read_text(encoding="utf-8"))
    assert selected_payload["matched"][0]["unit_ids"] == ["dyn-unit"]
    assert selected_payload["dynamic_extractor_consumption"]["triggered"] is True
    assert selected_payload["dynamic_extractor_consumption"]["new_unit_count"] == 1


def test_preferred_workflow_external_target_prioritizes_high_confidence_failure(
    tmp_path: Path,
) -> None:
    iter_dir = tmp_path / "iter_1"
    iter_dir.mkdir()
    (iter_dir / "workflow_hints.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": "success",
                        "anchor": "target-range-hygiene",
                        "diagnosis_type": "contrastive",
                        "diagnosis_confidence": "high",
                        "accuracy": 1.0,
                        "pattern_id": "stable-success",
                    }
                ),
                json.dumps(
                    {
                        "task_id": "fail",
                        "anchor": "matching-normalization",
                        "diagnosis_type": "failure",
                        "diagnosis_confidence": "high",
                        "accuracy": 0.0,
                        "pattern_id": "wrong display representation",
                        "scope_boundary": "format inferred from workbook",
                        "workflow_node_hint": "patch",
                        "patch_edit_hint": "edit_existing_l3",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    anchor, context = _preferred_workflow_external_target(iter_dir)

    assert anchor == "matching-normalization"
    assert "wrong display representation" in context
    assert "edit_existing_l3" in context


def test_dynamic_external_request_tries_workflow_anchor_list_before_legacy_target(
    tmp_path: Path,
    monkeypatch,
) -> None:
    static_index = tmp_path / "knowledge_index.json"
    static_index.write_text(
        json.dumps({"anchors": {}, "units": [], "workflow_units": []}),
        encoding="utf-8",
    )
    diagnoses = tmp_path / "batch_diagnoses.md"
    diagnoses.write_text(
        "GENERAL_PATTERN: matching-normalization\n"
        "GENERAL_PATTERN: formula-vs-literal-output\n",
        encoding="utf-8",
    )
    selected_md = tmp_path / "iter_1" / "external_knowledge_selected.md"
    selected_json = tmp_path / "iter_1" / "external_knowledge_selected.json"
    selected_json.parent.mkdir(parents=True)
    selected_json.write_text(
        json.dumps(
            {
                "selected_anchors": [
                    "matching-normalization",
                    "formula-vs-literal-output",
                ],
                "matched": [],
                "dynamic_extractor_request": {
                    "should_trigger": True,
                    "target_anchor": "propagate-derived-columns",
                    "reason": "legacy drifted target",
                    "target_features": {"mechanism_tokens": ["column"]},
                },
                "dynamic_extractor_requests": [
                    {
                        "should_trigger": True,
                        "target_anchor": "matching-normalization",
                        "reason": "no_supporting_units_for_current_pattern",
                        "target_features": {"mechanism_tokens": ["match"]},
                    },
                    {
                        "should_trigger": True,
                        "target_anchor": "formula-vs-literal-output",
                        "reason": "no_supporting_units_for_current_pattern",
                        "target_features": {"mechanism_tokens": ["formula", "literal"]},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    calls: dict[str, object] = {"extract_anchors": []}

    def fake_extract_units_for_target(**kwargs):
        target = kwargs["target"]
        calls["extract_anchors"].append(target["anchor"])
        if target["anchor"] == "matching-normalization":
            return {
                "anchor": "matching-normalization",
                "new_unit_count": 0,
                "new_unit_ids": [],
                "reason": "no_source_backed_units_found",
            }
        if target["anchor"] == "formula-vs-literal-output":
            kwargs["dynamic_index_path"].write_text(
                json.dumps(
                    {
                        "anchors": {
                            "formula-vs-literal-output": {"unit_ids": ["dyn-unit"]}
                        },
                        "units": [
                            {
                                "unit_id": "dyn-unit",
                                "anchor": "formula-vs-literal-output",
                                "confidence": 0.9,
                            }
                        ],
                        "workflow_units": [],
                    }
                ),
                encoding="utf-8",
            )
            return {
                "anchor": "formula-vs-literal-output",
                "new_unit_count": 1,
                "new_unit_ids": ["dyn-unit"],
                "reason": "source_backed_units_extracted",
            }
        raise AssertionError(f"unexpected dynamic target: {target['anchor']}")

    def fake_load_combined_knowledge_index(static_path, dynamic_path):
        calls["combined_paths"] = (static_path, dynamic_path)
        return {
            "anchors": {"formula-vs-literal-output": {"unit_ids": ["dyn-unit"]}},
            "units": [
                {
                    "unit_id": "dyn-unit",
                    "anchor": "formula-vs-literal-output",
                    "confidence": 0.9,
                }
            ],
            "workflow_units": [],
        }

    def fake_retrieve_external_knowledge(**kwargs):
        calls["preferred_anchor"] = kwargs["preferred_anchor"]
        kwargs["output_md_path"].write_text("# Selected\n", encoding="utf-8")
        payload = {
            "selected_anchors": ["formula-vs-literal-output"],
            "matched": [
                {
                    "anchor": "formula-vs-literal-output",
                    "unit_ids": ["dyn-unit"],
                    "units": [{"unit_id": "dyn-unit"}],
                }
            ],
            "dynamic_extractor_request": {"should_trigger": False},
        }
        kwargs["output_json_path"].write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(
        training_mod, "extract_units_for_target", fake_extract_units_for_target
    )
    monkeypatch.setattr(
        training_mod, "load_combined_knowledge_index", fake_load_combined_knowledge_index
    )
    monkeypatch.setattr(
        training_mod, "retrieve_external_knowledge", fake_retrieve_external_knowledge
    )

    result = _maybe_refresh_external_knowledge_with_dynamic_units(
        external_payload=json.loads(selected_json.read_text(encoding="utf-8")),
        static_knowledge_index_path=static_index,
        diagnoses_path=diagnoses,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        selected_external_context_path=selected_md,
        selected_external_json_path=selected_json,
        external_unit_outcomes_path=tmp_path / "external_unit_outcomes.jsonl",
        external_skill_corpus_path=tmp_path / "corpus",
        output_dir=tmp_path / "train",
        iter_dir=tmp_path / "iter_1",
        iter_num=1,
        dynamic_external_units=True,
        dynamic_external_min_relevance=3,
        dynamic_external_max_new_units_per_target=5,
    )

    assert calls["extract_anchors"] == [
        "matching-normalization",
        "formula-vs-literal-output",
    ]
    assert result["status"] == "extracted_and_reretrieved"
    assert result["target_anchors"] == [
        "matching-normalization",
        "formula-vs-literal-output",
    ]
    assert result["new_unit_count"] == 1
    assert calls["preferred_anchor"] == ""
    selected_payload = json.loads(selected_json.read_text(encoding="utf-8"))
    assert selected_payload["dynamic_extractor_consumption"]["target_anchors"] == [
        "matching-normalization",
        "formula-vs-literal-output",
    ]


def test_dynamic_external_request_falls_back_to_static_selection_on_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    static_index = tmp_path / "knowledge_index.json"
    static_index.write_text(
        json.dumps({"anchors": {}, "units": [], "workflow_units": []}),
        encoding="utf-8",
    )
    diagnoses = tmp_path / "batch_diagnoses.md"
    diagnoses.write_text("GENERAL_PATTERN: target-range-hygiene", encoding="utf-8")
    selected_md = tmp_path / "iter_1" / "external_knowledge_selected.md"
    selected_json = tmp_path / "iter_1" / "external_knowledge_selected.json"
    selected_json.parent.mkdir(parents=True)
    selected_json.write_text(
        json.dumps(
            {
                "selected_anchors": ["target-range-hygiene"],
                "matched": [{"anchor": "target-range-hygiene", "units": []}],
                "dynamic_extractor_request": {
                    "should_trigger": True,
                    "target_anchor": "target-range-hygiene",
                    "reason": "no_supporting_units_for_current_pattern",
                    "target_features": {"mechanism_tokens": ["range"]},
                },
            }
        ),
        encoding="utf-8",
    )

    def fake_extract_units_for_target(**_kwargs):
        raise RuntimeError("corpus read failed")

    monkeypatch.setattr(
        training_mod, "extract_units_for_target", fake_extract_units_for_target
    )

    result = _maybe_refresh_external_knowledge_with_dynamic_units(
        external_payload=json.loads(selected_json.read_text(encoding="utf-8")),
        static_knowledge_index_path=static_index,
        diagnoses_path=diagnoses,
        momentum_overlay_path=None,
        momentum_memory_path=None,
        selected_external_context_path=selected_md,
        selected_external_json_path=selected_json,
        external_unit_outcomes_path=tmp_path / "external_unit_outcomes.jsonl",
        external_skill_corpus_path=tmp_path / "corpus",
        output_dir=tmp_path / "train",
        iter_dir=tmp_path / "iter_1",
        iter_num=1,
        dynamic_external_units=True,
        dynamic_external_min_relevance=3,
        dynamic_external_max_new_units_per_target=5,
    )

    assert result["status"] == "failed"
    assert result["triggered"] is True
    assert "corpus read failed" in result["error"]
    selected_payload = json.loads(selected_json.read_text(encoding="utf-8"))
    assert selected_payload["selected_anchors"] == ["target-range-hygiene"]
    assert selected_payload["dynamic_extractor_consumption"]["status"] == "failed"

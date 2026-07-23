from pipeline.workflow_nodes import (
    infer_semantic_node,
    node_reference_paths,
    related_anchors_for_node,
    render_node_aware_core_workflow,
    render_node_aware_mechanism_composition_protocol,
)


def test_infer_semantic_node_from_anchor_and_related_anchors() -> None:
    assert infer_semantic_node("formula-vs-literal-output") == "operation_decision"
    assert infer_semantic_node("target-range-hygiene") == "target_range_binding"

    related = related_anchors_for_node(
        "operation_decision",
        exclude_anchor="formula-vs-literal-output",
    )

    assert "formula-vs-literal-output" not in related
    assert "blank-zero-placeholder" in related
    assert "aggregation-order-preservation" in related


def test_node_reference_paths_can_be_limited_to_available_references() -> None:
    paths = node_reference_paths(
        "operation_decision",
        available_reference_slugs={"formula-vs-literal-output", "blank-zero-placeholder"},
    )

    assert paths == [
        "references/formula-vs-literal-output.md",
        "references/blank-zero-placeholder.md",
    ]


def test_render_node_aware_core_workflow_exposes_ordered_nodes() -> None:
    text = render_node_aware_core_workflow()

    assert text.startswith("## Core Workflow")
    expected_nodes = [
        "workbook_grounded_discovery",
        "target_range_binding",
        "operation_decision",
        "compute_or_transform",
        "writeback",
        "verification",
    ]
    positions = [text.index(f"**{node}**") for node in expected_nodes]
    assert positions == sorted(positions)
    assert "references/" not in text
    assert "Mechanism Composition Protocol" in text


def test_render_node_aware_mechanism_composition_protocol_uses_existing_refs_only() -> None:
    text = render_node_aware_mechanism_composition_protocol(
        selected_anchors=[
            "formula-vs-literal-output",
            "target-range-hygiene",
            "workbook-grounded-discovery",
            "openpyxl-api-pitfalls",
            "aggregation-order-preservation",
            "blank-zero-placeholder",
        ],
        available_reference_slugs={
            "formula-vs-literal-output",
            "target-range-hygiene",
            "workbook-grounded-discovery",
            "openpyxl-api-pitfalls",
            "aggregation-order-preservation",
            "blank-zero-placeholder",
        },
    )

    assert "## Mechanism Composition Protocol" in text
    assert "### workbook_grounded_discovery" in text
    assert "### target_range_binding" in text
    assert "### operation_decision" in text
    assert "### writeback" in text
    assert "Coordinate:" in text
    assert "Protocol:" in text
    assert "references/formula-vs-literal-output.md - output type decision" in text
    assert "references/matching-normalization.md" not in text
    assert "runnable pattern" not in text.lower()


def test_operation_decision_renders_detailed_composition_protocol() -> None:
    text = render_node_aware_mechanism_composition_protocol(
        selected_anchors=[
            "formula-vs-literal-output",
            "blank-zero-placeholder",
            "matching-normalization",
            "aggregation-order-preservation",
        ],
        available_reference_slugs={
            "formula-vs-literal-output",
            "blank-zero-placeholder",
            "matching-normalization",
            "aggregation-order-preservation",
        },
    )

    operation = text.split("### operation_decision", 1)[1].split("\n### ", 1)[0]

    assert "- references/formula-vs-literal-output.md - output type decision" in operation
    assert "- references/blank-zero-placeholder.md - missing-value semantics" in operation
    assert "- references/matching-normalization.md - key/text matching boundary" in operation
    assert "- references/aggregation-order-preservation.md - grouping/order boundary" in operation
    coordinate_order = [
        operation.index("- references/formula-vs-literal-output.md"),
        operation.index("- references/blank-zero-placeholder.md"),
        operation.index("- references/matching-normalization.md"),
        operation.index("- references/aggregation-order-preservation.md"),
    ]
    assert coordinate_order == sorted(coordinate_order)
    assert "1. Decide the output contract first:" in operation
    assert "compute in Python and write literal values" in operation
    assert "2. Resolve blank/zero/placeholder semantics before computation:" in operation
    assert "3. Normalize matching keys before lookup or grouping:" in operation
    assert "4. Preserve aggregation and output-order boundaries:" in operation
    assert "5. Emit an operation plan:" in operation
    assert "- operation kind: formula / literal / lookup / aggregation / transform / format" in operation


def test_all_workflow_nodes_render_detailed_composition_protocols() -> None:
    text = render_node_aware_mechanism_composition_protocol(
        selected_anchors=[
            "workbook-grounded-discovery",
            "openpyxl-api-pitfalls",
            "target-range-hygiene",
            "formula-vs-literal-output",
            "blank-zero-placeholder",
            "matching-normalization",
            "aggregation-order-preservation",
        ],
        available_reference_slugs={
            "workbook-grounded-discovery",
            "openpyxl-api-pitfalls",
            "target-range-hygiene",
            "formula-vs-literal-output",
            "blank-zero-placeholder",
            "matching-normalization",
            "aggregation-order-preservation",
        },
    )

    expectations = {
        "workbook_grounded_discovery": [
            "1. Inspect workbook inventory:",
            "2. Locate semantic structure:",
            "3. Prefer workbook evidence over prompt guesses:",
            "4. Emit discovery facts:",
        ],
        "target_range_binding": [
            "1. Bind write targets before computation:",
            "2. Snapshot non-target content:",
            "3. Map outputs to target geometry:",
            "4. Emit target constraints:",
        ],
        "operation_decision": [
            "1. Decide the output contract first:",
            "2. Resolve blank/zero/placeholder semantics before computation:",
            "3. Normalize matching keys before lookup or grouping:",
            "4. Preserve aggregation and output-order boundaries:",
            "5. Emit an operation plan:",
        ],
        "compute_or_transform": [
            "1. Choose computation grain:",
            "2. Apply selected operation references:",
            "3. Preserve source semantics:",
            "4. Emit computed result table:",
        ],
        "writeback": [
            "1. Write only bound targets:",
            "2. Preserve workbook state:",
            "3. Use correct value type:",
            "4. Save and reopen:",
        ],
        "verification": [
            "1. Reopen output.xlsx after save.",
            "2. Verify target correctness:",
            "3. Verify preservation invariants:",
            "4. Run mechanism-specific checks:",
            "5. Emit repair decision:",
        ],
    }

    for node, expected_lines in expectations.items():
        section = text.split(f"### {node}", 1)[1].split("\n### ", 1)[0]
        assert "Coordinate:" in section
        assert "Protocol:" in section
        assert "- Inspect " not in section
        for expected_line in expected_lines:
            assert expected_line in section

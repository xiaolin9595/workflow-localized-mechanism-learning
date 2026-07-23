import inspect

import pipeline.training as training
from pipeline.patcher import run_patch
from prompts.patcher import PATCHER_PROMPT


def test_training_defaults_to_no_evolutionary_search() -> None:
    signature = inspect.signature(training.run_training)

    assert signature.parameters["use_evolutionary_search"].default is False
    assert "evolutionary_survivor_top_k" in signature.parameters
    assert hasattr(training, "run_evolutionary_search")


def test_patcher_keeps_explicit_evolution_candidate_mode_available() -> None:
    signature = inspect.signature(run_patch)

    assert "evolution_context_path" in signature.parameters
    assert "candidate_strategy" in signature.parameters
    assert "Evolutionary candidate mode" in PATCHER_PROMPT

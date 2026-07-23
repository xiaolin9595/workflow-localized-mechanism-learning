import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "reproduce_seed42.sh"


def test_dry_run_pins_the_paper_configuration() -> None:
    env = {
        **os.environ,
        "DRY_RUN": "1",
        "DATA_DIR": "/tmp/spreadsheetbench",
        "EXTERNAL_SKILL_CORPUS": "/tmp/external-skills",
        "RESULTS_ROOT": "/tmp/wml-results",
        "MODEL": "test-model",
    }

    completed = subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    output = completed.stdout
    required_fragments = (
        "--master-seed 42",
        "--heldout-seed 42",
        "--training-seed 42",
        "--batch-seed 42",
        "--n-train 40",
        "--batch-size 4",
        "--batch-schedule fixed-updates",
        "--n-iterations 5",
        "--max-samples 100",
        "--no-evolutionary-search",
        "--dynamic-external-units",
        "--meta-skill-update-every 1",
    )
    for fragment in required_fragments:
        assert fragment in output

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_public_sources_do_not_contain_private_workspace_paths() -> None:
    public_files = [
        ROOT / "README.md",
        *ROOT.glob("*.txt"),
        *ROOT.glob("*.example"),
        *ROOT.glob("pipeline/*.py"),
        *ROOT.glob("prompts/*.py"),
        *ROOT.glob("runners/*.py"),
        *ROOT.glob("evaluators/*.py"),
        *ROOT.glob("external_skills/*.py"),
        *ROOT.glob("data/*.py"),
        *ROOT.glob("scripts/*"),
    ]

    offenders = [
        str(path.relative_to(ROOT))
        for path in public_files
        if path.is_file()
        and (
            "/mnt/lin" in path.read_text(encoding="utf-8")
            or "/data/lin" in path.read_text(encoding="utf-8")
        )
    ]

    assert offenders == []


def test_external_bootstrap_requires_an_explicit_corpus_path() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pipeline.training",
            "--data-dir",
            "/does/not/exist",
            "--use-external-bootstrap",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 2
    assert "--external-skill-corpus is required" in completed.stderr


def test_public_sources_do_not_contain_secret_shaped_dummy_keys() -> None:
    offenders = [
        str(path.relative_to(ROOT))
        for path in [
            *ROOT.glob("pipeline/*.py"),
            *ROOT.glob("runners/*.py"),
            *ROOT.glob("external_skills/*.py"),
        ]
        if "sk-dummy-" in path.read_text(encoding="utf-8")
    ]

    assert offenders == []

# Workflow-Localized Mechanism Learning

**Attribution-Guided Repair and Knowledge Reuse for Structured Agent Skill**

This repository contains the core implementation of Workflow-Localized
Mechanism Learning (WML), a method for improving structured agent skill
packages from execution feedback. WML attributes failures to workflow-local
mechanisms, accumulates reusable update evidence, retrieves relevant external
knowledge, and applies targeted repairs to the skill package.

[![Workflow-Localized Mechanism Learning overview](assets/workflow_wgso_editable_image_icons_math_fixed.png)](assets/workflow_wgso_editable_image_icons_math_fixed.pdf)

## Repository layout

```text
pipeline/          attribution, diagnosis, momentum, repair, and training
prompts/           prompts used by the WML agents
external_skills/   external knowledge bootstrap, retrieval, and outcomes
runners/           model dispatch, trajectory capture, and evaluation
evaluators/        SpreadsheetBench workbook evaluator
data/              dataset loading, canonical layout, and deterministic splits
seeds/xlsx/        initial structured spreadsheet skill
scripts/           the fixed seed-42 reproduction entrypoint
tests/             unit and integration tests for the retained core
```

Generated trajectories, experiment records, logs, datasets, external corpora,
and paper-development notes are intentionally not included.

## Requirements

- Python 3.10 or newer
- LibreOffice, available as `soffice`, for workbook recalculation
- SpreadsheetBench Verified, arranged as described in
  [`data/benchmarks/README.md`](data/benchmarks/README.md)
- An external spreadsheet-skill corpus for knowledge reuse
- Credentials for one supported model provider

Install the Python dependencies and configure a provider:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
cp .env.example .env
```

Fill in one provider block in `.env`.

## Reproduce the seed-42 main experiment

The public reproduction entrypoint fixes every experiment-defining parameter:

| Parameter | Value |
| --- | ---: |
| master seed | 42 |
| held-out seed | 42 |
| training seed | 42 |
| batch seed | 42 |
| training examples | 40 |
| batch size | 4 |
| update iterations | 5 |
| final evaluation examples | 100 |
| update path | no-ES, single candidate |

Inspect the exact commands without running model calls:

```bash
DRY_RUN=1 \
DATA_DIR=/path/to/spreadsheetbench_verified_400 \
EXTERNAL_SKILL_CORPUS=/path/to/external_spreadsheet_skills \
bash scripts/reproduce_seed42.sh
```

Run the experiment:

```bash
ENV_FILE=.env \
MODEL=deepseek-chat \
DATA_DIR=/path/to/spreadsheetbench_verified_400 \
EXTERNAL_SKILL_CORPUS=/path/to/external_spreadsheet_skills \
bash scripts/reproduce_seed42.sh
```

Only runtime settings such as `MODEL`, `PYTHON`, `RESULTS_ROOT`,
`CONCURRENCY`, and `GRADER_CONCURRENCY` are configurable. The seed-42 paper
configuration is constant inside the script.

## Three-seed experimental protocol

The primary SpreadsheetBench results use three independent runs. The
`master_seed` and `heldout_seed` remain fixed at `42` in every run, while the
`training_seed` and `batch_seed` use the following values:

| Run | `master_seed` | `heldout_seed` | `training_seed` | `batch_seed` |
| --- | ---: | ---: | ---: | ---: |
| Seed 1 | `42` | `42` | `42` | `42` |
| Seed 2 | `42` | `42` | `39709612` | `39709612` |
| Seed 3 | `42` | `42` | `6098178` | `6098178` |

This keeps the evolution/test split unchanged and varies only the training
subset selection and batch ordering. Unless a result is explicitly labeled as
a single-seed diagnostic or an incomplete baseline, the three runs are
aggregated and reported as mean ± sample standard deviation (`n=3`). The
fixed master/held-out seed does not count as an additional experimental seed.
The `scripts/reproduce_seed42.sh` entrypoint above reproduces Seed 1.

Artifacts are written below `results/`. The final skill and its 100-example
evaluation are placed at:

```text
results/runs/wml_<MODEL>_seed42_main/train/final_skill/
results/runs/wml_<MODEL>_seed42_main/eval/eval100_final_skill/
```

## Tests

```bash
python3 -m pytest -q
bash -n scripts/reproduce_seed42.sh
```

## License

Released under the MIT License. See [LICENSE](LICENSE).

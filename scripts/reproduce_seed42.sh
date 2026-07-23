#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-deepseek-chat}"
DATA_DIR="${DATA_DIR:-}"
EXTERNAL_SKILL_CORPUS="${EXTERNAL_SKILL_CORPUS:-}"
RESULTS_ROOT="${RESULTS_ROOT:-results}"
CONCURRENCY="${CONCURRENCY:-4}"
GRADER_CONCURRENCY="${GRADER_CONCURRENCY:-1}"
ENV_FILE="${ENV_FILE:-}"
DRY_RUN="${DRY_RUN:-0}"

MASTER_SEED=42
HELDOUT_SEED=42
TRAINING_SEED=42
BATCH_SEED=42
N_TRAIN=40
BATCH_SIZE=4
N_ITERATIONS=5
EVAL_SAMPLES=100

if [[ -n "${ENV_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
    set +a
fi

run() {
    if [[ "${DRY_RUN}" == "1" ]]; then
        printf '+'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if [[ "${DRY_RUN}" != "1" ]]; then
    if [[ -z "${DATA_DIR}" || ! -d "${DATA_DIR}" ]]; then
        echo "DATA_DIR must point to the SpreadsheetBench Verified dataset." >&2
        exit 2
    fi
    if [[ -z "${EXTERNAL_SKILL_CORPUS}" || ! -d "${EXTERNAL_SKILL_CORPUS}" ]]; then
        echo "EXTERNAL_SKILL_CORPUS must point to the external skill corpus." >&2
        exit 2
    fi
fi

BOOTSTRAP_DIR="${RESULTS_ROOT}/external_bootstrap/spreadsheetbench_seed42"
BASE_TRAJECTORIES_DIR="${RESULTS_ROOT}/base_trajectories/master_42_heldout_42/${MODEL}_external_bootstrap"
RUN_ID="wml_${MODEL}_seed42_main"

run "${PYTHON}" -m data.split split \
    --data-dir "${DATA_DIR}" \
    --results-root "${RESULTS_ROOT}" \
    --master-seed "${MASTER_SEED}" \
    --heldout-seed "${HELDOUT_SEED}" \
    --n-test 180 \
    --n-val 20

run "${PYTHON}" -m external_skills.bootstrap \
    --corpus-dir "${EXTERNAL_SKILL_CORPUS}" \
    --output-dir "${BOOTSTRAP_DIR}"

run "${PYTHON}" -m runners.stream_runner base-trajectories \
    --model "${MODEL}" \
    --results-root "${RESULTS_ROOT}" \
    --master-seed "${MASTER_SEED}" \
    --heldout-seed "${HELDOUT_SEED}" \
    --skills-dir "${BOOTSTRAP_DIR}/initial_skill" \
    --max-turns 20 \
    --executor-concurrency "${CONCURRENCY}" \
    --grader-concurrency "${GRADER_CONCURRENCY}" \
    --output-dir "${BASE_TRAJECTORIES_DIR}"

run "${PYTHON}" -m pipeline.training \
    --data-dir "${DATA_DIR}" \
    --skills-dir seeds \
    --results-root "${RESULTS_ROOT}" \
    --base-trajectories-dir "${BASE_TRAJECTORIES_DIR}" \
    --method wml \
    --model "${MODEL}" \
    --config-tag seed42_main \
    --master-seed "${MASTER_SEED}" \
    --heldout-seed "${HELDOUT_SEED}" \
    --training-seed "${TRAINING_SEED}" \
    --batch-seed "${BATCH_SEED}" \
    --n-train "${N_TRAIN}" \
    --batch-size "${BATCH_SIZE}" \
    --batch-schedule fixed-updates \
    --n-iterations "${N_ITERATIONS}" \
    --max-turns 30 \
    --executor-timeout 1800 \
    --concurrency "${CONCURRENCY}" \
    --use-external-bootstrap \
    --external-skill-corpus "${EXTERNAL_SKILL_CORPUS}" \
    --dynamic-external-units \
    --meta-skill-update-every 1 \
    --no-evolutionary-search

run "${PYTHON}" -m runners.stream_runner eval \
    --skill-dir "${RESULTS_ROOT}/runs/${RUN_ID}/train/final_skill" \
    --output-dir "${RESULTS_ROOT}/runs/${RUN_ID}/eval/eval100_final_skill" \
    --model "${MODEL}" \
    --results-root "${RESULTS_ROOT}" \
    --master-seed "${MASTER_SEED}" \
    --heldout-seed "${HELDOUT_SEED}" \
    --split test_indices \
    --max-samples "${EVAL_SAMPLES}" \
    --executor-concurrency "${CONCURRENCY}" \
    --grader-concurrency "${GRADER_CONCURRENCY}"

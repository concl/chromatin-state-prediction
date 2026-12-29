#!/bin/bash
#SBATCH --job-name=genentech-18state
#SBATCH --account=pi_ernst
#SBATCH --qos=highp
#SBATCH --time=72:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=/u/home/a/aparikh/chromatin-state-prediction/exp_18state_genentech_original_recipe_failed/logs/slurm_%j.out

# =============================================================================
# run_pipeline.slurm
#
# Complete, independent, reproducible pipeline executing the faithful reproduction
# of Genentech's Enformer training procedure adapted for 18 chromatin states.
#
# Hardware notes on UCLA Hoffman2:
#   PI Ernst cluster nodes (g5) feature NVIDIA GeForce GTX 1080 Ti GPUs (11 GB VRAM).
#   Due to 196,608 bp sequence context, per-sample activation tensors require ~7.2 GB
#   VRAM during forward and backward passes. Physical batch size is set to 1 per GPU
#   with 10 gradient accumulation steps, yielding effective batch size of 10.
#
# Usage:
#   sbatch scripts/run_pipeline.slurm [options]
#
# Options:
#   --tag TAG             Cell type tag (default: IHECRE00000001)
#   --from-stage STAGE    Resume from stage: 1 (smoke), 2 (train), 3 (eval), 4 (infer), 5 (compare)
#   --only-stage STAGE    Run only the specified stage
#   --smoke-only          Run only stage 1 (smoke test) and exit
#   --epochs N            Maximum epochs (default: 10, Genentech reference)
#   --lr RATE             Learning rate (default: 1e-4, Genentech reference)
#   --batch-size B        Batch size per GPU (default: 1, hardware-bound)
#   --accumulate-grad N   Gradient accumulation steps (default: 10)
#   --help                Display usage instructions
# =============================================================================

set -euo pipefail

echo "=============================================================================="
echo "Genentech Original Method 18-State Reproduction Pipeline"
echo "Job ID   : ${SLURM_JOB_ID:-local}"
echo "Hostname : $(hostname -s)"
echo "Start    : $(date)"
echo "=============================================================================="

# -----------------------------------------------------------------------------
# 1. Environment Preflight
# -----------------------------------------------------------------------------
module purge 2>/dev/null || true
module load cuda/11.8 2>/dev/null || true

ENV_PREFIX="${HOME}/.conda/envs/luke"
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "ERROR: Expected Python environment not found at ${ENV_PREFIX}/bin/python" >&2
    exit 1
fi
export CONDA_PREFIX="${ENV_PREFIX}"
export CONDA_DEFAULT_ENV="luke"
export PATH="${ENV_PREFIX}/bin:${PATH}"

PYTHON_BIN="${ENV_PREFIX}/bin/python"

echo "Python: $(which python) ($(${PYTHON_BIN} --version 2>&1))"
echo "GPU status:"
nvidia-smi || true
echo "=============================================================================="

# -----------------------------------------------------------------------------
# 2. Options and Hyperparameters
# -----------------------------------------------------------------------------
TAG="${TAG:-IHECRE00000001}"
FROM_STAGE="${FROM_STAGE:-1}"
ONLY_STAGE="${ONLY_STAGE:-}"
SMOKE_ONLY=0

EPOCHS="${EPOCHS:-10}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-10}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)
            TAG="$2"; shift 2 ;;
        --from-stage)
            FROM_STAGE="$2"; shift 2 ;;
        --only-stage|--stage)
            ONLY_STAGE="$2"; shift 2 ;;
        --smoke-only)
            SMOKE_ONLY=1; ONLY_STAGE=1; shift ;;
        --epochs)
            EPOCHS="$2"; shift 2 ;;
        --lr)
            LEARNING_RATE="$2"; shift 2 ;;
        --batch-size)
            BATCH_SIZE="$2"; shift 2 ;;
        --accumulate-grad)
            GRAD_ACCUM="$2"; shift 2 ;;
        --help)
            sed -n '15,35p' "$0"; exit 0 ;;
        *)
            echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# Resolve directory locations
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/src" && -f "${SLURM_SUBMIT_DIR}/config/config.json" ]]; then
    EXP_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
elif [[ -d "/u/home/a/aparikh/chromatin-state-prediction/exp_18state_genentech_original_recipe_failed" ]]; then
    EXP_DIR="/u/home/a/aparikh/chromatin-state-prediction/exp_18state_genentech_original_recipe_failed"
else
    EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
REPO_DIR="$(cd "${EXP_DIR}/.." && pwd)"
CONFIG_FILE="${EXP_DIR}/config/config.json"
SCRIPTS_DIR="${EXP_DIR}/scripts"
SRC_DIR="${EXP_DIR}/src"
CKPT_DIR="${EXP_DIR}/checkpoints"
LOGS_DIR="${EXP_DIR}/logs"
RESULTS_DIR="${EXP_DIR}/results"
PRED_DIR="${EXP_DIR}/predictions"
META_DIR="${EXP_DIR}/metadata"
COMPARE_DIR="${EXP_DIR}/comparison"

mkdir -p "${LOGS_DIR}" "${RESULTS_DIR}" "${PRED_DIR}" "${META_DIR}" "${COMPARE_DIR}"

# Data shard paths
BASE_DATA_DIR="/u/scratch/a/aparikh/enformer/sample/binned_dataframe_${TAG}"
if [[ ! -d "${BASE_DATA_DIR}" ]]; then
    BASE_DATA_DIR="${REPO_DIR}/enformer_core_architecture/shared_data/binned_dataframe_${TAG}"
fi

TRAIN_SHARDS="${BASE_DATA_DIR}/train_shards"
if [[ -d "${BASE_DATA_DIR}/train_shards_stratified" ]]; then
    TRAIN_SHARDS="${BASE_DATA_DIR}/train_shards_stratified"
fi
VALID_SHARDS="${BASE_DATA_DIR}/valid_shards"
TEST_SHARDS="${BASE_DATA_DIR}/test_shards"
GENOME_DIR="${REPO_DIR}/enformer_core_architecture/shared_data/human_genome"

echo "Configuration:"
echo "  Cell Type Tag    : ${TAG}"
echo "  Train Shards     : ${TRAIN_SHARDS}"
echo "  Valid Shards     : ${VALID_SHARDS}"
echo "  Test Shards      : ${TEST_SHARDS}"
echo "  Genome FASTA     : ${GENOME_DIR}"
echo "  Checkpoints Dir  : ${CKPT_DIR}"
echo "  Max Epochs       : ${EPOCHS}"
echo "  Learning Rate    : ${LEARNING_RATE}"
echo "  Batch Size       : ${BATCH_SIZE}"
echo "  Grad Accum Steps : ${GRAD_ACCUM}"
echo "=============================================================================="

stage_num() {
    case "$1" in
        1) echo 1 ;;
        2) echo 2 ;;
        3) echo 3 ;;
        4) echo 4 ;;
        5) echo 5 ;;
        *) echo 99 ;;
    esac
}

should_run() {
    local st="$1"
    if [[ -n "${ONLY_STAGE}" ]]; then
        [[ "${st}" == "${ONLY_STAGE}" ]]
    else
        [[ $(stage_num "${st}") -ge $(stage_num "${FROM_STAGE}") ]]
    fi
}

# -----------------------------------------------------------------------------
# Stage 1: Smoke Test
# -----------------------------------------------------------------------------
if should_run 1; then
    echo ""
    echo "=============================================================================="
    echo "STAGE 1: 12-Step Preflight Smoke Test"
    echo "=============================================================================="
    ${PYTHON_BIN} "${SCRIPTS_DIR}/smoke_test.py" \
        --config "${CONFIG_FILE}" \
        --device cuda 2>&1 | tee "${LOGS_DIR}/smoke_test.log"

    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Smoke test failed. See ${LOGS_DIR}/smoke_test.log" >&2
        exit 1
    fi
    echo "Stage 1 Smoke Test PASSED."

    if [[ "${SMOKE_ONLY}" -eq 1 ]]; then
        echo "Smoke-only requested. Exiting successfully."
        exit 0
    fi
fi

# -----------------------------------------------------------------------------
# Stage 2: Training
# -----------------------------------------------------------------------------
if should_run 2; then
    echo ""
    echo "=============================================================================="
    echo "STAGE 2: Faithful Genentech 18-State Training"
    echo "=============================================================================="
    ${PYTHON_BIN} "${SRC_DIR}/train.py" \
        --config "${CONFIG_FILE}" \
        --tag "${TAG}" \
        --train_data "${TRAIN_SHARDS}" \
        --val_data "${VALID_SHARDS}" \
        --checkpoint_dir "${CKPT_DIR}" \
        --logs_dir "${LOGS_DIR}" \
        --metadata_dir "${META_DIR}" \
        --max_epochs "${EPOCHS}" \
        --lr "${LEARNING_RATE}" \
        --batch_size "${BATCH_SIZE}" \
        --accumulate_grad_batches "${GRAD_ACCUM}" \
        --precision "16-mixed" 2>&1 | tee "${LOGS_DIR}/training.log"

    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Training failed. See ${LOGS_DIR}/training.log" >&2
        exit 1
    fi
    echo "Stage 2 Training COMPLETED."
fi

# -----------------------------------------------------------------------------
# Stage 3: Evaluation on Untouched Test Shards
# -----------------------------------------------------------------------------
if should_run 3; then
    echo ""
    echo "=============================================================================="
    echo "STAGE 3: Evaluation on Untouched Test Shards"
    echo "=============================================================================="
    BEST_CKPT=$(ls -t "${CKPT_DIR}"/best*.ckpt 2>/dev/null | head -n1 || true)
    if [[ -z "${BEST_CKPT}" || ! -f "${BEST_CKPT}" ]]; then
        BEST_CKPT=$(ls -t "${CKPT_DIR}"/last*.ckpt 2>/dev/null | head -n1 || true)
    fi

    ${PYTHON_BIN} "${SRC_DIR}/evaluate.py" \
        --config "${CONFIG_FILE}" \
        --checkpoint "${BEST_CKPT}" \
        --test_data "${TEST_SHARDS}" \
        --results_dir "${RESULTS_DIR}" \
        --batch_size 1 \
        --device cuda 2>&1 | tee "${LOGS_DIR}/evaluation.log"

    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Evaluation failed. See ${LOGS_DIR}/evaluation.log" >&2
        exit 1
    fi
    echo "Stage 3 Evaluation COMPLETED."
fi

# -----------------------------------------------------------------------------
# Stage 4: Genome-Wide Inference
# -----------------------------------------------------------------------------
if should_run 4; then
    echo ""
    echo "=============================================================================="
    echo "STAGE 4: Genome-Wide Chromatin State Inference"
    echo "=============================================================================="
    BEST_CKPT=$(ls -t "${CKPT_DIR}"/best*.ckpt 2>/dev/null | head -n1 || true)
    if [[ -z "${BEST_CKPT}" || ! -f "${BEST_CKPT}" ]]; then
        BEST_CKPT=$(ls -t "${CKPT_DIR}"/last*.ckpt 2>/dev/null | head -n1 || true)
    fi

    PRED_OUTPUT="${PRED_DIR}/genentech_18state_predictions_${TAG}_all_chromosomes.bed.gz"

    ${PYTHON_BIN} "${SRC_DIR}/inference.py" \
        --config "${CONFIG_FILE}" \
        --checkpoint "${BEST_CKPT}" \
        --genome_dir "${GENOME_DIR}" \
        --output_file "${PRED_OUTPUT}" \
        --device cuda 2>&1 | tee "${LOGS_DIR}/inference.log"

    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Inference failed. See ${LOGS_DIR}/inference.log" >&2
        exit 1
    fi
    echo "Stage 4 Genome-Wide Inference COMPLETED. Predictions written to ${PRED_OUTPUT}."
fi

# -----------------------------------------------------------------------------
# Stage 5: Head-to-Head Comparison against Custom Enformer
# -----------------------------------------------------------------------------
if should_run 5; then
    echo ""
    echo "=============================================================================="
    echo "STAGE 5: Head-to-Head Quantitative Comparison"
    echo "=============================================================================="
    CUSTOM_DIR="${REPO_DIR}/exp_18state_custom_enformer_7cells/results/${TAG}"

    ${PYTHON_BIN} "${SRC_DIR}/compare.py" \
        --genentech_results "${RESULTS_DIR}" \
        --custom_results "${CUSTOM_DIR}" \
        --output_dir "${COMPARE_DIR}" 2>&1 | tee "${LOGS_DIR}/compare.log"

    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Comparison failed. See ${LOGS_DIR}/compare.log" >&2
        exit 1
    fi
    echo "Stage 5 Head-to-Head Comparison COMPLETED."
fi

echo ""
echo "=============================================================================="
echo "Genentech Original Method 18-State Reproduction Pipeline Finished Successfully"
echo "End time: $(date)"
echo "=============================================================================="

#!/bin/bash
#SBATCH --job-name=genentech-enformer
#SBATCH --account=pi_ernst
#SBATCH --qos=highp
#SBATCH --time=25:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=GTX1080Ti
#SBATCH --output=/u/home/a/aparikh/chromatin-state-prediction/exp_18state_genentech_vs_custom_h2h/logs/joblog_genentech.%j.out

# =============================================================================
# run_pipeline_genentech.slurm
#
# Standalone, reproducible Slurm pipeline for fine-tuning Genentech's pretrained
# Enformer architecture on our 18-class cell-specific chromatin-state task,
# evaluating on untouched test shards, running genome-wide inference, and
# producing a direct quantitative comparison against our custom Enformer model.
#
# Usage:
#   sbatch run_pipeline_genentech.slurm [options]
#
# Options:
#   --tag TAG             Cell type tag to process (default: IHECRE00000001)
#   --from-stage STAGE    Resume from stage: 1 (smoke), 2 (train), 3 (ckpt),
#                         3b (eval), 4 (infer), 5 (compare)
#   --smoke-only          Run only the smoke test and exit
#   --mixed-precision MP  Mixed precision: bf16 (default), fp16, or no
#   --epochs N            Number of training epochs (default: 3)
#   --lr RATE             Learning rate (default: 5e-5)
#   --help                Display usage instructions
#
# Environment Variable Overrides:
#   TAG=IHECRE00000001
#   EPOCHS=3
#   LEARNING_RATE=5e-5
#   BATCH_SIZE=1
#   GRAD_ACCUM=10
#   SEED=42
#   WEIGHT_SOURCE=raw
#   SELECT_BY=balanced_acc
#   MIXED_PRECISION=bf16
# =============================================================================

set -uo pipefail

# -----------------------------------------------------------------------------
# 0. Slurm and Environment Preflight
# -----------------------------------------------------------------------------
echo "=============================================================================="
echo "Genentech Enformer Fine-Tuning Pipeline"
echo "Job ID   : ${SLURM_JOB_ID:-local}"
echo "Hostname : $(hostname -s)"
echo "Start    : $(date)"
echo "=============================================================================="

# Load CUDA toolkit
module purge
module load cuda/11.8 2>/dev/null || true

# Activate conda environment directly via PATH
ENV_PREFIX="${HOME}/.conda/envs/luke"
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "ERROR: Expected Python environment not found at ${ENV_PREFIX}/bin/python" >&2
    exit 1
fi
export CONDA_PREFIX="${ENV_PREFIX}"
export CONDA_DEFAULT_ENV="luke"
export PATH="${ENV_PREFIX}/bin:${PATH}"

echo "Python: $(which python) ($(python --version 2>&1))"
echo "GPU status:"
nvidia-smi || true
echo "=============================================================================="

# -----------------------------------------------------------------------------
# 1. Pipeline Options and Hyperparameters
# -----------------------------------------------------------------------------
TAG="${TAG:-IHECRE00000001}"
FROM_STAGE="${FROM_STAGE:-1}"
ONLY_STAGE="${ONLY_STAGE:-}"
SMOKE_ONLY=0

EPOCHS="${EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-10}"
SEED="${SEED:-42}"
WEIGHT_SOURCE="${WEIGHT_SOURCE:-raw}"
SELECT_BY="${SELECT_BY:-balanced_acc}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"

# Parse command line flags
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)
            TAG="$2"
            shift 2
            ;;
        --stage|--only-stage)
            ONLY_STAGE="$2"
            shift 2
            ;;
        --from-stage)
            FROM_STAGE="$2"
            shift 2
            ;;
        --smoke-only)
            SMOKE_ONLY=1
            ONLY_STAGE=1
            shift
            ;;
        --mixed-precision)
            MIXED_PRECISION="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --lr)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --help)
            sed -n '15,35p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Resolve repository root directory
# -----------------------------------------------------------------------------
# In Slurm batch jobs, ${BASH_SOURCE[0]} points to the spool copy in
# /var/spool/slurmd/job<ID>/slurm_script, NOT the repository directory.
# We must prioritize SLURM_SUBMIT_DIR or explicit repository paths.
if [[ -n "${ENFORMER_DIR:-}" && -d "${ENFORMER_DIR}" && -f "${ENFORMER_DIR}/src/genentech_model.py" ]]; then
    ENFORMER_DIR="$(cd "${ENFORMER_DIR}" && pwd)"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}" && -f "${SLURM_SUBMIT_DIR}/src/genentech_model.py" ]]; then
    ENFORMER_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/.." && -f "${SLURM_SUBMIT_DIR}/../src/genentech_model.py" ]]; then
    ENFORMER_DIR="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
elif [[ -d "/u/home/a/aparikh/chromatin-state-prediction/exp_18state_genentech_vs_custom_h2h" && -f "/u/home/a/aparikh/chromatin-state-prediction/exp_18state_genentech_vs_custom_h2h/src/genentech_model.py" ]]; then
    ENFORMER_DIR="/u/home/a/aparikh/chromatin-state-prediction/exp_18state_genentech_vs_custom_h2h"
elif [[ -d "${HOME}/chromatin-state-prediction/exp_18state_genentech_vs_custom_h2h" && -f "${HOME}/chromatin-state-prediction/exp_18state_genentech_vs_custom_h2h/src/genentech_model.py" ]]; then
    ENFORMER_DIR="${HOME}/chromatin-state-prediction/exp_18state_genentech_vs_custom_h2h"
else
    ENFORMER_DIR="$(pwd)"
fi

cd "${ENFORMER_DIR}"
echo "Working directory  : $(pwd) (ENFORMER_DIR=${ENFORMER_DIR})"

WORKSPACE_ROOT="$(cd "${ENFORMER_DIR}/.." && pwd)"
SCRIPT_DIR="${ENFORMER_DIR}/scripts"
PLAYGROUND_DIR="${SCRIPT_DIR}"
SAMPLE_DIR="${WORKSPACE_ROOT}/enformer_core_architecture/shared_data"
PYTHON_BIN="${ENV_PREFIX}/bin/python"

# Data paths for the chosen cell type
DATASET_DIR="${SAMPLE_DIR}/binned_dataframe_${TAG}"
TRAIN_SHARDS="${DATASET_DIR}/train_shards"
STRAT_SHARDS="${DATASET_DIR}/train_shards_stratified"
VALID_SHARDS="${DATASET_DIR}/valid_shards"
TEST_SHARDS="${DATASET_DIR}/test_shards"
GENOME_DIR="${SAMPLE_DIR}/human_genome"

# Check dataset existence
if [[ ! -d "${DATASET_DIR}" ]]; then
    echo "ERROR: Dataset directory not found: ${DATASET_DIR}" >&2
    exit 1
fi

# If stratified shards exist, train on them (matching custom model training)
if [[ -d "${STRAT_SHARDS}" ]]; then
    TRAIN_INPUT="${STRAT_SHARDS}"
    TRAIN_MODE="stratified"
elif [[ -d "${TRAIN_SHARDS}" ]]; then
    TRAIN_INPUT="${TRAIN_SHARDS}"
    TRAIN_MODE="raw"
else
    echo "ERROR: No train shards found in ${DATASET_DIR}" >&2
    exit 1
fi

# Locate cached Genentech checkpoint on scratch or local cache to avoid network calls on offline nodes
GENENTECH_LOCAL_CKPT=""
if [[ -f "/u/scratch/a/aparikh/enformer/models/model.ckpt" ]]; then
    GENENTECH_LOCAL_CKPT="/u/scratch/a/aparikh/enformer/models/model.ckpt"
else
    GENENTECH_LOCAL_CKPT="$(find "${HOME}/.cache/huggingface/hub/models--Genentech--human-chromhmm-fullstack-model" -name "model.ckpt" 2>/dev/null | head -1 || true)"
fi
SMOKE_CKPT_FLAG=()
TRAIN_CKPT_FLAG=()
if [[ -n "${GENENTECH_LOCAL_CKPT}" && -f "${GENENTECH_LOCAL_CKPT}" ]]; then
    echo "Pretrained checkpoint: ${GENENTECH_LOCAL_CKPT}"
    SMOKE_CKPT_FLAG=(--ckpt_path "${GENENTECH_LOCAL_CKPT}")
    TRAIN_CKPT_FLAG=(--genentech_ckpt_path "${GENENTECH_LOCAL_CKPT}")
fi

# Isolated Genentech output directories (NEVER overwrite custom model outputs)
GENENTECH_DIR="${ENFORMER_DIR}"
CKPT_DIR="${ENFORMER_DIR}/checkpoints/checkpoints_${TAG}"
LOGS_DIR="${ENFORMER_DIR}/logs/logs_${TAG}"
RESULTS_DIR="${ENFORMER_DIR}/results/results_${TAG}"
PRED_DIR="${ENFORMER_DIR}/predictions"
META_DIR="${ENFORMER_DIR}/metadata/metadata_${TAG}"
COMPARE_DIR="${ENFORMER_DIR}/comparison/comparison_${TAG}"

# -----------------------------------------------------------------------------
# Storage preflight: Heavy Genentech checkpoint directories live on scratch
# -----------------------------------------------------------------------------
SCRATCH_ROOT="${SCRATCH_ROOT:-/u/scratch/a/aparikh/enformer}"
SCRATCH_GENENTECH_CKPT="${SCRATCH_ROOT}/playground/genentech/checkpoints_${TAG}"

mkdir -p "${SCRATCH_ROOT}/playground/genentech"
if [[ -L "${CKPT_DIR}" ]]; then
    mkdir -p "$(readlink -m "${CKPT_DIR}")"
elif [[ -d "${CKPT_DIR}" ]]; then
    mkdir -p "${SCRATCH_GENENTECH_CKPT}"
    if [[ -n "$(ls -A "${CKPT_DIR}" 2>/dev/null)" ]]; then
        cp -a "${CKPT_DIR}/." "${SCRATCH_GENENTECH_CKPT}/"
    fi
    rm -rf "${CKPT_DIR}"
    ln -s "${SCRATCH_GENENTECH_CKPT}" "${CKPT_DIR}"
    echo "Migrated existing ${CKPT_DIR} to scratch and symlinked back."
else
    mkdir -p "${SCRATCH_GENENTECH_CKPT}"
    ln -s "${SCRATCH_GENENTECH_CKPT}" "${CKPT_DIR}"
    echo "Created scratch directory and symlink: ${CKPT_DIR} -> ${SCRATCH_GENENTECH_CKPT}"
fi

mkdir -p "${CKPT_DIR}" "${LOGS_DIR}" "${RESULTS_DIR}" "${PRED_DIR}" "${META_DIR}" "${COMPARE_DIR}"

RAW_FINAL_MODEL="${CKPT_DIR}/genentech_${TAG}_raw_final.pt"
BEST_MODEL="${CKPT_DIR}/genentech_${TAG}_best.pt"
FINAL_MODEL="${CKPT_DIR}/genentech_${TAG}_final.pt"
PREDICTIONS_BED="${PRED_DIR}/genentech_predictions_${TAG}_all_chromosomes.bed.gz"

TRAIN_LOG="${LOGS_DIR}/train.log"
TRAIN_DIRECT_LOG="${LOGS_DIR}/train.direct.log"
EVAL_LOG="${LOGS_DIR}/evaluate.log"
INFER_LOG="${LOGS_DIR}/inference.log"
COMPARE_LOG="${LOGS_DIR}/compare.log"

echo "Cell Tag           : ${TAG}"
echo "Training dataset   : ${TRAIN_INPUT} (${TRAIN_MODE})"
echo "Validation dataset : ${VALID_SHARDS}"
echo "Test dataset       : ${TEST_SHARDS}"
echo "Checkpoints dir    : ${CKPT_DIR}"
echo "Results dir        : ${RESULTS_DIR}"
echo "Predictions file   : ${PREDICTIONS_BED}"
echo "Hyperparameters    : Epochs=${EPOCHS}, LR=${LEARNING_RATE}, Batch=${BATCH_SIZE}, GradAccum=${GRAD_ACCUM}, Precision=${MIXED_PRECISION}"
echo "=============================================================================="

# Stage runner helper
stage_order() {
    case "$1" in
        1)  echo 1 ;;
        2)  echo 2 ;;
        3)  echo 3 ;;
        3b) echo 4 ;;
        4)  echo 5 ;;
        5)  echo 6 ;;
        *)  echo 99 ;;
    esac
}
CURRENT_STAGE_NUM=$(stage_order "${FROM_STAGE}")
run_stage() {
    if [[ -n "${ONLY_STAGE}" ]]; then
        [[ "$1" == "${ONLY_STAGE}" ]]
    else
        [[ $(stage_order "$1") -ge "${CURRENT_STAGE_NUM}" ]]
    fi
}

# -----------------------------------------------------------------------------
# Stage 1: Smoke Test & Architecture / Pretrained Weight Verification
# -----------------------------------------------------------------------------
if run_stage 1; then
    echo ""
    echo "### Stage 1/5: Smoke Test & Pretrained Weight Verification ###"
    python "${PLAYGROUND_DIR}/smoke_test_genentech.py" \
        --data_dir "${TRAIN_INPUT}" \
        --val_data_dir "${VALID_SHARDS}" \
        ${SMOKE_CKPT_FLAG[@]+"${SMOKE_CKPT_FLAG[@]}"} \
        --device cuda 2>&1 | tee "${LOGS_DIR}/smoke_test.log"

    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Smoke test failed. See ${LOGS_DIR}/smoke_test.log" >&2
        exit 1
    fi

    if [[ "${SMOKE_ONLY}" -eq 1 ]]; then
        echo "Smoke test passed (--smoke-only requested). Exiting cleanly."
        exit 0
    fi
else
    echo "### Stage 1/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# -----------------------------------------------------------------------------
# Stage 2: Fine-Tuning Genentech Enformer
# -----------------------------------------------------------------------------
if run_stage 2; then
    echo ""
    echo "### Stage 2/5: Fine-Tuning Genentech Enformer (${TAG}) ###"

    TRAIN_CMD=(python "${PLAYGROUND_DIR}/finetune_genentech.py"
        --data_dir "${TRAIN_INPUT}"
        --val_data_dir "${VALID_SHARDS}"
        --raw_data_dir "${TRAIN_SHARDS}"
        --weight_source "${WEIGHT_SOURCE}"
        --epochs "${EPOCHS}"
        --batch_size "${BATCH_SIZE}"
        --lr "${LEARNING_RATE}"
        --gradient_accumulation_steps "${GRAD_ACCUM}"
        --mixed_precision "${MIXED_PRECISION}"
        --seed "${SEED}"
        --select_by "${SELECT_BY}"
        --output_dir "${RAW_FINAL_MODEL}"
        --best_model_path "${BEST_MODEL}"
        --checkpoint_dir "${CKPT_DIR}"
        --metadata_dir "${META_DIR}"
        --log_file "${TRAIN_DIRECT_LOG}"
        --shuffle_shards
        --num_workers 4
        --prefetch_factor 4
        --shuffle_buffer_size 2000
        ${TRAIN_CKPT_FLAG[@]+"${TRAIN_CKPT_FLAG[@]}"}
    )

    echo "${TRAIN_CMD[@]}" | tee "${TRAIN_LOG}"
    local_start=$(date +%s)
    "${TRAIN_CMD[@]}" 2>&1 | tee -a "${TRAIN_LOG}"
    train_status="${PIPESTATUS[0]}"

    if [[ "${train_status}" -ne 0 ]]; then
        if [[ -s "${BEST_MODEL}" ]] && [[ $(stat -c '%Y' "${BEST_MODEL}" 2>/dev/null || echo 0) -ge "${local_start}" ]]; then
            echo "WARNING: Training exited with code ${train_status}, but a fresh best checkpoint was saved. Continuing." | tee -a "${TRAIN_LOG}"
        else
            echo "ERROR: Fine-tuning failed for ${TAG}. Diagnostics: ${TRAIN_DIRECT_LOG}" >&2
            exit 1
        fi
    fi
else
    echo "### Stage 2/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# -----------------------------------------------------------------------------
# Stage 3: Checkpoint Selection
# -----------------------------------------------------------------------------
if run_stage 3; then
    echo ""
    echo "### Stage 3/5: Checkpoint Management (${TAG}) ###"
    if [[ -s "${BEST_MODEL}" ]]; then
        SELECTED_CKPT="${BEST_MODEL}"
        echo "Selected best validation checkpoint: ${BEST_MODEL}"
    elif [[ -s "${RAW_FINAL_MODEL}" ]]; then
        SELECTED_CKPT="${RAW_FINAL_MODEL}"
        echo "Selected final epoch checkpoint: ${RAW_FINAL_MODEL}"
    else
        LATEST_STEP_CKPT_NAME="$(find "${CKPT_DIR}" -maxdepth 1 -name '*.pt' ! -name '*final*' ! -name '*best*' -printf '%f\n' 2>/dev/null | sort -V | tail -1 || true)"
        if [[ -n "${LATEST_STEP_CKPT_NAME}" && -s "${CKPT_DIR}/${LATEST_STEP_CKPT_NAME}" ]]; then
            SELECTED_CKPT="${CKPT_DIR}/${LATEST_STEP_CKPT_NAME}"
            echo "Selected latest periodic checkpoint fallback: ${SELECTED_CKPT}"
        else
            echo "ERROR: No checkpoint found in ${CKPT_DIR}" >&2
            exit 1
        fi
    fi
    cp "${SELECTED_CKPT}" "${FINAL_MODEL}"
    echo "Copied selected checkpoint to: ${FINAL_MODEL}"
else
    echo "### Stage 3/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# -----------------------------------------------------------------------------
# Stage 3b: Test Evaluation on Held-Out Shards
# -----------------------------------------------------------------------------
if run_stage 3b; then
    echo ""
    echo "### Stage 3b/5: Standalone Test Evaluation (${TAG}) ###"
    EVAL_CMD=(python "${PLAYGROUND_DIR}/evaluate_genentech.py"
        --model_path "${FINAL_MODEL}"
        --data_dir "${TEST_SHARDS}"
        --batch_size 1
        --print_every 50
        --device cuda
        --mixed_precision "${MIXED_PRECISION}"
        --output_dir "${RESULTS_DIR}"
    )

    echo "${EVAL_CMD[@]}" | tee "${EVAL_LOG}"
    "${EVAL_CMD[@]}" 2>&1 | tee -a "${EVAL_LOG}"
    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Evaluation failed for ${TAG}" >&2
        exit 1
    fi
else
    echo "### Stage 3b/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# -----------------------------------------------------------------------------
# Stage 4: Genome-Wide Inference
# -----------------------------------------------------------------------------
if run_stage 4; then
    echo ""
    echo "### Stage 4/5: Full-Genome Inference (${TAG}) ###"
    INFER_CMD=(python "${PLAYGROUND_DIR}/genentech_inference.py"
        --model_path "${FINAL_MODEL}"
        --genome_dir "${GENOME_DIR}"
        --output_file "${PREDICTIONS_BED}"
        --device cuda
    )

    echo "${INFER_CMD[@]}" | tee "${INFER_LOG}"
    "${INFER_CMD[@]}" 2>&1 | tee -a "${INFER_LOG}"
    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Genome inference failed for ${TAG}" >&2
        exit 1
    fi
    echo "Inference finished: ${PREDICTIONS_BED}"
else
    echo "### Stage 4/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# -----------------------------------------------------------------------------
# Stage 5: Head-to-Head Comparison Against Custom Enformer
# -----------------------------------------------------------------------------
if run_stage 5; then
    echo ""
    echo "### Stage 5/5: Head-to-Head Comparison against Custom Enformer ###"
    if [[ -d "${WORKSPACE_ROOT}/exp_18state_custom_enformer_7cells/results/${TAG}" ]]; then
        CUSTOM_RESULTS_DIR="${WORKSPACE_ROOT}/exp_18state_custom_enformer_7cells/results/${TAG}"
    else
        CUSTOM_RESULTS_DIR="${WORKSPACE_ROOT}/exp_18state_custom_enformer_7cells/results"
    fi

    COMPARE_CMD=(python "${PLAYGROUND_DIR}/compare_models.py"
        --custom_results "${CUSTOM_RESULTS_DIR}"
        --genentech_results "${RESULTS_DIR}"
        --output_dir "${COMPARE_DIR}"
    )

    echo "${COMPARE_CMD[@]}" | tee "${COMPARE_LOG}"
    "${COMPARE_CMD[@]}" 2>&1 | tee -a "${COMPARE_LOG}" || true
    echo "Comparison outputs generated in: ${COMPARE_DIR}"
else
    echo "### Stage 5/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

echo ""
echo "=============================================================================="
echo "Genentech Enformer Pipeline Finished at $(date)"
echo "Artifacts summary:"
echo "  Checkpoint : ${FINAL_MODEL}"
echo "  Results    : ${RESULTS_DIR}"
echo "  Predictions: ${PREDICTIONS_BED}"
echo "  Comparison : ${COMPARE_DIR}"
echo "=============================================================================="

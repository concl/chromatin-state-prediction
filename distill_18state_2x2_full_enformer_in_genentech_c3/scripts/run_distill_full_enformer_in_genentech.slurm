#!/bin/bash
#SBATCH --job-name=distill-full-enformer
#SBATCH --account=pi_ernst
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|A100|L40S|H100|H200
#SBATCH --output=/u/home/a/aparikh/chromatin-state-prediction/distill_18state_2x2_full_enformer_in_genentech_c3/logs/joblog_distill_full_enformer_in_genentech.%j.out

# =============================================================================
# run_distill_full_enformer_in_genentech.slurm
#
# Second half of the "Distillation Theory" (251.3M -> 71.4M params) experiment:
# Takes the original full 11-transformer pretrained Enformer backbone
# (Genentech/enformer-model, human_state_dict.h5) and plugs it directly into
# Genentech's gReLU training architecture and pipeline (playground/finetune_genentech.py
# with EnformerTrunk(n_transformers=11) + ConvHead), holding every hyperparameter,
# shard split, class weight, optimizer, scheduler, and trainer strictly constant
# relative to the baseline 71.4M/1T Genentech run on IHECRE00000001.
#
# Stages:
#   1  : Optional smoke test (run with --from-stage 1 or --smoke-only)
#   2  : Fine-tune playground/finetune_genentech.py --backbone full_enformer
#   3  : Select best checkpoint on valid_shards (by balanced_acc)
#   3b : Evaluate on untouched test_shards (auto-reconstructing 11T from metadata)
#   5  : Print & save complete 2x2 Distillation Matrix comparison
#   4  : Optional genome-wide inference (enable with --with-inference or --only-stage 4)
#
# Usage:
#   sbatch run_distill_full_enformer_in_genentech.slurm
#   sbatch run_distill_full_enformer_in_genentech.slurm --smoke-only
#   sbatch run_distill_full_enformer_in_genentech.slurm --from-stage 1
#   sbatch run_distill_full_enformer_in_genentech.slurm --from-stage 3b
#   sbatch run_distill_full_enformer_in_genentech.slurm --with-inference
#   sbatch --qos=highp --constraint=GTX1080Ti --time=40:00:00 run_distill_full_enformer_in_genentech.slurm
# =============================================================================

set -uo pipefail

# -----------------------------------------------------------------------------
# 0. Options & baseline-matched hyperparameters (strictly constant)
# -----------------------------------------------------------------------------
TAG="${TAG:-IHECRE00000001}"
FROM_STAGE="${FROM_STAGE:-2}"
ONLY_STAGE="${ONLY_STAGE:-}"
SMOKE_ONLY=0
WITH_INFERENCE="${WITH_INFERENCE:-0}"
FULL_CKPT_PATH="${FULL_CKPT_PATH:-}"

EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-10}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
WARMUP_STEPS="${WARMUP_STEPS:-100}"
SEED="${SEED:-42}"
WEIGHT_SOURCE="${WEIGHT_SOURCE:-raw}"
SELECT_BY="${SELECT_BY:-balanced_acc}"
VAL_MAX_WINDOWS="${VAL_MAX_WINDOWS:-0}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-auto}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
SHUFFLE_BUFFER_SIZE="${SHUFFLE_BUFFER_SIZE:-2000}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)
            TAG="$2"
            shift 2
            ;;
        --from-stage)
            FROM_STAGE="$2"
            shift 2
            ;;
        --stage|--only-stage)
            ONLY_STAGE="$2"
            shift 2
            ;;
        --smoke-only)
            SMOKE_ONLY=1
            ONLY_STAGE=1
            shift
            ;;
        --with-inference)
            WITH_INFERENCE=1
            shift
            ;;
        --genentech-ckpt-path|--genentech_ckpt_path)
            FULL_CKPT_PATH="$2"
            shift 2
            ;;
        --gradient-checkpointing|--gradient_checkpointing)
            GRADIENT_CHECKPOINTING="$2"
            shift 2
            ;;
        --mixed-precision|--mixed_precision)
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
            sed -n '14,38p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# 1. Cluster / environment setup
# -----------------------------------------------------------------------------
echo "=============================================================================="
echo "Distillation Experiment: Full Enformer (251.3M/11T) in Genentech gReLU Pipeline"
echo "Job ID   : ${SLURM_JOB_ID:-local}"
echo "Hostname : $(hostname -s)"
echo "Start    : $(date)"
echo "=============================================================================="

module purge 2>/dev/null || true
module load cuda/11.8 2>/dev/null || true

ENV_PREFIX="${HOME}/.conda/envs/luke"
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "ERROR: expected Python environment not found at ${ENV_PREFIX}/bin/python" >&2
    exit 1
fi
export CONDA_PREFIX="${ENV_PREFIX}"
export CONDA_DEFAULT_ENV="luke"
export PATH="${ENV_PREFIX}/bin:${PATH}"

echo "Python: $(which python) ($(python --version 2>&1))"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi || true
fi
echo "=============================================================================="

# -----------------------------------------------------------------------------
# 2. Resolve repository root safely (handles Slurm spooling)
# -----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${SCRIPT_DIR}" == /var/spool/slurmd/* || "${SCRIPT_DIR}" == /work/* ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/finetune_genentech.py" ]]; then
        SCRIPT_DIR="$(cd "${SLURM_SUBMIT_DIR}/scripts" && pwd)"
    elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/finetune_genentech.py" ]]; then
        SCRIPT_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
    elif [[ -d "/u/home/a/aparikh/chromatin-state-prediction/distill_18state_2x2_full_enformer_in_genentech_c3/scripts" ]]; then
        SCRIPT_DIR="/u/home/a/aparikh/chromatin-state-prediction/distill_18state_2x2_full_enformer_in_genentech_c3/scripts"
    elif [[ -d "${HOME}/chromatin-state-prediction/distill_18state_2x2_full_enformer_in_genentech_c3/scripts" ]]; then
        SCRIPT_DIR="${HOME}/chromatin-state-prediction/distill_18state_2x2_full_enformer_in_genentech_c3/scripts"
    fi
fi

ENFORMER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${ENFORMER_DIR}/.." && pwd)"
PLAYGROUND_DIR="${SCRIPT_DIR}"
SAMPLE_DIR="${WORKSPACE_ROOT}/enformer_core_architecture/shared_data"
SCRATCH_ROOT="${SCRATCH_ROOT:-/u/scratch/a/aparikh/enformer}"

cd "${ENFORMER_DIR}"
export PYTHONPATH="${PYTHONPATH:-}:${ENFORMER_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export POLARS_SKIP_CPU_CHECK=1
export PYTHONUNBUFFERED=1

if [[ ! -d "${SCRATCH_ROOT}" || ! -w "${SCRATCH_ROOT}" ]]; then
    echo "ERROR: scratch root missing or not writable: ${SCRATCH_ROOT}" >&2
    exit 1
fi

stage_order() {
    case "$1" in
        1)  echo 1 ;;
        2)  echo 2 ;;
        3)  echo 3 ;;
        3b) echo 4 ;;
        5)  echo 5 ;;
        4)  echo 6 ;;
        *)  echo 99 ;;
    esac
}
CURRENT_STAGE_NUM="$(stage_order "${FROM_STAGE}")"
run_stage() {
    if [[ -n "${ONLY_STAGE}" ]]; then
        [[ "$1" == "${ONLY_STAGE}" ]]
    else
        [[ "$(stage_order "$1")" -ge "${CURRENT_STAGE_NUM}" ]]
    fi
}

# -----------------------------------------------------------------------------
# 3. Verify read-only shards and configure scratch-symlinked outputs
# -----------------------------------------------------------------------------
SHARD_DIR="${SAMPLE_DIR}/binned_dataframe_${TAG}"
TRAIN_SHARDS="${SHARD_DIR}/train_shards"
STRAT_SHARDS="${SHARD_DIR}/train_shards_stratified"
VALID_SHARDS="${SHARD_DIR}/valid_shards"
TEST_SHARDS="${SHARD_DIR}/test_shards"
GENOME_DIR="${SAMPLE_DIR}/human_genome"

for d in "${TRAIN_SHARDS}" "${STRAT_SHARDS}" "${VALID_SHARDS}" "${TEST_SHARDS}"; do
    if [[ ! -d "${d}" ]] || [[ -z "$(ls -A "${d}" 2>/dev/null)" ]]; then
        echo "ERROR: required existing shard directory missing/empty: ${d}" >&2
        echo "       This experiment reuses existing shards strictly read-only." >&2
        exit 1
    fi
done

if [[ -z "${FULL_CKPT_PATH}" ]]; then
    if [[ -f "${SCRATCH_ROOT}/models/human_state_dict.h5" ]]; then
        FULL_CKPT_PATH="${SCRATCH_ROOT}/models/human_state_dict.h5"
    else
        FULL_CKPT_PATH="$(find "${HOME}/.cache/huggingface/hub/models--Genentech--enformer-model" -name "human_state_dict.h5" 2>/dev/null | head -1 || true)"
    fi
fi

SMOKE_CKPT_FLAG=()
TRAIN_CKPT_FLAG=()
if [[ -n "${FULL_CKPT_PATH}" && -f "${FULL_CKPT_PATH}" ]]; then
    SMOKE_CKPT_FLAG=(--ckpt_path "${FULL_CKPT_PATH}")
    TRAIN_CKPT_FLAG=(--genentech_ckpt_path "${FULL_CKPT_PATH}")
fi

# Heavy checkpoints and optional genome predictions live on /u/scratch and are
# symlinked into ~/enformer/playground/ to protect the 60 GB /u/home quota.
SCRATCH_CKPT_DIR="${SCRATCH_ROOT}/playground/checkpoints_genentech_${TAG}_full_enformer"
CKPT_DIR="${ENFORMER_DIR}/checkpoints/checkpoints_genentech_${TAG}_full_enformer"

mkdir -p "${SCRATCH_ROOT}/playground"
if [[ -L "${CKPT_DIR}" ]]; then
    mkdir -p "$(readlink -m "${CKPT_DIR}")"
elif [[ -d "${CKPT_DIR}" ]]; then
    mkdir -p "${SCRATCH_CKPT_DIR}"
    if [[ -n "$(ls -A "${CKPT_DIR}" 2>/dev/null)" ]]; then
        cp -a "${CKPT_DIR}/." "${SCRATCH_CKPT_DIR}/"
    fi
    rm -rf "${CKPT_DIR}"
    ln -s "${SCRATCH_CKPT_DIR}" "${CKPT_DIR}"
else
    mkdir -p "${SCRATCH_CKPT_DIR}"
    ln -s "${SCRATCH_CKPT_DIR}" "${CKPT_DIR}"
fi

RUN_DIR="${PLAYGROUND_DIR}/genentech/full_enformer_${TAG}"
LOGS_DIR="${RUN_DIR}/logs"
RESULTS_DIR="${RUN_DIR}/results"
META_DIR="${RUN_DIR}/metadata"
COMPARE_DIR="${RUN_DIR}/comparison"
mkdir -p "${CKPT_DIR}" "${LOGS_DIR}" "${RESULTS_DIR}" "${META_DIR}" "${COMPARE_DIR}"

RAW_FINAL_MODEL="${CKPT_DIR}/genentech_${TAG}_full_enformer_raw_final.pt"
BEST_MODEL="${CKPT_DIR}/genentech_${TAG}_full_enformer_best.pt"
FINAL_MODEL="${CKPT_DIR}/genentech_${TAG}_full_enformer_final.pt"
SCRATCH_PRED_FILE="${SCRATCH_ROOT}/playground/predictions_genentech_${TAG}_full_enformer_all_chromosomes.bed.gz"
HOME_PRED_LINK="${ENFORMER_DIR}/predictions/predictions_genentech_${TAG}_full_enformer_all_chromosomes.bed.gz"

TRAIN_LOG="${LOGS_DIR}/train.log"
TRAIN_DIRECT_LOG="${LOGS_DIR}/train.direct.log"
EVAL_LOG="${LOGS_DIR}/evaluate.log"
INFER_LOG="${LOGS_DIR}/inference.log"
COMPARE_LOG="${LOGS_DIR}/compare.log"

echo ""
echo "=============================================================================="
echo " Full Enformer in Genentech gReLU Pipeline (${TAG}, backbone=full_enformer)"
echo "=============================================================================="
echo "  Pretrained weights   : ${FULL_CKPT_PATH:-HF auto-download}"
echo "  Train shards (strat) : ${STRAT_SHARDS}"
echo "  Raw shards (weights) : ${TRAIN_SHARDS}"
echo "  Valid shards         : ${VALID_SHARDS}"
echo "  Test shards          : ${TEST_SHARDS}"
echo "  Checkpoint dir       : ${CKPT_DIR} -> $(readlink -f "${CKPT_DIR}")"
echo "  Predictions target   : ${SCRATCH_PRED_FILE} (symlinked to ${HOME_PRED_LINK})"
echo "  Results dir          : ${RESULTS_DIR}"
echo "  Metadata dir         : ${META_DIR}"
echo "  Comparison dir       : ${COMPARE_DIR}"
echo "  Hyperparams          : epochs=${EPOCHS}, bs=${BATCH_SIZE}, grad_accum=${GRAD_ACCUM}, lr=${LEARNING_RATE}, warmup=${WARMUP_STEPS}, seed=${SEED}, weight_source=${WEIGHT_SOURCE}, select_by=${SELECT_BY}, mp=${MIXED_PRECISION}, ckpt=${GRADIENT_CHECKPOINTING}"
echo "=============================================================================="

# --- Stage 1: Optional Smoke Test ---
if run_stage 1; then
    echo ""
    echo "### Stage 1: Smoke Test (backbone=full_enformer) ###"
    python scripts/smoke_test_genentech.py \
        --backbone full_enformer \
        --gradient_checkpointing "${GRADIENT_CHECKPOINTING}" \
        --data_dir "${TRAIN_INPUT:-${STRAT_SHARDS}}" \
        --val_data_dir "${VALID_SHARDS}" \
        ${SMOKE_CKPT_FLAG[@]+"${SMOKE_CKPT_FLAG[@]}"} \
        --device cuda 2>&1 | tee "${LOGS_DIR}/smoke_test.log"

    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Stage 1 smoke test failed. See ${LOGS_DIR}/smoke_test.log" >&2
        exit 1
    fi
    if [[ "${SMOKE_ONLY}" -eq 1 ]]; then
        echo "Smoke test passed (--smoke-only requested). Exiting cleanly."
        exit 0
    fi
else
    echo "### Stage 1: SKIPPED (default starts at Stage 2; use --from-stage 1 to include) ###"
fi

# --- Stage 2: Fine-tuning ---
if run_stage 2; then
    echo ""
    echo "### Stage 2: Fine-tuning ${TAG} (backbone=full_enformer) ###"
    TRAIN_CMD=(python scripts/finetune_genentech.py
        --backbone full_enformer
        --gradient_checkpointing "${GRADIENT_CHECKPOINTING}"
        --data_dir "${STRAT_SHARDS}"
        --val_data_dir "${VALID_SHARDS}"
        --raw_data_dir "${TRAIN_SHARDS}"
        --weight_source "${WEIGHT_SOURCE}"
        --epochs "${EPOCHS}"
        --batch_size "${BATCH_SIZE}"
        --gradient_accumulation_steps "${GRAD_ACCUM}"
        --lr "${LEARNING_RATE}"
        --warmup_steps "${WARMUP_STEPS}"
        --seed "${SEED}"
        --select_by "${SELECT_BY}"
        --val_max_windows "${VAL_MAX_WINDOWS}"
        --mixed_precision "${MIXED_PRECISION}"
        --shuffle_shards
        --num_workers "${NUM_WORKERS}"
        --prefetch_factor "${PREFETCH_FACTOR}"
        --shuffle_buffer_size "${SHUFFLE_BUFFER_SIZE}"
        --output_dir "${RAW_FINAL_MODEL}"
        --best_model_path "${BEST_MODEL}"
        --checkpoint_dir "${CKPT_DIR}"
        --metadata_dir "${META_DIR}"
        --log_file "${TRAIN_DIRECT_LOG}"
        ${TRAIN_CKPT_FLAG[@]+"${TRAIN_CKPT_FLAG[@]}"}
    )

    echo "${TRAIN_CMD[@]}" | tee "${TRAIN_LOG}"
    TRAIN_START="$(date +%s)"
    "${TRAIN_CMD[@]}" 2>&1 | tee -a "${TRAIN_LOG}"
    TRAIN_EXIT="${PIPESTATUS[0]}"
    echo "Stage 2 exit code: ${TRAIN_EXIT} ($(date))" | tee -a "${TRAIN_LOG}"

    if [[ "${TRAIN_EXIT}" -ne 0 ]]; then
        if [[ -s "${BEST_MODEL}" ]] && [[ "$(stat -c '%Y' "${BEST_MODEL}" 2>/dev/null || echo 0)" -ge "${TRAIN_START}" ]]; then
            echo "WARNING: training exited ${TRAIN_EXIT}, but fresh ${BEST_MODEL} exists; continuing." | tee -a "${TRAIN_LOG}" >&2
        else
            echo "ERROR: Stage 2 failed for ${TAG}. See ${TRAIN_DIRECT_LOG}" >&2
            exit 1
        fi
    fi
else
    echo "### Stage 2: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# --- Stage 3: Best checkpoint selection on valid_shards ---
if run_stage 3; then
    echo ""
    echo "### Stage 3: Best checkpoint selection (${TAG}) ###"
    SELECTED_CKPT=""
    if [[ -s "${BEST_MODEL}" ]]; then
        SELECTED_CKPT="${BEST_MODEL}"
        echo "Selected best validation checkpoint: ${BEST_MODEL}"
    elif [[ -s "${RAW_FINAL_MODEL}" ]]; then
        SELECTED_CKPT="${RAW_FINAL_MODEL}"
        echo "Selected final epoch checkpoint: ${RAW_FINAL_MODEL}"
    else
        LATEST_STEP="$(find "${CKPT_DIR}" -maxdepth 1 -name 'enformer_step_*.pt' -printf '%f\n' 2>/dev/null | sort -t_ -k3 -n | tail -1 || true)"
        if [[ -n "${LATEST_STEP}" && -s "${CKPT_DIR}/${LATEST_STEP}" ]]; then
            SELECTED_CKPT="${CKPT_DIR}/${LATEST_STEP}"
            echo "Selected latest periodic checkpoint fallback: ${SELECTED_CKPT}"
        else
            echo "ERROR: no checkpoint found in ${CKPT_DIR}" >&2
            exit 1
        fi
    fi
    cp "${SELECTED_CKPT}" "${FINAL_MODEL}" || exit 1
    echo "Designated checkpoint: ${FINAL_MODEL}"
else
    echo "### Stage 3: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# --- Stage 3b: Test evaluation on untouched test_shards ---
if run_stage 3b; then
    echo ""
    echo "### Stage 3b: Held-out test evaluation (${TAG}) ###"
    if [[ ! -s "${FINAL_MODEL}" ]]; then
        echo "ERROR: checkpoint not found for evaluation: ${FINAL_MODEL}" >&2
        exit 1
    fi
    # Omit --backbone to confirm automatic 11-layer reconstruction from checkpoint metadata
    EVAL_CMD=(python scripts/evaluate_genentech.py
        --model_path "${FINAL_MODEL}"
        --data_dir "${TEST_SHARDS}"
        --batch_size 1
        --print_every 50
        --device cuda
        --mixed_precision "${MIXED_PRECISION}"
        --output_dir "${RESULTS_DIR}"
    )
    echo "${EVAL_CMD[@]}" | tee "${EVAL_LOG}"
    "${EVAL_CMD[@]}" 2>&1 | tee -a "${EVAL_LOG}" || exit 1
else
    echo "### Stage 3b: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# --- Stage 5: 2x2 Distillation Matrix Comparison ---
if run_stage 5; then
    echo ""
    echo "### Stage 5: 2x2 Distillation Matrix Comparison (${TAG}) ###"
    COMPARE_CMD=(python scripts/compare_models.py
        --distillation_matrix
        --tag "${TAG}"
        --full_in_genentech_results "${RESULTS_DIR}"
        --output_dir "${COMPARE_DIR}"
    )
    echo "${COMPARE_CMD[@]}" | tee "${COMPARE_LOG}"
    "${COMPARE_CMD[@]}" 2>&1 | tee -a "${COMPARE_LOG}" || true
else
    echo "### Stage 5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# --- Stage 4: Optional genome-wide inference ---
if [[ "${ONLY_STAGE}" == "4" || "${WITH_INFERENCE}" -eq 1 ]]; then
    if run_stage 4; then
        echo ""
        echo "### Stage 4: Full-genome inference (${TAG}) ###"
        INFER_CMD=(python scripts/genentech_inference.py
            --model_path "${FINAL_MODEL}"
            --genome_dir "${GENOME_DIR}"
            --output_file "${SCRATCH_PRED_FILE}"
            --device cuda
        )
        echo "${INFER_CMD[@]}" | tee "${INFER_LOG}"
        "${INFER_CMD[@]}" 2>&1 | tee -a "${INFER_LOG}" || exit 1
        ln -sfn "${SCRATCH_PRED_FILE}" "${HOME_PRED_LINK}"
        echo "Symlinked predictions: ${HOME_PRED_LINK} -> ${SCRATCH_PRED_FILE}"
    fi
else
    echo "### Stage 4: SKIPPED (pass --with-inference or --only-stage 4 to run genome inference) ###"
fi

echo ""
echo "=============================================================================="
echo "Full Enformer in Genentech gReLU Pipeline Finished at $(date)"
echo "Artifacts summary:"
echo "  Checkpoints : ${CKPT_DIR} -> $(readlink -f "${CKPT_DIR}")"
echo "  Results     : ${RESULTS_DIR}"
echo "  Comparison  : ${COMPARE_DIR}"
echo "  Predictions : ${HOME_PRED_LINK} (when Stage 4 runs)"
echo "=============================================================================="

#!/bin/bash
# =============================================================================
# run_genentech_isoparam.sh
#
# Controlled 1T Iso-Parameter Ablation Pipeline (~229.9M active params, 1T):
#   Stage 1  : 14-check GPU smoke test (param parity, step-0 1T parity,
#              strict zero cross-position mixing, 2-step gradient wakeup, reload)
#   Stage 2  : Fine-tune Genentech 1T + 10x Pointwise Residual FFN blocks
#   Stage 3  : Best checkpoint selection (balanced_acc on valid_shards)
#   Stage 3b : Held-out test evaluation (1,735,552 bins)
#   Stage 5  : 7-model Depth vs. Parameter Count comparison report
#   Stage 4  : Optional full-genome inference (skipped with --skip-inference)
# =============================================================================

set -uo pipefail

TAG="${TAG:-IHECRE00000001}"
N_FFN_BLOCKS="${N_FFN_BLOCKS:-10}"
RESIDUAL_INIT="${RESIDUAL_INIT:-zero}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-auto}"
SKIP_INFERENCE="${SKIP_INFERENCE:-0}"
FROM_STAGE="${FROM_STAGE:-1}"
ONLY_STAGE="${ONLY_STAGE:-}"

EPOCHS="${EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-10}"
WARMUP_STEPS="${WARMUP_STEPS:-100}"
SEED="${SEED:-42}"
WEIGHT_SOURCE="${WEIGHT_SOURCE:-raw}"
SELECT_BY="${SELECT_BY:-balanced_acc}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
SHUFFLE_BUFFER_SIZE="${SHUFFLE_BUFFER_SIZE:-2000}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag) TAG="$2"; shift 2 ;;
        --n-ffn-blocks) N_FFN_BLOCKS="$2"; shift 2 ;;
        --residual-init) RESIDUAL_INIT="$2"; shift 2 ;;
        --skip-inference) SKIP_INFERENCE=1; shift ;;
        --from-stage) FROM_STAGE="$2"; shift 2 ;;
        --only-stage|--stage) ONLY_STAGE="$2"; shift 2 ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 1 ;;
    esac
done

echo "=============================================================================="
echo "Genentech 1T Iso-Parameter Control Pipeline (~229.9M active, n_transformers=1)"
echo "Job ID   : ${SLURM_JOB_ID:-local}"
echo "Hostname : $(hostname -s)"
echo "Start    : $(date)"
echo "=============================================================================="

module purge 2>/dev/null || true
module load cuda/11.8 2>/dev/null || true

ENV_PREFIX="${HOME}/.conda/envs/luke"
export CONDA_PREFIX="${ENV_PREFIX}"
export CONDA_DEFAULT_ENV="luke"
export PATH="${ENV_PREFIX}/bin:${PATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export POLARS_SKIP_CPU_CHECK=1
export PYTHONUNBUFFERED=1

echo "Python: $(which python) ($(python --version 2>&1))"
nvidia-smi 2>/dev/null || true
echo "=============================================================================="

EXP_DIR="/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_isoparam"
WORKSPACE_ROOT="$(cd "${EXP_DIR}/.." && pwd)"
SCRIPTS_DIR="${EXP_DIR}/scripts"
SAMPLE_DIR="${WORKSPACE_ROOT}/enformer_core_architecture/shared_data"
SCRATCH_ROOT="${SCRATCH_ROOT:-/u/scratch/a/aparikh/enformer}"

cd "${EXP_DIR}"
export PYTHONPATH="${PYTHONPATH:-}:${EXP_DIR}"

DATASET_DIR="${SAMPLE_DIR}/binned_dataframe_${TAG}"
TRAIN_SHARDS="${DATASET_DIR}/train_shards"
STRAT_SHARDS="${DATASET_DIR}/train_shards_stratified"
VALID_SHARDS="${DATASET_DIR}/valid_shards"
TEST_SHARDS="${DATASET_DIR}/test_shards"
GENOME_DIR="${SAMPLE_DIR}/human_genome"

for d in "${TRAIN_SHARDS}" "${STRAT_SHARDS}" "${VALID_SHARDS}" "${TEST_SHARDS}"; do
    if [[ ! -d "${d}" ]] || [[ -z "$(ls -A "${d}" 2>/dev/null)" ]]; then
        echo "ERROR: required shard directory missing/empty: ${d}" >&2
        exit 1
    fi
done

GENENTECH_LOCAL_CKPT="${SCRATCH_ROOT}/models/model.ckpt"
CKPT_ARG_SMOKE=()
CKPT_ARG_TRAIN=()
if [[ -f "${GENENTECH_LOCAL_CKPT}" ]]; then
    echo "Pretrained checkpoint: ${GENENTECH_LOCAL_CKPT}"
    CKPT_ARG_SMOKE=(--ckpt_path "${GENENTECH_LOCAL_CKPT}")
    CKPT_ARG_TRAIN=(--genentech_ckpt_path "${GENENTECH_LOCAL_CKPT}")
fi

RUN_TAG="1t_isoparam"
SCRATCH_CKPT_DIR="${SCRATCH_ROOT}/playground/checkpoints_genentech_${TAG}_${RUN_TAG}"
LOCAL_CKPT_LINK="${EXP_DIR}/checkpoints/checkpoints_${TAG}_${RUN_TAG}"
mkdir -p "${SCRATCH_CKPT_DIR}" "${EXP_DIR}/checkpoints" "${EXP_DIR}/logs" "${EXP_DIR}/metadata" "${EXP_DIR}/results" "${EXP_DIR}/comparison" "${EXP_DIR}/predictions"
ln -sfn "${SCRATCH_CKPT_DIR}" "${LOCAL_CKPT_LINK}"

SCRATCH_PRED_FILE="${SCRATCH_ROOT}/playground/predictions_genentech_${TAG}_${RUN_TAG}_all_chromosomes.bed.gz"
LOCAL_PRED_LINK="${EXP_DIR}/predictions/predictions_genentech_${TAG}_${RUN_TAG}_all_chromosomes.bed.gz"

RAW_FINAL_MODEL="${LOCAL_CKPT_LINK}/genentech_${TAG}_${RUN_TAG}_raw_final.pt"
BEST_MODEL="${LOCAL_CKPT_LINK}/genentech_${TAG}_${RUN_TAG}_best.pt"
FINAL_MODEL="${LOCAL_CKPT_LINK}/genentech_${TAG}_${RUN_TAG}_final.pt"

LOGS_DIR="${EXP_DIR}/logs"
META_DIR="${EXP_DIR}/metadata"
RESULTS_DIR="${EXP_DIR}/results"
COMPARE_DIR="${EXP_DIR}/comparison"

stage_order() {
    case "$1" in
        1) echo 1 ;;
        2) echo 2 ;;
        3) echo 3 ;;
        3b) echo 4 ;;
        5) echo 5 ;;
        4) echo 6 ;;
        *) echo 99 ;;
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

# Stage 1: Unit Tests + 14-check Smoke Test
if run_stage 1; then
    echo ""
    echo "### Stage 1a/5: Unit Test Suite (1T Iso-Param Control) ###"
    python "${SCRIPTS_DIR}/test_genentech_isoparam.py" 2>&1 | tee "${LOGS_DIR}/unit_tests.log"
    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Unit tests failed. See ${LOGS_DIR}/unit_tests.log" >&2
        exit 1
    fi

    echo ""
    echo "### Stage 1b/5: 14-Check GPU Smoke Test (1T Iso-Param Control) ###"
    python "${SCRIPTS_DIR}/smoke_test_genentech_isoparam.py" \
        --data_dir "${STRAT_SHARDS}" \
        --val_data_dir "${VALID_SHARDS}" \
        --n_ffn_blocks "${N_FFN_BLOCKS}" \
        --residual_init "${RESIDUAL_INIT}" \
        --gradient_checkpointing "${GRADIENT_CHECKPOINTING}" \
        ${CKPT_ARG_SMOKE[@]+"${CKPT_ARG_SMOKE[@]}"} \
        --device cuda 2>&1 | tee "${LOGS_DIR}/smoke_test.log"
    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Smoke test failed. See ${LOGS_DIR}/smoke_test.log" >&2
        exit 1
    fi
fi

# Stage 2: Fine-Tuning
if run_stage 2; then
    echo ""
    echo "### Stage 2/5: Fine-Tuning Genentech 1T Iso-Param (${TAG}) ###"
    python "${SCRIPTS_DIR}/finetune_genentech_isoparam.py" \
        --data_dir "${STRAT_SHARDS}" \
        --val_data_dir "${VALID_SHARDS}" \
        --raw_data_dir "${TRAIN_SHARDS}" \
        --weight_source "${WEIGHT_SOURCE}" \
        --epochs "${EPOCHS}" \
        --batch_size "${BATCH_SIZE}" \
        --lr "${LEARNING_RATE}" \
        --gradient_accumulation_steps "${GRAD_ACCUM}" \
        --warmup_steps "${WARMUP_STEPS}" \
        --n_ffn_blocks "${N_FFN_BLOCKS}" \
        --residual_init "${RESIDUAL_INIT}" \
        --gradient_checkpointing "${GRADIENT_CHECKPOINTING}" \
        --mixed_precision "${MIXED_PRECISION}" \
        --seed "${SEED}" \
        --select_by "${SELECT_BY}" \
        --output_dir "${RAW_FINAL_MODEL}" \
        --best_model_path "${BEST_MODEL}" \
        --checkpoint_dir "${LOCAL_CKPT_LINK}" \
        --metadata_dir "${META_DIR}" \
        --log_file "${LOGS_DIR}/train.direct.log" \
        --shuffle_shards \
        --num_workers "${NUM_WORKERS}" \
        --prefetch_factor "${PREFETCH_FACTOR}" \
        --shuffle_buffer_size "${SHUFFLE_BUFFER_SIZE}" \
        ${CKPT_ARG_TRAIN[@]+"${CKPT_ARG_TRAIN[@]}"} 2>&1 | tee "${LOGS_DIR}/train.log"
    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Fine-tuning failed. See ${LOGS_DIR}/train.direct.log" >&2
        exit 1
    fi
fi

# Stage 3: Best Checkpoint Selection
if run_stage 3; then
    echo ""
    echo "### Stage 3/5: Best Checkpoint Selection ###"
    if [[ -s "${BEST_MODEL}" ]]; then
        cp "${BEST_MODEL}" "${FINAL_MODEL}"
        echo "Selected best checkpoint: ${BEST_MODEL} -> ${FINAL_MODEL}"
    elif [[ -s "${RAW_FINAL_MODEL}" ]]; then
        cp "${RAW_FINAL_MODEL}" "${FINAL_MODEL}"
        echo "Selected final checkpoint: ${RAW_FINAL_MODEL} -> ${FINAL_MODEL}"
    else
        echo "ERROR: No checkpoint found in ${LOCAL_CKPT_LINK}" >&2
        exit 1
    fi
fi

# Stage 3b: Held-Out Test Evaluation
if run_stage 3b; then
    echo ""
    echo "### Stage 3b/5: Held-Out Test Evaluation (${TAG}) ###"
    python "${SCRIPTS_DIR}/evaluate_genentech_isoparam.py" \
        --model_path "${FINAL_MODEL}" \
        --data_dir "${TEST_SHARDS}" \
        --batch_size 1 \
        --print_every 50 \
        --device cuda \
        --mixed_precision "${MIXED_PRECISION}" \
        --output_dir "${RESULTS_DIR}" 2>&1 | tee "${LOGS_DIR}/evaluate.log"
    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Evaluation failed." >&2
        exit 1
    fi
fi

# Stage 5: 7-Model Comparison Report
if run_stage 5; then
    echo ""
    echo "### Stage 5/5: Depth vs. Parameter Count Comparison ###"
    python "${SCRIPTS_DIR}/compare_isoparam_theory.py" \
        --tag "${TAG}" \
        --isoparam_results "${RESULTS_DIR}/metrics.json" \
        --output_dir "${COMPARE_DIR}" 2>&1 | tee "${LOGS_DIR}/compare.log" || true
fi

# Stage 4: Optional Full-Genome Inference
if [[ "${SKIP_INFERENCE}" -eq 0 ]] && run_stage 4; then
    echo ""
    echo "### Stage 4/5: Full-Genome Inference (${TAG}) ###"
    python "${SCRIPTS_DIR}/genentech_isoparam_inference.py" \
        --model_path "${FINAL_MODEL}" \
        --genome_dir "${GENOME_DIR}" \
        --output_file "${SCRATCH_PRED_FILE}" \
        --mixed_precision "${MIXED_PRECISION}" \
        --device cuda 2>&1 | tee "${LOGS_DIR}/inference.log"
    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Inference failed." >&2
        exit 1
    fi
    ln -sfn "${SCRATCH_PRED_FILE}" "${LOCAL_PRED_LINK}"
fi

echo ""
echo "=============================================================================="
echo "Genentech 1T Iso-Parameter Control Pipeline Finished at $(date)"
echo "  Checkpoint : ${FINAL_MODEL}"
echo "  Results    : ${RESULTS_DIR}"
echo "  Comparison : ${COMPARE_DIR}"
echo "=============================================================================="

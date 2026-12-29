#!/bin/bash
# =============================================================================
# genentech_11tx_ablation/run_genentech_11tx.sh
#
# Inverse Controlled Transformer-Depth Ablation ("Transformer Theory"):
# Expands Genentech's pruned 1-transformer gReLU Enformer (71.4M backbone) to
# 11 transformer layers (229.8M backbone / 229.9M total) while keeping data,
# splits, class weights, optimizer, LR, seed, precision, and selection strictly
# identical to the baseline finetune_genentech.py run.
#
# Stages:
#   1  : Smoke test (1 -> 11 expansion, forward/backward, reload verification)
#   2  : Fine-tuning Genentech 11-layer Enformer
#   3  : Best checkpoint selection on valid_shards (by balanced_acc)
#   3b : Held-out test evaluation on untouched test_shards
#   5  : 4-way Transformer Theory comparison (Custom 11T, Custom 0T, Gen 1T, Gen 11T)
#   4  : Full-genome inference (optional; skip with --skip-inference)
# =============================================================================

set -uo pipefail

TAG="${TAG:-IHECRE00000001}"
NUM_TRANSFORMER_LAYERS="${NUM_TRANSFORMER_LAYERS:-11}"
INIT_STRATEGY="${INIT_STRATEGY:-scratch}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-auto}"
WARMUP_FREEZE_EPOCHS="${WARMUP_FREEZE_EPOCHS:-0}"
NEW_LAYERS_LR="${NEW_LAYERS_LR:-}"
NEW_LAYERS_LR_MULT="${NEW_LAYERS_LR_MULT:-1.0}"

FROM_STAGE="${FROM_STAGE:-1}"
ONLY_STAGE="${ONLY_STAGE:-}"
SMOKE_ONLY=0
SKIP_INFERENCE="${SKIP_INFERENCE:-0}"

# Baseline finetune_genentech.py hyperparameters (strictly constant)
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
        --num-transformer-layers|--num_transformer_layers) NUM_TRANSFORMER_LAYERS="$2"; shift 2 ;;
        --init-strategy|--init_strategy) INIT_STRATEGY="$2"; shift 2 ;;
        --gradient-checkpointing|--gradient_checkpointing) GRADIENT_CHECKPOINTING="$2"; shift 2 ;;
        --warmup-freeze-epochs|--warmup_freeze_epochs) WARMUP_FREEZE_EPOCHS="$2"; shift 2 ;;
        --new-layers-lr|--new_layers_lr) NEW_LAYERS_LR="$2"; shift 2 ;;
        --new-layers-lr-mult|--new_layers_lr_mult) NEW_LAYERS_LR_MULT="$2"; shift 2 ;;
        --from-stage) FROM_STAGE="$2"; shift 2 ;;
        --stage|--only-stage) ONLY_STAGE="$2"; shift 2 ;;
        --smoke-only) SMOKE_ONLY=1; ONLY_STAGE=1; shift ;;
        --skip-inference) SKIP_INFERENCE=1; shift ;;
        --mixed-precision|--mixed_precision) MIXED_PRECISION="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --lr) LEARNING_RATE="$2"; shift 2 ;;
        --help) sed -n '1,24p' "$0"; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 1 ;;
    esac
done

echo "=============================================================================="
echo "Genentech 11-Layer Transformer Expansion Pipeline"
echo "Job ID   : ${SLURM_JOB_ID:-local}"
echo "Hostname : $(hostname -s)"
echo "Start    : $(date)"
echo "=============================================================================="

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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export POLARS_SKIP_CPU_CHECK=1
export PYTHONUNBUFFERED=1

echo "Python: $(which python) ($(python --version 2>&1))"
nvidia-smi 2>/dev/null || true
echo "=============================================================================="

# Resolve repo root safely (handles Slurm spooling)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${SCRIPT_DIR}" == /var/spool/slurmd/* || "${SCRIPT_DIR}" == /work/* ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/finetune_genentech.py" ]]; then
        EXP_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
    elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/finetune_genentech.py" ]]; then
        EXP_DIR="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
    elif [[ -d "/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_to_11t_scratch" ]]; then
        EXP_DIR="/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_to_11t_scratch"
    else
        EXP_DIR="${HOME}/chromatin-state-prediction/ablation_18state_genentech_1t_to_11t_scratch"
    fi
elif [[ -f "${SCRIPT_DIR}/finetune_genentech.py" ]]; then
    EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
    EXP_DIR="/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_to_11t_scratch"
fi

ENFORMER_DIR="${EXP_DIR}"
WORKSPACE_ROOT="$(cd "${EXP_DIR}/.." && pwd)"
SCRIPTS_DIR="${EXP_DIR}/scripts"
PLAYGROUND_DIR="${SCRIPTS_DIR}"
SAMPLE_DIR="${WORKSPACE_ROOT}/enformer_core_architecture/shared_data"
SCRATCH_ROOT="${SCRATCH_ROOT:-/u/scratch/a/aparikh/enformer}"

cd "${ENFORMER_DIR}"
export PYTHONPATH="${PYTHONPATH:-}:${ENFORMER_DIR}"

if [[ ! -d "${SCRATCH_ROOT}" || ! -w "${SCRATCH_ROOT}" ]]; then
    echo "ERROR: scratch root missing or not writable: ${SCRATCH_ROOT}" >&2
    exit 1
fi

# Strictly read-only reuse of existing shards
DATASET_DIR="${SAMPLE_DIR}/binned_dataframe_${TAG}"
TRAIN_SHARDS="${DATASET_DIR}/train_shards"
STRAT_SHARDS="${DATASET_DIR}/train_shards_stratified"
VALID_SHARDS="${DATASET_DIR}/valid_shards"
TEST_SHARDS="${DATASET_DIR}/test_shards"
GENOME_DIR="${SAMPLE_DIR}/human_genome"

for d in "${TRAIN_SHARDS}" "${STRAT_SHARDS}" "${VALID_SHARDS}" "${TEST_SHARDS}"; do
    if [[ ! -d "${d}" ]] || [[ -z "$(ls -A "${d}" 2>/dev/null)" ]]; then
        echo "ERROR: required existing shard directory missing/empty: ${d}" >&2
        exit 1
    fi
done

GENENTECH_LOCAL_CKPT=""
if [[ -f "${SCRATCH_ROOT}/models/model.ckpt" ]]; then
    GENENTECH_LOCAL_CKPT="${SCRATCH_ROOT}/models/model.ckpt"
else
    GENENTECH_LOCAL_CKPT="$(find "${HOME}/.cache/huggingface/hub/models--Genentech--human-chromhmm-fullstack-model" -name "model.ckpt" 2>/dev/null | head -1 || true)"
fi
CKPT_ARG_SMOKE=()
CKPT_ARG_TRAIN=()
if [[ -n "${GENENTECH_LOCAL_CKPT}" && -f "${GENENTECH_LOCAL_CKPT}" ]]; then
    echo "Pretrained checkpoint: ${GENENTECH_LOCAL_CKPT}"
    CKPT_ARG_SMOKE=(--ckpt_path "${GENENTECH_LOCAL_CKPT}")
    CKPT_ARG_TRAIN=(--genentech_ckpt_path "${GENENTECH_LOCAL_CKPT}")
fi

# Route heavy checkpoints & predictions onto /u/scratch and symlink into playground/ + EXP_DIR
TX_TAG="${NUM_TRANSFORMER_LAYERS}tx"
SCRATCH_CKPT_DIR="${SCRATCH_ROOT}/playground/checkpoints_genentech_${TAG}_${TX_TAG}"
LOCAL_CKPT_LINK="${EXP_DIR}/checkpoints/checkpoints_${TAG}_${TX_TAG}"

mkdir -p "${SCRATCH_ROOT}/playground" "${SCRATCH_CKPT_DIR}" "${EXP_DIR}/checkpoints"
ln -sfn "${SCRATCH_CKPT_DIR}" "${LOCAL_CKPT_LINK}"

SCRATCH_PRED_FILE="${SCRATCH_ROOT}/playground/predictions_genentech_${TAG}_${TX_TAG}_all_chromosomes.bed.gz"
LOCAL_PRED_DIR="${EXP_DIR}/predictions"
LOCAL_PRED_LINK="${LOCAL_PRED_DIR}/predictions_genentech_${TAG}_${TX_TAG}_all_chromosomes.bed.gz"

if [[ "${TAG}" == "IHECRE00000001" ]]; then
    LOGS_DIR="${EXP_DIR}/logs"
    META_DIR="${EXP_DIR}/metadata"
    RESULTS_DIR="${EXP_DIR}/results"
    COMPARE_DIR="${EXP_DIR}/comparison"
else
    LOGS_DIR="${EXP_DIR}/logs/${TAG}"
    META_DIR="${EXP_DIR}/metadata/${TAG}"
    RESULTS_DIR="${EXP_DIR}/results/${TAG}"
    COMPARE_DIR="${EXP_DIR}/comparison/${TAG}"
fi
mkdir -p "${LOGS_DIR}" "${META_DIR}" "${RESULTS_DIR}" "${LOCAL_PRED_DIR}" "${COMPARE_DIR}"

RAW_FINAL_MODEL="${LOCAL_CKPT_LINK}/genentech_${TAG}_${TX_TAG}_raw_final.pt"
BEST_MODEL="${LOCAL_CKPT_LINK}/genentech_${TAG}_${TX_TAG}_best.pt"
FINAL_MODEL="${LOCAL_CKPT_LINK}/genentech_${TAG}_${TX_TAG}_final.pt"

TRAIN_LOG="${LOGS_DIR}/train.log"
TRAIN_DIRECT_LOG="${LOGS_DIR}/train.direct.log"
EVAL_LOG="${LOGS_DIR}/evaluate.log"
INFER_LOG="${LOGS_DIR}/inference.log"
COMPARE_LOG="${LOGS_DIR}/compare.log"

echo "Cell Tag               : ${TAG}"
echo "Transformer Layers     : ${NUM_TRANSFORMER_LAYERS} (init=${INIT_STRATEGY}, ckpt=${GRADIENT_CHECKPOINTING})"
echo "Train Shards (strat)   : ${STRAT_SHARDS}"
echo "Raw Shards (weights)   : ${TRAIN_SHARDS}"
echo "Valid Shards           : ${VALID_SHARDS}"
echo "Test Shards            : ${TEST_SHARDS}"
echo "Scratch Checkpoints    : ${SCRATCH_CKPT_DIR}"
echo "Playground Symlink     : ${PLAYGROUND_CKPT_LINK}"
echo "Predictions Target     : ${SCRATCH_PRED_FILE}"
echo "Results Dir            : ${RESULTS_DIR}"
echo "Comparison Dir         : ${COMPARE_DIR}"
echo "Hyperparameters        : epochs=${EPOCHS}, bs=${BATCH_SIZE}, accum=${GRAD_ACCUM}, lr=${LEARNING_RATE}, seed=${SEED}, weight=${WEIGHT_SOURCE}, select_by=${SELECT_BY}, mp=${MIXED_PRECISION}, freeze_ep=${WARMUP_FREEZE_EPOCHS}"
echo "=============================================================================="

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

# Stage 1: Smoke Test
if run_stage 1; then
    echo ""
    echo "### Stage 1/5: Smoke Test (1 -> ${NUM_TRANSFORMER_LAYERS} Transformer Expansion) ###"
    python "${SCRIPTS_DIR}/smoke_test_genentech.py" \
        --data_dir "${STRAT_SHARDS}" \
        --val_data_dir "${VALID_SHARDS}" \
        --num_transformer_layers "${NUM_TRANSFORMER_LAYERS}" \
        --init_strategy "${INIT_STRATEGY}" \
        --gradient_checkpointing "${GRADIENT_CHECKPOINTING}" \
        ${CKPT_ARG_SMOKE[@]+"${CKPT_ARG_SMOKE[@]}"} \
        --device cuda 2>&1 | tee "${LOGS_DIR}/smoke_test.log"

    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Smoke test failed. See ${LOGS_DIR}/smoke_test.log" >&2
        exit 1
    fi
    if [[ "${SMOKE_ONLY}" -eq 1 ]]; then
        echo "Smoke test passed (--smoke-only). Exiting cleanly."
        exit 0
    fi
else
    echo "### Stage 1/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# Stage 2: Fine-Tuning
if run_stage 2; then
    echo ""
    echo "### Stage 2/5: Fine-Tuning Genentech ${NUM_TRANSFORMER_LAYERS}T Enformer (${TAG}) ###"
    EXTRA_LR_ARGS=()
    if [[ -n "${NEW_LAYERS_LR}" ]]; then
        EXTRA_LR_ARGS=(--new_layers_lr "${NEW_LAYERS_LR}")
    else
        EXTRA_LR_ARGS=(--new_layers_lr_mult "${NEW_LAYERS_LR_MULT}")
    fi

    TRAIN_CMD=(python "${SCRIPTS_DIR}/finetune_genentech.py"
        --data_dir "${STRAT_SHARDS}"
        --val_data_dir "${VALID_SHARDS}"
        --raw_data_dir "${TRAIN_SHARDS}"
        --weight_source "${WEIGHT_SOURCE}"
        --epochs "${EPOCHS}"
        --batch_size "${BATCH_SIZE}"
        --lr "${LEARNING_RATE}"
        --gradient_accumulation_steps "${GRAD_ACCUM}"
        --warmup_steps "${WARMUP_STEPS}"
        --warmup_freeze_epochs "${WARMUP_FREEZE_EPOCHS}"
        --num_transformer_layers "${NUM_TRANSFORMER_LAYERS}"
        --init_strategy "${INIT_STRATEGY}"
        --gradient_checkpointing "${GRADIENT_CHECKPOINTING}"
        --mixed_precision "${MIXED_PRECISION}"
        --seed "${SEED}"
        --select_by "${SELECT_BY}"
        --output_dir "${RAW_FINAL_MODEL}"
        --best_model_path "${BEST_MODEL}"
        --checkpoint_dir "${LOCAL_CKPT_LINK}"
        --metadata_dir "${META_DIR}"
        --log_file "${TRAIN_DIRECT_LOG}"
        --shuffle_shards
        --num_workers "${NUM_WORKERS}"
        --prefetch_factor "${PREFETCH_FACTOR}"
        --shuffle_buffer_size "${SHUFFLE_BUFFER_SIZE}"
        "${EXTRA_LR_ARGS[@]}"
        ${CKPT_ARG_TRAIN[@]+"${CKPT_ARG_TRAIN[@]}"}
    )

    echo "${TRAIN_CMD[@]}" | tee "${TRAIN_LOG}"
    local_start="$(date +%s)"
    "${TRAIN_CMD[@]}" 2>&1 | tee -a "${TRAIN_LOG}"
    train_status="${PIPESTATUS[0]}"
    if [[ "${train_status}" -ne 0 ]]; then
        if [[ -s "${BEST_MODEL}" ]] && [[ "$(stat -c '%Y' "${BEST_MODEL}" 2>/dev/null || echo 0)" -ge "${local_start}" ]]; then
            echo "WARNING: training exited ${train_status}, but fresh best checkpoint exists; continuing." | tee -a "${TRAIN_LOG}"
        else
            echo "ERROR: Fine-tuning failed. Diagnostics: ${TRAIN_DIRECT_LOG}" >&2
            exit 1
        fi
    fi
else
    echo "### Stage 2/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# Stage 3: Best Checkpoint Selection
if run_stage 3; then
    echo ""
    echo "### Stage 3/5: Best Checkpoint Selection (${TAG}) ###"
    if [[ -s "${BEST_MODEL}" ]]; then
        SELECTED_CKPT="${BEST_MODEL}"
    elif [[ -s "${RAW_FINAL_MODEL}" ]]; then
        SELECTED_CKPT="${RAW_FINAL_MODEL}"
    else
        LATEST_STEP="$(find -L "${LOCAL_CKPT_LINK}" -maxdepth 1 -name '*.pt' ! -name '*final*' ! -name '*best*' -printf '%f\n' 2>/dev/null | sort -V | tail -1 || true)"
        if [[ -n "${LATEST_STEP}" && -s "${LOCAL_CKPT_LINK}/${LATEST_STEP}" ]]; then
            SELECTED_CKPT="${LOCAL_CKPT_LINK}/${LATEST_STEP}"
        else
            echo "ERROR: No checkpoint found in ${LOCAL_CKPT_LINK}" >&2
            exit 1
        fi
    fi
    cp "${SELECTED_CKPT}" "${FINAL_MODEL}"
    echo "Selected checkpoint: ${SELECTED_CKPT} -> ${FINAL_MODEL}"
else
    echo "### Stage 3/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# Stage 3b: Held-Out Test Evaluation
if run_stage 3b; then
    echo ""
    echo "### Stage 3b/5: Held-Out Test Evaluation (${TAG}) ###"
    EVAL_CMD=(python "${SCRIPTS_DIR}/evaluate_genentech.py"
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
        echo "ERROR: Test evaluation failed." >&2
        exit 1
    fi
else
    echo "### Stage 3b/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# Stage 5: 4-Way Transformer Theory Comparison (runs right after test eval so metrics are saved prior to long genome inference)
if run_stage 5; then
    echo ""
    echo "### Stage 5/5: 4-Way Transformer Theory Comparison (${TAG}) ###"
    COMPARE_CMD=(python "${SCRIPTS_DIR}/compare_transformer_theory.py"
        --tag "${TAG}"
        --genentech_11t_results "${RESULTS_DIR}/metrics.json"
        --output_dir "${COMPARE_DIR}"
    )
    echo "${COMPARE_CMD[@]}" | tee "${COMPARE_LOG}"
    "${COMPARE_CMD[@]}" 2>&1 | tee -a "${COMPARE_LOG}" || true
else
    echo "### Stage 5/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

# Stage 4: Optional Full-Genome Inference
if [[ "${SKIP_INFERENCE}" -eq 1 ]]; then
    echo "### Stage 4/5: SKIPPED (--skip-inference) ###"
elif run_stage 4; then
    echo ""
    echo "### Stage 4/5: Full-Genome Inference (${TAG}) ###"
    INFER_CMD=(python "${SCRIPTS_DIR}/genentech_inference.py"
        --model_path "${FINAL_MODEL}"
        --genome_dir "${GENOME_DIR}"
        --output_file "${SCRATCH_PRED_FILE}"
        --mixed_precision "${MIXED_PRECISION}"
        --device cuda
    )
    echo "${INFER_CMD[@]}" | tee "${INFER_LOG}"
    "${INFER_CMD[@]}" 2>&1 | tee -a "${INFER_LOG}"
    if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then
        echo "ERROR: Genome inference failed." >&2
        exit 1
    fi
    ln -sfn "${SCRATCH_PRED_FILE}" "${LOCAL_PRED_LINK}"
    echo "Symlinked predictions -> ${LOCAL_PRED_LINK}"
else
    echo "### Stage 4/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
fi

echo ""
echo "=============================================================================="
echo "Genentech ${NUM_TRANSFORMER_LAYERS}T Pipeline Finished at $(date)"
echo "  Checkpoint : ${FINAL_MODEL}"
echo "  Results    : ${RESULTS_DIR}"
echo "  Comparison : ${COMPARE_DIR}"
echo "=============================================================================="

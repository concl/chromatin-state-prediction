#!/bin/bash
#$ -cwd
#$ -o mt_joblog.$JOB_ID
#$ -j y
#$ -l h_rt=24:00:00,h_data=32G
#$ -l gpu,V100,cuda=1
#$ -pe shared 1
#$ -M $USER@mail
#$ -m bea
#
# run_multitask_pilot.sh -- Stage 2 only, shared trunk across several cell types
# =============================================================================
# Stages 1, 1b, 3, 3b, 4 and 5 stay per-cell-type and are still run by
# run_pipeline.sh. This script replaces *only* Stage 2: instead of N
# independent fine-tuning runs it trains one shared Enformer trunk with a
# small per-cell-type head, interleaving every cell type's stratified windows
# into a single shuffled stream.
#
# Submit with:
#   qsub run_multitask_pilot.sh
#   TAGS="IHECRE00000002 IHECRE00000004" qsub run_multitask_pilot.sh
#
# Prerequisites (per cell type): Stage 1 shards and the Stage 1b stratified
# sample must already exist. Build them with, e.g.:
#   qsub run_pipeline.sh 1 --tag IHECRE00000002        # full pipeline, or
#   ./run_pipeline.sh 1 --tag IHECRE00000002 --from-stage 1b   # sample only
# This script verifies both up front and refuses to start if either is missing.
#
# -----------------------------------------------------------------------
# Why EPOCHS defaults to 2 here but 3 in run_pipeline.sh
# -----------------------------------------------------------------------
# The pilot deliberately reuses each cell type's *existing* 10,000-window
# stratified sample, so the data per cell type is identical to what a
# single-cell-type run would train on and the comparison stays clean. But the
# multitask stream is the union: 2 cell types x 10,000 windows = 20,000 windows
# per epoch = ~2,000 optimizer steps at grad-accum 10. At the measured
# ~14.6 s/step:
#     2 epochs -> ~4,000 steps -> ~16.2 h   (fits in h_rt=24:00:00)
#     3 epochs -> ~6,000 steps -> ~24.3 h   (does NOT fit)
# 2 epochs also gives the shared trunk ~4,000 updates against a single-cell
# run's ~3,000, so the compute is comparable. To run 3 epochs, either lower
# TARGET_WINDOW_BUDGET when building the samples (6,000 -> ~14.6 h) or split
# Stage 2 across two jobs.
#
# Per-epoch validation is capped by VAL_MAX_WINDOWS purely to bound its cost;
# the Stage 3b evaluation that produces the reported numbers still runs on the
# full, untouched test split.
# =============================================================================

set -uo pipefail

TAGS="${TAGS:-IHECRE00000002 IHECRE00000004}"
EPOCHS="${EPOCHS:-2}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SEED="${SEED:-42}"
SELECT_BY="${SELECT_BY:-balanced_acc}"
WEIGHT_SOURCE="${WEIGHT_SOURCE:-raw}"
VAL_MAX_WINDOWS="${VAL_MAX_WINDOWS:-1000}"
CONDITIONING_MODE="${CONDITIONING_MODE:-heads}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
SHUFFLE_BUFFER_SIZE="${SHUFFLE_BUFFER_SIZE:-4000}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"

echo "Job ${JOB_ID:-local} started on: $(hostname -s)"
echo "Start time: $(date)"

set +u
. /u/local/Modules/default/init/modules.sh
module load anaconda3
module load cuda/11.8
source ~/.bashrc
conda activate luke
set -u

echo "Python location: $(which python)"
python --version
nvidia-smi || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${SCRIPT_DIR}" == /var/spool/slurmd/* || "${SCRIPT_DIR}" == /work/* ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/pipeline" ]]; then
        SCRIPT_DIR="$(cd "${SLURM_SUBMIT_DIR}/pipeline" && pwd)"
    elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/run_multitask_pilot.sh" ]]; then
        SCRIPT_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
    elif [[ -d "/u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/pipeline" ]]; then
        SCRIPT_DIR="/u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/pipeline"
    elif [[ -d "${HOME}/chromatin-state-prediction/enformer_core_architecture/pipeline" ]]; then
        SCRIPT_DIR="${HOME}/chromatin-state-prediction/enformer_core_architecture/pipeline"
    fi
fi
ENFORMER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SAMPLE_DIR="${ENFORMER_DIR}/shared_data"
PLAYGROUND_DIR="${ENFORMER_DIR}/playground"
MULTITASK_DIR="${PLAYGROUND_DIR}/multitask_$(echo "${TAGS}" | tr ' ' '_')"

SCRATCH_ROOT="${SCRATCH_ROOT:-/u/scratch/a/aparikh/enformer}"
SCRATCH_MULTITASK_DIR="${SCRATCH_ROOT}/playground/multitask_$(echo "${TAGS}" | tr ' ' '_')"
mkdir -p "${SCRATCH_ROOT}/playground"
if [[ -L "${MULTITASK_DIR}" ]]; then
    mkdir -p "$(readlink -m "${MULTITASK_DIR}")"
elif [[ -d "${MULTITASK_DIR}" ]]; then
    mkdir -p "${SCRATCH_MULTITASK_DIR}"
    if [[ -n "$(ls -A "${MULTITASK_DIR}" 2>/dev/null)" ]]; then
        cp -a "${MULTITASK_DIR}/." "${SCRATCH_MULTITASK_DIR}/"
    fi
    rm -rf "${MULTITASK_DIR}"
    ln -s "${SCRATCH_MULTITASK_DIR}" "${MULTITASK_DIR}"
else
    mkdir -p "${SCRATCH_MULTITASK_DIR}"
    ln -s "${SCRATCH_MULTITASK_DIR}" "${MULTITASK_DIR}"
fi

export PYTHONPATH="${PYTHONPATH:-}:${ENFORMER_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export POLARS_SKIP_CPU_CHECK=1
export PYTHONUNBUFFERED=1

cd "${ENFORMER_DIR}"

# -----------------------------------------------------------------------
# Verify prerequisites for every cell type before doing any work
# -----------------------------------------------------------------------
CELL_ARGS=()
TAG_COUNT=0
for TAG in ${TAGS}; do
    STRAT="${SAMPLE_DIR}/binned_dataframe_${TAG}/train_shards_stratified"
    RAW="${SAMPLE_DIR}/binned_dataframe_${TAG}/train_shards"
    VALID="${SAMPLE_DIR}/binned_dataframe_${TAG}/valid_shards"

    for d in "${STRAT}" "${RAW}" "${VALID}"; do
        if [[ ! -d "${d}" ]] || [[ -z "$(ls -A "${d}" 2>/dev/null)" ]]; then
            echo "ERROR: missing or empty required directory for ${TAG}: ${d}" >&2
            echo "       Build it first, e.g.:" >&2
            echo "         ./run_pipeline.sh 1 --tag ${TAG} --from-stage 1b" >&2
            exit 1
        fi
    done

    CELL_ARGS+=(--cell_type "${TAG}=${STRAT}")
    CELL_ARGS+=(--val_dir "${TAG}=${VALID}")
    CELL_ARGS+=(--raw_train_dir "${TAG}=${RAW}")
    TAG_COUNT=$((TAG_COUNT + 1))
done

echo ""
echo "=============================================================================="
echo " MULTITASK PILOT CONFIGURATION"
echo "=============================================================================="
printf ' %-26s: %s\n' "cell types"        "${TAGS} (${TAG_COUNT})"
printf ' %-26s: %s\n' "conditioning mode" "${CONDITIONING_MODE}"
printf ' %-26s: %s\n' "epochs"            "${EPOCHS}"
printf ' %-26s: %s\n' "batch_size"        "${BATCH_SIZE}"
printf ' %-26s: %s\n' "learning rate"     "${LEARNING_RATE}"
printf ' %-26s: %s\n' "seed"              "${SEED}"
printf ' %-26s: %s\n' "select_by"         "${SELECT_BY} (mean across cell types)"
printf ' %-26s: %s\n' "weight_source"     "${WEIGHT_SOURCE}"
printf ' %-26s: %s\n' "val_max_windows"   "${VAL_MAX_WINDOWS}"
printf ' %-26s: %s\n' "shuffle_buffer"    "${SHUFFLE_BUFFER_SIZE}"
printf ' %-26s: %s\n' "mixed_precision"   "${MIXED_PRECISION}"
printf ' %-26s: %s\n' "num_processes"     "${NUM_PROCESSES}"
printf ' %-26s: %s\n' "output dir"        "${MULTITASK_DIR}"
echo "=============================================================================="

TRAIN_CMD=(python playground/finetune_enformer_multitask.py
    "${CELL_ARGS[@]}"
    --epochs "${EPOCHS}"
    --batch_size "${BATCH_SIZE}"
    --lr "${LEARNING_RATE}"
    --seed "${SEED}"
    --select_by "${SELECT_BY}"
    --weight_source "${WEIGHT_SOURCE}"
    --val_max_windows "${VAL_MAX_WINDOWS}"
    --conditioning_mode "${CONDITIONING_MODE}"
    --mixed_precision "${MIXED_PRECISION}"
    --shuffle_buffer_size "${SHUFFLE_BUFFER_SIZE}"
    --output_dir "${MULTITASK_DIR}"
    --export_monolithic
    --export_dir "${PLAYGROUND_DIR}")

if [[ "${NUM_PROCESSES}" -gt 1 ]]; then
    TRAIN_CMD=(accelerate launch
        --mixed_precision "${MIXED_PRECISION}"
        --num_processes "${NUM_PROCESSES}"
        --num_machines 1
        --dynamo_backend no
        "${TRAIN_CMD[@]:1}")
fi

echo ""
echo "### Multitask Stage 2: shared-trunk fine-tuning ###"
echo "${TRAIN_CMD[@]}"
"${TRAIN_CMD[@]}"
TRAIN_EXIT=$?

echo ""
echo "Multitask training exit code: ${TRAIN_EXIT} (at $(date))"

# Same robustness rule as run_pipeline.sh Stage 2: a non-zero exit after the
# artifacts were written is usually a distributed-teardown error, not a
# training failure. Verify against the artifact instead of trusting the code.
if [[ "${TRAIN_EXIT}" -ne 0 ]]; then
    if [[ -s "${MULTITASK_DIR}/trunk.pt" ]]; then
        echo "WARNING: non-zero exit but ${MULTITASK_DIR}/trunk.pt exists -- treating as success." >&2
    else
        echo "ERROR: multitask training failed and no trunk checkpoint was written." >&2
        exit 1
    fi
fi

echo ""
echo "=============================================================================="
echo " NEXT STEPS -- per-cell-type evaluation and inference"
echo "=============================================================================="
echo "Stage 2 is done. Stages 3/3b/4/5 remain per-cell-type. The run exported a"
echo "single-file checkpoint per cell type in the pipeline's normal location, so"
echo "the existing pipeline can finish each cell type unchanged:"
echo ""
for TAG in ${TAGS}; do
    echo "  qsub run_pipeline.sh 1 --tag ${TAG} --from-stage 3"
done
echo ""
echo "Or evaluate/infer directly from the shared trunk + that cell type's head:"
echo ""
for TAG in ${TAGS}; do
    echo "  python playground/evaluate_enformer.py \\"
    echo "      --trunk_path ${MULTITASK_DIR}/best/trunk.pt \\"
    echo "      --cell_type_tag ${TAG} \\"
    echo "      --data_dir ${SAMPLE_DIR}/binned_dataframe_${TAG}/test_shards \\"
    echo "      --batch_size 1 --print_every 50"
done
echo "=============================================================================="

echo ""
echo "Job ${JOB_ID:-local} ended on: $(hostname -s)"
echo "End time: $(date)"

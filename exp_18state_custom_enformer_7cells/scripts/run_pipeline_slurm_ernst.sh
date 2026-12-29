#!/bin/bash
#SBATCH --job-name=enformer-pipeline-ernst
#SBATCH --account=pi_ernst
#SBATCH --qos=highp
#SBATCH --time=40:00:00
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=GTX1080Ti
#SBATCH --exclusive
#SBATCH --output=joblog.%j.out

# Submit from this directory with:
#   sbatch run_pipeline_slurm_ernst.sh <N> [mode/flags]
# This requests pi_ernst's own GTX1080Ti node through highp.
#
# run_pipeline.sh -- end-to-end Enformer chromatin-state fine-tuning pipeline
# =============================================================================
# Iterates over the EpiAtlas ChromHMM BED files listed in ../cell_lists.sh and
# runs up to N *unprocessed* cell types through the full lifecycle, tracking
# completed cell types in a local state file so the run can be stopped and
# resumed seamlessly:
#   1.  Phase 2 sharding (generate_shards_from_index, no-leakage split)
#   1b. Stratified training sample (build_stratified_sample.py) -- TRAIN SPLIT
#       ONLY; valid/test shards are never resampled, so evaluation stays on the
#       full natural distribution and remains comparable across experiments
#   2.  Fine-tuning        (scripts/finetune_enformer.py, same pattern as finetune_jd.sh)
#   3.  Checkpoint management (identify + copy best checkpoint, run validation metrics)
#   4.  Full-genome inference (scripts/enformer_inference.py, same pattern as inference_all_jd.sh)
#   5.  Automated experiment markdown log (appended per cell type)
#
# This script does NOT submit itself. Submit it with:
#   sbatch run_pipeline_slurm_ernst.sh <N>
#
# Example:
#   ./run_pipeline.sh 5        # process up to 5 not-yet-completed cell types
#   sbatch run_pipeline_slurm.sh 5
#
# -----------------------------------------------------------------------
# Training mode: stratified (default) vs sample vs full
# -----------------------------------------------------------------------
# A `stratified`, `sample`, or `full` token may be given anywhere among the
# positional arguments (order-independent relative to N) to select the
# fine-tuning pathway passed through to scripts/finetune_enformer.py:
#
#   stratified (default)  Runs Stage 1b to build a rare-class-stratified,
#                      budget-capped training sample, then trains over it for
#                      EPOCHS (default 3) reshuffled epochs, selecting the
#                      best checkpoint by balanced accuracy. This is the
#                      current recommended pathway.
#   sample             Legacy: caps each epoch at 3000 *optimizer* steps and
#                      shuffles shard order (--max_steps_per_epoch 3000
#                      --shuffle_shards) over the full train split. NOTE: with
#                      the default --gradient_accumulation_steps 10 that is
#                      ~30,000 windows, i.e. ~88% of the full 34,012-window
#                      split -- not a small sample. Kept for reproducing the
#                      IHECRE00000004 baseline.
#   full               Legacy: no step cap, no shard shuffling -- every shard
#                      across every chromosome, in glob order. Kept for
#                      reproducing the IHECRE00000002 baseline.
#
# Stage 3b (evaluation) and Stage 4 (inference) run automatically after
# Stage 2 in every mode; the mode only changes what Stages 1b/2 do.
#
# Measured throughput (single V100, batch_size 1, grad-accum 10): ~14.6 s per
# optimizer step = ~1.46 s per window. The default stratified budget of
# 10,000 windows x 3 epochs is ~3,000 optimizer steps, ~12 h -- comparable to
# the single full-split epoch (~3,400 steps, ~13 h) the legacy modes ran.
#
# Examples:
#   ./run_pipeline.sh 5             # stratified mode (default), 5 cell types
#   ./run_pipeline.sh 5 stratified  # same, explicit
#   ./run_pipeline.sh 5 sample      # legacy step-capped mode
#   ./run_pipeline.sh 5 full        # legacy full-pass mode
#   ./run_pipeline.sh 1 --tag IHECRE00000001 full
#
# -----------------------------------------------------------------------
# Tunables (environment variable overrides -- no need to edit this file)
# -----------------------------------------------------------------------
#   EPOCHS=3                     Fine-tuning epochs (2-4 is the intended range)
#   LEARNING_RATE=5e-5           Optimizer LR
#   BATCH_SIZE=1                 Micro-batch size (grad-accum 10 is the default
#                                inside finetune_enformer.py, so one optimizer
#                                step consumes 10 windows)
#   SEED=42                      Seed for sampling and per-epoch shuffling
#   TARGET_WINDOW_BUDGET=10000   Stage 1b window budget
#   RARITY_QUANTILE=0.25         Bottom fraction of classes treated as rare
#   RARE_COVERAGE_FLOOR=0.95     Minimum per-rare-class window coverage
#   WEIGHT_SOURCE=raw            Class-weight distribution: raw | stratified
#   SELECT_BY=balanced_acc       Best-checkpoint metric
#   VAL_MAX_WINDOWS=0            Cap per-epoch validation windows (0 = full)
#   NUM_PROCESSES=1              accelerate processes (1 = direct python)
#   MIXED_PRECISION=fp16         Mixed-precision mode (fp16 on GTX1080Ti / V100)
#
# -----------------------------------------------------------------------
# Standalone / resume flags (see incident postmortem for job 14611737: Stage
# 2 finished and saved its model successfully, but `accelerate launch`'s
# distributed-teardown returned a non-zero exit code anyway on this cluster's
# pre-5.5 kernel, which -- combined with `pipefail` -- aborted the pipeline
# before Stage 3b-5 ran. These flags let you re-run just the missing tail
# end on the checkpoint that already exists, without repeating a multi-hour
# training pass):
#
#   --from-stage {1,1b,2,3,3b,4,5}
#                                 Start at this stage instead of Stage 1.
#                                 Earlier stages' required artifacts (shards,
#                                 checkpoint) must already exist on disk --
#                                 this is verified up front and the script
#                                 errors out with a clear message if not.
#   --skip-stage2                 Shorthand for --from-stage 3.
#   --tag TAG                     Operate on exactly one cell type (matched
#                                 by TAG prefix against cell_lists.sh) instead
#                                 of looping over N unprocessed entries. Does
#                                 not read or write the processed-cells state
#                                 file. N is still required positionally but
#                                 is ignored in this mode.
#
# Examples:
#   ./run_pipeline.sh 1 --tag IHECRE00000001 --from-stage 3
#       Re-run checkpoint selection, evaluation, inference, and the
#       experiment log for IHECRE00000001 using the checkpoint already on
#       disk, without re-sharding or re-training.
#
#   ./run_pipeline.sh 5 --skip-stage2
#       Process up to 5 unprocessed cell types, but for each one skip
#       fine-tuning and go straight to checkpoint management onward
#       (only useful if every one of those cell types already has a
#       checkpoint on disk from a prior run).
# =============================================================================

set -uo pipefail
# Note: deliberately NOT `set -e` at the top level. Each cell type is run
# through process_cell() as the condition of an `if`, which is the one place
# bash suspends errexit semantics anyway -- so failures are caught explicitly
# per stage (see `|| return 1` below) and handled by the loop instead of
# silently aborting mid-cell with partial, unflagged state.

# -----------------------------------------------------------------------
# Hyperparameters and Stage 1b sampling knobs.
# All are environment-overridable so a run can be retuned without editing
# this file; every one of them is printed in the run header below.
# -----------------------------------------------------------------------
EPOCHS="${EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SEED="${SEED:-42}"

# Stage 1b (stratified sampling)
TARGET_WINDOW_BUDGET="${TARGET_WINDOW_BUDGET:-10000}"
RARITY_QUANTILE="${RARITY_QUANTILE:-0.25}"
RARE_COVERAGE_FLOOR="${RARE_COVERAGE_FLOOR:-0.95}"

# Stage 2 (fine-tuning)
# WEIGHT_SOURCE defaults to 'raw': the stratified sample has already partly
# corrected the class imbalance, so recomputing weights from it would
# double-correct. Flip to 'stratified' to test the alternative.
WEIGHT_SOURCE="${WEIGHT_SOURCE:-raw}"
SELECT_BY="${SELECT_BY:-balanced_acc}"
VAL_MAX_WINDOWS="${VAL_MAX_WINDOWS:-0}"

# -----------------------------------------------------------------------
# 0. Cluster / environment setup (mirrors enformer_jd.sh / finetune_jd.sh)
# -----------------------------------------------------------------------
echo "Job ${SLURM_JOB_ID:-local} started on: $(hostname -s)"
echo "Start time: $(date)"

# Start from a clean module environment, then load the CUDA toolkit.
# The old `anaconda3` module is not available in the current Slurm module tree.
module purge
module load cuda/11.8

# The existing Conda environment is at this path (confirmed from prior runs).
# We put its bin directory first rather than relying on the unavailable
# `module load anaconda3` / `conda activate` command on the new cluster.
ENV_PREFIX="${HOME}/.conda/envs/luke"
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "ERROR: expected Python environment not found: ${ENV_PREFIX}/bin/python" >&2
    echo "Check the environment location before submitting this job." >&2
    exit 1
fi
export CONDA_PREFIX="${ENV_PREFIX}"
export CONDA_DEFAULT_ENV="luke"
export PATH="${ENV_PREFIX}/bin:${PATH}"

if ! command -v python >/dev/null 2>&1; then
    echo "ERROR: python was not found after activating ${ENV_PREFIX}" >&2
    exit 1
fi
if ! command -v accelerate >/dev/null 2>&1; then
    echo "ERROR: accelerate was not found in ${ENV_PREFIX}/bin" >&2
    exit 1
fi

echo "Python location: $(which python)"
python --version
echo "Checking GPU"
nvidia-smi || true

# -----------------------------------------------------------------------
# 1. Resolve paths (self-contained in exp_18state_custom_enformer_7cells/scripts/)
# -----------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# If Slurm or SGE executed a spooled copy of the job script (e.g. in /var/spool/slurmd/... or /work/...)
if [[ "${SCRIPT_DIR}" == /var/spool/slurmd/* || "${SCRIPT_DIR}" == /work/* ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/scripts" && -f "${SLURM_SUBMIT_DIR}/scripts/finetune_enformer.py" ]]; then
        SCRIPT_DIR="$(cd "${SLURM_SUBMIT_DIR}/scripts" && pwd)"
    elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/finetune_enformer.py" ]]; then
        SCRIPT_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
    elif [[ -d "/u/home/a/aparikh/chromatin-state-prediction/exp_18state_custom_enformer_7cells/scripts" ]]; then
        SCRIPT_DIR="/u/home/a/aparikh/chromatin-state-prediction/exp_18state_custom_enformer_7cells/scripts"
    elif [[ -d "${HOME}/chromatin-state-prediction/exp_18state_custom_enformer_7cells/scripts" ]]; then
        SCRIPT_DIR="${HOME}/chromatin-state-prediction/exp_18state_custom_enformer_7cells/scripts"
    fi
fi

ENFORMER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${ENFORMER_DIR}/.." && pwd)"
PLAYGROUND_DIR="${SCRIPT_DIR}"
SAMPLE_DIR="${WORKSPACE_ROOT}/enformer_core_architecture/shared_data"
EXPERIMENTS_DIR="${ENFORMER_DIR}/results"
INDEX_BED="${SAMPLE_DIR}/enformer_sequences/data_human_sequences_enformer.bed"
CELL_LIST_FILE="${SCRIPT_DIR}/cell_lists.sh"
STATE_FILE="${ENFORMER_DIR}/metadata/processed_cells.txt"


# -----------------------------------------------------------------------
# 1b. Storage preflight -- heavy data lives on scratch, reached via symlinks
# -----------------------------------------------------------------------
# Checkpoints (~1 GB each) and binned dataframes overflow the ~55 GB $HOME
# quota, so they live under SCRATCH_ROOT and are reached through symlinks
# inside playground/ and sample/ (see scripts/migrate_to_scratch.sh). Paths
# below are unchanged -- they resolve through those links.
#
# Two failure modes both surface deep inside training as a bare ENOENT from
# torch.save/np.load, hours into a GPU allocation, so check them up front:
#   1. scratch unreachable or never created -> every checkpoint save fails
#   2. scratch PURGED -> the symlinks dangle and the data is simply gone
# Scratch is NOT backed up and IS subject to the cluster purge policy; the
# dangling-link check below is what turns that from a silent 12 h loss into
# an immediate, legible failure.
SCRATCH_ROOT="${SCRATCH_ROOT:-/u/scratch/a/aparikh/enformer}"

if [[ ! -d "${SCRATCH_ROOT}" ]]; then
    echo "ERROR: scratch root does not exist: ${SCRATCH_ROOT}" >&2
    echo "       Heavy data (checkpoints, binned dataframes) is expected there." >&2
    echo "       If scratch was purged, restore it before resubmitting; if this is" >&2
    echo "       a fresh setup, run: ./scripts/migrate_to_scratch.sh cold" >&2
    exit 1
fi
if [[ ! -w "${SCRATCH_ROOT}" ]]; then
    echo "ERROR: scratch root is not writable: ${SCRATCH_ROOT}" >&2
    exit 1
fi

# Broken symlinks under playground/ and sample/ mean the scratch copy is gone.
DANGLING_LINKS="$(find "${SAMPLE_DIR}" "${ENFORMER_DIR}/checkpoints" "${ENFORMER_DIR}/predictions" -maxdepth 1 -xtype l 2>/dev/null || true)"
if [[ -n "${DANGLING_LINKS}" ]]; then
    echo "ERROR: dangling symlinks detected -- their scratch targets no longer exist." >&2
    echo "       This is what a scratch purge looks like. Refusing to start a run" >&2
    echo "       that would burn a GPU allocation and then fail on a missing shard." >&2
    echo "${DANGLING_LINKS}" | while read -r L; do
        echo "         ${L} -> $(readlink "${L}")" >&2
    done
    exit 1
fi

echo "=============================================================================="
echo " Storage configuration"
echo "=============================================================================="
echo "  ENFORMER_DIR    : ${ENFORMER_DIR}"
echo "  PLAYGROUND_DIR  : ${PLAYGROUND_DIR}"
echo "  SAMPLE_DIR      : ${SAMPLE_DIR}"
echo "  EXPERIMENTS_DIR : ${EXPERIMENTS_DIR}"
echo "  SCRATCH_ROOT    : ${SCRATCH_ROOT}"
echo "  scratch free    : $(df -h "${SCRATCH_ROOT}" 2>/dev/null | awk 'NR==2 {print $4" avail ("$5" used)"}')"
echo "  home quota      : $(quota -s 2>/dev/null | awk '/:\/u\/home\//{getline; print $1" used of "$2; exit}')"
echo "  symlinked out   : $(find "${SAMPLE_DIR}" "${ENFORMER_DIR}/checkpoints" "${ENFORMER_DIR}/predictions" -maxdepth 1 -type l 2>/dev/null | wc -l) item(s) -> scratch"
echo "=============================================================================="
echo
touch "${STATE_FILE}"
export PYTHONPATH="${PYTHONPATH:-}:${ENFORMER_DIR}"
export CUDA_LAUNCH_BLOCKING=1
export CUDNN_DETERMINISTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_CUDNN_V8_API_ENABLED=0
export POLARS_SKIP_CPU_CHECK=1
# Force every python subprocess (including the one accelerate/torchrun
# spawns) to write stdout/stderr unbuffered. Without this, a process that
# is killed abruptly (e.g. during the distributed-teardown hang described
# below) can lose its last buffered chunk of output -- which is exactly
# what happened to job 14611737: the log cut off mid-run with no visible
# error, because the lines that would have explained it were still sitting
# in a stdio buffer that never got flushed before the process died.
export PYTHONUNBUFFERED=1

cd "${ENFORMER_DIR}"

# -----------------------------------------------------------------------
# 2. Arguments: N = number of unprocessed cell types to run this invocation,
#    plus optional --from-stage / --skip-stage2 / --tag flags (see header),
#    plus an optional "sample" / "full" mode token (see header).
# -----------------------------------------------------------------------
VALID_STAGES=(1 1b 2 3 3b 4 5)
FROM_STAGE="1"
TAG_FILTER=""
MODE="stratified"
N=""

stage_index() {
    local target="$1" i
    for i in "${!VALID_STAGES[@]}"; do
        [[ "${VALID_STAGES[$i]}" == "${target}" ]] && { echo "${i}"; return 0; }
    done
    echo "-1"
}

is_valid_stage() {
    [[ "$(stage_index "$1")" -ge 0 ]]
}

# run_stage STAGE -- true if STAGE should execute given FROM_STAGE
run_stage() {
    local si ti
    si="$(stage_index "$1")"
    ti="$(stage_index "${FROM_STAGE}")"
    [[ "${si}" -ge "${ti}" ]]
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from-stage)
            [[ $# -ge 2 ]] || { echo "ERROR: --from-stage requires an argument (one of: ${VALID_STAGES[*]})" >&2; exit 1; }
            FROM_STAGE="$2"
            is_valid_stage "${FROM_STAGE}" || { echo "ERROR: invalid --from-stage '${FROM_STAGE}' (must be one of: ${VALID_STAGES[*]})" >&2; exit 1; }
            shift 2
            ;;
        --skip-stage2)
            FROM_STAGE="3"
            shift
            ;;
        --tag)
            [[ $# -ge 2 ]] || { echo "ERROR: --tag requires an argument (a cell-type TAG, e.g. IHECRE00000001)" >&2; exit 1; }
            TAG_FILTER="$2"
            shift 2
            ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do POSITIONAL+=("$1"); shift; done
            ;;
        -*)
            echo "ERROR: unknown flag '$1'" >&2
            exit 1
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

# Pull a "sample"/"full" mode token out of POSITIONAL, order-independent
# relative to N (both "./run_pipeline.sh 5 full" and, in principle,
# "./run_pipeline.sh full 5" work). Whatever's left is treated as N.
REMAINING_POSITIONAL=()
# "${POSITIONAL[@]+"${POSITIONAL[@]}"}" (rather than a bare "${POSITIONAL[@]}")
# avoids an "unbound variable" error under `set -u` on this cluster's bash
# 4.2, where expanding [@] on a zero-element array is treated as unset --
# POSITIONAL is legitimately empty for e.g. "--tag IHECRE00000001" alone.
for ARG in "${POSITIONAL[@]+"${POSITIONAL[@]}"}"; do
    LOWER_ARG="$(echo "${ARG}" | tr '[:upper:]' '[:lower:]')"
    case "${LOWER_ARG}" in
        stratified|sample|full)
            MODE="${LOWER_ARG}"
            ;;
        *)
            REMAINING_POSITIONAL+=("${ARG}")
            ;;
    esac
done
POSITIONAL=("${REMAINING_POSITIONAL[@]+"${REMAINING_POSITIONAL[@]}"}")

if [[ -n "${TAG_FILTER}" ]]; then
    # In --tag mode N is not used to bound a loop, but keep accepting it
    # positionally (defaulting to 1) so existing qsub invocation patterns
    # ("./run_pipeline.sh <N> --tag ...") don't need to change shape.
    N="${POSITIONAL[0]:-1}"
else
    if [[ "${#POSITIONAL[@]}" -ne 1 ]]; then
        echo "Usage: ./run_pipeline.sh <N> [stratified|sample|full] [--from-stage {${VALID_STAGES[*]}}] [--skip-stage2] [--tag TAG]" >&2
        echo "  N = number of unprocessed cell types to run this invocation" >&2
        echo "  [stratified|sample|full] = training mode, defaults to 'stratified' (see header comment)" >&2
        exit 1
    fi
    N="${POSITIONAL[0]}"
fi

if ! [[ "${N}" =~ ^[0-9]+$ ]] || [[ "${N}" -lt 1 ]]; then
    echo "ERROR: N must be a positive integer, got: ${N}" >&2
    exit 1
fi

if [[ ! -f "${CELL_LIST_FILE}" ]]; then
    echo "ERROR: cell list not found: ${CELL_LIST_FILE}" >&2
    exit 1
fi

# Training-mode flags passed to scripts/finetune_enformer.py (Stage 2).
# stratified: train over the Stage 1b sample for EPOCHS reshuffled epochs,
#             with no step cap (the sample itself is the budget).
# sample:     legacy -- cap optimizer steps per epoch and shuffle shard order.
# full:       legacy -- no cap, no shuffling, every shard in glob order.
case "${MODE}" in
    stratified) TRAIN_MODE_ARGS=(--shuffle_shards) ;;
    sample)     TRAIN_MODE_ARGS=(--max_steps_per_epoch 3000 --shuffle_shards) ;;
    full)       TRAIN_MODE_ARGS=() ;;
esac

# Accelerate launch settings (single-GPU default, matching finetune_jd.sh;
# override via env vars for multi-GPU without editing this file).
# MIXED_PRECISION defaults to fp16 for Pascal/Volta hardware support (GTX1080Ti / V100).
NUM_PROCESSES="${NUM_PROCESSES:-1}"
MIXED_PRECISION="${MIXED_PRECISION:-fp16}"

# -----------------------------------------------------------------------
# Unconditional run configuration header.
# Printed on every invocation whether or not any non-default flag was given.
# Two earlier runs differed only in flags that neither log stated, and the
# only way to recover the difference afterwards was to diff the two logs
# line by line. Every knob that can change a result is printed here.
# -----------------------------------------------------------------------
if [[ "${NUM_PROCESSES}" -eq 1 ]]; then
    WINDOWS_PER_STEP=$((BATCH_SIZE * 10))   # grad-accum default inside finetune_enformer.py
else
    WINDOWS_PER_STEP=$((BATCH_SIZE * 10 * NUM_PROCESSES))
fi

echo ""
echo "=============================================================================="
echo " RUN CONFIGURATION"
echo "=============================================================================="
printf ' %-26s: %s\n' "training mode"           "${MODE}"
printf ' %-26s: %s\n' "from stage"              "${FROM_STAGE}"
printf ' %-26s: %s\n' "tag filter"              "${TAG_FILTER:-(none: batch mode)}"
printf ' %-26s: %s\n' "cell types this run (N)" "${N}"
printf ' %-26s: %s\n' "epochs"                  "${EPOCHS}"
printf ' %-26s: %s\n' "batch_size"              "${BATCH_SIZE}"
printf ' %-26s: %s\n' "windows per opt. step"   "${WINDOWS_PER_STEP}"
printf ' %-26s: %s\n' "learning rate"           "${LEARNING_RATE}"
printf ' %-26s: %s\n' "seed"                    "${SEED}"
printf ' %-26s: %s\n' "train flags"             "${TRAIN_MODE_ARGS[*]:-(none)}"
printf ' %-26s: %s\n' "select_by"               "${SELECT_BY}"
printf ' %-26s: %s\n' "weight_source"           "${WEIGHT_SOURCE}"
printf ' %-26s: %s\n' "val_max_windows"         "$([[ "${VAL_MAX_WINDOWS}" -gt 0 ]] && echo "${VAL_MAX_WINDOWS}" || echo "(full split)")"
if [[ "${MODE}" == "stratified" ]]; then
printf ' %-26s: %s\n' "target_window_budget"    "${TARGET_WINDOW_BUDGET}"
printf ' %-26s: %s\n' "rarity_quantile"         "${RARITY_QUANTILE}"
printf ' %-26s: %s\n' "rare_coverage_floor"     "${RARE_COVERAGE_FLOOR}"
fi
printf ' %-26s: %s\n' "num_processes"           "${NUM_PROCESSES}"
printf ' %-26s: %s\n' "mixed_precision"         "${MIXED_PRECISION}"
printf ' %-26s: %s\n' "state file"              "${STATE_FILE}"
echo "=============================================================================="

# -----------------------------------------------------------------------
# 3. State tracking helpers
# -----------------------------------------------------------------------
is_processed() {
    grep -qxF "$1" "${STATE_FILE}"
}

mark_processed() {
    echo "$1" >> "${STATE_FILE}"
}

trap 'echo ""; echo "Interrupted/terminated -- state through the last completed cell type is saved in ${STATE_FILE}."; echo "Rerun \"./run_pipeline.sh <N>\" to resume from the next unprocessed cell type."; exit 143' TERM INT

# GPU-release guard between Stage 2 (accelerate/python, which owns a CUDA
# context for the whole training run) and Stage 3b/4 (fresh `python`
# processes that need to initialize their own CUDA context on the same
# device). Stage 2 normally releases the GPU as soon as its process exits,
# but if that exit is itself delayed or wedged (see the distributed-teardown
# note above), a lingering process can hold VRAM/context just long enough
# to make the next stage's CUDA init flaky. This polls briefly and logs
# what it sees rather than blocking indefinitely.
wait_for_gpu_release() {
    local max_wait_s=60 waited=0 mem_used
    while [[ "${waited}" -lt "${max_wait_s}" ]]; do
        mem_used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)"
        if [[ -z "${mem_used}" || "${mem_used}" -le 64 ]]; then
            echo "GPU memory released (used=${mem_used:-unknown} MiB) after ${waited}s."
            return 0
        fi
        sleep 5
        waited=$((waited + 5))
    done
    echo "WARNING: GPU still reports ${mem_used} MiB used after ${max_wait_s}s wait; proceeding anyway, but a stale CUDA context from Stage 2 may still be attached." >&2
    nvidia-smi || true
    return 0
}

# -----------------------------------------------------------------------
# 4. Per-cell-type pipeline (stages 1-5, same logic as the single-BED
#    version of this script, parameterized over BED_PATH)
# -----------------------------------------------------------------------
process_cell() {
    local BED_PATH="$1"

    if [[ ! -f "${BED_PATH}" ]]; then
        echo "ERROR: BED file not found: ${BED_PATH}" >&2
        return 1
    fi

    local BED_BASENAME TAG RUN_TS
    BED_BASENAME="$(basename "${BED_PATH}")"
    # e.g. IHECRE00001475.1_18_ChromHMM.bed.gz -> IHECRE00001475
    TAG="$(echo "${BED_BASENAME}" | sed -E 's/^([A-Za-z0-9]+).*/\1/')"
    RUN_TS="$(date +%Y%m%d_%H%M%S)"

    local SHARD_DIR TRAIN_SHARDS VALID_SHARDS TEST_SHARDS STRAT_SHARDS TRAIN_INPUT
    SHARD_DIR="${SAMPLE_DIR}/binned_dataframe_${TAG}"
    TRAIN_SHARDS="${SHARD_DIR}/train_shards"
    VALID_SHARDS="${SHARD_DIR}/valid_shards"
    TEST_SHARDS="${SHARD_DIR}/test_shards"
    # Stage 1b output. Note this is a *new* directory: the full train_shards,
    # and both valid_shards and test_shards, are never modified.
    STRAT_SHARDS="${SHARD_DIR}/train_shards_stratified"

    if [[ "${MODE}" == "stratified" ]]; then
        TRAIN_INPUT="${STRAT_SHARDS}"
    else
        TRAIN_INPUT="${TRAIN_SHARDS}"
    fi

    local CHECKPOINT_DIR RAW_FINAL_MODEL BEST_MODEL FINAL_MODEL PREDICTIONS_FILE
    CHECKPOINT_DIR="${ENFORMER_DIR}/checkpoints/checkpoints_${TAG}"
    RAW_FINAL_MODEL="${CHECKPOINT_DIR}/enformer_${TAG}_raw_final.pt"
    BEST_MODEL="${CHECKPOINT_DIR}/enformer_${TAG}_raw_final_best.pt"
    FINAL_MODEL="${CHECKPOINT_DIR}/enformer_${TAG}.pt"
    PREDICTIONS_FILE="${ENFORMER_DIR}/predictions/predictions_${TAG}_all_chromosomes.bed.gz"

    local RUN_LOG_DIR ASSETS_DIR EXPERIMENT_MD SHARD_LOG STRAT_LOG TRAIN_LOG TRAIN_DIRECT_LOG EVAL_LOG
    RESULTS_DIR="${ENFORMER_DIR}/results/${TAG}"
    RUN_LOG_DIR="${ENFORMER_DIR}/logs/${TAG}"
    ASSETS_DIR="${RUN_LOG_DIR}/assets"
    EXPERIMENT_MD="${RUN_LOG_DIR}/enformer_${TAG}.md"
    SHARD_LOG="${RUN_LOG_DIR}/shard_${RUN_TS}.log"
    STRAT_LOG="${RUN_LOG_DIR}/stratify_${RUN_TS}.log"
    TRAIN_LOG="${RUN_LOG_DIR}/train_${RUN_TS}.log"
    # Written by finetune_enformer.py itself (--log_file), not through the
    # `| tee` pipe below. Job 14690845 lost every line explaining its exit
    # because that pipe stopped draining while the process kept running.
    TRAIN_DIRECT_LOG="${RUN_LOG_DIR}/train_${RUN_TS}.direct.log"
    EVAL_LOG="${RUN_LOG_DIR}/evaluate_${RUN_TS}.log"

    # --- Scratch directory creation & symlink setup before Stage 1 ---
    # Automatically place heavy shard datasets and checkpoint directories directly
    # on scratch to prevent $HOME quota overflows, while symlinking them back
    # into sample/ and playground/ so all existing paths resolve seamlessly.
    local SCRATCH_SAMPLE_DIR="${SCRATCH_ROOT}/sample"
    local SCRATCH_PLAYGROUND_DIR="${SCRATCH_ROOT}/playground"
    local SCRATCH_SHARD_DIR="${SCRATCH_SAMPLE_DIR}/binned_dataframe_${TAG}"
    local SCRATCH_CHECKPOINT_DIR="${SCRATCH_PLAYGROUND_DIR}/checkpoints_${TAG}"

    mkdir -p "${SCRATCH_SAMPLE_DIR}" "${SCRATCH_PLAYGROUND_DIR}"

    # Ensure binned_dataframe_<TAG> lives on scratch and is symlinked back
    if [[ -L "${SHARD_DIR}" ]]; then
        mkdir -p "$(readlink -m "${SHARD_DIR}")"
    elif [[ -d "${SHARD_DIR}" ]]; then
        mkdir -p "${SCRATCH_SHARD_DIR}"
        if [[ -n "$(ls -A "${SHARD_DIR}" 2>/dev/null)" ]]; then
            cp -a "${SHARD_DIR}/." "${SCRATCH_SHARD_DIR}/"
        fi
        rm -rf "${SHARD_DIR}"
        ln -s "${SCRATCH_SHARD_DIR}" "${SHARD_DIR}"
        echo "Migrated existing ${SHARD_DIR} to scratch and symlinked back."
    else
        mkdir -p "${SCRATCH_SHARD_DIR}"
        ln -s "${SCRATCH_SHARD_DIR}" "${SHARD_DIR}"
        echo "Created scratch directory and symlink: ${SHARD_DIR} -> ${SCRATCH_SHARD_DIR}"
    fi

    # Ensure checkpoints_<TAG> lives on scratch and is symlinked back
    if [[ -L "${CHECKPOINT_DIR}" ]]; then
        mkdir -p "$(readlink -m "${CHECKPOINT_DIR}")"
    elif [[ -d "${CHECKPOINT_DIR}" ]]; then
        mkdir -p "${SCRATCH_CHECKPOINT_DIR}"
        if [[ -n "$(ls -A "${CHECKPOINT_DIR}" 2>/dev/null)" ]]; then
            cp -a "${CHECKPOINT_DIR}/." "${SCRATCH_CHECKPOINT_DIR}/"
        fi
        rm -rf "${CHECKPOINT_DIR}"
        ln -s "${SCRATCH_CHECKPOINT_DIR}" "${CHECKPOINT_DIR}"
        echo "Migrated existing ${CHECKPOINT_DIR} to scratch and symlinked back."
    else
        mkdir -p "${SCRATCH_CHECKPOINT_DIR}"
        ln -s "${SCRATCH_CHECKPOINT_DIR}" "${CHECKPOINT_DIR}"
        echo "Created scratch directory and symlink: ${CHECKPOINT_DIR} -> ${SCRATCH_CHECKPOINT_DIR}"
    fi

    mkdir -p "${SHARD_DIR}" "${CHECKPOINT_DIR}" "${RUN_LOG_DIR}" "${ASSETS_DIR}"

    echo "=============================================================="
    echo " BED file : ${BED_PATH}"
    echo " Tag      : ${TAG}"
    echo " Shards   : ${SHARD_DIR}"
    echo " Train on : ${TRAIN_INPUT}"
    echo " Epochs   : ${EPOCHS}  Batch size: ${BATCH_SIZE}  LR: ${LEARNING_RATE}  Seed: ${SEED}"
    echo " Mode     : ${MODE} (train flags: ${TRAIN_MODE_ARGS[*]:-none})"
    echo " Select by: ${SELECT_BY}   Weight source: ${WEIGHT_SOURCE}"
    echo " From stage: ${FROM_STAGE}"
    echo "=============================================================="

    # --- Explicit verification guards (Fix 2) -------------------------
    # If we're starting mid-pipeline (--from-stage / --skip-stage2), verify
    # every artifact an earlier, skipped stage would have produced actually
    # exists *before* doing any work, instead of discovering it's missing
    # deep inside Stage 3b/4 with a confusing downstream error.
    if ! run_stage 1; then
        for d in "${TRAIN_SHARDS}" "${VALID_SHARDS}" "${TEST_SHARDS}"; do
            if [[ ! -d "${d}" ]] || [[ -z "$(ls -A "${d}" 2>/dev/null)" ]]; then
                echo "ERROR: --from-stage ${FROM_STAGE} requires existing shards, but missing/empty: ${d}" >&2
                echo "       Re-run without --from-stage (or with --from-stage 1) to generate them first." >&2
                return 1
            fi
        done
        echo "Verified existing shards for ${TAG} (skipping Stage 1)."
    fi
    if ! run_stage 1b && [[ "${MODE}" == "stratified" ]] && run_stage 2; then
        if [[ ! -d "${STRAT_SHARDS}" ]] || [[ -z "$(ls -A "${STRAT_SHARDS}" 2>/dev/null)" ]]; then
            echo "ERROR: --from-stage ${FROM_STAGE} in stratified mode requires an existing" >&2
            echo "       stratified sample, but missing/empty: ${STRAT_SHARDS}" >&2
            echo "       Re-run with --from-stage 1b (or earlier) to build it first." >&2
            return 1
        fi
        echo "Verified existing stratified sample for ${TAG} (skipping Stage 1b)."
    fi
    if ! run_stage 2; then
        if [[ ! -s "${BEST_MODEL}" ]] && [[ ! -s "${RAW_FINAL_MODEL}" ]] && ! find "${CHECKPOINT_DIR}" -maxdepth 1 -name 'enformer_step_*.pt' -print -quit 2>/dev/null | grep -q .; then
            echo "ERROR: --from-stage ${FROM_STAGE} requires an existing checkpoint, but found none of:" >&2
            echo "         ${BEST_MODEL}" >&2
            echo "         ${RAW_FINAL_MODEL}" >&2
            echo "         nor any enformer_step_*.pt under ${CHECKPOINT_DIR}" >&2
            echo "       Re-run with --from-stage 2 (or 1) to train first." >&2
            return 1
        fi
        echo "Verified existing checkpoint artifact(s) for ${TAG} (skipping Stage 2)."
    fi
    if ! run_stage 3 && [[ ! -s "${FINAL_MODEL}" ]]; then
        echo "ERROR: --from-stage ${FROM_STAGE} requires an already-designated checkpoint at ${FINAL_MODEL}, but it does not exist." >&2
        echo "       Re-run with --from-stage 3 (or earlier) so checkpoint management can create it." >&2
        return 1
    fi

    # --- Stage 1: Phase 2 sharding (generate_shards_from_index, no-leakage split) ---
    local SHARD_CMD=(python "${SCRIPT_DIR}/generate_shards.py"
        --annotation_bed_file "${BED_PATH}"
        --output_dir "${SHARD_DIR}"
        --index_bed "${INDEX_BED}")
    if run_stage 1; then
        echo ""
        echo "### Stage 1/5: Generating no-leakage shards (${TAG}) ###"
        echo "${SHARD_CMD[@]}" | tee "${SHARD_LOG}"
        "${SHARD_CMD[@]}" 2>&1 | tee -a "${SHARD_LOG}" || { echo "ERROR: sharding failed for ${TAG}" >&2; return 1; }
    else
        echo ""
        echo "### Stage 1/5: SKIPPED (--from-stage ${FROM_STAGE}); using existing shards ###"
    fi

    # --- Stage 1b: Stratified, budget-capped training sample ---
    # TRAIN SPLIT ONLY. valid_shards/ and test_shards/ are never touched, so
    # every evaluation number stays on the full natural distribution and is
    # directly comparable with the pre-stratification baselines.
    local STRAT_CMD=(python "${SCRIPT_DIR}/build_stratified_sample.py"
        --train_shards_dir "${TRAIN_SHARDS}"
        --output_dir "${STRAT_SHARDS}"
        --tag "${TAG}"
        --target_window_budget "${TARGET_WINDOW_BUDGET}"
        --rarity_quantile "${RARITY_QUANTILE}"
        --rare_coverage_floor "${RARE_COVERAGE_FLOOR}"
        --seed "${SEED}")
    if [[ "${MODE}" != "stratified" ]]; then
        echo ""
        echo "### Stage 1b/5: SKIPPED (mode=${MODE}); training on the full train split ###"
    elif run_stage 1b; then
        echo ""
        echo "### Stage 1b/5: Building stratified training sample (${TAG}) ###"
        echo "${STRAT_CMD[@]}" | tee "${STRAT_LOG}"
        "${STRAT_CMD[@]}" 2>&1 | tee -a "${STRAT_LOG}" || { echo "ERROR: stratified sampling failed for ${TAG}" >&2; return 1; }
    else
        echo ""
        echo "### Stage 1b/5: SKIPPED (--from-stage ${FROM_STAGE}); using existing ${STRAT_SHARDS} ###"
        touch "${STRAT_LOG}"
    fi

    # --- Stage 2: Fine-tuning (same pattern as finetune_jd.sh) ---
    # With NUM_PROCESSES=1 we invoke the training script directly with
    # `python` instead of through `accelerate launch`. finetune_enformer.py
    # already builds its own Accelerator(mixed_precision=..., ...) from its
    # own parsed CLI flags (see main()), so accelerate launch's
    # --mixed_precision/--num_processes/--dynamo_backend flags are inert
    # here -- they only exist to configure the launcher subprocess itself.
    # That launcher subprocess is also the thing that hung/errored during
    # distributed-teardown on job 14611737 (see the "kernel version 3.10.0
    # ... can cause the process to hang" warning), causing a non-zero exit
    # code minutes *after* the model had already been saved successfully.
    # Skipping the launcher for the single-process case removes that failure
    # mode entirely; accelerate/torchrun is still used for NUM_PROCESSES>1.
    # Flags shared by both launch paths. --raw_data_dir always points at the
    # full train split so --weight_source raw can compute class weights from
    # the true genome-wide prior even when training on the stratified sample.
    local TRAIN_COMMON_ARGS=(
        --data_dir "${TRAIN_INPUT}"
        --val_data_dir "${VALID_SHARDS}"
        --batch_size "${BATCH_SIZE}"
        --epochs "${EPOCHS}"
        --lr "${LEARNING_RATE}"
        --seed "${SEED}"
        --select_by "${SELECT_BY}"
        --best_model_path "${BEST_MODEL}"
        --weight_source "${WEIGHT_SOURCE}"
        --raw_data_dir "${TRAIN_SHARDS}"
        --val_max_windows "${VAL_MAX_WINDOWS}"
        --output_dir "${RAW_FINAL_MODEL}"
        --checkpoint_dir "${CHECKPOINT_DIR}"
        --log_file "${TRAIN_DIRECT_LOG}"
    )

    local TRAIN_CMD
    if [[ "${NUM_PROCESSES}" -eq 1 ]]; then
        TRAIN_CMD=(python
            scripts/finetune_enformer.py
            "${TRAIN_COMMON_ARGS[@]}"
            --mixed_precision "${MIXED_PRECISION}"
            "${TRAIN_MODE_ARGS[@]+"${TRAIN_MODE_ARGS[@]}"}")
    else
        TRAIN_CMD=(accelerate launch
            --mixed_precision "${MIXED_PRECISION}"
            --num_processes "${NUM_PROCESSES}"
            --num_machines 1
            --dynamo_backend no
            scripts/finetune_enformer.py
            "${TRAIN_COMMON_ARGS[@]}"
            --mixed_precision "${MIXED_PRECISION}"
            "${TRAIN_MODE_ARGS[@]+"${TRAIN_MODE_ARGS[@]}"}")
    fi

    if run_stage 2; then
        echo ""
        echo "### Stage 2/5: Fine-tuning (${TAG}) ###"
        echo "${TRAIN_CMD[@]}" | tee "${TRAIN_LOG}"

        local TRAIN_START_EPOCH
        TRAIN_START_EPOCH="$(date +%s)"
        "${TRAIN_CMD[@]}" 2>&1 | tee -a "${TRAIN_LOG}"
        local TRAIN_EXIT="${PIPESTATUS[0]}"
        echo "Stage 2 process exit code: ${TRAIN_EXIT} (at $(date))" | tee -a "${TRAIN_LOG}"

        # Robust stage chaining (Fix 1): a non-zero exit code here is NOT
        # automatically fatal. Verify against the artifact the trainer is
        # supposed to produce (RAW_FINAL_MODEL, written only after training
        # AND validation both complete -- see EnformerTrainer.save_model())
        # and only fail the stage if that artifact is genuinely absent or
        # was not updated by this run. This is what avoids repeating the
        # 14611737 failure mode, where the training itself succeeded but a
        # post-hoc launcher teardown error masqueraded as a training failure.
        if [[ "${TRAIN_EXIT}" -ne 0 ]]; then
            # Freshness is judged per artifact: an artifact left over from an
            # earlier run must never be mistaken for output of this one.
            local RAW_FRESH=0 BEST_FRESH=0
            if [[ -s "${RAW_FINAL_MODEL}" ]] && [[ "$(stat -c '%Y' "${RAW_FINAL_MODEL}" 2>/dev/null || echo 0)" -ge "${TRAIN_START_EPOCH}" ]]; then
                RAW_FRESH=1
            fi
            if [[ -s "${BEST_MODEL}" ]] && [[ "$(stat -c '%Y' "${BEST_MODEL}" 2>/dev/null || echo 0)" -ge "${TRAIN_START_EPOCH}" ]]; then
                BEST_FRESH=1
            fi

            if [[ "${RAW_FRESH}" -eq 1 ]]; then
                echo "WARNING: fine-tuning process exited with code ${TRAIN_EXIT}, but ${RAW_FINAL_MODEL} was written after this stage started -- treating training as successful (likely a post-training distributed-teardown error, not a training failure). See ${TRAIN_LOG}." | tee -a "${TRAIN_LOG}" >&2
            elif [[ "${BEST_FRESH}" -eq 1 ]]; then
                # PARTIAL RUN. RAW_FINAL_MODEL is written only after *every*
                # epoch finishes, so its absence means training died partway --
                # but BEST_MODEL is a real validation-selected checkpoint that
                # this run produced, and Stage 3 already prefers it. Continuing
                # salvages Stages 3b-5 instead of discarding hours of GPU time.
                # This is exactly what job 14690845 needed: it completed epoch 1,
                # validated, saved BEST_MODEL, then died at the epoch 1->2
                # boundary, and the pipeline threw the whole run away.
                local BEST_EPOCHS_DONE="unknown"
                if [[ -s "${BEST_MODEL%.pt}.best.json" ]]; then
                    BEST_EPOCHS_DONE="$(grep -c '"epoch"' "${BEST_MODEL%.pt}.best.json" 2>/dev/null || echo unknown)"
                fi
                echo "WARNING: PARTIAL RUN for ${TAG} -- fine-tuning exited ${TRAIN_EXIT} before completing all ${EPOCHS} epoch(s) (no fresh ${RAW_FINAL_MODEL}), but a validation-selected ${BEST_MODEL} was written by this run (${BEST_EPOCHS_DONE} epoch(s) validated). Continuing with that checkpoint; it is trained on FEWER epochs than requested, so treat its metrics accordingly. Diagnostics: ${TRAIN_DIRECT_LOG}" | tee -a "${TRAIN_LOG}" >&2
            else
                echo "ERROR: fine-tuning failed for ${TAG} (exit ${TRAIN_EXIT}, no fresh ${RAW_FINAL_MODEL} or ${BEST_MODEL} produced). Diagnostics: ${TRAIN_DIRECT_LOG}" >&2
                return 1
            fi
        fi

        wait_for_gpu_release
    else
        echo ""
        echo "### Stage 2/5: SKIPPED (--from-stage ${FROM_STAGE}); using existing checkpoint ###"
    fi

    # --- Stage 3: Checkpoint management -- identify + copy the best checkpoint ---
    # Preference order:
    #   1. The balanced-accuracy-selected best epoch (BEST_MODEL), written by
    #      EnformerTrainer whenever per-epoch validation runs. This is a real
    #      validation-selected checkpoint, which the pipeline previously had
    #      no way to produce.
    #   2. The final post-training save (RAW_FINAL_MODEL) -- the most-trained
    #      artifact, used when no validation ran (e.g. no --val_data_dir).
    #   3. The highest-step periodic snapshot, flagged as an unselected
    #      fallback (e.g. the job died mid-run).
    local CHECKPOINT_SOURCE="" CHECKPOINT_NOTE="" BEST_META=""
    local EVAL_CMD INFER_CMD CONFUSION_PNG=""
    if run_stage 3; then
        echo ""
        echo "### Stage 3/5: Checkpoint management (${TAG}) ###"
        BEST_META="${BEST_MODEL%.pt}.best.json"
        if [[ -s "${BEST_MODEL}" ]]; then
            CHECKPOINT_SOURCE="${BEST_MODEL}"
            local BEST_EPOCH_DESC=""
            if [[ -s "${BEST_META}" ]]; then
                BEST_EPOCH_DESC="$(python -c "import json,sys; d=json.load(open(sys.argv[1])); print('epoch %s, %s=%.4f' % (d['best_epoch'], d['select_by'], d['best_score']))" "${BEST_META}" 2>/dev/null || true)"
            fi
            CHECKPOINT_NOTE="Used the validation-selected best checkpoint by ${SELECT_BY}${BEST_EPOCH_DESC:+ (${BEST_EPOCH_DESC})}, out of ${EPOCHS} epoch(s)."
        elif [[ -s "${RAW_FINAL_MODEL}" ]]; then
            CHECKPOINT_SOURCE="${RAW_FINAL_MODEL}"
            CHECKPOINT_NOTE="Used the final post-training save (all ${EPOCHS} epoch(s) complete); no validation-selected checkpoint was available."
        else
            local LATEST_STEP_CKPT_NAME LATEST_STEP_CKPT
            LATEST_STEP_CKPT_NAME="$(find "${CHECKPOINT_DIR}" -maxdepth 1 -name 'enformer_step_*.pt' -printf '%f\n' 2>/dev/null | sort -t_ -k3 -n | tail -1 || true)"
            if [[ -n "${LATEST_STEP_CKPT_NAME}" ]]; then
                LATEST_STEP_CKPT="${CHECKPOINT_DIR}/${LATEST_STEP_CKPT_NAME}"
                CHECKPOINT_SOURCE="${LATEST_STEP_CKPT}"
                CHECKPOINT_NOTE="WARNING: final save (${RAW_FINAL_MODEL}) was not found; fell back to the latest periodic checkpoint (${LATEST_STEP_CKPT}). This is NOT validation-selected -- just the most recent snapshot."
            else
                echo "ERROR: no checkpoint found for ${TAG} (neither final save nor periodic checkpoints)." >&2
                return 1
            fi
        fi
        echo "Selected checkpoint: ${CHECKPOINT_SOURCE}"
        echo "${CHECKPOINT_NOTE}"
        cp "${CHECKPOINT_SOURCE}" "${FINAL_MODEL}" || { echo "ERROR: failed to copy checkpoint for ${TAG}" >&2; return 1; }
        echo "Copied to designated checkpoint location: ${FINAL_MODEL}"
        # Remove redundant loose weight files from playground to protect /u/home quota,
        # since FINAL_MODEL is now safely stored inside CHECKPOINT_DIR (on scratch).
        rm -f "${RAW_FINAL_MODEL}" "${BEST_MODEL}"
    else
        echo ""
        echo "### Stage 3/5: SKIPPED (--from-stage ${FROM_STAGE}); using existing ${FINAL_MODEL} ###"
        CHECKPOINT_NOTE="Reused pre-existing checkpoint at ${FINAL_MODEL} (--from-stage ${FROM_STAGE})."
    fi

    # Validation metrics for the experiment log (test split, no leakage)
    EVAL_CMD=(python scripts/evaluate_enformer.py
        --model_path "${FINAL_MODEL}"
        --data_dir "${TEST_SHARDS}"
        --batch_size 1
        --print_every 50
        --output_dir "${RESULTS_DIR}")
    if run_stage 3b; then
        echo ""
        echo "### Stage 3b/5: Validation metrics (${TAG}) ###"
        echo "${EVAL_CMD[@]}" | tee "${EVAL_LOG}"
        "${EVAL_CMD[@]}" 2>&1 | tee -a "${EVAL_LOG}" || { echo "ERROR: evaluation failed for ${TAG} (exit ${PIPESTATUS[0]})" >&2; return 1; }

        # evaluate_enformer.py writes its confusion-matrix PNG to playground/temp/
        CONFUSION_PNG="$(ls -1t "${RESULTS_DIR}"/confusion_matrix.png "${ENFORMER_DIR}"/temp/*final_confusion.png 2>/dev/null | head -1 || true)"
        if [[ -n "${CONFUSION_PNG}" ]]; then
            cp "${CONFUSION_PNG}" "${ASSETS_DIR}/$(basename "${CONFUSION_PNG}")"
        fi
        # Remove intermediate step confusion matrix PNGs to prevent disk bloat
        rm -f "${ENFORMER_DIR}"/temp/*_step*_confusion.png
    else
        echo ""
        echo "### Stage 3b/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
        touch "${EVAL_LOG}"
    fi

    # --- Stage 4: Full-genome inference (same pattern as inference_all_jd.sh) ---
    INFER_CMD=(python scripts/enformer_inference.py
        --model_path "${FINAL_MODEL}"
        --output_file "${PREDICTIONS_FILE}"
        --device cuda)
    if run_stage 4; then
        echo ""
        echo "### Stage 4/5: Full-genome inference (${TAG}) ###"
        echo "${INFER_CMD[@]}"
        "${INFER_CMD[@]}" || { echo "ERROR: inference failed for ${TAG} (exit $?)" >&2; return 1; }
    else
        echo ""
        echo "### Stage 4/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
    fi

    # --- Stage 5: Automated experiment logging ---
    if ! run_stage 5; then
        echo ""
        echo "### Stage 5/5: SKIPPED (--from-stage ${FROM_STAGE}) ###"
        return 0
    fi

    echo ""
    echo "### Stage 5/5: Writing experiment log (${TAG}) ###"

    local FINAL_METRICS EPOCH_VAL_LOSSES EPOCH_SELECTION STRAT_AUDIT NOTES_WARNINGS CONFUSION_REL
    FINAL_METRICS="$(awk '/FINAL EVALUATION RESULTS/{found=1} found' "${EVAL_LOG}" 2>/dev/null || true)"
    EPOCH_VAL_LOSSES="$(grep -hE 'Epoch [0-9]+ Validation Loss' "${TRAIN_LOG}" "${TRAIN_DIRECT_LOG}" 2>/dev/null | awk '!seen[$0]++' || true)"
    # Per-epoch balanced accuracy / selection decisions, so the log shows why
    # a particular epoch's weights were kept.
    EPOCH_SELECTION="$(grep -hE "Epoch [0-9]+ (${SELECT_BY}|balanced_acc|macro_recall|val_loss):|Best epoch by" "${TRAIN_LOG}" "${TRAIN_DIRECT_LOG}" 2>/dev/null | awk '!seen[$0]++' || true)"
    STRAT_AUDIT="$(awk '/STRATIFICATION AUDIT/{found=1} found' "${STRAT_LOG}" 2>/dev/null || true)"
    NOTES_WARNINGS="$(grep -ihE 'warning' "${SHARD_LOG}" "${STRAT_LOG}" "${TRAIN_LOG}" "${TRAIN_DIRECT_LOG}" "${EVAL_LOG}" 2>/dev/null | awk '!seen[$0]++' | sed 's/^/- /' || true)"

    CONFUSION_REL=""
    if [[ -n "${CONFUSION_PNG}" ]]; then
        CONFUSION_REL="assets/$(basename "${CONFUSION_PNG}")"
    fi

    {
        echo "# Enformer Fine-Tune Run: ${TAG}"
        echo ""
        echo "_Run timestamp: ${RUN_TS}_"
        echo ""
        echo "## 1. BED file used"
        echo ""
        echo '```'
        echo "${BED_PATH}"
        echo '```'
        echo ""
        echo "## 2. Dataset output directory"
        echo ""
        echo '```'
        echo "${SHARD_DIR}"
        echo "  train_shards/  valid_shards/  test_shards/"
        if [[ "${MODE}" == "stratified" ]]; then
            echo "  train_shards_stratified/   <- Stage 2 trained on this"
        fi
        echo '```'
        echo ""
        echo "## 2b. Training-sample stratification (train split only)"
        echo ""
        if [[ "${MODE}" == "stratified" ]]; then
            echo "Mode: \`stratified\` — budget ${TARGET_WINDOW_BUDGET} windows, "
            echo "rarity quantile ${RARITY_QUANTILE}, coverage floor ${RARE_COVERAGE_FLOOR}, seed ${SEED}."
            echo "Valid/test shards were **not** resampled."
            echo ""
            echo '```'
            echo "${STRAT_AUDIT:-see ${STRAT_LOG}}"
            echo '```'
        else
            echo "Mode: \`${MODE}\` — no stratification; Stage 2 trained on the full train split."
        fi
        echo ""
        echo "## 3. Train/valid/test split source"
        echo ""
        echo '```'
        echo "${INDEX_BED}"
        echo '```'
        echo ""
        echo "## 4. Commands"
        echo ""
        echo "**Sharding:**"
        echo '```bash'
        echo "${SHARD_CMD[@]}"
        echo '```'
        echo ""
        echo "**Fine-tuning:**"
        echo '```bash'
        echo "${TRAIN_CMD[@]}"
        echo '```'
        echo ""
        echo "**Validation:**"
        echo '```bash'
        echo "${EVAL_CMD[@]}"
        echo '```'
        echo ""
        echo "**Inference:**"
        echo '```bash'
        echo "${INFER_CMD[@]}"
        echo '```'
        echo ""
        echo "## 5. Final validation performance metrics"
        echo ""
        echo "Per-epoch validation loss (training log):"
        echo '```'
        echo "${EPOCH_VAL_LOSSES:-N/A}"
        echo '```'
        echo ""
        echo "Per-epoch checkpoint selection (\`--select_by ${SELECT_BY}\`):"
        echo '```'
        echo "${EPOCH_SELECTION:-N/A}"
        echo '```'
        echo ""
        echo "Final test-set evaluation (\`evaluate_enformer.py\`):"
        echo '```'
        echo "${FINAL_METRICS:-see ${EVAL_LOG}}"
        echo '```'
        if [[ -n "${CONFUSION_REL}" ]]; then
            echo ""
            echo "<figure>"
            echo "    <img src=\"${CONFUSION_REL}\" width=\"400\"/>"
            echo "    <figcaption>Confusion matrix for ${TAG} on the test set.</figcaption>"
            echo "</figure>"
        fi
        echo ""
        echo "## 6. Inference outputs"
        echo ""
        echo "- Checkpoint used: \`${FINAL_MODEL}\`"
        echo "- Predictions file: \`${PREDICTIONS_FILE}\`"
        echo ""
        echo "## 7. Notes / quirks"
        echo ""
        echo "- ${CHECKPOINT_NOTE}"
        if [[ -n "${NOTES_WARNINGS}" ]]; then
            echo "${NOTES_WARNINGS}"
        fi
        echo "- Training mode: \`${MODE}\`; epochs ${EPOCHS}; seed ${SEED}; weight source \`${WEIGHT_SOURCE}\`; selection metric \`${SELECT_BY}\`."
        echo "- Full stage logs: \`${SHARD_LOG}\`, \`${STRAT_LOG}\`, \`${TRAIN_LOG}\`, \`${TRAIN_DIRECT_LOG}\`, \`${EVAL_LOG}\`"
        echo ""
    } >> "${EXPERIMENT_MD}"

    echo "Experiment log written to: ${EXPERIMENT_MD}"
    return 0
}

# -----------------------------------------------------------------------
# 5. Batch loop: process up to N unprocessed cell types from cell_lists.sh,
#    or exactly one cell type if --tag was given.
# -----------------------------------------------------------------------
PROCESSED_COUNT=0

if [[ -n "${TAG_FILTER}" ]]; then
    BED_PATH=""
    while IFS= read -r LINE || [[ -n "${LINE}" ]]; do
        [[ -z "${LINE}" ]] && continue
        LINE_TAG="$(basename "${LINE}" | sed -E 's/^([A-Za-z0-9]+).*/\1/')"
        if [[ "${LINE_TAG}" == "${TAG_FILTER}" ]]; then
            BED_PATH="${LINE}"
            break
        fi
    done < "${CELL_LIST_FILE}"

    if [[ -z "${BED_PATH}" ]]; then
        echo "ERROR: tag '${TAG_FILTER}' not found in ${CELL_LIST_FILE}" >&2
        exit 1
    fi

    echo ""
    echo ">>> Standalone run for tag ${TAG_FILTER} (from-stage ${FROM_STAGE}) <<<"

    if process_cell "${BED_PATH}"; then
        is_processed "${TAG_FILTER}" || mark_processed "${TAG_FILTER}"
        PROCESSED_COUNT=1
        echo ">>> ${TAG_FILTER} complete <<<"
    else
        echo "" >&2
        echo "ERROR: pipeline failed on cell type ${TAG_FILTER} (BED: ${BED_PATH})." >&2
        exit 1
    fi
else
    while IFS= read -r BED_PATH || [[ -n "${BED_PATH}" ]]; do
        [[ -z "${BED_PATH}" ]] && continue
        [[ "${PROCESSED_COUNT}" -ge "${N}" ]] && break

        BED_BASENAME="$(basename "${BED_PATH}")"
        TAG="$(echo "${BED_BASENAME}" | sed -E 's/^([A-Za-z0-9]+).*/\1/')"

        if is_processed "${TAG}"; then
            continue
        fi

        echo ""
        echo ">>> [$((PROCESSED_COUNT + 1))/${N}] Starting cell type ${TAG} <<<"

        if process_cell "${BED_PATH}"; then
            mark_processed "${TAG}"
            PROCESSED_COUNT=$((PROCESSED_COUNT + 1))
            echo ">>> ${TAG} complete and recorded in ${STATE_FILE} (${PROCESSED_COUNT}/${N} this run) <<<"
        else
            echo "" >&2
            echo "ERROR: pipeline failed on cell type ${TAG} (BED: ${BED_PATH})." >&2
            echo "${TAG} was NOT marked as processed -- it will be retried on the next invocation." >&2
            echo "${PROCESSED_COUNT} cell type(s) fully completed and recorded this run before the failure." >&2
            exit 1
        fi
    done < "${CELL_LIST_FILE}"

    if [[ "${PROCESSED_COUNT}" -lt "${N}" ]]; then
        echo ""
        echo "Reached the end of ${CELL_LIST_FILE}: processed ${PROCESSED_COUNT}/${N} requested (all remaining cell types already completed)."
    fi
fi

echo ""
echo "Run complete: ${PROCESSED_COUNT} cell type(s) processed this invocation."
echo "Total cell types completed to date: $(wc -l < "${STATE_FILE}")"
echo "Job ${SLURM_JOB_ID:-local} ended on: $(hostname -s)"
echo "End time: $(date)"

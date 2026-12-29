#!/bin/bash
#SBATCH --job-name=custom-enformer-16state-ernst
#SBATCH --account=pi_ernst
#SBATCH --qos=highp
#SBATCH --time=72:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=GTX1080Ti
#SBATCH --output=/u/home/a/aparikh/chromatin-state-prediction/exp_16state_custom_vs_genentech_fullstack/logs/slurm_ernst_%j.out

# =============================================================================
# run_training_ernst.slurm
#
# Dedicated Slurm pipeline targeting the Ernst lab GPU node (pi_ernst / g5,
# GTX 1080 Ti 11 GB VRAM) using highp QOS (allows 48-72h+ walltimes).
# Uses isolated checkpoint/log/result paths (*_ernst) to avoid colliding with
# any concurrent pi_shared run.
# =============================================================================

set -euo pipefail

EXPERIMENT_DIR="/u/home/a/aparikh/chromatin-state-prediction/exp_16state_custom_vs_genentech_fullstack"
cd "$EXPERIMENT_DIR"

echo "=============================================================================="
echo "UCLA Custom Enformer 16-State Pipeline (Ernst Lab GPU / highp)"
echo "Job ID   : ${SLURM_JOB_ID:-local}"
echo "Hostname : $(hostname -s)"
echo "Start    : $(date)"
echo "=============================================================================="

# Load CUDA toolkit if available
module purge 2>/dev/null || true
module load cuda/11.8 2>/dev/null || true

# Activate conda environment directly via PATH
ENV_PREFIX="${HOME}/.conda/envs/luke"
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "ERROR: Python environment not found at ${ENV_PREFIX}/bin/python" >&2
    exit 1
fi
export CONDA_PREFIX="${ENV_PREFIX}"
export CONDA_DEFAULT_ENV="luke"
export PATH="${ENV_PREFIX}/bin:${PATH}"

# Prevent CUDA memory fragmentation on 11 GB GTX 1080 Ti
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Python: $(which python) ($(python --version 2>&1))"
echo "GPU status:"
nvidia-smi || true
echo "=============================================================================="

# Pipeline options and defaults tuned for 11 GB GTX 1080 Ti and 72h walltime
FROM_STAGE=1
ONLY_STAGE=""
SMOKE_ONLY=0

EPOCHS=3
LEARNING_RATE=5e-5
BATCH_SIZE=1
GRAD_ACCUM=10
MIXED_PRECISION="fp16"
MAX_STEPS_PER_EPOCH=2500
MAX_VAL_SAMPLES=5000
SAVE_STEPS=500
VAL_BATCH_SIZE=2
EVAL_BATCH_SIZE=2
INFER_BATCH_SIZE=2

CKPT_DIR="checkpoints_ernst"
RESULTS_DIR="results_ernst"
COMPARE_DIR="comparison_ernst"
PRED_FILE="predictions/custom_enformer_16state_ernst_predictions.bed.gz"

# Parse CLI flags
while [[ $# -gt 0 ]]; do
    case "$1" in
        [1-6])
            ONLY_STAGE="$1"
            shift
            ;;
        --from-stage)
            FROM_STAGE="$2"
            shift 2
            ;;
        --only-stage|--stage)
            ONLY_STAGE="$2"
            shift 2
            ;;
        --smoke-only)
            SMOKE_ONLY=1
            ONLY_STAGE=1
            shift
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --lr)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --grad-accum)
            GRAD_ACCUM="$2"
            shift 2
            ;;
        --mixed-precision)
            MIXED_PRECISION="$2"
            shift 2
            ;;
        --max-steps-per-epoch)
            MAX_STEPS_PER_EPOCH="$2"
            shift 2
            ;;
        --max-val-samples)
            MAX_VAL_SAMPLES="$2"
            shift 2
            ;;
        --save-steps)
            SAVE_STEPS="$2"
            shift 2
            ;;
        --eval-batch-size)
            EVAL_BATCH_SIZE="$2"
            shift 2
            ;;
        --infer-batch-size)
            INFER_BATCH_SIZE="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

mkdir -p "$CKPT_DIR" "$RESULTS_DIR" "$COMPARE_DIR" logs predictions

echo "Resolved config: epochs=$EPOCHS batch_size=$BATCH_SIZE grad_accum=$GRAD_ACCUM mixed_precision=$MIXED_PRECISION max_steps_per_epoch=$MAX_STEPS_PER_EPOCH max_val_samples=$MAX_VAL_SAMPLES"

should_run_stage() {
    local stage="$1"
    if [[ -n "$ONLY_STAGE" ]]; then
        [[ "$ONLY_STAGE" == "$stage" ]]
    else
        [[ "$stage" -ge "$FROM_STAGE" ]]
    fi
}

# -----------------------------------------------------------------------------
# STAGE 1: Smoke Tests
# -----------------------------------------------------------------------------
if should_run_stage 1; then
    echo ""
    echo ">>> STAGE 1: Mandatory Smoke Tests"
    python scripts/smoke_test.py 2>&1 | tee logs/smoke_test_ernst.log
    echo "Stage 1 completed at $(date)"
    if [[ "$SMOKE_ONLY" -eq 1 ]]; then
        echo "Smoke test only requested. Exiting successfully."
        exit 0
    fi
fi

# -----------------------------------------------------------------------------
# STAGE 2: Dataset Preparation
# -----------------------------------------------------------------------------
if should_run_stage 2; then
    echo ""
    echo ">>> STAGE 2: Dataset Preparation and Integrity Audit"
    if [[ "$ONLY_STAGE" != "2" && -s "data/split_information/train_intervals.parquet" && -s "data/split_information/val_intervals.parquet" && -s "data/split_information/test_intervals.parquet" ]]; then
        echo "Existing train/val/test interval parquets found; skipping regeneration."
    else
        bash scripts/prepare_dataset.sh 2>&1 | tee logs/prepare_dataset_ernst.log
    fi
    echo "Stage 2 completed at $(date)"
fi

# -----------------------------------------------------------------------------
# STAGE 3: Model Training
# -----------------------------------------------------------------------------
if should_run_stage 3; then
    echo ""
    echo ">>> STAGE 3: Training Custom Enformer on 16 States (Ernst Lab GPU)"
    RESUME_FLAG=""
    if [[ -f "${CKPT_DIR}/last.ckpt" ]]; then
        echo "Detected existing checkpoint ${CKPT_DIR}/last.ckpt; resuming..."
        RESUME_FLAG="--resume_from ${CKPT_DIR}/last.ckpt"
    fi

    MAX_STEPS_FLAG=""
    if [[ -n "$MAX_STEPS_PER_EPOCH" && "$MAX_STEPS_PER_EPOCH" != "0" && "$MAX_STEPS_PER_EPOCH" != "none" ]]; then
        MAX_STEPS_FLAG="--max_steps_per_epoch $MAX_STEPS_PER_EPOCH"
    fi

    MAX_VAL_FLAG=""
    if [[ -n "$MAX_VAL_SAMPLES" && "$MAX_VAL_SAMPLES" != "0" && "$MAX_VAL_SAMPLES" != "none" ]]; then
        MAX_VAL_FLAG="--max_val_samples $MAX_VAL_SAMPLES"
    fi

    python src/train.py \
        --epochs "$EPOCHS" \
        --lr "$LEARNING_RATE" \
        --batch_size "$BATCH_SIZE" \
        --gradient_accumulation_steps "$GRAD_ACCUM" \
        --mixed_precision "$MIXED_PRECISION" \
        --save_steps "$SAVE_STEPS" \
        --val_batch_size "$VAL_BATCH_SIZE" \
        --num_workers 4 \
        --checkpoint_dir "$CKPT_DIR" \
        --log_file logs/training_ernst.log \
        --summary_path "${RESULTS_DIR}/training_summary.json" \
        $MAX_STEPS_FLAG \
        $MAX_VAL_FLAG \
        $RESUME_FLAG 2>&1 | tee -a logs/training_ernst.log
    echo "Stage 3 completed at $(date)"
fi

# -----------------------------------------------------------------------------
# STAGE 4: Test Evaluation (Custom vs Genentech on held-out test intervals)
# -----------------------------------------------------------------------------
if should_run_stage 4; then
    echo ""
    echo ">>> STAGE 4: Test Evaluation on Held-Out Intervals"

    EVAL_CKPT="${CKPT_DIR}/best.ckpt"
    if [[ ! -s "$EVAL_CKPT" ]]; then
        EVAL_CKPT="${CKPT_DIR}/last.ckpt"
    fi

    echo "Evaluating Custom Enformer ($EVAL_CKPT)..."
    python src/evaluate.py \
        --model_type custom \
        --model_path "$EVAL_CKPT" \
        --batch_size "$EVAL_BATCH_SIZE" \
        --mixed_precision "$MIXED_PRECISION" \
        --num_workers 4 \
        --output_dir "$RESULTS_DIR" 2>&1 | tee logs/evaluation_custom_ernst.log

    if [[ "$ONLY_STAGE" == "4" || ! -s "results/genentech_enformer_16state_metrics.json" ]]; then
        echo "Evaluating Genentech Baseline..."
        python src/evaluate.py \
            --model_type genentech \
            --mixed_precision "$MIXED_PRECISION" \
            --num_workers 4 \
            --output_dir "$RESULTS_DIR" 2>&1 | tee logs/evaluation_genentech_ernst.log
    else
        echo "Copying existing Genentech baseline metrics from results/ into ${RESULTS_DIR}/..."
        cp -f results/genentech_enformer_16state_* "$RESULTS_DIR"/
    fi

    echo "Stage 4 completed at $(date)"
fi

# -----------------------------------------------------------------------------
# STAGE 5: Head-to-Head Comparative Benchmark
# -----------------------------------------------------------------------------
if should_run_stage 5; then
    echo ""
    echo ">>> STAGE 5: Head-to-Head Comparative Analysis"
    python src/compare.py \
        --custom_results "${RESULTS_DIR}/custom_enformer_16state_metrics.json" \
        --genentech_results "${RESULTS_DIR}/genentech_enformer_16state_metrics.json" \
        --output_dir "$COMPARE_DIR" 2>&1 | tee logs/compare_ernst.log
    echo "Stage 5 completed at $(date)"
fi

# -----------------------------------------------------------------------------
# STAGE 6: Genome-Wide Inference
# -----------------------------------------------------------------------------
if should_run_stage 6; then
    echo ""
    echo ">>> STAGE 6: Genome-Wide Inference"
    INFER_CKPT="${CKPT_DIR}/best.ckpt"
    if [[ ! -s "$INFER_CKPT" ]]; then
        INFER_CKPT="${CKPT_DIR}/last.ckpt"
    fi
    python src/inference.py \
        --model_path "$INFER_CKPT" \
        --batch_size "$INFER_BATCH_SIZE" \
        --mixed_precision "$MIXED_PRECISION" \
        --output_file "$PRED_FILE" 2>&1 | tee logs/inference_ernst.log
    echo "Stage 6 completed at $(date)"
fi

echo ""
echo "=============================================================================="
echo "ERNST LAB PIPELINE COMPLETED SUCCESSFULLY: $(date)"
echo "=============================================================================="

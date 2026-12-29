#!/bin/bash
#SBATCH --job-name=custom-enformer-16state
#SBATCH --account=pi_ernst
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=V100|A100|L40S|H100|H200|A6000
#SBATCH --output=/u/home/a/aparikh/chromatin-state-prediction/exp_16state_custom_vs_genentech_fullstack/logs/slurm_%j.out

# =============================================================================
# run_training.slurm
#
# Dedicated, reproducible Slurm pipeline for training UCLA Custom Enformer on
# Genentech's original 16-state full-stack chromatin annotations, evaluating on
# held-out test intervals, comparing directly against Genentech's published model,
# and generating genome-wide predictions.
#
# Usage:
#   sbatch scripts/run_training.slurm [options]
#
# Options:
#   --from-stage STAGE    Resume from stage: 1 (smoke), 2 (data), 3 (train),
#                         4 (eval), 5 (compare), 6 (infer)
#   --only-stage STAGE    Run only a single stage
#   --smoke-only          Run only stage 1 (smoke test) and exit
#   --epochs N            Number of training epochs (default: 3)
#   --lr RATE             Learning rate (default: 5e-5)
#   --batch-size N        Micro-batch size (default: 1)
#   --grad-accum N        Gradient accumulation steps (default: 10)
#   --mixed-precision MP  Precision: fp16 (default), bf16, or no
# =============================================================================

set -euo pipefail

EXPERIMENT_DIR="/u/home/a/aparikh/chromatin-state-prediction/exp_16state_custom_vs_genentech_fullstack"
cd "$EXPERIMENT_DIR"

echo "=============================================================================="
echo "UCLA Custom Enformer on Genentech 16-State Full-Stack Chromatin Task"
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

# Prevent CUDA memory fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Python: $(which python) ($(python --version 2>&1))"
echo "GPU status:"
nvidia-smi || true
echo "=============================================================================="

# Pipeline options and defaults
FROM_STAGE=1
ONLY_STAGE=""
SMOKE_ONLY=0

EPOCHS=3
LEARNING_RATE=5e-5
BATCH_SIZE=2
GRAD_ACCUM=5
MIXED_PRECISION="auto"
MAX_STEPS_PER_EPOCH=3000
MAX_VAL_SAMPLES=5000
SAVE_STEPS=1000
EVAL_BATCH_SIZE=8
INFER_BATCH_SIZE=8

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

# Resolve mixed precision automatically from GPU compute capability (>=8.0 -> bf16, else fp16)
if [[ "$MIXED_PRECISION" == "auto" ]]; then
    GPU_CC_MAJOR=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | cut -d. -f1 || echo "7")
    if [[ "${GPU_CC_MAJOR:-}" =~ ^[0-9]+$ && "$GPU_CC_MAJOR" -ge 8 ]]; then
        MIXED_PRECISION="bf16"
    else
        MIXED_PRECISION="fp16"
    fi
fi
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
    python scripts/smoke_test.py 2>&1 | tee logs/smoke_test.log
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
        bash scripts/prepare_dataset.sh 2>&1 | tee logs/prepare_dataset.log
    fi
    echo "Stage 2 completed at $(date)"
fi

# -----------------------------------------------------------------------------
# STAGE 3: Model Training
# -----------------------------------------------------------------------------
if should_run_stage 3; then
    echo ""
    echo ">>> STAGE 3: Training Custom Enformer on 16 States"
    RESUME_FLAG=""
    if [[ -f "checkpoints/last.ckpt" ]]; then
        echo "Detected existing checkpoint checkpoints/last.ckpt; resuming..."
        RESUME_FLAG="--resume_from checkpoints/last.ckpt"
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
        --num_workers 4 \
        $MAX_STEPS_FLAG \
        $MAX_VAL_FLAG \
        $RESUME_FLAG 2>&1 | tee -a logs/training.log
    echo "Stage 3 completed at $(date)"
fi

# -----------------------------------------------------------------------------
# STAGE 4: Test Evaluation (Custom vs Genentech on held-out test intervals)
# -----------------------------------------------------------------------------
if should_run_stage 4; then
    echo ""
    echo ">>> STAGE 4: Test Evaluation on Held-Out Intervals"

    EVAL_CKPT="checkpoints/best.ckpt"
    if [[ ! -s "$EVAL_CKPT" ]]; then
        EVAL_CKPT="checkpoints/last.ckpt"
    fi

    echo "Evaluating Custom Enformer ($EVAL_CKPT)..."
    python src/evaluate.py \
        --model_type custom \
        --model_path "$EVAL_CKPT" \
        --batch_size "$EVAL_BATCH_SIZE" \
        --mixed_precision "$MIXED_PRECISION" \
        --num_workers 4 2>&1 | tee logs/evaluation_custom.log

    if [[ "$ONLY_STAGE" == "4" || ! -s "results/genentech_enformer_16state_metrics.json" ]]; then
        echo "Evaluating Genentech Baseline..."
        python src/evaluate.py \
            --model_type genentech \
            --mixed_precision "$MIXED_PRECISION" \
            --num_workers 4 2>&1 | tee logs/evaluation_genentech.log
    else
        echo "Existing Genentech baseline results found at results/genentech_enformer_16state_metrics.json; reusing."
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
        --custom_results results/custom_enformer_16state_metrics.json \
        --genentech_results results/genentech_enformer_16state_metrics.json \
        --output_dir comparison 2>&1 | tee logs/compare.log
    echo "Stage 5 completed at $(date)"
fi

# -----------------------------------------------------------------------------
# STAGE 6: Genome-Wide Inference
# -----------------------------------------------------------------------------
if should_run_stage 6; then
    echo ""
    echo ">>> STAGE 6: Genome-Wide Inference"
    INFER_CKPT="checkpoints/best.ckpt"
    if [[ ! -s "$INFER_CKPT" ]]; then
        INFER_CKPT="checkpoints/last.ckpt"
    fi
    python src/inference.py \
        --model_path "$INFER_CKPT" \
        --batch_size "$INFER_BATCH_SIZE" \
        --mixed_precision "$MIXED_PRECISION" \
        --output_file predictions/custom_enformer_16state_predictions.bed.gz 2>&1 | tee logs/inference.log
    echo "Stage 6 completed at $(date)"
fi

echo ""
echo "=============================================================================="
echo "PIPELINE COMPLETED SUCCESSFULLY: $(date)"
echo "=============================================================================="

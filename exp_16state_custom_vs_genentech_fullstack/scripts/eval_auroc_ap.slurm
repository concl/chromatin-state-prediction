#!/bin/bash
#SBATCH --job-name=eval-16state-auroc
#SBATCH --account=pi_ernst
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=V100|A100|L40S|H100|H200|A6000
#SBATCH --output=/u/home/a/aparikh/chromatin-state-prediction/exp_16state_custom_vs_genentech_fullstack/logs/slurm_eval_auroc_%j.out

set -euo pipefail

EXPERIMENT_DIR="/u/home/a/aparikh/chromatin-state-prediction/exp_16state_custom_vs_genentech_fullstack"
cd "$EXPERIMENT_DIR"

echo "=============================================================================="
echo "16-State Full Test Evaluation (AUROC & Average Precision)"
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

echo "Python: $(which python) ($(python --version 2>&1))"
nvidia-smi || true

GPU_CC_MAJOR=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | cut -d. -f1 || echo "7")
if [[ "${GPU_CC_MAJOR:-}" =~ ^[0-9]+$ && "$GPU_CC_MAJOR" -ge 8 ]]; then
    MIXED_PRECISION="bf16"
else
    MIXED_PRECISION="fp16"
fi

GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo "32000")
if [[ "${GPU_MEM_MB:-}" =~ ^[0-9]+$ && "$GPU_MEM_MB" -ge 40000 ]]; then
    EVAL_BATCH_SIZE=16
else
    EVAL_BATCH_SIZE=8
fi

echo "Resolved: mixed_precision=$MIXED_PRECISION eval_batch_size=$EVAL_BATCH_SIZE"

echo ""
echo ">>> Evaluating Custom Enformer (checkpoints/best.ckpt) on all 185,550 test intervals..."
python src/evaluate.py \
    --model_type custom \
    --model_path checkpoints/best.ckpt \
    --batch_size "$EVAL_BATCH_SIZE" \
    --mixed_precision "$MIXED_PRECISION" \
    --num_workers 4 2>&1 | tee logs/evaluation_custom_auroc.log

echo ""
echo ">>> Evaluating Genentech Baseline (model.ckpt) on all 185,550 test intervals..."
python src/evaluate.py \
    --model_type genentech \
    --batch_size 256 \
    --mixed_precision "$MIXED_PRECISION" \
    --num_workers 4 2>&1 | tee logs/evaluation_genentech_auroc.log

echo ""
echo ">>> Running Head-to-Head Comparison..."
python src/compare.py \
    --custom_results results/custom_enformer_16state_metrics.json \
    --genentech_results results/genentech_enformer_16state_metrics.json \
    --output_dir comparison 2>&1 | tee logs/compare_auroc.log

echo "=============================================================================="
echo "16-STATE AUROC/AP EVALUATION COMPLETED: $(date)"
echo "=============================================================================="

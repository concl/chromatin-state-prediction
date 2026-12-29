#!/bin/bash
#SBATCH --job-name=eval-18state-auroc
#SBATCH --account=pi_ernst
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=V100|A100|L40S|H100|H200|A6000
#SBATCH --output=/u/home/a/aparikh/chromatin-state-prediction/exp_18state_genentech_vs_custom_h2h/logs/slurm_eval_18state_auroc_%j.out

set -euo pipefail

ENFORMER_DIR="/u/home/a/aparikh/chromatin-state-prediction/exp_18state_genentech_vs_custom_h2h"
cd "$ENFORMER_DIR"

echo "=============================================================================="
echo "18-State Head-to-Head Evaluation (AUROC & Average Precision)"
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

python scripts/evaluate_18state_auroc_ap.py \
    --tags IHECRE00000001 IHECRE00000002 \
    --batch_size 1 \
    --mixed_precision auto 2>&1 | tee logs/eval_18state_auroc_ap.log

echo "=============================================================================="
echo "18-STATE AUROC/AP EVALUATION COMPLETED: $(date)"
echo "=============================================================================="

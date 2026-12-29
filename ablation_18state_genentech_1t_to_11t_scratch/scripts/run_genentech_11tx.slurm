#!/bin/bash
#SBATCH --job-name=genentech-11tx
#SBATCH --account=pi_ernst
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|A100|L40S|H100|H200
#SBATCH --output=/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_to_11t_scratch/logs/slurm_%j.out

# =============================================================================
# run_genentech_11tx.slurm
#
# Submits the Genentech 1 -> 11 transformer expansion ablation onto Hoffman2
# Ampere/Ada/Hopper GPUs with >=40 GB VRAM and native BF16 Tensor Cores
# (A6000, A100, L40S, H100, H200) under account pi_ernst (pi_shared, 24h).
# V100 is excluded because Enformer BF16 falls back to slow FP32 emulation
# and FP16 overflows during inference.
# To request RTX A6000 specifically:
#   sbatch --constraint=A6000 scripts/run_genentech_11tx.slurm
# For Ernst Lab's dedicated GTX 1080 Ti node (g5, highp 72h), use:
#   sbatch scripts/run_genentech_11tx_ernst.slurm
# =============================================================================

set -euo pipefail

SCRIPT_DIR="/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_to_11t_scratch/scripts"
mkdir -p "/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_to_11t_scratch/logs"
exec bash "${SCRIPT_DIR}/run_genentech_11tx.sh" "$@"

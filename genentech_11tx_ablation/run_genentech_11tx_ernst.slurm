#!/bin/bash
#SBATCH --job-name=genentech-11tx-ernst
#SBATCH --account=pi_ernst
#SBATCH --qos=highp
#SBATCH --time=72:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=GTX1080Ti
#SBATCH --output=/u/home/a/aparikh/enformer/genentech_11tx_ablation/logs_IHECRE00000001/slurm_ernst_%j.out

# =============================================================================
# run_genentech_11tx_ernst.slurm
#
# Dedicated Slurm launcher targeting Ernst Lab's g5 node (GTX 1080 Ti, 11 GB
# VRAM, highp QOS up to 72h). Uses --gradient_checkpointing auto (which enables
# transformer + conv residual checkpointing automatically on <16 GB GPUs).
# =============================================================================

set -euo pipefail

SCRIPT_DIR="/u/home/a/aparikh/enformer/genentech_11tx_ablation"
mkdir -p "${SCRIPT_DIR}/logs_IHECRE00000001"
exec bash "${SCRIPT_DIR}/run_genentech_11tx.sh" --gradient-checkpointing auto "$@"

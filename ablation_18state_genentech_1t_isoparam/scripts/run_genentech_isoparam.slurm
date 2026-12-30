#!/bin/bash
#SBATCH --job-name=gen-1t-isoparam
#SBATCH --account=pi_ernst
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|A100|L40S|H100|H200
#SBATCH --output=/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_isoparam/logs/slurm_%j.out

set -euo pipefail

SCRIPT_DIR="/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_isoparam/scripts"
mkdir -p "/u/home/a/aparikh/chromatin-state-prediction/ablation_18state_genentech_1t_isoparam/logs"
exec bash "${SCRIPT_DIR}/run_genentech_isoparam.sh" "$@"

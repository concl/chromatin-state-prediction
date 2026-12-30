#!/bin/bash
#SBATCH --job-name=enformer-pangenome-demo
#SBATCH --account=pi_ernst
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --constraint=L40S|A6000|A100|H100|H200|V100|GTX1080Ti
#SBATCH --output=logs/pangenome_demo.%j.out
#SBATCH --error=logs/pangenome_demo.%j.err

# End-to-end downstream utility demonstration:
#   1. Prepare focused HPRC v1.1 pangenome linear haplotype subset (if not cached)
#   2. Run full-strength 11-layer Custom Enformer (18-state, 251.3M params) inference
#      on both IHECRE00000001 (top balanced-acc checkpoint) and IHECRE00000002
#      (strong ZNF/Rpts recall checkpoint) with auto bf16 (Ampere+) / fp32 (pre-Ampere)
#   3. Run differential 18-state chromatin-state analysis & generate publication figures
#
# Usage:
#   cd /u/home/a/aparikh/chromatin-state-prediction/downstream_pangenome_annotation
#   sbatch scripts/run_pangenome_demo.slurm
#   (or locally on a GPU node: bash scripts/run_pangenome_demo.slurm)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${EXP_DIR}"
mkdir -p logs results/figures

echo "============================================================"
echo "Job ${SLURM_JOB_ID:-local} started on $(hostname -s) at $(date)"
echo "Working dir: ${EXP_DIR}"
echo "============================================================"

# Environment setup (mirrors exp_18state_custom_enformer_7cells/scripts/run_pipeline_slurm_ernst.sh)
ENV_PREFIX="${HOME}/.conda/envs/luke"
if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "ERROR: Python environment not found at ${ENV_PREFIX}/bin/python" >&2
    exit 1
fi
export CONDA_PREFIX="${ENV_PREFIX}"
export CONDA_DEFAULT_ENV="luke"
export PATH="${ENV_PREFIX}/bin:${PATH}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Python: $(which python) ($(python --version 2>&1))"
nvidia-smi 2>&1 || echo "No GPU detected (falling back to CPU if run directly)."

# Verify symlinks / storage layout
SCRATCH_DATA="/u/scratch/a/aparikh/enformer/pangenome_subset"
SCRATCH_OUT="/u/scratch/a/aparikh/enformer/downstream_pangenome_annotation/predictions"
mkdir -p "${SCRATCH_DATA}" "${SCRATCH_OUT}"
ln -sfn "${SCRATCH_DATA}" "${EXP_DIR}/data"
ln -sfn "${SCRATCH_OUT}" "${EXP_DIR}/predictions"

# Step 1: Prepare minimal HPRC pangenome subset (idempotent — uses cached slices if present)
echo ""
echo "[Step 1/3] Preparing HPRC v1.1 pangenome linear haplotype subset..."
if [[ ! -f "${EXP_DIR}/data/metadata/haplotypes.json" ]]; then
    python "${SCRIPT_DIR}/fetch_or_prepare_pangenome_subset.py" \
        --out_dir "${SCRATCH_DATA}"
else
    echo "  Cached subset found at ${EXP_DIR}/data/metadata/haplotypes.json; skipping download."
fi

# Step 2: Run 11T Custom Enformer inference (IHECRE00000001 + IHECRE00000002)
echo ""
echo "[Step 2/3] Running 11-layer Custom Enformer (18-state) inference..."
CKPT1="${EXP_DIR}/checkpoints/enformer_IHECRE00000001.pt"
CKPT2="${EXP_DIR}/checkpoints/enformer_IHECRE00000002.pt"

python "${SCRIPT_DIR}/enformer_inference.py" \
    --model_path "${CKPT1}" \
    --cell_tag IHECRE00000001 \
    --manifest "${EXP_DIR}/data/metadata/haplotypes.json" \
    --out_dir "${SCRATCH_OUT}" \
    --mixed_precision auto \
    --batch_size 1

python "${SCRIPT_DIR}/enformer_inference.py" \
    --model_path "${CKPT2}" \
    --cell_tag IHECRE00000002 \
    --manifest "${EXP_DIR}/data/metadata/haplotypes.json" \
    --out_dir "${SCRATCH_OUT}" \
    --mixed_precision auto \
    --batch_size 1

# Step 3: Differential 18-state chromatin-state analysis & publication figures
echo ""
echo "[Step 3/3] Running differential chromatin-state analysis & generating figures..."
python "${SCRIPT_DIR}/analyze_pangenome_chromatin_diffs.py" \
    --data_dir "${EXP_DIR}/data" \
    --pred_dir "${EXP_DIR}/predictions" \
    --results_dir "${EXP_DIR}/results" \
    --cells IHECRE00000001 IHECRE00000002

echo ""
echo "============================================================"
echo "Pipeline completed successfully at $(date)"
echo "============================================================"

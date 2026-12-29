#!/bin/bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$EXPERIMENT_DIR"

ENV_PREFIX="${HOME}/.conda/envs/luke"
export CONDA_PREFIX="$ENV_PREFIX"
export CONDA_DEFAULT_ENV="luke"
export PATH="$ENV_PREFIX/bin:$PATH"

DATA_CSV="${1:-/u/home/a/aparikh/.cache/huggingface/hub/datasets--Genentech--human-chromhmm-fullstack-data/snapshots/36b70713716ce5344dd76dafd10efa544b776faf/data.csv}"

if [[ ! -f "$DATA_CSV" ]]; then
    echo "ERROR: Genentech data.csv not found at $DATA_CSV"
    exit 1
fi

echo "=============================================================================="
echo "Preparing Genentech 16-State Dataset Splits"
echo "Dataset source : $DATA_CSV"
echo "Output dir     : $EXPERIMENT_DIR/data/split_information"
echo "=============================================================================="

python src/preprocessing.py \
    --data_csv "$DATA_CSV" \
    --output_dir "$EXPERIMENT_DIR/data/split_information"

echo "Dataset preparation complete."

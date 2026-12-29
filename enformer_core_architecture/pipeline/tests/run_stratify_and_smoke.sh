#!/bin/bash
#$ -cwd
#$ -o strat_joblog.$JOB_ID
#$ -j y
#$ -l h_rt=2:00:00,h_data=32G
#$ -pe shared 1
#
# 1. Smoke-test the edited CLI entrypoints (argparse + imports still valid).
# 2. Build the real stratified training samples for the two pilot cell types.

set +u
. /u/local/Modules/default/init/modules.sh
module load anaconda3
source ~/.bashrc
conda activate luke
set -u

cd /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture
export PYTHONPATH="${PYTHONPATH:-}:/u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture"
echo "Host: $(hostname -s)  Start: $(date)"

echo ""
echo "########## SMOKE TEST: edited entrypoints still load and parse ##########"
for s in playground/evaluate_enformer.py playground/finetune_enformer.py playground/enformer_inference.py; do
    echo "--- $s --help ---"
    python "$s" --help > /dev/null && echo "  OK: $s"
done

echo ""
echo "########## STRATIFIED SAMPLES (real data) ##########"
for TAG in IHECRE00000002 IHECRE00000004; do
    echo ""
    echo "===================== $TAG ====================="
    python pipeline/build_stratified_sample.py \
        --train_shards_dir shared_data/binned_dataframe_${TAG}/train_shards \
        --output_dir shared_data/binned_dataframe_${TAG}/train_shards_stratified \
        --tag ${TAG} \
        --target_window_budget 10000 \
        --rarity_quantile 0.25 \
        --rare_coverage_floor 0.95 \
        --seed 42 || echo "FAILED for $TAG"
done

echo ""
echo "Exit: $?  End: $(date)"

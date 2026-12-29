#!/bin/bash
#$ -cwd
#$ -o sanity_joblog.$JOB_ID
#$ -j y
#$ -l h_rt=0:30:00,h_data=16G
#$ -pe shared 1
#
# Run the pipeline sanity checks on a compute node.
# The login node's 4 GB `ulimit -v` cannot map torch, so the two shuffling
# checks can only be exercised here.
#
#   qsub pipeline/tests/run_sanity_checks.sh

set +u
. /u/local/Modules/default/init/modules.sh
module load anaconda3
source ~/.bashrc
conda activate luke
set -u

cd /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture
echo "Host: $(hostname -s)  Start: $(date)"
python pipeline/tests/sanity_checks.py
echo "Exit: $?  End: $(date)"

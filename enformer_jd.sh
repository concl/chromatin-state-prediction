#!/bin/bash
#$ -cwd
#$ -o joblog.$JOB_ID
#$ -j y
#$ -l h_rt=12:00:00,h_data=16G
#$ -l gpu
#$ -pe shared 1
#$ -M $USER@mail
#$ -m bea

echo "Job $JOB_ID started on: " `hostname -s`
echo "Start time: " `date`
echo " "

# Load module system
. /u/local/Modules/default/init/modules.sh

# Load required modules
module load anaconda3
module load cuda

# Activate your conda env
source ~/.bashrc
conda activate luke

echo "Python location:"
which python
python --version

echo "Checking GPU"
nvidia-smi

echo "Checking torch GPU"
python - <<EOF
import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
EOF

# Go to your folder
cd ~/enformer

echo "Running script"
/usr/bin/time -v python scratch.py

echo " "
echo "Job $JOB_ID ended on: " `hostname -s`
echo "End time: " `date`
echo " "

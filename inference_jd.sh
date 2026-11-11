#!/bin/bash
#$ -cwd
#$ -o joblog.$JOB_ID
#$ -j y
#$ -l h_rt=12:00:00,h_data=32G
#$ -l gpu,V100,cuda=1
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
module load cuda/11.8

# Activate your conda env
source ~/.bashrc
conda activate luke

echo "Python location:"
which python
python --version

echo "Checking GPU"
nvidia-smi

export PYTHONPATH=$PYTHONPATH:/u/home/a/aparikh/enformer
export CUDA_LAUNCH_BLOCKING=1
export CUDNN_DETERMINISTIC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_CUDNN_V8_API_ENABLED=0
export POLARS_SKIP_CPU_CHECK=1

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

echo "Running inference"
python playground/enformer_inference.py \
  --model_path checkpoints_IHECRE00001475/enformer_IHECRE00001475.pt \
  --output_file predictions_IHECRE00001475_chr22.bed.gz \
  --chromosomes chr22 \
  --device cuda
echo " "
echo "Job $JOB_ID ended on: " `hostname -s`
echo "End time: " `date`
echo " "

#!/bin/bash
#$ -cwd
#$ -o joblog.$JOB_ID
#$ -j y
#$ -l h_rt=12:00:00,h_data=16G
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
module load cuda/11.8  # <--- OPTIONAL/SAFE: specify module version if needed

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


accelerate launch \
  --mixed_precision no \
  --num_processes 1 \
  --num_machines 1 \
  --dynamo_backend no \
  playground/finetune_enformer.py \
  --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00001475/train_shards \
  --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00001475/valid_shards \
  --batch_size 1 \
  --epochs 10 \
  --lr 5e-5 \
  --output_dir playground/enformer_IHECRE00001475.pt \
  --checkpoint_dir checkpoints_IHECRE00001475

echo " "
echo "Job $JOB_ID ended on: " `hostname -s`
echo "End time: " `date`
echo " "

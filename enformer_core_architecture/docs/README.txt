CHROMATIN STATE PREDICTION WORKFLOW (NO-LEAKAGE PATH)
======================================================

PHASE 1: ENVIRONMENT SETUP & DATA PREPARATION
---------------------------------------------

Step 1: Navigate to the Repository
Open PowerShell and change to your project directory:
cd "D:\Ernst Lab\chromatin-state-prediction"

Step 2: Install Python and Dependencies
If you have not already configured your environment, install Python 3.13 and uv:

# Install Python
winget install -e --id Python.Python.3.13
# *RESTART POWERSHELL AFTER THIS STEP*

# Verify Python installation
python --version

# Install uv
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# *RESTART POWERSHELL AGAIN AFTER THIS STEP*

# Verify uv and sync project dependencies
uv --version
uv sync


Step 3: Configure Environment Variables
Create your local .env file by copying the template:
Copy-Item .env.example .env

Open .env in a text editor and fill in your credentials:
HUGGINGFACE_API_KEY = "hf_your_token"
CUDA_VISIBLE_DEVICES = "0"
BED_FILES_REMOTE_PATH = "hoffman2.idre.ucla.edu:/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/"
SSH_USERNAME = "your_username"
SSH_PASSWORD = "your_password"

Note: The SSH fields are only required if you are pulling new BED files from the remote server.


Step 4: Download the Human Genome Reference
Generate the reference genome files (saved to sample\human_genome):
uv run python -c "from templates.data import get_all_chromosomes; get_all_chromosomes()"


Step 5: Download Cell Type BED Files
Download files into sample\bed_files using ONE of the methods below:

# Option A: Download any 5 random files
uv run python -c "from templates.data import get_bed_files; print(get_bed_files(n_files=5))"

# Option B: Download specific file names
uv run python -c "from templates.data import get_bed_files; print(get_bed_files(file_names=['NAME_1.bed.gz','NAME_2.bed.gz']))"

Verify your downloaded files:
Get-ChildItem sample\bed_files


======================================================
PHASE 2: NO-LEAKAGE DATASET GENERATION
---------------------------------------------

Step 6: Generate Dataset Shards
Pick a BED file from your sample\bed_files directory (e.g., IHECRE00001475.1_18_ChromHMM.bed.gz). Run the following command to split your data using the predefined, leak-proof Enformer boundaries:

uv run python -c "from templates.data import generate_shards_from_index; generate_shards_from_index(annotation_bed_file='IHECRE00001475.1_18_ChromHMM.bed.gz', output_dir='sample/binned_dataframe_IHECRE00001475')"

CRITICAL RULE: Always use generate_shards_from_index(...). Do NOT use the older generate_shards(...) function, as it will cause data leakage.

This command generates three distinct directories under sample\binned_dataframe_IHECRE00001475\:
- train_shards
- valid_shards
- test_shards


======================================================
PHASE 3: MODEL TRAINING, VALIDATION, & INFERENCE
---------------------------------------------

Step 7: Fine-Tune the Enformer Model
Choose the command that fits your hardware setup:

# Single GPU Setup:
uv run accelerate launch playground/finetune_enformer.py `
  --data_dir ../sample/binned_dataframe_IHECRE00001475/train_shards `
  --val_data_dir ../sample/binned_dataframe_IHECRE00001475/valid_shards `
  --batch_size 1 `
  --epochs 1 `
  --lr 5e-5 `
  --output_dir enformer_IHECRE00001475.pt `
  --checkpoint_dir checkpoints_IHECRE00001475

# Multi-GPU Setup (e.g., 3 GPUs):
uv run accelerate launch `
  --multi_gpu `
  --num_processes 3 `
  --gpu_ids 0,1,2 `
  --mixed_precision bf16 `
  playground/finetune_enformer.py `
  --data_dir ../sample/binned_dataframe_IHECRE00001475/train_shards `
  --val_data_dir ../sample/binned_dataframe_IHECRE00001475/valid_shards `
  --batch_size 2 `
  --epochs 1 `
  --lr 5e-5 `
  --output_dir enformer_IHECRE00001475.pt `
  --checkpoint_dir checkpoints_IHECRE00001475

Your finalized model will save to: playground\enformer_IHECRE00001475.pt


Step 8: Validate the Trained Model
Evaluate your model against the validation shards to view accuracy metrics and generate confusion matrices (saved under playground\temp):
uv run python playground/evaluate_enformer.py `
  --model_path playground/enformer_IHECRE00001475.pt `
  --data_dir ../sample/binned_dataframe_IHECRE00001475/valid_shards `
  --batch_size 1 `
  --print_every 50


Step 9: Run Inference (Predictions)
# Test with a single chromosome (Chromosome 22) first:
uv run python playground/enformer_inference.py `
  --model_path enformer_IHECRE00001475.pt `
  --output_file predictions_IHECRE00001475_chr22.bed.gz `
  --chromosomes chr22 `
  --device cuda

# Run on all chromosomes once verified:
uv run python playground/enformer_inference.py `
  --model_path enformer_IHECRE00001475.pt `
  --output_file predictions_IHECRE00001475_all_chromosomes.bed.gz `
  --device cuda

Outputs will go in:
- playground\predictions_IHECRE00001475_chr22.bed.gz
- playground\predictions_IHECRE00001475_all_chromosomes.bed.gz


======================================================
PHASE 4: DOCUMENTATION & ITERATION
---------------------------------------------

Step 10: Log the Experiment
Keep your lab notes organized. Create a folder and a markdown file for this run:
Path: experiments\enformer_IHECRE00001475\enformer_IHECRE00001475.md

Make sure to document:
1. BED file used
2. Dataset output directory
3. Train/valid/test split source (sample/enformer_sequences/data_human_sequences_enformer.bed)
4. Training and validation commands
5. Final validation performance metrics
6. Inference commands and final prediction filenames
7. Any notes, quirks, or edge-case behavior you noticed


Step 11: Repeat for New Cell Types
When you are ready to process a new cell type, repeat Steps 6 through 10 with the new filenames and output directories:

uv run python -c "from templates.data import generate_shards_from_index; generate_shards_from_index(annotation_bed_file='OTHER_FILE.bed.gz', output_dir='sample/binned_dataframe_OTHER_FILE')"

uv run accelerate launch playground/finetune_enformer.py `
  --data_dir ../sample/binned_dataframe_OTHER_FILE/train_shards `
  --val_data_dir ../sample/binned_dataframe_OTHER_FILE/valid_shards `
  --batch_size 1 `
  --epochs 1 `
  --lr 5e-5 `
  --output_dir enformer_OTHER_FILE.pt `
  --checkpoint_dir checkpoints_OTHER_FILE

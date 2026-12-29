# Faithful Reproduction of Genentech's Enformer Training Procedure (18-State Adaptation)

This directory contains a clean, independent, and faithful reproduction of Genentech's published Enformer training procedure, adapted strictly from their original 16-state full-stack classification task to our UCLA Ernst Lab 18-state cell-specific chromatin prediction task.

---

## 1. Investigation of Genentech's Published Implementation

Our implementation is based directly on the primary source code and artifacts released by Genentech:
* **Reference Model**: [`Genentech/human-chromhmm-fullstack-model`](https://huggingface.co/Genentech/human-chromhmm-fullstack-model)
* **Actual Training Notebook**: [`2_model.ipynb`](https://huggingface.co/Genentech/human-chromhmm-fullstack-model/resolve/main/2_model.ipynb)
* **Data Preparation Notebook**: [`1_data.ipynb`](https://huggingface.co/datasets/Genentech/human-chromhmm-fullstack-data/resolve/main/1_data.ipynb)
* **Execution Logs**: `output.log` from the model repository
* **gReLU Framework**: `grelu` v1.1.0 (matching `1.0.4.post1.dev39`)

### Key Findings and Discrepancy Resolution

1. **Loss Function and Activation Discrepancy**:
   - The Hugging Face model card table listed `Loss: Binary Cross-Entropy (with class weights)`.
   - Inspection of `2_model.ipynb` (Cell 18) and `output.log` (lines 30–32) confirms that Genentech configured:
     ```python
     train_params = {'task': 'multiclass', 'optimizer': 'adam', 'lr': 1e-4, 'class_weights': class_weights, ...}
     ```
   - In `grelu.lightning.LightningModel`, `task: "multiclass"` automatically initializes:
     - **Loss**: `torch.nn.CrossEntropyLoss(weight=class_weights)`
     - **Activation**: `torch.nn.Softmax(dim=1)`
   - The model card entry was an errant copy-paste description. Genentech's true implementation strictly uses **multiclass CrossEntropyLoss with Softmax**.

2. **Pretrained Backbone Weight Initialization**:
   - Genentech did **not** fine-tune from an already fine-tuned 16-state checkpoint.
   - `EnformerPretrainedModel` in `grelu.model.models` initializes the full 11-transformer Enformer architecture (`n_tasks=5313`) and downloads the pretrained human backbone weights from [`Genentech/enformer-model`](https://huggingface.co/Genentech/enformer-model) (`human_state_dict.h5`).
   - The transformer tower is then truncated to `n_transformers=1` (preserving block 0, discarding blocks 1–10).
   - A fresh task head (`ConvHead`) with `n_tasks` output channels is attached.
   - Our implementation reproduces this exact base initialization, loading `human_state_dict.h5` and transferring all 7 conv blocks, transformer block 0, and the pointwise conv block.

3. **Class Weighting Calculation**:
   - In `2_model.ipynb` (Cell 16):
     ```python
     class_prop = train_dataset.labels.squeeze().mean(0)
     class_weights = 1 / (class_prop * 10)
     ```
   - Class weights are calculated as the reciprocal of 10 times the empirical class frequency across the training set and passed directly to `torch.nn.CrossEntropyLoss(weight=class_weights)`.

---

## 2. Parity & Methodological Comparison

| Parameter / Dimension | Genentech Original (16-State) | Our Reproduction (18-State) | UCLA Custom Enformer |
|---|---|---|---|
| **Backbone Architecture** | `EnformerTrunk` (`n_transformers=1`) | `EnformerTrunk` (`n_transformers=1`) | EleutherAI Enformer (11 transformers) |
| **Pretrained Weights** | `Genentech/enformer-model` (`human_state_dict.h5`) | `Genentech/enformer-model` (`human_state_dict.h5`) | `EleutherAI/enformer-official-rough` |
| **Retained Backbone Parameters** | 71,442,944 (99.92%) | 71,442,944 (99.92%) | ~240M parameters |
| **Classification Head** | `ConvHead` (16 classes, 49,168 params) | `ConvHead` (18 classes, 55,314 params) | Linear head (18 classes) |
| **Task / Loss** | Multiclass `CrossEntropyLoss` | Multiclass `CrossEntropyLoss` | Weighted `CrossEntropyLoss` |
| **Activation** | `Softmax(dim=1)` | `Softmax(dim=1)` | `Softmax(dim=-1)` |
| **Class Weighting Formula** | `1 / (class_prop * 10)` | `1 / (class_prop * 10)` | Normalized inverse frequency |
| **Optimizer** | Adam | Adam | AdamW (with linear warmup) |
| **Learning Rate** | `1e-4` | `1e-4` | `5e-5` |
| **Training Framework** | `grelu.lightning.LightningModel` | `grelu.lightning.LightningModel` | Custom PyTorch loop (Accelerate) |
| **Model Selection** | PyTorch Lightning `ModelCheckpoint` | PyTorch Lightning `ModelCheckpoint` | Custom validation balanced acc |
| **Input Context** | 1,024 bp (full-stack segments) | 196,608 bp DNA (Ernst Lab task) | 196,608 bp DNA (Ernst Lab task) |
| **Target Classes** | 16 universal ChromHMM states | 18 cell-specific ChromHMM states | 18 cell-specific ChromHMM states |
| **Output Resolution** | 1 prediction per segment | 896 central 128 bp bins (`crop_len=320`) | 896 central 128 bp bins |

---

## 3. Directory Structure

```text
genentech_original_method_18state/
├── README.md                              # This comprehensive methodology report
├── config/
│   └── config.json                        # Experiment hyperparameters and data paths
├── src/
│   ├── __init__.py                        # Package init
│   ├── model.py                           # EnformerPretrainedModel loader & weight audit
│   ├── dataset.py                         # Parquet adapter inheriting from LabeledSeqDataset
│   ├── train.py                           # gReLU / PyTorch Lightning training pipeline
│   ├── evaluate.py                        # Test evaluation on untouched test shards
│   ├── inference.py                       # Sliding-window genome-wide inference (BED.GZ)
│   └── compare.py                         # Head-to-head comparison vs custom Enformer
├── scripts/
│   ├── smoke_test.py                      # 12-step preflight verification harness
│   └── run_pipeline.slurm                 # UCLA Hoffman2 Slurm submission script
├── checkpoints/                           # Saved checkpoints (symlinked to scratch)
│   ├── best.ckpt                          # Selected checkpoint (monitors val_loss)
│   └── last.ckpt                          # Final epoch checkpoint
├── logs/                                  # Complete execution and metric logs
│   ├── smoke_test.log
│   ├── training.log
│   ├── evaluation.log
│   ├── inference.log
│   └── compare.log
├── results/                               # Test set quantitative evaluation artifacts
│   ├── metrics.json                       # Overall & per-class test metrics
│   ├── per_class_metrics.csv              # Per-class precision, recall, F1, support
│   └── confusion_matrix.csv               # 18x18 raw confusion matrix counts
├── predictions/                           # Genome-wide inference deliverables
│   └── genentech_18state_predictions_<TAG>_all_chromosomes.bed.gz
├── metadata/                              # Model audits and provenance
│   ├── architecture_report.json           # Layer and tensor parameter details
│   ├── pretrained_weights_report.json     # Pretrained weight loading audit
│   ├── training_configuration.json        # Snapshot of all hyperparameter settings
│   └── environment.txt                    # System, CUDA, PyTorch, and library versions
└── comparison/                            # Head-to-head evaluation artifacts
    ├── comparison.csv                     # Side-by-side metric comparison
    ├── per_class_comparison.csv           # Per-class accuracy/F1 deltas
    └── comparison_report.txt              # Textual benchmark report
```

---

## 4. Hardware Limitations & Minimum Necessary Deviations

* **Cluster Environment**: UCLA Hoffman2, PI Ernst allocation (`pi_ernst`), queue `highp`.
* **Hardware Profile**: `g5` nodes feature 2x NVIDIA GeForce GTX 1080 Ti GPUs (11,264 MiB VRAM per GPU).
* **VRAM Consumption**: In Genentech's original experiments, sequences were 1,024 bp, fitting batch size 512 in memory. For 196,608 bp sequences, each sample requires **7,232 MB VRAM** during forward and backward passes.
* **Batch Size Deviation**: Physical batch size on GTX 1080 Ti must be **`batch_size = 1`** per GPU (batch size 2 exceeds 14 GB and triggers CUDA Out-of-Memory).
* **Gradient Accumulation**: To emulate larger mini-batch stability, 10 gradient accumulation steps are applied by default (`accumulate_grad_batches = 10`), yielding an effective batch size of 10 windows per step.

---

## 5. Verification: 12-Step Preflight Smoke Test

Before training, run the comprehensive verification harness:
```bash
srun -A pi_ernst --qos=highp --gres=gpu:1 --mem=16G --time=00:05:00 \
    ~/.conda/envs/luke/bin/python genentech_original_method_18state/scripts/smoke_test.py
```

### Verified Checks:
1. `TEST 1/12`: Architecture instantiation (`EnformerPretrainedModel`)
2. `TEST 2/12`: Pretrained weights strictly loaded from `Genentech/enformer-model` (`human_state_dict.h5`) — **71,442,944 pretrained weights (99.9226%)**, 0 missing keys, 0 unexpected keys
3. `TEST 3/12`: Architecture parity — 1 transformer block, 7 conv blocks, 1 pointwise conv
4. `TEST 4/12`: Classification head dimensions — 3,072 in-channels, exactly 18 out-channels (55,314 parameters)
5. `TEST 5/12`: Real dataset batch loading from UCLA Ernst lab Parquet shards
6. `TEST 6/12`: Sequence input shape `[4, 196608]`, float32 one-hot encoding
7. `TEST 7/12`: Label shape `[18, 896]`, float32 one-hot encoding, matching 18 ChromHMM states
8. `TEST 8/12`: Forward pass producing `[1, 18, 896]` logits
9. `TEST 9/12`: Multi-class `CrossEntropyLoss` calculation with Genentech class weights
10. `TEST 10/12`: Backward pass with non-zero gradient propagation through all 83 trainable parameter tensors across head and backbone
11. `TEST 11/12`: Checkpoint serialization and re-loading integrity
12. `TEST 12/12`: Validation batch evaluation pass

---

## 6. How to Run the Pipeline

### Slurm Submission (UCLA Hoffman2)
To submit the complete automated pipeline (Stages 1 through 5):
```bash
sbatch genentech_original_method_18state/scripts/run_pipeline.slurm --tag IHECRE00000001
```

### Selective Stage Execution
* **Smoke test only**:
  ```bash
  sbatch genentech_original_method_18state/scripts/run_pipeline.slurm --smoke-only
  ```
* **Evaluation only**:
  ```bash
  sbatch genentech_original_method_18state/scripts/run_pipeline.slurm --only-stage 3
  ```
* **Genome-wide inference only**:
  ```bash
  sbatch genentech_original_method_18state/scripts/run_pipeline.slurm --only-stage 4
  ```
* **Head-to-head comparison only**:
  ```bash
  sbatch genentech_original_method_18state/scripts/run_pipeline.slurm --only-stage 5
  ```

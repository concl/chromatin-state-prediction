# Genentech Pretrained Enformer Fine-Tuning & Benchmarking Pipeline

This pipeline implements a complete, independent, and reproducible training, evaluation, inference, and benchmarking workflow for the **Genentech Enformer architecture** (`Genentech/human-chromhmm-fullstack-model`), holding all experimental variables constant to enable a direct head-to-head comparison against our existing custom Enformer chromatin-state prediction model.

---

## 1. Research Objective & Experimental Parity

| Experimental Dimension | Existing Custom Enformer | Fine-Tuned Genentech Enformer | Parity Status |
|---|---|---|---|
| **Backbone Architecture** | `EleutherAI/enformer-official-rough` | `Genentech/human-chromhmm-fullstack-model` | **Test Variable** |
| **Pretrained Weights** | EleutherAI rough weights | Genentech pretrained checkpoint (`model.ckpt`) | **Test Variable** |
| **Output Task** | 18-class cell-specific ChromHMM | 18-class cell-specific ChromHMM (adapted head) | **Identical** |
| **Input Sequence Context** | 196,608 bp DNA | 196,608 bp DNA (one-hot ACGTN) | **Identical** |
| **Resolution Per Bin** | 128 bp | 128 bp | **Identical** |
| **Predicted Central Bins** | 896 bins (114,688 bp) | 896 bins (114,688 bp, crop_len=320) | **Identical** |
| **Flank Context** | 40,960 bp on each side | 40,960 bp on each side | **Identical** |
| **Dataset Shards** | `sample/binned_dataframe_<TAG>` | Exact same existing parquet shards | **Identical** |
| **Loss Function** | Weighted Cross-Entropy Loss | Weighted Cross-Entropy Loss | **Identical** |
| **Class Weights** | Computed from full train split (`raw`) | Computed from full train split (`raw`) | **Identical** |
| **Optimizer & LR** | AdamW, lr=5e-5, warmup=100 | AdamW, lr=5e-5, warmup=100 | **Identical** |
| **Micro-batch / Accumulation** | Batch size 1, 10 grad accum (10 windows/step) | Batch size 1, 10 grad accum (10 windows/step) | **Identical** |
| **Epochs** | 3 epochs | 3 epochs | **Identical** |
| **Model Selection Metric** | Balanced Accuracy on validation split | Balanced Accuracy on validation split | **Identical** |
| **Genome-Wide Inference** | Sliding window, merged BED.GZ | Sliding window, merged BED.GZ | **Identical** |

---

## 2. Genentech Pretrained Weight Transfer & Output Head Adaptation

The released Genentech checkpoint (`Genentech/human-chromhmm-fullstack-model`) is configured for 16 universal full-stack states. Our target task requires 18 cell-specific states.

To preserve the pretrained representations:
1. **Backbone Retention:** All **123 backbone layers** (`conv_tower` [100 keys], `transformer_tower` [16 keys], and `pointwise_conv` [7 keys]) are strictly transferred from `model.ckpt`.
2. **Parameters Retained:** **71,459,968 parameters (99.92%)** are loaded directly from the pretrained checkpoint.
3. **Head Adaptation:** The original 16-class head is replaced by an 18-class 1x1 convolution head (`ConvHead` with `in_channels=3072`, `out_channels=18`, `kernel_size=1`, no pooling), contributing **55,314 newly initialized parameters (0.08%)**.
4. **Bin Alignment:** `crop_len=320` is applied to crop 320 bins from each flank of the 1,536 raw bins, yielding exactly 896 central prediction bins matching the existing dataset.

The weight transfer is audited and logged to `playground/genentech/metadata_<TAG>/checkpoint_loading_report.json`.

---

## 3. Implemented Deliverables

1. **`templates/genentech_model.py`**:
   `GenentechEnformerForSequenceClassification` model class with automated checkpoint weight loading, strict backbone verification, flexible input handling (`[B, 196608]` integer indices or `[B, 4, 196608]` one-hot), and `[B, 896, 18]` output logits.
2. **`playground/finetune_genentech.py`**:
   Standalone fine-tuning script with Accelerator mixed precision, gradient accumulation, class-weighted cross-entropy, streaming shard shuffling, and validation checkpoint selection.
3. **`playground/evaluate_genentech.py`**:
   Standalone evaluation script calculating overall accuracy, balanced accuracy, per-class precision/recall/F1, macro-F1, weighted-F1, and generating confusion matrix CSV and PNG figures.
4. **`playground/genentech_inference.py`**:
   Sliding-window genome-wide inference script across all human chromosomes (`chr1`-`chr22`, `chrX`, `chrY`), merging adjacent same-state bins into compressed BED files (`.bed.gz`).
5. **`playground/compare_models.py`**:
   Direct head-to-head benchmarking tool producing summary CSVs, per-class metric deltas, side-by-side confusion matrix comparisons, and automated textual reports.
6. **`playground/smoke_test_genentech.py`**:
   12-step validation harness confirming weight transfer, real batch loading, forward pass, loss calculation, backward gradient flow, checkpoint save/reload, and validation.
7. **`run_pipeline_genentech.slurm`**:
   Modular Slurm pipeline runner for UCLA Hoffman2 with stages 1 through 5.
8. **`playground/genentech/metadata/config_genentech.json`**:
   Standardized experiment configuration and hyperparameter reference.

---

## 4. Output Directory Structure

All Genentech artifacts are kept strictly isolated from the custom Enformer files under `playground/genentech/`:

```text
playground/
    genentech/
        checkpoints_<TAG>/
            genentech_<TAG>_best.pt          # Best validation checkpoint
            genentech_<TAG>_best.best.json   # Selection metadata
            genentech_<TAG>_raw_final.pt     # Final epoch weights
            genentech_<TAG>_final.pt         # Designated pipeline checkpoint

        logs_<TAG>/
            smoke_test.log
            train.log
            train.direct.log
            evaluate.log
            inference.log
            compare.log

        results_<TAG>/
            metrics.json                     # Comprehensive test metrics
            per_class_metrics.csv            # Per-class precision, recall, F1, support
            confusion_matrix.csv             # Raw confusion matrix counts
            confusion_matrix.png             # Normalized heatmap plot

        predictions/
            genentech_predictions_<TAG>_all_chromosomes.bed.gz

        metadata_<TAG>/
            config_genentech.json            # Run configuration
            checkpoint_loading_report.json   # Pretrained weight transfer audit
            environment.json                 # PyTorch, CUDA, and hardware details
            training_summary.json            # Final training loss and history

        comparison_<TAG>/
            model_comparison.csv             # Side-by-side metric table
            per_class_comparison.csv         # Per-state delta table (Genentech - Custom)
            side_by_side_confusion.png       # Comparative confusion matrices
            comparison_report.txt            # Final human-readable benchmarking report
```

---

## 5. How to Run the Code

### Step 5.1: Run the Smoke Test (Verification)
You can run the smoke test on an interactive GPU session (`qrsh -l h_data=32G,gpu,cuda=1,arch=intel-gold*`):

```bash
# Activate environment
source ~/.bashrc
export PATH="${HOME}/.conda/envs/luke/bin:${PATH}"

# Run 12-check smoke test
python playground/smoke_test_genentech.py \
    --data_dir sample/binned_dataframe_IHECRE00000001/train_shards \
    --val_data_dir sample/binned_dataframe_IHECRE00000001/valid_shards \
    --device cuda
```

### Step 5.2: Run Stages Individually (Optional Manual Workflow)

**A. Fine-Tuning:**
```bash
python playground/finetune_genentech.py \
    --data_dir sample/binned_dataframe_IHECRE00000001/train_shards_stratified \
    --val_data_dir sample/binned_dataframe_IHECRE00000001/valid_shards \
    --raw_data_dir sample/binned_dataframe_IHECRE00000001/train_shards \
    --weight_source raw \
    --epochs 3 \
    --batch_size 1 \
    --gradient_accumulation_steps 10 \
    --lr 5e-5 \
    --mixed_precision bf16 \
    --shuffle_shards \
    --output_dir playground/genentech/checkpoints_IHECRE00000001/genentech_raw_final.pt \
    --best_model_path playground/genentech/checkpoints_IHECRE00000001/genentech_best.pt \
    --checkpoint_dir playground/genentech/checkpoints_IHECRE00000001 \
    --metadata_dir playground/genentech/metadata_IHECRE00000001
```

**B. Test Evaluation:**
```bash
python playground/evaluate_genentech.py \
    --model_path playground/genentech/checkpoints_IHECRE00000001/genentech_best.pt \
    --data_dir sample/binned_dataframe_IHECRE00000001/test_shards \
    --output_dir playground/genentech/results_IHECRE00000001 \
    --device cuda \
    --mixed_precision bf16
```

**C. Full-Genome Inference:**
```bash
python playground/genentech_inference.py \
    --model_path playground/genentech/checkpoints_IHECRE00000001/genentech_best.pt \
    --genome_dir sample/human_genome \
    --output_file playground/genentech/predictions/genentech_predictions_IHECRE00000001_all_chromosomes.bed.gz \
    --device cuda
```

**D. Head-to-Head Comparison:**
```bash
python playground/compare_models.py \
    --custom_results experiments \
    --genentech_results playground/genentech/results_IHECRE00000001 \
    --output_dir playground/genentech/comparison_IHECRE00000001
```

---

## 6. How to Submit the Job to Slurm

Submit the complete end-to-end pipeline directly via `sbatch`:

### Default Submission (Cell Tag `IHECRE00000001`, Stages 1 through 5):
```bash
sbatch run_pipeline_genentech.slurm
```

### Submit for a Specific Cell Type Tag:
```bash
sbatch run_pipeline_genentech.slurm --tag IHECRE00000010
```

### Run Smoke Test Only on Cluster:
```bash
sbatch run_pipeline_genentech.slurm --tag IHECRE00000001 --smoke-only
```

### Run a Single Stage (e.g., Smoke Test Stage 1):
```bash
sbatch run_pipeline_genentech.slurm --tag IHECRE00000001 --stage 1
```

### Resume from a Specific Stage (e.g., Evaluation & Inference after training):
```bash
# Resume from Stage 3b (Evaluation) onward on existing checkpoint:
sbatch run_pipeline_genentech.slurm --tag IHECRE00000001 --from-stage 3b
```

### Monitor Job Progress:
```bash
# Check queue status
squeue -u $USER

# Follow live joblog
tail -f joblog_genentech.<JOB_ID>.out
```

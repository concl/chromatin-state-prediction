# Controlled Head-to-Head Benchmark: UCLA Custom Enformer vs. Genentech Pretrained Enformer
## Predicting Genentech's Original 16-State Full-Stack Chromatin Annotations

---

## 1. Project Objective & Research Question

This experiment conducts a rigorous, scientifically controlled head-to-head comparison between:
1. **Genentech's Pretrained Enformer Model** (`Genentech/human-chromhmm-fullstack-model`): Genentech's official architecture trained to predict universal 16-state full-stack chromatin annotations.
2. **UCLA Custom Enformer Architecture**: Our existing custom Enformer architecture (adapted from 18 cell-specific states to Genentech's 16 full-stack chromatin states), trained on the exact same ground-truth task, using the exact same split partitions, class definitions, and held-out test intervals.

### Research Advisor Context & Central Research Question
In prior work, Genentech's architecture was adapted to predict our 18 cell-specific ChromHMM states. Based on feedback from our research advisor, we now invert the benchmark: **we train our custom Enformer architecture to predict the exact 16-state full-stack chromatin annotations that Genentech used to train its original model**.

**Central Question:**
> *Can our custom Enformer architecture learn to predict Genentech's original 16 full-stack chromatin states, and how does its performance compare with Genentech's own model when both are evaluated on exactly the same prediction task and held-out genomic intervals?*

This setup isolates the impact of **model architecture and training approach** by eliminating differences in label definitions or task definitions.

---

## 2. Experimental Parity Matrix

| Dimension | Genentech Published Baseline | UCLA Custom Enformer (16-State) | Parity Status |
| :--- | :--- | :--- | :--- |
| **Prediction Task** | 16 Full-Stack Chromatin States | 16 Full-Stack Chromatin States | **Identical** |
| **Class Ordering** | Alphabetical (0..15) | Alphabetical (0..15) | **Identical** |
| **Target Interval Span** | 1,024 bp genomic window | 1,024 bp central span (8 bins @ 128 bp) | **Identical** |
| **Ground-Truth Source** | `Genentech/human-chromhmm-fullstack-data` | `Genentech/human-chromhmm-fullstack-data` | **Identical** |
| **Train Split** | 2,230,362 intervals | 2,230,362 intervals | **Identical** |
| **Validation Split** | 163,688 intervals | 163,688 intervals | **Identical** |
| **Held-Out Test Split** | 185,550 intervals | 185,550 intervals | **Identical** |
| **Loss Function** | Class-Weighted Cross-Entropy | Class-Weighted Cross-Entropy | **Identical** |
| **Class-Weight Calculation** | Train partition only (`1 / (prop * 10)`) | Train partition only (`1 / (prop * 10)`) | **Identical** |
| **Evaluation Metrics** | Accuracy, Balanced Acc, Macro-F1, Weighted-F1 | Accuracy, Balanced Acc, Macro-F1, Weighted-F1 | **Identical** |
| **Input Sequence Context** | 1,024 bp (local context only) | 196,608 bp (±98,304 bp long-range context) | **Test Variable** (Architectural) |
| **Backbone Architecture** | 7 conv layers + 1 transformer layer | 7 conv layers + 11 transformer layers (`EleutherAI`) | **Test Variable** (Architectural) |
| **Pretrained Initialization** | Genentech `model.ckpt` weights | `EleutherAI/enformer-official-rough` backbone | **Test Variable** (Methodological) |
| **Classification Head** | 1x1 ConvHead (`Conv1d(3072, 16, 1)` + avg pool) | Linear Head (`Linear(3072, 16)`) on central 8 bins | **Adapted to Parity** |

---

## 3. The 16 Target Chromatin States

The 16 chromatin states are derived from the ChromHMM universal full-stack annotation of the human genome (Vu & Ernst, *Genome Biology* 2022; hg38 assembly). The states and their official model index assignments (strictly alphabetical) are:

| Index | State Name | Biological Category / Functional Description |
| :---: | :--- | :--- |
| **0** | `Acet` | Acetylation-associated marks / open regulatory chromatin |
| **1** | `BivProm` | Bivalent / poised promoters (H3K4me3 + H3K27me3) |
| **2** | `DNase` | DNase I hypersensitive sites (accessible chromatin) |
| **3** | `EnhA` | Active enhancers (strong enhancer chromatin marks) |
| **4** | `EnhWk` | Weak / primed enhancers |
| **5** | `GapArtf` | Assembly gaps and artifact-prone genomic regions |
| **6** | `HET` | Heterochromatin / repetitive elements |
| **7** | `PromF` | Flanking promoter regions |
| **8** | `Quies` | Quiescent / unannotated inactive background |
| **9** | `ReprPC` | Polycomb-repressed chromatin (H3K27me3) |
| **10** | `TSS` | Active transcription start sites |
| **11** | `Tx` | Strong active transcription elongation |
| **12** | `TxEnh` | Transcribed enhancer regions |
| **13** | `TxEx` | Transcribed exons |
| **14** | `TxWk` | Weak transcription elongation |
| **15** | `znf` | Zinc-finger gene clusters (H3K9me3-associated) |

The complete bidirectional mapping is defined in `config/state_mapping.json`.

---

## 4. Sequence and Output Bin Coordinate Alignment

- **Genomic Input Window:** 196,608 bp DNA sequence centered on the 1,024 bp target interval.
- **Enformer Spatial Reduction:** 7 convolutional downsampling blocks reduce 196,608 bp by 128x to 1,536 raw bins (128 bp/bin).
- **Trunk Cropping:** 320 bins (40,960 bp) cropped from each flank $\rightarrow$ **896 central prediction bins** (114,688 bp total span).
- **Central Interval Alignment:**
  - The 1,024 bp target interval spans exactly $1024 / 128 = 8$ bins.
  - The center of the 896 bins is bin 448 (0-indexed).
  - The 8 central bins corresponding to $[center - 512, center + 512]$ are **bins 444 through 451** (slice `444:452`).
  - Average-pooling logits over bins `444:452` yields a 16-class logit vector directly comparable to Genentech's average-pooled output.

---

## 5. Experiment Directory Structure

```text
custom_enformer_genentech_16state/
├── README.md                           # Comprehensive documentation (this file)
├── config/
│   ├── config.json                     # Hyperparameters, data paths, model params
│   └── state_mapping.json              # Bidirectional 16-state index mapping
├── src/
│   ├── __init__.py                     # Package marker
│   ├── model.py                        # CustomEnformer16State & Genentech16StateModel
│   ├── dataset.py                      # Interval16StateDataset & class-weight calculator
│   ├── preprocessing.py                # Dataset extraction and train/val/test splitting
│   ├── train.py                        # Accelerator-backed training loop with validation
│   ├── evaluate.py                     # Standardized evaluation script for both models
│   ├── compare.py                      # Head-to-head comparison table and report generator
│   └── inference.py                    # Sliding-window genome-wide inference (BED.GZ)
├── scripts/
│   ├── prepare_dataset.sh              # Shell wrapper to generate split parquets
│   ├── smoke_test.py                   # 12-step mandatory validation harness
│   └── run_training.slurm              # Dedicated multi-stage Slurm submission script
├── data/
│   ├── metadata/                       # Dataset integrity reports and schemas
│   └── split_information/              # train/val/test parquet files
├── checkpoints/
│   ├── best.ckpt                       # Best validation balanced accuracy weights
│   ├── best.best.json                  # Best epoch selection metadata
│   └── last.ckpt                       # Final epoch weights
├── logs/
│   ├── smoke_test.log                  # Smoke test run log
│   ├── training.log                    # Model training progress log
│   ├── evaluation.log                  # Test evaluation log
│   └── inference.log                   # Genome-wide inference log
├── results/
│   ├── dataset_report.json             # Full dataset statistics & class distributions
│   ├── smoke_test_report.json          # 12-step verification results
│   ├── custom_enformer_16state_metrics.json
│   ├── genentech_enformer_16state_metrics.json
│   ├── custom_enformer_16state_per_class_metrics.csv
│   ├── genentech_enformer_16state_per_class_metrics.csv
│   ├── custom_enformer_16state_confusion_matrix.csv
│   └── genentech_enformer_16state_confusion_matrix.csv
├── predictions/
│   └── custom_enformer_16state_predictions.bed.gz
└── comparison/
    ├── overall_comparison.csv          # Side-by-side metric table with deltas
    ├── per_class_comparison.csv        # Per-state delta table (Custom vs Genentech)
    └── comparison_report.txt           # Final scientific benchmark synthesis report
```

---

## 6. How to Run the Experiment on UCLA Hoffman2

### Step 1: Run the 12-Step Smoke Test
Before launching full training, verify environment, model shapes, coordinate alignment, checkpoint round-tripping, and metrics:

```bash
# On an interactive GPU session or via sbatch:
sbatch custom_enformer_genentech_16state/scripts/run_training.slurm --smoke-only
```

Or interactively:
```bash
ENV_PREFIX="${HOME}/.conda/envs/luke"
export CONDA_PREFIX="$ENV_PREFIX"
export CONDA_DEFAULT_ENV="luke"
export PATH="$ENV_PREFIX/bin:$PATH"

python custom_enformer_genentech_16state/scripts/smoke_test.py
```

### Step 2: Prepare the Dataset Splits
Extract the 2.58M capped intervals from Genentech's `data.csv` into leak-proof parquet splits:
```bash
bash custom_enformer_genentech_16state/scripts/prepare_dataset.sh
```

### Step 3: Run Full End-to-End Pipeline via Slurm
The dedicated Slurm runner runs Stages 1 through 6 sequentially:
```bash
sbatch custom_enformer_genentech_16state/scripts/run_training.slurm
```

### Resuming or Running Specific Stages
- **Resume from Training (Stage 3):**
  ```bash
  sbatch custom_enformer_genentech_16state/scripts/run_training.slurm --from-stage 3
  ```
- **Run Evaluation Only (Stage 4):**
  ```bash
  sbatch custom_enformer_genentech_16state/scripts/run_training.slurm --only-stage 4
  ```
- **Run Head-to-Head Comparison Only (Stage 5):**
  ```bash
  sbatch custom_enformer_genentech_16state/scripts/run_training.slurm --only-stage 5
  ```

---

## 7. Strict Codebase Isolation Assurance

This experiment strictly obeys the isolation requirement:
- **Zero changes** to existing custom Enformer training scripts (`playground/finetune_enformer.py`, etc.).
- **Zero changes** to existing 18-state parquet shards (`sample/binned_dataframe_*`).
- **Zero changes** to existing checkpoints or experiment outputs.
- All new code, configuration, parquets, models, logs, predictions, and reports reside exclusively inside `custom_enformer_genentech_16state/`.

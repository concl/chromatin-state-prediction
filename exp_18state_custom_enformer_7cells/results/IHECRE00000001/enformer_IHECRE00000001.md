# Enformer Fine-Tune Run: IHECRE00000001

_Run timestamp: 20260902_180904_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000001.4_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001
  train_shards/  valid_shards/  test_shards/
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000001.4_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001/train_shards --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001/valid_shards --batch_size 1 --epochs 1 --lr 5e-5 --mixed_precision bf16 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000001_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000001
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000001/enformer_IHECRE00000001.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000001/enformer_IHECRE00000001.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000001_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
N/A
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.0030
Balanced Accuracy:    0.0556

Per-class breakdown (sorted by accuracy):
          1_TssA: 1.0000  (n=5,128)
       2_TssFlnk: 0.0000  (n=11,821)
      3_TssFlnkU: 0.0000  (n=201)
      4_TssFlnkD: 0.0000  (n=2,756)
            5_Tx: 0.0000  (n=105,831)
          6_TxWk: 0.0000  (n=197,663)
         7_EnhG1: 0.0000  (n=7,620)
         8_EnhG2: 0.0000  (n=171)
         9_EnhA1: 0.0000  (n=1,518)
        10_EnhA2: 0.0000  (n=1,310)
        11_EnhWk: 0.0000  (n=53,298)
     12_ZNF/Rpts: 0.0000  (n=52,547)
          13_Het: 0.0000  (n=115,116)
       14_TssBiv: 0.0000  (n=651)
       15_EnhBiv: 0.0000  (n=645)
       16_ReprPC: 0.0000  (n=45,520)
     17_ReprPCWk: 0.0000  (n=473,597)
        18_Quies: 0.0000  (n=660,159)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000001_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000001_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000001 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000001/enformer_IHECRE00000001.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000001_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the final post-training save (all 1 epoch(s) complete).
- /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/evaluate_20260902_180904.log:/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/shard_20260902_180904.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/train_20260902_180904.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/evaluate_20260902_180904.log`

# Enformer Fine-Tune Run: IHECRE00000001

_Run timestamp: 20260907_081627_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000001.4_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001
  train_shards/  valid_shards/  test_shards/
  train_shards_stratified/   <- Stage 2 trained on this
```

## 2b. Training-sample stratification (train split only)

Mode: `stratified` — budget 10000 windows, 
rarity quantile 0.25, coverage floor 0.95, seed 42.
Valid/test shards were **not** resampled.

```
STRATIFICATION AUDIT
==============================================================================
Windows before : 34,012
Windows after  : 10,000  (29.4% of train)
Rare classes   : 3_TssFlnkU, 8_EnhG2, 14_TssBiv, 15_EnhBiv
Rarity rule    : window_frac, bottom quantile 0.25
Coverage floor : 0.95
Budget         : 10,000 windows (binding constraint: target_window_budget)
Seed           : 42

         class  win before  win after  coverage  bin% before  bin% after
------------------------------------------------------------------------
        1_TssA       8,452      3,289    0.389        0.2738%     0.4119%
     2_TssFlnk      11,917      4,622    0.388        0.5655%     0.8387%
    3_TssFlnkU       1,453      1,395    0.960 *      0.0139%     0.0465%
    4_TssFlnkD       8,493      3,478    0.410        0.1657%     0.2884%
          5_Tx      11,991      4,159    0.347        6.4585%     7.7256%
        6_TxWk      22,047      7,011    0.318       13.4563%    13.4573%
       7_EnhG1       7,965      3,056    0.384        0.6752%     1.1664%
       8_EnhG2         666        638    0.958 *      0.0155%     0.0523%
       9_EnhA1       4,550      1,943    0.427        0.1212%     0.2055%
      10_EnhA2       5,129      1,951    0.380        0.0909%     0.1413%
      11_EnhWk      26,911      8,358    0.311        4.1989%     4.8600%
   12_ZNF/Rpts      14,866      4,070    0.274        1.2067%     0.9998%
        13_Het      15,444      3,923    0.254        2.8355%     2.2562%
     14_TssBiv       1,717      1,648    0.960 *      0.0309%     0.1043%
     15_EnhBiv       1,688      1,621    0.960 *      0.0205%     0.0690%
     16_ReprPC      13,857      5,051    0.365        2.0973%     3.3503%
   17_ReprPCWk      21,734      7,133    0.328       23.0671%    27.3106%
      18_Quies      29,877      8,409    0.281       44.7068%    36.7157%
------------------------------------------------------------------------
  * = rare class (coverage floor applies)
==============================================================================

Writing stratified shards to /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001/train_shards_stratified ...
  wrote train_chr1.parquet: 1,268 windows
  wrote train_chr10.parquet: 540 windows
  wrote train_chr11.parquet: 458 windows
  wrote train_chr12.parquet: 531 windows
  wrote train_chr13.parquet: 272 windows
  wrote train_chr15.parquet: 331 windows
  wrote train_chr16.parquet: 359 windows
  wrote train_chr17.parquet: 413 windows
  wrote train_chr18.parquet: 243 windows
  wrote train_chr19.parquet: 140 windows
  wrote train_chr2.parquet: 738 windows
  wrote train_chr20.parquet: 105 windows
  wrote train_chr21.parquet: 132 windows
  wrote train_chr22.parquet: 160 windows
  wrote train_chr3.parquet: 663 windows
  wrote train_chr4.parquet: 657 windows
  wrote train_chr5.parquet: 769 windows
  wrote train_chr6.parquet: 584 windows
  wrote train_chr7.parquet: 536 windows
  wrote train_chr8.parquet: 615 windows
  wrote train_chr9.parquet: 486 windows

Audit written to /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001/train_shards_stratified/stratification_audit.json
Verified: 10,000 rows written across 21 shard(s), matching the audit.
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000001.4_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001/train_shards_stratified --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001/valid_shards --batch_size 1 --epochs 3 --lr 5e-5 --seed 42 --select_by balanced_acc --best_model_path /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000001_raw_final_best.pt --weight_source raw --raw_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001/train_shards --val_max_windows 0 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000001_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000001 --mixed_precision bf16 --shuffle_shards
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000001/enformer_IHECRE00000001.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000001/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000001/enformer_IHECRE00000001.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000001_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
N/A
```

Per-epoch checkpoint selection (`--select_by balanced_acc`):
```
N/A
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.4498
Balanced Accuracy:    0.4832

Per-class breakdown (sorted by accuracy):
            5_Tx: 0.7784  (n=105,831)
          1_TssA: 0.7003  (n=5,128)
       14_TssBiv: 0.6743  (n=651)
         9_EnhA1: 0.6383  (n=1,518)
         8_EnhG2: 0.6316  (n=171)
        18_Quies: 0.5355  (n=660,159)
         7_EnhG1: 0.5255  (n=7,620)
       16_ReprPC: 0.4998  (n=45,520)
        11_EnhWk: 0.4850  (n=53,298)
      4_TssFlnkD: 0.4590  (n=2,756)
       15_EnhBiv: 0.4450  (n=645)
          6_TxWk: 0.4313  (n=197,663)
      3_TssFlnkU: 0.4030  (n=201)
       2_TssFlnk: 0.3736  (n=11,821)
          13_Het: 0.3317  (n=115,116)
     17_ReprPCWk: 0.3060  (n=473,597)
        10_EnhA2: 0.2450  (n=1,310)
     12_ZNF/Rpts: 0.2344  (n=52,547)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000001_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000001_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000001 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000001/enformer_IHECRE00000001.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000001_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the validation-selected best checkpoint by balanced_acc (epoch 2, balanced_acc=0.4522), out of 3 epoch(s).
- /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/train_20260907_081627.log:/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/evaluate_20260907_081627.log:/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Training mode: `stratified`; epochs 3; seed 42; weight source `raw`; selection metric `balanced_acc`.
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/shard_20260907_081627.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/stratify_20260907_081627.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/train_20260907_081627.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000001/evaluate_20260907_081627.log`


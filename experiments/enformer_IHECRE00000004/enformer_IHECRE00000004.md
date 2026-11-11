# Enformer Fine-Tune Run: IHECRE00000004

_Run timestamp: 20260904_181110_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000004.3_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004
  train_shards/  valid_shards/  test_shards/
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000004.3_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004/train_shards --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004/valid_shards --batch_size 1 --epochs 1 --lr 5e-5 --mixed_precision bf16 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000004_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000004 --max_steps_per_epoch 3000 --shuffle_shards
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000004/enformer_IHECRE00000004.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000004/enformer_IHECRE00000004.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000004_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
--- Epoch 1 Validation Loss: 1.2448 ---
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.6416
Balanced Accuracy:    0.4118

Per-class breakdown (sorted by accuracy):
        18_Quies: 0.7448  (n=1,132,553)
     12_ZNF/Rpts: 0.7207  (n=23,740)
            5_Tx: 0.6212  (n=35,055)
       2_TssFlnk: 0.5996  (n=6,799)
       14_TssBiv: 0.5773  (n=7,740)
       16_ReprPC: 0.5542  (n=26,450)
        10_EnhA2: 0.5394  (n=2,182)
          6_TxWk: 0.4510  (n=162,368)
          1_TssA: 0.4206  (n=6,129)
          13_Het: 0.4106  (n=153,337)
     17_ReprPCWk: 0.4070  (n=138,748)
        11_EnhWk: 0.3686  (n=23,854)
       15_EnhBiv: 0.2102  (n=1,927)
         8_EnhG2: 0.1828  (n=651)
      4_TssFlnkD: 0.1809  (n=4,130)
         7_EnhG1: 0.1789  (n=3,700)
         9_EnhA1: 0.1420  (n=3,472)
      3_TssFlnkU: 0.1023  (n=2,717)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000004_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000004_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000004 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000004/enformer_IHECRE00000004.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000004_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the final post-training save (all 1 epoch(s) complete).
- /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/train_20260904_181110.log:/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/evaluate_20260904_181110.log:/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/shard_20260904_181110.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/train_20260904_181110.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/evaluate_20260904_181110.log`

# Enformer Fine-Tune Run: IHECRE00000004

_Run timestamp: 20260907_101405_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000004.3_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004
  train_shards/  valid_shards/  test_shards/
  train_shards_stratified/   <- Stage 2 trained on this
```

## 2b. Training-sample stratification (train split only)

Mode: `stratified` — budget 200 windows, 
rarity quantile 0.25, coverage floor 0.95, seed 42.
Valid/test shards were **not** resampled.

```
STRATIFICATION AUDIT
==============================================================================
Windows before : 34,012
Windows after  : 8,483  (24.9% of train)
Rare classes   : 7_EnhG1, 8_EnhG2, 9_EnhA1, 15_EnhBiv
Rarity rule    : window_frac, bottom quantile 0.25
Coverage floor : 0.95
Budget         : 200 windows (binding constraint: rare_coverage_floor)
Seed           : 42

         class  win before  win after  coverage  bin% before  bin% after
------------------------------------------------------------------------
        1_TssA       7,735      4,510    0.583        0.3008%     0.8384%
     2_TssFlnk      10,104      5,103    0.505        0.3017%     0.6702%
    3_TssFlnkU       5,437      3,810    0.701        0.1341%     0.4728%
    4_TssFlnkD       8,084      4,797    0.593        0.2148%     0.6657%
          5_Tx       6,907      4,015    0.581        1.7644%     4.9634%
        6_TxWk      12,736      6,276    0.493        9.5762%    19.5393%
       7_EnhG1       2,801      2,661    0.950 *      0.1923%     0.7684%
       8_EnhG2         675        674    0.999 *      0.0283%     0.1134%
       9_EnhA1       4,347      4,130    0.950 *      0.1805%     0.7200%
      10_EnhA2       5,032      3,271    0.650        0.1195%     0.3653%
      11_EnhWk      12,652      6,372    0.504        1.3429%     4.1193%
   12_ZNF/Rpts       6,831      1,721    0.252        0.2769%     0.3092%
        13_Het      18,852      2,811    0.149        6.5368%     1.4445%
     14_TssBiv       7,406      4,732    0.639        0.3761%     1.1374%
     15_EnhBiv       5,000      4,750    0.950 *      0.0996%     0.3961%
     16_ReprPC       9,808      5,184    0.529        1.4006%     3.9578%
   17_ReprPCWk      13,457      5,869    0.436        7.5670%    15.0294%
      18_Quies      33,207      7,887    0.238       69.5876%    44.4893%
------------------------------------------------------------------------
  * = rare class (coverage floor applies)
==============================================================================

Writing stratified shards to /u/scratch/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004/train_shards_stratified ...
  wrote train_chr1.parquet: 1,028 windows
  wrote train_chr10.parquet: 481 windows
  wrote train_chr11.parquet: 454 windows
  wrote train_chr12.parquet: 494 windows
  wrote train_chr13.parquet: 191 windows
  wrote train_chr15.parquet: 363 windows
  wrote train_chr16.parquet: 390 windows
  wrote train_chr17.parquet: 542 windows
  wrote train_chr18.parquet: 172 windows
  wrote train_chr19.parquet: 243 windows
  wrote train_chr2.parquet: 567 windows
  wrote train_chr20.parquet: 87 windows
  wrote train_chr21.parquet: 102 windows
  wrote train_chr22.parquet: 218 windows
  wrote train_chr3.parquet: 497 windows
  wrote train_chr4.parquet: 374 windows
  wrote train_chr5.parquet: 486 windows
  wrote train_chr6.parquet: 519 windows
  wrote train_chr7.parquet: 442 windows
  wrote train_chr8.parquet: 391 windows
  wrote train_chr9.parquet: 442 windows

Audit written to /u/scratch/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004/train_shards_stratified/stratification_audit.json
Verified: 8,483 rows written across 21 shard(s), matching the audit.
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000004.3_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004/train_shards_stratified --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004/valid_shards --batch_size 1 --epochs 2 --lr 5e-5 --seed 42 --select_by balanced_acc --best_model_path /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000004_raw_final_best.pt --weight_source raw --raw_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004/train_shards --val_max_windows 0 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000004_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000004 --log_file /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/train_20260907_101405.direct.log --mixed_precision bf16 --shuffle_shards
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000004/enformer_IHECRE00000004.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000004/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000004/enformer_IHECRE00000004.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000004_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
--- Epoch 1 Validation Loss: 1.6425 ---
--- Epoch 2 Validation Loss: 1.6523 ---
```

Per-epoch checkpoint selection (`--select_by balanced_acc`):
```
--- Epoch 1 balanced_acc: 0.4343 (new best) ---
--- Epoch 2 balanced_acc: 0.4420 (new best) ---
Best epoch by balanced_acc: epoch 2 (0.4420)
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.2667
Balanced Accuracy:    0.4524

Per-class breakdown (sorted by accuracy):
     12_ZNF/Rpts: 0.7332  (n=23,740)
            5_Tx: 0.7216  (n=35,055)
     17_ReprPCWk: 0.7058  (n=138,748)
         7_EnhG1: 0.6127  (n=3,700)
          1_TssA: 0.5799  (n=6,129)
       14_TssBiv: 0.5518  (n=7,740)
       16_ReprPC: 0.5120  (n=26,450)
         9_EnhA1: 0.4945  (n=3,472)
       15_EnhBiv: 0.4769  (n=1,927)
          6_TxWk: 0.4134  (n=162,368)
         8_EnhG2: 0.4086  (n=651)
       2_TssFlnk: 0.3693  (n=6,799)
        11_EnhWk: 0.3514  (n=23,854)
        10_EnhA2: 0.3112  (n=2,182)
      3_TssFlnkU: 0.2823  (n=2,717)
      4_TssFlnkD: 0.2678  (n=4,130)
          13_Het: 0.1861  (n=153,337)
        18_Quies: 0.1648  (n=1,132,553)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000004_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000004_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000004 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000004/enformer_IHECRE00000004.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000004_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the validation-selected best checkpoint by balanced_acc (epoch 2, balanced_acc=0.4420), out of 2 epoch(s).
- WARNING: rare-class core is 8,483 windows, which exceeds --target_window_budget 200. Coverage floor 0.95 is being honoured over the budget; no common-only windows will be added. Lower --rarity_quantile, lower --rare_coverage_floor, or raise the budget to get a stratified (rather than rare-only) sample.
- /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Training mode: `stratified`; epochs 2; seed 42; weight source `raw`; selection metric `balanced_acc`.
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/shard_20260907_101405.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/stratify_20260907_101405.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/train_20260907_101405.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/train_20260907_101405.direct.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000004/evaluate_20260907_101405.log`


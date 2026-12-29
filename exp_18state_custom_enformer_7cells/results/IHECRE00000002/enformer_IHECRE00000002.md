# Enformer Fine-Tune Run: IHECRE00000002

_Run timestamp: 20260903_202814_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000002.3_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002
  train_shards/  valid_shards/  test_shards/
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000002.3_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/train_shards --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/valid_shards --batch_size 1 --epochs 1 --lr 5e-5 --mixed_precision bf16 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000002_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000002_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
--- Epoch 1 Validation Loss: 1.6766 ---
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.6457
Balanced Accuracy:    0.3979

Per-class breakdown (sorted by accuracy):
        18_Quies: 0.8327  (n=1,079,023)
            5_Tx: 0.7407  (n=85,601)
     12_ZNF/Rpts: 0.7394  (n=7,810)
          1_TssA: 0.6349  (n=12,236)
       14_TssBiv: 0.5710  (n=2,818)
       16_ReprPC: 0.4893  (n=11,698)
       2_TssFlnk: 0.4546  (n=3,104)
          6_TxWk: 0.4213  (n=169,152)
        10_EnhA2: 0.3786  (n=26,262)
        11_EnhWk: 0.3520  (n=10,125)
      3_TssFlnkU: 0.3143  (n=1,661)
         9_EnhA1: 0.2831  (n=12,961)
         7_EnhG1: 0.2559  (n=4,932)
     17_ReprPCWk: 0.2234  (n=189,331)
      4_TssFlnkD: 0.2045  (n=841)
         8_EnhG2: 0.1394  (n=1,894)
       15_EnhBiv: 0.0976  (n=830)
          13_Het: 0.0286  (n=115,273)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000002_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000002_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000002 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000002_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the final post-training save (all 1 epoch(s) complete).
- /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/train_20260903_202814.log:/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/evaluate_20260903_202814.log:/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/shard_20260903_202814.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/train_20260903_202814.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/evaluate_20260903_202814.log`

# Enformer Fine-Tune Run: IHECRE00000002

_Run timestamp: 20260906_120430_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000002.3_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002
  train_shards/  valid_shards/  test_shards/
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000002.3_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/train_shards --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/valid_shards --batch_size 1 --epochs 1 --lr 5e-5 --mixed_precision bf16 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000002_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002 --max_steps_per_epoch 3000 --shuffle_shards
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000002_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
--- Epoch 1 Validation Loss: 1.7043 ---
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.6539
Balanced Accuracy:    0.3952

Per-class breakdown (sorted by accuracy):
        18_Quies: 0.8681  (n=1,079,023)
     12_ZNF/Rpts: 0.7337  (n=7,810)
            5_Tx: 0.7208  (n=85,601)
          1_TssA: 0.6444  (n=12,236)
       14_TssBiv: 0.5635  (n=2,818)
       2_TssFlnk: 0.5168  (n=3,104)
       16_ReprPC: 0.4728  (n=11,698)
        10_EnhA2: 0.4528  (n=26,262)
        11_EnhWk: 0.3805  (n=10,125)
          6_TxWk: 0.3404  (n=169,152)
         9_EnhA1: 0.3004  (n=12,961)
      3_TssFlnkU: 0.2944  (n=1,661)
         7_EnhG1: 0.2830  (n=4,932)
     17_ReprPCWk: 0.1563  (n=189,331)
         8_EnhG2: 0.1309  (n=1,894)
      4_TssFlnkD: 0.1308  (n=841)
       15_EnhBiv: 0.0807  (n=830)
          13_Het: 0.0432  (n=115,273)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000002_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000002_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000002 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000002_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the final post-training save (all 1 epoch(s) complete).
- /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/train_20260906_120430.log:/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/evaluate_20260906_120430.log:/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/shard_20260906_120430.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/train_20260906_120430.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/evaluate_20260906_120430.log`

# Enformer Fine-Tune Run: IHECRE00000002

_Run timestamp: 20260908_204330_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000002.3_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002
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
Rare classes   : 4_TssFlnkD, 8_EnhG2, 12_ZNF/Rpts, 15_EnhBiv
Rarity rule    : window_frac, bottom quantile 0.25
Coverage floor : 0.95
Budget         : 10,000 windows (binding constraint: target_window_budget)
Seed           : 42

         class  win before  win after  coverage  bin% before  bin% after
------------------------------------------------------------------------
        1_TssA       9,716      5,374    0.553        0.5658%     1.2356%
     2_TssFlnk       8,561      4,595    0.537        0.1356%     0.2677%
    3_TssFlnkU       5,489      3,465    0.631        0.0864%     0.2243%
    4_TssFlnkD       4,067      3,886    0.955 *      0.0383%     0.1281%
          5_Tx       9,766      5,077    0.520        4.3839%     8.1645%
        6_TxWk      14,570      6,737    0.462        9.5308%    15.4806%
       7_EnhG1       4,123      2,790    0.677        0.2650%     0.7516%
       8_EnhG2       1,816      1,734    0.955 *      0.0901%     0.3054%
       9_EnhA1       9,756      4,836    0.496        0.7242%     1.4888%
      10_EnhA2      13,443      5,911    0.440        1.5093%     2.4904%
      11_EnhWk      13,806      6,447    0.467        0.6050%     1.2027%
   12_ZNF/Rpts       2,251      2,146    0.953 *      0.0623%     0.2108%
        13_Het      10,284      3,009    0.293        4.3154%     3.2616%
     14_TssBiv       4,484      2,598    0.579        0.1506%     0.3307%
     15_EnhBiv       2,151      2,053    0.954 *      0.0291%     0.0977%
     16_ReprPC       6,434      3,137    0.488        0.5944%     1.2274%
   17_ReprPCWk      10,595      4,255    0.402        5.7312%     7.8649%
      18_Quies      33,155      9,542    0.288       71.1825%    55.2671%
------------------------------------------------------------------------
  * = rare class (coverage floor applies)
==============================================================================

Writing stratified shards to /u/scratch/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/train_shards_stratified ...
  wrote train_chr1.parquet: 1,118 windows
  wrote train_chr10.parquet: 560 windows
  wrote train_chr11.parquet: 500 windows
  wrote train_chr12.parquet: 571 windows
  wrote train_chr13.parquet: 278 windows
  wrote train_chr15.parquet: 381 windows
  wrote train_chr16.parquet: 458 windows
  wrote train_chr17.parquet: 549 windows
  wrote train_chr18.parquet: 251 windows
  wrote train_chr19.parquet: 259 windows
  wrote train_chr2.parquet: 657 windows
  wrote train_chr20.parquet: 93 windows
  wrote train_chr21.parquet: 134 windows
  wrote train_chr22.parquet: 221 windows
  wrote train_chr3.parquet: 630 windows
  wrote train_chr4.parquet: 579 windows
  wrote train_chr5.parquet: 639 windows
  wrote train_chr6.parquet: 553 windows
  wrote train_chr7.parquet: 514 windows
  wrote train_chr8.parquet: 540 windows
  wrote train_chr9.parquet: 515 windows

Audit written to /u/scratch/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/train_shards_stratified/stratification_audit.json
Verified: 10,000 rows written across 21 shard(s), matching the audit.
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000002.3_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/train_shards_stratified --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/valid_shards --batch_size 1 --epochs 3 --lr 5e-5 --seed 42 --select_by balanced_acc --best_model_path /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000002_raw_final_best.pt --weight_source raw --raw_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/train_shards --val_max_windows 0 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000002_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002 --log_file /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/train_20260908_204330.direct.log --mixed_precision bf16 --shuffle_shards
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000002/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000002_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
--- Epoch 1 Validation Loss: 1.7696 ---
--- Epoch 2 Validation Loss: 1.7775 ---
--- Epoch 3 Validation Loss: 1.7644 ---
```

Per-epoch checkpoint selection (`--select_by balanced_acc`):
```
--- Epoch 1 balanced_acc: 0.3952 (new best) ---
--- Epoch 2 balanced_acc: 0.3804 (best remains epoch 1 at 0.3952) ---
--- Epoch 3 balanced_acc: 0.3853 (best remains epoch 1 at 0.3952) ---
Best epoch by balanced_acc: epoch 1 (0.3952)
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.5471
Balanced Accuracy:    0.4292

Per-class breakdown (sorted by accuracy):
     12_ZNF/Rpts: 0.8688  (n=7,810)
            5_Tx: 0.7452  (n=85,601)
        18_Quies: 0.6906  (n=1,079,023)
       14_TssBiv: 0.6675  (n=2,818)
          1_TssA: 0.5936  (n=12,236)
      4_TssFlnkD: 0.5351  (n=841)
         8_EnhG2: 0.4308  (n=1,894)
         7_EnhG1: 0.3903  (n=4,932)
       16_ReprPC: 0.3783  (n=11,698)
          6_TxWk: 0.3663  (n=169,152)
        11_EnhWk: 0.3631  (n=10,125)
         9_EnhA1: 0.3520  (n=12,961)
       2_TssFlnk: 0.3173  (n=3,104)
        10_EnhA2: 0.2996  (n=26,262)
      3_TssFlnkU: 0.2860  (n=1,661)
       15_EnhBiv: 0.1892  (n=830)
          13_Het: 0.1383  (n=115,273)
     17_ReprPCWk: 0.1132  (n=189,331)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000002_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000002_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000002 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000002_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the validation-selected best checkpoint by balanced_acc (epoch 1, balanced_acc=0.3952), out of 3 epoch(s).
- /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Training mode: `stratified`; epochs 3; seed 42; weight source `raw`; selection metric `balanced_acc`.
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/shard_20260908_204330.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/stratify_20260908_204330.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/train_20260908_204330.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/train_20260908_204330.direct.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000002/evaluate_20260908_204330.log`


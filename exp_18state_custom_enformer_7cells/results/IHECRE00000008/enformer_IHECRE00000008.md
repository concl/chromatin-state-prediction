# Enformer Fine-Tune Run: IHECRE00000008

_Run timestamp: 20260917_001152_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000008.3_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000008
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
        1_TssA       6,716      2,576    0.384        0.2174%     0.3309%
     2_TssFlnk      11,966      4,770    0.399        0.5771%     0.8211%
    3_TssFlnkU         676        647    0.957 *      0.0051%     0.0169%
    4_TssFlnkD       6,965      2,852    0.409        0.0831%     0.1359%
          5_Tx      10,458      3,730    0.357        5.0695%     6.1525%
        6_TxWk      16,626      5,662    0.341       11.1564%    11.5711%
       7_EnhG1       4,566      1,920    0.420        0.3056%     0.5825%
       8_EnhG2         395        380    0.962 *      0.0105%     0.0354%
       9_EnhA1       4,793      1,860    0.388        0.1632%     0.2490%
      10_EnhA2       5,410      2,005    0.371        0.1825%     0.2519%
      11_EnhWk      18,956      6,497    0.343        3.2966%     4.0126%
   12_ZNF/Rpts       7,330      2,281    0.311        0.2412%     0.2828%
        13_Het      16,485      4,186    0.254        3.0039%     2.2690%
     14_TssBiv       3,000      2,882    0.961 *      0.0573%     0.1933%
     15_EnhBiv       3,557      3,419    0.961 *      0.0806%     0.2726%
     16_ReprPC       7,402      4,555    0.615        0.7187%     1.8104%
   17_ReprPCWk      14,755      6,268    0.425        9.3698%    15.2294%
      18_Quies      32,776      9,496    0.290       65.4616%    55.7826%
------------------------------------------------------------------------
  * = rare class (coverage floor applies)
==============================================================================

Writing stratified shards to /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000008/train_shards_stratified ...
  wrote train_chr1.parquet: 1,044 windows
  wrote train_chr10.parquet: 583 windows
  wrote train_chr11.parquet: 481 windows
  wrote train_chr12.parquet: 534 windows
  wrote train_chr13.parquet: 293 windows
  wrote train_chr15.parquet: 366 windows
  wrote train_chr16.parquet: 359 windows
  wrote train_chr17.parquet: 454 windows
  wrote train_chr18.parquet: 236 windows
  wrote train_chr19.parquet: 191 windows
  wrote train_chr2.parquet: 707 windows
  wrote train_chr20.parquet: 107 windows
  wrote train_chr21.parquet: 135 windows
  wrote train_chr22.parquet: 176 windows
  wrote train_chr3.parquet: 703 windows
  wrote train_chr4.parquet: 700 windows
  wrote train_chr5.parquet: 692 windows
  wrote train_chr6.parquet: 603 windows
  wrote train_chr7.parquet: 565 windows
  wrote train_chr8.parquet: 584 windows
  wrote train_chr9.parquet: 487 windows

Audit written to /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000008/train_shards_stratified/stratification_audit.json
Verified: 10,000 rows written across 21 shard(s), matching the audit.
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000008.3_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000008 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000008/train_shards_stratified --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000008/valid_shards --batch_size 1 --epochs 3 --lr 5e-5 --seed 42 --select_by balanced_acc --best_model_path /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000008_raw_final_best.pt --weight_source raw --raw_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000008/train_shards --val_max_windows 0 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000008_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000008 --log_file /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000008/train_20260917_001152.direct.log --mixed_precision bf16 --shuffle_shards
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000008/enformer_IHECRE00000008.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000008/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000008/enformer_IHECRE00000008.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000008_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
--- Epoch 1 Validation Loss: 1.3825 ---
--- Epoch 2 Validation Loss: 1.4701 ---
--- Epoch 3 Validation Loss: 1.3208 ---
```

Per-epoch checkpoint selection (`--select_by balanced_acc`):
```
--- Epoch 1 balanced_acc: 0.3968 (new best) ---
--- Epoch 2 balanced_acc: 0.4418 (new best) ---
--- Epoch 3 balanced_acc: 0.4311 (best remains epoch 2 at 0.4418) ---
Best epoch by balanced_acc: epoch 2 (0.4418)
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.4796
Balanced Accuracy:    0.4602

Per-class breakdown (sorted by accuracy):
     12_ZNF/Rpts: 0.7880  (n=12,239)
            5_Tx: 0.7297  (n=92,805)
       14_TssBiv: 0.6464  (n=905)
     17_ReprPCWk: 0.5995  (n=136,574)
       2_TssFlnk: 0.5572  (n=12,640)
       15_EnhBiv: 0.4978  (n=1,388)
       16_ReprPC: 0.4888  (n=11,836)
        18_Quies: 0.4725  (n=1,117,801)
        11_EnhWk: 0.4491  (n=50,959)
          1_TssA: 0.4385  (n=3,790)
      4_TssFlnkD: 0.4320  (n=1,470)
          6_TxWk: 0.3779  (n=182,534)
          13_Het: 0.3359  (n=99,564)
         9_EnhA1: 0.3163  (n=2,482)
         8_EnhG2: 0.3161  (n=174)
         7_EnhG1: 0.2869  (n=4,994)
        10_EnhA2: 0.2789  (n=3,320)
      3_TssFlnkU: 0.2727  (n=77)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000008_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000008_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000008 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000008/enformer_IHECRE00000008.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000008_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the validation-selected best checkpoint by balanced_acc (epoch 2, balanced_acc=0.4418), out of 3 epoch(s).
- /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Training mode: `stratified`; epochs 3; seed 42; weight source `raw`; selection metric `balanced_acc`.
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000008/shard_20260917_001152.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000008/stratify_20260917_001152.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000008/train_20260917_001152.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000008/train_20260917_001152.direct.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000008/evaluate_20260917_001152.log`


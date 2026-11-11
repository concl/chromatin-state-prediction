# Enformer Fine-Tune Run: IHECRE00000009

_Run timestamp: 20261011_055843_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000009.3_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000009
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
Rare classes   : 3_TssFlnkU, 7_EnhG1, 8_EnhG2, 14_TssBiv
Rarity rule    : window_frac, bottom quantile 0.25
Coverage floor : 0.95
Budget         : 10,000 windows (binding constraint: target_window_budget)
Seed           : 42

         class  win before  win after  coverage  bin% before  bin% after
------------------------------------------------------------------------
        1_TssA       7,429      3,734    0.503        0.2273%     0.4563%
     2_TssFlnk      12,688      5,532    0.436        0.5596%     1.0009%
    3_TssFlnkU       2,118      2,025    0.956 *      0.0209%     0.0700%
    4_TssFlnkD       8,881      4,289    0.483        0.1796%     0.3868%
          5_Tx       7,146      3,425    0.479        0.9795%     1.8063%
        6_TxWk      13,901      5,562    0.400       12.1042%    17.2590%
       7_EnhG1       1,760      1,696    0.964 *      0.0594%     0.2015%
       8_EnhG2          74         74    1.000 *      0.0014%     0.0049%
       9_EnhA1       2,420      1,559    0.644        0.0653%     0.1605%
      10_EnhA2       3,271      1,495    0.457        0.0423%     0.0748%
      11_EnhWk      15,219      6,046    0.397        2.1645%     4.0804%
   12_ZNF/Rpts       4,155      1,266    0.305        0.1094%     0.1329%
        13_Het      12,998      3,271    0.252        1.5479%     1.3152%
     14_TssBiv       1,641      1,572    0.958 *      0.0283%     0.0955%
     15_EnhBiv       2,125      1,376    0.648        0.0527%     0.1363%
     16_ReprPC       3,302      1,670    0.506        0.1639%     0.3423%
   17_ReprPCWk      12,335      4,082    0.331        4.5314%     5.5613%
      18_Quies      33,590      9,782    0.291       77.1623%    66.9153%
------------------------------------------------------------------------
  * = rare class (coverage floor applies)
==============================================================================

Writing stratified shards to /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000009/train_shards_stratified ...
  wrote train_chr1.parquet: 1,063 windows
  wrote train_chr10.parquet: 538 windows
  wrote train_chr11.parquet: 492 windows
  wrote train_chr12.parquet: 567 windows
  wrote train_chr13.parquet: 302 windows
  wrote train_chr15.parquet: 341 windows
  wrote train_chr16.parquet: 400 windows
  wrote train_chr17.parquet: 462 windows
  wrote train_chr18.parquet: 246 windows
  wrote train_chr19.parquet: 200 windows
  wrote train_chr2.parquet: 721 windows
  wrote train_chr20.parquet: 89 windows
  wrote train_chr21.parquet: 145 windows
  wrote train_chr22.parquet: 187 windows
  wrote train_chr3.parquet: 702 windows
  wrote train_chr4.parquet: 691 windows
  wrote train_chr5.parquet: 663 windows
  wrote train_chr6.parquet: 614 windows
  wrote train_chr7.parquet: 540 windows
  wrote train_chr8.parquet: 537 windows
  wrote train_chr9.parquet: 500 windows

Audit written to /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000009/train_shards_stratified/stratification_audit.json
Verified: 10,000 rows written across 21 shard(s), matching the audit.
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000009.3_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000009 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000009/train_shards_stratified --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000009/valid_shards --batch_size 1 --epochs 3 --lr 5e-5 --seed 42 --select_by balanced_acc --best_model_path /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000009_raw_final_best.pt --weight_source raw --raw_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000009/train_shards --val_max_windows 0 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000009_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000009 --log_file /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000009/train_20261011_055843.direct.log --mixed_precision bf16 --shuffle_shards
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000009/enformer_IHECRE00000009.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000009/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000009/enformer_IHECRE00000009.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000009_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
--- Epoch 1 Validation Loss: 1.3450 ---
--- Epoch 2 Validation Loss: 1.4033 ---
--- Epoch 3 Validation Loss: 1.4286 ---
```

Per-epoch checkpoint selection (`--select_by balanced_acc`):
```
--- Epoch 1 balanced_acc: 0.3955 (new best) ---
--- Epoch 2 balanced_acc: 0.4243 (new best) ---
--- Epoch 3 balanced_acc: 0.4106 (best remains epoch 2 at 0.4243) ---
Best epoch by balanced_acc: epoch 2 (0.4243)
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.6013
Balanced Accuracy:    0.4245

Per-class breakdown (sorted by accuracy):
     12_ZNF/Rpts: 0.6821  (n=11,193)
            5_Tx: 0.6510  (n=21,035)
        18_Quies: 0.6470  (n=1,296,651)
          1_TssA: 0.5653  (n=4,431)
       14_TssBiv: 0.5411  (n=475)
       16_ReprPC: 0.5226  (n=2,593)
        11_EnhWk: 0.4947  (n=38,508)
     17_ReprPCWk: 0.4736  (n=74,706)
         7_EnhG1: 0.4695  (n=1,016)
       2_TssFlnk: 0.4643  (n=12,372)
          13_Het: 0.4422  (n=52,117)
          6_TxWk: 0.4397  (n=213,154)
      3_TssFlnkU: 0.3584  (n=505)
       15_EnhBiv: 0.2890  (n=879)
      4_TssFlnkD: 0.2661  (n=3,781)
        10_EnhA2: 0.1708  (n=761)
         9_EnhA1: 0.1637  (n=1,332)
         8_EnhG2: 0.0000  (n=43)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000009_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000009_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000009 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000009/enformer_IHECRE00000009.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000009_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the validation-selected best checkpoint by balanced_acc (epoch 2, balanced_acc=0.4243), out of 3 epoch(s).
- /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Training mode: `stratified`; epochs 3; seed 42; weight source `raw`; selection metric `balanced_acc`.
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000009/shard_20261011_055843.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000009/stratify_20261011_055843.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000009/train_20261011_055843.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000009/train_20261011_055843.direct.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000009/evaluate_20261011_055843.log`


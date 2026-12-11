# Enformer Fine-Tune Run: IHECRE00000010

_Run timestamp: 20261102_214208_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000010.3_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000010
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
Rare classes   : 4_TssFlnkD, 8_EnhG2, 12_ZNF/Rpts, 14_TssBiv
Rarity rule    : window_frac, bottom quantile 0.25
Coverage floor : 0.95
Budget         : 10,000 windows (binding constraint: target_window_budget)
Seed           : 42

         class  win before  win after  coverage  bin% before  bin% after
------------------------------------------------------------------------
        1_TssA       9,967      4,165    0.418        0.5747%     0.9617%
     2_TssFlnk       5,548      2,458    0.443        0.0604%     0.1021%
    3_TssFlnkU       3,863      1,881    0.487        0.0381%     0.0727%
    4_TssFlnkD       1,255      1,201    0.957 *      0.0079%     0.0264%
          5_Tx       9,245      3,695    0.400        3.4302%     4.4674%
        6_TxWk      12,920      4,935    0.382        8.4904%    10.2815%
       7_EnhG1       5,065      2,375    0.469        0.6576%     1.3392%
       8_EnhG2       1,135      1,085    0.956 *      0.0505%     0.1714%
       9_EnhA1       7,414      3,155    0.426        0.4905%     0.8941%
      10_EnhA2      13,543      5,086    0.376        2.0723%     3.1874%
      11_EnhWk      10,125      3,876    0.383        0.2675%     0.3713%
   12_ZNF/Rpts       2,598      2,487    0.957 *      0.0554%     0.1873%
        13_Het      11,101      3,568    0.321        2.8733%     2.8332%
     14_TssBiv       1,753      1,679    0.958 *      0.0279%     0.0942%
     15_EnhBiv       2,938      1,738    0.592        0.0493%     0.1196%
     16_ReprPC       8,353      3,500    0.419        0.8230%     1.3517%
   17_ReprPCWk      16,148      5,614    0.348       12.7802%    15.1723%
      18_Quies      33,255      9,686    0.291       67.2505%    58.3667%
------------------------------------------------------------------------
  * = rare class (coverage floor applies)
==============================================================================

Writing stratified shards to /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000010/train_shards_stratified ...
  wrote train_chr1.parquet: 1,066 windows
  wrote train_chr10.parquet: 546 windows
  wrote train_chr11.parquet: 474 windows
  wrote train_chr12.parquet: 545 windows
  wrote train_chr13.parquet: 315 windows
  wrote train_chr15.parquet: 335 windows
  wrote train_chr16.parquet: 377 windows
  wrote train_chr17.parquet: 424 windows
  wrote train_chr18.parquet: 259 windows
  wrote train_chr19.parquet: 198 windows
  wrote train_chr2.parquet: 704 windows
  wrote train_chr20.parquet: 116 windows
  wrote train_chr21.parquet: 147 windows
  wrote train_chr22.parquet: 168 windows
  wrote train_chr3.parquet: 697 windows
  wrote train_chr4.parquet: 705 windows
  wrote train_chr5.parquet: 673 windows
  wrote train_chr6.parquet: 610 windows
  wrote train_chr7.parquet: 579 windows
  wrote train_chr8.parquet: 555 windows
  wrote train_chr9.parquet: 507 windows

Audit written to /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000010/train_shards_stratified/stratification_audit.json
Verified: 10,000 rows written across 21 shard(s), matching the audit.
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000010.3_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000010 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000010/train_shards_stratified --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000010/valid_shards --batch_size 1 --epochs 3 --lr 5e-5 --seed 42 --select_by balanced_acc --best_model_path /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000010_raw_final_best.pt --weight_source raw --raw_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000010/train_shards --val_max_windows 0 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000010_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000010 --log_file /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000010/train_20261102_214208.direct.log --mixed_precision bf16 --shuffle_shards
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000010/enformer_IHECRE00000010.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000010/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000010/enformer_IHECRE00000010.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000010_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
--- Epoch 1 Validation Loss: 1.4610 ---
--- Epoch 2 Validation Loss: 1.5279 ---
--- Epoch 3 Validation Loss: 1.4695 ---
```

Per-epoch checkpoint selection (`--select_by balanced_acc`):
```
--- Epoch 1 balanced_acc: 0.3751 (new best) ---
--- Epoch 2 balanced_acc: 0.4096 (new best) ---
--- Epoch 3 balanced_acc: 0.3817 (best remains epoch 2 at 0.4096) ---
Best epoch by balanced_acc: epoch 2 (0.4096)
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.5223
Balanced Accuracy:    0.4149

Per-class breakdown (sorted by accuracy):
     12_ZNF/Rpts: 0.8704  (n=4,715)
            5_Tx: 0.7457  (n=64,827)
     17_ReprPCWk: 0.6312  (n=180,837)
          1_TssA: 0.6230  (n=11,569)
        18_Quies: 0.5463  (n=1,167,153)
       14_TssBiv: 0.5318  (n=472)
       16_ReprPC: 0.4708  (n=13,715)
          6_TxWk: 0.4573  (n=150,917)
      4_TssFlnkD: 0.3855  (n=179)
         8_EnhG2: 0.3700  (n=1,300)
        11_EnhWk: 0.3394  (n=4,287)
         9_EnhA1: 0.3071  (n=9,391)
       2_TssFlnk: 0.2900  (n=1,338)
       15_EnhBiv: 0.2842  (n=827)
      3_TssFlnkU: 0.2083  (n=797)
        10_EnhA2: 0.1795  (n=39,030)
         7_EnhG1: 0.1638  (n=12,292)
          13_Het: 0.0641  (n=71,906)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000010_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000010_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000010 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000010/enformer_IHECRE00000010.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000010_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the validation-selected best checkpoint by balanced_acc (epoch 2, balanced_acc=0.4096), out of 3 epoch(s).
- /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- Training mode: `stratified`; epochs 3; seed 42; weight source `raw`; selection metric `balanced_acc`.
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000010/shard_20261102_214208.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000010/stratify_20261102_214208.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000010/train_20261102_214208.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000010/train_20261102_214208.direct.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000010/evaluate_20261102_214208.log`


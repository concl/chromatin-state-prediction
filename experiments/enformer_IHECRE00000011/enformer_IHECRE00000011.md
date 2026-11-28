# Enformer Fine-Tune Run: IHECRE00000011

_Run timestamp: 20261114_200820_

## 1. BED file used

```
/u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000011.3_18_ChromHMM.bed.gz
```

## 2. Dataset output directory

```
/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000011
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
Rare classes   : 3_TssFlnkU, 7_EnhG1, 8_EnhG2, 15_EnhBiv
Rarity rule    : window_frac, bottom quantile 0.25
Coverage floor : 0.95
Budget         : 10,000 windows (binding constraint: target_window_budget)
Seed           : 42

         class  win before  win after  coverage  bin% before  bin% after
------------------------------------------------------------------------
        1_TssA       9,927      5,228    0.527        0.6130%     1.3905%
     2_TssFlnk      13,105      5,706    0.435        0.3985%     0.6715%
    3_TssFlnkU       3,407      3,266    0.959 *      0.0468%     0.1578%
    4_TssFlnkD       3,875      2,412    0.622        0.0444%     0.1095%
          5_Tx       9,012      4,760    0.528        3.1514%     6.7461%
        6_TxWk      13,983      6,231    0.446        9.8623%    16.4322%
       7_EnhG1       2,855      2,740    0.960 *      0.1264%     0.4285%
       8_EnhG2         915        907    0.991 *      0.0284%     0.0960%
       9_EnhA1       5,017      3,302    0.658        0.1873%     0.5070%
      10_EnhA2      12,342      5,643    0.457        1.4878%     2.9417%
      11_EnhWk      10,082      4,832    0.479        0.3015%     0.6474%
   12_ZNF/Rpts       6,372      2,166    0.340        0.3047%     0.3466%
        13_Het       8,054      2,344    0.291        0.4856%     0.4459%
     14_TssBiv       4,649      1,951    0.420        0.1804%     0.2952%
     15_EnhBiv         873        839    0.961 *      0.0085%     0.0284%
     16_ReprPC       4,999      1,980    0.396        0.3117%     0.4906%
   17_ReprPCWk       9,841      3,308    0.336        4.7487%     5.2968%
      18_Quies      33,472      9,651    0.288       77.7124%    62.9682%
------------------------------------------------------------------------
  * = rare class (coverage floor applies)
==============================================================================

Writing stratified shards to /u/scratch/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000011/train_shards_stratified ...
  wrote train_chr1.parquet: 1,068 windows
  wrote train_chr10.parquet: 548 windows
  wrote train_chr11.parquet: 484 windows
  wrote train_chr12.parquet: 553 windows
  wrote train_chr13.parquet: 269 windows
  wrote train_chr15.parquet: 377 windows
  wrote train_chr16.parquet: 418 windows
  wrote train_chr17.parquet: 540 windows
  wrote train_chr18.parquet: 228 windows
  wrote train_chr19.parquet: 243 windows
  wrote train_chr2.parquet: 677 windows
  wrote train_chr20.parquet: 100 windows
  wrote train_chr21.parquet: 147 windows
  wrote train_chr22.parquet: 211 windows
  wrote train_chr3.parquet: 706 windows
  wrote train_chr4.parquet: 658 windows
  wrote train_chr5.parquet: 612 windows
  wrote train_chr6.parquet: 596 windows
  wrote train_chr7.parquet: 534 windows
  wrote train_chr8.parquet: 498 windows
  wrote train_chr9.parquet: 533 windows

Audit written to /u/scratch/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000011/train_shards_stratified/stratification_audit.json
Verified: 10,000 rows written across 21 shard(s), matching the audit.
```

## 3. Train/valid/test split source

```
/u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

## 4. Commands

**Sharding:**
```bash
python /u/home/a/aparikh/enformer/automated_pipeline/generate_shards.py --annotation_bed_file /u/project/ernst/ernst/IHEC/FOURCOLS_NOHEADER_BROWSERFILES_ANNOTATIONS_MERGEDBINARY_BYCELLWITHIMPUTED_EPIATLAS_INCLUDEONLY/IHECRE00000011.3_18_ChromHMM.bed.gz --output_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000011 --index_bed /u/home/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed
```

**Fine-tuning:**
```bash
python playground/finetune_enformer.py --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000011/train_shards_stratified --val_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000011/valid_shards --batch_size 1 --epochs 3 --lr 5e-5 --seed 42 --select_by balanced_acc --best_model_path /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000011_raw_final_best.pt --weight_source raw --raw_data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000011/train_shards --val_max_windows 0 --output_dir /u/home/a/aparikh/enformer/playground/enformer_IHECRE00000011_raw_final.pt --checkpoint_dir /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000011 --log_file /u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000011/train_20261114_200820.direct.log --mixed_precision bf16 --shuffle_shards
```

**Validation:**
```bash
python playground/evaluate_enformer.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000011/enformer_IHECRE00000011.pt --data_dir /u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00000011/test_shards --batch_size 1 --print_every 50
```

**Inference:**
```bash
python playground/enformer_inference.py --model_path /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000011/enformer_IHECRE00000011.pt --output_file /u/home/a/aparikh/enformer/playground/predictions_IHECRE00000011_all_chromosomes.bed.gz --device cuda
```

## 5. Final validation performance metrics

Per-epoch validation loss (training log):
```
--- Epoch 1 Validation Loss: 1.7620 ---
--- Epoch 2 Validation Loss: 1.6785 ---
--- Epoch 3 Validation Loss: 1.5702 ---
```

Per-epoch checkpoint selection (`--select_by balanced_acc`):
```
--- Epoch 1 balanced_acc: 0.3834 (new best) ---
--- Epoch 2 balanced_acc: 0.4096 (new best) ---
--- Epoch 3 balanced_acc: 0.3927 (best remains epoch 2 at 0.4096) ---
Best epoch by balanced_acc: epoch 2 (0.4096)
```

Final test-set evaluation (`evaluate_enformer.py`):
```
FINAL EVALUATION RESULTS
============================================================
Total bins evaluated: 1,735,552
Overall Accuracy:     0.5803
Balanced Accuracy:    0.4409

Per-class breakdown (sorted by accuracy):
            5_Tx: 0.7874  (n=60,208)
        18_Quies: 0.6521  (n=1,196,868)
     12_ZNF/Rpts: 0.6443  (n=26,371)
          1_TssA: 0.6003  (n=12,916)
       14_TssBiv: 0.5377  (n=3,418)
         7_EnhG1: 0.5181  (n=2,762)
        10_EnhA2: 0.4795  (n=25,256)
      3_TssFlnkU: 0.4701  (n=936)
          13_Het: 0.4555  (n=28,362)
          6_TxWk: 0.4319  (n=174,211)
         9_EnhA1: 0.3871  (n=3,619)
       2_TssFlnk: 0.3770  (n=9,815)
         8_EnhG2: 0.3339  (n=584)
       16_ReprPC: 0.3297  (n=6,346)
        11_EnhWk: 0.2737  (n=5,335)
       15_EnhBiv: 0.2520  (n=246)
     17_ReprPCWk: 0.2341  (n=177,446)
      4_TssFlnkD: 0.1723  (n=853)
  Confusion matrix saved to /u/home/a/aparikh/enformer/playground/temp/enformer_IHECRE00000011_final_confusion.png
```

<figure>
    <img src="assets/enformer_IHECRE00000011_final_confusion.png" width="400"/>
    <figcaption>Confusion matrix for IHECRE00000011 on the test set.</figcaption>
</figure>

## 6. Inference outputs

- Checkpoint used: `/u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00000011/enformer_IHECRE00000011.pt`
- Predictions file: `/u/home/a/aparikh/enformer/playground/predictions_IHECRE00000011_all_chromosomes.bed.gz`

## 7. Notes / quirks

- Used the validation-selected best checkpoint by balanced_acc (epoch 2, balanced_acc=0.4096), out of 3 epoch(s).
- /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
- /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torch/utils/data/dataloader.py:624: UserWarning: This DataLoader will create 4 worker processes in total. Our suggested max number of worker in current system is 1, which is smaller than what this DataLoader is going to create. Please be aware that excessive worker creation might get DataLoader running slow or even freeze, lower the worker number to avoid potential slowness/freeze if necessary.
-   warnings.warn(
- Training mode: `stratified`; epochs 3; seed 42; weight source `raw`; selection metric `balanced_acc`.
- Full stage logs: `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000011/shard_20261114_200820.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000011/stratify_20261114_200820.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000011/train_20261114_200820.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000011/train_20261114_200820.direct.log`, `/u/home/a/aparikh/enformer/experiments/enformer_IHECRE00000011/evaluate_20261114_200820.log`


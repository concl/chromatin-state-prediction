# enformer/automated_pipeline

End-to-end Enformer chromatin-state fine-tuning for EpiAtlas ChromHMM cell
types: sharding → stratified sampling → fine-tuning → checkpoint selection →
evaluation → genome-wide inference → experiment log.

Two job scripts drive it:

| Script | What it does |
|---|---|
| `run_pipeline.sh` | Full per-cell-type lifecycle, one or more cell types, resumable. |
| `run_multitask_pilot.sh` | Replaces **Stage 2 only** — one shared Enformer trunk across several cell types. Everything else stays per-cell-type. |

| Stage | Script | Output |
|---|---|---|
| 1 | `generate_shards.py` | `sample/binned_dataframe_<TAG>/{train,valid,test}_shards/` |
| 1b | `build_stratified_sample.py` | `.../train_shards_stratified/` + `stratification_audit.json` |
| 2 | `playground/finetune_enformer.py` | `enformer_<TAG>_raw_final.pt`, `..._raw_final_best.pt` |
| 3 | (in `run_pipeline.sh`) | `playground/checkpoints_<TAG>/enformer_<TAG>.pt` |
| 3b | `playground/evaluate_enformer.py` | per-class recall / balanced accuracy + confusion matrix |
| 4 | `playground/enformer_inference.py` | `predictions_<TAG>_all_chromosomes.bed.gz` |
| 5 | (in `run_pipeline.sh`) | `experiments/enformer_<TAG>/enformer_<TAG>.md` |

**Stage 1b touches the train split only.** `valid_shards/` and `test_shards/`
are never resampled, so every evaluation number stays on the full, natural
class distribution and remains directly comparable with earlier baselines.

State tracking: a cell type is appended to `processed_cells.txt` only after all
stages succeed, so an interrupted run resumes with the next unprocessed cell
type. `--tag` runs bypass the state file entirely.

---

## Compute budget — read this before choosing flags

One **optimizer step** consumes `batch_size × gradient_accumulation_steps`
windows, and `--gradient_accumulation_steps` defaults to **10**. Therefore:

- `--max_steps_per_epoch 3000` processes **~30,000 windows**, not 3,000.
- The full train split is **34,012 windows** ≈ 3,400 optimizer steps.
- Measured on a single V100: **~14.6 s/optimizer step** (~1.46 s/window), so a
  full-split epoch is **~13 h** — not ~137 h.

The default stratified budget (10,000 windows × 3 epochs ≈ 3,000 steps ≈ 12 h)
matches the wall clock of one full-split epoch, but spends it on a
rare-class-enriched sample seen three times in different orders instead of one
pass in fixed chromosome order.

---

## ⚠ Shell defaults override Python defaults

The job scripts pass explicit flags, so several Python-level defaults never
apply in a pipeline run. Where they differ:

| Flag | `finetune_enformer.py` default | What `run_pipeline.sh` passes |
|---|---|---|
| `--epochs` | `3` | `${EPOCHS}` (default `3`) |
| `--batch_size` | `2` | `${BATCH_SIZE}` (default `1`) |
| `--mixed_precision` | `fp16` | `${MIXED_PRECISION}` (default `bf16`) |
| `--weight_source` | `stratified` | `${WEIGHT_SOURCE}` (default **`raw`**) |
| `--epochs` (multitask) | `3` | `run_multitask_pilot.sh` passes `${EPOCHS}` (default **`2`**) |

Flags the shell does **not** pass — so the Python default is what runs:
`--gradient_accumulation_steps 10`, `--num_workers 4`, `--prefetch_factor 4`,
`--shuffle_buffer_size 2000`, `--warmup_steps 100`, `--save_every 1000`,
`--num_checkpoints_to_keep 3`.

Every run prints its full resolved configuration in an unconditional header, so
the authoritative answer for any given run is in that run's log.

---

# 1. `run_pipeline.sh`

```
./run_pipeline.sh <N> [stratified|sample|full] [--from-stage {1,1b,2,3,3b,4,5}] [--skip-stage2] [--tag TAG]
```

Argument parsing is a hand-rolled `case`/`esac` loop (no `getopts`); any
unrecognized `-*` token is a hard error.

### Positional arguments

| Flag / Argument | Type | Default Value | Description |
|---|---|---|---|
| `N` | integer, required* | — (must be ≥ 1) | Number of not-yet-processed cell types to run. With `--tag`, optional and defaults to `1` (ignored, but still accepted positionally so existing `qsub` invocations keep working). |
| `stratified` \| `sample` \| `full` | enum, case-insensitive | **`stratified`** | Training mode; may appear anywhere among the positional args. **⚠ NEW, and now the default** — was `sample`. |

\* Missing, non-numeric, or `< 1` prints usage and exits `1`.

### Optional flags

| Flag / Argument | Type | Default Value | Description |
|---|---|---|---|
| `--from-stage {1,1b,2,3,3b,4,5}` | enum | `1` | Start at this stage. Artifacts from every skipped earlier stage (shards, stratified sample, checkpoint) are verified up front with a specific error if missing. **⚠ `1b` is a NEW valid value.** |
| `--skip-stage2` | flag | off | Shorthand for `--from-stage 3`. |
| `--tag TAG` | string | unset | Restrict to one cell type matched by TAG prefix against `cell_lists.sh`. Does not read or write `processed_cells.txt`. |
| `--` | separator | n/a | Ends flag parsing; everything after is positional. |

No deprecated flags. `sample` and `full` are retained as legacy modes for
reproducing the existing baselines.

### Environment variable overrides

All are printed in the run header on every invocation.

| Variable | Type | Default Value | Description |
|---|---|---|---|
| `EPOCHS` | integer | **`3`** (was `1`) | Fine-tuning epochs; 2–4 is the intended range on a stratified sample. |
| `LEARNING_RATE` | float | `5e-5` | Optimizer learning rate. |
| `BATCH_SIZE` | integer | `1` | Micro-batch size. Effective batch is `BATCH_SIZE × 10` via gradient accumulation. |
| `SEED` | integer | **`42`** ⚠ NEW | Seed for Stage 1b sampling and per-epoch shuffling. |
| `TARGET_WINDOW_BUDGET` | integer | **`10000`** ⚠ NEW | Stage 1b window budget. |
| `RARITY_QUANTILE` | float | **`0.25`** ⚠ NEW | Bottom fraction of the 18 classes treated as rare (0.25 → bottom 4). |
| `RARE_COVERAGE_FLOOR` | float | **`0.95`** ⚠ NEW | Minimum fraction of each rare class's windows that must be included. |
| `WEIGHT_SOURCE` | `raw` \| `stratified` | **`raw`** ⚠ NEW | Distribution the weighted-CE class weights come from. `raw` = full genome-wide train split (does not double-correct on top of the sampling); `stratified` = the sample actually trained on. Explicitly flagged because which is correct is an open question worth testing both ways. |
| `SELECT_BY` | `balanced_acc` \| `macro_recall` \| `val_loss` | **`balanced_acc`** ⚠ NEW | Metric deciding the best checkpoint. Overall accuracy is deliberately unavailable — it is dominated by `18_Quies` (~71% of bins) and can sit at or below a constant-prediction baseline. |
| `VAL_MAX_WINDOWS` | integer | **`0`** = full ⚠ NEW | Caps windows per **per-epoch** validation pass. Does not affect the Stage 3b final evaluation. |
| `NUM_PROCESSES` | integer | `1` | `accelerate launch` processes. At `1` the launcher is bypassed entirely (avoids a known distributed-teardown hang on this cluster's pre-5.5 kernel). |
| `MIXED_PRECISION` | string | `bf16` | Use `fp16` on V100 — Volta has no bf16 Tensor Core support. |
| `CUDA_VISIBLE_DEVICES` | string | inherited | Not set by the script; export it to pin GPUs. |

### Fixed environment exports (not overridable)

Exported unconditionally for determinism and log-flush reliability; setting them
beforehand has no effect.

| Variable | Value | Purpose |
|---|---|---|
| `CUDA_LAUNCH_BLOCKING` | `1` | Synchronous CUDA calls for deterministic error attribution. |
| `CUDNN_DETERMINISTIC` | `1` | Deterministic cuDNN kernels. |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Reduces allocator fragmentation. |
| `TORCH_CUDNN_V8_API_ENABLED` | `0` | Disables the cuDNN v8 API path. |
| `POLARS_SKIP_CPU_CHECK` | `1` | Avoids a Polars SIMD check that fails on this cluster. |
| `PYTHONUNBUFFERED` | `1` | Unbuffered stdout/stderr in every subprocess, so a killed process doesn't lose its last log lines. |
| `PYTHONPATH` | inherited + `enformer/` | Makes the package importable from every stage. |

### Training modes

| Mode | Stage 1b | Stage 2 flags added | Behavior |
|---|---|---|---|
| `stratified` (default) | runs | `--shuffle_shards` | `EPOCHS` reshuffled epochs over the ~10,000-window stratified sample; best checkpoint by balanced accuracy. |
| `sample` (legacy) | skipped | `--max_steps_per_epoch 3000 --shuffle_shards` | One shuffled pass capped at 3,000 optimizer steps ≈ 30,000 windows ≈ 88% of the full split. Reproduces the IHECRE00000004 baseline. |
| `full` (legacy) | skipped | *(none)* | Every shard in glob order, no shuffling. Reproduces the IHECRE00000002 baseline. |

---

# 2. `run_multitask_pilot.sh`

Replaces **Stage 2 only**. Stages 1, 1b, 3, 3b, 4 and 5 stay per-cell-type.

```
input_ids [B, 196608] ──> shared Enformer trunk ──> embeddings [B, 896, 3072]
                                                      ├──> heads["IHECRE00000002"] Linear(3072,18)
                                                      └──> heads["IHECRE00000004"] Linear(3072,18)
```

Each step forwards through the shared trunk once, routes each row through its
own cell type's head, and applies **that cell type's own class weights** (class
balance differs substantially — `13_Het` is in 30% of IHECRE00000002's windows
but 55% of IHECRE00000004's). Trunk parameters receive gradient on every step;
a head only on its own cell type's steps.

### Environment variable overrides

| Variable | Type | Default Value | Description |
|---|---|---|---|
| `TAGS` | space-separated string | `IHECRE00000002 IHECRE00000004` | Cell types to train jointly. |
| `EPOCHS` | integer | **`2`** | See the budget note below. |
| `LEARNING_RATE` | float | `5e-5` | Optimizer learning rate. |
| `BATCH_SIZE` | integer | `1` | Micro-batch size. |
| `SEED` | integer | `42` | Seeds shuffling and interleaving. |
| `SELECT_BY` | `balanced_acc` \| `macro_recall` \| `val_loss` | `balanced_acc` | Averaged across cell types. |
| `WEIGHT_SOURCE` | `raw` \| `stratified` | `raw` | Per-cell-type class weights source. |
| `VAL_MAX_WINDOWS` | integer | `1000` | Caps *per-epoch* validation only; Stage 3b still evaluates the full test split. |
| `CONDITIONING_MODE` | `heads` \| `embedding` | `heads` | `heads` is implemented; `embedding` (learned cell-type embedding before one shared head) is a documented follow-up and raises `NotImplementedError`. |
| `MIXED_PRECISION` | string | `bf16` | Use `fp16` on V100. |
| `SHUFFLE_BUFFER_SIZE` | integer | `4000` | This is what actually interleaves cell types within the stream. |
| `NUM_PROCESSES` | integer | `1` | See the multi-GPU caveat below. |

**Prerequisites:** Stage 1 shards *and* the Stage 1b stratified sample must
already exist for every tag. The script verifies both up front and refuses to
start otherwise.

**Why `EPOCHS=2` here but `3` in `run_pipeline.sh`:** the pilot reuses each cell
type's existing 10,000-window sample so the per-cell data is identical to a
single-cell run. But the multitask stream is the union — 2 × 10,000 = 20,000
windows/epoch ≈ 2,000 steps. At ~14.6 s/step, 2 epochs ≈ 16.2 h (fits
`h_rt=24:00:00`) while 3 epochs ≈ 24.3 h (does not). 2 epochs also gives the
trunk ~4,000 updates against a single-cell run's ~3,000, so compute is
comparable. For 3 epochs, lower `TARGET_WINDOW_BUDGET` to ~6,000 when building
the samples, or split Stage 2 across two jobs.

**Multi-GPU caveat:** with `NUM_PROCESSES > 1`, different ranks can draw
different cell types within the same optimizer step, so the set of
participating head parameters differs per rank. `find_unused_parameters` is set
for exactly this, but the path has only been exercised single-process. Validate
a short multi-process run before relying on it.

### Checkpoint layout

```
playground/multitask_<TAGS>/
    trunk.pt          ~1 GB, shared
    head_<TAG>.pt     ~220 KB each
    manifest.json     tags, conditioning mode, epoch, selection history
    best/             same layout, best epoch by mean balanced accuracy
    checkpoints/      periodic rotating multitask_step_<N>/ snapshots
    multitask_train_summary.json
```

A (trunk, head) pair *is* an `EnformerForSequenceClassification` split across
two files — the per-cell head is exactly that model's `classifier` layer — so
`--export_monolithic` additionally writes
`playground/enformer_<TAG>_raw_final[_best].pt`, matching the pipeline's normal
naming so `run_pipeline.sh --tag <TAG> --from-stage 3` finishes each cell type
unchanged.

### Pilot procedure

```bash
# 1. Per cell type: shards + stratified sample (skip if already built)
qsub run_pipeline.sh 1 --tag IHECRE00000002
qsub run_pipeline.sh 1 --tag IHECRE00000004

# 2. Joint Stage 2 — one shared trunk over both cell types (~16h)
qsub run_multitask_pilot.sh

# 3. Per cell type: checkpoint selection, test-set evaluation, inference, log
qsub run_pipeline.sh 1 --tag IHECRE00000002 --from-stage 3
qsub run_pipeline.sh 1 --tag IHECRE00000004 --from-stage 3
```

Step 3 reports per-class recall and balanced accuracy in the same format as the
existing baselines. The comparison to make: does IHECRE00000002's `13_Het` and
`15_EnhBiv` recall improve materially without a material regression in
IHECRE00000004's numbers?

---

# 3. Python entrypoint reference

Every entrypoint prints its full resolved configuration on **every** run,
whether or not any non-default flag was passed.

## `automated_pipeline/generate_shards.py` (Stage 1)

| Flag / Argument | Type | Default Value | Description |
|---|---|---|---|
| `--annotation_bed_file` | string, **required** | — | Absolute path to the gzipped ChromHMM annotation BED. |
| `--output_dir` | string, **required** | — | Output root; creates `{train,valid,test}_shards/` beneath it. |
| `--index_bed` | string | `sample/enformer_sequences/data_human_sequences_enformer.bed` | Leak-proof interval index. Split is assigned **per interval**, not per chromosome, so train/valid/test all span nearly every chromosome. |
| `--bin_size` | integer | `128` | Label bin width in bp; must divide the 196,608 bp window. |

## `automated_pipeline/build_stratified_sample.py` (Stage 1b) — NEW

Train split only. Rarity is always derived from the data, never a hardcoded
list of state names — composition genuinely differs per cell type. Measured on
the real shards the bottom-4 classes are `8_EnhG2, 15_EnhBiv, 12_ZNF/Rpts,
4_TssFlnkD` for IHECRE00000002 but `8_EnhG2, 7_EnhG1, 9_EnhA1, 15_EnhBiv` for
IHECRE00000004.

| Flag / Argument | Type | Default Value | Description |
|---|---|---|---|
| `--train_shards_dir` | string, **required** | — | Full train shard directory for one cell type. |
| `--output_dir` | string, **required** | — | Destination for the stratified shards. |
| `--tag` | string | `""` | Cell-type tag, recorded in the audit for traceability. |
| `--target_window_budget` | integer | `10000` | Target number of selected windows. |
| `--rarity_metric` | `window_frac` \| `bin_frac` | `window_frac` | Rarity by fraction of windows containing the class, or fraction of all bins belonging to it. |
| `--rarity_quantile` | float | `0.25` | Bottom fraction of the 18 classes treated as rare (0.25 → bottom 4). |
| `--rarity_max_frac` | float | unset | Overrides the quantile: every class below this metric value is rare. |
| `--rarity_presence_ceiling` | float | `0.5` | A class present in more than this fraction of windows is never "rare", however it ranks. Guards against a near-ubiquitous or tied class dragging the whole dataset in via the coverage floor. |
| `--rare_coverage_floor` | float | `0.95` | Minimum per-rare-class window coverage. |
| `--common_ratio` | float | `0.0` (budget-driven) | Caps common-only windows at this multiple of the rare core. |
| `--strict_budget` | flag | off | Error instead of warn when the coverage floor forces the sample past the budget. |
| `--seed` | integer | `42` | Seeds common-window sampling and greedy tie-breaking. |
| `--index_cache` | string | `<output_dir>/window_index.npz` | Cached per-window class-count index; invalidated when the shard list changes. |
| `--force_reindex` | flag | off | Rebuild the index even if the cache is valid. |
| `--audit_json` | string | `<output_dir>/stratification_audit.json` | Machine-readable audit. |
| `--dry_run` | flag | off | Print the audit without writing shards. |

The audit records per-class window and bin counts before and after, the derived
rare set, achieved coverage, the binding constraint, and the seed. On a real
write the script verifies the audit against the rows actually on disk and fails
rather than leave an inconsistent sample.

## `playground/finetune_enformer.py` (Stage 2, single cell type)

| Flag / Argument | Type | Default Value | Description |
|---|---|---|---|
| `--data_dir` | string | `../sample/binned_dataframe_enformer/train_shards` | Training shards (the stratified sample in stratified mode). |
| `--val_data_dir` | string | `None` | Validation shards. Without it, no per-epoch metrics and no best checkpoint. |
| `--batch_size` | integer | `2` | Micro-batch size. |
| `--epochs` | integer | `3` | 2–4 is the intended range on a stratified sample. |
| `--lr` | float | `5e-5` | Learning rate. |
| `--output_dir` | string | `enformer_finetuned.pt` | File path for the **final epoch's** weights. |
| `--best_model_path` | string ⚠ NEW | `<output_dir stem>_best.pt` | File path for the **best epoch's** weights; a sidecar `.best.json` records which epoch won and why. |
| `--select_by` | `balanced_acc` \| `macro_recall` \| `val_loss` ⚠ NEW | `balanced_acc` | Best-checkpoint metric. Overall accuracy deliberately unavailable. |
| `--val_max_windows` | integer ⚠ NEW | `0` = full | Caps each per-epoch validation pass. |
| `--weight_source` | `stratified` \| `raw` ⚠ NEW | `stratified` | Which distribution class weights come from. |
| `--raw_data_dir` | string ⚠ NEW | `None` | Full unstratified train shards; **required** when `--weight_source raw`. |
| `--save_every` | integer | `1000` | Periodic checkpoint interval, in optimizer steps. |
| `--checkpoint_dir` | string | `checkpoints` | Directory for rotating periodic checkpoints. |
| `--num_checkpoints_to_keep` | integer | `3` | Rotation depth. |
| `--mixed_precision` | `no` \| `fp16` \| `bf16` | `fp16` | Use `fp16` on V100. |
| `--num_processes` | integer | `None` | Informational only; `accelerate launch --num_processes` controls the real count. |
| `--gradient_accumulation_steps` | integer | `10` | Micro-batches per optimizer step. **Already implemented and on** — with `--batch_size 1` this is the effective batch size. |
| `--max_steps_per_epoch` | integer | `0` = uncapped | Caps **optimizer** steps per epoch, not windows. |
| `--shuffle_shards` | flag | off | Shuffle shard order and apply the row shuffle buffer, reseeded **every epoch**. |
| `--shuffle_buffer_size` | integer | `2000` | Streaming shuffle buffer; `0`/`1` disables row-level shuffling. |
| `--warmup_steps` | integer | `100` | Linear LR warmup before linear decay. |
| `--num_workers` | integer | `4` | DataLoader workers. |
| `--prefetch_factor` | integer | `4` | Batches prefetched per worker; only used when `--num_workers > 0`. |
| `--seed` | integer | `42` | Data shuffling seed. |
| `--deterministic` | flag | off | Force deterministic cuDNN (slower). |

**Fixed this revision:** `persistent_workers` is now disabled whenever
`--shuffle_shards` is set. Workers hold their own copy of the dataset and never
receive `set_epoch()`, so with persistent workers every epoch replayed epoch 0's
order verbatim — silently defeating per-epoch reshuffling. This never surfaced
because every prior run used `--epochs 1`. There is a regression test for it.

## `playground/finetune_enformer_multitask.py` (Stage 2, multi cell type) — NEW

`--cell_type`, `--val_dir` and `--raw_train_dir` are **repeatable** and take
`TAG=PATH`.

| Flag / Argument | Type | Default Value | Description |
|---|---|---|---|
| `--cell_type TAG=DIR` | repeatable, **required** | — | Cell-type tag and its training shard directory (normally its stratified sample). |
| `--val_dir TAG=DIR` | repeatable | none | That cell type's untouched validation shards. |
| `--raw_train_dir TAG=DIR` | repeatable | none | Full unstratified train shards; required for every tag when `--weight_source raw`. |
| `--output_dir` | string, **required** | — | **Directory** (not a file) for the final trunk + heads. |
| `--best_dir` | string | `<output_dir>/best` | Best epoch's checkpoint set. |
| `--checkpoint_dir` | string | `<output_dir>/checkpoints` | Periodic rotating snapshots. |
| `--export_monolithic` | flag | off | Also write single-file `enformer_<TAG>_raw_final[_best].pt` per cell type, so the existing Stage 3/3b/4 path works unchanged. |
| `--export_dir` | string | `<output_dir>` | Where those exports land (pass `playground/` to feed `run_pipeline.sh`). |
| `--conditioning_mode` | `heads` \| `embedding` | `heads` | `embedding` raises `NotImplementedError` by design. |
| `--epochs` | integer | `3` | The pilot driver passes `2`; see the budget note. |
| `--batch_size` | integer | `1` | Micro-batch size. |
| `--lr` | float | `5e-5` | Learning rate. |
| `--select_by` | `balanced_acc` \| `macro_recall` \| `val_loss` | `balanced_acc` | **Averaged across cell types.** |
| `--weight_source` | `stratified` \| `raw` | `stratified` | Per-cell-type class weight source. |
| `--val_max_windows` | integer | `0` = full | Caps each per-epoch, per-cell-type validation pass. |
| `--shuffle_buffer_size` | integer | `4000` | What actually interleaves cell types; should exceed a single shard's row count. |
| `--no_shuffle` | flag | off | Disable per-epoch shuffling (debugging only — the point of the stream is that it is interleaved). |
| `--mixed_precision` | `no` \| `fp16` \| `bf16` | `fp16` | Use `fp16` on V100. |
| `--gradient_accumulation_steps` | integer | `10` | Micro-batches per optimizer step. |
| `--max_steps_per_epoch` | integer | `0` = uncapped | Caps optimizer steps per epoch. |
| `--warmup_steps` | integer | `100` | LR warmup. |
| `--save_every` | integer | `1000` | Periodic checkpoint interval. |
| `--num_checkpoints_to_keep` | integer | `3` | Rotation depth. |
| `--num_workers` / `--prefetch_factor` | integer | `4` / `4` | DataLoader tuning. |
| `--seed` | integer | `42` | Shuffling and interleaving seed. |
| `--deterministic` | flag | off | Force deterministic cuDNN. |

## `playground/evaluate_enformer.py` (Stage 3b)

Accepts either a single-file checkpoint **or** a multitask trunk+head pair.
`--model_path` behaves exactly as before.

| Flag / Argument | Type | Default Value | Description |
|---|---|---|---|
| `--model_path` | string | `None` | Single-file `.pt` checkpoint. **Required unless `--trunk_path` is given** (it was unconditionally required before). |
| `--trunk_path` | string ⚠ NEW | `None` | Multitask shared trunk (`trunk.pt`). |
| `--cell_type_tag` | string ⚠ NEW | `None` | Cell type whose head to load; resolved as `head_<TAG>.pt` beside the trunk. |
| `--head_path` | string ⚠ NEW | `None` | Explicit head path, overriding the naming convention. |
| `--data_dir` | string | `../sample/binned_dataframe_enformer/valid_shards` | Shards to evaluate (the pipeline passes `test_shards`). |
| `--batch_size` | integer | `1` | Evaluation batch size. |
| `--print_every` | integer | `50` | Intermediate report interval, in steps. |
| `--device` | string | `cuda` | `cuda` or `cpu`. |

Output format is byte-identical to before the metrics extraction —
`run_pipeline.sh` greps `FINAL EVALUATION RESULTS` and embeds the block in the
experiment log.

## `playground/enformer_inference.py` (Stage 4)

| Flag / Argument | Type | Default Value | Description |
|---|---|---|---|
| `--model_path` | string | `enformer_finetuned.pt` | Single-file checkpoint. Ignored when `--trunk_path` is given. |
| `--trunk_path` | string ⚠ NEW | `None` | Multitask shared trunk. |
| `--cell_type_tag` | string ⚠ NEW | `None` | Cell type whose head to load. |
| `--head_path` | string ⚠ NEW | `None` | Explicit head path. |
| `--genome_dir` | string | `sample/human_genome` | Directory of `chrN.fa.gz` files. |
| `--output_file` | string | `predictions.bed.gz` | Output gzipped BED. |
| `--chromosomes` | string list (`nargs="*"`) | chr1–22, chrX | Chromosomes to process. |
| `--device` | string | `cuda` | `cuda` or `cpu`. |

---

# 4. Execution examples

```bash
# Single cell type, stratified sampling + 3 shuffled epochs (the new default)
qsub run_pipeline.sh 1 --tag IHECRE00000002

# Batch: 5 unprocessed cell types, tighter budget, 4 epochs
TARGET_WINDOW_BUDGET=8000 EPOCHS=4 qsub run_pipeline.sh 5

# Reproduce the legacy full-pass baseline
EPOCHS=1 qsub run_pipeline.sh 1 --tag IHECRE00000002 full

# Rebuild only the stratified sample and retrain, reusing existing shards
./run_pipeline.sh 1 --tag IHECRE00000004 --from-stage 1b

# Resume just evaluation + inference on an existing checkpoint
./run_pipeline.sh 1 --tag IHECRE00000002 --from-stage 3

# Test both class-weight sources
WEIGHT_SOURCE=stratified qsub run_pipeline.sh 1 --tag IHECRE00000004

# Multi-GPU, fp16
NUM_PROCESSES=4 MIXED_PRECISION=fp16 CUDA_VISIBLE_DEVICES=0,1,2,3 qsub run_pipeline.sh 10

# Inspect a stratification plan without writing anything
python build_stratified_sample.py \
    --train_shards_dir ../sample/binned_dataframe_IHECRE00000002/train_shards \
    --output_dir /tmp/probe --dry_run

# Evaluate straight from a multitask trunk + one cell type's head
python ../playground/evaluate_enformer.py \
    --trunk_path ../playground/multitask_IHECRE00000002_IHECRE00000004/best/trunk.pt \
    --cell_type_tag IHECRE00000002 \
    --data_dir ../sample/binned_dataframe_IHECRE00000002/test_shards
```

---

# 5. What changed in this revision

### New files
- `automated_pipeline/build_stratified_sample.py` — Stage 1b.
- `automated_pipeline/run_multitask_pilot.sh` — multitask Stage 2 driver.
- `playground/finetune_enformer_multitask.py` — shared-trunk entrypoint.
- `templates/enformer_multitask.py` — `EnformerMultiCellType`, `MultiTaskEnformerTrainer`, `load_split_checkpoint`.
- `templates/metrics.py` — metric arithmetic and report formatting shared by the trainer and the evaluator.
- `automated_pipeline/tests/sanity_checks.py` + two qsub runners.

### Behavior changes
- **Default mode is now `stratified`** (was `sample`), and **`EPOCHS` defaults to 3** (was 1).
- **Stage 3 now prefers a validation-selected checkpoint** (`_best.pt` by balanced accuracy), falling back to the final save, then to the newest periodic snapshot — each flagged in the experiment log.
- **Per-epoch validation now reports per-class recall and balanced accuracy**, not just loss.
- **`persistent_workers` disabled when shuffling** — fixes per-epoch reshuffling that was silently dead.
- `evaluate_enformer.py --model_path` is no longer unconditionally required (one of `--model_path` / `--trunk_path`).
- `run_pipeline.sh` now passes `--mixed_precision` to `finetune_enformer.py` in the multi-GPU branch too; previously the launcher got `MIXED_PRECISION` while the script silently used its own `fp16` default.
- The experiment log gained the stratification audit and the per-epoch selection trace.
- `compute_class_weights` now reads only the label column (multi-GB faster; arithmetic unchanged).

### Corrected assumptions worth knowing
- `--max_steps_per_epoch N` means N **optimizer** steps = 10 N windows.
- A full-split epoch is ~13 h, not ~137 h.
- Rare-by-bin ≠ rare-by-window: `15_EnhBiv` is 0.03% of bins but sits in 6.3% of windows.
- The train/valid/test split is per-interval, not per-chromosome.

---

# 6. Tests

```bash
qsub automated_pipeline/tests/run_sanity_checks.sh
```

| Check | What it proves |
|---|---|
| stratified audit matches disk | Audit counts equal the rows actually written; rare-class coverage floor met; rare set derived from data. |
| stratification reproducibility | Same seed → same sample; different seed → different sample. |
| metrics arithmetic | Vectorized confusion update equals the naive loop; absent classes excluded from balanced accuracy. |
| per-epoch / per-seed shuffling | Order varies per epoch and per seed, reproducible for a fixed (seed, epoch). |
| DataLoader epoch shuffling | Regression guard for the persistent-workers bug. |
| multitask gradient routing | Trunk gets gradient every step; the inactive head gets none and its weights stay bit-identical. |
| multitask head routing order | An unsorted mixed batch comes back in input order. |
| multitask checkpoint shape | Heads are small; monolithic export keys match `load_state_dict`. |
| multitask stream interleaving | Cell types genuinely interleave rather than concatenate. |

The Hoffman2 **login node** caps address space at 4 GB (`ulimit -v`, hard),
which is not enough to import torch — the torch-dependent checks report SKIPPED
there rather than failing. Run them on a compute node.

---

# 7. Security note

`enformer/.env.example` contains what appear to be a live Hugging Face API token
and an SSH password rather than placeholders. Neither is read by this pipeline,
but both should be rotated and the file scrubbed.

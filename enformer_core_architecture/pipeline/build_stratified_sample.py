#!/usr/bin/env python3
"""Build a stratified, capped training sample from a cell type's train shards.

Operates on the TRAIN SPLIT ONLY. The valid/ and test/ shard sets are never
read or written here: evaluation must stay on the full, natural-distribution
splits so metrics remain comparable across experiments and are not inflated
by our own sampling choices.

Why this exists
---------------
Measured on the real shards (34,012 train windows per cell type), the class
imbalance is a *bin*-level phenomenon, not a *window*-level one. For
IHECRE00000002, ``15_EnhBiv`` is 0.029% of bins but appears in 6.3% of
windows; ``8_EnhG2`` -- the rarest class by window count -- still appears in
5.3% of windows. So "keep every window containing a rare class" on its own
selects ~1/3 of the dataset and caps nothing. This script therefore:

  1. Indexes every training window by its per-class bin counts (measured on
     the central 896 bins, which is what the model actually sees after
     Enformer's 320-bin crop -- see ShardedChromatinDataset._encode).
  2. Derives the "rare" class set from the data (never a hardcoded list of
     state names -- composition genuinely differs per cell type).
  3. Greedily selects a rare-class core that covers at least
     ``--rare_coverage_floor`` of every rare class's windows, preferring
     windows that cover several still-under-target rare classes at once.
  4. Fills the remaining budget with randomly drawn common-only windows,
     capped either by ``--target_window_budget`` or by ``--common_ratio``.
  5. Writes the selected rows back out as Parquet shards with the same
     schema and per-chromosome naming as the input, so every downstream
     consumer (ShardedChromatinDataset, finetune_enformer.py) works
     unchanged, and emits a full audit record.

Compute budget note
-------------------
``--target_window_budget`` is in *windows*, and one optimizer step consumes
``--gradient_accumulation_steps`` windows (10 by default in
finetune_enformer.py). At the measured ~14.6 s/optimizer-step on a single
V100, the default 10,000-window budget is ~1,000 steps/epoch ~= 4 h/epoch,
i.e. ~12 h for the default 3 epochs -- roughly the wall clock of the single
full-genome epoch (34,012 windows, ~3,400 steps) the pipeline ran before.

Usage:
    python build_stratified_sample.py \
        --train_shards_dir /abs/shared_data/binned_dataframe_TAG/train_shards \
        --output_dir       /abs/shared_data/binned_dataframe_TAG/train_shards_stratified \
        --target_window_budget 10000 \
        --seed 42
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

ENFORMER_DIR = Path(__file__).resolve().parent.parent


def _load_metrics_module():
    """Load architecture/metrics.py without executing architecture/__init__.py.

    A plain ``from architecture.metrics import ...`` runs the package __init__,
    which eagerly imports enformer_trainer -> torch + accelerate. This script
    is pure pandas/numpy and needs neither; pulling them in wastes ~1 GB of
    address space and makes the script fail outright on the login node, where
    ``ulimit -v`` is 4 GB. Loading the module by path keeps STATE_NAMES a
    single source of truth without the dependency.
    """
    path = ENFORMER_DIR / "architecture" / "metrics.py"
    spec = importlib.util.spec_from_file_location("_enformer_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STATE_NAMES = _load_metrics_module().STATE_NAMES

NUM_LABELS = 18

# Enformer crops 320 bins from each end of the 1,536-bin window, leaving the
# central 896 bins. Training and evaluation both operate on that crop, so
# rarity has to be measured there too -- measuring on all 1,536 bins would
# count context the model is never asked to predict.
LABEL_CROP = 320
CROPPED_BINS = 896


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def build_window_index(train_shards_dir: Path) -> dict:
    """Index every training window by its per-class bin counts.

    Reads only the ``labels`` column (never ``sequence``), so this is cheap:
    a few seconds per cell type rather than the multi-GB scan a full read
    would cost.

    Args:
        train_shards_dir: Directory of ``*.parquet`` train shards.

    Returns:
        Dict with ``counts`` [n_windows, 18] int64 bin counts, ``file_idx``
        and ``row_idx`` locating each window in its source shard, ``chrom``,
        ``start``, and ``files`` (the source shard names, in index order).
    """
    files = sorted(train_shards_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet shards found in {train_shards_dir}")

    counts_blocks, file_idx, row_idx, chroms, starts = [], [], [], [], []

    for fi, path in enumerate(files):
        df = pd.read_parquet(path, columns=["chrom", "start", "labels"])
        block = np.zeros((len(df), NUM_LABELS), dtype=np.int64)
        for ri, labels in enumerate(df["labels"].to_numpy()):
            arr = np.asarray(labels)
            if arr.shape[0] == CROPPED_BINS + 2 * LABEL_CROP:
                arr = arr[LABEL_CROP:-LABEL_CROP]
            # States are 1-indexed 1..18; bincount index 0 is unannotated.
            block[ri] = np.bincount(arr, minlength=NUM_LABELS + 1)[1:]
        counts_blocks.append(block)
        file_idx.append(np.full(len(df), fi, dtype=np.int32))
        row_idx.append(np.arange(len(df), dtype=np.int32))
        chroms.append(df["chrom"].to_numpy().astype(str))
        starts.append(df["start"].to_numpy().astype(np.int64))
        print(f"  indexed {path.name}: {len(df)} windows")

    return {
        "counts": np.concatenate(counts_blocks),
        "file_idx": np.concatenate(file_idx),
        "row_idx": np.concatenate(row_idx),
        "chrom": np.concatenate(chroms),
        "start": np.concatenate(starts),
        "files": np.array([f.name for f in files]),
    }


def load_or_build_index(train_shards_dir: Path, cache_path: Path, force: bool) -> dict:
    """Return the window index, using ``cache_path`` when it is still valid."""
    files = sorted(train_shards_dir.glob("*.parquet"))
    if cache_path.exists() and not force:
        cached = np.load(cache_path, allow_pickle=False)
        if list(cached["files"]) == [f.name for f in files]:
            print(f"Reusing cached window index: {cache_path}")
            return {k: cached[k] for k in cached.files}
        print(f"Cached index at {cache_path} is stale (shard list changed); rebuilding.")

    print(f"Indexing training windows under {train_shards_dir} ...")
    t0 = time.time()
    index = build_window_index(train_shards_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **index)
    print(f"Indexed {len(index['counts']):,} windows in {time.time() - t0:.1f}s "
          f"-> {cache_path}")
    return index


# ---------------------------------------------------------------------------
# Rarity + selection
# ---------------------------------------------------------------------------

def choose_rare_classes(counts: np.ndarray, metric: str, quantile: float,
                        max_frac: float | None,
                        presence_ceiling: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Pick the rare class set from the data.

    Args:
        counts: [n_windows, 18] per-class bin counts.
        metric: ``window_frac`` (fraction of windows containing the class) or
            ``bin_frac`` (fraction of all bins belonging to the class).
        quantile: Fraction of the 18 classes to treat as rare, by ascending
            metric. 0.25 -> the bottom 4 classes.
        max_frac: If set, overrides ``quantile``: every class whose metric is
            strictly below this threshold is rare.
        presence_ceiling: A class appearing in more than this fraction of
            windows is never treated as rare under the quantile rule, however
            it ranks. Without this, a cell type whose lowest-ranked classes
            are all near-ubiquitous (or simply tied) yields a "rare" class
            present in most windows, and the coverage floor then drags the
            whole dataset in and blows the budget.

    Returns:
        ``(rare_class_indices, per_class_metric)``, both 0-indexed on class.
    """
    n_windows = counts.shape[0]
    window_counts = (counts > 0).sum(axis=0)
    bin_counts = counts.sum(axis=0)

    if metric == "window_frac":
        values = window_counts / max(n_windows, 1)
    elif metric == "bin_frac":
        total = bin_counts.sum()
        values = bin_counts / max(total, 1)
    else:
        raise ValueError(f"unknown --rarity_metric: {metric}")

    window_frac = window_counts / max(n_windows, 1)

    if max_frac is not None:
        rare = np.where(values < max_frac)[0]
        if rare.size == 0:
            raise ValueError(
                f"--rarity_max_frac {max_frac} selected no classes; the smallest "
                f"observed {metric} is {values.min():.6f}"
            )
    else:
        k = max(1, int(round(quantile * NUM_LABELS)))
        # Classes entirely absent from this cell type cannot be "covered", so
        # they are excluded from the rare set rather than silently making the
        # coverage floor unreachable. Near-ubiquitous classes are excluded for
        # the reason described in `presence_ceiling` above.
        eligible = np.where((window_counts > 0) & (window_frac <= presence_ceiling))[0]
        if eligible.size == 0:
            eligible = np.where(window_counts > 0)[0]
            print(
                f"WARNING: every present class appears in more than "
                f"{presence_ceiling:.0%} of windows; ignoring the presence "
                f"ceiling and ranking on {metric} alone."
            )
        rare = eligible[np.argsort(values[eligible], kind="stable")][:k]

    return np.sort(rare), values


def select_rare_core(counts: np.ndarray, rare: np.ndarray, floor: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Greedily select windows covering >= ``floor`` of each rare class's windows.

    Processes rare classes rarest-first so the scarcest class gets first pick,
    and scores candidate windows by how many *still-under-target* rare classes
    they cover (then by rare-class bin mass, then by a seeded random jitter to
    break ties reproducibly). Because one window often carries several rare
    classes, this lands materially below the naive union of all rare-class
    windows.

    Args:
        counts: [n_windows, 18] per-class bin counts.
        rare: Indices of the rare classes.
        floor: Required fraction of each rare class's windows to include.
        rng: Seeded generator, for reproducible tie-breaking.

    Returns:
        Boolean mask over windows.
    """
    n_windows = counts.shape[0]
    present = counts[:, rare] > 0
    available = present.sum(axis=0)
    target = np.ceil(floor * available).astype(np.int64)

    selected = np.zeros(n_windows, dtype=bool)
    have = np.zeros(len(rare), dtype=np.int64)

    for j in np.argsort(available, kind="stable"):
        need = int(target[j] - have[j])
        if need <= 0:
            continue
        candidates = np.where(present[:, j] & ~selected)[0]
        if candidates.size == 0:
            continue
        deficit = (target - have) > 0
        # Primary key: number of still-needed rare classes this window covers.
        # Secondary: rare-class bin mass. Tertiary: seeded jitter.
        score = (
            present[candidates][:, deficit].sum(axis=1) * 1e6
            + counts[candidates][:, rare].sum(axis=1)
            + rng.random(candidates.size)
        )
        take = candidates[np.argsort(-score, kind="stable")][:need]
        selected[take] = True
        have = present[selected].sum(axis=0)

    return selected


def select_windows(counts: np.ndarray, rare: np.ndarray, args,
                   rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Select the stratified training sample.

    Returns:
        ``(mask, info)`` where ``mask`` is a boolean array over windows and
        ``info`` records which constraint actually bound the selection.
    """
    n_windows = counts.shape[0]
    core = select_rare_core(counts, rare, args.rare_coverage_floor, rng)
    n_core = int(core.sum())

    budget = args.target_window_budget
    common_pool = np.where(~core)[0]

    info = {"binding_constraint": "target_window_budget", "budget_exceeded": False}

    if n_core >= budget:
        # The coverage floor alone already meets or exceeds the budget. Honour
        # coverage over budget by default -- silently dropping rare windows is
        # the exact failure mode this script exists to prevent -- but say so
        # loudly, and let --strict_budget turn it into a hard error.
        info["binding_constraint"] = "rare_coverage_floor"
        if n_core > budget:
            info["budget_exceeded"] = True
            message = (
                f"rare-class core is {n_core:,} windows, which exceeds "
                f"--target_window_budget {budget:,}. Coverage floor "
                f"{args.rare_coverage_floor} is being honoured over the budget; "
                f"no common-only windows will be added. Lower "
                f"--rarity_quantile, lower --rare_coverage_floor, or raise the "
                f"budget to get a stratified (rather than rare-only) sample."
            )
            if args.strict_budget:
                raise SystemExit(f"ERROR: {message}")
            print(f"WARNING: {message}")
        return core, info

    n_common_slots = budget - n_core
    if args.common_ratio > 0:
        capped = int(args.common_ratio * n_core)
        if capped < n_common_slots:
            n_common_slots = capped
            info["binding_constraint"] = "common_ratio"
    n_common = int(min(n_common_slots, common_pool.size))
    if n_common < n_common_slots:
        info["binding_constraint"] = "common_pool_exhausted"

    chosen_common = rng.choice(common_pool, size=n_common, replace=False) if n_common else np.array([], dtype=int)

    mask = core.copy()
    mask[chosen_common] = True
    info["n_common_selected"] = n_common
    return mask, info


# ---------------------------------------------------------------------------
# Audit + output
# ---------------------------------------------------------------------------

def class_stats(counts: np.ndarray) -> dict:
    """Per-class window counts, bin counts, and their fractions."""
    n_windows = counts.shape[0]
    window_counts = (counts > 0).sum(axis=0)
    bin_counts = counts.sum(axis=0)
    total_bins = int(bin_counts.sum())
    return OrderedDict(
        (
            STATE_NAMES[c],
            {
                "windows": int(window_counts[c]),
                "window_frac": float(window_counts[c] / n_windows) if n_windows else 0.0,
                "bins": int(bin_counts[c]),
                "bin_frac": float(bin_counts[c] / total_bins) if total_bins else 0.0,
            },
        )
        for c in range(NUM_LABELS)
    )


def print_audit(before: dict, after: dict, rare: np.ndarray, metric_values: np.ndarray,
                args, info: dict, n_before: int, n_after: int) -> None:
    """Print the human-readable audit table."""
    rare_names = [STATE_NAMES[c] for c in rare]
    print()
    print("=" * 78)
    print("STRATIFICATION AUDIT")
    print("=" * 78)
    print(f"Windows before : {n_before:,}")
    print(f"Windows after  : {n_after:,}  ({100 * n_after / max(n_before, 1):.1f}% of train)")
    print(f"Rare classes   : {', '.join(rare_names)}")
    print(f"Rarity rule    : {args.rarity_metric}, "
          + (f"max_frac<{args.rarity_max_frac}" if args.rarity_max_frac is not None
             else f"bottom quantile {args.rarity_quantile}"))
    print(f"Coverage floor : {args.rare_coverage_floor}")
    print(f"Budget         : {args.target_window_budget:,} windows "
          f"(binding constraint: {info['binding_constraint']})")
    print(f"Seed           : {args.seed}")
    print()
    header = f"{'class':>14s} {'win before':>11s} {'win after':>10s} {'coverage':>9s} " \
             f"{'bin% before':>12s} {'bin% after':>11s}"
    print(header)
    print("-" * len(header))
    for c in range(NUM_LABELS):
        name = STATE_NAMES[c]
        b, a = before[name], after[name]
        coverage = a["windows"] / b["windows"] if b["windows"] else float("nan")
        flag = " *" if c in set(rare.tolist()) else "  "
        print(f"{name:>14s} {b['windows']:>11,} {a['windows']:>10,} "
              f"{coverage:>8.3f}{flag} {100 * b['bin_frac']:>11.4f}% {100 * a['bin_frac']:>10.4f}%")
    print("-" * len(header))
    print("  * = rare class (coverage floor applies)")
    print("=" * 78)


def write_shards(train_shards_dir: Path, output_dir: Path, index: dict,
                 mask: np.ndarray) -> dict:
    """Write the selected windows back out as per-chromosome Parquet shards.

    Reads one source shard at a time (each holds ~1,600 windows x 196,608 bp
    of sequence, a few hundred MB) so peak memory stays bounded.

    Returns:
        Mapping of output shard name -> row count.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("*.parquet"):
        stale.unlink()

    written = OrderedDict()
    for fi, name in enumerate(index["files"]):
        rows = index["row_idx"][mask & (index["file_idx"] == fi)]
        if rows.size == 0:
            continue
        df = pd.read_parquet(train_shards_dir / str(name))
        subset = df.iloc[np.sort(rows)].reset_index(drop=True)
        out_path = output_dir / str(name)
        subset.to_parquet(out_path, index=False)
        written[str(name)] = int(len(subset))
        print(f"  wrote {out_path.name}: {len(subset):,} windows")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a stratified, capped training sample (train split only)"
    )
    parser.add_argument("--train_shards_dir", type=str, required=True,
                        help="Directory of the full train_shards/*.parquet for one cell type")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Destination directory for the stratified train shards")
    parser.add_argument("--tag", type=str, default="",
                        help="Cell-type tag, recorded in the audit for traceability")
    parser.add_argument("--target_window_budget", type=int, default=10000,
                        help="Target number of training windows to select. One optimizer "
                             "step consumes gradient_accumulation_steps (10) windows.")
    parser.add_argument("--rarity_metric", type=str, default="window_frac",
                        choices=["window_frac", "bin_frac"],
                        help="How rarity is measured: fraction of windows containing the "
                             "class, or fraction of all bins belonging to it")
    parser.add_argument("--rarity_quantile", type=float, default=0.25,
                        help="Fraction of the 18 classes treated as rare, by ascending "
                             "metric. 0.25 -> bottom 4 classes.")
    parser.add_argument("--rarity_max_frac", type=float, default=None,
                        help="Override --rarity_quantile: every class whose metric is "
                             "below this threshold is rare")
    parser.add_argument("--rarity_presence_ceiling", type=float, default=0.5,
                        help="A class present in more than this fraction of windows is "
                             "never treated as rare under the quantile rule, however it "
                             "ranks. Guards against a near-ubiquitous class being crowned "
                             "rare and dragging the whole dataset in via the coverage floor.")
    parser.add_argument("--rare_coverage_floor", type=float, default=0.95,
                        help="Minimum fraction of each rare class's windows to include")
    parser.add_argument("--common_ratio", type=float, default=0.0,
                        help="Cap common-only windows at this multiple of the rare core. "
                             "0 (default) means the budget alone decides.")
    parser.add_argument("--strict_budget", action="store_true",
                        help="Error out instead of warning if the coverage floor forces "
                             "the sample past --target_window_budget")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for common-window sampling and greedy tie-breaking")
    parser.add_argument("--index_cache", type=str, default=None,
                        help="Path for the cached window index "
                             "(default: <output_dir>/window_index.npz)")
    parser.add_argument("--force_reindex", action="store_true",
                        help="Rebuild the window index even if a valid cache exists")
    parser.add_argument("--audit_json", type=str, default=None,
                        help="Path for the machine-readable audit "
                             "(default: <output_dir>/stratification_audit.json)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Compute and print the audit without writing any shards")
    args = parser.parse_args()

    train_shards_dir = Path(args.train_shards_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    index_cache = Path(args.index_cache) if args.index_cache else output_dir / "window_index.npz"
    audit_json = Path(args.audit_json) if args.audit_json else output_dir / "stratification_audit.json"

    # Unconditional full-configuration header (every run, default or not).
    print("=" * 78)
    print("build_stratified_sample.py configuration")
    print("=" * 78)
    for key, value in [
        ("tag", args.tag or "(unset)"),
        ("train_shards_dir", train_shards_dir),
        ("output_dir", output_dir),
        ("target_window_budget", args.target_window_budget),
        ("rarity_metric", args.rarity_metric),
        ("rarity_quantile", args.rarity_quantile),
        ("rarity_max_frac", args.rarity_max_frac),
        ("rarity_presence_ceiling", args.rarity_presence_ceiling),
        ("rare_coverage_floor", args.rare_coverage_floor),
        ("common_ratio", args.common_ratio or "(budget-driven)"),
        ("strict_budget", args.strict_budget),
        ("seed", args.seed),
        ("index_cache", index_cache),
        ("audit_json", audit_json),
        ("dry_run", args.dry_run),
    ]:
        print(f"  {key:<22s}: {value}")
    print("=" * 78)
    print()

    index = load_or_build_index(train_shards_dir, index_cache, args.force_reindex)
    counts = index["counts"]
    n_before = counts.shape[0]

    rare, metric_values = choose_rare_classes(
        counts, args.rarity_metric, args.rarity_quantile, args.rarity_max_frac,
        args.rarity_presence_ceiling,
    )
    rng = np.random.default_rng(args.seed)
    mask, info = select_windows(counts, rare, args, rng)
    n_after = int(mask.sum())

    before = class_stats(counts)
    after = class_stats(counts[mask])
    print_audit(before, after, rare, metric_values, args, info, n_before, n_after)

    written = {}
    if args.dry_run:
        print("\n--dry_run: no shards written.")
    else:
        print(f"\nWriting stratified shards to {output_dir} ...")
        written = write_shards(train_shards_dir, output_dir, index, mask)

    audit = {
        "tag": args.tag,
        "train_shards_dir": str(train_shards_dir),
        "output_dir": str(output_dir),
        "seed": args.seed,
        "config": {
            "target_window_budget": args.target_window_budget,
            "rarity_metric": args.rarity_metric,
            "rarity_quantile": args.rarity_quantile,
            "rarity_max_frac": args.rarity_max_frac,
            "rarity_presence_ceiling": args.rarity_presence_ceiling,
            "rare_coverage_floor": args.rare_coverage_floor,
            "common_ratio": args.common_ratio,
        },
        "rare_classes": [STATE_NAMES[c] for c in rare],
        "binding_constraint": info["binding_constraint"],
        "budget_exceeded": info["budget_exceeded"],
        "windows_before": n_before,
        "windows_after": n_after,
        "rare_coverage_achieved": {
            STATE_NAMES[c]: (
                float(after[STATE_NAMES[c]]["windows"] / before[STATE_NAMES[c]]["windows"])
                if before[STATE_NAMES[c]]["windows"] else None
            )
            for c in rare
        },
        "class_stats_before": before,
        "class_stats_after": after,
        "shards_written": written,
    }
    if not args.dry_run:
        audit_json.parent.mkdir(parents=True, exist_ok=True)
        audit_json.write_text(json.dumps(audit, indent=2))
        print(f"\nAudit written to {audit_json}")
        total_written = sum(written.values())
        # The audit is only useful if it matches what actually landed on disk.
        if total_written != n_after:
            raise SystemExit(
                f"ERROR: audit says {n_after:,} windows selected but "
                f"{total_written:,} rows were written -- refusing to leave an "
                f"inconsistent sample on disk."
            )
        print(f"Verified: {total_written:,} rows written across "
              f"{len(written)} shard(s), matching the audit.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Sanity checks for the stratified-sampling and shuffled multi-epoch changes.

Run with the `luke` conda env active:

    python automated_pipeline/tests/sanity_checks.py

No pytest dependency (it is not installed in the `luke` env); each check is a
plain function that raises AssertionError on failure. Everything runs on tiny
synthetic shards in a temp directory -- no GPU, no real data, a few seconds.

Covers the three things most likely to be silently wrong:
  1. The stratification audit log agrees with what actually landed on disk,
     and the rare-class coverage floor is genuinely met.
  2. Shard/row order really does change epoch-to-epoch and seed-to-seed --
     including through a DataLoader configured the way finetune_enformer.py
     configures it, which is where per-epoch reshuffling was silently dead.
  3. The extracted metrics module reproduces the confusion-matrix arithmetic
     the standalone evaluator used before the extraction.

Where to run it: the Hoffman2 *login* node caps address space at 4 GB
(``ulimit -v``, hard), which is not enough to import torch at all. The two
shuffling checks therefore report SKIPPED there and need a compute node:

    qrsh -l h_rt=1:00:00,h_data=8G
    python automated_pipeline/tests/sanity_checks.py

The stratification and metrics checks are pure pandas/numpy and run anywhere.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent.parent
PIPELINE = REPO / "automated_pipeline"
for p in (str(REPO), str(REPO / "playground")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_metrics():
    """Load templates/metrics.py by path, bypassing the torch-heavy package __init__."""
    spec = importlib.util.spec_from_file_location(
        "_enformer_metrics", REPO / "templates" / "metrics.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_metrics = _load_metrics()
STATE_NAMES = _metrics.STATE_NAMES
compute_metrics = _metrics.compute_metrics
new_confusion = _metrics.new_confusion
update_confusion = _metrics.update_confusion


class SkipCheck(Exception):
    """Raised when a check cannot run in this environment."""


def _require_torch():
    """Import torch and the dataset class, or skip with the reason why."""
    try:
        import torch  # noqa: F401
        from torch.utils.data import DataLoader
        from templates.enformer_dataset import ShardedChromatinDataset
    except (ImportError, OSError) as exc:
        raise SkipCheck(
            f"torch unavailable in this environment ({exc}); run on a compute "
            f"node -- the login node's 4 GB ulimit -v cannot map torch"
        ) from exc
    return DataLoader, ShardedChromatinDataset

NUM_LABELS = 18
BINS = 896
_ID_CHARS = "ACGT"


# ---------------------------------------------------------------------------
# Synthetic shard helpers
# ---------------------------------------------------------------------------

def _encode_id(i: int, width: int = 6) -> str:
    """Encode a row id as a DNA string so it survives the dataset's encoding."""
    chars = []
    for _ in range(width):
        chars.append(_ID_CHARS[i % 4])
        i //= 4
    return "".join(chars)


def _decode_id(tensor, width: int = 6) -> int:
    """Recover the row id from an encoded sequence tensor."""
    value = 0
    for pos in range(width - 1, -1, -1):
        value = value * 4 + int(tensor[pos])
    return value


# Synthetic class composition, mirroring the real data's shape: a dominant
# majority state, a few common states, and a rarity gradient at the bottom.
# Each entry is (class, fraction of windows containing it). Deliberately free
# of ties near the bottom so the quantile rule has an unambiguous rare set.
_COMPOSITION = [
    (18, 1.00), (6, 0.90), (17, 0.70), (11, 0.55), (5, 0.45),
    (16, 0.30), (13, 0.24), (9, 0.20),
    (14, 0.16), (12, 0.12), (7, 0.08), (15, 0.04),
]
RARE_BY_DESIGN = [15, 7, 12, 14]  # the four least common, in ascending order


def make_shards(directory: Path, n_shards: int = 4, rows_per_shard: int = 25) -> int:
    """Write synthetic parquet shards with a controlled class composition."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    total = n_shards * rows_per_shard

    # Deterministically assign which windows carry which class, so the
    # per-class window counts are exactly the intended fractions.
    membership = {}
    for cls, frac in _COMPOSITION:
        k = int(round(frac * total))
        membership[cls] = set(rng.choice(total, size=k, replace=False).tolist())

    row_id = 0
    for s in range(n_shards):
        records = []
        for _ in range(rows_per_shard):
            labels = np.full(BINS, 18, dtype=np.int64)
            for cls, _frac in _COMPOSITION:
                if cls == 18 or row_id not in membership[cls]:
                    continue
                # Rarer classes also occupy fewer bins where they do appear.
                size = 40 if cls in (6, 17, 11, 5) else 4
                labels[rng.choice(BINS, size=size, replace=False)] = cls
            records.append({
                "chrom": f"chr{s + 1}",
                "start": row_id * 1000,
                "sequence": _encode_id(row_id) + "A" * 120,
                "labels": labels.tolist(),
            })
            row_id += 1
        pd.DataFrame(records).to_parquet(directory / f"train_chr{s + 1}.parquet", index=False)
    return row_id


def _row_count(path: Path) -> int:
    """Row count straight from the Parquet footer -- reads no column data.

    Deliberately avoids pandas/pyarrow's dataset scanner: on the login node
    (1 GB RSS / 4 GB VA cap) the scanner's thread pool can fail to allocate
    even for a tiny file, and this test must stay runnable there.
    """
    return pq.ParquetFile(path).metadata.num_rows


def _read_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read specific columns via ParquetFile, bypassing the dataset scanner."""
    return pq.ParquetFile(path).read(columns=columns).to_pandas()


def _order(source, epoch: int | None = None) -> list[int]:
    """Return the row ids yielded, in order (accepts a Dataset or a DataLoader)."""
    if hasattr(source, "dataset"):  # DataLoader
        if epoch is not None:
            source.dataset.set_epoch(epoch)
        return [_decode_id(seq) for batch, _ in source for seq in batch]
    if epoch is not None:
        source.set_epoch(epoch)
    return [_decode_id(seq) for seq, _ in source]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_audit_matches_disk(tmp: Path) -> None:
    """The audit log must describe the sample that actually landed on disk."""
    train_dir = tmp / "train_shards"
    out_dir = tmp / "train_shards_stratified"
    total = make_shards(train_dir)

    budget = 60
    floor = 0.95
    result = subprocess.run(
        [sys.executable, str(PIPELINE / "build_stratified_sample.py"),
         "--train_shards_dir", str(train_dir),
         "--output_dir", str(out_dir),
         "--tag", "SYNTHETIC",
         "--target_window_budget", str(budget),
         "--rarity_quantile", "0.25",
         "--rare_coverage_floor", str(floor),
         "--seed", "7"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"build_stratified_sample.py failed:\n{result.stdout}\n{result.stderr}"

    audit = json.loads((out_dir / "stratification_audit.json").read_text())

    # The rare set must be derived from the data, not hardcoded: it should
    # come out as the four least common classes we actually built in.
    from templates.metrics import STATE_NAMES as _NAMES
    expected_rare = sorted(_NAMES[c - 1] for c in RARE_BY_DESIGN)
    assert sorted(audit["rare_classes"]) == expected_rare, (
        f"derived rare set {sorted(audit['rare_classes'])} != by-design {expected_rare}"
    )

    actual_rows = sum(_row_count(f) for f in sorted(out_dir.glob("*.parquet")))
    assert audit["windows_before"] == total, (
        f"audit says {audit['windows_before']} input windows, made {total}"
    )
    assert audit["windows_after"] == actual_rows, (
        f"audit claims {audit['windows_after']} selected but {actual_rows} rows on disk"
    )
    assert actual_rows <= budget, f"selected {actual_rows} windows, over budget {budget}"

    # Every rare class must hit the coverage floor, and the audit's own
    # per-class "after" counts must match a recount of the written shards.
    recount = np.zeros(NUM_LABELS + 1, dtype=np.int64)
    for f in sorted(out_dir.glob("*.parquet")):
        for labels in _read_columns(f, ["labels"])["labels"].to_numpy():
            recount[np.unique(np.asarray(labels))] += 1

    from templates.metrics import STATE_NAMES
    for cls_name, coverage in audit["rare_coverage_achieved"].items():
        assert coverage >= floor - 1e-9, f"{cls_name} coverage {coverage} below floor {floor}"
        c = STATE_NAMES.index(cls_name)
        assert audit["class_stats_after"][cls_name]["windows"] == recount[c + 1], (
            f"{cls_name}: audit says {audit['class_stats_after'][cls_name]['windows']} "
            f"windows, recount says {recount[c + 1]}"
        )

    assert audit["seed"] == 7, "seed not recorded in the audit"
    print(f"  audit matches disk: {actual_rows} windows, rare classes "
          f"{audit['rare_classes']}, coverage "
          f"{ {k: round(v, 3) for k, v in audit['rare_coverage_achieved'].items()} }")


def check_stratification_is_reproducible(tmp: Path) -> None:
    """The same seed must select the same windows; a different seed must not."""
    train_dir = tmp / "train_shards"
    outs = {}
    for name, seed in [("a", 11), ("b", 11), ("c", 12)]:
        out_dir = tmp / f"strat_{name}"
        subprocess.run(
            [sys.executable, str(PIPELINE / "build_stratified_sample.py"),
             "--train_shards_dir", str(train_dir), "--output_dir", str(out_dir),
             "--target_window_budget", "60", "--rarity_quantile", "0.25",
             "--seed", str(seed)],
            capture_output=True, text=True, check=True,
        )
        starts = sorted(
            int(v)
            for f in sorted(out_dir.glob("*.parquet"))
            for v in _read_columns(f, ["start"])["start"]
        )
        outs[name] = starts

    assert outs["a"] == outs["b"], "same seed produced a different sample"
    assert outs["a"] != outs["c"], "different seeds produced an identical sample"
    print("  stratification reproducible under a fixed seed, varies across seeds")


def check_shuffle_varies_per_epoch(tmp: Path) -> None:
    """Order must change epoch-to-epoch and seed-to-seed, and be reproducible."""
    _, ShardedChromatinDataset = _require_torch()
    train_dir = tmp / "train_shards"

    ds = ShardedChromatinDataset(train_dir, shuffle=True, shuffle_buffer_size=16, seed=42)
    e1, e2, e3 = _order(ds, 1), _order(ds, 2), _order(ds, 3)
    assert e1 != e2 and e2 != e3, "epoch order did not change between epochs"
    assert sorted(e1) == sorted(e2), "epochs did not cover the same windows"

    again = _order(ShardedChromatinDataset(train_dir, shuffle=True, shuffle_buffer_size=16, seed=42), 1)
    assert again == e1, "same seed + epoch was not reproducible"

    other = _order(ShardedChromatinDataset(train_dir, shuffle=True, shuffle_buffer_size=16, seed=99), 1)
    assert other != e1, "different seeds produced identical order"

    unshuffled = _order(ShardedChromatinDataset(train_dir, shuffle=False), 1)
    assert unshuffled == sorted(unshuffled), "unshuffled order was not the natural shard order"
    print(f"  dataset order varies per epoch and per seed, reproducible for a fixed (seed, epoch)")


def check_dataloader_epoch_shuffle(tmp: Path) -> None:
    """Regression guard for the persistent-workers bug.

    With persistent_workers=True the workers keep their own copy of the
    dataset and never observe set_epoch(), so every epoch replays the same
    order. finetune_enformer.py must therefore disable persistent_workers
    whenever shuffling is on -- this check fails if that regresses.
    """
    DataLoader, ShardedChromatinDataset = _require_torch()
    train_dir = tmp / "train_shards"

    def loader(persistent: bool) -> DataLoader:
        ds = ShardedChromatinDataset(train_dir, shuffle=True, shuffle_buffer_size=16, seed=42)
        return DataLoader(ds, batch_size=2, num_workers=2, prefetch_factor=2,
                          persistent_workers=persistent)

    good = loader(False)
    g1, g2 = _order(good, 1), _order(good, 2)
    assert g1 != g2, (
        "per-epoch reshuffling is dead through the DataLoader: check that "
        "finetune_enformer.py sets persistent_workers=not args.shuffle_shards"
    )

    stale = loader(True)
    s1, s2 = _order(stale, 1), _order(stale, 2)
    assert s1 == s2, (
        "expected persistent workers to replay a stale epoch order; if this "
        "now varies, PyTorch changed behaviour and the workaround can be revisited"
    )
    print("  DataLoader reshuffles per epoch without persistent workers "
          "(and demonstrably does not with them)")


def _tiny_multitask_model(tags):
    """Build EnformerMultiCellType with a stand-in trunk (no 250M download)."""
    import torch
    import torch.nn as nn
    from templates.enformer_multitask import EnformerMultiCellType

    class TinyTrunk(nn.Module):
        """Stands in for Enformer: [B, L] ids -> [B, 896, 3072] embeddings."""

        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(5, 3072)

        def forward(self, input_ids, return_only_embeddings=True):
            return self.embed(input_ids[:, :896])

    return EnformerMultiCellType(cell_type_tags=tags, trunk=TinyTrunk()), torch


def check_multitask_gradient_routing() -> None:
    """Trunk must get gradient every step; only the active head's may change."""
    _require_torch()
    tags = ["IHECRE00000002", "IHECRE00000004"]
    model, torch = _tiny_multitask_model(tags)

    def one_step(tag_indices):
        model.zero_grad(set_to_none=True)
        inputs = torch.randint(0, 5, (len(tag_indices), 896))
        labels = torch.randint(0, 18, (len(tag_indices), 896))
        tag_t = torch.tensor(tag_indices, dtype=torch.long)
        logits = model(inputs, tag_t)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
        )
        loss.backward()

    def grad_norm(module):
        total = 0.0
        for p in module.parameters():
            if p.grad is not None:
                total += float(p.grad.abs().sum())
        return total

    # A step belonging only to cell type 0.
    one_step([0])
    assert grad_norm(model.enformer) > 0, "shared trunk received no gradient"
    assert grad_norm(model.heads[tags[0]]) > 0, "active head received no gradient"
    assert grad_norm(model.heads[tags[1]]) == 0, (
        "inactive head received gradient on another cell type's step"
    )

    # And symmetrically for cell type 1.
    one_step([1])
    assert grad_norm(model.enformer) > 0, "shared trunk received no gradient"
    assert grad_norm(model.heads[tags[1]]) > 0, "active head received no gradient"
    assert grad_norm(model.heads[tags[0]]) == 0, (
        "inactive head received gradient on another cell type's step"
    )

    # A mixed batch must reach both heads and the trunk.
    one_step([0, 1])
    assert grad_norm(model.enformer) > 0
    assert grad_norm(model.heads[tags[0]]) > 0 and grad_norm(model.heads[tags[1]]) > 0, (
        "a mixed-cell-type batch must deliver gradient to both heads"
    )

    # After an actual optimizer step on cell type 0 only, cell type 1's head
    # weights must be bit-identical.
    before = {t: model.heads[t].weight.detach().clone() for t in tags}
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model.zero_grad(set_to_none=True)
    one_step([0])
    opt.step()
    assert not torch.equal(model.heads[tags[0]].weight, before[tags[0]]), (
        "active head's weights did not change after an optimizer step"
    )
    assert torch.equal(model.heads[tags[1]].weight, before[tags[1]]), (
        "inactive head's weights changed on another cell type's step"
    )
    print("  trunk gets gradient every step; only the routed head's params move")


def check_multitask_routing_is_correct() -> None:
    """Each row must be scored by its own cell type's head, in input order."""
    _require_torch()
    tags = ["A", "B"]
    model, torch = _tiny_multitask_model(tags)

    # Make the two heads trivially distinguishable.
    with torch.no_grad():
        model.heads["A"].weight.fill_(0.0); model.heads["A"].bias.fill_(1.0)
        model.heads["B"].weight.fill_(0.0); model.heads["B"].bias.fill_(-1.0)

    inputs = torch.randint(0, 5, (4, 896))
    # Deliberately interleaved and not sorted, to catch a routing bug that
    # writes groups back in the wrong row positions.
    tag_t = torch.tensor([1, 0, 0, 1], dtype=torch.long)
    with torch.no_grad():
        logits = model(inputs, tag_t)

    expected = torch.tensor([-1.0, 1.0, 1.0, -1.0])
    got = logits[:, 0, 0]
    assert torch.allclose(got, expected), (
        f"rows were routed to the wrong heads: got {got.tolist()}, expected {expected.tolist()}"
    )
    print("  mixed-batch rows are routed to their own head and kept in input order")


def check_multitask_checkpoint_shape(tmp: Path) -> None:
    """Split checkpoints must round-trip into the single-file layout."""
    _require_torch()
    tags = ["IHECRE00000002", "IHECRE00000004"]
    model, torch = _tiny_multitask_model(tags)

    out = tmp / "multitask_ckpt"
    model.save_split_checkpoint(out, extra={"epoch": 1})

    assert (out / "trunk.pt").exists(), "trunk.pt missing"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["cell_type_tags"] == tags
    for tag in tags:
        head_file = out / f"head_{tag}.pt"
        assert head_file.exists(), f"{head_file.name} missing"
        # The head must be small -- that is the whole point of splitting.
        assert head_file.stat().st_size < 1_000_000, (
            f"{head_file.name} is {head_file.stat().st_size} bytes; expected a small head"
        )

    # The monolithic export must use exactly the key names
    # EnformerForSequenceClassification.load_state_dict expects.
    state = model.monolithic_state_dict(tags[0])
    assert "classifier.weight" in state and "classifier.bias" in state, (
        "monolithic export is missing the classifier keys"
    )
    trunk_keys = [k for k in state if k.startswith("enformer.")]
    assert len(trunk_keys) == len(model.enformer.state_dict()), (
        "monolithic export dropped trunk parameters"
    )
    assert torch.equal(state["classifier.bias"], model.heads[tags[0]].bias), (
        "monolithic export took the wrong cell type's head"
    )
    print(f"  split checkpoint: trunk + {len(tags)} small heads; monolithic export keys match")


def check_multitask_stream_interleaves(tmp: Path) -> None:
    """The combined stream must interleave cell types, not train one at a time."""
    _, ShardedChromatinDataset = _require_torch()
    from templates.enformer_dataset import MultiCellTypeChromatinDataset

    dirs = {}
    for tag in ("CELLA", "CELLB"):
        d = tmp / f"mt_{tag}"
        make_shards(d, n_shards=3, rows_per_shard=20)
        dirs[tag] = d

    ds = MultiCellTypeChromatinDataset(dirs, shuffle=True, shuffle_buffer_size=64, seed=42)
    assert len(ds) == 120, f"expected 120 windows across both cell types, got {len(ds)}"
    assert ds.windows_per_cell_type() == {"CELLA": 60, "CELLB": 60}

    def tag_sequence(epoch):
        # Stream rather than materialize: each row carries a 196,608-element
        # sequence tensor (~1.5 MB), so listing the dataset would hold ~190 MB
        # for a count we discard immediately.
        ds.set_epoch(epoch)
        return [int(tag) for _, _, tag in ds]

    e1 = tag_sequence(1)
    e2 = tag_sequence(2)

    assert sorted(e1) == sorted(e2) and len(e1) == 120, "epochs did not cover the same windows"

    # Count adjacent switches between cell types. Concatenated (not
    # interleaved) streams would have exactly 1; a well-mixed stream has many.
    switches = sum(1 for a, b in zip(e1, e1[1:]) if a != b)
    assert switches > 20, (
        f"only {switches} cell-type switches in 120 windows -- the stream looks "
        f"concatenated rather than interleaved"
    )
    assert e1 != e2, "multitask stream order did not change between epochs"
    print(f"  multitask stream interleaves ({switches} cell-type switches / 120 windows) "
          f"and reshuffles per epoch")


def check_metrics() -> None:
    """The vectorized confusion update and metrics must match a naive loop."""
    rng = np.random.default_rng(3)
    labels = rng.integers(0, NUM_LABELS, size=5000)
    preds = np.where(rng.random(5000) < 0.6, labels, rng.integers(0, NUM_LABELS, size=5000))

    fast = new_confusion()
    update_confusion(fast, labels, preds)

    naive = np.zeros((NUM_LABELS, NUM_LABELS), dtype=np.int64)
    for t, p in zip(labels, preds):
        naive[t, p] += 1
    assert np.array_equal(fast, naive), "vectorized confusion update disagrees with the loop"

    metrics = compute_metrics(fast)
    expected_overall = np.diag(naive).sum() / naive.sum()
    assert abs(metrics["overall_acc"] - expected_overall) < 1e-12

    per_class = np.diag(naive) / naive.sum(axis=1)
    assert abs(metrics["balanced_acc"] - per_class.mean()) < 1e-12

    # A class with no true samples must be excluded from balanced accuracy,
    # not counted as 0 -- otherwise a missing class silently drags it down.
    sparse = new_confusion()
    update_confusion(sparse, np.array([0, 0, 1]), np.array([0, 0, 1]))
    assert abs(compute_metrics(sparse)["balanced_acc"] - 1.0) < 1e-12, (
        "absent classes must be excluded from balanced accuracy"
    )
    print("  metrics: vectorized confusion == naive loop; absent classes excluded")


def main() -> int:
    passed = failed = skipped = 0
    with tempfile.TemporaryDirectory(prefix="enformer_sanity_") as tmpdir:
        tmp = Path(tmpdir)
        for name, fn in [
            ("stratified audit matches disk", lambda: check_audit_matches_disk(tmp)),
            ("stratification reproducibility", lambda: check_stratification_is_reproducible(tmp)),
            ("metrics arithmetic", check_metrics),
            ("per-epoch / per-seed shuffling", lambda: check_shuffle_varies_per_epoch(tmp)),
            ("DataLoader epoch shuffling", lambda: check_dataloader_epoch_shuffle(tmp)),
            ("multitask gradient routing", check_multitask_gradient_routing),
            ("multitask head routing order", check_multitask_routing_is_correct),
            ("multitask checkpoint shape", lambda: check_multitask_checkpoint_shape(tmp)),
            ("multitask stream interleaving", lambda: check_multitask_stream_interleaves(tmp)),
        ]:
            print(f"\n[ RUN  ] {name}")
            try:
                fn()
            except SkipCheck as exc:
                print(f"[ SKIP ] {name}: {exc}")
                skipped += 1
            except MemoryError as exc:
                # On the login node, torch + pyarrow together exceed the 4 GB
                # ulimit -v / 1 GB RSS cap. That is an environment limit, not a
                # failing check -- report it as such rather than as a defect.
                print(f"[ SKIP ] {name}: out of memory in this environment "
                      f"({type(exc).__name__}: {exc}); run on a compute node")
                skipped += 1
            except Exception as exc:  # pyarrow raises its own ArrowMemoryError
                if "ArrowMemoryError" in type(exc).__name__ or "malloc" in str(exc):
                    print(f"[ SKIP ] {name}: out of memory in this environment "
                          f"({exc}); run on a compute node")
                    skipped += 1
                else:
                    raise
            except AssertionError as exc:
                print(f"[ FAIL ] {name}: {exc}")
                failed += 1
            else:
                print(f"[  OK  ] {name}")
                passed += 1

    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    if skipped:
        print("Skipped checks need a compute node (qrsh -l h_rt=1:00:00,h_data=8G).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

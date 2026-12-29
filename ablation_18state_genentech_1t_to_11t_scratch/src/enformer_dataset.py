
from torch.utils.data import IterableDataset, get_worker_info
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
import random
import torch


# Vectorized nucleotide -> id lookup table (A=0, C=1, G=2, T=3, everything else/N=4).
# Built once at import time; indexing this with a uint8 byte array replaces the
# per-character Python loop that used to run once per 196,608bp sequence.
_NUC_LOOKUP = np.full(256, 4, dtype=np.int64)
for _i, _ch in enumerate("ACGT"):
    _NUC_LOOKUP[ord(_ch)] = _i


def _shuffled(iterator, buffer_size: int, rng: random.Random):
    """Streaming (reservoir-style) shuffle over an iterator.

    Keeps a fixed-size buffer, yields a random element from it and replaces
    it with the next item each time the buffer is full. This gives good
    randomization across shard boundaries without materializing the whole
    dataset in memory, which a plain `random.shuffle` would require for an
    IterableDataset streaming from disk.

    Args:
        iterator: Source iterator to shuffle.
        buffer_size: Number of items to hold in the shuffle buffer.
        rng: Seeded ``random.Random`` instance for reproducibility.
    """
    if buffer_size <= 1:
        yield from iterator
        return

    buffer = []
    for item in iterator:
        if len(buffer) < buffer_size:
            buffer.append(item)
            continue
        idx = rng.randrange(buffer_size)
        yield buffer[idx]
        buffer[idx] = item

    rng.shuffle(buffer)
    yield from buffer


def encode_row(seq, labels, target_len: int = 196608) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized encoding of one (sequence, labels) row.

    Replaces the old per-character Python loop with a single numpy
    fancy-index lookup, which is the dominant CPU cost per sample at
    196,608bp/sequence.

    Args:
        seq: DNA sequence string.
        labels: Per-bin ChromHMM states, 1-indexed. Length 1536 is cropped to
            the central 896 bins that Enformer actually predicts.
        target_len: Input width to pad/truncate the sequence to.

    Returns:
        ``(sequence_ids, labels)`` where labels are 0-indexed for PyTorch.
    """
    seq = str(seq).upper()
    seq_bytes = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    mapped = _NUC_LOOKUP[seq_bytes]
    tensor_seq = torch.from_numpy(mapped)

    # Labels are stored as numpy arrays (from data.py extract_long_sequences)
    # with length 1536 and values 1-18 (1-indexed ChromHMM states).
    # Enformer crops 320 bins from start and 320 from end -> 896 bins.
    # PyTorch expects labels in range [0, num_classes-1], so subtract 1.
    if hasattr(labels, '__len__'):
        if len(labels) == 1536:
            labels = labels[320:-320]  # Crop to 896 bins
        label_tensors = torch.tensor(labels, dtype=torch.long) - 1
    else:  # Fallback: single label
        label_tensors = torch.tensor(int(labels) - 1, dtype=torch.long)

    if len(tensor_seq) < target_len:
        pad_size = target_len - len(tensor_seq)
        tensor_seq = torch.nn.functional.pad(tensor_seq, (0, pad_size), value=4)
    else:
        tensor_seq = tensor_seq[:target_len]

    return tensor_seq, label_tensors


def _read_shard(file_path):
    """Read one shard, normalising the sequence/label column names."""
    df = pd.read_parquet(file_path)
    if 'sequence' in df.columns:
        df = df.rename(columns={"sequence": "seq"})
    if 'labels' not in df.columns and 'label' in df.columns:
        df = df.rename(columns={"label": "labels"})
    return df.dropna(subset=['seq', 'labels'])


class ShardedChromatinDataset(IterableDataset):
    """Streams data from a directory of sharded Parquet files to save memory.

    Yields sequence tensors and labels directly.

    Args:
        data_dir: Path to directory containing ``*.parquet`` shard files.
        shuffle: If True, shuffle shard (file) order every epoch and apply a
            streaming shuffle buffer across rows, so a step-capped run still
            gets uniform coverage across chromosomes instead of always
            starting from ``chr1``/``chr10``/... in glob-sorted order.
        shuffle_buffer_size: Number of rows to hold in the streaming shuffle
            buffer. Larger values mix more shards together at the cost of
            memory; only used when ``shuffle=True``.
        seed: Base seed for shard-order and buffer shuffling. Combined with
            the current epoch (see ``set_epoch``) so each epoch gets a
            different, reproducible shuffle.
    """
    def __init__(
        self,
        data_dir: Path,
        *,
        shuffle: bool = False,
        shuffle_buffer_size: int = 2000,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.files = sorted(list(self.data_dir.glob("*.parquet")))
        if not self.files and self.data_dir.parent.exists():
            print(f"Warning: No parquet files found in {self.data_dir}, using parent {self.data_dir.parent}")
            self.files = sorted(list(self.data_dir.parent.glob("*.parquet")))
        if not self.files:
            print(f"Warning: No parquet files found in {self.data_dir}")
        self._length = None

        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self._epoch = 0

        self.target_len = 196608
        self.target_bins = 896  # Enformer crops 320 from each end of 1536 bins

    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch so shard/row shuffling differs each epoch.

        Call this once per epoch (e.g. from the training loop) before
        iterating; it is a no-op if ``shuffle=False``.
        """
        self._epoch = epoch

    def __len__(self):
        if self._length is None:
            self._length = sum(len(_read_shard(f)) for f in self.files)
        return self._length

    def _encode(self, seq, labels) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized encoding of one (sequence, labels) row.

        Delegates to the module-level ``encode_row`` so the multi-cell-type
        dataset encodes identically -- the two must not drift apart, or a
        multitask run would silently see differently-cropped labels from a
        single-cell-type run over the same shards.
        """
        return encode_row(seq, labels, target_len=self.target_len)

    def _row_iterator(self, files):
        for file_path in files:
            df = _read_shard(file_path)

            # zip() over raw numpy arrays avoids the per-row Series boxing
            # that `df.iterrows()` does, which was the other major hot spot.
            for seq, labels in zip(df['seq'].to_numpy(), df['labels'].to_numpy()):
                yield self._encode(seq, labels)

    def __iter__(self):
        files = list(self.files)

        if self.shuffle:
            order_rng = random.Random(self.seed + self._epoch)
            order_rng.shuffle(files)

        # Multi-worker DataLoader support: without this, every worker would
        # independently iterate the *same* full file list and each epoch
        # would silently repeat num_workers times. Splitting shards
        # round-robin across workers keeps each epoch's coverage correct.
        worker_info = get_worker_info()
        if worker_info is not None:
            files = files[worker_info.id::worker_info.num_workers]

        row_iter = self._row_iterator(files)

        if self.shuffle:
            buffer_rng = random.Random(self.seed + self._epoch + 1)
            yield from _shuffled(row_iter, self.shuffle_buffer_size, buffer_rng)
        else:
            yield from row_iter

    @staticmethod
    def compute_class_weights(data_dir: Path, num_labels: int = 18):
        """Compute normalized inverse-frequency class weights from the dataset.

        Scans the dataset to compute class counts, and returns normalized weights
        inversely proportional to class frequencies to handle extreme imbalances.

        Args:
            data_dir: Path to directory containing ``*.parquet`` shard files.
            num_labels: Number of chromatin state classes.

        Returns:
            Tensor of shape ``(num_labels,)`` with normalized class weights.
        """
        print("Computing class weights from dataset...")
        files = list(data_dir.glob("*.parquet"))

        if not files and data_dir.parent.exists():
            files = list(data_dir.parent.glob("*.parquet"))

        counts = torch.zeros(num_labels, dtype=torch.float64)

        for file_path in files:
            # Project to just the label column. Reading the whole file would
            # pull every 196,608bp `sequence` string as well -- several GB per
            # cell type -- for a count that never looks at them. Falls back to
            # a full read if the schema can't be inspected. The arithmetic
            # below is unchanged, so weights stay comparable with earlier runs.
            try:
                available = set(pq.ParquetFile(file_path).schema.names)
                wanted = [c for c in ("labels", "state", "label") if c in available]
                df = pd.read_parquet(file_path, columns=wanted) if wanted else pd.read_parquet(file_path)
            except Exception:
                df = pd.read_parquet(file_path)
            col_name = "labels" if "labels" in df.columns else ("state" if "state" in df.columns else "label")

            if 'labels' in df.columns:
                import numpy as np
                # Flatten lists of labels
                all_labels = np.concatenate(df['labels'].values)
                values = pd.Series(all_labels)
            elif not pd.api.types.is_numeric_dtype(df[col_name]):
                # Fallback legacy extraction
                values = df[col_name].astype(str).str.extract(r'(\d+)', expand=False).fillna(0).astype(int)
            else:
                values = df[col_name]

            freqs = values.value_counts()
            for idx, count in freqs.items():
                # ChromHMM states are 1-indexed (1-18), but arrays are 0-indexed (0-17)
                if 1 <= idx <= num_labels:
                    counts[idx - 1] += count

        # Calculate inverse frequencies
        # Add a small epsilon to avoid division by zero for completely missing classes
        total = counts.sum()
        if total == 0:
            return torch.ones(num_labels)

        weights = total / (num_labels * (counts + 1e-5))

        # Normalize weights so they don't artificially blow up the learning rate
        weights = weights / weights.sum() * num_labels
        return weights

    def get_class_weights(self, num_labels: int = 18):
        if self._length is None:
            self.__len__()  # Trigger length calculation and caching
        return self.compute_class_weights(self.data_dir, num_labels=num_labels)


class MultiCellTypeChromatinDataset(IterableDataset):
    """Interleaves several cell types' shards into one shuffled stream.

    Yields ``(sequence, labels, cell_type_index)`` triples. The cell-type index
    is what the multitask trainer uses to route each window through the right
    per-cell-type head and to pick that cell type's own class weights.

    Interleaving is done at two levels, both reseeded every epoch:
      * the combined ``(cell_type, shard)`` list is shuffled, so shards from
        different cell types are visited in mixed order; and
      * the streaming shuffle buffer mixes rows *across* shard boundaries,
        which is what actually interleaves cell types within a window of the
        stream rather than training on one cell type at a time.

    Args:
        data_dirs: Mapping of cell-type tag -> directory of ``*.parquet``
            training shards for that cell type (typically each one's
            stratified sample).
        shuffle: Shuffle shard order and apply the row-level shuffle buffer.
        shuffle_buffer_size: Rows held in the streaming shuffle buffer. This
            needs to be comfortably larger than a single shard's row count for
            cell types to actually interleave.
        seed: Base seed, combined with the epoch set via ``set_epoch``.
    """

    def __init__(
        self,
        data_dirs: dict,
        *,
        shuffle: bool = True,
        shuffle_buffer_size: int = 2000,
        seed: int = 42,
    ):
        self.cell_type_tags = list(data_dirs.keys())
        self.tag_to_index = {tag: i for i, tag in enumerate(self.cell_type_tags)}
        self.data_dirs = {tag: Path(d) for tag, d in data_dirs.items()}

        self.entries: list[tuple[int, Path]] = []
        for tag in self.cell_type_tags:
            files = sorted(self.data_dirs[tag].glob("*.parquet"))
            if not files:
                print(f"Warning: no parquet files found for cell type {tag} "
                      f"in {self.data_dirs[tag]}")
            self.entries.extend((self.tag_to_index[tag], f) for f in files)

        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self._epoch = 0
        self._length = None
        self._counts_per_tag = None

        self.target_len = 196608
        self.target_bins = 896

    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch so shard/row shuffling differs each epoch."""
        self._epoch = epoch

    def __len__(self):
        if self._length is None:
            self._length = sum(self.windows_per_cell_type().values())
        return self._length

    def windows_per_cell_type(self) -> dict:
        """Row counts per cell-type tag, for the run header and LR schedule.

        Counted from each Parquet file's footer rather than by reading it: a
        full read would pull every 196,608bp sequence string (several GB) just
        to learn how many rows there are. Cached, because both the run header
        and the LR-schedule sizing ask for it.
        """
        if self._counts_per_tag is None:
            counts = {tag: 0 for tag in self.cell_type_tags}
            for tag_idx, path in self.entries:
                counts[self.cell_type_tags[tag_idx]] += pq.ParquetFile(path).metadata.num_rows
            self._counts_per_tag = counts
        return dict(self._counts_per_tag)

    def _row_iterator(self, entries):
        for tag_idx, file_path in entries:
            df = _read_shard(file_path)
            tag_tensor = torch.tensor(tag_idx, dtype=torch.long)
            for seq, labels in zip(df['seq'].to_numpy(), df['labels'].to_numpy()):
                sequence, label_tensor = encode_row(seq, labels, target_len=self.target_len)
                yield sequence, label_tensor, tag_tensor

    def __iter__(self):
        entries = list(self.entries)

        if self.shuffle:
            order_rng = random.Random(self.seed + self._epoch)
            order_rng.shuffle(entries)

        # Same round-robin worker split as ShardedChromatinDataset: without
        # it every worker would replay the full list and each epoch would
        # silently repeat num_workers times.
        worker_info = get_worker_info()
        if worker_info is not None:
            entries = entries[worker_info.id::worker_info.num_workers]

        row_iter = self._row_iterator(entries)

        if self.shuffle:
            buffer_rng = random.Random(self.seed + self._epoch + 1)
            yield from _shuffled(row_iter, self.shuffle_buffer_size, buffer_rng)
        else:
            yield from row_iter

"""Genentech 18-State Dataset Adapter.

Provides a thin, memory-efficient adapter connecting existing 18-class
Parquet shards to gReLU's LabeledSeqDataset interface.

Enforces:
- Direct inheritance from grelu.data.dataset.LabeledSeqDataset to satisfy
  LightningModel type assertions.
- One-hot sequence encoding [4, 196608] (A=0, C=1, G=2, T=3, N=zeros).
- 18-class one-hot label encoding [18, 896] cropped to central bins.
- Class weight computation using Genentech's original inverse-frequency formula:
  class_weights = 1 / (class_prop * 10).
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from grelu.data.dataset import LabeledSeqDataset

logger = logging.getLogger(__name__)

# Standard 18 ChromHMM cell-specific chromatin state names (1-indexed)
STATE_NAMES: List[str] = [
    "1_TssA",
    "2_TssFlnk",
    "3_TssFlnkU",
    "4_TssFlnkD",
    "5_Tx",
    "6_TxWk",
    "7_EnhG1",
    "8_EnhG2",
    "9_EnhA1",
    "10_EnhA2",
    "11_EnhWk",
    "12_ZNF/Rpts",
    "13_Het",
    "14_TssBiv",
    "15_EnhBiv",
    "16_ReprPC",
    "17_ReprPCWk",
    "18_Quies",
]

NUM_CLASSES = len(STATE_NAMES)  # 18

# Vectorized ASCII nucleotide to one-hot channel lookup
# Shape: [256, 4], float32. A->channel 0, C->channel 1, G->channel 2, T->channel 3, N/other->all 0
_ONE_HOT_LOOKUP = np.zeros((256, 4), dtype=np.float32)
_ONE_HOT_LOOKUP[ord("A")] = [1.0, 0.0, 0.0, 0.0]
_ONE_HOT_LOOKUP[ord("a")] = [1.0, 0.0, 0.0, 0.0]
_ONE_HOT_LOOKUP[ord("C")] = [0.0, 1.0, 0.0, 0.0]
_ONE_HOT_LOOKUP[ord("c")] = [0.0, 1.0, 0.0, 0.0]
_ONE_HOT_LOOKUP[ord("G")] = [0.0, 0.0, 1.0, 0.0]
_ONE_HOT_LOOKUP[ord("g")] = [0.0, 0.0, 1.0, 0.0]
_ONE_HOT_LOOKUP[ord("T")] = [0.0, 0.0, 0.0, 1.0]
_ONE_HOT_LOOKUP[ord("t")] = [0.0, 0.0, 0.0, 1.0]


def encode_dna_one_hot(seq: str, target_len: int = 196608) -> torch.Tensor:
    """Vectorized one-hot encoding of DNA sequence into [4, target_len] float32 tensor."""
    seq_bytes = np.frombuffer(seq[:target_len].encode("ascii", errors="replace"), dtype=np.uint8)
    one_hot = _ONE_HOT_LOOKUP[seq_bytes]  # [L, 4]
    tensor = torch.from_numpy(one_hot).transpose(0, 1)  # [4, L]
    if tensor.size(1) < target_len:
        pad_len = target_len - tensor.size(1)
        tensor = torch.nn.functional.pad(tensor, (0, pad_len), value=0.0)
    return tensor


def encode_labels_one_hot(
    labels: Union[List[int], np.ndarray],
    num_classes: int = 18,
    crop_len: int = 320,
) -> torch.Tensor:
    """Encode per-bin integer labels into [num_classes, num_bins] one-hot float32 tensor.

    Args:
        labels: 1-indexed integers (1 to 18) for each bin (length 1536).
        num_classes: Number of classes (18).
        crop_len: Number of flank bins to crop from each side (320 bins -> 896 central bins).

    Returns:
        One-hot tensor of shape [18, 896] float32.
    """
    labels_arr = np.asarray(labels, dtype=np.int64)
    if len(labels_arr) == 1536 and crop_len > 0:
        labels_arr = labels_arr[crop_len:-crop_len]  # Crop to 896 central bins

    # Convert 1-indexed (1..18) to 0-indexed (0..17), clamping any outliers
    labels_0indexed = np.clip(labels_arr - 1, 0, num_classes - 1)
    labels_tensor = torch.from_numpy(labels_0indexed)  # [L]

    # One-hot encode: [L, num_classes] -> transpose to [num_classes, L]
    one_hot = torch.nn.functional.one_hot(labels_tensor, num_classes=num_classes).float()
    return one_hot.transpose(0, 1)  # [18, L]


class Genentech18StateDataset(LabeledSeqDataset):
    """Adapter dataset connecting existing Parquet shards to gReLU LabeledSeqDataset.

    Inherits directly from grelu.data.dataset.LabeledSeqDataset to integrate
    seamlessly with grelu.lightning.LightningModel and PyTorch Lightning Trainer.
    """

    def __init__(
        self,
        data_dir: str | Path,
        crop_len: int = 320,
        seq_len: int = 196608,
        num_classes: int = 18,
        in_memory: bool = False,
        max_samples: Optional[int] = None,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.crop_len = crop_len
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.in_memory = in_memory
        self.predict = False  # Set by make_predict_loader if used for prediction

        # Collect shard files
        if self.data_dir.is_file() and str(self.data_dir).endswith(".parquet"):
            self.shard_files = [self.data_dir]
        elif self.data_dir.is_dir():
            self.shard_files = sorted(list(self.data_dir.glob("*.parquet")))
        else:
            raise FileNotFoundError(f"Dataset path not found: {self.data_dir}")

        if not self.shard_files:
            raise FileNotFoundError(f"No parquet shards found in {self.data_dir}")

        # Index row counts per shard
        self.index: List[Tuple[int, int]] = []  # (shard_file_idx, row_in_shard)
        self.shard_row_counts: List[int] = []

        for shard_idx, shard_path in enumerate(self.shard_files):
            num_rows = pq.ParquetFile(shard_path).metadata.num_rows
            self.shard_row_counts.append(num_rows)
            for r in range(num_rows):
                self.index.append((shard_idx, r))
                if max_samples is not None and len(self.index) >= max_samples:
                    break
            if max_samples is not None and len(self.index) >= max_samples:
                break

        self.total_samples = len(self.index)

        # In-memory table cache by shard_idx (stores pyarrow table columns to eliminate repeated disk reads)
        self._shard_tables: Dict[int, Dict[str, Any]] = {}

        # Preload into RAM if in_memory requested
        self._preload_seqs: Optional[List[torch.Tensor]] = None
        self._preload_labels: Optional[List[torch.Tensor]] = None
        if self.in_memory:
            self._preload_all()

        # Attributes required by gReLU LabeledSeqDataset and LightningModel
        self.tasks = pd.DataFrame({"name": STATE_NAMES[:self.num_classes]})
        self.n_tasks = self.num_classes
        self.n_seqs = self.total_samples
        self.label_len = 1536 - 2 * self.crop_len if self.crop_len > 0 else 1536

    def _preload_all(self) -> None:
        """Preload all sequences and labels into memory for fast evaluation passes."""
        logger.info(f"Preloading {self.total_samples} samples into memory from {self.data_dir}...")
        self._preload_seqs = [None] * self.total_samples
        self._preload_labels = [None] * self.total_samples

        # Group indices by shard to read each shard file exactly once
        shard_to_indices: Dict[int, List[Tuple[int, int]]] = {}
        for global_idx, (shard_idx, row_in_shard) in enumerate(self.index):
            shard_to_indices.setdefault(shard_idx, []).append((global_idx, row_in_shard))

        for shard_idx, entries in shard_to_indices.items():
            table = pq.read_table(self.shard_files[shard_idx], columns=["sequence", "labels"])
            seq_col = table["sequence"]
            lab_col = table["labels"]
            for global_idx, row_in_shard in entries:
                seq_str = seq_col[row_in_shard].as_py()
                lab_list = lab_col[row_in_shard].as_py()
                self._preload_seqs[global_idx] = encode_dna_one_hot(seq_str, self.seq_len)
                self._preload_labels[global_idx] = encode_labels_one_hot(lab_list, self.num_classes, self.crop_len)

    def _get_row(self, idx: int) -> Tuple[str, List[int]]:
        """Retrieve raw sequence and labels row with cached shard table data."""
        shard_idx, row_in_shard = self.index[idx]

        if shard_idx not in self._shard_tables:
            table = pq.read_table(self.shard_files[shard_idx], columns=["sequence", "labels"])
            self._shard_tables[shard_idx] = {
                "sequence": table["sequence"],
                "labels": table["labels"],
            }

        shard_data = self._shard_tables[shard_idx]
        seq_str = shard_data["sequence"][row_in_shard].as_py()
        lab_list = shard_data["labels"][row_in_shard].as_py()
        return seq_str, lab_list

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.in_memory and self._preload_seqs is not None:
            seq_tensor = self._preload_seqs[idx]
            if self.predict:
                return seq_tensor
            lab_tensor = self._preload_labels[idx]
            return seq_tensor, lab_tensor

        seq_str, lab_list = self._get_row(idx)
        seq_tensor = encode_dna_one_hot(seq_str, self.seq_len)

        if self.predict:
            return seq_tensor

        lab_tensor = encode_labels_one_hot(lab_list, self.num_classes, self.crop_len)
        return seq_tensor, lab_tensor


def compute_genentech_class_weights(
    data_dir: str | Path,
    num_classes: int = 18,
    crop_len: int = 320,
    method: str = "genentech",
) -> torch.Tensor:
    """Compute class weights following Genentech's original methodology.

    In Genentech's 2_model.ipynb:
        class_prop = train_dataset.labels.squeeze().mean(0)
        class_weights = 1 / (class_prop * 10)

    Args:
        data_dir: Directory containing training Parquet shards.
        num_classes: Number of chromatin state classes (18).
        crop_len: Bin cropping applied during training (320).
        method: 'genentech' for 1/(class_prop * 10), or 'normalized' for sum=num_classes.

    Returns:
        1D torch.Tensor of shape [num_classes] with float32 weights.
    """
    logger.info(f"Computing {method} class weights across shards in {data_dir}...")
    data_path = Path(data_dir)
    files = sorted(list(data_path.glob("*.parquet"))) if data_path.is_dir() else [data_path]

    counts = np.zeros(num_classes, dtype=np.int64)

    for f in files:
        try:
            table = pq.read_table(f, columns=["labels"])
            labels_col = table["labels"]
            for row in labels_col:
                arr = np.asarray(row.as_py(), dtype=np.int64)
                if crop_len > 0 and len(arr) == 1536:
                    arr = arr[crop_len:-crop_len]
                # Filter 1-18, convert to 0-indexed
                valid = (arr >= 1) & (arr <= num_classes)
                bincount = np.bincount(arr[valid] - 1, minlength=num_classes)
                counts += bincount
        except Exception as e:
            logger.warning(f"Error reading shard {f} for class weights: {e}")

    total = counts.sum()
    if total == 0:
        return torch.ones(num_classes, dtype=torch.float32)

    class_prop = counts.astype(np.float64) / total

    if method == "genentech":
        # Genentech original formula: 1 / (class_prop * 10)
        # Add small epsilon to handle any rare/unobserved classes safely
        weights = 1.0 / (np.maximum(class_prop, 1e-7) * 10.0)
    elif method == "normalized":
        # Standard balanced inverse frequency: total / (num_classes * count)
        raw_weights = total / (num_classes * (counts + 1e-5))
        weights = raw_weights / raw_weights.sum() * num_classes
    else:
        raise ValueError(f"Unknown class weight method: {method}")

    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    logger.info(f"Computed class weights: {weights_tensor.tolist()}")
    return weights_tensor

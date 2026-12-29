"""Dataset classes and class-weight computation for 16-State Benchmark.

Provides:
1. Interval16StateDataset: PyTorch Dataset for intervals from Genentech's data.csv.
   Supports both 'custom_enformer' (196,608 bp centered context) and 'genentech'
   (1,024 bp sequence) extraction modes.
2. compute_16state_class_weights: Computes class weights strictly from the training
   partition using either Genentech's reciprocal formula or UCLA normalized inverse frequency.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .preprocessing import GenomeSequenceExtractor, encode_dna_onehot, encode_dna_sequence


DEFAULT_STATE_MAP = {
    "Acet": 0, "BivProm": 1, "DNase": 2, "EnhA": 3,
    "EnhWk": 4, "GapArtf": 5, "HET": 6, "PromF": 7,
    "Quies": 8, "ReprPC": 9, "TSS": 10, "Tx": 11,
    "TxEnh": 12, "TxEx": 13, "TxWk": 14, "znf": 15
}


def load_state_mapping(mapping_path: Optional[Union[str, Path]] = None) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Load state name to index mapping and reverse index to name mapping."""
    if mapping_path and Path(mapping_path).exists():
        with open(mapping_path) as f:
            data = json.load(f)
        state_to_idx = data["state_to_idx"]
        idx_to_state = {int(k): v for k, v in data["idx_to_state"].items()}
        return state_to_idx, idx_to_state
    return DEFAULT_STATE_MAP, {v: k for k, v in DEFAULT_STATE_MAP.items()}


def compute_16state_class_weights(
    train_intervals_path: Union[str, Path, pd.DataFrame],
    num_classes: int = 16,
    state_to_idx: Optional[Dict[str, int]] = None,
    method: str = "genentech",
) -> torch.Tensor:
    """Compute class weights strictly from the training partition.

    Args:
        train_intervals_path: Path to train_intervals.parquet or DataFrame.
        num_classes: Total number of classes (16).
        state_to_idx: Mapping from state name to class index.
        method: 'genentech' (1 / (prop * 10)) or 'normalized_inverse_frequency'.

    Returns:
        Tensor of shape [num_classes] with class weights.
    """
    if state_to_idx is None:
        state_to_idx, _ = load_state_mapping()

    counts = torch.zeros(num_classes, dtype=torch.float64)

    if isinstance(train_intervals_path, (str, Path)):
        p = Path(train_intervals_path)
        if p.suffix == ".json":
            with open(p) as f:
                data = json.load(f)
            state_counts = data.get("state_counts_train", data)
            for state_name, count in state_counts.items():
                if state_name in state_to_idx:
                    counts[state_to_idx[state_name]] = float(count)
        else:
            # Check if dataset_report.json exists in metadata
            meta_report = p.parent.parent / "metadata" / "genentech_16state_dataset_report.json"
            if meta_report.exists():
                with open(meta_report) as f:
                    data = json.load(f)
                state_counts = data.get("state_counts_train", {})
                for state_name, count in state_counts.items():
                    if state_name in state_to_idx:
                        counts[state_to_idx[state_name]] = float(count)
            else:
                df = pd.read_parquet(p, columns=["state"])
                state_counts = df["state"].value_counts()
                for state_name, count in state_counts.items():
                    if state_name in state_to_idx:
                        counts[state_to_idx[state_name]] = float(count)
    else:
        df = train_intervals_path[["state"]]
        state_counts = df["state"].value_counts()
        for state_name, count in state_counts.items():
            if state_name in state_to_idx:
                counts[state_to_idx[state_name]] = float(count)

    total = counts.sum()
    if total == 0:
        return torch.ones(num_classes, dtype=torch.float32)

    props = counts / total

    if method == "genentech":
        # Genentech 2_model.ipynb formula: class_weights = 1 / (class_prop * 10)
        # Add epsilon to prevent division by zero for rare/empty classes
        weights = 1.0 / (props * 10.0 + 1e-6)
    else:
        # UCLA normalized inverse frequency
        weights = total / (num_classes * (counts + 1e-5))
        weights = weights / weights.sum() * num_classes

    return weights.to(torch.float32)


class Interval16StateDataset(Dataset):
    """Dataset extracting DNA sequence and chromatin-state labels for intervals.

    Supports two sequence extraction modes:
    - 'custom_enformer': Extracts a 196,608 bp window centered on the interval,
      yielding integer IDs [196608] (0..4 for A, C, G, T, N).
    - 'genentech': Extracts the exact 1,024 bp interval sequence,
      yielding one-hot FloatTensor [4, 1024] or integer IDs [1024].
    """

    def __init__(
        self,
        intervals: Union[str, Path, pd.DataFrame],
        genome_dir: Union[str, Path],
        mode: str = "custom_enformer",
        state_to_idx: Optional[Dict[str, int]] = None,
        max_samples: Optional[int] = None,
        one_hot: bool = False,
    ):
        super().__init__()
        if isinstance(intervals, (str, Path)):
            self.df = pd.read_parquet(intervals)
        else:
            self.df = intervals.copy()

        if max_samples and max_samples < len(self.df):
            self.df = self.df.sample(n=max_samples, random_state=42).reset_index(drop=True)

        self.genome_extractor = GenomeSequenceExtractor(genome_dir)
        self.mode = mode
        self.state_to_idx = state_to_idx or DEFAULT_STATE_MAP
        self.one_hot = one_hot

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        chrom = str(row["chrom"])
        start = int(row["start"])
        end = int(row["end"])
        state_name = str(row["state"])
        label_idx = self.state_to_idx.get(state_name, 0)

        if self.mode == "custom_enformer":
            # Extract 196,608 bp centered context window
            center = (start + end) // 2
            seq_str = self.genome_extractor.extract_window(chrom, center, window_size=196608)
            seq_ids = encode_dna_sequence(seq_str)
            seq_tensor = torch.from_numpy(seq_ids).long()  # [196608]
            if self.one_hot:
                onehot = torch.zeros((4, len(seq_ids)), dtype=torch.float32)
                for c in range(4):
                    onehot[c, seq_tensor == c] = 1.0
                seq_tensor = onehot
        elif self.mode == "genentech":
            # Extract 1,024 bp interval sequence
            seq_str = self.genome_extractor.extract_interval(chrom, start, end)
            if self.one_hot:
                onehot = encode_dna_onehot(seq_str)
                seq_tensor = torch.from_numpy(onehot).float()  # [4, 1024]
            else:
                seq_ids = encode_dna_sequence(seq_str)
                seq_tensor = torch.from_numpy(seq_ids).long()  # [1024]
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        target = torch.tensor(label_idx, dtype=torch.long)
        return seq_tensor, target

"""Preprocessing and dataset preparation for the 16-State Controlled Benchmark.

Handles:
1. Loading and parsing Genentech's original fullstack dataset (data.csv).
2. Generating leak-proof train/validation/test interval parquets.
3. Aligning genomic coordinates between 1,024 bp intervals and 196,608 bp Enformer context windows.
4. Extracting chromosome FASTA sequences from enformer_core_architecture/shared_data/human_genome/chr*.fa.gz.
5. Generating comprehensive dataset integrity reports.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


HG38_CHROM_SIZES: Dict[str, int] = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559,
    "chr4": 190214555, "chr5": 181538259, "chr6": 170805979,
    "chr7": 159345973, "chr8": 145138636, "chr9": 138394717,
    "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189,
    "chr16": 90338345, "chr17": 83257441, "chr18": 80373285,
    "chr19": 58617616, "chr20": 64444167, "chr21": 46709983,
    "chr22": 50818468, "chrX": 156040895, "chrY": 57227415,
}

# Vectorized nucleotide -> int lookup table: A=0, C=1, G=2, T=3, everything else/N=4
_NUC_LOOKUP = np.full(256, 4, dtype=np.int64)
for _i, _ch in enumerate("ACGT"):
    _NUC_LOOKUP[ord(_ch)] = _i


class GenomeSequenceExtractor:
    """Efficiently extracts genomic DNA sequences from chromosome FASTA gzip files."""

    def __init__(self, genome_dir: Union[str, Path]):
        self.genome_dir = Path(genome_dir)
        self._cache: Dict[str, str] = {}

    def get_chromosome_sequence(self, chrom: str) -> str:
        """Load chromosome sequence into cache if not present."""
        if chrom not in self._cache:
            # Check for chrom.fa.gz or chrom.fa
            gz_path = self.genome_dir / f"{chrom}.fa.gz"
            fa_path = self.genome_dir / f"{chrom}.fa"
            if gz_path.exists():
                with gzip.open(gz_path, "rt") as f:
                    content = f.read()
            elif fa_path.exists():
                with open(fa_path, "r") as f:
                    content = f.read()
            else:
                raise FileNotFoundError(f"FASTA not found for {chrom} in {self.genome_dir}")
            
            # Fast header removal and newline stripping in C
            first_nl = content.find("\n")
            seq = content[first_nl + 1:].replace("\n", "").upper() if first_nl != -1 else content.upper()
            self._cache[chrom] = seq
        return self._cache[chrom]

    def extract_window(self, chrom: str, center: int, window_size: int = 196608) -> str:
        """Extract a centered window of exact length `window_size` in bp.

        Handles chromosome boundary padding by prepending/appending 'N's if window
        extends before 0 or past chromosome length.
        """
        seq = self.get_chromosome_sequence(chrom)
        seq_len = len(seq)
        half = window_size // 2
        w_start = center - half
        w_end = center + half

        pad_left = 0
        pad_right = 0
        fetch_start = w_start
        fetch_end = w_end

        if fetch_start < 0:
            pad_left = -fetch_start
            fetch_start = 0
        if fetch_end > seq_len:
            pad_right = fetch_end - seq_len
            fetch_end = seq_len

        subseq = seq[fetch_start:fetch_end]
        if pad_left > 0:
            subseq = ("N" * pad_left) + subseq
        if pad_right > 0:
            subseq = subseq + ("N" * pad_right)

        return subseq[:window_size]

    def extract_interval(self, chrom: str, start: int, end: int) -> str:
        """Extract exact interval sequence [start, end]."""
        seq = self.get_chromosome_sequence(chrom)
        s = max(0, start)
        e = min(len(seq), end)
        res = seq[s:e]
        if len(res) < (end - start):
            res = res + ("N" * ((end - start) - len(res)))
        return res


def encode_dna_sequence(seq: str) -> np.ndarray:
    """Encode DNA sequence to integer array (A=0, C=1, G=2, T=3, N=4)."""
    seq_bytes = np.frombuffer(seq.upper().encode("ascii", errors="replace"), dtype=np.uint8)
    return _NUC_LOOKUP[seq_bytes]


def encode_dna_onehot(seq: str) -> np.ndarray:
    """Encode DNA sequence to one-hot array of shape [4, length]."""
    ids = encode_dna_sequence(seq)
    onehot = np.zeros((4, len(ids)), dtype=np.float32)
    for c in range(4):
        onehot[c, ids == c] = 1.0
    return onehot


def process_genentech_data_csv(
    data_csv_path: Union[str, Path],
    output_dir: Union[str, Path],
    downsample_threshold: int = 250000,
    seed: int = 0,
    chunk_size: int = 200000,
) -> dict:
    """Process Genentech's data.csv into split parquet files and generate dataset report.

    Reproduces Genentech's split definition and optional 250k downsampling from 2_model.ipynb:
    - Splits: train, valid, test based on column 'split'
    - Capping: classes with > 250,000 intervals downsampled using np.random.RandomState(0)
    """
    data_csv_path = Path(data_csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading Genentech dataset from: {data_csv_path}")

    # Pass 1: Streaming count and collect intervals per state
    state_counts_raw = Counter()
    split_counts_raw = Counter()
    chrom_counts_raw = Counter()
    total_raw = 0

    chunks = []
    for chunk in pd.read_csv(
        data_csv_path,
        chunksize=chunk_size,
        usecols=["chrom", "start", "end", "state", "split"]
    ):
        total_raw += len(chunk)
        state_counts_raw.update(chunk["state"])
        split_counts_raw.update(chunk["split"])
        chrom_counts_raw.update(chunk["chrom"])
        chunks.append(chunk)

    print(f"Total raw intervals: {total_raw:,}")
    full_df = pd.concat(chunks, ignore_index=True)
    del chunks

    # Apply Genentech's exact downsampling from 2_model.ipynb (Cell 8)
    rng = np.random.RandomState(seed)
    downsampled_dfs = []
    for state in full_df["state"].unique():
        state_df = full_df[full_df["state"] == state]
        if len(state_df) > downsample_threshold:
            sampled_df = state_df.sample(downsample_threshold, random_state=rng)
            downsampled_dfs.append(sampled_df)
        else:
            downsampled_dfs.append(state_df)

    capped_df = pd.concat(downsampled_dfs, ignore_index=True)
    del downsampled_dfs

    # Save split parquets
    train_df = capped_df[capped_df["split"] == "train"].reset_index(drop=True)
    val_df = capped_df[capped_df["split"] == "valid"].reset_index(drop=True)
    test_df = capped_df[capped_df["split"] == "test"].reset_index(drop=True)

    train_path = output_dir / "train_intervals.parquet"
    val_path = output_dir / "val_intervals.parquet"
    test_path = output_dir / "test_intervals.parquet"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)

    print(f"Saved train intervals: {len(train_df):,} -> {train_path}")
    print(f"Saved val intervals:   {len(val_df):,} -> {val_path}")
    print(f"Saved test intervals:  {len(test_df):,} -> {test_path}")

    # Build comprehensive integrity report
    report = {
        "dataset_source": str(data_csv_path),
        "total_raw_intervals": int(total_raw),
        "total_capped_intervals": int(len(capped_df)),
        "split_counts_raw": {k: int(v) for k, v in split_counts_raw.items()},
        "split_counts_capped": {
            "train": int(len(train_df)),
            "valid": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "state_counts_raw": {k: int(v) for k, v in state_counts_raw.items()},
        "state_counts_train": {k: int(v) for k, v in train_df["state"].value_counts().items()},
        "state_counts_valid": {k: int(v) for k, v in val_df["state"].value_counts().items()},
        "state_counts_test": {k: int(v) for k, v in test_df["state"].value_counts().items()},
        "chromosomes": sorted(chrom_counts_raw.keys()),
        "chrom_counts_raw": {k: int(v) for k, v in chrom_counts_raw.items()},
        "interval_width_bp": 1024,
    }

    report_path = output_dir.parent / "metadata" / "genentech_16state_dataset_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(report, indent=2)
    report_path.write_text(report_json)
    
    # Also save to results/dataset_report.json for deliverables
    results_report_path = output_dir.parent.parent / "results" / "dataset_report.json"
    results_report_path.parent.mkdir(parents=True, exist_ok=True)
    results_report_path.write_text(report_json)
    print(f"Wrote dataset integrity report to {report_path} and {results_report_path}")

    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Process Genentech data.csv into split parquets")
    parser.add_argument("--data_csv", type=str, required=True, help="Path to data.csv")
    parser.add_argument("--output_dir", type=str, default="data/split_information", help="Output directory")
    args = parser.parse_args()
    process_genentech_data_csv(args.data_csv, args.output_dir)

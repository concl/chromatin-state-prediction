#!/usr/bin/env python3
"""Run genome-wide chromatin-state inference with a fine-tuned Genentech Enformer model.

Slides the fine-tuned Genentech Enformer model across human chromosomes, predicts
18-class ChromHMM chromatin states for each 128 bp bin, merges adjacent same-state
bins into BED intervals, and writes the result as a compressed BED file (.bed.gz).

Outputs follow the exact same format, coordinate system, and compression as the
custom Enformer inference pipeline (chrom<TAB>start<TAB>end<TAB>state_name).

Usage:
    python playground/genentech_inference.py \
        --model_path playground/genentech/checkpoints/genentech_best.pt \
        --genome_dir sample/human_genome \
        --output_file playground/genentech/predictions/genentech_predictions_all_chromosomes.bed.gz \
        --device cuda
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path
from typing import Iterator, Tuple

import pandas as pd
import torch

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from templates.data import (
    CHROMOSOMES,
    DOWNLOAD_PATH,
    STATE_NAMES,
    decompress_chromosome,
    merge_bed_intervals,
)
from templates.genentech_model import (
    add_genentech_backbone_args,
    format_genentech_parameter_summary,
    load_genentech_checkpoint,
    resolve_explicit_backbone,
)


def build_model(
    model_path: str | Path,
    device: torch.device,
    backbone: str | None = None,
) -> torch.nn.Module:
    """Load the fine-tuned Genentech Enformer classifier from a checkpoint.

    Automatically reconstructs the 1-layer (``genentech_pruned``) or 11-layer
    (``full_enformer``) Enformer trunk from checkpoint metadata or ``state_dict`` keys
    unless explicitly constrained by ``backbone``.

    Args:
        model_path: Path to the .pt checkpoint.
        device: Torch device.
        backbone: Optional explicit backbone assertion.

    Returns:
        The model in evaluation mode.
    """
    model_path = Path(model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    print(f"Loading Genentech Enformer model from {model_path} ...")
    model, ckpt_info = load_genentech_checkpoint(
        model_path,
        backbone=backbone,
        num_labels=len(STATE_NAMES),
        crop_len=320,
        map_location=device,
        gradient_checkpointing="false",
    )
    src = "checkpoint metadata" if ckpt_info["from_metadata"] else "state_dict keys"
    print(
        f"  Reconstructed backbone={ckpt_info['backbone']} "
        f"(n_transformers={ckpt_info['n_transformers']}, from {src})."
    )
    for line in format_genentech_parameter_summary(
        model.parameter_summary(), ckpt_info["backbone"], ckpt_info["n_transformers"]
    ):
        print("  " + line)
    model.to(device)
    model.eval()
    print("  Model loaded successfully.")
    return model


def predict_on_chromosome(
    model: torch.nn.Module,
    chrom: str,
    seq: str,
    device: torch.device,
    window_size: int = 196608,
    bin_size: int = 128,
    mixed_precision: bool = True,
) -> Iterator[Tuple[str, int, int, int]]:
    """Slide Genentech Enformer windows across a chromosome and yield per-bin predictions.

    Processes 196,608 bp of context and yields predictions for the central 896 bins
    (114,688 bp). Windows are advanced by 896 * 128 bp to ensure contiguous,
    non-overlapping coverage across the chromosome.

    Yields:
        Tuples of (chrom, abs_start, abs_end, state_1indexed) where state_1indexed in [1, 18].
    """
    n_bins = 896  # Output bins
    stride = n_bins * bin_size  # 114,688 bp effective prediction span
    flank = (window_size - stride) // 2  # 40,960 bp flank context

    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}
    seq_len = len(seq)

    for w_start in range(0, seq_len - window_size + 1, stride):
        w_end = w_start + window_size
        chunk = seq[w_start:w_end]

        # Integer-encode nucleotide IDs (A=0, C=1, G=2, T=3, N=4)
        ids = [mapping.get(base, 4) for base in chunk]
        tensor = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)  # [1, 196608]

        device_type = "cuda" if device.type == "cuda" else "cpu"
        with torch.no_grad():
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=mixed_precision and device.type == "cuda"):
                logits = model(tensor)  # [1, 896, 18]
            preds = logits.argmax(dim=-1).squeeze(0)  # [896]

        # Map each bin to absolute coordinates
        pred_start = w_start + flank
        for i, cls_idx in enumerate(preds.cpu().numpy()):
            abs_start = pred_start + i * bin_size
            abs_end = abs_start + bin_size
            yield chrom, abs_start, abs_end, int(cls_idx) + 1  # 1-indexed state


def run_genome_inference(
    model: torch.nn.Module,
    chromosomes: list[str],
    genome_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    """Run sliding-window inference across chromosomes and merge adjacent intervals."""
    all_dfs: list[pd.DataFrame] = []

    for chrom in chromosomes:
        print(f"\n{'='*60}")
        print(f"Processing {chrom} ...")

        gz_path = genome_dir / f"{chrom}.fa.gz"
        if not gz_path.exists():
            print(f"  Skipping {chrom}: FASTA file not found at {gz_path}")
            continue

        with gzip.open(gz_path, "rt") as f:
            fasta_str = f.read()
        seq = "".join(fasta_str.split("\n")[1:]).upper()
        print(f"  Sequence length: {len(seq):,} bp")

        n_bins = 0
        n_windows = 0
        BINS_PER_WINDOW = 896
        preds_for_chrom: list[tuple] = []

        for pred in predict_on_chromosome(model, chrom, seq, device):
            preds_for_chrom.append(pred)
            n_bins += 1
            if n_bins % BINS_PER_WINDOW == 0:
                n_windows += 1

            if n_bins % (50 * BINS_PER_WINDOW) == 0:
                bp_done = n_windows * BINS_PER_WINDOW * 128
                pct = min(100.0, bp_done / len(seq) * 100)
                print(f"  ... {n_windows} windows processed ({bp_done / 1e6:.1f} Mbp, {pct:.1f}%)")

        n_windows = n_bins // BINS_PER_WINDOW
        print(f"  {chrom}: {n_windows} windows → {n_bins:,} raw bins")

        if not preds_for_chrom:
            print(f"  No predictions generated for {chrom}, skipping.")
            continue

        chrom_df = merge_bed_intervals(preds_for_chrom, state_names=STATE_NAMES)
        print(f"  After merging: {len(chrom_df):,} intervals")
        all_dfs.append(chrom_df)

    if not all_dfs:
        raise RuntimeError("No predictions were generated for any chromosome.")

    return pd.concat(all_dfs, ignore_index=True)


def write_bed_output(df: pd.DataFrame, output_path: Path) -> None:
    """Write merged BED annotations to a gzipped tab-delimited file."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bed_df = df[["chrom", "start", "end", "name"]].copy()
    bed_df["start"] = bed_df["start"].astype(int)
    bed_df["end"] = bed_df["end"].astype(int)

    print(f"\nWriting {len(bed_df):,} intervals to {output_path} ...")
    with gzip.open(output_path, "wt") as f:
        bed_df.to_csv(f, sep="\t", header=False, index=False)
    print("Inference output successfully written.")


def main():
    parser = argparse.ArgumentParser(
        description="Genome-wide chromatin-state inference with fine-tuned Genentech Enformer"
    )
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="Path to fine-tuned Genentech Enformer .pt checkpoint",
    )
    parser.add_argument(
        "--genome_dir", type=str, default=None,
        help="Directory containing chrN.fa.gz files (default: sample/human_genome)",
    )
    parser.add_argument(
        "--output_file", type=str,
        default="playground/genentech/predictions/genentech_predictions_all_chromosomes.bed.gz",
        help="Path for output gzipped BED file",
    )
    parser.add_argument(
        "--chromosomes", type=str, nargs="*", default=None,
        help="Chromosomes to process (default: chr1-chr22, chrX, chrY)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device for inference (cuda or cpu)",
    )
    add_genentech_backbone_args(parser, track_explicit=True)
    args = parser.parse_args()

    requested_backbone = resolve_explicit_backbone(args)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    genome_dir = Path(args.genome_dir).resolve() if args.genome_dir else DOWNLOAD_PATH
    output_file = Path(args.output_file).resolve()
    chroms = args.chromosomes if args.chromosomes else CHROMOSOMES

    print("=" * 78)
    print("genentech_inference.py configuration")
    print("=" * 78)
    print(f"  model_path : {args.model_path}")
    print(f"  backbone   : {requested_backbone or 'auto (from checkpoint)'}")
    print(f"  genome_dir : {genome_dir}")
    print(f"  output_file: {output_file}")
    print(f"  chromosomes: {chroms}")
    print(f"  device     : {device}")
    print("=" * 78)

    model = build_model(args.model_path, device, backbone=requested_backbone)
    df = run_genome_inference(model, chroms, genome_dir, device)
    write_bed_output(df, output_file)


if __name__ == "__main__":
    main()

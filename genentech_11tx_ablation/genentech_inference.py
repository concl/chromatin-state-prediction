#!/usr/bin/env python3
"""Run genome-wide chromatin-state inference with a fine-tuned Genentech Enformer (1T or 11T)."""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path
from typing import Iterator, Tuple

import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from genentech_11tx_ablation.genentech_model import (
    VALID_INIT_STRATEGIES,
    format_genentech_parameter_summary,
    load_genentech_checkpoint,
)
from templates.data import CHROMOSOMES, DOWNLOAD_PATH, STATE_NAMES, merge_bed_intervals


def build_model(
    model_path: str | Path,
    device: torch.device,
    num_transformer_layers: int | None = None,
) -> torch.nn.Module:
    """Load a fine-tuned Genentech Enformer checkpoint (1T or 11T) into eval mode."""
    model_path = Path(model_path).resolve()
    print(f"Loading Genentech Enformer model from {model_path} ...")
    model, ckpt_info = load_genentech_checkpoint(
        model_path,
        num_labels=len(STATE_NAMES),
        crop_len=320,
        num_transformer_layers=num_transformer_layers,
        map_location=device,
        gradient_checkpointing="false",
    )
    src = "checkpoint metadata" if ckpt_info["from_metadata"] else "state_dict keys"
    print(
        f"  Reconstructed Genentech Enformer: num_transformer_layers={model.n_transformers}, "
        f"init_strategy={ckpt_info['init_strategy']} (from {src})."
    )
    for line in format_genentech_parameter_summary(model.parameter_summary(), model.n_transformers):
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
    mixed_precision: str = "bf16",
) -> Iterator[Tuple[str, int, int, int]]:
    """Slide Genentech Enformer windows across a chromosome and yield 1-indexed state predictions."""
    n_bins = 896
    stride = n_bins * bin_size
    flank = (window_size - stride) // 2

    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}
    seq_len = len(seq)
    amp_dtype = (
        torch.bfloat16 if mixed_precision == "bf16"
        else torch.float16 if mixed_precision == "fp16"
        else torch.float32
    )
    amp_enabled = mixed_precision in ("bf16", "fp16") and device.type == "cuda"
    device_type = "cuda" if device.type == "cuda" else "cpu"

    for w_start in range(0, seq_len - window_size + 1, stride):
        chunk = seq[w_start : w_start + window_size]
        ids = [mapping.get(base, 4) for base in chunk]
        tensor = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

        with torch.no_grad():
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(tensor)
            preds = logits.argmax(dim=-1).squeeze(0)

        pred_start = w_start + flank
        for i, cls_idx in enumerate(preds.cpu().numpy()):
            abs_start = pred_start + i * bin_size
            abs_end = abs_start + bin_size
            yield chrom, abs_start, abs_end, int(cls_idx) + 1


def run_genome_inference(
    model: torch.nn.Module,
    chromosomes: list[str],
    genome_dir: Path,
    device: torch.device,
    mixed_precision: str = "bf16",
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

        for pred in predict_on_chromosome(model, chrom, seq, device, mixed_precision=mixed_precision):
            preds_for_chrom.append(pred)
            n_bins += 1
            if n_bins % BINS_PER_WINDOW == 0:
                n_windows += 1
            if n_bins % (50 * BINS_PER_WINDOW) == 0:
                bp_done = n_windows * BINS_PER_WINDOW * 128
                pct = min(100.0, bp_done / len(seq) * 100)
                print(f"  ... {n_windows} windows processed ({bp_done / 1e6:.1f} Mbp, {pct:.1f}%)")

        n_windows = n_bins // BINS_PER_WINDOW
        print(f"  {chrom}: {n_windows} windows -> {n_bins:,} raw bins")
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genome-wide inference with fine-tuned Genentech Enformer (1T or 11T)"
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to fine-tuned .pt/.ckpt checkpoint")
    parser.add_argument("--genome_dir", type=str, default=None, help="Directory with chrN.fa.gz files")
    parser.add_argument(
        "--output_file", type=str,
        default="genentech_11tx_ablation/predictions/predictions_genentech_IHECRE00000001_11tx_all_chromosomes.bed.gz",
    )
    parser.add_argument("--chromosomes", type=str, nargs="*", default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument(
        "--num_transformer_layers", type=int, default=None,
        help="Optional explicit transformer block count check (auto-detected from checkpoint if omitted).",
    )
    parser.add_argument(
        "--init_strategy", type=str, default=None, choices=list(VALID_INIT_STRATEGIES),
        help="Optional init_strategy annotation (auto-read from checkpoint if present).",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    genome_dir = Path(args.genome_dir).resolve() if args.genome_dir else DOWNLOAD_PATH
    output_file = Path(args.output_file)
    chroms = args.chromosomes if args.chromosomes else CHROMOSOMES

    print("=" * 78)
    print("genentech_11tx_ablation/genentech_inference.py configuration")
    print("=" * 78)
    print(f"  model_path            : {args.model_path}")
    print(f"  genome_dir            : {genome_dir}")
    print(f"  output_file           : {output_file}")
    print(f"  chromosomes           : {chroms}")
    print(f"  device                : {device}")
    print(f"  mixed_precision       : {args.mixed_precision}")
    print(f"  num_transformer_layers: {args.num_transformer_layers if args.num_transformer_layers is not None else 'auto'}")
    print("=" * 78)

    model = build_model(args.model_path, device, num_transformer_layers=args.num_transformer_layers)
    df = run_genome_inference(model, chroms, genome_dir, device, mixed_precision=args.mixed_precision)
    write_bed_output(df, output_file)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Genome-wide inference for the Genentech 1T Iso-Parameter Control (~229.9M, n_transformers=1)."""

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

from src.data import CHROMOSOMES, STATE_NAMES, merge_bed_intervals
from src.genentech_iso_param_model import format_isoparam_summary, load_genentech_isoparam_checkpoint


def predict_on_chromosome(
    model: torch.nn.Module,
    chrom: str,
    seq: str,
    device: torch.device,
    window_size: int = 196608,
    bin_size: int = 128,
    mixed_precision: str = "bf16",
) -> Iterator[Tuple[str, int, int, int]]:
    n_bins = 896
    stride = n_bins * bin_size
    flank = (window_size - stride) // 2
    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}
    amp_dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float16 if mixed_precision == "fp16" else torch.float32
    amp_enabled = mixed_precision in ("bf16", "fp16") and device.type == "cuda"
    device_type = "cuda" if device.type == "cuda" else "cpu"

    for w_start in range(0, len(seq) - window_size + 1, stride):
        chunk = seq[w_start : w_start + window_size]
        tensor = torch.tensor([mapping.get(b, 4) for b in chunk], dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(tensor)
            preds = logits.argmax(dim=-1).squeeze(0)
        pred_start = w_start + flank
        for i, cls_idx in enumerate(preds.cpu().numpy()):
            abs_start = pred_start + i * bin_size
            yield chrom, abs_start, abs_start + bin_size, int(cls_idx) + 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Genome-wide inference for Genentech 1T Iso-Param")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--genome_dir", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model, _ = load_genentech_isoparam_checkpoint(
        args.model_path, num_labels=len(STATE_NAMES), crop_len=320, map_location=device, gradient_checkpointing="false"
    )
    for line in format_isoparam_summary(model.parameter_summary(), model.n_ffn_blocks, model.ffn_hidden_dim):
        print(line)
    model.to(device).eval()

    genome_dir = Path(args.genome_dir).resolve()
    all_dfs: list[pd.DataFrame] = []
    for chrom in CHROMOSOMES:
        gz_path = genome_dir / f"{chrom}.fa.gz"
        if not gz_path.exists():
            print(f"Skipping {chrom}: {gz_path} missing")
            continue
        with gzip.open(gz_path, "rt") as f:
            seq = "".join(f.read().split("\n")[1:]).upper()
        rows = list(predict_on_chromosome(model, chrom, seq, device, mixed_precision=args.mixed_precision))
        if rows:
            df = pd.DataFrame(rows, columns=["chrom", "start", "end", "state"])
            merged = merge_bed_intervals(df)
            print(f"  {chrom}: {len(rows):,} bins -> {len(merged):,} merged intervals")
            all_dfs.append(merged)

    out_path = Path(args.output_file).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame(columns=["chrom", "start", "end", "state"])
    final_df.to_csv(out_path, sep="\t", header=False, index=False, compression="gzip")
    print(f"Saved {len(final_df):,} merged intervals to {out_path}")


if __name__ == "__main__":
    main()

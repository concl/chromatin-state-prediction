"""Genome-wide sliding-window inference with Custom Enformer on 16 Chromatin States.

Generates compressed BED intervals (.bed.gz) across all specified human chromosomes
(chr1-chr22, chrX, chrY), merging adjacent same-state 128 bp bins into intervals.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
import torch

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXPERIMENT_ROOT))

from src.dataset import load_state_mapping
from src.model import CustomEnformer16State
from src.preprocessing import GenomeSequenceExtractor, encode_dna_sequence


DEFAULT_CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]


def run_chromosome_inference(
    model: CustomEnformer16State,
    chrom: str,
    extractor: GenomeSequenceExtractor,
    idx_to_state: dict,
    device: torch.device,
    window_size: int = 196608,
    bin_size: int = 128,
    mixed_precision: bool = True,
    amp_dtype: torch.dtype = torch.float16,
    batch_size: int = 8,
) -> pd.DataFrame:
    """Run sliding window inference along a single chromosome."""
    try:
        seq = extractor.get_chromosome_sequence(chrom)
    except FileNotFoundError:
        print(f"Skipping {chrom}: sequence not found.")
        return pd.DataFrame()

    seq_len = len(seq)
    n_bins = 896
    stride = n_bins * bin_size  # 114,688 bp
    flank = (window_size - stride) // 2  # 40,960 bp context

    records = []
    current_state = None
    interval_start = None
    interval_end = None

    window_starts = list(range(0, seq_len - window_size + 1, stride))
    for b_idx in range(0, len(window_starts), batch_size):
        batch_starts = window_starts[b_idx:b_idx + batch_size]
        tensors = []
        for w_start in batch_starts:
            chunk = seq[w_start:w_start + window_size]
            ids = encode_dna_sequence(chunk)
            tensors.append(torch.from_numpy(ids).long())
        batch_tensor = torch.stack(tensors, dim=0).to(device, non_blocking=True)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(mixed_precision and device.type == "cuda")):
                logits = model(batch_tensor)  # [B, 896, 16]
            batch_preds = logits.argmax(dim=-1).cpu().numpy()  # [B, 896]

        for w_start, preds in zip(batch_starts, batch_preds):
            pred_start = w_start + flank
            for i, cls_idx in enumerate(preds):
                bin_s = pred_start + i * bin_size
                bin_e = bin_s + bin_size
                state_name = idx_to_state.get(int(cls_idx), "Quies")

                if current_state is None:
                    current_state = state_name
                    interval_start = bin_s
                    interval_end = bin_e
                elif current_state == state_name and bin_s == interval_end:
                    interval_end = bin_e
                else:
                    records.append({
                        "chrom": chrom,
                        "start": interval_start,
                        "end": interval_end,
                        "state": current_state,
                    })
                    current_state = state_name
                    interval_start = bin_s
                    interval_end = bin_e

    if current_state is not None:
        records.append({
            "chrom": chrom,
            "start": interval_start,
            "end": interval_end,
            "state": current_state,
        })

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Genome-wide 16-State Inference")
    parser.add_argument("--model_path", type=str, default=str(EXPERIMENT_ROOT / "checkpoints" / "best.ckpt"))
    parser.add_argument("--genome_dir", type=str, default=str(EXPERIMENT_ROOT.parent / "enformer_core_architecture" / "shared_data" / "human_genome"))
    parser.add_argument("--output_file", type=str, default=str(EXPERIMENT_ROOT / "predictions" / "custom_enformer_16state_predictions.bed.gz"))
    parser.add_argument("--chromosomes", nargs="+", default=DEFAULT_CHROMOSOMES)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--mixed_precision", type=str, default="auto", choices=["auto", "no", "fp16", "bf16"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--config", type=str, default=str(EXPERIMENT_ROOT / "config" / "config.json"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    state_to_idx, idx_to_state = load_state_mapping(EXPERIMENT_ROOT / cfg["state_mapping_file"])
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    use_amp = (device.type == "cuda") and (args.mixed_precision != "no")
    if args.mixed_precision == "bf16" or (
        args.mixed_precision == "auto" and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    ):
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    print(f"Loading Custom Enformer model from {args.model_path} onto {device} (batch_size={args.batch_size}, amp={use_amp}, dtype={amp_dtype if use_amp else 'fp32'})...", flush=True)
    model = CustomEnformer16State.load_checkpoint(args.model_path, device=device)
    model.eval()

    extractor = GenomeSequenceExtractor(args.genome_dir)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Running genome-wide inference for chromosomes: {args.chromosomes}", flush=True)
    dfs = []
    for chrom in args.chromosomes:
        print(f"Processing {chrom}...", flush=True)
        df_chrom = run_chromosome_inference(
            model, chrom, extractor, idx_to_state, device,
            mixed_precision=use_amp, amp_dtype=amp_dtype, batch_size=args.batch_size,
        )
        if not df_chrom.empty:
            dfs.append(df_chrom)
            print(f"  {chrom}: {len(df_chrom):,} intervals generated", flush=True)

    if dfs:
        all_df = pd.concat(dfs, ignore_index=True)
        print(f"Writing {len(all_df):,} total intervals to {output_path}...")
        with gzip.open(output_path, "wt") as f:
            all_df.to_csv(f, sep="\t", header=False, index=False)
        print("Inference completed successfully.")
    else:
        print("No intervals generated.")


if __name__ == "__main__":
    main()

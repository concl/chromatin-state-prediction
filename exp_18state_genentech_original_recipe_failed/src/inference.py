"""Genome-Wide Chromatin State Inference for Genentech 18-State Model.

Slides the 18-state Genentech Enformer model across human chromosomes,
predicts 18-class chromatin states for each 128 bp bin, merges adjacent
same-state bins into BED intervals, and writes a compressed .bed.gz file.

Preserves exact functional parity with enformer_inference.py:
- 196,608 bp context window
- 896 predicted bins for central 114,688 bp
- 40,960 bp flank context on each side
- 128 bp resolution
- Output format: chrom<TAB>start<TAB>end<TAB>state_name (.bed.gz)
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import torch

_SRC_DIR = Path(__file__).resolve().parent
_EXP_DIR = _SRC_DIR.parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from src.dataset import STATE_NAMES, encode_dna_one_hot
from src.model import build_genentech_lightning_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("inference_genentech")

CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]


def decompress_chromosome(chrom: str, genome_dir: Path) -> str:
    """Read chromosome FASTA string from genome directory."""
    candidates = [
        genome_dir / f"{chrom}.fa.gz",
        genome_dir / f"{chrom}.fa",
    ]
    for c in candidates:
        if c.exists():
            if str(c).endswith(".gz"):
                with gzip.open(c, "rt") as f:
                    return f.read()
            else:
                with open(c, "rt") as f:
                    return f.read()
    raise FileNotFoundError(f"FASTA file for {chrom} not found in {genome_dir}")


def predict_on_chromosome(
    model: torch.nn.Module,
    chrom: str,
    seq: str,
    device: torch.device,
    window_size: int = 196608,
    bin_size: int = 128,
    n_bins: int = 896,
    mixed_precision: bool = True,
):
    """Slide Enformer windows across a chromosome and yield per-bin predictions."""
    stride = n_bins * bin_size          # 114,688 bp effective prediction span
    flank = (window_size - stride) // 2  # 40,960 bp flank context

    seq_len = len(seq)
    total_windows = (seq_len - window_size) // stride + 1
    logger.info(f"Sliding across {chrom}: {seq_len:,} bp, {total_windows:,} windows...")

    for w_idx, w_start in enumerate(range(0, seq_len - window_size + 1, stride)):
        w_end = w_start + window_size
        chunk = seq[w_start:w_end]

        # One-hot encode: [4, 196608] -> [1, 4, 196608]
        one_hot = encode_dna_one_hot(chunk, window_size).unsqueeze(0).to(device)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=mixed_precision):
                logits = model.forward(one_hot, logits=True)  # [1, 18, 896]
            preds = logits.argmax(dim=1).squeeze(0)          # [896] (0 to 17)

        pred_start = w_start + flank
        for i, cls_idx in enumerate(preds.cpu().numpy()):
            abs_start = pred_start + i * bin_size
            abs_end = abs_start + bin_size
            yield chrom, abs_start, abs_end, int(cls_idx) + 1  # 1-indexed (1 to 18)


def merge_bed_intervals(predictions, state_names: list[str]) -> pd.DataFrame:
    """Collapse consecutive same-state bins into merged intervals."""
    records = []
    current = None

    for chrom, start, end, state in predictions:
        if current is None:
            current = [chrom, start, end, state]
        elif current[0] == chrom and current[3] == state and current[2] == start:
            current[2] = end
        else:
            records.append(tuple(current))
            current = [chrom, start, end, state]

    if current is not None:
        records.append(tuple(current))

    df = pd.DataFrame(records, columns=["chrom", "start", "end", "state"])
    df["state"] = df["state"].astype(int)
    # Map 1-indexed state integer to name
    name_map = {i + 1: name for i, name in enumerate(state_names)}
    df["name"] = df["state"].map(name_map)
    return df


def write_bed_output(df: pd.DataFrame, output_path: Path) -> None:
    """Write merged predictions as compressed BED file: chrom, start, end, state_name."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bed_df = df[["chrom", "start", "end", "name"]].copy()
    bed_df["start"] = bed_df["start"].astype(int)
    bed_df["end"] = bed_df["end"].astype(int)

    logger.info(f"Writing {len(bed_df):,} intervals to {output_path} ...")
    with gzip.open(output_path, "wt") as f:
        bed_df.to_csv(f, sep="\t", header=False, index=False)
    logger.info("Successfully written BED file.")


def parse_args():
    parser = argparse.ArgumentParser(description="Genome-wide Inference for Genentech 18-State Model")
    parser.add_argument("--config", type=str, default=str(_EXP_DIR / "config" / "config.json"),
                        help="Path to configuration JSON")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--genome_dir", type=str, default=None,
                        help="Directory containing chromosome FASTA files")
    parser.add_argument("--output_file", type=str, default=None,
                        help="Output .bed.gz path")
    parser.add_argument("--chromosomes", nargs="+", default=CHROMOSOMES,
                        help="List of chromosomes to process (default: all chr1-22, X, Y)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference on")
    parser.add_argument("--mixed_precision", action="store_true", default=True,
                        help="Enable mixed precision inference")
    return parser.parse_args()


def main():
    args = parse_args()

    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = json.load(f)

    data_params = config["data_params"]
    tag = config.get("cell_type_tag", "IHECRE00000001")
    raw_genome_dir = Path(args.genome_dir or data_params["genome_dir"])
    genome_dir = (
        raw_genome_dir
        if raw_genome_dir.is_absolute()
        else (_EXP_DIR.parent / "enformer_core_architecture" / raw_genome_dir)
    )

    output_file = Path(args.output_file or (_EXP_DIR / "predictions" / f"genentech_18state_predictions_{tag}_all_chromosomes.bed.gz"))

    # Resolve checkpoint
    ckpt_path = None
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        for cand in [_EXP_DIR / "checkpoints" / "best.ckpt", _EXP_DIR / "checkpoints" / "last.ckpt"]:
            if cand.exists():
                ckpt_path = cand
                break
    if ckpt_path is None or not ckpt_path.exists():
        logger.error(f"No checkpoint found at {args.checkpoint}. Train model first.")
        sys.exit(1)

    logger.info("=" * 78)
    logger.info("Genentech 18-State Genome-Wide Inference")
    logger.info(f"Checkpoint   : {ckpt_path}")
    logger.info(f"Genome Dir   : {genome_dir}")
    logger.info(f"Output File  : {output_file}")
    logger.info(f"Chromosomes  : {args.chromosomes}")
    logger.info(f"Device       : {args.device}")
    logger.info("=" * 78)

    device = torch.device(args.device)

    # Load model
    pl_model, _ = build_genentech_lightning_model(config, save_reports=False)
    logger.info(f"Loading checkpoint weights from {ckpt_path} ...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "state_dict" in ckpt:
        pl_model.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        pl_model.load_state_dict(ckpt, strict=False)

    pl_model.to(device)
    pl_model.eval()

    all_dfs = []
    for chrom in args.chromosomes:
        logger.info(f"Processing {chrom} ...")
        try:
            fasta_str = decompress_chromosome(chrom, genome_dir)
            seq = "".join(fasta_str.split("\n")[1:]).upper()
        except FileNotFoundError as e:
            logger.warning(f"Skipping {chrom}: {e}")
            continue

        preds_chrom = list(predict_on_chromosome(
            model=pl_model,
            chrom=chrom,
            seq=seq,
            device=device,
            mixed_precision=args.mixed_precision and (device.type == "cuda"),
        ))

        chrom_df = merge_bed_intervals(preds_chrom, STATE_NAMES[:config["num_classes"]])
        logger.info(f"Chromosome {chrom}: merged into {len(chrom_df):,} intervals.")
        all_dfs.append(chrom_df)

    if all_dfs:
        merged_all = pd.concat(all_dfs, ignore_index=True)
        write_bed_output(merged_all, output_file)
        logger.info(f"Total genome-wide intervals: {len(merged_all):,}")
    else:
        logger.error("No predictions generated.")


if __name__ == "__main__":
    main()

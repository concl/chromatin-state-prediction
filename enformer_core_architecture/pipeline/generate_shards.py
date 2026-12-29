#!/usr/bin/env python3
"""Thin CLI wrapper around architecture.data.generate_shards_from_index.

Not a modification of the ground-truth `templates` package -- it only
imports and calls the existing (unmodified) function so that Stage 1 of
run_pipeline.sh can invoke it with plain CLI flags.

Usage:
    python generate_shards.py --annotation_bed_file /abs/path/to.bed.gz \
        --output_dir /abs/path/to/binned_dataframe_TAG
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ENFORMER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENFORMER_DIR))

from architecture.data import generate_shards_from_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate no-leakage shards from a ChromHMM BED file")
    parser.add_argument(
        "--annotation_bed_file", type=str, required=True,
        help="Absolute path to the gzipped ChromHMM annotation BED file",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Absolute path to the output directory for train/valid/test shards",
    )
    parser.add_argument(
        "--index_bed", type=str, default=None,
        help="Override the leak-proof interval index BED "
             "(defaults to shared_data/enformer_sequences/data_human_sequences_enformer.bed)",
    )
    parser.add_argument("--bin_size", type=int, default=128)
    args = parser.parse_args()

    kwargs = dict(
        annotation_bed_file=args.annotation_bed_file,
        output_dir=args.output_dir,
        bin_size=args.bin_size,
    )
    if args.index_bed:
        kwargs["index_bed"] = args.index_bed

    result = generate_shards_from_index(**kwargs)
    for split, path in result.items():
        print(f"{split}: {path}")


if __name__ == "__main__":
    main()

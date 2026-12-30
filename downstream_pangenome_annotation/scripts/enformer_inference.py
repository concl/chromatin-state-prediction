#!/usr/bin/env python3
"""Run 11-layer Custom Enformer (18-state) inference on linear pangenome haplotype FASTAs.

Produces BOTH:
  1. Discrete 18-state ChromHMM annotations in standard IGV/UCSC-ready BED9.GZ format:
       predictions/<hap_id>_<cell_tag>.bed.gz
     (columns: chrom, start, end, state_name, score, strand, thickStart, thickEnd, itemRgb)
     using canonical Roadmap/IHEC 18-state RGB colors.
  2. Full 18-class softmax probability arrays (float32) in compressed NPZ format:
       predictions/<hap_id>_<cell_tag>_probs.npz
     so downstream analysis can compute exact probability shifts (delta-P) and log-odds
     across haplotypes — not just hard argmax flips.

Follows the exact Enformer tiling convention of exp_18state_custom_enformer_7cells:
  - input window: 196,608 bp
  - output bins:  896 central bins x 128 bp = 114,688 bp
  - context flank: 40,960 bp on each side
  - stride:        114,688 bp (contiguous non-overlapping 128-bp bins)

Reuses model loading directly from enformer_core_architecture/architecture/ without
modifying any existing checkpoint or repo script.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

# Resolve repo root so we can import the existing Enformer loader cleanly
_THIS_DIR = Path(__file__).resolve().parent
_EXP_DIR = _THIS_DIR.parent
_REPO_ROOT = _EXP_DIR.parent
_CORE_DIR = _REPO_ROOT / "enformer_core_architecture"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from architecture.data import STATE_NAMES, merge_bed_intervals
from architecture.enformer_trainer import format_parameter_summary, load_enformer_checkpoint

# Canonical Roadmap / IHEC 18-state ChromHMM RGB colors
ROADMAP_18STATE_RGB: Dict[str, str] = {
    "1_TssA": "255,0,0",
    "2_TssFlnk": "255,69,0",
    "3_TssFlnkU": "255,69,0",
    "4_TssFlnkD": "255,69,0",
    "5_Tx": "0,128,0",
    "6_TxWk": "0,100,0",
    "7_EnhG1": "194,225,5",
    "8_EnhG2": "194,225,5",
    "9_EnhA1": "255,195,77",
    "10_EnhA2": "255,195,77",
    "11_EnhWk": "255,255,0",
    "12_ZNF/Rpts": "102,205,170",
    "13_Het": "138,145,208",
    "14_TssBiv": "205,92,92",
    "15_EnhBiv": "189,183,107",
    "16_ReprPC": "128,128,128",
    "17_ReprPCWk": "192,192,192",
    "18_Quies": "255,255,255",
}

WINDOW_SIZE = 196_608
N_BINS = 896
BIN_SIZE = 128
STRIDE = N_BINS * BIN_SIZE  # 114,688 bp
FLANK = (WINDOW_SIZE - STRIDE) // 2  # 40,960 bp

# Fast vectorized ASCII -> integer encoding (A=0, C=1, G=2, T=3, other/N=4)
_LUT = np.full(256, 4, dtype=np.int64)
_LUT[ord("A")] = 0
_LUT[ord("C")] = 1
_LUT[ord("G")] = 2
_LUT[ord("T")] = 3
_LUT[ord("a")] = 0
_LUT[ord("c")] = 1
_LUT[ord("g")] = 2
_LUT[ord("t")] = 3


def encode_dna(seq: str) -> np.ndarray:
    arr = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _LUT[arr]


def read_fasta(fasta_path: Path) -> List[Tuple[str, str]]:
    opener = gzip.open if str(fasta_path).endswith(".gz") else open
    records: List[Tuple[str, str]] = []
    name = None
    chunks: List[str] = []
    with opener(fasta_path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(chunks)))
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if name is not None:
            records.append((name, "".join(chunks)))
    return records


def resolve_precision(requested: str, device: torch.device) -> Tuple[bool, torch.dtype, str]:
    """Return (use_autocast, autocast_dtype, label).

    Uses bf16 on Ampere+ (cc >= 8.0) and fp32 on pre-Ampere GPUs (GTX 1080 Ti / V100)
    or CPU to avoid fp16 NaN instability observed in prior 18-state evaluation runs.
    """
    if device.type != "cuda":
        return False, torch.float32, "fp32 (cpu)"
    cc_major, cc_minor = torch.cuda.get_device_capability(device)
    if requested == "bf16":
        if cc_major >= 8:
            return True, torch.bfloat16, f"bf16 (cc {cc_major}.{cc_minor})"
        print(
            f"  [warn] bf16 requested on pre-Ampere GPU (cc {cc_major}.{cc_minor}); "
            "falling back to fp32 to prevent numerical instability."
        )
        return False, torch.float32, f"fp32 (fallback from bf16, cc {cc_major}.{cc_minor})"
    if requested == "fp32":
        return False, torch.float32, f"fp32 (cc {cc_major}.{cc_minor})"
    # auto
    if cc_major >= 8:
        return True, torch.bfloat16, f"bf16 (auto, cc {cc_major}.{cc_minor})"
    return False, torch.float32, f"fp32 (auto, cc {cc_major}.{cc_minor})"


def build_model(model_path: Path, device: torch.device) -> torch.nn.Module:
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    print(f"Loading model from {model_path} ...")
    model, ckpt_info = load_enformer_checkpoint(
        model_path,
        backbone="custom_enformer",
        num_labels=18,
        num_transformer_layers=11,
        map_location=device,
        use_checkpointing=False,
    )
    resolved_backbone = ckpt_info["backbone"]
    src = "checkpoint metadata" if ckpt_info["from_metadata"] else "state_dict keys"
    print(
        f"  Reconstructed {resolved_backbone} with "
        f"num_transformer_layers={model.num_transformer_layers} (from {src})."
    )
    for line in format_parameter_summary(
        model.parameter_summary(), model.num_transformer_layers, backbone=resolved_backbone
    ):
        print("  " + line)
    if model.num_transformer_layers != 11:
        raise RuntimeError(
            f"Expected full-strength 11-layer Custom Enformer, got {model.num_transformer_layers}"
        )
    model.to(device)
    model.eval()
    return model


def predict_contig(
    model: torch.nn.Module,
    seq: str,
    device: torch.device,
    use_autocast: bool,
    autocast_dtype: torch.dtype,
    batch_size: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run sliding-window inference on a linear contig sequence.

    Returns arrays of length (n_windows * 896):
      probs:      float32 [N, 18]
      preds:      uint8   [N] (0..17 class indices)
      starts:     int64   [N]
      ends:       int64   [N]
      window_idx: int32   [N]
    """
    seq_len = len(seq)
    if seq_len < WINDOW_SIZE:
        raise ValueError(f"Contig length {seq_len} < Enformer window size {WINDOW_SIZE}")

    enc = encode_dna(seq)
    w_starts = list(range(0, seq_len - WINDOW_SIZE + 1, STRIDE))
    n_win = len(w_starts)
    total_bins = n_win * N_BINS

    probs_all = np.empty((total_bins, 18), dtype=np.float32)
    preds_all = np.empty(total_bins, dtype=np.uint8)
    starts_all = np.empty(total_bins, dtype=np.int64)
    ends_all = np.empty(total_bins, dtype=np.int64)
    widx_all = np.empty(total_bins, dtype=np.int32)

    out_pos = 0
    for b0 in range(0, n_win, batch_size):
        batch_ws = w_starts[b0 : b0 + batch_size]
        batch_np = np.stack([enc[ws : ws + WINDOW_SIZE] for ws in batch_ws], axis=0)
        tensor = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)

        with torch.inference_mode():
            with torch.amp.autocast(
                device_type="cuda" if device.type == "cuda" else "cpu",
                dtype=autocast_dtype,
                enabled=use_autocast,
            ):
                logits = model(tensor)  # [B, 896, 18]
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

        if not np.all(np.isfinite(probs)):
            raise RuntimeError(f"Non-finite probabilities detected at windows {batch_ws}!")

        for j, ws in enumerate(batch_ws):
            wi = b0 + j
            p = probs[j]
            s = out_pos
            e = out_pos + N_BINS
            probs_all[s:e] = p
            preds_all[s:e] = p.argmax(axis=-1).astype(np.uint8)
            pred_start = ws + FLANK
            bin_starts = pred_start + np.arange(N_BINS, dtype=np.int64) * BIN_SIZE
            starts_all[s:e] = bin_starts
            ends_all[s:e] = bin_starts + BIN_SIZE
            widx_all[s:e] = wi
            out_pos = e

    return probs_all, preds_all, starts_all, ends_all, widx_all


def write_bed9_gz(merged_dfs: List[pd.DataFrame], out_path: Path) -> int:
    """Write merged 18-state ChromHMM annotations as IGV/UCSC-ready BED9.gz."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full = pd.concat(merged_dfs, ignore_index=True)
    bed = pd.DataFrame(
        {
            "chrom": full["chrom"],
            "start": full["start"].astype(int),
            "end": full["end"].astype(int),
            "name": full["name"],
            "score": 0,
            "strand": ".",
            "thickStart": full["start"].astype(int),
            "thickEnd": full["end"].astype(int),
            "itemRgb": full["name"].map(lambda s: ROADMAP_18STATE_RGB.get(s, "128,128,128")),
        }
    )
    with gzip.open(out_path, "wt") as f:
        bed.to_csv(f, sep="\t", header=False, index=False)
    return len(bed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 11T Custom Enformer (18-state) inference on pangenome haplotype FASTAs."
    )
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--cell_tag", type=str, required=True, help="e.g. IHECRE00000001")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_EXP_DIR / "data" / "metadata" / "haplotypes.json",
        help="Path to haplotypes.json created by fetch_or_prepare_pangenome_subset.py",
    )
    parser.add_argument(
        "--haplotypes",
        nargs="*",
        default=None,
        help="Optional subset of hap_id entries to run (default: all in manifest).",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=_EXP_DIR / "predictions",
        help="Output directory for BED.GZ and _probs.npz files.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="auto",
        choices=("auto", "bf16", "fp32"),
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_threads", type=int, default=0, help="Optional torch CPU thread count (0 = default).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    hap_entries = json.loads(args.manifest.read_text())
    if args.haplotypes:
        keep = set(args.haplotypes)
        hap_entries = [h for h in hap_entries if h["hap_id"] in keep]
    if not hap_entries:
        raise ValueError("No haplotypes selected for inference.")

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if args.num_threads > 0 and device.type == "cpu":
        torch.set_num_threads(args.num_threads)
    use_autocast, autocast_dtype, prec_label = resolve_precision(args.mixed_precision, device)

    print("=" * 78)
    print("Pangenome 18-State Custom Enformer (11T) Inference")
    print("=" * 78)
    print(f"  model_path     : {args.model_path}")
    print(f"  cell_tag       : {args.cell_tag}")
    print(f"  device         : {device}")
    print(f"  precision      : {prec_label}")
    print(f"  batch_size     : {args.batch_size}")
    print(f"  haplotypes     : {[h['hap_id'] for h in hap_entries]}")
    print(f"  out_dir        : {out_dir}")
    print("=" * 78)

    if args.dry_run:
        assert args.model_path.exists(), f"Missing model checkpoint: {args.model_path}"
        for h in hap_entries:
            fp = Path(h["fasta_path"])
            assert fp.exists(), f"Missing FASTA: {fp}"
            print(f"  [dry-run OK] {h['hap_id']}: {fp} ({fp.stat().st_size / 1e6:.2f} MB)")
        return

    model = build_model(args.model_path, device)
    t_all = time.perf_counter()
    runtime_records = []

    for h in hap_entries:
        hap_id = h["hap_id"]
        fa_path = Path(h["fasta_path"])
        bed_out = out_dir / f"{hap_id}_{args.cell_tag}.bed.gz"
        npz_out = out_dir / f"{hap_id}_{args.cell_tag}_probs.npz"

        if bed_out.exists() and npz_out.exists() and not args.overwrite:
            print(f"\n[{hap_id}] Outputs already exist; skipping (use --overwrite to rerun).")
            continue

        print(f"\n[{hap_id}] Reading FASTA {fa_path} ...")
        contigs = read_fasta(fa_path)
        t0 = time.perf_counter()

        npz_payload: Dict[str, np.ndarray] = {
            "state_names": np.array(STATE_NAMES),
            "metadata_json": np.array(
                json.dumps(
                    {
                        "hap_id": hap_id,
                        "cell_tag": args.cell_tag,
                        "model_path": str(args.model_path),
                        "precision": prec_label,
                        "window_size": WINDOW_SIZE,
                        "n_bins_per_window": N_BINS,
                        "bin_size": BIN_SIZE,
                        "stride": STRIDE,
                        "flank": FLANK,
                        "contigs": [c[0] for c in contigs],
                    }
                )
            ),
        }
        merged_dfs: List[pd.DataFrame] = []
        total_windows = 0
        total_bins = 0

        for contig_name, seq in contigs:
            tc0 = time.perf_counter()
            probs, preds, starts, ends, widx = predict_contig(
                model,
                seq,
                device=device,
                use_autocast=use_autocast,
                autocast_dtype=autocast_dtype,
                batch_size=args.batch_size,
            )
            dt_c = time.perf_counter() - tc0
            n_win = len(seq) >= WINDOW_SIZE and int(widx[-1]) + 1 or 0
            total_windows += n_win
            total_bins += len(preds)

            npz_payload[f"{contig_name}__probs"] = probs
            npz_payload[f"{contig_name}__preds"] = preds
            npz_payload[f"{contig_name}__starts"] = starts
            npz_payload[f"{contig_name}__ends"] = ends
            npz_payload[f"{contig_name}__window_idx"] = widx

            # Merge adjacent same-state bins (1-indexed state for merge_bed_intervals)
            bin_tuples = [
                (contig_name, int(s), int(e), int(c) + 1)
                for s, e, c in zip(starts, ends, preds)
            ]
            mdf = merge_bed_intervals(bin_tuples, state_names=STATE_NAMES)
            merged_dfs.append(mdf)
            print(
                f"  {contig_name:<20s}: len={len(seq):>10,d} bp | {n_win:>2d} windows | "
                f"{len(preds):>6,d} bins -> {len(mdf):>5,d} BED intervals ({dt_c:.2f}s)"
            )

        n_intervals = write_bed9_gz(merged_dfs, bed_out)
        np.savez_compressed(npz_out, **npz_payload)
        dt = time.perf_counter() - t0
        wps = total_windows / max(dt, 1e-6)
        print(
            f"  Saved {n_intervals:,} BED9 intervals -> {bed_out.name} "
            f"({bed_out.stat().st_size / 1e3:.1f} KB)"
        )
        print(
            f"  Saved probability arrays -> {npz_out.name} "
            f"({npz_out.stat().st_size / 1e6:.2f} MB) | {dt:.2f}s ({wps:.2f} win/s)"
        )
        runtime_records.append(
            {
                "hap_id": hap_id,
                "cell_tag": args.cell_tag,
                "windows": total_windows,
                "bins": total_bins,
                "bed_intervals": n_intervals,
                "seconds": round(dt, 3),
                "windows_per_sec": round(wps, 3),
                "precision": prec_label,
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            }
        )

    total_dt = time.perf_counter() - t_all
    rt_suffix = (
        f"{args.cell_tag}_{hap_entries[0]['hap_id']}"
        if len(hap_entries) == 1
        else args.cell_tag
    )
    rt_path = _EXP_DIR / "results" / f"inference_runtime_{rt_suffix}.json"
    rt_path.parent.mkdir(parents=True, exist_ok=True)
    rt_path.write_text(
        json.dumps(
            {
                "cell_tag": args.cell_tag,
                "model_path": str(args.model_path),
                "precision": prec_label,
                "total_seconds": round(total_dt, 3),
                "runs": runtime_records,
            },
            indent=2,
        )
    )
    print(f"\nAll done for {args.cell_tag} in {total_dt:.2f}s. Runtime log: {rt_path}")


if __name__ == "__main__":
    main()

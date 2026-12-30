#!/usr/bin/env python3
"""Evaluate a saved Genentech 1T Iso-Parameter Control checkpoint on held-out test shards."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.genentech_iso_param_model import format_isoparam_summary, load_genentech_isoparam_checkpoint
from src.metrics import (
    NUM_CLASSES,
    STATE_NAMES,
    compute_comprehensive_metrics,
    compute_metrics,
    format_final_report,
    format_progress_report,
    new_confusion,
    plot_confusion_matrix,
    update_confusion,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Genentech 1T Iso-Parameter Control")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--print_every", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model_path = Path(args.model_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Genentech 1T Iso-Param model from {model_path} ...")
    model, ckpt_info = load_genentech_isoparam_checkpoint(
        model_path,
        num_labels=NUM_CLASSES,
        crop_len=320,
        map_location=device,
        gradient_checkpointing="false",
    )
    param_summary = model.parameter_summary()
    for line in format_isoparam_summary(param_summary, model.n_ffn_blocks, model.ffn_hidden_dim):
        print(line)
    model.to(device)
    model.eval()

    from src.enformer_dataset import ShardedChromatinDataset

    dataset = ShardedChromatinDataset(Path(args.data_dir).resolve(), shuffle=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size)
    print(f"Found {len(dataset.files)} parquet file(s) in {args.data_dir}.")

    confusion = new_confusion(NUM_CLASSES)
    step = 0
    total_bins_processed = 0
    amp_dtype = torch.bfloat16 if args.mixed_precision == "bf16" else torch.float16 if args.mixed_precision == "fp16" else torch.float32
    amp_enabled = args.mixed_precision in ("bf16", "fp16") and device.type == "cuda"
    device_type = "cuda" if device.type == "cuda" else "cpu"

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(inputs)
            preds = logits.argmax(dim=-1)
            update_confusion(confusion, labels.cpu().numpy().ravel(), preds.cpu().numpy().ravel())
            total_bins_processed += int(labels.numel())
            step += 1
            if step % args.print_every == 0:
                print(format_progress_report(compute_metrics(confusion), step, total_bins_processed))
                print()

    full_metrics = compute_comprehensive_metrics(confusion, STATE_NAMES)
    full_metrics["model_type"] = "Genentech1TIsoParamModel"
    full_metrics["n_transformers"] = 1
    full_metrics["num_transformer_layers"] = 1
    full_metrics["n_ffn_blocks"] = int(model.n_ffn_blocks)
    full_metrics["ffn_hidden_dim"] = int(model.ffn_hidden_dim)
    full_metrics["residual_init"] = model.residual_init
    full_metrics["parameter_summary"] = param_summary
    full_metrics["checkpoint_path"] = str(model_path)

    print(format_final_report(compute_metrics(confusion), total_bins_processed))

    (output_dir / "metrics.json").write_text(json.dumps(full_metrics, indent=2, default=str), encoding="utf-8")
    with open(output_dir / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_idx", "state_name", "support", "predicted_count", "accuracy", "recall", "precision", "f1_score"],
        )
        writer.writeheader()
        writer.writerows(full_metrics["per_class"])
    np.savetxt(output_dir / "confusion_matrix.csv", confusion, delimiter=",", fmt="%d")
    try:
        plot_confusion_matrix(
            confusion,
            STATE_NAMES,
            f"Confusion Matrix — Genentech 1T Iso-Param (229.9M, {total_bins_processed:,} bins)",
            output_dir / "confusion_matrix.png",
        )
    except Exception as exc:
        print(f"WARNING: could not plot confusion matrix PNG: {exc}")

    print("\nGenentech 1T Iso-Param evaluation finished successfully.")


if __name__ == "__main__":
    main()

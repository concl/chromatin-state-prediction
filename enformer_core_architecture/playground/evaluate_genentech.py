#!/usr/bin/env python3
"""Evaluate a saved Genentech Enformer chromatin-state classifier on a test dataset.

Evaluates the fine-tuned Genentech Enformer model on the held-out test shards,
computing overall accuracy, balanced accuracy, per-class precision, recall, and F1,
macro-F1, weighted-F1, and generating confusion matrix CSV and PNG outputs.

Usage:
    python playground/evaluate_genentech.py \
        --model_path checkpoints/genentech_best.pt \
        --data_dir /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/shared_data/binned_dataframe_IHECRE00000001/test_shards \
        --output_dir results \
        --batch_size 1 \
        --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from architecture.enformer_dataset import ShardedChromatinDataset
from architecture.genentech_model import (
    add_genentech_backbone_args,
    format_genentech_parameter_summary,
    load_genentech_checkpoint,
    resolve_explicit_backbone,
)
from architecture.metrics import (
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate Genentech Enformer chromatin-state classifier")
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="Path to the saved Genentech model .pt checkpoint",
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Directory containing evaluation/test parquet shards",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--print_every", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--output_dir", type=str, default="results",
        help="Directory to write metrics and confusion matrices",
    )
    parser.add_argument(
        "--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"],
    )
    add_genentech_backbone_args(parser, track_explicit=True)
    args = parser.parse_args()

    requested_backbone = resolve_explicit_backbone(args)

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model_path = Path(args.model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("evaluate_genentech.py configuration")
    print("=" * 78)
    for key, value in [
        ("model_path", str(model_path)),
        ("backbone", requested_backbone or "auto (from checkpoint)"),
        ("data_dir", str(args.data_dir)),
        ("batch_size", args.batch_size),
        ("print_every", args.print_every),
        ("device", str(device)),
        ("mixed_precision", args.mixed_precision),
        ("output_dir", str(output_dir)),
    ]:
        print(f"  {key:<20s}: {value}")
    print("=" * 78)
    print()

    # Load Genentech model architecture and weights
    print(f"Loading Genentech Enformer model from {model_path} ...")
    model, ckpt_info = load_genentech_checkpoint(
        model_path,
        backbone=requested_backbone,
        num_labels=NUM_CLASSES,
        crop_len=320,
        map_location=device,
        gradient_checkpointing="false",
    )
    src = "checkpoint metadata" if ckpt_info["from_metadata"] else "state_dict keys"
    print(
        f"Reconstructed backbone={ckpt_info['backbone']} "
        f"(n_transformers={ckpt_info['n_transformers']}, from {src})."
    )
    param_summary = model.parameter_summary()
    for line in format_genentech_parameter_summary(
        param_summary, ckpt_info["backbone"], ckpt_info["n_transformers"]
    ):
        print(line)
    model.to(device)
    model.eval()
    print("Model loaded successfully.")

    # Load test dataset
    data_path = Path(args.data_dir).resolve()
    print(f"Loading dataset from {data_path} ...")
    dataset = ShardedChromatinDataset(data_path, shuffle=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size)
    print(f"Found {len(dataset.files)} parquet file(s) in evaluation directory.")

    confusion = new_confusion(NUM_CLASSES)
    step = 0
    total_bins_processed = 0

    amp_dtype = (
        torch.bfloat16 if args.mixed_precision == "bf16"
        else torch.float16 if args.mixed_precision == "fp16"
        else torch.float32
    )
    amp_enabled = args.mixed_precision in ("bf16", "fp16") and device.type == "cuda"

    print("\n=== Starting Genentech Enformer Evaluation ===\n")

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)       # [B, 196608]
            labels = labels.to(device)       # [B, 896] 0-indexed

            device_type = "cuda" if device.type == "cuda" else "cpu"
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(inputs)       # [B, 896, 18]

            predictions = logits.argmax(dim=-1)  # [B, 896]

            preds_flat = predictions.cpu().numpy().ravel()
            labels_flat = labels.cpu().numpy().ravel()
            update_confusion(confusion, labels_flat, preds_flat)

            total_bins_processed += len(preds_flat)
            step += 1

            if step % args.print_every == 0:
                step_metrics = compute_metrics(confusion)
                print(format_progress_report(step_metrics, step, total_bins_processed))
                print()

    # Final metrics computation
    full_metrics = compute_comprehensive_metrics(confusion, STATE_NAMES)
    full_metrics["backbone"] = ckpt_info["backbone"]
    full_metrics["n_transformers"] = int(ckpt_info["n_transformers"])
    full_metrics["num_transformer_layers"] = int(ckpt_info["n_transformers"])
    full_metrics["parameter_summary"] = param_summary
    full_metrics["checkpoint_path"] = str(model_path)
    basic_metrics = compute_metrics(confusion)

    # Standard report matching evaluate_enformer.py layout
    print(format_final_report(basic_metrics, total_bins_processed))

    # Save metrics JSON
    metrics_json_path = output_dir / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2, default=str)
    print(f"\nMetrics JSON saved to {metrics_json_path}")

    # Save per-class metrics CSV
    per_class_csv_path = output_dir / "per_class_metrics.csv"
    with open(per_class_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_idx",
                "state_name",
                "support",
                "predicted_count",
                "accuracy",
                "recall",
                "precision",
                "f1_score",
            ],
        )
        writer.writeheader()
        writer.writerows(full_metrics["per_class"])
    print(f"Per-class metrics CSV saved to {per_class_csv_path}")

    # Save confusion matrix CSV
    confusion_csv_path = output_dir / "confusion_matrix.csv"
    np.savetxt(confusion_csv_path, confusion, delimiter=",", fmt="%d")
    print(f"Confusion matrix CSV saved to {confusion_csv_path}")

    # Save confusion matrix PNG
    confusion_png_path = output_dir / "confusion_matrix.png"
    try:
        plot_confusion_matrix(
            confusion,
            STATE_NAMES,
            f"Confusion Matrix — Genentech {ckpt_info['backbone']} ({ckpt_info['n_transformers']}T, {total_bins_processed:,} bins)",
            confusion_png_path,
        )
    except Exception as e:
        print(f"WARNING: could not plot confusion matrix PNG: {e}")

    print("\nGenentech Enformer evaluation finished successfully.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate a saved Genentech Enformer chromatin-state classifier on a test dataset.

Evaluates the fine-tuned Genentech Enformer model on the held-out test shards,
computing overall accuracy, balanced accuracy, per-class precision, recall, and F1,
macro-F1, weighted-F1, and generating confusion matrix CSV and PNG outputs.

Usage:
    python playground/evaluate_genentech.py \
        --model_path playground/genentech/checkpoints/genentech_best.pt \
        --data_dir sample/binned_dataframe_IHECRE00000001/test_shards \
        --output_dir playground/genentech/results \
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

from templates.enformer_dataset import ShardedChromatinDataset
from templates.genentech_model import GenentechEnformerForSequenceClassification
from templates.metrics import (
    NUM_CLASSES,
    STATE_NAMES,
    compute_metrics,
    format_final_report,
    format_progress_report,
    new_confusion,
    plot_confusion_matrix,
    update_confusion,
)


def compute_comprehensive_metrics(confusion: np.ndarray, state_names: list[str]) -> dict:
    """Compute overall, per-class, macro, and weighted metrics from confusion matrix.

    Args:
        confusion: [num_classes, num_classes] array where confusion[i, j] is
            true class i predicted as class j.
        state_names: List of state names.

    Returns:
        Dictionary with all scalar and per-class metrics.
    """
    num_classes = len(state_names)
    total_samples = float(confusion.sum())
    total_per_class = confusion.sum(axis=1)       # true counts (support)
    pred_per_class = confusion.sum(axis=0)        # predicted counts
    correct_per_class = np.diag(confusion)        # true positives

    per_class_recall = np.zeros(num_classes, dtype=np.float64)
    per_class_precision = np.zeros(num_classes, dtype=np.float64)
    per_class_f1 = np.zeros(num_classes, dtype=np.float64)

    for i in range(num_classes):
        if total_per_class[i] > 0:
            per_class_recall[i] = correct_per_class[i] / total_per_class[i]
        if pred_per_class[i] > 0:
            per_class_precision[i] = correct_per_class[i] / pred_per_class[i]
        denom = per_class_precision[i] + per_class_recall[i]
        if denom > 0:
            per_class_f1[i] = 2.0 * (per_class_precision[i] * per_class_recall[i]) / denom

    present_mask = total_per_class > 0
    balanced_acc = float(per_class_recall[present_mask].mean()) if present_mask.any() else 0.0
    overall_acc = float(correct_per_class.sum() / total_samples) if total_samples > 0 else 0.0
    macro_f1 = float(per_class_f1[present_mask].mean()) if present_mask.any() else 0.0
    weighted_f1 = (
        float((per_class_f1 * total_per_class).sum() / total_samples)
        if total_samples > 0 else 0.0
    )

    per_class_records = []
    for i, name in enumerate(state_names):
        per_class_records.append({
            "class_idx": i,
            "state_name": name,
            "support": int(total_per_class[i]),
            "predicted_count": int(pred_per_class[i]),
            "accuracy": float(per_class_recall[i]),
            "recall": float(per_class_recall[i]),
            "precision": float(per_class_precision[i]),
            "f1_score": float(per_class_f1[i]),
        })

    return {
        "overall_acc": overall_acc,
        "balanced_acc": balanced_acc,
        "macro_recall": balanced_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "total_bins": int(total_samples),
        "per_class": per_class_records,
    }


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
        "--output_dir", type=str, default="playground/genentech/results",
        help="Directory to write metrics and confusion matrices",
    )
    parser.add_argument(
        "--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"],
    )
    args = parser.parse_args()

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
    model = GenentechEnformerForSequenceClassification(num_labels=NUM_CLASSES, crop_len=320)
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if any(k.startswith("model.") for k in state_dict.keys()):
        state_dict = {k[6:] if k.startswith("model.") else k: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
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
            f"Confusion Matrix — Genentech Enformer ({total_bins_processed:,} bins)",
            confusion_png_path,
        )
    except Exception as e:
        print(f"WARNING: could not plot confusion matrix PNG: {e}")

    print("\nGenentech Enformer evaluation finished successfully.")


if __name__ == "__main__":
    main()

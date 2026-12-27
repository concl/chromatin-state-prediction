#!/usr/bin/env python3
"""Evaluate a saved Genentech Enformer classifier (1T or expanded 11T) on test shards."""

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

from genentech_11tx_ablation.genentech_model import (
    VALID_INIT_STRATEGIES,
    format_genentech_parameter_summary,
    load_genentech_checkpoint,
)
from templates.metrics import (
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
    parser = argparse.ArgumentParser(
        description="Evaluate Genentech Enformer chromatin-state classifier (1T or 11T)"
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to saved .pt/.ckpt checkpoint")
    parser.add_argument("--data_dir", type=str, required=True, help="Evaluation parquet shards directory")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--print_every", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default="genentech_11tx_ablation/results_IHECRE00000001")
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument(
        "--num_transformer_layers", type=int, default=None,
        help="Optional explicit transformer block count check (auto-detected from checkpoint if omitted).",
    )
    parser.add_argument(
        "--init_strategy", type=str, default=None, choices=list(VALID_INIT_STRATEGIES),
        help="Optional init_strategy metadata annotation (auto-read from checkpoint if present).",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model_path = Path(args.model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("genentech_11tx_ablation/evaluate_genentech.py configuration")
    print("=" * 78)
    for key, value in [
        ("model_path", str(model_path)),
        ("data_dir", str(args.data_dir)),
        ("batch_size", args.batch_size),
        ("print_every", args.print_every),
        ("device", str(device)),
        ("mixed_precision", args.mixed_precision),
        ("num_transformer_layers", args.num_transformer_layers if args.num_transformer_layers is not None else "auto (from checkpoint)"),
        ("init_strategy", args.init_strategy or "auto (from checkpoint)"),
        ("output_dir", str(output_dir)),
    ]:
        print(f"  {key:<24s}: {value}")
    print("=" * 78)
    print()

    print(f"Loading Genentech Enformer model from {model_path} ...")
    model, ckpt_info = load_genentech_checkpoint(
        model_path,
        num_labels=NUM_CLASSES,
        crop_len=320,
        num_transformer_layers=args.num_transformer_layers,
        map_location=device,
        gradient_checkpointing="false",
    )
    src = "checkpoint metadata" if ckpt_info["from_metadata"] else "state_dict keys"
    init_strategy = args.init_strategy or ckpt_info["init_strategy"]
    print(
        f"Reconstructed Genentech Enformer: num_transformer_layers={model.n_transformers}, "
        f"init_strategy={init_strategy} (from {src})."
    )
    param_summary = model.parameter_summary()
    for line in format_genentech_parameter_summary(param_summary, model.n_transformers):
        print(line)
    print()

    model.to(device)
    model.eval()

    from templates.enformer_dataset import ShardedChromatinDataset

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
    device_type = "cuda" if device.type == "cuda" else "cpu"

    print("\n=== Starting Genentech Enformer Evaluation ===\n")

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(inputs)

            predictions = logits.argmax(dim=-1)
            update_confusion(confusion, labels.cpu().numpy().ravel(), predictions.cpu().numpy().ravel())

            total_bins_processed += int(labels.numel())
            step += 1

            if step % args.print_every == 0:
                step_metrics = compute_metrics(confusion)
                print(format_progress_report(step_metrics, step, total_bins_processed))
                print()

    full_metrics = compute_comprehensive_metrics(confusion, STATE_NAMES)
    full_metrics["num_transformer_layers"] = int(model.n_transformers)
    full_metrics["init_strategy"] = init_strategy
    full_metrics["parameter_summary"] = param_summary
    full_metrics["checkpoint_path"] = str(model_path)

    basic_metrics = compute_metrics(confusion)
    print(format_final_report(basic_metrics, total_bins_processed))

    metrics_json_path = output_dir / "metrics.json"
    metrics_json_path.write_text(json.dumps(full_metrics, indent=2, default=str), encoding="utf-8")
    print(f"\nMetrics JSON saved to {metrics_json_path}")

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

    confusion_csv_path = output_dir / "confusion_matrix.csv"
    np.savetxt(confusion_csv_path, confusion, delimiter=",", fmt="%d")
    print(f"Confusion matrix CSV saved to {confusion_csv_path}")

    confusion_png_path = output_dir / "confusion_matrix.png"
    try:
        plot_confusion_matrix(
            confusion,
            STATE_NAMES,
            f"Confusion Matrix — Genentech Enformer ({model.n_transformers}T, {total_bins_processed:,} bins)",
            confusion_png_path,
        )
    except Exception as exc:
        print(f"WARNING: could not plot confusion matrix PNG: {exc}")

    print("\nGenentech Enformer evaluation finished successfully.")


if __name__ == "__main__":
    main()

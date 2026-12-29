#!/usr/bin/env python3
"""Evaluate a saved Enformer chromatin-state classifier on a validation dataset.

Computes per-class accuracy and balanced accuracy (average of per-class
accuracies, which gives equal weight to rare and common classes).
Prints intermediate results every --print_every steps so you can monitor
how performance evolves across different genomic regions.

The metric arithmetic and report formatting live in ``src.metrics`` so
that the per-epoch validation inside the training loop reports identical
numbers in an identical format (checkpoint selection depends on balanced
accuracy computed exactly this way).

Usage:
    python scripts/evaluate_enformer.py \
        --model_path checkpoints/enformer_step_100.pt \
        --data_dir /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/shared_data/binned_dataframe_enformer/valid_shards \
        --batch_size 1
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Must import the model and dataset classes from the training script
sys.path.insert(0, str(Path(__file__).resolve().parent))
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from finetune_enformer import EnformerForSequenceClassification, ShardedChromatinDataset
from src.enformer_multitask import load_split_checkpoint, resolve_head_path
from src.enformer_trainer import (
    add_backbone_arg,
    add_transformer_ablation_args,
    format_parameter_summary,
    load_enformer_checkpoint,
    resolve_num_transformer_layers,
    resolve_requested_backbone,
)

# Re-exported for backwards compatibility: these names used to be defined in
# this module, and other scripts may still import them from here.
from src.metrics import (  # noqa: F401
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
    parser = argparse.ArgumentParser(description="Evaluate Enformer chromatin-state classifier")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to a single-file .pt model checkpoint "
                             "(single-cell-type runs). Required unless "
                             "--trunk_path is given.")
    parser.add_argument("--trunk_path", type=str, default=None,
                        help="Multitask runs: shared trunk checkpoint (trunk.pt). "
                             "Combine with --cell_type_tag (or --head_path).")
    parser.add_argument("--cell_type_tag", type=str, default=None,
                        help="Multitask runs: cell-type tag whose head to load; "
                             "resolved as head_<TAG>.pt beside --trunk_path.")
    parser.add_argument("--head_path", type=str, default=None,
                        help="Multitask runs: explicit per-cell-type head path, "
                             "overriding the --cell_type_tag convention.")
    parser.add_argument("--data_dir", type=str, default=str((_PROJECT_ROOT.parent / "enformer_core_architecture" / "shared_data") / "binned_dataframe_enformer" / "valid_shards"),
                        help="Directory containing validation parquet shards")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for evaluation")
    parser.add_argument("--print_every", type=int, default=50,
                        help="Print intermediate per-class accuracy every N steps")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run evaluation on (cuda or cpu)")
    parser.add_argument("--mixed_precision", type=str, default="bf16",
                        choices=["no", "fp16", "bf16"],
                        help="Autocast precision on CUDA (default: bf16)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Optional directory to save metrics.json, "
                             "per_class_metrics.csv, confusion_matrix.csv, and "
                             "confusion_matrix.png")
    add_backbone_arg(parser)
    add_transformer_ablation_args(parser)
    args = parser.parse_args()

    requested_layers = resolve_num_transformer_layers(args, parser)
    requested_backbone = resolve_requested_backbone(args)
    if args.trunk_path and requested_backbone == "genentech_grelu":
        parser.error("--backbone genentech_grelu is only supported with single-file --model_path checkpoints.")

    if not args.model_path and not args.trunk_path:
        parser.error("one of --model_path or --trunk_path is required")
    if args.trunk_path and not (args.cell_type_tag or args.head_path):
        parser.error("--trunk_path requires --cell_type_tag (or --head_path)")
    if (args.cell_type_tag or args.head_path) and not args.trunk_path:
        parser.error("--cell_type_tag/--head_path require --trunk_path")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    trunk_path = Path(args.trunk_path).resolve() if args.trunk_path else None
    head_path = None
    if trunk_path:
        head_path = (
            Path(args.head_path).resolve() if args.head_path
            else resolve_head_path(trunk_path, args.cell_type_tag)
        )

    # ----- Unconditional full-configuration header -----
    # Printed on every run, default flags or not, so two logs can be compared
    # by reading their headers instead of diffing the runs line by line.
    print("=" * 78)
    print("evaluate_enformer.py configuration")
    print("=" * 78)
    for key, value in [
        ("checkpoint source", "shared trunk + head" if trunk_path else "single-file"),
        ("model_path", args.model_path or "(n/a)"),
        ("trunk_path", trunk_path or "(n/a)"),
        ("cell_type_tag", args.cell_type_tag or "(n/a)"),
        ("head_path", head_path or "(n/a)"),
        ("data_dir", args.data_dir),
        ("batch_size", args.batch_size),
        ("print_every", args.print_every),
        ("device", str(device)),
        ("mixed_precision", args.mixed_precision),
        ("backbone", requested_backbone or "auto (from checkpoint)"),
        ("num_transformer_layers", requested_layers if requested_layers is not None else "auto (from checkpoint)"),
        ("output_dir", args.output_dir or "(none)"),
    ]:
        print(f"  {key:<24s}: {value}")
    print("=" * 78)
    print()
    print(f"Using device: {device}")

    # --- Load model ---
    if trunk_path:
        for path, what in ((trunk_path, "trunk"), (head_path, "head")):
            if not path.exists():
                raise FileNotFoundError(f"Multitask {what} checkpoint not found: {path}")
        print(f"Loading shared trunk from {trunk_path} and head from {head_path}...")
        model = load_split_checkpoint(
            trunk_path,
            head_path,
            num_labels=18,
            map_location=device,
            num_transformer_layers=requested_layers,
        )
        # Name the confusion-matrix PNGs after the cell type, not "trunk", so a
        # multitask pilot's per-cell-type outputs stay distinguishable.
        model_name = f"trunk_{args.cell_type_tag or head_path.stem}"
        resolved_backbone = "custom_enformer"
    else:
        model_path = Path(args.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")
        print(f"Loading model from {model_path}...")
        model, ckpt_info = load_enformer_checkpoint(
            model_path,
            backbone=requested_backbone,
            num_labels=18,
            num_transformer_layers=requested_layers,
            map_location=device,
            use_checkpointing=False,
        )
        resolved_backbone = ckpt_info["backbone"]
        src = "checkpoint metadata" if ckpt_info["from_metadata"] else "state_dict keys"
        print(
            f"Reconstructed {resolved_backbone} with "
            f"num_transformer_layers={model.num_transformer_layers} (from {src})."
        )
        model_name = model_path.stem

    param_summary = model.parameter_summary()
    for line in format_parameter_summary(
        param_summary, model.num_transformer_layers, backbone=resolved_backbone
    ):
        print(line)

    model.to(device)
    model.eval()
    print("Model loaded successfully.")

    # --- Load validation dataset ---
    data_dir_path = Path(__file__).resolve().parent / args.data_dir
    print(f"Loading validation data from {data_dir_path.resolve()}...")
    dataset = ShardedChromatinDataset(data_dir_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size)
    print(f"Found {len(dataset.files)} parquet file(s) in validation directory.")

    # --- Accumulators ---
    confusion = new_confusion()

    step = 0
    total_bins_processed = 0

    # Output directory for confusion matrices (model_name set during loading)
    temp_dir = Path(__file__).resolve().parent / "temp"
    temp_dir.mkdir(exist_ok=True)

    amp_dtype = (
        torch.bfloat16 if args.mixed_precision == "bf16"
        else torch.float16 if args.mixed_precision == "fp16"
        else torch.float32
    )
    amp_enabled = args.mixed_precision in ("bf16", "fp16") and device.type == "cuda"
    device_type = "cuda" if device.type == "cuda" else "cpu"

    print("\n=== Starting evaluation ===\n")

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)       # [B, 196608]
            labels = labels.to(device)       # [B, 896] - 0-indexed

            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(inputs)       # [B, 896, 18]

            predictions = logits.argmax(dim=-1)  # [B, 896]

            preds_flat = predictions.cpu().numpy().ravel()
            labels_flat = labels.cpu().numpy().ravel()
            update_confusion(confusion, labels_flat, preds_flat)

            total_bins_processed += len(preds_flat)
            step += 1

            # --- Print intermediate results ---
            if step % args.print_every == 0:
                metrics = compute_metrics(confusion)
                print(format_progress_report(metrics, step, total_bins_processed))

                # Save intermediate confusion matrix
                cm_path = temp_dir / f"{model_name}_step{step}_confusion.png"
                plot_confusion_matrix(
                    confusion,
                    STATE_NAMES,
                    f"Confusion Matrix — {model_name}  |  Step {step} ({total_bins_processed:,} bins)",
                    cm_path,
                )
                print()

    # --- Final results ---
    metrics = compute_metrics(confusion)
    print(format_final_report(metrics, total_bins_processed))

    # Save final confusion matrix
    cm_path = temp_dir / f"{model_name}_final_confusion.png"
    plot_confusion_matrix(
        confusion,
        STATE_NAMES,
        f"Confusion Matrix — {model_name}  |  Final ({total_bins_processed:,} bins)",
        cm_path,
    )

    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        full_metrics = compute_comprehensive_metrics(confusion, STATE_NAMES)
        full_metrics["backbone"] = resolved_backbone
        full_metrics["num_transformer_layers"] = int(model.num_transformer_layers)
        full_metrics["parameter_summary"] = param_summary
        full_metrics["checkpoint_path"] = str(trunk_path or Path(args.model_path).resolve())

        metrics_json_path = out_dir / "metrics.json"
        metrics_json_path.write_text(json.dumps(full_metrics, indent=2), encoding="utf-8")
        print(f"Metrics JSON saved to {metrics_json_path}")

        per_class_csv_path = out_dir / "per_class_metrics.csv"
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

        confusion_csv_path = out_dir / "confusion_matrix.csv"
        np.savetxt(confusion_csv_path, confusion, delimiter=",", fmt="%d")
        print(f"Confusion matrix CSV saved to {confusion_csv_path}")

        out_cm_png = out_dir / "confusion_matrix.png"
        plot_confusion_matrix(
            confusion,
            STATE_NAMES,
            f"Confusion Matrix — {model_name} ({model.num_transformer_layers}T, {total_bins_processed:,} bins)",
            out_cm_png,
        )


if __name__ == "__main__":
    main()

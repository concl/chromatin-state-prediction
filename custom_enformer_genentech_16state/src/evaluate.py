"""Evaluation script for 16-State Chromatin Prediction Models.

Computes standardized metrics for Custom Enformer and Genentech models on the exact same
held-out test intervals:
- Overall: Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1
- Per-class: Precision, Recall, F1-score, Support
- Raw and Normalized Confusion Matrix
- Comprehensive textual and structured JSON/CSV reports
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXPERIMENT_ROOT))

from src.dataset import Interval16StateDataset, load_state_mapping
from src.model import CustomEnformer16State, Genentech16StateModel


def evaluate_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    state_names: List[str],
    output_dir: Optional[Path] = None,
    model_name: str = "model",
) -> dict:
    """Calculate and export comprehensive classification metrics."""
    num_classes = len(state_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(targets, preds))
    bal_acc = float(balanced_accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0))

    precision, recall, f1, support = precision_recall_fscore_support(
        targets, preds, labels=labels, zero_division=0
    )

    cm = confusion_matrix(targets, preds, labels=labels)

    per_class_records = []
    for i, state in enumerate(state_names):
        per_class_records.append({
            "state_idx": i,
            "state": state,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
            "support": int(support[i]),
        })
    per_class_df = pd.DataFrame(per_class_records)

    results = {
        "model_name": model_name,
        "total_evaluated_samples": len(targets),
        "num_classes": num_classes,
        "overall_metrics": {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        },
        "per_class_metrics": per_class_records,
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. metrics.json
        (output_dir / f"{model_name}_metrics.json").write_text(json.dumps(results, indent=2))

        # 2. per_class_metrics.csv
        per_class_df.to_csv(output_dir / f"{model_name}_per_class_metrics.csv", index=False)

        # 3. confusion_matrix.csv
        cm_df = pd.DataFrame(cm, index=state_names, columns=state_names)
        cm_df.to_csv(output_dir / f"{model_name}_confusion_matrix.csv")

        # 4. Human-readable evaluation report
        report_lines = [
            "=" * 78,
            f"EVALUATION REPORT: {model_name.upper()}",
            "=" * 78,
            f"Total Evaluated Samples : {len(targets):,}",
            f"Overall Accuracy        : {acc * 100:.2f}%",
            f"Balanced Accuracy       : {bal_acc * 100:.2f}%",
            f"Macro-F1                : {macro_f1:.4f}",
            f"Weighted-F1             : {weighted_f1:.4f}",
            "-" * 78,
            f"{'State':<12s} {'Idx':>3s} {'Precision':>10s} {'Recall':>10s} {'F1-Score':>10s} {'Support':>10s}",
            "-" * 78,
        ]
        for r in per_class_records:
            report_lines.append(
                f"{r['state']:<12s} {r['state_idx']:3d} "
                f"{r['precision']*100:9.2f}% {r['recall']*100:9.2f}% "
                f"{r['f1_score']:10.4f} {r['support']:10d}"
            )
        report_lines.append("=" * 78)
        report_text = "\n".join(report_lines)
        (output_dir / f"{model_name}_evaluation_report.txt").write_text(report_text)
        print(report_text)

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on 16-State Chromatin Benchmark")
    parser.add_argument("--model_type", type=str, required=True, choices=["custom", "genentech"],
                        help="Model to evaluate: 'custom' or 'genentech'")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to checkpoint (best.ckpt for custom, model.ckpt for genentech)")
    parser.add_argument("--test_intervals", type=str, default=None,
                        help="Path to test_intervals.parquet")
    parser.add_argument("--genome_dir", type=str, default=None,
                        help="Path to human genome FASTA directory")
    parser.add_argument("--config", type=str, default=str(EXPERIMENT_ROOT / "config" / "config.json"))
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size (default: 1 for custom, 256 for genentech)")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default=str(EXPERIMENT_ROOT / "results"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    test_path = args.test_intervals or str(EXPERIMENT_ROOT / cfg["data_paths"]["test_intervals"])
    genome_dir = args.genome_dir or str(EXPERIMENT_ROOT.parent / cfg["data_paths"]["genome_dir"])
    output_dir = Path(args.output_dir)
    state_to_idx, idx_to_state = load_state_mapping(EXPERIMENT_ROOT / cfg["state_mapping_file"])
    state_names = [idx_to_state[i] for i in range(len(idx_to_state))]

    device = torch.device(args.device)

    print(f"Loading {args.model_type} model on {device}...")
    if args.model_type == "custom":
        ckpt_path = args.model_path or str(EXPERIMENT_ROOT / "checkpoints" / "best.ckpt")
        model = CustomEnformer16State.load_checkpoint(ckpt_path, device=device)
        model.eval()
        dataset = Interval16StateDataset(
            test_path, genome_dir=genome_dir, mode="custom_enformer",
            state_to_idx=state_to_idx, max_samples=args.max_samples
        )
    else:
        ckpt_path = args.model_path or cfg["genentech_baseline_params"]["local_cached_checkpoint"]
        model = Genentech16StateModel(ckpt_path, device=device)
        model.eval()
        dataset = Interval16StateDataset(
            test_path, genome_dir=genome_dir, mode="genentech",
            state_to_idx=state_to_idx, max_samples=args.max_samples, one_hot=True
        )

    batch_size = args.batch_size if args.batch_size is not None else (1 if args.model_type == "custom" else 256)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    print(f"Evaluating {len(dataset):,} test intervals (batch_size={batch_size})...")

    preds = []
    targets = []

    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x = x.to(device)
            if args.model_type == "custom":
                logits = model.predict_interval_logits(x)
            else:
                logits = model(x)
            batch_preds = logits.argmax(dim=-1).cpu().numpy().tolist()
            preds.extend(batch_preds)
            targets.extend(y.numpy().tolist())

            if (i + 1) % 1000 == 0:
                print(f"  Processed {i + 1}/{len(loader)} batches...")

    preds_arr = np.array(preds)
    targets_arr = np.array(targets)

    evaluate_predictions(
        preds_arr, targets_arr, state_names=state_names,
        output_dir=output_dir, model_name=f"{args.model_type}_enformer_16state"
    )


if __name__ == "__main__":
    main()

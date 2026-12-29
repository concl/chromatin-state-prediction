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
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXPERIMENT_ROOT))

from src.dataset import Interval16StateDataset, load_state_mapping
from src.model import CustomEnformer16State, Genentech16StateModel


def compute_prob_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    support: np.ndarray,
) -> dict:
    """Compute per-class, macro, and support-weighted OvR AUROC and Average Precision."""
    num_classes = probs.shape[1]
    per_class_auroc: List[Optional[float]] = []
    per_class_ap: List[Optional[float]] = []

    for i in range(num_classes):
        y_true_i = (targets == i).astype(np.int32)
        pos_count = int(y_true_i.sum())
        if 0 < pos_count < len(targets):
            per_class_auroc.append(float(roc_auc_score(y_true_i, probs[:, i])))
            per_class_ap.append(float(average_precision_score(y_true_i, probs[:, i])))
        else:
            per_class_auroc.append(None)
            per_class_ap.append(None)

    valid_auroc = [(i, v) for i, v in enumerate(per_class_auroc) if v is not None]
    valid_ap = [(i, v) for i, v in enumerate(per_class_ap) if v is not None]

    macro_auroc = float(np.mean([v for _, v in valid_auroc])) if valid_auroc else None
    macro_ap = float(np.mean([v for _, v in valid_ap])) if valid_ap else None

    auroc_w_denom = sum(int(support[i]) for i, _ in valid_auroc)
    weighted_auroc = (
        float(sum(v * int(support[i]) for i, v in valid_auroc) / auroc_w_denom)
        if auroc_w_denom > 0
        else None
    )
    ap_w_denom = sum(int(support[i]) for i, _ in valid_ap)
    weighted_ap = (
        float(sum(v * int(support[i]) for i, v in valid_ap) / ap_w_denom)
        if ap_w_denom > 0
        else None
    )

    return {
        "per_class_auroc": per_class_auroc,
        "per_class_ap": per_class_ap,
        "macro_auroc": macro_auroc,
        "weighted_auroc": weighted_auroc,
        "macro_ap": macro_ap,
        "weighted_ap": weighted_ap,
    }


def evaluate_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    state_names: List[str],
    output_dir: Optional[Path] = None,
    model_name: str = "model",
    probs: Optional[np.ndarray] = None,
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

    prob_metrics = compute_prob_metrics(probs, targets, support) if probs is not None else None
    cm = confusion_matrix(targets, preds, labels=labels)

    per_class_records = []
    for i, state in enumerate(state_names):
        rec = {
            "state_idx": i,
            "state": state,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
            "support": int(support[i]),
        }
        if prob_metrics is not None:
            rec["auroc"] = prob_metrics["per_class_auroc"][i]
            rec["average_precision"] = prob_metrics["per_class_ap"][i]
        per_class_records.append(rec)
    per_class_df = pd.DataFrame(per_class_records)

    overall_metrics = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }
    if prob_metrics is not None:
        overall_metrics["macro_auroc"] = prob_metrics["macro_auroc"]
        overall_metrics["weighted_auroc"] = prob_metrics["weighted_auroc"]
        overall_metrics["macro_ap"] = prob_metrics["macro_ap"]
        overall_metrics["weighted_ap"] = prob_metrics["weighted_ap"]

    results = {
        "model_name": model_name,
        "total_evaluated_samples": len(targets),
        "num_classes": num_classes,
        "overall_metrics": overall_metrics,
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

        # 4. Save probabilities for downstream threshold/curve analysis
        if probs is not None:
            np.savez_compressed(
                output_dir / f"{model_name}_probs.npz",
                probs=probs.astype(np.float32),
                targets=targets.astype(np.int64),
                preds=preds.astype(np.int64),
            )

        # 5. Human-readable evaluation report
        def _fmt_opt(val: Optional[float]) -> str:
            return f"{val:.4f}" if val is not None else "N/A"

        report_lines = [
            "=" * 94,
            f"EVALUATION REPORT: {model_name.upper()}",
            "=" * 94,
            f"Total Evaluated Samples : {len(targets):,}",
            f"Overall Accuracy        : {acc * 100:.2f}%",
            f"Balanced Accuracy       : {bal_acc * 100:.2f}%",
            f"Macro-F1                : {macro_f1:.4f}",
            f"Weighted-F1             : {weighted_f1:.4f}",
        ]
        if prob_metrics is not None:
            report_lines.extend([
                f"Macro-AUROC             : {_fmt_opt(prob_metrics['macro_auroc'])}",
                f"Weighted-AUROC          : {_fmt_opt(prob_metrics['weighted_auroc'])}",
                f"Macro-AP (Avg Prec)     : {_fmt_opt(prob_metrics['macro_ap'])}",
                f"Weighted-AP (Avg Prec)  : {_fmt_opt(prob_metrics['weighted_ap'])}",
            ])
        report_lines.append("-" * 94)
        if prob_metrics is not None:
            report_lines.append(
                f"{'State':<12s} {'Idx':>3s} {'Precision':>10s} {'Recall':>10s} {'F1-Score':>10s} "
                f"{'AUROC':>10s} {'AvgPrec':>10s} {'Support':>10s}"
            )
        else:
            report_lines.append(
                f"{'State':<12s} {'Idx':>3s} {'Precision':>10s} {'Recall':>10s} {'F1-Score':>10s} {'Support':>10s}"
            )
        report_lines.append("-" * 94)
        for r in per_class_records:
            if prob_metrics is not None:
                report_lines.append(
                    f"{r['state']:<12s} {r['state_idx']:3d} "
                    f"{r['precision']*100:9.2f}% {r['recall']*100:9.2f}% "
                    f"{r['f1_score']:10.4f} {_fmt_opt(r['auroc']):>10s} "
                    f"{_fmt_opt(r['average_precision']):>10s} {r['support']:10d}"
                )
            else:
                report_lines.append(
                    f"{r['state']:<12s} {r['state_idx']:3d} "
                    f"{r['precision']*100:9.2f}% {r['recall']*100:9.2f}% "
                    f"{r['f1_score']:10.4f} {r['support']:10d}"
                )
        report_lines.append("=" * 94)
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
                        help="Batch size (default: 8 for custom, 256 for genentech)")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--mixed_precision", type=str, default="auto", choices=["auto", "no", "fp16", "bf16"])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default=str(EXPERIMENT_ROOT / "results"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    test_path = args.test_intervals or str(EXPERIMENT_ROOT / cfg["data_paths"]["test_intervals"])
    genome_dir = args.genome_dir or str((Path(cfg["data_paths"]["genome_dir"]) if Path(cfg["data_paths"]["genome_dir"]).is_absolute() else (EXPERIMENT_ROOT.parent / "enformer_core_architecture" / cfg["data_paths"]["genome_dir"])))
    output_dir = Path(args.output_dir)
    state_to_idx, idx_to_state = load_state_mapping(EXPERIMENT_ROOT / cfg["state_mapping_file"])
    state_names = [idx_to_state[i] for i in range(len(idx_to_state))]

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.mixed_precision == "bf16":
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16
    elif args.mixed_precision == "fp16":
        use_amp = device.type == "cuda"
        amp_dtype = torch.float16
    elif args.mixed_precision == "auto":
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
            use_amp = True
            amp_dtype = torch.bfloat16
        else:
            use_amp = False
            amp_dtype = torch.float32
    else:
        use_amp = False
        amp_dtype = torch.float32

    print(f"Loading {args.model_type} model on {device} (amp={use_amp}, dtype={amp_dtype if use_amp else 'fp32'})...", flush=True)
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

    batch_size = args.batch_size if args.batch_size is not None else (8 if args.model_type == "custom" else 256)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)
    print(f"Evaluating {len(dataset):,} test intervals (batch_size={batch_size}, num_workers={args.num_workers})...", flush=True)

    preds = []
    targets = []
    probs_list = []

    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                if args.model_type == "custom":
                    logits = model.predict_interval_logits(x)
                else:
                    logits = model(x)
            batch_probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            batch_preds = batch_probs.argmax(axis=-1).tolist()
            probs_list.append(batch_probs)
            preds.extend(batch_preds)
            targets.extend(y.numpy().tolist())

            if (i + 1) % 500 == 0:
                print(f"  Processed {i + 1}/{len(loader)} batches...", flush=True)

    preds_arr = np.array(preds)
    targets_arr = np.array(targets)
    probs_arr = np.concatenate(probs_list, axis=0) if probs_list else np.empty((0, len(state_names)), dtype=np.float32)

    evaluate_predictions(
        preds_arr, targets_arr, state_names=state_names,
        output_dir=output_dir, model_name=f"{args.model_type}_enformer_16state",
        probs=probs_arr,
    )


if __name__ == "__main__":
    main()

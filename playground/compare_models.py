#!/usr/bin/env python3
"""Head-to-Head Quantitative Comparison: Custom Enformer vs Fine-Tuned Genentech Enformer.

Reads the evaluation outputs, per-class metrics, confusion matrices, and training
summaries of both models, producing side-by-side comparison tables, per-class delta
analysis, side-by-side confusion matrix figures, and an automated summary report.

Usage:
    python playground/compare_models.py \
        --custom_results playground/temp \
        --genentech_results playground/genentech/results \
        --output_dir playground/genentech/comparison
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from templates.metrics import STATE_NAMES


def parse_evaluation_log(log_path: Path) -> dict:
    """Extract metrics from an evaluation log if metrics.json is not available."""
    metrics = {}
    if not log_path.exists():
        return metrics

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    in_final = False
    per_class = {}

    for line in lines:
        if "FINAL EVALUATION RESULTS" in line:
            in_final = True
            continue
        if not in_final:
            continue

        if "Overall Accuracy:" in line:
            metrics["overall_acc"] = float(line.split(":")[-1].strip())
        elif "Balanced Accuracy:" in line:
            metrics["balanced_acc"] = float(line.split(":")[-1].strip())
        elif "Total bins evaluated:" in line:
            metrics["total_bins"] = int(line.split(":")[-1].strip().replace(",", ""))
        elif ":" in line and "(" in line and "n=" in line:
            # Format:   1_TssA: 0.6543  (n=12,345)
            parts = line.split(":")
            state = parts[0].strip()
            rest = parts[1].strip()
            acc_str = rest.split()[0]
            try:
                acc = float(acc_str)
                n_str = rest.split("n=")[-1].rstrip(")")
                n = int(n_str.replace(",", ""))
                per_class[state] = {"accuracy": acc, "recall": acc, "support": n}
            except Exception:
                pass

    if per_class:
        metrics["per_class"] = per_class
    return metrics


def load_model_metrics(results_dir: Path, tag: str = "") -> dict:
    """Load metrics from metrics.json, falling back to log parsing."""
    json_path = results_dir / "metrics.json"
    if json_path.exists():
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        # Normalize per-class into a dict by state_name
        if "per_class" in data and isinstance(data["per_class"], list):
            pc_dict = {}
            for item in data["per_class"]:
                pc_dict[item["state_name"]] = item
            data["per_class_dict"] = pc_dict
        return data

    # Check for evaluate_*.log
    log_candidates = list(results_dir.glob("evaluate_*.log")) + list(results_dir.glob("*.log"))
    for log_file in sorted(log_candidates, reverse=True):
        parsed = parse_evaluation_log(log_file)
        if "overall_acc" in parsed:
            return parsed

    return {}


def main():
    parser = argparse.ArgumentParser(
        description="Head-to-head comparison between Custom Enformer and Genentech Enformer"
    )
    parser.add_argument(
        "--custom_results", type=str, default="experiments",
        help="Directory or path containing custom Enformer evaluation metrics",
    )
    parser.add_argument(
        "--genentech_results", type=str, default="playground/genentech/results",
        help="Directory containing Genentech Enformer evaluation metrics",
    )
    parser.add_argument(
        "--output_dir", type=str, default="playground/genentech/comparison",
        help="Directory to save comparison outputs",
    )
    args = parser.parse_args()

    custom_dir = Path(args.custom_results).resolve()
    genentech_dir = Path(args.genentech_results).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Enformer Architecture Head-to-Head Comparison")
    print("=" * 78)
    print(f"  Custom Enformer results   : {custom_dir}")
    print(f"  Genentech Enformer results: {genentech_dir}")
    print(f"  Comparison output dir     : {out_dir}")
    print("=" * 78)
    print()

    # Load metrics
    custom_metrics = load_model_metrics(custom_dir)
    genentech_metrics = load_model_metrics(genentech_dir)

    # Summary table
    metrics_keys = [
        ("overall_acc", "Overall Accuracy"),
        ("balanced_acc", "Balanced Accuracy"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
        ("total_bins", "Total Evaluated Bins"),
    ]

    summary_rows = []
    for key, label in metrics_keys:
        c_val = custom_metrics.get(key, None)
        g_val = genentech_metrics.get(key, None)
        delta = None
        if c_val is not None and g_val is not None and isinstance(c_val, (int, float)) and isinstance(g_val, (int, float)):
            delta = g_val - c_val

        summary_rows.append({
            "metric": label,
            "custom_enformer": f"{c_val:.4f}" if isinstance(c_val, float) else str(c_val) if c_val is not None else "N/A",
            "genentech_enformer": f"{g_val:.4f}" if isinstance(g_val, float) else str(g_val) if g_val is not None else "N/A",
            "difference_genentech_minus_custom": f"{delta:+.4f}" if isinstance(delta, float) else "N/A",
        })

    # Save summary CSV
    summary_csv = out_dir / "model_comparison.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "custom_enformer", "genentech_enformer", "difference_genentech_minus_custom"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Summary comparison CSV saved to {summary_csv}")

    # Per-class comparison
    c_pc = custom_metrics.get("per_class_dict", custom_metrics.get("per_class", {}))
    g_pc = genentech_metrics.get("per_class_dict", genentech_metrics.get("per_class", {}))

    per_class_rows = []
    for state in STATE_NAMES:
        c_item = c_pc.get(state, {})
        g_item = g_pc.get(state, {})

        c_rec = c_item.get("recall", c_item.get("accuracy", None))
        g_rec = g_item.get("recall", g_item.get("accuracy", None))
        rec_delta = g_rec - c_rec if c_rec is not None and g_rec is not None else None

        c_prec = c_item.get("precision", None)
        g_prec = g_item.get("precision", None)
        prec_delta = g_prec - c_prec if c_prec is not None and g_prec is not None else None

        c_f1 = c_item.get("f1_score", None)
        g_f1 = g_item.get("f1_score", None)
        f1_delta = g_f1 - c_f1 if c_f1 is not None and g_f1 is not None else None

        support = g_item.get("support", c_item.get("support", None))

        per_class_rows.append({
            "state_name": state,
            "support": support if support is not None else "N/A",
            "custom_recall": f"{c_rec:.4f}" if isinstance(c_rec, float) else "N/A",
            "genentech_recall": f"{g_rec:.4f}" if isinstance(g_rec, float) else "N/A",
            "delta_recall": f"{rec_delta:+.4f}" if isinstance(rec_delta, float) else "N/A",
            "custom_precision": f"{c_prec:.4f}" if isinstance(c_prec, float) else "N/A",
            "genentech_precision": f"{g_prec:.4f}" if isinstance(g_prec, float) else "N/A",
            "delta_precision": f"{prec_delta:+.4f}" if isinstance(prec_delta, float) else "N/A",
            "custom_f1": f"{c_f1:.4f}" if isinstance(c_f1, float) else "N/A",
            "genentech_f1": f"{g_f1:.4f}" if isinstance(g_f1, float) else "N/A",
            "delta_f1": f"{f1_delta:+.4f}" if isinstance(f1_delta, float) else "N/A",
        })

    # Save per-class CSV
    per_class_csv = out_dir / "per_class_comparison.csv"
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        fields = [
            "state_name", "support",
            "custom_recall", "genentech_recall", "delta_recall",
            "custom_precision", "genentech_precision", "delta_precision",
            "custom_f1", "genentech_f1", "delta_f1",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_class_rows)
    print(f"Per-class comparison CSV saved to {per_class_csv}")

    # Generate side-by-side confusion matrix plot if matrix files exist
    c_cm_path = custom_dir / "confusion_matrix.csv"
    g_cm_path = genentech_dir / "confusion_matrix.csv"
    if c_cm_path.exists() and g_cm_path.exists():
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns

            c_cm = np.loadtxt(c_cm_path, delimiter=",")
            g_cm = np.loadtxt(g_cm_path, delimiter=",")

            c_norm = c_cm / np.maximum(c_cm.sum(axis=1, keepdims=True), 1e-9)
            g_norm = g_cm / np.maximum(g_cm.sum(axis=1, keepdims=True), 1e-9)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(26, 11))
            sns.heatmap(c_norm, annot=False, cmap="Blues", xticklabels=STATE_NAMES, yticklabels=STATE_NAMES, ax=ax1, vmin=0, vmax=1)
            ax1.set_title("Custom Enformer Confusion Matrix", fontsize=14, fontweight="bold")
            ax1.set_xlabel("Predicted")
            ax1.set_ylabel("True")

            sns.heatmap(g_norm, annot=False, cmap="Blues", xticklabels=STATE_NAMES, yticklabels=STATE_NAMES, ax=ax2, vmin=0, vmax=1)
            ax2.set_title("Genentech Enformer Confusion Matrix", fontsize=14, fontweight="bold")
            ax2.set_xlabel("Predicted")
            ax2.set_ylabel("True")

            plt.tight_layout()
            cm_fig_path = out_dir / "side_by_side_confusion.png"
            fig.savefig(cm_fig_path, dpi=150)
            plt.close(fig)
            print(f"Side-by-side confusion matrix plot saved to {cm_fig_path}")
        except Exception as e:
            print(f"Note: Could not generate side-by-side confusion matrix figure: {e}")

    # Save comprehensive report text
    report_lines = [
        "=" * 78,
        "HEAD-TO-HEAD MODEL COMPARISON REPORT",
        "Task: 18-Class Cell-Specific Chromatin State Prediction",
        "=" * 78,
        "",
        "--- Overall Performance Metrics ---",
    ]
    for row in summary_rows:
        report_lines.append(f"  {row['metric']:<26s} | Custom: {row['custom_enformer']:>8s} | Genentech: {row['genentech_enformer']:>8s} | Diff: {row['difference_genentech_minus_custom']:>8s}")

    report_lines.extend([
        "",
        "--- Per-Class F1 and Recall Breakdown ---",
        f"  {'State Name':<14s} | {'Support':>10s} | {'Custom F1':>10s} | {'Genentech F1':>12s} | {'Delta F1':>9s} | {'Delta Recall':>12s}",
        "  " + "-" * 74,
    ])
    for r in per_class_rows:
        report_lines.append(
            f"  {r['state_name']:<14s} | {str(r['support']):>10s} | {r['custom_f1']:>10s} | {r['genentech_f1']:>12s} | {r['delta_f1']:>9s} | {r['delta_recall']:>12s}"
        )

    report_lines.append("\n" + "=" * 78)
    report_text = "\n".join(report_lines)
    report_file = out_dir / "comparison_report.txt"
    report_file.write_text(report_text, encoding="utf-8")
    print(f"Text comparison report saved to {report_file}")
    print("\n" + report_text)


if __name__ == "__main__":
    main()

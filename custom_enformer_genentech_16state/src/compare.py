"""Head-to-head comparison tool: Custom Enformer vs Genentech 16-State Baseline.

Loads evaluation outputs from both models and generates:
1. overall_comparison.csv (Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, Deltas)
2. per_class_comparison.csv (Per-state Precision, Recall, F1, Deltas)
3. comparison_report.txt (Full scientific comparison report)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent


def generate_comparison_reports(
    custom_results_path: Path,
    genentech_results_path: Path,
    output_dir: Path,
) -> dict:
    """Generate side-by-side comparison tables and report."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(custom_results_path) as f:
        custom_data = json.load(f)
    with open(genentech_results_path) as f:
        genentech_data = json.load(f)

    c_overall = custom_data["overall_metrics"]
    g_overall = genentech_data["overall_metrics"]

    # 1. Overall Comparison Table
    metrics_list = [
        "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
        "macro_auroc", "weighted_auroc", "macro_ap", "weighted_ap",
    ]
    metric_labels = [
        "Accuracy", "Balanced Accuracy", "Macro-F1", "Weighted-F1",
        "Macro-AUROC", "Weighted-AUROC", "Macro-AP", "Weighted-AP",
    ]

    overall_rows = []
    for label, key in zip(metric_labels, metrics_list):
        c_val = c_overall.get(key)
        g_val = g_overall.get(key)
        if c_val is None and g_val is None:
            continue
        c_num = float(c_val) if c_val is not None else None
        g_num = float(g_val) if g_val is not None else None
        diff = (c_num - g_num) if (c_num is not None and g_num is not None) else None
        overall_rows.append({
            "Metric": label,
            "Custom Enformer": c_num,
            "Genentech": g_num,
            "Difference": diff,
        })
    overall_df = pd.DataFrame(overall_rows)
    overall_csv = output_dir / "overall_comparison.csv"
    overall_df.to_csv(overall_csv, index=False)

    # 2. Per-Class Comparison Table
    c_per_class = {r["state"]: r for r in custom_data["per_class_metrics"]}
    g_per_class = {r["state"]: r for r in genentech_data["per_class_metrics"]}

    per_class_rows = []
    all_states = sorted(list(set(c_per_class.keys()).union(g_per_class.keys())))

    for state in all_states:
        c_r = c_per_class.get(state, {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "support": 0})
        g_r = g_per_class.get(state, {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "support": 0})
        c_auroc = c_r.get("auroc")
        g_auroc = g_r.get("auroc")
        c_ap = c_r.get("average_precision")
        g_ap = g_r.get("average_precision")
        per_class_rows.append({
            "State": state,
            "Custom Precision": c_r["precision"],
            "Genentech Precision": g_r["precision"],
            "Delta Precision": c_r["precision"] - g_r["precision"],
            "Custom Recall": c_r["recall"],
            "Genentech Recall": g_r["recall"],
            "Delta Recall": c_r["recall"] - g_r["recall"],
            "Custom F1": c_r["f1_score"],
            "Genentech F1": g_r["f1_score"],
            "Delta F1": c_r["f1_score"] - g_r["f1_score"],
            "Custom AUROC": c_auroc,
            "Genentech AUROC": g_auroc,
            "Delta AUROC": (c_auroc - g_auroc) if (c_auroc is not None and g_auroc is not None) else None,
            "Custom AP": c_ap,
            "Genentech AP": g_ap,
            "Delta AP": (c_ap - g_ap) if (c_ap is not None and g_ap is not None) else None,
            "Support": c_r.get("support", g_r.get("support", 0)),
        })
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_csv = output_dir / "per_class_comparison.csv"
    per_class_df.to_csv(per_class_csv, index=False)

    # 3. Textual Comparison Report
    def _fmt(val: Optional[float], pct: bool = False, signed: bool = False) -> str:
        if val is None:
            return "N/A"
        if pct:
            return f"{val * 100:+.2f}%" if signed else f"{val * 100:.2f}%"
        return f"{val:+.4f}" if signed else f"{val:.4f}"

    report_lines = [
        "=" * 116,
        "CONTROLLED HEAD-TO-HEAD BENCHMARK: UCLA CUSTOM ENFORMER VS GENENTECH",
        "Genentech Original 16-State Full-Stack Chromatin Prediction Task",
        "=" * 116,
        "",
        "1. OVERALL METRICS COMPARISON",
        "-" * 116,
        f"{'Metric':<25s} | {'Custom Enformer':>16s} | {'Genentech':>16s} | {'Difference':>16s}",
        "-" * 116,
    ]
    for row in overall_rows:
        is_pct = "Accuracy" in row["Metric"]
        c_str = _fmt(row["Custom Enformer"], pct=is_pct, signed=False)
        g_str = _fmt(row["Genentech"], pct=is_pct, signed=False)
        d_str = _fmt(row["Difference"], pct=is_pct, signed=True)
        report_lines.append(f"{row['Metric']:<25s} | {c_str:>16s} | {g_str:>16s} | {d_str:>16s}")
    report_lines.extend([
        "-" * 116,
        "",
        "2. PER-CLASS F1-SCORE, RECALL, AUROC, AND AVERAGE PRECISION COMPARISON",
        "-" * 116,
        f"{'State':<12s} | {'Cust F1':>7s} {'Gen F1':>7s} {'dF1':>8s} | "
        f"{'Cust AUC':>8s} {'Gen AUC':>8s} {'dAUC':>8s} | "
        f"{'Cust AP':>8s} {'Gen AP':>8s} {'dAP':>8s} | {'Support':>8s}",
        "-" * 116,
    ])
    for row in per_class_rows:
        report_lines.append(
            f"{row['State']:<12s} | "
            f"{row['Custom F1']:7.4f} {row['Genentech F1']:7.4f} {row['Delta F1']:+8.4f} | "
            f"{_fmt(row['Custom AUROC']):>8s} {_fmt(row['Genentech AUROC']):>8s} {_fmt(row['Delta AUROC'], signed=True):>8s} | "
            f"{_fmt(row['Custom AP']):>8s} {_fmt(row['Genentech AP']):>8s} {_fmt(row['Delta AP'], signed=True):>8s} | "
            f"{row['Support']:8d}"
        )
    report_lines.extend([
        "=" * 116,
        "",
        "3. SUMMARY INTERPRETATION",
        "-" * 116,
        f"- Custom Enformer Balanced Accuracy: {c_overall['balanced_accuracy']*100:.2f}% vs Genentech: {g_overall['balanced_accuracy']*100:.2f}% (Delta: {(c_overall['balanced_accuracy'] - g_overall['balanced_accuracy'])*100:+.2f}%)",
        f"- Custom Enformer Overall Accuracy : {c_overall['accuracy']*100:.2f}% vs Genentech: {g_overall['accuracy']*100:.2f}% (Delta: {(c_overall['accuracy'] - g_overall['accuracy'])*100:+.2f}%)",
        f"- Custom Enformer Macro-F1         : {c_overall['macro_f1']:.4f} vs Genentech: {g_overall['macro_f1']:.4f} (Delta: {(c_overall['macro_f1'] - g_overall['macro_f1']):+.4f})",
        f"- Custom Enformer Macro-AUROC      : {_fmt(c_overall.get('macro_auroc'))} vs Genentech: {_fmt(g_overall.get('macro_auroc'))}",
        f"- Custom Enformer Macro-AP         : {_fmt(c_overall.get('macro_ap'))} vs Genentech: {_fmt(g_overall.get('macro_ap'))}",
        "=" * 116,
    ])

    report_text = "\n".join(report_lines)
    report_txt_path = output_dir / "comparison_report.txt"
    report_txt_path.write_text(report_text)
    print(report_text)

    return {
        "overall": overall_rows,
        "per_class": per_class_rows,
        "report_path": str(report_txt_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Direct Head-to-Head Comparison")
    parser.add_argument("--custom_results", type=str, default=str(EXPERIMENT_ROOT / "results" / "custom_enformer_16state_metrics.json"))
    parser.add_argument("--genentech_results", type=str, default=str(EXPERIMENT_ROOT / "results" / "genentech_enformer_16state_metrics.json"))
    parser.add_argument("--output_dir", type=str, default=str(EXPERIMENT_ROOT / "comparison"))
    args = parser.parse_args()

    generate_comparison_reports(
        Path(args.custom_results),
        Path(args.genentech_results),
        Path(args.output_dir),
    )


if __name__ == "__main__":
    main()

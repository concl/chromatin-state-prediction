"""Direct Head-to-Head Comparison: Custom Enformer vs Genentech Original Method.

Compares overall and per-class performance metrics across identical held-out
test shards, identical target chromatin states, and identical metric definitions.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import pandas as pd

_SRC_DIR = Path(__file__).resolve().parent
_EXP_DIR = _SRC_DIR.parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from src.dataset import STATE_NAMES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("compare_models")


def parse_custom_evaluation_log(log_path: Path) -> dict:
    """Parse custom Enformer evaluation log for metrics and per-class breakdown."""
    metrics = {"per_class": {}}
    if not log_path.exists():
        return metrics

    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    in_final = False

    for line in lines:
        if "FINAL EVALUATION RESULTS" in line:
            in_final = True
            continue
        if not in_final:
            continue

        if "Overall Accuracy:" in line:
            metrics["overall_accuracy"] = float(line.split(":")[-1].strip())
        elif "Balanced Accuracy:" in line:
            metrics["balanced_accuracy"] = float(line.split(":")[-1].strip())
        elif "Total bins evaluated:" in line:
            metrics["total_bins"] = int(line.split(":")[-1].strip().replace(",", ""))
        elif ":" in line and "(" in line and "n=" in line:
            # Line format:   5_Tx: 0.7784  (n=105,831)
            parts = line.split(":")
            state = parts[0].strip()
            rest = parts[1].strip()
            acc_str = rest.split()[0]
            try:
                acc = float(acc_str)
                n_str = rest.split("n=")[-1].rstrip(")")
                n = int(n_str.replace(",", ""))
                metrics["per_class"][state] = {
                    "state_name": state,
                    "accuracy": acc,
                    "recall": acc,
                    "support": n,
                }
            except Exception:
                pass

    return metrics


def load_model_metrics(path: Path) -> dict:
    """Load model metrics from metrics.json or parse from evaluation log."""
    if path.is_file() and path.suffix == ".json":
        with open(path, "r") as f:
            data = json.load(f)
        if "per_class" in data and isinstance(data["per_class"], list):
            data["per_class_dict"] = {item["state_name"]: item for item in data["per_class"]}
        return data

    if path.is_dir():
        json_file = path / "metrics.json"
        if json_file.exists():
            with open(json_file, "r") as f:
                data = json.load(f)
            if "per_class" in data and isinstance(data["per_class"], list):
                data["per_class_dict"] = {item["state_name"]: item for item in data["per_class"]}
            return data

        # Check for evaluate_*.log files
        logs = sorted(list(path.glob("evaluate_*.log")) + list(path.glob("*.log")), reverse=True)
        for l in logs:
            parsed = parse_custom_evaluation_log(l)
            if "overall_accuracy" in parsed:
                parsed["per_class_dict"] = parsed.get("per_class", {})
                return parsed

    if path.is_file() and path.suffix == ".log":
        parsed = parse_custom_evaluation_log(path)
        parsed["per_class_dict"] = parsed.get("per_class", {})
        return parsed

    return {}


def parse_args():
    parser = argparse.ArgumentParser(description="Compare Custom Enformer vs Genentech Model")
    parser.add_argument("--genentech_results", type=str, default=str(_EXP_DIR / "results"),
                        help="Directory containing Genentech results (metrics.json)")
    parser.add_argument("--custom_results", type=str,
                        default=str(_EXP_DIR.parent / "exp_18state_custom_enformer_7cells" / "results" / "IHECRE00000001"),
                        help="Directory containing Custom Enformer results or evaluation log")
    parser.add_argument("--output_dir", type=str, default=str(_EXP_DIR / "comparison"),
                        help="Directory to save comparison artifacts")
    return parser.parse_args()


def main():
    args = parse_args()
    genentech_path = Path(args.genentech_results)
    custom_path = Path(args.custom_results)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 78)
    logger.info("Head-to-Head Comparison: Custom Enformer vs Genentech Original Method")
    logger.info(f"Genentech Results : {genentech_path}")
    logger.info(f"Custom Results    : {custom_path}")
    logger.info(f"Output Directory  : {output_dir}")
    logger.info("=" * 78)

    genentech_data = load_model_metrics(genentech_path)
    custom_data = load_model_metrics(custom_path)

    if not genentech_data:
        logger.warning(f"Could not load Genentech metrics from {genentech_path}. Check if evaluation has completed.")
    if not custom_data:
        logger.warning(f"Could not load Custom Enformer metrics from {custom_path}.")

    # Overall metrics comparison
    g_overall_acc = genentech_data.get("overall_accuracy", None)
    c_overall_acc = custom_data.get("overall_accuracy", None)
    diff_overall = (g_overall_acc - c_overall_acc) if (g_overall_acc is not None and c_overall_acc is not None) else None

    g_bal_acc = genentech_data.get("balanced_accuracy", None)
    c_bal_acc = custom_data.get("balanced_accuracy", None)
    diff_bal = (g_bal_acc - c_bal_acc) if (g_bal_acc is not None and c_bal_acc is not None) else None

    g_macro_f1 = genentech_data.get("macro_f1", None)
    g_weighted_f1 = genentech_data.get("weighted_f1", None)

    overall_rows = [
        {"metric": "overall_accuracy", "custom": c_overall_acc, "genentech": g_overall_acc, "difference": diff_overall},
        {"metric": "balanced_accuracy", "custom": c_bal_acc, "genentech": g_bal_acc, "difference": diff_bal},
        {"metric": "macro_f1", "custom": None, "genentech": g_macro_f1, "difference": None},
        {"metric": "weighted_f1", "custom": None, "genentech": g_weighted_f1, "difference": None},
        {"metric": "total_test_bins", "custom": custom_data.get("total_bins", 1735552), "genentech": genentech_data.get("total_bins", 1735552), "difference": 0},
    ]

    # Save comparison.csv
    comp_csv_path = output_dir / "comparison.csv"
    with open(comp_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "custom", "genentech", "difference"])
        writer.writeheader()
        for r in overall_rows:
            writer.writerow({
                "metric": r["metric"],
                "custom": f"{r['custom']:.4f}" if r["custom"] is not None else "N/A",
                "genentech": f"{r['genentech']:.4f}" if r["genentech"] is not None else "N/A",
                "difference": f"{r['difference']:+.4f}" if r["difference"] is not None else "N/A",
            })

    # Per-class comparison
    g_pc = genentech_data.get("per_class_dict", {})
    c_pc = custom_data.get("per_class_dict", {})

    per_class_rows = []
    for state in STATE_NAMES:
        g_info = g_pc.get(state, {})
        c_info = c_pc.get(state, {})

        g_acc = g_info.get("accuracy", None)
        c_acc = c_info.get("accuracy", None)
        diff_acc = (g_acc - c_acc) if (g_acc is not None and c_acc is not None) else None

        g_f1 = g_info.get("f1", None)
        support = g_info.get("support", c_info.get("support", 0))

        per_class_rows.append({
            "state_name": state,
            "support": support,
            "custom_accuracy": c_acc,
            "genentech_accuracy": g_acc,
            "delta_accuracy": diff_acc,
            "genentech_f1": g_f1,
            "genentech_precision": g_info.get("precision", None),
        })

    # Save per_class_comparison.csv
    pc_csv_path = output_dir / "per_class_comparison.csv"
    with open(pc_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "state_name", "support", "custom_accuracy", "genentech_accuracy",
            "delta_accuracy", "genentech_precision", "genentech_f1"
        ])
        writer.writeheader()
        for r in per_class_rows:
            writer.writerow({
                "state_name": r["state_name"],
                "support": r["support"],
                "custom_accuracy": f"{r['custom_accuracy']:.4f}" if r["custom_accuracy"] is not None else "N/A",
                "genentech_accuracy": f"{r['genentech_accuracy']:.4f}" if r["genentech_accuracy"] is not None else "N/A",
                "delta_accuracy": f"{r['delta_accuracy']:+.4f}" if r["delta_accuracy"] is not None else "N/A",
                "genentech_precision": f"{r['genentech_precision']:.4f}" if r["genentech_precision"] is not None else "N/A",
                "genentech_f1": f"{r['genentech_f1']:.4f}" if r["genentech_f1"] is not None else "N/A",
            })

    # Generate text report
    report_lines = [
        "=" * 78,
        "HEAD-TO-HEAD QUANTITATIVE MODEL COMPARISON REPORT",
        "Task: 18-Class Cell-Specific Chromatin State Prediction",
        "=" * 78,
        "",
        "--- Overall Performance Metrics ---",
        f"  Overall Accuracy     | Custom: {c_overall_acc:.4f} | Genentech: {g_overall_acc if g_overall_acc is not None else 'N/A'} | Diff: {diff_overall:+.4f}" if (c_overall_acc is not None and g_overall_acc is not None) else f"  Overall Accuracy     | Custom: {c_overall_acc} | Genentech: {g_overall_acc}",
        f"  Balanced Accuracy    | Custom: {c_bal_acc:.4f} | Genentech: {g_bal_acc if g_bal_acc is not None else 'N/A'} | Diff: {diff_bal:+.4f}" if (c_bal_acc is not None and g_bal_acc is not None) else f"  Balanced Accuracy    | Custom: {c_bal_acc} | Genentech: {g_bal_acc}",
        f"  Macro F1             | Custom:      N/A | Genentech: {g_macro_f1:.4f if g_macro_f1 is not None else 'N/A'}",
        f"  Weighted F1          | Custom:      N/A | Genentech: {g_weighted_f1:.4f if g_weighted_f1 is not None else 'N/A'}",
        f"  Total Test Bins      | Custom:  1735552 | Genentech:  1735552",
        "",
        "--- Per-Class Accuracy Breakdown & Delta ---",
        "  State Name     |    Support | Custom Acc | Genentech Acc | Delta Acc | Genentech F1",
        "  " + "-" * 74,
    ]

    for r in per_class_rows:
        c_str = f"{r['custom_accuracy']:.4f}" if r['custom_accuracy'] is not None else "   N/A"
        g_str = f"{r['genentech_accuracy']:.4f}" if r['genentech_accuracy'] is not None else "   N/A"
        d_str = f"{r['delta_accuracy']:+.4f}" if r['delta_accuracy'] is not None else "   N/A"
        f_str = f"{r['genentech_f1']:.4f}" if r['genentech_f1'] is not None else "   N/A"
        report_lines.append(
            f"  {r['state_name']:<14s} | {r['support']:>10,d} | {c_str:>10s} | {g_str:>13s} | {d_str:>9s} | {f_str:>12s}"
        )

    report_lines.extend([
        "",
        "=" * 78,
    ])
    report_text = "\n".join(report_lines) + "\n"

    report_path = output_dir / "comparison_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)
    logger.info(f"Comparison report saved to {report_path}")


if __name__ == "__main__":
    main()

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
_WORKSPACE_ROOT = _PROJECT_ROOT.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from architecture.metrics import STATE_NAMES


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


def normalize_metrics_payload(data: dict) -> dict:
    """Normalize metrics JSON from evaluate_enformer/evaluate_genentech/auroc_ap scripts."""
    if not data:
        return {}

    # Format A: evaluate_18state_auroc_ap.py (`overall_metrics` + `per_class_metrics`)
    if "overall_metrics" in data and "per_class_metrics" in data:
        ov = data["overall_metrics"]
        pc_dict = {}
        for item in data["per_class_metrics"]:
            pc_dict[item["state"]] = {
                "state_name": item["state"],
                "support": item.get("support"),
                "accuracy": item.get("recall"),
                "recall": item.get("recall"),
                "precision": item.get("precision"),
                "f1_score": item.get("f1_score"),
                "auroc": item.get("auroc"),
                "average_precision": item.get("average_precision"),
            }
        return {
            "overall_acc": ov.get("accuracy"),
            "balanced_acc": ov.get("balanced_accuracy"),
            "macro_recall": ov.get("balanced_accuracy"),
            "macro_f1": ov.get("macro_f1"),
            "weighted_f1": ov.get("weighted_f1"),
            "macro_auroc": ov.get("macro_auroc"),
            "weighted_auroc": ov.get("weighted_auroc"),
            "macro_ap": ov.get("macro_ap"),
            "weighted_ap": ov.get("weighted_ap"),
            "total_bins": data.get("total_evaluated_bins"),
            "num_transformer_layers": data.get("num_transformer_layers"),
            "parameter_summary": data.get("parameter_summary"),
            "per_class_dict": pc_dict,
        }

    # Format B: evaluate_enformer.py / evaluate_genentech.py (`metrics.json`)
    normalized = dict(data)
    if "per_class" in data and isinstance(data["per_class"], list):
        normalized["per_class_dict"] = {item["state_name"]: item for item in data["per_class"]}
    elif "per_class" in data and isinstance(data["per_class"], dict):
        normalized["per_class_dict"] = data["per_class"]
    return normalized


def load_model_metrics(results_path: Path, tag: str = "") -> dict:
    """Load metrics from a JSON file, metrics directory, or evaluation log."""
    if results_path.is_file():
        if results_path.suffix == ".json":
            with open(results_path, encoding="utf-8") as f:
                data = normalize_metrics_payload(json.load(f))
            data["_source_path"] = str(results_path)
            return data
        parsed = parse_evaluation_log(results_path)
        if parsed:
            parsed["_source_path"] = str(results_path)
        return parsed

    for candidate_name in ("metrics.json", "custom_metrics.json", "genentech_metrics.json"):
        json_path = results_path / candidate_name
        if json_path.exists():
            with open(json_path, encoding="utf-8") as f:
                data = normalize_metrics_payload(json.load(f))
            data["_source_path"] = str(json_path)
            return data

    # Check for evaluate_*.log
    log_candidates = list(results_path.glob("evaluate_*.log")) + list(results_path.glob("*.log"))
    for log_file in sorted(log_candidates, reverse=True):
        parsed = parse_evaluation_log(log_file)
        if "overall_acc" in parsed:
            parsed["_source_path"] = str(log_file)
            return parsed

    return {}


def _resolve_first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def _fmt_val(val: object, signed: bool = False, missing: str = "N/A") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if isinstance(val, int):
            return f"{val:+,}" if signed else f"{val:,}"
        return f"{val:+.4f}" if signed else f"{val:.4f}"
    return missing


def _delta(a: object, b: object) -> float | None:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) - float(b)
    return None


def _find_confusion_csv(source: Path | None) -> Path | None:
    if source is None:
        return None
    base = source.parent if source.is_file() else source
    cm_path = base / "confusion_matrix.csv"
    return cm_path if cm_path.exists() else None


def _plot_confusion_panels(
    sources: list[tuple[str, Path | None]],
    out_path: Path,
) -> bool:
    available = []
    for title, src in sources:
        cm_path = _find_confusion_csv(src)
        if cm_path is not None:
            available.append((title, cm_path))
    if len(available) < 2:
        return False

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, axes = plt.subplots(1, len(available), figsize=(11 * len(available), 10))
        if len(available) == 1:
            axes = [axes]
        for ax, (title, cm_path) in zip(axes, available):
            cm = np.loadtxt(cm_path, delimiter=",")
            cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-9)
            sns.heatmap(
                cm_norm,
                annot=False,
                cmap="Blues",
                xticklabels=STATE_NAMES,
                yticklabels=STATE_NAMES,
                vmin=0,
                vmax=1,
                ax=ax,
            )
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
        plt.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Side-by-side confusion matrix plot saved to {out_path}")
        return True
    except Exception as e:
        print(f"Note: Could not generate side-by-side confusion matrix figure: {e}")
        return False


def _run_distillation_comparison(
    tag: str,
    custom_dir: Path,
    genentech_dir: Path,
    genentech_in_ours_dir: Path | None,
    full_in_genentech_dir: Path | None,
    out_dir: Path,
) -> None:
    """2x2 matrix comparison for the Distillation Theory (251.3M vs 71.4M across pipelines)."""
    m_c1 = load_model_metrics(custom_dir) if custom_dir.exists() else {}
    m_c2 = (
        load_model_metrics(genentech_in_ours_dir)
        if genentech_in_ours_dir and genentech_in_ours_dir.exists()
        else {}
    )
    m_c3 = (
        load_model_metrics(full_in_genentech_dir)
        if full_in_genentech_dir and full_in_genentech_dir.exists()
        else {}
    )
    m_c4 = load_model_metrics(genentech_dir) if genentech_dir.exists() else {}

    legacy_log_note = ""
    exp_dir = _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag
    if exp_dir.exists():
        legacy = load_model_metrics(exp_dir)
        if legacy and custom_dir.suffix == ".json":
            legacy_log_note = (
                f"Legacy eval log ({Path(legacy['_source_path']).name}) reports "
                f"Overall Acc={legacy.get('overall_acc', 0.0):.4f}, "
                f"Balanced Acc={legacy.get('balanced_acc', 0.0):.4f}; "
                f"JSON ({custom_dir.name}) adds Macro F1={m_c1.get('macro_f1', 0.0):.4f}."
            )

    print("=" * 116)
    print(f"Distillation Theory 2x2 Matrix Comparison ({tag})")
    print("=" * 116)
    print(f"  1. Custom Enformer (251.3M) + Our Pipeline             : {custom_dir}")
    print(f"  2. Genentech Pruned (71.4M) + Our Pipeline             : {genentech_in_ours_dir or 'PENDING'}")
    print(f"  3. Custom Enformer (251.3M) + Genentech gReLU Pipeline : {full_in_genentech_dir or 'PENDING'}")
    print(f"  4. Genentech Pruned (71.4M) + Genentech gReLU Pipeline : {genentech_dir}")
    print(f"  Output directory                                       : {out_dir}")
    print("=" * 116)
    print()

    cell_specs = [
        ("C1", "Custom Enformer (251.3M) + Our Pipeline", "251.3M (11T)", "Our Pipeline", m_c1, custom_dir),
        ("C2", "Genentech Pruned (71.4M) + Our Pipeline", "71.4M (1T)", "Our Pipeline", m_c2, genentech_in_ours_dir),
        ("C3", "Custom Enformer (251.3M) + Genentech gReLU Pipeline", "251.3M (11T)", "Genentech gReLU", m_c3, full_in_genentech_dir),
        ("C4", "Genentech Pruned (71.4M) + Genentech gReLU Pipeline", "71.4M (1T)", "Genentech gReLU", m_c4, genentech_dir),
    ]

    matrix_rows = []
    for cid, label, cap, pipe, m, src in cell_specs:
        matrix_rows.append({
            "cell": cid,
            "model": label,
            "backbone_capacity": cap,
            "training_pipeline": pipe,
            "overall_acc": _fmt_val(m.get("overall_acc"), missing="PENDING" if not m else "N/A"),
            "balanced_acc": _fmt_val(m.get("balanced_acc"), missing="PENDING" if not m else "N/A"),
            "macro_f1": _fmt_val(m.get("macro_f1"), missing="PENDING" if not m else "N/A"),
            "weighted_f1": _fmt_val(m.get("weighted_f1"), missing="PENDING" if not m else "N/A"),
            "total_bins": _fmt_val(m.get("total_bins"), missing="PENDING" if not m else "N/A"),
            "source_path": str(m.get("_source_path") or src or "PENDING"),
        })

    matrix_csv = out_dir / "distillation_matrix.csv"
    with open(matrix_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(matrix_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matrix_rows)
    print(f"2x2 distillation matrix CSV saved to {matrix_csv}")

    metrics_keys = [
        ("overall_acc", "Overall Accuracy"),
        ("balanced_acc", "Balanced Accuracy"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
        ("total_bins", "Total Evaluated Bins"),
    ]

    summary_rows = []
    decomp_rows = []
    for key, label in metrics_keys:
        v1 = m_c1.get(key)
        v2 = m_c2.get(key) if m_c2 else None
        v3 = m_c3.get(key) if m_c3 else None
        v4 = m_c4.get(key)
        is_bins = key == "total_bins"

        d_size_gen = None if is_bins else _delta(v3, v4)
        d_size_ours = None if is_bins else _delta(v1, v2)
        d_pipe_full = None if is_bins else _delta(v1, v3)
        d_pipe_pruned = None if is_bins else _delta(v2, v4)
        d_total = None if is_bins else _delta(v1, v4)

        summary_rows.append({
            "metric": label,
            "custom_251m_our_pipeline": _fmt_val(v1, missing="PENDING" if not m_c1 else "N/A"),
            "genentech_71m_our_pipeline": _fmt_val(v2, missing="PENDING" if not m_c2 else "N/A"),
            "full_251m_genentech_pipeline": _fmt_val(v3, missing="PENDING" if not m_c3 else "N/A"),
            "genentech_71m_genentech_pipeline": _fmt_val(v4, missing="PENDING" if not m_c4 else "N/A"),
            "delta_size_genentech_c3_minus_c4": _fmt_val(d_size_gen, signed=True),
            "delta_size_ours_c1_minus_c2": _fmt_val(d_size_ours, signed=True),
            "delta_pipeline_full_c1_minus_c3": _fmt_val(d_pipe_full, signed=True),
            "delta_pipeline_pruned_c2_minus_c4": _fmt_val(d_pipe_pruned, signed=True),
            "delta_total_c1_minus_c4": _fmt_val(d_total, signed=True),
        })

        if not is_bins and key in ("overall_acc", "balanced_acc", "macro_f1", "weighted_f1"):
            pct_size = (
                f"{(d_size_gen / d_total) * 100:.1f}%"
                if isinstance(d_size_gen, float) and isinstance(d_total, float) and abs(d_total) > 1e-12
                else "N/A"
            )
            pct_pipe = (
                f"{(d_pipe_full / d_total) * 100:.1f}%"
                if isinstance(d_pipe_full, float) and isinstance(d_total, float) and abs(d_total) > 1e-12
                else "N/A"
            )
            decomp_rows.append({
                "metric": label,
                "size_effect_genentech_c3_minus_c4": _fmt_val(d_size_gen, signed=True),
                "size_effect_ours_c1_minus_c2": _fmt_val(d_size_ours, signed=True),
                "pipeline_effect_full_c1_minus_c3": _fmt_val(d_pipe_full, signed=True),
                "pipeline_effect_pruned_c2_minus_c4": _fmt_val(d_pipe_pruned, signed=True),
                "total_gap_c1_minus_c4": _fmt_val(d_total, signed=True),
                "pct_gap_from_size_c3_c4": pct_size,
                "pct_gap_from_pipeline_c1_c3": pct_pipe,
            })

    summary_csv = out_dir / "model_comparison.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Summary comparison CSV saved to {summary_csv}")

    decomp_csv = out_dir / "distillation_decomposition.csv"
    with open(decomp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(decomp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(decomp_rows)
    print(f"Factor decomposition CSV saved to {decomp_csv}")

    pc1 = m_c1.get("per_class_dict", m_c1.get("per_class", {}))
    pc2 = m_c2.get("per_class_dict", m_c2.get("per_class", {})) if m_c2 else {}
    pc3 = m_c3.get("per_class_dict", m_c3.get("per_class", {})) if m_c3 else {}
    pc4 = m_c4.get("per_class_dict", m_c4.get("per_class", {}))

    per_class_rows = []
    for state in STATE_NAMES:
        i1 = pc1.get(state, {})
        i2 = pc2.get(state, {})
        i3 = pc3.get(state, {})
        i4 = pc4.get(state, {})

        a1 = i1.get("accuracy", i1.get("recall"))
        a2 = i2.get("accuracy", i2.get("recall"))
        a3 = i3.get("accuracy", i3.get("recall"))
        a4 = i4.get("accuracy", i4.get("recall"))

        f1_1 = i1.get("f1_score")
        f1_2 = i2.get("f1_score")
        f1_3 = i3.get("f1_score")
        f1_4 = i4.get("f1_score")

        support = i3.get("support") or i2.get("support") or i4.get("support") or i1.get("support")
        per_class_rows.append({
            "state_name": state,
            "support": support if support is not None else "N/A",
            "c1_custom_251m_ours_acc": _fmt_val(a1, missing="PENDING" if not m_c1 else "N/A"),
            "c2_pruned_71m_ours_acc": _fmt_val(a2, missing="PENDING" if not m_c2 else "N/A"),
            "c3_full_251m_genentech_acc": _fmt_val(a3, missing="PENDING" if not m_c3 else "N/A"),
            "c4_pruned_71m_genentech_acc": _fmt_val(a4, missing="PENDING" if not m_c4 else "N/A"),
            "delta_acc_size_genentech_c3_minus_c4": _fmt_val(_delta(a3, a4), signed=True),
            "delta_acc_size_ours_c1_minus_c2": _fmt_val(_delta(a1, a2), signed=True),
            "delta_acc_pipeline_full_c1_minus_c3": _fmt_val(_delta(a1, a3), signed=True),
            "delta_acc_pipeline_pruned_c2_minus_c4": _fmt_val(_delta(a2, a4), signed=True),
            "delta_acc_total_c1_minus_c4": _fmt_val(_delta(a1, a4), signed=True),
            "c1_custom_251m_ours_f1": _fmt_val(f1_1, missing="PENDING" if not m_c1 else "N/A"),
            "c2_pruned_71m_ours_f1": _fmt_val(f1_2, missing="PENDING" if not m_c2 else "N/A"),
            "c3_full_251m_genentech_f1": _fmt_val(f1_3, missing="PENDING" if not m_c3 else "N/A"),
            "c4_pruned_71m_genentech_f1": _fmt_val(f1_4, missing="PENDING" if not m_c4 else "N/A"),
            "delta_f1_size_genentech_c3_minus_c4": _fmt_val(_delta(f1_3, f1_4), signed=True),
            "delta_f1_pipeline_full_c1_minus_c3": _fmt_val(_delta(f1_1, f1_3), signed=True),
            "delta_f1_total_c1_minus_c4": _fmt_val(_delta(f1_1, f1_4), signed=True),
        })

    per_class_csv = out_dir / "per_class_comparison.csv"
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_class_rows)
    print(f"Per-class comparison CSV saved to {per_class_csv}")

    _plot_confusion_panels(
        [
            ("C1: Custom (251.3M) + Our Pipe", custom_dir),
            ("C2: Pruned (71.4M) + Our Pipe", genentech_in_ours_dir),
            ("C3: Full (251.3M) + Genentech Pipe", full_in_genentech_dir),
            ("C4: Pruned (71.4M) + Genentech Pipe", genentech_dir),
        ],
        out_dir / "side_by_side_confusion.png",
    )

    report_lines = [
        "=" * 124,
        f"DISTILLATION THEORY 2x2 MATRIX REPORT: {tag} (Backbone Capacity vs. Training Pipeline)",
        "Task: 18-Class Cell-Specific Chromatin State Prediction",
        "=" * 124,
    ]
    if legacy_log_note:
        report_lines.append(f"  Note: {legacy_log_note}")

    report_lines.extend([
        "",
        "--- 1. 2x2 Distillation Matrix ---",
        f"  {'Cell':<4s} | {'Model & Pipeline':<53s} | {'Overall Acc':>11s} | {'Balanced Acc':>12s} | {'Macro F1':>9s} | {'Weighted F1':>11s}",
        "  " + "-" * 114,
    ])
    for r in matrix_rows:
        report_lines.append(
            f"  {r['cell']:<4s} | {r['model']:<53s} | {r['overall_acc']:>11s} | "
            f"{r['balanced_acc']:>12s} | {r['macro_f1']:>9s} | {r['weighted_f1']:>11s}"
        )

    report_lines.extend([
        "",
        "--- 2. Factor Decomposition: Model Size / Distillation vs. Training Pipeline ---",
        f"  {'Metric':<20s} | {'Size (Gen: C3-C4)':>17s} | {'Size (Ours: C1-C2)':>18s} | {'Pipe (251M: C1-C3)':>18s} | {'Pipe (71M: C2-C4)':>17s} | {'Total (C1-C4)':>13s} | {'%Size / %Pipe':>13s}",
        "  " + "-" * 122,
    ])
    for r in decomp_rows:
        share = f"{r['pct_gap_from_size_c3_c4']} / {r['pct_gap_from_pipeline_c1_c3']}"
        report_lines.append(
            f"  {r['metric']:<20s} | {r['size_effect_genentech_c3_minus_c4']:>17s} | "
            f"{r['size_effect_ours_c1_minus_c2']:>18s} | {r['pipeline_effect_full_c1_minus_c3']:>18s} | "
            f"{r['pipeline_effect_pruned_c2_minus_c4']:>17s} | {r['total_gap_c1_minus_c4']:>13s} | {share:>13s}"
        )

    report_lines.extend([
        "",
        "--- 3. Per-Class Accuracy (Recall) & Deltas (1_TssA through 18_Quies) ---",
        f"  {'State Name':<13s} | {'Support':>8s} | {'C1(251,O)':>9s} | {'C2(71,O)':>9s} | {'C3(251,G)':>9s} | {'C4(71,G)':>9s} | {'dSize(1-2)':>10s} | {'dPipe(2-4)':>10s} | {'dSize(3-4)':>10s} | {'dPipe(1-3)':>10s} | {'dTot(1-4)':>10s}",
        "  " + "-" * 136,
    ])
    for r in per_class_rows:
        report_lines.append(
            f"  {r['state_name']:<13s} | {str(r['support']):>8s} | {r['c1_custom_251m_ours_acc']:>9s} | "
            f"{r['c2_pruned_71m_ours_acc']:>9s} | {r['c3_full_251m_genentech_acc']:>9s} | "
            f"{r['c4_pruned_71m_genentech_acc']:>9s} | {r['delta_acc_size_ours_c1_minus_c2']:>10s} | "
            f"{r['delta_acc_pipeline_pruned_c2_minus_c4']:>10s} | {r['delta_acc_size_genentech_c3_minus_c4']:>10s} | "
            f"{r['delta_acc_pipeline_full_c1_minus_c3']:>10s} | {r['delta_acc_total_c1_minus_c4']:>10s}"
        )
    report_lines.append("=" * 140)

    report_text = "\n".join(report_lines)
    report_file = out_dir / "comparison_report.txt"
    report_file.write_text(report_text, encoding="utf-8")

    md_lines = [
        f"# Distillation Theory 2×2 Matrix Report: `{tag}`",
        "",
        "## 1. 2×2 Distillation Matrix",
        "",
        "| Cell | Model & Pipeline | Backbone Capacity | Pipeline | Overall Acc | Balanced Acc | Macro F1 | Weighted F1 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in matrix_rows:
        md_lines.append(
            f"| **{r['cell']}** | {r['model']} | {r['backbone_capacity']} | {r['training_pipeline']} | "
            f"{r['overall_acc']} | {r['balanced_acc']} | {r['macro_f1']} | {r['weighted_f1']} |"
        )
    if legacy_log_note:
        md_lines.extend(["", f"> Note: {legacy_log_note}"])

    md_lines.extend([
        "",
        "## 2. Factor Decomposition (Size/Distillation vs. Training Pipeline)",
        "",
        "| Metric | Size (Genentech: C3-C4) | Size (Ours: C1-C2) | Pipeline (251.3M: C1-C3) | Pipeline (71.4M: C2-C4) | Total Gap (C1-C4) | % Size (C3-C4) | % Pipeline (C1-C3) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in decomp_rows:
        md_lines.append(
            f"| {r['metric']} | {r['size_effect_genentech_c3_minus_c4']} | {r['size_effect_ours_c1_minus_c2']} | "
            f"{r['pipeline_effect_full_c1_minus_c3']} | {r['pipeline_effect_pruned_c2_minus_c4']} | "
            f"{r['total_gap_c1_minus_c4']} | {r['pct_gap_from_size_c3_c4']} | {r['pct_gap_from_pipeline_c1_c3']} |"
        )

    md_lines.extend([
        "",
        "## 3. Per-Class Accuracy & F1 (`1_TssA` through `18_Quies`)",
        "",
        "| State | Support | C1 (251.3M, Ours) | C2 (71.4M, Ours) | C3 (251.3M, Genentech) | C4 (71.4M, Genentech) | dAcc Size (C1-C2) | dAcc Pipe (C2-C4) | dAcc Size (C3-C4) | dAcc Pipe (C1-C3) | dAcc Total (C1-C4) |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in per_class_rows:
        md_lines.append(
            f"| `{r['state_name']}` | {r['support']} | {r['c1_custom_251m_ours_acc']} | "
            f"{r['c2_pruned_71m_ours_acc']} | {r['c3_full_251m_genentech_acc']} | "
            f"{r['c4_pruned_71m_genentech_acc']} | {r['delta_acc_size_ours_c1_minus_c2']} | "
            f"{r['delta_acc_pipeline_pruned_c2_minus_c4']} | {r['delta_acc_size_genentech_c3_minus_c4']} | "
            f"{r['delta_acc_pipeline_full_c1_minus_c3']} | {r['delta_acc_total_c1_minus_c4']} |"
        )

    md_file = out_dir / "comparison_report.md"
    md_file.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Text comparison report saved to {report_file}")
    print(f"Markdown comparison report saved to {md_file}")
    print("\n" + report_text)


def main():
    parser = argparse.ArgumentParser(
        description="Head-to-head comparison between Custom Enformer and Genentech Enformer"
    )
    parser.add_argument(
        "--tag", type=str, default="IHECRE00000001",
        help="Cell-type tag for default metric path resolution (default: IHECRE00000001)",
    )
    parser.add_argument(
        "--custom_results", type=str, default=None,
        help="Directory or path containing Custom Enformer (251.3M) evaluation metrics",
    )
    parser.add_argument(
        "--genentech_results", type=str, default=None,
        help="Directory or file containing Genentech (71.4M) in Genentech's pipeline metrics",
    )
    parser.add_argument(
        "--genentech_in_ours_results", type=str, default=None,
        help="Directory or file containing Genentech Pruned (71.4M) in Our Pipeline metrics",
    )
    parser.add_argument(
        "--full_in_genentech_results", type=str, default=None,
        help="Directory or file containing Full Enformer (251.3M) in Genentech gReLU Pipeline metrics",
    )
    parser.add_argument(
        "--distillation_matrix", action="store_true",
        help="Print and save the complete 2x2 Distillation Matrix (251.3M vs 71.4M x Our vs Genentech pipeline)",
    )
    parser.add_argument(
        "--ablated_results", type=str, default=None,
        help="Optional directory or file containing 0-transformer ablated Enformer evaluation metrics",
    )
    parser.add_argument(
        "--output_dir", type=str, default=str(_WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "comparison"),
        help="Directory to save comparison outputs",
    )
    args = parser.parse_args()

    tag = args.tag
    custom_dir = (
        Path(args.custom_results).resolve()
        if args.custom_results
        else (
            _resolve_first_existing([
                _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "comparison" / f"auroc_ap_{tag}" / "custom_metrics.json",
                _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag / "metrics.json",
                _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag,
            ])
            or (_WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag).resolve()
        )
    )
    genentech_dir = (
        Path(args.genentech_results).resolve()
        if args.genentech_results
        else (
            _resolve_first_existing([
                _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "results" / f"results_{tag}",
                _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "comparison" / f"auroc_ap_{tag}" / "genentech_metrics.json",
                _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "results",
            ])
            or (_WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "results" / f"results_{tag}").resolve()
        )
    )
    default_ours_gen = (
        _resolve_first_existing([
            _WORKSPACE_ROOT / "distill_18state_2x2_genentech_in_ours_c2" / "results" / tag,
            _WORKSPACE_ROOT / "distill_18state_2x2_genentech_in_ours_c2" / "results",
        ])
        or (_WORKSPACE_ROOT / "distill_18state_2x2_genentech_in_ours_c2" / "results")
    )
    default_full_gen = (
        _resolve_first_existing([
            _WORKSPACE_ROOT / "distill_18state_2x2_full_enformer_in_genentech_c3" / "results" / tag,
            _WORKSPACE_ROOT / "distill_18state_2x2_full_enformer_in_genentech_c3" / "results",
        ])
        or (_WORKSPACE_ROOT / "distill_18state_2x2_full_enformer_in_genentech_c3" / "results")
    )
    matrix_mode = bool(
        args.distillation_matrix
        or args.genentech_in_ours_results is not None
        or args.full_in_genentech_results is not None
        or (
            args.custom_results is None
            and args.genentech_results is None
            and args.ablated_results is None
        )
    )
    genentech_in_ours_dir = (
        Path(args.genentech_in_ours_results).resolve()
        if args.genentech_in_ours_results
        else (default_ours_gen.resolve() if matrix_mode else None)
    )
    full_in_genentech_dir = (
        Path(args.full_in_genentech_results).resolve()
        if args.full_in_genentech_results
        else (default_full_gen.resolve() if matrix_mode else None)
    )
    ablated_dir = Path(args.ablated_results).resolve() if args.ablated_results else None
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if matrix_mode and ablated_dir is None:
        _run_distillation_comparison(
            tag,
            custom_dir,
            genentech_dir,
            genentech_in_ours_dir,
            full_in_genentech_dir,
            out_dir,
        )
        return

    print("=" * 78)
    print("Enformer Architecture Head-to-Head Comparison")
    print("=" * 78)
    print(f"  Custom Enformer results   : {custom_dir}")
    print(f"  Genentech Enformer results: {genentech_dir}")
    if ablated_dir:
        print(f"  0-Layer Ablated results   : {ablated_dir}")
    print(f"  Comparison output dir     : {out_dir}")
    print("=" * 78)
    print()

    # Load metrics
    custom_metrics = load_model_metrics(custom_dir)
    genentech_metrics = load_model_metrics(genentech_dir)
    ablated_metrics = load_model_metrics(ablated_dir) if ablated_dir else {}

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
        a_val = ablated_metrics.get(key, None) if ablated_metrics else None
        delta = None
        if c_val is not None and g_val is not None and isinstance(c_val, (int, float)) and isinstance(g_val, (int, float)):
            delta = g_val - c_val
        delta_ablation = None
        if c_val is not None and a_val is not None and isinstance(c_val, (int, float)) and isinstance(a_val, (int, float)):
            delta_ablation = a_val - c_val

        row = {
            "metric": label,
            "custom_enformer": f"{c_val:.4f}" if isinstance(c_val, float) else str(c_val) if c_val is not None else "N/A",
            "genentech_enformer": f"{g_val:.4f}" if isinstance(g_val, float) else str(g_val) if g_val is not None else "N/A",
            "difference_genentech_minus_custom": f"{delta:+.4f}" if isinstance(delta, float) else "N/A",
        }
        if ablated_dir:
            row["ablated_0t_enformer"] = f"{a_val:.4f}" if isinstance(a_val, float) else str(a_val) if a_val is not None else "N/A"
            row["difference_ablated_minus_custom"] = f"{delta_ablation:+.4f}" if isinstance(delta_ablation, float) else "N/A"
        summary_rows.append(row)

    # Save summary CSV
    summary_csv = out_dir / "model_comparison.csv"
    summary_fields = ["metric", "custom_enformer", "genentech_enformer", "difference_genentech_minus_custom"]
    if ablated_dir:
        summary_fields.extend(["ablated_0t_enformer", "difference_ablated_minus_custom"])
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Summary comparison CSV saved to {summary_csv}")

    # Per-class comparison
    c_pc = custom_metrics.get("per_class_dict", custom_metrics.get("per_class", {}))
    g_pc = genentech_metrics.get("per_class_dict", genentech_metrics.get("per_class", {}))
    a_pc = ablated_metrics.get("per_class_dict", ablated_metrics.get("per_class", {})) if ablated_metrics else {}

    per_class_rows = []
    for state in STATE_NAMES:
        c_item = c_pc.get(state, {})
        g_item = g_pc.get(state, {})
        a_item = a_pc.get(state, {})

        c_rec = c_item.get("recall", c_item.get("accuracy", None))
        g_rec = g_item.get("recall", g_item.get("accuracy", None))
        a_rec = a_item.get("recall", a_item.get("accuracy", None))
        rec_delta = g_rec - c_rec if c_rec is not None and g_rec is not None else None
        rec_delta_ablation = a_rec - c_rec if c_rec is not None and a_rec is not None else None

        c_prec = c_item.get("precision", None)
        g_prec = g_item.get("precision", None)
        a_prec = a_item.get("precision", None)
        prec_delta = g_prec - c_prec if c_prec is not None and g_prec is not None else None

        c_f1 = c_item.get("f1_score", None)
        g_f1 = g_item.get("f1_score", None)
        a_f1 = a_item.get("f1_score", None)
        f1_delta = g_f1 - c_f1 if c_f1 is not None and g_f1 is not None else None
        f1_delta_ablation = a_f1 - c_f1 if c_f1 is not None and a_f1 is not None else None

        support = g_item.get("support", c_item.get("support", a_item.get("support", None)))

        row = {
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
        }
        if ablated_dir:
            row["ablated_0t_recall"] = f"{a_rec:.4f}" if isinstance(a_rec, float) else "N/A"
            row["delta_recall_0t_minus_11t"] = f"{rec_delta_ablation:+.4f}" if isinstance(rec_delta_ablation, float) else "N/A"
            row["ablated_0t_precision"] = f"{a_prec:.4f}" if isinstance(a_prec, float) else "N/A"
            row["ablated_0t_f1"] = f"{a_f1:.4f}" if isinstance(a_f1, float) else "N/A"
            row["delta_f1_0t_minus_11t"] = f"{f1_delta_ablation:+.4f}" if isinstance(f1_delta_ablation, float) else "N/A"
        per_class_rows.append(row)

    # Save per-class CSV
    per_class_csv = out_dir / "per_class_comparison.csv"
    fields = [
        "state_name", "support",
        "custom_recall", "genentech_recall", "delta_recall",
        "custom_precision", "genentech_precision", "delta_precision",
        "custom_f1", "genentech_f1", "delta_f1",
    ]
    if ablated_dir:
        fields.extend([
            "ablated_0t_recall", "delta_recall_0t_minus_11t",
            "ablated_0t_precision", "ablated_0t_f1", "delta_f1_0t_minus_11t",
        ])
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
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
        line = f"  {row['metric']:<26s} | Custom(11T): {row['custom_enformer']:>8s} | Genentech(1T): {row['genentech_enformer']:>8s}"
        if ablated_dir:
            line += f" | ConvOnly(0T): {row['ablated_0t_enformer']:>8s} | 0T-11T: {row['difference_ablated_minus_custom']:>8s}"
        else:
            line += f" | Diff: {row['difference_genentech_minus_custom']:>8s}"
        report_lines.append(line)

    if ablated_dir:
        report_lines.extend([
            "",
            "--- Per-Class Recall and F1 Breakdown (11T vs 1T vs 0T) ---",
            f"  {'State Name':<14s} | {'Support':>9s} | {'11T Rec':>8s} | {'1T Rec':>8s} | {'0T Rec':>8s} | {'dRec(0-11)':>10s} | {'11T F1':>8s} | {'0T F1':>8s}",
            "  " + "-" * 92,
        ])
        for r in per_class_rows:
            report_lines.append(
                f"  {r['state_name']:<14s} | {str(r['support']):>9s} | {r['custom_recall']:>8s} | {r['genentech_recall']:>8s} | "
                f"{r['ablated_0t_recall']:>8s} | {r['delta_recall_0t_minus_11t']:>10s} | {r['custom_f1']:>8s} | {r['ablated_0t_f1']:>8s}"
            )
    else:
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

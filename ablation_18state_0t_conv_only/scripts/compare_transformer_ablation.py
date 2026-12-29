#!/usr/bin/env python3
"""Controlled Transformer-Depth Ablation Comparison: 11T vs 1T vs 0T (Conv-Only).

Loads test-set evaluation results for:
  1. Full Custom Enformer (11 Transformer Layers, 251.3M total / 229.9M active)
  2. Genentech Pruned Enformer (1 Transformer Layer, 71.5M total / 71.4M backbone)
  3. Conv-Only Ablated Enformer (0 Transformer Layers, 77.0M total / 55.7M active)

Outputs:
  - ablation_summary.csv
  - ablation_per_class.csv
  - ablation_regime_summary.csv
  - ablation_report.txt
  - ablation_report.md
  - ablation_confusion_matrices.png (when confusion_matrix.csv files exist)

Usage:
    python scripts/compare_transformer_ablation.py --tag IHECRE00000001
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_PROJECT_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compare_models import load_model_metrics
from src.metrics import STATE_NAMES

LOCALIZED_STATES = {
    "1_TssA",
    "2_TssFlnk",
    "3_TssFlnkU",
    "4_TssFlnkD",
    "9_EnhA1",
    "10_EnhA2",
    "14_TssBiv",
    "15_EnhBiv",
}
BROAD_DOMAIN_STATES = {
    "5_Tx",
    "6_TxWk",
    "7_EnhG1",
    "8_EnhG2",
    "11_EnhWk",
    "12_ZNF/Rpts",
    "13_Het",
    "16_ReprPC",
    "17_ReprPCWk",
    "18_Quies",
}
SPOTLIGHT_LOCALIZED = ["1_TssA", "9_EnhA1"]
SPOTLIGHT_BROAD = ["5_Tx", "12_ZNF/Rpts", "13_Het", "16_ReprPC", "17_ReprPCWk"]


def _resolve_first_existing(candidates: list[Path]) -> Optional[Path]:
    for path in candidates:
        if path.exists():
            return path
    return None


def _fmt_float(
    val: Optional[float],
    signed: bool = False,
    digits: int = 4,
    missing_label: str = "N/A",
) -> str:
    if val is None:
        return missing_label
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def _fmt_int(val: Optional[int]) -> str:
    return f"{int(val):,}" if val is not None else "N/A"


def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) - float(b)
    return None


def _get_state_val(metrics: dict, state: str, *keys: str) -> Optional[float]:
    pc = metrics.get("per_class_dict", metrics.get("per_class", {}))
    item = pc.get(state, {})
    for key in keys:
        val = item.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _get_support(state: str, *models: dict) -> Optional[int]:
    for m in models:
        pc = m.get("per_class_dict", m.get("per_class", {}))
        sup = pc.get(state, {}).get("support")
        if isinstance(sup, (int, float)):
            return int(sup)
    return None


def _find_confusion_csv(source: Optional[Path]) -> Optional[Path]:
    if source is None:
        return None
    base = source.parent if source.is_file() else source
    cm_path = base / "confusion_matrix.csv"
    return cm_path if cm_path.exists() else None


def _maybe_plot_confusion_matrices(
    sources: list[tuple[str, Optional[Path]]],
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
        return True
    except Exception as exc:
        print(f"Note: skipping confusion matrix comparison plot ({exc})")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare 11-layer Custom vs 1-layer Genentech vs 0-layer Conv-Only Enformer"
    )
    parser.add_argument("--tag", type=str, default="IHECRE00000001", help="Cell-type tag")
    parser.add_argument(
        "--custom_results", type=str, default=None,
        help="Path to 11-layer Custom Enformer metrics JSON/dir/log",
    )
    parser.add_argument(
        "--genentech_results", type=str, default=None,
        help="Path to 1-layer Genentech Enformer metrics JSON/dir/log",
    )
    parser.add_argument(
        "--ablated_results", type=str, default=None,
        help="Path to 0-layer Conv-Only Enformer metrics JSON/dir/log",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Destination directory (default: comparison)",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit with non-zero status if any of the 3 models' results are missing",
    )
    args = parser.parse_args()

    tag = args.tag
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (_PROJECT_ROOT / "comparison" if tag == "IHECRE00000001" else (_PROJECT_ROOT / "comparison" / tag))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    custom_src = (
        Path(args.custom_results).resolve()
        if args.custom_results
        else _resolve_first_existing([
            _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "comparison" / f"auroc_ap_{tag}" / "custom_metrics.json",
            _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag / "metrics.json",
            _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag,
        ])
    )
    gen_src = (
        Path(args.genentech_results).resolve()
        if args.genentech_results
        else _resolve_first_existing([
            _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "results" / f"results_{tag}" / "metrics.json",
            _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "comparison" / f"auroc_ap_{tag}" / "genentech_metrics.json",
        ])
    )
    abl_src = (
        Path(args.ablated_results).resolve()
        if args.ablated_results
        else _resolve_first_existing([
            _PROJECT_ROOT / "results" / tag / "metrics.json",
            _PROJECT_ROOT / "results" / "metrics.json",
            _PROJECT_ROOT / "results",
        ])
    )

    m11 = load_model_metrics(custom_src) if custom_src and custom_src.exists() else {}
    m1 = load_model_metrics(gen_src) if gen_src and gen_src.exists() else {}
    m0 = load_model_metrics(abl_src) if abl_src and abl_src.exists() else {}

    # Also check legacy evaluate_*.log for provenance note if custom JSON was loaded
    legacy_log_note = ""
    exp_dir = _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag
    if exp_dir.exists():
        legacy = load_model_metrics(exp_dir)
        if legacy and custom_src and custom_src.suffix == ".json":
            legacy_log_note = (
                f"Baseline log ({Path(legacy['_source_path']).name}) reports "
                f"Overall Acc={legacy.get('overall_acc', 0.0):.4f}, "
                f"Balanced Acc={legacy.get('balanced_acc', 0.0):.4f}; "
                f"JSON ({custom_src.name}) also includes Macro-F1={m11.get('macro_f1', 0.0):.4f}, "
                f"AUROC, and AP."
            )

    missing = []
    if not m11:
        missing.append("11-layer Custom Enformer")
    if not m1:
        missing.append("1-layer Genentech Enformer")
    if not m0:
        missing.append("0-layer Conv-Only Enformer")
    if args.strict and missing:
        print(f"ERROR: missing evaluation results for: {', '.join(missing)}", file=sys.stderr)
        return 1

    # ----- Summary table -----
    param_meta = m0.get("parameter_summary") or {}
    active_0l = (
        f"{param_meta['active_parameters'] / 1e6:.1f}M"
        if "active_parameters" in param_meta
        else "55.7M"
    )
    total_0l = (
        f"{param_meta['total_parameters'] / 1e6:.1f}M"
        if "total_parameters" in param_meta
        else "77.0M"
    )

    metric_specs = [
        ("overall_acc", "Overall Accuracy"),
        ("balanced_acc", "Balanced Accuracy"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro-F1"),
        ("weighted_f1", "Weighted-F1"),
        ("macro_auroc", "Macro-AUROC"),
        ("macro_ap", "Macro-AP"),
    ]

    summary_rows = []
    for key, label in metric_specs:
        v11 = m11.get(key)
        v1 = m1.get(key)
        v0 = m0.get(key)
        d_0_11 = _delta(v0, v11)
        d_0_1 = _delta(v0, v1)
        d_1_11 = _delta(v1, v11)
        summary_rows.append({
            "metric": label,
            "custom_11t": _fmt_float(v11) if m11 else "PENDING",
            "genentech_1t": _fmt_float(v1) if m1 else "PENDING",
            "conv_only_0t": _fmt_float(v0) if m0 else "PENDING",
            "delta_0t_minus_11t": _fmt_float(d_0_11, signed=True) if (m11 and m0) else "N/A",
            "delta_0t_minus_1t": _fmt_float(d_0_1, signed=True) if (m1 and m0) else "N/A",
            "delta_1t_minus_11t": _fmt_float(d_1_11, signed=True) if (m11 and m1) else "N/A",
        })

    summary_csv = out_dir / "ablation_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # ----- Per-class breakdown (canonical 1_TssA .. 18_Quies) -----
    per_class_rows = []
    for state in STATE_NAMES:
        regime = "Localized" if state in LOCALIZED_STATES else "Broad/Distal"
        support = _get_support(state, m11, m1, m0)

        r11 = _get_state_val(m11, state, "recall", "accuracy")
        r1 = _get_state_val(m1, state, "recall", "accuracy")
        r0 = _get_state_val(m0, state, "recall", "accuracy")

        f11 = _get_state_val(m11, state, "f1_score")
        f1 = _get_state_val(m1, state, "f1_score")
        f0 = _get_state_val(m0, state, "f1_score")

        p11 = _get_state_val(m11, state, "precision")
        p1 = _get_state_val(m1, state, "precision")
        p0 = _get_state_val(m0, state, "precision")

        per_class_rows.append({
            "state_name": state,
            "regime": regime,
            "support": support if support is not None else "N/A",
            "recall_11t": _fmt_float(r11) if m11 else "PENDING",
            "recall_1t": _fmt_float(r1) if m1 else "PENDING",
            "recall_0t": _fmt_float(r0) if m0 else "PENDING",
            "delta_recall_0t_minus_11t": _fmt_float(_delta(r0, r11), signed=True) if (m11 and m0) else "N/A",
            "delta_recall_0t_minus_1t": _fmt_float(_delta(r0, r1), signed=True) if (m1 and m0) else "N/A",
            "f1_11t": _fmt_float(f11) if m11 else "PENDING",
            "f1_1t": _fmt_float(f1) if m1 else "PENDING",
            "f1_0t": _fmt_float(f0) if m0 else "PENDING",
            "delta_f1_0t_minus_11t": _fmt_float(_delta(f0, f11), signed=True) if (m11 and m0) else "N/A",
            "delta_f1_0t_minus_1t": _fmt_float(_delta(f0, f1), signed=True) if (m1 and m0) else "N/A",
            "precision_11t": _fmt_float(p11) if m11 else "PENDING",
            "precision_1t": _fmt_float(p1) if m1 else "PENDING",
            "precision_0t": _fmt_float(p0) if m0 else "PENDING",
            "_raw_r11": r11,
            "_raw_r1": r1,
            "_raw_r0": r0,
            "_raw_f11": f11,
            "_raw_f1": f1,
            "_raw_f0": f0,
        })

    per_class_csv = out_dir / "ablation_per_class.csv"
    csv_fields = [k for k in per_class_rows[0].keys() if not k.startswith("_raw_")]
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in per_class_rows:
            writer.writerow({k: row[k] for k in csv_fields})

    # ----- Functional regime summary ("Transformer Theory" test) -----
    regime_groups = [
        ("Localized Motif / Core Regulatory (8 states)", LOCALIZED_STATES),
        ("Spotlight Localized (1_TssA, 9_EnhA1)", set(SPOTLIGHT_LOCALIZED)),
        ("Broad / Distal Chromatin Domains (10 states)", BROAD_DOMAIN_STATES),
        ("Spotlight Broad/Distal (5_Tx, 12_ZNF, 13_Het, 16_ReprPC, 17_ReprPCWk)", set(SPOTLIGHT_BROAD)),
    ]

    def _mean_over(states: set[str], field: str) -> Optional[float]:
        vals = [row[field] for row in per_class_rows if row["state_name"] in states and row[field] is not None]
        return float(np.mean(vals)) if vals else None

    regime_rows = []
    for label, state_set in regime_groups:
        mr11 = _mean_over(state_set, "_raw_r11")
        mr1 = _mean_over(state_set, "_raw_r1")
        mr0 = _mean_over(state_set, "_raw_r0")
        mf11 = _mean_over(state_set, "_raw_f11")
        mf1 = _mean_over(state_set, "_raw_f1")
        mf0 = _mean_over(state_set, "_raw_f0")
        regime_rows.append({
            "regime_group": label,
            "mean_recall_11t": _fmt_float(mr11) if m11 else "PENDING",
            "mean_recall_1t": _fmt_float(mr1) if m1 else "PENDING",
            "mean_recall_0t": _fmt_float(mr0) if m0 else "PENDING",
            "delta_mean_recall_0t_minus_11t": _fmt_float(_delta(mr0, mr11), signed=True) if (m11 and m0) else "N/A",
            "mean_f1_11t": _fmt_float(mf11) if m11 else "PENDING",
            "mean_f1_1t": _fmt_float(mf1) if m1 else "PENDING",
            "mean_f1_0t": _fmt_float(mf0) if m0 else "PENDING",
            "delta_mean_f1_0t_minus_11t": _fmt_float(_delta(mf0, mf11), signed=True) if (m11 and m0) else "N/A",
        })

    regime_csv = out_dir / "ablation_regime_summary.csv"
    with open(regime_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(regime_rows[0].keys()))
        writer.writeheader()
        writer.writerows(regime_rows)

    # ----- Confusion matrix comparison plot -----
    cm_fig = out_dir / "ablation_confusion_matrices.png"
    plotted_cm = _maybe_plot_confusion_matrices(
        [
            ("Full Custom Enformer (11T)", custom_src),
            ("Genentech Enformer (1T)", gen_src),
            ("Conv-Only Ablated (0T)", abl_src),
        ],
        cm_fig,
    )

    # ----- Formatted text & markdown report -----
    lines = [
        "=" * 116,
        f"TRANSFORMER DEPTH ABLATION REPORT: {tag} (11T vs 1T vs 0T Conv-Only)",
        "=" * 116,
        "Model Capacity & Sources:",
        f"  1. Full Custom Enformer (11T) : 251.3M total (229.9M active) | {custom_src or 'MISSING'}",
        f"  2. Genentech Pruned    (1T)  :  71.5M total ( 71.4M backbone)| {gen_src or 'MISSING'}",
        f"  3. Conv-Only Ablated   (0T)  : {total_0l:>5s} total ({active_0l:>5s} active) | {abl_src or 'PENDING'}",
    ]
    if legacy_log_note:
        lines.append(f"  Note: {legacy_log_note}")
    lines.extend([
        "",
        "1. OVERALL METRICS COMPARISON",
        "-" * 116,
        f"{'Metric':<20s} | {'Custom (11T)':>12s} | {'Genentech (1T)':>14s} | {'ConvOnly (0T)':>13s} | "
        f"{'d(0T-11T)':>10s} | {'d(0T-1T)':>10s} | {'d(1T-11T)':>10s}",
        "-" * 116,
    ])
    for row in summary_rows:
        lines.append(
            f"{row['metric']:<20s} | {row['custom_11t']:>12s} | {row['genentech_1t']:>14s} | "
            f"{row['conv_only_0t']:>13s} | {row['delta_0t_minus_11t']:>10s} | "
            f"{row['delta_0t_minus_1t']:>10s} | {row['delta_1t_minus_11t']:>10s}"
        )

    lines.extend([
        "",
        "2. PER-CLASS BREAKDOWN (1_TssA through 18_Quies)",
        "-" * 116,
        f"{'State':<13s} | {'Regime':<12s} | {'Support':>9s} | "
        f"{'11T Rec':>8s} {'1T Rec':>8s} {'0T Rec':>8s} {'d(0-11)':>8s} | "
        f"{'11T F1':>8s} {'1T F1':>8s} {'0T F1':>8s} {'d(0-11)':>8s}",
        "-" * 116,
    ])
    for row in per_class_rows:
        lines.append(
            f"{row['state_name']:<13s} | {row['regime']:<12s} | {_fmt_int(row['support']) if isinstance(row['support'], int) else row['support']:>9s} | "
            f"{row['recall_11t']:>8s} {row['recall_1t']:>8s} {row['recall_0t']:>8s} {row['delta_recall_0t_minus_11t']:>8s} | "
            f"{row['f1_11t']:>8s} {row['f1_1t']:>8s} {row['f1_0t']:>8s} {row['delta_f1_0t_minus_11t']:>8s}"
        )

    lines.extend([
        "",
        "3. TRANSFORMER THEORY: LOCALIZED MOTIFS VS BROAD/DISTAL DOMAINS",
        "-" * 116,
        f"{'Functional Regime Group':<62s} | {'11T Rec':>8s} {'1T Rec':>8s} {'0T Rec':>8s} {'d(0-11)':>8s} | {'11T F1':>8s} {'0T F1':>8s}",
        "-" * 116,
    ])
    for row in regime_rows:
        lines.append(
            f"{row['regime_group']:<62s} | {row['mean_recall_11t']:>8s} {row['mean_recall_1t']:>8s} "
            f"{row['mean_recall_0t']:>8s} {row['delta_mean_recall_0t_minus_11t']:>8s} | "
            f"{row['mean_f1_11t']:>8s} {row['mean_f1_0t']:>8s}"
        )
    lines.append("=" * 116)

    report_txt = "\n".join(lines)
    (out_dir / "ablation_report.txt").write_text(report_txt, encoding="utf-8")

    # Markdown report
    md_lines = [
        f"# Transformer Depth Ablation Report: `{tag}`",
        "",
        "## Model Configurations",
        "",
        "| Model | Transformer Layers | Active / Backbone Params | Total Params | Source |",
        "| :--- | :---: | :---: | :---: | :--- |",
        f"| **Full Custom Enformer** | 11 | 229.9M | 251.3M | `{custom_src or 'MISSING'}` |",
        f"| **Genentech Pruned Enformer** | 1 | 71.4M | 71.5M | `{gen_src or 'MISSING'}` |",
        f"| **Conv-Only Ablated Enformer** | 0 | {active_0l} | {total_0l} | `{abl_src or 'PENDING'}` |",
        "",
    ]
    if legacy_log_note:
        md_lines.extend([f"> Note: {legacy_log_note}", ""])
    md_lines.extend([
        "## Overall Metrics",
        "",
        "| Metric | Custom (11T) | Genentech (1T) | Conv-Only (0T) | Delta (0T - 11T) | Delta (0T - 1T) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in summary_rows:
        md_lines.append(
            f"| {row['metric']} | {row['custom_11t']} | {row['genentech_1t']} | "
            f"{row['conv_only_0t']} | {row['delta_0t_minus_11t']} | {row['delta_0t_minus_1t']} |"
        )
    md_lines.extend([
        "",
        "## Per-Class Breakdown (`1_TssA` through `18_Quies`)",
        "",
        "| State | Regime | Support | 11T Recall | 1T Recall | 0T Recall | dRec (0T-11T) | 11T F1 | 1T F1 | 0T F1 | dF1 (0T-11T) |",
        "| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in per_class_rows:
        sup_str = _fmt_int(row["support"]) if isinstance(row["support"], int) else str(row["support"])
        md_lines.append(
            f"| `{row['state_name']}` | {row['regime']} | {sup_str} | "
            f"{row['recall_11t']} | {row['recall_1t']} | {row['recall_0t']} | {row['delta_recall_0t_minus_11t']} | "
            f"{row['f1_11t']} | {row['f1_1t']} | {row['f1_0t']} | {row['delta_f1_0t_minus_11t']} |"
        )
    md_lines.extend([
        "",
        "## Localized Motif States vs Broad/Distal Domain States",
        "",
        "| Functional Regime Group | 11T Mean Recall | 1T Mean Recall | 0T Mean Recall | dMeanRec (0T-11T) | 11T Mean F1 | 0T Mean F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in regime_rows:
        md_lines.append(
            f"| {row['regime_group']} | {row['mean_recall_11t']} | {row['mean_recall_1t']} | "
            f"{row['mean_recall_0t']} | {row['delta_mean_recall_0t_minus_11t']} | "
            f"{row['mean_f1_11t']} | {row['mean_f1_0t']} |"
        )
    (out_dir / "ablation_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(report_txt)
    print(f"\nSaved comparison artifacts to {out_dir}:")
    print(f"  - {summary_csv}")
    print(f"  - {per_class_csv}")
    print(f"  - {regime_csv}")
    print(f"  - {out_dir / 'ablation_report.txt'}")
    print(f"  - {out_dir / 'ablation_report.md'}")
    if plotted_cm:
        print(f"  - {cm_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

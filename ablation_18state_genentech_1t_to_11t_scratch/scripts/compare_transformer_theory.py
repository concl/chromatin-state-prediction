#!/usr/bin/env python3
"""4-Way "Transformer Theory" Comparison across Custom (11T/0T) and Genentech (1T/11T).

Compares all 4 controlled models on IHECRE00000001 (or any --tag):
  1. Custom Enformer — 11 Transformer Layers (251.3M total / 229.9M active)
  2. Custom Enformer — 0 Transformer Layers (Conv-Only Ablation, 77.0M / 55.7M active)
  3. Genentech gReLU — 1 Transformer Layer (71.5M total / 71.4M backbone, baseline)
  4. Genentech gReLU — 11 Transformer Layers (Expanded, 229.9M total / 229.8M backbone)

Explicitly evaluates whether restoring 10 transformer blocks in Genentech recovers
performance on broad/distal chromatin domain states (13_Het, 16_ReprPC, 17_ReprPCWk,
12_ZNF/Rpts, 5_Tx) and enhancer/promoter states (9_EnhA1, 1_TssA).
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
SPOTLIGHT_STATES = ["13_Het", "16_ReprPC", "17_ReprPCWk", "12_ZNF/Rpts", "5_Tx", "9_EnhA1", "1_TssA"]
SPOTLIGHT_BROAD = ["5_Tx", "12_ZNF/Rpts", "13_Het", "16_ReprPC", "17_ReprPCWk"]
SPOTLIGHT_LOCALIZED = ["1_TssA", "9_EnhA1"]


def _resolve_first_existing(candidates: list[Path]) -> Optional[Path]:
    for path in candidates:
        if path.exists():
            return path
    return None


def _fmt_float(val: Optional[float], signed: bool = False, digits: int = 4, missing: str = "N/A") -> str:
    if val is None:
        return missing
    return f"{val:{'+' if signed else ''}.{digits}f}"


def _fmt_pct(val: Optional[float], missing: str = "N/A") -> str:
    if val is None:
        return missing
    return f"{val:+.1f}%"


def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) - float(b)
    return None


def _recovery_pct(gen11: Optional[float], gen1: Optional[float], cust11: Optional[float]) -> Optional[float]:
    """Fraction of the (Custom 11T - Genentech 1T) gap closed by expanding Genentech 1T -> 11T."""
    if not all(isinstance(v, (int, float)) for v in (gen11, gen1, cust11)):
        return None
    gap = float(cust11) - float(gen1)
    if abs(gap) < 1e-8:
        return None
    return ((float(gen11) - float(gen1)) / gap) * 100.0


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


def _maybe_plot_confusion_matrices(sources: list[tuple[str, Optional[Path]]], out_path: Path) -> bool:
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

        fig, axes = plt.subplots(1, len(available), figsize=(10 * len(available), 9))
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
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
        plt.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return True
    except Exception as exc:
        print(f"Note: skipping confusion matrix plot ({exc})")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="4-Way Transformer Theory Comparison: Custom (11T, 0T) vs Genentech (1T, 11T)"
    )
    parser.add_argument("--tag", type=str, default="IHECRE00000001", help="Cell-type tag")
    parser.add_argument("--custom_11t_results", type=str, default=None)
    parser.add_argument("--custom_0t_results", type=str, default=None)
    parser.add_argument("--genentech_1t_results", type=str, default=None)
    parser.add_argument("--genentech_11t_results", type=str, default=None)
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Output directory (default: comparison)",
    )
    parser.add_argument("--strict", action="store_true", help="Fail if any of the 4 models is missing")
    args = parser.parse_args()

    tag = args.tag
    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (_PROJECT_ROOT / "comparison" if tag == "IHECRE00000001" else (_PROJECT_ROOT / "comparison" / tag))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    c11_src = (
        Path(args.custom_11t_results).resolve()
        if args.custom_11t_results
        else _resolve_first_existing([
            _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "comparison" / f"auroc_ap_{tag}" / "custom_metrics.json",
            _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag / "metrics.json",
            _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag,
        ])
    )
    c0_src = (
        Path(args.custom_0t_results).resolve()
        if args.custom_0t_results
        else _resolve_first_existing([
            _WORKSPACE_ROOT / "ablation_18state_0t_conv_only" / "results" / tag / "metrics.json",
            _WORKSPACE_ROOT / "ablation_18state_0t_conv_only" / "results" / "metrics.json",
            _WORKSPACE_ROOT / "ablation_18state_0t_conv_only" / "results",
        ])
    )
    g1_src = (
        Path(args.genentech_1t_results).resolve()
        if args.genentech_1t_results
        else _resolve_first_existing([
            _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "results" / f"results_{tag}" / "metrics.json",
            _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "comparison" / f"auroc_ap_{tag}" / "genentech_metrics.json",
        ])
    )
    g11_src = (
        Path(args.genentech_11t_results).resolve()
        if args.genentech_11t_results
        else _resolve_first_existing([
            _PROJECT_ROOT / "results" / tag / "metrics.json",
            _PROJECT_ROOT / "results" / "metrics.json",
            _PROJECT_ROOT / "results",
        ])
    )

    m_c11 = load_model_metrics(c11_src) if c11_src and c11_src.exists() else {}
    m_c0 = load_model_metrics(c0_src) if c0_src and c0_src.exists() else {}
    m_g1 = load_model_metrics(g1_src) if g1_src and g1_src.exists() else {}
    m_g11 = load_model_metrics(g11_src) if g11_src and g11_src.exists() else {}

    legacy_note = ""
    exp_dir = _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "results" / tag
    if exp_dir.exists():
        legacy = load_model_metrics(exp_dir)
        if legacy and c11_src and c11_src.suffix == ".json":
            legacy_note = (
                f"Custom 11T legacy eval log ({Path(legacy['_source_path']).name}) reports "
                f"Overall Acc={legacy.get('overall_acc', 0.0):.4f}, Balanced Acc={legacy.get('balanced_acc', 0.0):.4f}; "
                f"{c11_src.name} provides full Macro-F1={m_c11.get('macro_f1', 0.0):.4f}."
            )

    missing = []
    if not m_c11:
        missing.append("Custom Enformer (11T)")
    if not m_c0:
        missing.append("Custom Enformer (0T)")
    if not m_g1:
        missing.append("Genentech gReLU (1T)")
    if not m_g11:
        missing.append("Genentech gReLU (11T)")
    if args.strict and missing:
        print(f"ERROR: missing evaluation results for: {', '.join(missing)}", file=sys.stderr)
        return 1

    g11_params = m_g11.get("parameter_summary") or {}
    g11_total_str = f"{g11_params['total_parameters'] / 1e6:.1f}M" if "total_parameters" in g11_params else "229.9M"
    g11_bb_str = f"{g11_params['backbone_parameters'] / 1e6:.1f}M" if "backbone_parameters" in g11_params else "229.8M"

    metric_specs = [
        ("overall_acc", "Overall Accuracy"),
        ("balanced_acc", "Balanced Accuracy"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro-F1"),
        ("weighted_f1", "Weighted-F1"),
    ]

    summary_rows = []
    for key, label in metric_specs:
        v_c11 = m_c11.get(key)
        v_c0 = m_c0.get(key)
        v_g1 = m_g1.get(key)
        v_g11 = m_g11.get(key)
        summary_rows.append({
            "metric": label,
            "custom_11t": _fmt_float(v_c11) if m_c11 else "PENDING",
            "custom_0t": _fmt_float(v_c0) if m_c0 else "PENDING",
            "genentech_1t": _fmt_float(v_g1) if m_g1 else "PENDING",
            "genentech_11t": _fmt_float(v_g11) if m_g11 else "PENDING",
            "delta_gen11t_minus_gen1t": _fmt_float(_delta(v_g11, v_g1), signed=True) if (m_g11 and m_g1) else "N/A",
            "delta_gen11t_minus_custom11t": _fmt_float(_delta(v_g11, v_c11), signed=True) if (m_g11 and m_c11) else "N/A",
            "gap_recovered_pct": _fmt_pct(_recovery_pct(v_g11, v_g1, v_c11)) if (m_g11 and m_g1 and m_c11) else "N/A",
        })

    summary_csv = out_dir / "transformer_theory_4way_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    per_class_rows = []
    for state in STATE_NAMES:
        regime = "Localized" if state in LOCALIZED_STATES else "Broad/Distal"
        support = _get_support(state, m_c11, m_g1, m_c0, m_g11)

        r_c11 = _get_state_val(m_c11, state, "recall", "accuracy")
        r_c0 = _get_state_val(m_c0, state, "recall", "accuracy")
        r_g1 = _get_state_val(m_g1, state, "recall", "accuracy")
        r_g11 = _get_state_val(m_g11, state, "recall", "accuracy")

        f_c11 = _get_state_val(m_c11, state, "f1_score")
        f_c0 = _get_state_val(m_c0, state, "f1_score")
        f_g1 = _get_state_val(m_g1, state, "f1_score")
        f_g11 = _get_state_val(m_g11, state, "f1_score")

        per_class_rows.append({
            "state_name": state,
            "regime": regime,
            "spotlight": "YES" if state in SPOTLIGHT_STATES else "",
            "support": support if support is not None else "N/A",
            "acc_custom_11t": _fmt_float(r_c11) if m_c11 else "PENDING",
            "acc_custom_0t": _fmt_float(r_c0) if m_c0 else "PENDING",
            "acc_genentech_1t": _fmt_float(r_g1) if m_g1 else "PENDING",
            "acc_genentech_11t": _fmt_float(r_g11) if m_g11 else "PENDING",
            "delta_acc_gen11t_minus_gen1t": _fmt_float(_delta(r_g11, r_g1), signed=True) if (m_g11 and m_g1) else "N/A",
            "delta_acc_gen11t_minus_custom11t": _fmt_float(_delta(r_g11, r_c11), signed=True) if (m_g11 and m_c11) else "N/A",
            "acc_gap_recovered_pct": _fmt_pct(_recovery_pct(r_g11, r_g1, r_c11)) if (m_g11 and m_g1 and m_c11) else "N/A",
            "f1_custom_11t": _fmt_float(f_c11) if m_c11 else "PENDING",
            "f1_custom_0t": _fmt_float(f_c0) if m_c0 else "PENDING",
            "f1_genentech_1t": _fmt_float(f_g1) if m_g1 else "PENDING",
            "f1_genentech_11t": _fmt_float(f_g11) if m_g11 else "PENDING",
            "delta_f1_gen11t_minus_gen1t": _fmt_float(_delta(f_g11, f_g1), signed=True) if (m_g11 and m_g1) else "N/A",
            "_r_c11": r_c11,
            "_r_c0": r_c0,
            "_r_g1": r_g1,
            "_r_g11": r_g11,
            "_f_c11": f_c11,
            "_f_c0": f_c0,
            "_f_g1": f_g1,
            "_f_g11": f_g11,
        })

    per_class_csv = out_dir / "transformer_theory_4way_per_class.csv"
    csv_fields = [k for k in per_class_rows[0].keys() if not k.startswith("_")]
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in per_class_rows:
            writer.writerow({k: row[k] for k in csv_fields})

    domain_groups = [
        ("Localized Motif / Core Regulatory (8 states)", LOCALIZED_STATES),
        ("Spotlight Localized (1_TssA, 9_EnhA1)", set(SPOTLIGHT_LOCALIZED)),
        ("Broad / Distal Chromatin Domains (10 states)", BROAD_DOMAIN_STATES),
        ("Spotlight Broad/Distal (5_Tx, 12_ZNF/Rpts, 13_Het, 16_ReprPC, 17_ReprPCWk)", set(SPOTLIGHT_BROAD)),
    ]

    def _mean_over(states: set[str], field: str) -> Optional[float]:
        vals = [row[field] for row in per_class_rows if row["state_name"] in states and row[field] is not None]
        return float(np.mean(vals)) if vals else None

    domain_rows = []
    for label, state_set in domain_groups:
        mc11 = _mean_over(state_set, "_r_c11")
        mc0 = _mean_over(state_set, "_r_c0")
        mg1 = _mean_over(state_set, "_r_g1")
        mg11 = _mean_over(state_set, "_r_g11")
        fc11 = _mean_over(state_set, "_f_c11")
        fc0 = _mean_over(state_set, "_f_c0")
        fg1 = _mean_over(state_set, "_f_g1")
        fg11 = _mean_over(state_set, "_f_g11")
        domain_rows.append({
            "regime_group": label,
            "mean_acc_custom_11t": _fmt_float(mc11) if m_c11 else "PENDING",
            "mean_acc_custom_0t": _fmt_float(mc0) if m_c0 else "PENDING",
            "mean_acc_genentech_1t": _fmt_float(mg1) if m_g1 else "PENDING",
            "mean_acc_genentech_11t": _fmt_float(mg11) if m_g11 else "PENDING",
            "delta_acc_gen11t_minus_gen1t": _fmt_float(_delta(mg11, mg1), signed=True) if (m_g11 and m_g1) else "N/A",
            "gap_recovered_pct": _fmt_pct(_recovery_pct(mg11, mg1, mc11)) if (m_g11 and m_g1 and m_c11) else "N/A",
            "mean_f1_custom_11t": _fmt_float(fc11) if m_c11 else "PENDING",
            "mean_f1_custom_0t": _fmt_float(fc0) if m_c0 else "PENDING",
            "mean_f1_genentech_1t": _fmt_float(fg1) if m_g1 else "PENDING",
            "mean_f1_genentech_11t": _fmt_float(fg11) if m_g11 else "PENDING",
        })

    domain_csv = out_dir / "transformer_theory_4way_domains.csv"
    with open(domain_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(domain_rows[0].keys()))
        writer.writeheader()
        writer.writerows(domain_rows)

    cm_fig = out_dir / "transformer_theory_4way_confusion_matrices.png"
    plotted_cm = _maybe_plot_confusion_matrices(
        [
            ("Custom Enformer (11T)", c11_src),
            ("Custom Conv-Only (0T)", c0_src),
            ("Genentech gReLU (1T)", g1_src),
            ("Genentech Expanded (11T)", g11_src),
        ],
        cm_fig,
    )

    lines = [
        "=" * 128,
        f"TRANSFORMER THEORY 4-WAY ABLATION REPORT: {tag}",
        "=" * 128,
        "Models Compared:",
        f"  1. Custom Enformer    — 11 Transformer Layers (251.3M total / 229.9M active) | {c11_src or 'MISSING'}",
        f"  2. Custom Enformer    —  0 Transformer Layers ( 77.0M total /  55.7M active) | {c0_src or 'MISSING'}",
        f"  3. Genentech gReLU    —  1 Transformer Layer  ( 71.5M total /  71.4M bb    ) | {g1_src or 'MISSING'}",
        f"  4. Genentech gReLU    — 11 Transformer Layers ({g11_total_str:>5s} total / {g11_bb_str:>5s} bb    ) | {g11_src or 'PENDING'}",
    ]
    if legacy_note:
        lines.append(f"  Note: {legacy_note}")

    lines.extend([
        "",
        "1. OVERALL PERFORMANCE ACROSS ALL 4 MODELS",
        "-" * 128,
        f"{'Metric':<20s} | {'Custom(11T)':>11s} | {'Custom(0T)':>10s} | {'Gen(1T)':>9s} | "
        f"{'Gen(11T)':>9s} | {'d(G11-G1)':>10s} | {'d(G11-C11)':>10s} | {'GapRecov':>9s}",
        "-" * 128,
    ])
    for r in summary_rows:
        lines.append(
            f"{r['metric']:<20s} | {r['custom_11t']:>11s} | {r['custom_0t']:>10s} | {r['genentech_1t']:>9s} | "
            f"{r['genentech_11t']:>9s} | {r['delta_gen11t_minus_gen1t']:>10s} | {r['delta_gen11t_minus_custom11t']:>10s} | {r['gap_recovered_pct']:>9s}"
        )

    lines.extend([
        "",
        "2. PER-CLASS ACCURACY (RECALL) & F1 ACROSS 1_TssA THROUGH 18_Quies (* = Spotlight State)",
        "-" * 128,
        f"{'State':<14s} | {'Regime':<12s} | {'Support':>8s} | "
        f"{'C11T':>7s} {'C0T':>7s} {'G1T':>7s} {'G11T':>7s} {'d(G11-G1)':>9s} {'Recov':>7s} | "
        f"{'C11 F1':>7s} {'G1 F1':>7s} {'G11 F1':>7s}",
        "-" * 128,
    ])
    for r in per_class_rows:
        star = "*" if r["spotlight"] else " "
        sup = f"{r['support']:,}" if isinstance(r["support"], int) else str(r["support"])
        lines.append(
            f"{star}{r['state_name']:<13s} | {r['regime']:<12s} | {sup:>8s} | "
            f"{r['acc_custom_11t']:>7s} {r['acc_custom_0t']:>7s} {r['acc_genentech_1t']:>7s} "
            f"{r['acc_genentech_11t']:>7s} {r['delta_acc_gen11t_minus_gen1t']:>9s} {r['acc_gap_recovered_pct']:>7s} | "
            f"{r['f1_custom_11t']:>7s} {r['f1_genentech_1t']:>7s} {r['f1_genentech_11t']:>7s}"
        )

    lines.extend([
        "",
        "3. BROAD/DISTAL DOMAIN RECOVERY SPOTLIGHT (13_Het, 16_ReprPC, 17_ReprPCWk, 12_ZNF/Rpts, 5_Tx, 9_EnhA1)",
        "-" * 128,
        f"{'Functional Regime Group':<68s} | {'C11T':>7s} {'C0T':>7s} {'G1T':>7s} {'G11T':>7s} {'d(G11-G1)':>9s} {'Recov':>8s}",
        "-" * 128,
    ])
    for r in domain_rows:
        lines.append(
            f"{r['regime_group']:<68s} | {r['mean_acc_custom_11t']:>7s} {r['mean_acc_custom_0t']:>7s} "
            f"{r['mean_acc_genentech_1t']:>7s} {r['mean_acc_genentech_11t']:>7s} "
            f"{r['delta_acc_gen11t_minus_gen1t']:>9s} {r['gap_recovered_pct']:>8s}"
        )
    lines.append("=" * 128)

    report_txt = "\n".join(lines)
    (out_dir / "transformer_theory_4way_report.txt").write_text(report_txt, encoding="utf-8")

    md_lines = [
        f"# Transformer Theory 4-Way Comparison (`{tag}`)",
        "",
        "| # | Model | Transformer Layers | Params (Total / Active-Backbone) | Source |",
        "| :---: | :--- | :---: | :---: | :--- |",
        f"| 1 | **Custom Enformer (11T)** | 11 | 251.3M / 229.9M | `{c11_src or 'MISSING'}` |",
        f"| 2 | **Custom Conv-Only (0T)** | 0 | 77.0M / 55.7M | `{c0_src or 'MISSING'}` |",
        f"| 3 | **Genentech gReLU (1T Baseline)** | 1 | 71.5M / 71.4M | `{g1_src or 'MISSING'}` |",
        f"| 4 | **Genentech gReLU (11T Expanded)** | 11 | {g11_total_str} / {g11_bb_str} | `{g11_src or 'PENDING'}` |",
        "",
    ]
    if legacy_note:
        md_lines.extend([f"> {legacy_note}", ""])
    md_lines.extend([
        "## Overall Metrics",
        "",
        "| Metric | Custom (11T) | Custom (0T) | Genentech (1T) | Genentech (11T) | d(Gen11T - Gen1T) | Gap Recovered |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in summary_rows:
        md_lines.append(
            f"| {r['metric']} | {r['custom_11t']} | {r['custom_0t']} | {r['genentech_1t']} | "
            f"{r['genentech_11t']} | {r['delta_gen11t_minus_gen1t']} | {r['gap_recovered_pct']} |"
        )
    md_lines.extend([
        "",
        "## Per-Class Accuracy & F1 (`1_TssA` through `18_Quies`)",
        "",
        "| State | Regime | Support | C11T Acc | C0T Acc | G1T Acc | G11T Acc | d(G11-G1) | Gap Recov | C11T F1 | G1T F1 | G11T F1 |",
        "| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in per_class_rows:
        sup = f"{r['support']:,}" if isinstance(r["support"], int) else str(r["support"])
        tag_md = f"**`{r['state_name']}`**" if r["spotlight"] else f"`{r['state_name']}`"
        md_lines.append(
            f"| {tag_md} | {r['regime']} | {sup} | "
            f"{r['acc_custom_11t']} | {r['acc_custom_0t']} | {r['acc_genentech_1t']} | {r['acc_genentech_11t']} | "
            f"{r['delta_acc_gen11t_minus_gen1t']} | {r['acc_gap_recovered_pct']} | "
            f"{r['f1_custom_11t']} | {r['f1_genentech_1t']} | {r['f1_genentech_11t']} |"
        )
    md_lines.extend([
        "",
        "## Broad/Distal Domain Recovery Summary",
        "",
        "| Functional Regime Group | C11T Mean Acc | C0T Mean Acc | G1T Mean Acc | G11T Mean Acc | d(G11-G1) | Gap Recov |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in domain_rows:
        md_lines.append(
            f"| {r['regime_group']} | {r['mean_acc_custom_11t']} | {r['mean_acc_custom_0t']} | "
            f"{r['mean_acc_genentech_1t']} | {r['mean_acc_genentech_11t']} | "
            f"{r['delta_acc_gen11t_minus_gen1t']} | {r['gap_recovered_pct']} |"
        )
    (out_dir / "transformer_theory_4way_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(report_txt)
    print(f"\nSaved 4-way comparison outputs to {out_dir}:")
    print(f"  - {summary_csv}")
    print(f"  - {per_class_csv}")
    print(f"  - {domain_csv}")
    print(f"  - {out_dir / 'transformer_theory_4way_report.txt'}")
    print(f"  - {out_dir / 'transformer_theory_4way_report.md'}")
    if plotted_cm:
        print(f"  - {cm_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Depth vs. Parameter Count Comparison on IHECRE00000001 (7-Model Master Control Table).

Separates pure **parameter count** from **transformer attention depth** inside Genentech's
gReLU pipeline:
  - Pure Parameter Effect (at 1T):        `Genentech 1T Iso-Param (229.9M)` - `Genentech 1T (71.5M)`
  - Pure Attention-Depth Effect (229.9M): `Genentech 1T->11T Scratch (229.9M)` - `Genentech 1T Iso-Param (229.9M)`
  - Pretraining Effect (at 11T):          `Full Pretrained 11T in gReLU (C3)` - `Genentech 1T->11T Scratch`
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_PROJECT_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compare_models import load_model_metrics
from src.metrics import STATE_NAMES


def _first(candidates: list[Path]) -> Optional[Path]:
    return next((p for p in candidates if p.exists()), None)


def _fmt(val: Optional[float], signed: bool = False, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:{'+' if signed else ''}.{digits}f}"


def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return (float(a) - float(b)) if (isinstance(a, (int, float)) and isinstance(b, (int, float))) else None


def _pct_share(part: Optional[float], total: Optional[float]) -> str:
    if part is None or total is None or abs(total) < 1e-8:
        return "N/A"
    return f"{(part / total) * 100.0:.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description="7-Model Depth vs. Parameter Count Comparison")
    parser.add_argument("--tag", type=str, default="IHECRE00000001")
    parser.add_argument("--isoparam_results", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    tag = args.tag
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (_PROJECT_ROOT / "comparison")
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = {
        "c1_custom_11t": ("Custom Enformer (11T, Our Pipe / C1)", "11T", "229.9M (251.3M tot.)", _first([
            _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "comparison" / f"auroc_ap_{tag}" / "custom_metrics.json",
        ])),
        "c3_full_grelu_11t": ("Full Pretrained Enformer (11T, gReLU / C3)", "11T (pretr.)", "229.9M", _first([
            _WORKSPACE_ROOT / "distill_18state_2x2_full_enformer_in_genentech_c3" / "results" / "metrics.json",
        ])),
        "g11_scratch": ("Genentech 1T->11T Scratch (gReLU)", "11T (1p+10s)", "229.9M", _first([
            _WORKSPACE_ROOT / "ablation_18state_genentech_1t_to_11t_scratch" / "results" / "metrics.json",
        ])),
        "g1_isoparam": ("Genentech 1T Iso-Param (gReLU, 10x FFN)", "1T (strict)", "229.9M", Path(args.isoparam_results).resolve() if args.isoparam_results else _first([
            _PROJECT_ROOT / "results" / "metrics.json",
        ])),
        "c2_gen_ours_1t": ("Genentech Pruned (1T, Our Pipe / C2)", "1T", "71.5M", _first([
            _WORKSPACE_ROOT / "distill_18state_2x2_genentech_in_ours_c2" / "results" / "metrics.json",
        ])),
        "c4_gen_grelu_1t": ("Genentech Pruned (1T, gReLU / C4)", "1T", "71.5M", _first([
            _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "results" / f"results_{tag}" / "metrics.json",
        ])),
        "c0_conv_only": ("Custom Conv-Only (0T, Our Pipe)", "0T", "55.7M (77.0M tot.)", _first([
            _WORKSPACE_ROOT / "ablation_18state_0t_conv_only" / "results" / "metrics.json",
        ])),
    }

    metrics = {}
    for key, (_, _, _, path) in sources.items():
        metrics[key] = load_model_metrics(path) if (path and path.exists()) else {}

    if args.strict:
        missing = [k for k, v in metrics.items() if not v]
        if missing:
            print(f"ERROR: missing metrics for: {missing}", file=sys.stderr)
            return 1

    # Write summary CSV
    summary_rows = []
    for key, (label, depth, params, path) in sources.items():
        m = metrics[key]
        summary_rows.append({
            "key": key,
            "model": label,
            "transformer_depth": depth,
            "active_params": params,
            "overall_acc": m.get("overall_acc"),
            "balanced_acc": m.get("balanced_acc"),
            "macro_f1": m.get("macro_f1"),
            "weighted_f1": m.get("weighted_f1"),
            "source": str(path) if path else "",
        })
    with open(out_dir / "isoparam_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Exact Depth vs. Parameter Count Decomposition inside Genentech gReLU pipeline
    g1 = metrics["c4_gen_grelu_1t"]
    iso = metrics["g1_isoparam"]
    g11s = metrics["g11_scratch"]
    c3 = metrics["c3_full_grelu_11t"]
    decomp_rows = []
    for mkey, mname in [("overall_acc", "Overall Accuracy"), ("balanced_acc", "Balanced Accuracy"), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1")]:
        d_param = _delta(iso.get(mkey), g1.get(mkey))
        d_depth = _delta(g11s.get(mkey), iso.get(mkey))
        d_pretr = _delta(c3.get(mkey), g11s.get(mkey))
        d_tot_scratch = _delta(g11s.get(mkey), g1.get(mkey))
        d_tot_c3 = _delta(c3.get(mkey), g1.get(mkey))
        decomp_rows.append({
            "metric": mname,
            "param_effect_iso_minus_1t": d_param,
            "depth_effect_11t_scratch_minus_iso": d_depth,
            "pretrain_effect_c3_minus_11t_scratch": d_pretr,
            "total_11t_scratch_minus_1t": d_tot_scratch,
            "total_c3_minus_1t": d_tot_c3,
            "param_share_of_scratch_gain": _pct_share(d_param, d_tot_scratch),
            "depth_share_of_scratch_gain": _pct_share(d_depth, d_tot_scratch),
            "param_share_of_c3_gain": _pct_share(d_param, d_tot_c3),
            "depth_share_of_c3_gain": _pct_share(d_depth, d_tot_c3),
            "pretrain_share_of_c3_gain": _pct_share(d_pretr, d_tot_c3),
        })
    with open(out_dir / "isoparam_decomposition.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(decomp_rows[0].keys()))
        w.writeheader()
        w.writerows(decomp_rows)

    # Per-class recall & F1 comparison across the 4 gReLU models (1T, 1T Iso-Param, 1T->11T Scratch, C3)
    pc_rows = []
    for st in STATE_NAMES:
        def _pc(k, field):
            return metrics[k].get("per_class_dict", {}).get(st, {}).get(field)
        sup = _pc("c4_gen_grelu_1t", "support") or _pc("g1_isoparam", "support")
        pc_rows.append({
            "state": st,
            "support": sup,
            "g1_rec": _pc("c4_gen_grelu_1t", "recall"),
            "iso_rec": _pc("g1_isoparam", "recall"),
            "g11s_rec": _pc("g11_scratch", "recall"),
            "c3_rec": _pc("c3_full_grelu_11t", "recall"),
            "d_param_rec": _delta(_pc("g1_isoparam", "recall"), _pc("c4_gen_grelu_1t", "recall")),
            "d_depth_rec": _delta(_pc("g11_scratch", "recall"), _pc("g1_isoparam", "recall")),
            "g1_f1": _pc("c4_gen_grelu_1t", "f1_score"),
            "iso_f1": _pc("g1_isoparam", "f1_score"),
            "g11s_f1": _pc("g11_scratch", "f1_score"),
            "c3_f1": _pc("c3_full_grelu_11t", "f1_score"),
        })
    with open(out_dir / "isoparam_per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pc_rows[0].keys()))
        w.writeheader()
        w.writerows(pc_rows)

    # Markdown report
    md = [
        f"# 1T Iso-Parameter Control Report: `{tag}`",
        "",
        "## 1. Master 7-Model Table (Depth vs. Parameter Count)",
        "",
        "| Model | Attention Depth | Active Params | Overall Acc | Balanced Acc | Macro-F1 | Weighted-F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['model']} | {r['transformer_depth']} | {r['active_params']} | "
            f"{_fmt(r['overall_acc'])} | {_fmt(r['balanced_acc'])} | {_fmt(r['macro_f1'])} | {_fmt(r['weighted_f1'])} |"
        )
    md += [
        "",
        "## 2. Exact Decomposition Inside Genentech gReLU Pipeline",
        "",
        "| Metric | Params (`Iso−1T`) | Depth (`11Ts−Iso`) | Pretrain (`C3−11Ts`) | Total (`C3−1T`) | % Params (`C3−1T`) | % Depth (`C3−1T`) | % Pretrain (`C3−1T`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for d in decomp_rows:
        md.append(
            f"| {d['metric']} | {_fmt(d['param_effect_iso_minus_1t'], True)} | "
            f"{_fmt(d['depth_effect_11t_scratch_minus_iso'], True)} | "
            f"{_fmt(d['pretrain_effect_c3_minus_11t_scratch'], True)} | "
            f"{_fmt(d['total_c3_minus_1t'], True)} | "
            f"{d['param_share_of_c3_gain']} | {d['depth_share_of_c3_gain']} | {d['pretrain_share_of_c3_gain']} |"
        )
    md += [
        "",
        "## 3. Per-Class Recall (1T → Iso-Param → 11T Scratch → C3 Pretrained)",
        "",
        "| State | Support | 1T (`C4`) | 1T Iso-Param | 11T Scratch | C3 Pretr. | Δ Params (`Iso−1T`) | Δ Depth (`11Ts−Iso`) |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for p in pc_rows:
        md.append(
            f"| `{p['state']}` | {p['support'] or 'N/A'} | {_fmt(p['g1_rec'])} | {_fmt(p['iso_rec'])} | "
            f"{_fmt(p['g11s_rec'])} | {_fmt(p['c3_rec'])} | {_fmt(p['d_param_rec'], True)} | {_fmt(p['d_depth_rec'], True)} |"
        )
    md_text = "\n".join(md) + "\n"
    (out_dir / "isoparam_report.md").write_text(md_text, encoding="utf-8")
    (out_dir / "isoparam_report.txt").write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

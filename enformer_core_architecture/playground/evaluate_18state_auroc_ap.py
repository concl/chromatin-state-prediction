#!/usr/bin/env python3
"""Evaluate 18-state Custom Enformer and Genentech Enformer with AUROC and Average Precision.

Evaluates saved 18-state checkpoints on the held-out test shards for a given cell tag
(e.g., IHECRE00000001, IHECRE00000002), computing:
- Overall Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1
- Macro-AUROC, Support-Weighted AUROC, Per-Class OvR AUROC
- Macro Average Precision (AP), Support-Weighted AP, Per-Class AP
- Side-by-side Custom vs. Genentech comparison reports
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from architecture.enformer_dataset import ShardedChromatinDataset
from architecture.enformer_trainer import (
    EnformerForSequenceClassification,
    load_enformer_checkpoint,
)
from architecture.genentech_model import GenentechEnformerForSequenceClassification
from architecture.metrics import NUM_CLASSES, STATE_NAMES


def compute_classification_and_prob_metrics(
    probs: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    state_names: List[str],
    model_name: str,
) -> dict:
    """Compute overall, per-class, AUROC, and Average Precision metrics."""
    num_classes = len(state_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(targets, preds))
    bal_acc = float(balanced_accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0))

    precision, recall, f1, support = precision_recall_fscore_support(
        targets, preds, labels=labels, zero_division=0
    )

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

    per_class_records = []
    for i, state in enumerate(state_names):
        per_class_records.append({
            "state_idx": i,
            "state": state,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
            "auroc": per_class_auroc[i],
            "average_precision": per_class_ap[i],
            "support": int(support[i]),
        })

    return {
        "model_name": model_name,
        "total_evaluated_bins": int(len(targets)),
        "num_classes": num_classes,
        "overall_metrics": {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "macro_auroc": macro_auroc,
            "weighted_auroc": weighted_auroc,
            "macro_ap": macro_ap,
            "weighted_ap": weighted_ap,
        },
        "per_class_metrics": per_class_records,
    }


def load_model(model_type: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    """Load Custom Enformer (any transformer depth) or Genentech Enformer 18-state checkpoint."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if model_type in ("custom", "ablated"):
        model, ckpt_info = load_enformer_checkpoint(
            ckpt_path,
            num_labels=NUM_CLASSES,
            map_location=device,
            use_checkpointing=False,
        )
        print(f"  Loaded Custom Enformer (num_transformer_layers={ckpt_info['num_transformer_layers']})", flush=True)
    elif model_type == "genentech":
        model = GenentechEnformerForSequenceClassification(num_labels=NUM_CLASSES, crop_len=320)
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        if any(k.startswith("model.") for k in state_dict.keys()):
            state_dict = {k[6:] if k.startswith("model.") else k: v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.to(device)
    model.eval()
    return model


def evaluate_single_model(
    model_type: str,
    ckpt_path: Path,
    data_dir: Path,
    device: torch.device,
    batch_size: int,
    amp_dtype: torch.dtype,
    use_amp: bool,
    tag: str,
) -> dict:
    """Run forward evaluation and collect per-bin probabilities and labels."""
    print(f"\n[{tag}] Loading {model_type} checkpoint: {ckpt_path}", flush=True)
    model = load_model(model_type, ckpt_path, device)

    dataset = ShardedChromatinDataset(data_dir, shuffle=False)
    dataloader = DataLoader(dataset, batch_size=batch_size)
    print(f"[{tag}] Evaluating {model_type} across {len(dataset.files)} shard(s)...", flush=True)

    probs_chunks = []
    preds_chunks = []
    targets_chunks = []

    with torch.no_grad():
        for step, (inputs, labels) in enumerate(dataloader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(inputs)  # [B, 896, 18]

            logits_flat = logits.float().reshape(-1, NUM_CLASSES)
            labels_flat = labels.reshape(-1).numpy()

            valid = (labels_flat >= 0) & (labels_flat < NUM_CLASSES)
            if not valid.all():
                logits_flat = logits_flat[torch.from_numpy(valid).to(logits_flat.device)]
                labels_flat = labels_flat[valid]

            probs_flat = torch.softmax(logits_flat, dim=-1).cpu().numpy().astype(np.float32)
            preds_flat = probs_flat.argmax(axis=-1).astype(np.int64)

            probs_chunks.append(probs_flat)
            preds_chunks.append(preds_flat)
            targets_chunks.append(labels_flat.astype(np.int64))

            if step % 200 == 0:
                print(f"  [{tag} | {model_type}] Processed {step} batches...", flush=True)

    probs_arr = np.concatenate(probs_chunks, axis=0)
    preds_arr = np.concatenate(preds_chunks, axis=0)
    targets_arr = np.concatenate(targets_chunks, axis=0)

    if not np.isfinite(probs_arr).all():
        n_bad = int((~np.isfinite(probs_arr)).any(axis=1).sum())
        raise RuntimeError(
            f"[{tag} | {model_type}] Non-finite probabilities detected in {n_bad:,}/{len(probs_arr):,} bins "
            f"(use --mixed_precision no or bf16 instead of fp16)."
        )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[{tag} | {model_type}] Computing AUROC & Average Precision over {len(targets_arr):,} bins...", flush=True)
    return compute_classification_and_prob_metrics(
        probs=probs_arr,
        preds=preds_arr,
        targets=targets_arr,
        state_names=STATE_NAMES,
        model_name=f"{model_type}_enformer_{tag}",
    )


def save_cell_comparison(custom_res: dict, gen_res: dict, out_dir: Path, tag: str) -> None:
    """Save JSON, CSV, and human-readable comparison report for a cell tag."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "custom_metrics.json").write_text(json.dumps(custom_res, indent=2))
    (out_dir / "genentech_metrics.json").write_text(json.dumps(gen_res, indent=2))
    pd.DataFrame(custom_res["per_class_metrics"]).to_csv(out_dir / "custom_per_class.csv", index=False)
    pd.DataFrame(gen_res["per_class_metrics"]).to_csv(out_dir / "genentech_per_class.csv", index=False)

    c_ov = custom_res["overall_metrics"]
    g_ov = gen_res["overall_metrics"]
    metrics_spec = [
        ("accuracy", "Accuracy", True),
        ("balanced_accuracy", "Balanced Accuracy", True),
        ("macro_f1", "Macro-F1", False),
        ("weighted_f1", "Weighted-F1", False),
        ("macro_auroc", "Macro-AUROC", False),
        ("weighted_auroc", "Weighted-AUROC", False),
        ("macro_ap", "Macro-AP", False),
        ("weighted_ap", "Weighted-AP", False),
    ]

    overall_rows = []
    for key, label, _ in metrics_spec:
        c_v = c_ov.get(key)
        g_v = g_ov.get(key)
        overall_rows.append({
            "Metric": label,
            "Custom Enformer": c_v,
            "Genentech": g_v,
            "Difference": (c_v - g_v) if (c_v is not None and g_v is not None) else None,
        })
    pd.DataFrame(overall_rows).to_csv(out_dir / "comparison_overall.csv", index=False)

    c_pc = {r["state"]: r for r in custom_res["per_class_metrics"]}
    g_pc = {r["state"]: r for r in gen_res["per_class_metrics"]}
    pc_rows = []
    for state in STATE_NAMES:
        cr = c_pc[state]
        gr = g_pc[state]
        pc_rows.append({
            "State": state,
            "Support": cr["support"],
            "Custom Recall": cr["recall"],
            "Genentech Recall": gr["recall"],
            "Delta Recall": cr["recall"] - gr["recall"],
            "Custom F1": cr["f1_score"],
            "Genentech F1": gr["f1_score"],
            "Delta F1": cr["f1_score"] - gr["f1_score"],
            "Custom AUROC": cr["auroc"],
            "Genentech AUROC": gr["auroc"],
            "Delta AUROC": (cr["auroc"] - gr["auroc"]) if (cr["auroc"] is not None and gr["auroc"] is not None) else None,
            "Custom AP": cr["average_precision"],
            "Genentech AP": gr["average_precision"],
            "Delta AP": (cr["average_precision"] - gr["average_precision"]) if (cr["average_precision"] is not None and gr["average_precision"] is not None) else None,
        })
    pd.DataFrame(pc_rows).to_csv(out_dir / "comparison_per_class.csv", index=False)

    def _fmt(v: Optional[float], pct: bool = False, signed: bool = False) -> str:
        if v is None:
            return "N/A"
        if pct:
            return f"{v * 100:+.2f}%" if signed else f"{v * 100:.2f}%"
        return f"{v:+.4f}" if signed else f"{v:.4f}"

    lines = [
        "=" * 116,
        f"18-STATE HEAD-TO-HEAD EVALUATION WITH AUROC & AVERAGE PRECISION: {tag}",
        f"Evaluated Test Bins: {custom_res['total_evaluated_bins']:,}",
        "=" * 116,
        "",
        "1. OVERALL METRICS",
        "-" * 116,
        f"{'Metric':<25s} | {'Custom Enformer':>16s} | {'Genentech':>16s} | {'Difference':>16s}",
        "-" * 116,
    ]
    for (key, label, is_pct), row in zip(metrics_spec, overall_rows):
        lines.append(
            f"{label:<25s} | {_fmt(row['Custom Enformer'], pct=is_pct):>16s} | "
            f"{_fmt(row['Genentech'], pct=is_pct):>16s} | "
            f"{_fmt(row['Difference'], pct=is_pct, signed=True):>16s}"
        )
    lines.extend([
        "-" * 116,
        "",
        "2. PER-CLASS AUROC & AVERAGE PRECISION",
        "-" * 116,
        f"{'State':<14s} | {'Cust AUC':>8s} {'Gen AUC':>8s} {'dAUC':>8s} | "
        f"{'Cust AP':>8s} {'Gen AP':>8s} {'dAP':>8s} | {'Cust Rec':>8s} {'Gen Rec':>8s} | {'Support':>9s}",
        "-" * 116,
    ])
    for r in pc_rows:
        lines.append(
            f"{r['State']:<14s} | "
            f"{_fmt(r['Custom AUROC']):>8s} {_fmt(r['Genentech AUROC']):>8s} {_fmt(r['Delta AUROC'], signed=True):>8s} | "
            f"{_fmt(r['Custom AP']):>8s} {_fmt(r['Genentech AP']):>8s} {_fmt(r['Delta AP'], signed=True):>8s} | "
            f"{_fmt(r['Custom Recall'], pct=True):>8s} {_fmt(r['Genentech Recall'], pct=True):>8s} | {r['Support']:9d}"
        )
    lines.append("=" * 116)
    report = "\n".join(lines)
    (out_dir / "comparison_report.txt").write_text(report)
    print("\n" + report, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 18-State Custom & Genentech Enformer with AUROC/AP")
    parser.add_argument("--tags", nargs="+", default=["IHECRE00000001", "IHECRE00000002"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--mixed_precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "no"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.mixed_precision == "bf16":
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16
    elif args.mixed_precision == "fp16":
        use_amp = device.type == "cuda"
        amp_dtype = torch.float16
    elif args.mixed_precision == "auto":
        # Enformer overflows FP16 dynamic range during inference; use BF16 on Ampere+ (cc >= 8) and FP32 otherwise.
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
            use_amp = True
            amp_dtype = torch.bfloat16
        else:
            use_amp = False
            amp_dtype = torch.float32
    else:
        use_amp = False
        amp_dtype = torch.float32

    print(
        f"Resolved device={device}, amp={use_amp}, dtype={amp_dtype if use_amp else 'fp32'}",
        flush=True,
    )

    for tag in args.tags:
        custom_ckpt = _WORKSPACE_ROOT / "exp_18state_custom_enformer_7cells" / "checkpoints" / f"checkpoints_{tag}" / f"enformer_{tag}.pt"
        gen_ckpt = _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "checkpoints" / f"checkpoints_{tag}" / f"genentech_{tag}_final.pt"
        test_dir = _PROJECT_ROOT / "shared_data" / f"binned_dataframe_{tag}" / "test_shards"
        out_dir = _WORKSPACE_ROOT / "exp_18state_genentech_vs_custom_h2h" / "comparison" / f"auroc_ap_{tag}"

        custom_res = evaluate_single_model(
            "custom", custom_ckpt, test_dir, device, args.batch_size, amp_dtype, use_amp, tag
        )
        gen_res = evaluate_single_model(
            "genentech", gen_ckpt, test_dir, device, args.batch_size, amp_dtype, use_amp, tag
        )
        save_cell_comparison(custom_res, gen_res, out_dir, tag)


if __name__ == "__main__":
    main()

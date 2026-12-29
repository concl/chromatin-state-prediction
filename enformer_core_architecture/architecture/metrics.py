"""Shared chromatin-state classification metrics and reporting.

Extracted from playground/evaluate_enformer.py so that the per-epoch
validation inside the training loop and the standalone final evaluation
report *identical* numbers in an *identical* format. Checkpoint selection
depends on balanced accuracy, so the training loop must not carry its own
slightly-different copy of this arithmetic.

The printed formats here are byte-for-byte the ones evaluate_enformer.py
emitted before the extraction: run_pipeline.sh greps for
``FINAL EVALUATION RESULTS`` and embeds the block verbatim in the per-cell
experiment log, so the layout is load-bearing.
"""

from __future__ import annotations

import os

import numpy as np

# Human-readable state names (1-indexed ChromHMM)
STATE_NAMES = [
    "1_TssA",
    "2_TssFlnk",
    "3_TssFlnkU",
    "4_TssFlnkD",
    "5_Tx",
    "6_TxWk",
    "7_EnhG1",
    "8_EnhG2",
    "9_EnhA1",
    "10_EnhA2",
    "11_EnhWk",
    "12_ZNF/Rpts",
    "13_Het",
    "14_TssBiv",
    "15_EnhBiv",
    "16_ReprPC",
    "17_ReprPCWk",
    "18_Quies",
]

NUM_CLASSES = len(STATE_NAMES)


def new_confusion(num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Return a zeroed ``[num_classes, num_classes]`` confusion accumulator."""
    return np.zeros((num_classes, num_classes), dtype=np.int64)


def update_confusion(confusion: np.ndarray, labels_flat, preds_flat) -> None:
    """Accumulate one batch of (true, predicted) pairs into ``confusion``.

    Vectorized via a single ``bincount`` over flattened (true, pred) pairs;
    the previous per-element Python loop cost ~1.7M iterations per full test
    pass. Results are identical.

    Args:
        confusion: Accumulator of shape [C, C]; modified in place.
        labels_flat: 1-D array of 0-indexed true classes.
        preds_flat: 1-D array of 0-indexed predicted classes.
    """
    num_classes = confusion.shape[0]
    labels_flat = np.asarray(labels_flat).ravel()
    preds_flat = np.asarray(preds_flat).ravel()

    valid = (labels_flat >= 0) & (labels_flat < num_classes)
    if not valid.all():
        labels_flat = labels_flat[valid]
        preds_flat = preds_flat[valid]

    flat = labels_flat.astype(np.int64) * num_classes + preds_flat.astype(np.int64)
    confusion += np.bincount(flat, minlength=num_classes ** 2).reshape(
        num_classes, num_classes
    )


def compute_metrics(confusion) -> dict:
    """Compute per-class accuracy, balanced accuracy, and overall accuracy.

    Args:
        confusion: 2D numpy array [num_classes, num_classes] where
                   confusion[i, j] = count of true class i predicted as class j.

    Returns:
        Dict with keys ``per_class_acc``, ``balanced_acc``, ``overall_acc``,
        ``confusion``, and ``total_per_class``.
    """
    confusion = np.asarray(confusion)
    num_classes = confusion.shape[0]
    total_per_class = confusion.sum(axis=1)  # true class counts
    correct_per_class = np.diag(confusion)   # correct predictions per class

    per_class_acc = np.zeros(num_classes, dtype=np.float64)
    mask = total_per_class > 0
    per_class_acc[mask] = correct_per_class[mask] / total_per_class[mask]

    balanced_acc = per_class_acc[mask].mean() if mask.any() else 0.0
    overall_acc = (
        correct_per_class.sum() / total_per_class.sum()
        if total_per_class.sum() > 0 else 0.0
    )

    return {
        "per_class_acc": per_class_acc,
        "balanced_acc": balanced_acc,
        "overall_acc": overall_acc,
        "confusion": confusion,
        "total_per_class": total_per_class,
    }


def macro_recall(metrics: dict) -> float:
    """Mean recall over classes that are actually present.

    Identical to balanced accuracy for a single-label confusion matrix; kept
    as a separate name so ``--select_by macro_recall`` reads honestly rather
    than aliasing silently to a differently-named metric.
    """
    total = metrics["total_per_class"]
    mask = total > 0
    return float(metrics["per_class_acc"][mask].mean()) if mask.any() else 0.0


def compute_comprehensive_metrics(
    confusion: np.ndarray,
    state_names: list[str] | None = None,
) -> dict:
    """Compute overall, per-class, macro, and weighted metrics from a confusion matrix.

    Args:
        confusion: 2D array ``[num_classes, num_classes]`` where ``confusion[i, j]``
            is the count of true class ``i`` predicted as class ``j``.
        state_names: Ordered class labels; defaults to ``STATE_NAMES``.

    Returns:
        Dict containing ``overall_acc``, ``balanced_acc``, ``macro_recall``,
        ``macro_f1``, ``weighted_f1``, ``total_bins``, and ``per_class``.
    """
    state_names = state_names or STATE_NAMES
    confusion = np.asarray(confusion)
    num_classes = len(state_names)
    total_samples = float(confusion.sum())
    total_per_class = confusion.sum(axis=1)
    pred_per_class = confusion.sum(axis=0)
    correct_per_class = np.diag(confusion)

    per_class_recall = np.zeros(num_classes, dtype=np.float64)
    per_class_precision = np.zeros(num_classes, dtype=np.float64)
    per_class_f1 = np.zeros(num_classes, dtype=np.float64)

    for i in range(num_classes):
        if total_per_class[i] > 0:
            per_class_recall[i] = correct_per_class[i] / total_per_class[i]
        if pred_per_class[i] > 0:
            per_class_precision[i] = correct_per_class[i] / pred_per_class[i]
        denom = per_class_precision[i] + per_class_recall[i]
        if denom > 0:
            per_class_f1[i] = 2.0 * (per_class_precision[i] * per_class_recall[i]) / denom

    present_mask = total_per_class > 0
    balanced_acc = float(per_class_recall[present_mask].mean()) if present_mask.any() else 0.0
    overall_acc = float(correct_per_class.sum() / total_samples) if total_samples > 0 else 0.0
    macro_f1 = float(per_class_f1[present_mask].mean()) if present_mask.any() else 0.0
    weighted_f1 = (
        float((per_class_f1 * total_per_class).sum() / total_samples)
        if total_samples > 0
        else 0.0
    )

    per_class_records = []
    for i, name in enumerate(state_names):
        per_class_records.append({
            "class_idx": i,
            "state_name": name,
            "support": int(total_per_class[i]),
            "predicted_count": int(pred_per_class[i]),
            "accuracy": float(per_class_recall[i]),
            "recall": float(per_class_recall[i]),
            "precision": float(per_class_precision[i]),
            "f1_score": float(per_class_f1[i]),
        })

    return {
        "overall_acc": overall_acc,
        "balanced_acc": balanced_acc,
        "macro_recall": balanced_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "total_bins": int(total_samples),
        "per_class": per_class_records,
    }


def format_progress_report(metrics: dict, step: int, total_bins: int,
                           state_names=None) -> str:
    """Format the intermediate per-step report used during evaluation."""
    state_names = state_names or STATE_NAMES
    lines = [
        f"--- Step {step} ({total_bins:,} bins processed) ---",
        f"  Overall Accuracy:  {metrics['overall_acc']:.4f}",
        f"  Balanced Accuracy: {metrics['balanced_acc']:.4f}",
        "  Per-class accuracy:",
    ]
    for c in range(len(state_names)):
        t = metrics["total_per_class"][c]
        if t > 0:
            lines.append(
                f"    {state_names[c]:>14s}: {metrics['per_class_acc'][c]:.4f}  (n={t:,})"
            )
        else:
            lines.append(f"    {state_names[c]:>14s}:  N/A  (no samples)")
    return "\n".join(lines)


def format_final_report(metrics: dict, total_bins: int, state_names=None,
                        title: str = "FINAL EVALUATION RESULTS") -> str:
    """Format the final evaluation block (per-class breakdown sorted by accuracy)."""
    state_names = state_names or STATE_NAMES
    lines = [
        "=" * 60,
        title,
        "=" * 60,
        f"Total bins evaluated: {total_bins:,}",
        f"Overall Accuracy:     {metrics['overall_acc']:.4f}",
        f"Balanced Accuracy:    {metrics['balanced_acc']:.4f}",
        "",
        "Per-class breakdown (sorted by accuracy):",
    ]

    class_results = []
    for c in range(len(state_names)):
        t = metrics["total_per_class"][c]
        if t > 0:
            class_results.append((c, metrics["per_class_acc"][c], t))
    class_results.sort(key=lambda x: x[1], reverse=True)

    for c, acc, n in class_results:
        lines.append(f"  {state_names[c]:>14s}: {acc:.4f}  (n={n:,})")
    return "\n".join(lines)


def plot_confusion_matrix(confusion, state_names, title, save_path):
    """Plot a row-normalized confusion matrix and save it as a PNG.

    Args:
        confusion: 2D numpy array [num_classes, num_classes] (raw counts).
        state_names: list of class label strings.
        title: plot title string.
        save_path: Path or str where the PNG will be saved.
    """
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend for headless PNG generation
    import matplotlib.pyplot as plt
    import seaborn as sns

    confusion = np.asarray(confusion)
    # Row-normalize: each row sums to 1 (recall / per-class accuracy)
    row_sums = confusion.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = confusion.astype(np.float64) / row_sums
        cm_norm[np.isnan(cm_norm)] = 0.0

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=state_names,
        yticklabels=state_names,
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Fraction of true class"},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved to {save_path}")

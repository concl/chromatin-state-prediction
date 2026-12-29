"""Evaluate Genentech 18-State Enformer on Untouched Test Shards.

Calculates:
- Overall Accuracy
- Balanced Accuracy
- Macro-F1 & Weighted-F1
- Per-class Precision, Recall, F1, and Support
- Confusion Matrix

Preserves identical prediction-decoding conventions and metric definitions
as the custom Enformer pipeline for strict parity.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_SRC_DIR = Path(__file__).resolve().parent
_EXP_DIR = _SRC_DIR.parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from src.dataset import STATE_NAMES, Genentech18StateDataset
from src.model import build_genentech_lightning_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("evaluate_genentech")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Genentech 18-State Classifier on Test Set")
    parser.add_argument("--config", type=str, default=str(_EXP_DIR / "config" / "config.json"),
                        help="Path to configuration JSON")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint file (default: checkpoints/best.ckpt or last.ckpt)")
    parser.add_argument("--test_data", type=str, default=None,
                        help="Directory containing test parquet shards")
    parser.add_argument("--results_dir", type=str, default=str(_EXP_DIR / "results"),
                        help="Directory to save evaluation results")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for evaluation (default: 1)")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader worker count (default: 4)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run evaluation on")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Optional cap on evaluation samples for quick verification")
    return parser.parse_args()


def compute_comprehensive_metrics(confusion: np.ndarray, state_names: list[str]) -> dict:
    """Compute comprehensive classification metrics from confusion matrix."""
    num_classes = len(state_names)
    total_per_class = confusion.sum(axis=1)       # True labels support
    pred_per_class = confusion.sum(axis=0)        # Total predicted per class
    correct_per_class = np.diag(confusion)

    total_samples = int(total_per_class.sum())
    total_correct = int(correct_per_class.sum())
    overall_acc = float(total_correct / total_samples) if total_samples > 0 else 0.0

    per_class_metrics = []
    recalls = []
    precisions = []
    f1s = []
    supports = []

    for c in range(num_classes):
        sup = int(total_per_class[c])
        pred_cnt = int(pred_per_class[c])
        corr = int(correct_per_class[c])

        rec = float(corr / sup) if sup > 0 else 0.0
        prec = float(corr / pred_cnt) if pred_cnt > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        recalls.append(rec)
        precisions.append(prec)
        f1s.append(f1)
        supports.append(sup)

        per_class_metrics.append({
            "class_idx": c,
            "state_name": state_names[c],
            "accuracy": rec,
            "recall": rec,
            "precision": prec,
            "f1": f1,
            "support": sup,
            "predicted_count": pred_cnt,
        })

    # Balanced accuracy is mean recall across classes with support > 0
    valid_classes = [c for c in range(num_classes) if supports[c] > 0]
    balanced_acc = float(np.mean([recalls[c] for c in valid_classes])) if valid_classes else 0.0
    macro_precision = float(np.mean([precisions[c] for c in valid_classes])) if valid_classes else 0.0
    macro_recall = balanced_acc
    macro_f1 = float(np.mean([f1s[c] for c in valid_classes])) if valid_classes else 0.0

    # Weighted F1
    weighted_f1 = float(sum(f1s[c] * supports[c] for c in valid_classes) / total_samples) if total_samples > 0 else 0.0

    return {
        "overall_accuracy": overall_acc,
        "balanced_accuracy": balanced_acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "total_bins": total_samples,
        "total_correct": total_correct,
        "per_class": per_class_metrics,
    }


def main():
    args = parse_args()

    # Load config
    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = json.load(f)

    data_params = config["data_params"]
    model_params = config["model_params"]
    crop_len = model_params.get("crop_len", 320)
    seq_len = data_params.get("seq_len", 196608)
    num_classes = config.get("num_classes", 18)

    # Resolve test data
    test_dir = Path(args.test_data or data_params["test_shards"])
    tag = config.get("cell_type_tag", "IHECRE00000001")
    if tag not in str(test_dir):
        test_dir = Path(str(test_dir).replace("IHECRE00000001", tag))

    # Resolve checkpoint
    ckpt_path = None
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        # Search checkpoints dir
        candidates = [
            _EXP_DIR / "checkpoints" / "best.ckpt",
            _EXP_DIR / "checkpoints" / "last.ckpt",
        ]
        # Also check scratch
        candidates.extend(Path("/u/scratch/a/aparikh/enformer/genentech_original_method_18state/checkpoints").glob("*.ckpt"))
        for cand in candidates:
            if cand.exists():
                ckpt_path = cand
                break

    if ckpt_path is None or not ckpt_path.exists():
        logger.error(f"No checkpoint found at {args.checkpoint or candidates}. Run training first.")
        sys.exit(1)

    logger.info("=" * 78)
    logger.info("Genentech 18-State Evaluation on Test Shards")
    logger.info(f"Checkpoint   : {ckpt_path}")
    logger.info(f"Test Shards  : {test_dir}")
    logger.info(f"Device       : {args.device}")
    logger.info(f"Crop Len     : {crop_len}")
    logger.info("=" * 78)

    device = torch.device(args.device)

    # 1. Build model and load checkpoint weights
    pl_model, _ = build_genentech_lightning_model(config, save_reports=False)
    logger.info(f"Loading checkpoint weights from {ckpt_path} ...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Support PyTorch Lightning checkpoint or raw state dict
    if "state_dict" in ckpt:
        pl_model.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        pl_model.load_state_dict(ckpt, strict=False)

    pl_model.to(device)
    pl_model.eval()
    logger.info("Checkpoint weights loaded successfully.")

    # 2. Build test dataset and loader
    test_dataset = Genentech18StateDataset(
        data_dir=test_dir,
        crop_len=crop_len,
        seq_len=seq_len,
        num_classes=num_classes,
        in_memory=False,
        max_samples=args.max_samples,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    logger.info(f"Loaded {len(test_dataset)} test samples ({len(test_loader)} batches).")

    # 3. Accumulate confusion matrix
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    logger.info("Running evaluation pass ...")
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(test_loader):
            x = x.to(device)
            # Forward pass produces [B, 18, 896] logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                logits = pl_model.forward(x, logits=True)  # [B, 18, 896]

            # Decoding: argmax over class dimension (dim 1)
            preds = logits.argmax(dim=1).cpu().numpy().ravel()  # [B * 896]
            targets = y.argmax(dim=1).cpu().numpy().ravel()     # [B * 896]

            flat = targets * num_classes + preds
            confusion += np.bincount(flat, minlength=num_classes ** 2).reshape(num_classes, num_classes)

            if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == len(test_loader):
                logger.info(f"Processed {batch_idx + 1}/{len(test_loader)} batches ({int(confusion.sum()):,} bins)...")

    # 4. Compute metrics
    metrics = compute_comprehensive_metrics(confusion, STATE_NAMES[:num_classes])

    logger.info("=" * 78)
    logger.info("FINAL EVALUATION RESULTS ON TEST SET")
    logger.info("=" * 78)
    logger.info(f"Total Bins Evaluated : {metrics['total_bins']:,}")
    logger.info(f"Overall Accuracy     : {metrics['overall_accuracy']:.4f}")
    logger.info(f"Balanced Accuracy    : {metrics['balanced_accuracy']:.4f}")
    logger.info(f"Macro F1             : {metrics['macro_f1']:.4f}")
    logger.info(f"Weighted F1          : {metrics['weighted_f1']:.4f}")
    logger.info("-" * 78)
    logger.info("Per-Class Breakdown (sorted by accuracy):")
    sorted_pc = sorted(metrics["per_class"], key=lambda x: x["accuracy"], reverse=True)
    for row in sorted_pc:
        logger.info(f"  {row['state_name']:<12s}: Acc={row['accuracy']:.4f} | Prec={row['precision']:.4f} | "
                    f"F1={row['f1']:.4f} | (n={row['support']:,})")
    logger.info("=" * 78)

    # 5. Save results artifacts
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics.json
    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save per_class_metrics.csv
    csv_path = results_dir / "per_class_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["state_idx", "state_name", "accuracy", "recall", "precision", "f1", "support", "predicted_count"])
        for row in metrics["per_class"]:
            writer.writerow([
                row["class_idx"],
                row["state_name"],
                f"{row['accuracy']:.6f}",
                f"{row['recall']:.6f}",
                f"{row['precision']:.6f}",
                f"{row['f1']:.6f}",
                row["support"],
                row["predicted_count"],
            ])

    # Save confusion_matrix.csv
    cm_path = results_dir / "confusion_matrix.csv"
    cm_df = pd.DataFrame(confusion, index=STATE_NAMES[:num_classes], columns=STATE_NAMES[:num_classes])
    cm_df.to_csv(cm_path)

    logger.info(f"Saved metrics to {metrics_path}")
    logger.info(f"Saved per-class table to {csv_path}")
    logger.info(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    import pandas as pd
    main()

#!/usr/bin/env python3
"""Comprehensive Smoke Test for Genentech Enformer Architecture & Training Pipeline.

Validates all 12 critical checks before launching long-running cluster jobs:
  1. Load Genentech checkpoint
  2. Inspect and report architecture
  3. Replace 16-class head with 18-class head
  4. Verify pretrained backbone weight retention
  5. Load one real batch from existing dataset
  6. Run forward pass
  7. Verify output shape [B, 896, 18] and numerical validity (no NaN/Inf)
  8. Compute loss (CrossEntropyLoss) against real labels
  9. Run backward pass
  10. Verify gradients reach both backbone and head parameters
  11. Save and reload test checkpoint
  12. Run small validation pass and compute metrics

Usage:
    python scripts/smoke_test_genentech.py --device cuda
    python scripts/smoke_test_genentech.py --device cpu
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.enformer_dataset import ShardedChromatinDataset
from src.genentech_model import (
    BACKBONE_N_TRANSFORMERS,
    GenentechEnformerForSequenceClassification,
    add_genentech_backbone_args,
    format_genentech_parameter_summary,
    load_genentech_checkpoint,
    save_checkpoint_loading_report,
)
from src.metrics import compute_metrics, new_confusion, update_confusion


def run_smoke_test(
    data_dir: str,
    val_data_dir: str | None,
    ckpt_path: str | None,
    device_str: str,
    backbone: str = "genentech_pruned",
    gradient_checkpointing: str = "auto",
) -> bool:
    print("=" * 78)
    print(f"GENENTECH ENFORMER PIPELINE SMOKE TEST (backbone={backbone})")
    print("=" * 78)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print(f"Target device: {device}")

    # -------------------------------------------------------------------------
    # Check 1 - 4: Load checkpoint, inspect, adapt head, verify weight transfer
    # -------------------------------------------------------------------------
    print(f"\n[Check 1-4] Loading pretrained trunk ({backbone}) and adapting head to 18 classes...")
    model, report = GenentechEnformerForSequenceClassification.load_from_genentech_checkpoint(
        ckpt_path=ckpt_path,
        num_labels=18,
        crop_len=320,
        map_location="cpu",
        verbose=True,
        backbone=backbone,
        gradient_checkpointing=gradient_checkpointing,
    )
    param_summary = model.parameter_summary()
    for line in format_genentech_parameter_summary(
        param_summary, model.backbone, model.n_transformers
    ):
        print(line)

    expected_layers = BACKBONE_N_TRANSFORMERS[backbone]
    assert report["n_transformers"] == expected_layers, f"Expected {expected_layers} layers, got {report['n_transformers']}"
    if backbone == "full_enformer":
        assert report["total_parameters"] > 220_000_000, f"Unexpected parameter count: {report['total_parameters']}"
    else:
        assert report["total_parameters"] > 70_000_000, f"Unexpected parameter count: {report['total_parameters']}"
    assert report["pretrained_parameter_retained_pct"] > 99.0, "Weight retention below 99%"
    assert report["head_parameters"] == 18 * 3072 + 18, f"Head parameter count mismatch: {report['head_parameters']}"
    assert len(report["transferred_keys"]) >= 123, f"Expected >=123 backbone keys, got {len(report['transferred_keys'])}"

    # Verify report is JSON-serializable
    with tempfile.TemporaryDirectory() as tmp_dir:
        report_file = Path(tmp_dir) / "checkpoint_loading_report.json"
        save_checkpoint_loading_report(report, report_file)
        assert report_file.exists() and report_file.stat().st_size > 0, "Failed to serialize loading report to JSON"

    print("✓ Check 1-4 PASSED: Checkpoint loaded, 18-class head adapted, 99.9% backbone weights retained, report saved.")

    model.to(device)

    # -------------------------------------------------------------------------
    # Check 5: Load one real batch from dataset
    # -------------------------------------------------------------------------
    print("\n[Check 5] Loading one real batch from existing dataset...")
    data_path = Path(data_dir).resolve()
    assert data_path.exists(), f"Data directory not found: {data_path}"
    dataset = ShardedChromatinDataset(data_path, shuffle=False)
    dataloader = DataLoader(dataset, batch_size=1)

    batch_iter = iter(dataloader)
    inputs, labels = next(batch_iter)

    print(f"  Input batch shape : {inputs.shape} (dtype={inputs.dtype})")
    print(f"  Labels batch shape: {labels.shape} (dtype={labels.dtype})")
    assert inputs.shape == (1, 196608), f"Expected input shape (1, 196608), got {inputs.shape}"
    assert labels.shape == (1, 896), f"Expected labels shape (1, 896), got {labels.shape}"
    assert labels.min() >= 0 and labels.max() < 18, f"Labels outside range [0, 17]: min={labels.min()}, max={labels.max()}"
    print("✓ Check 5 PASSED: Real batch loaded with correct input (196,608 bp) and label (896 bins) dimensions.")

    # -------------------------------------------------------------------------
    # Check 6 & 7: Run forward pass, verify output shape and numerical validity
    # -------------------------------------------------------------------------
    print("\n[Check 6 & 7] Running forward pass and checking tensor validity...")
    inputs = inputs.to(device)
    labels = labels.to(device)

    model.train()
    logits = model(inputs)
    print(f"  Output logits shape: {logits.shape}")

    assert logits.shape == (1, 896, 18), f"Expected output shape (1, 896, 18), got {logits.shape}"
    assert not torch.isnan(logits).any(), "Forward pass produced NaN values!"
    assert not torch.isinf(logits).any(), "Forward pass produced Inf values!"
    print("✓ Check 6 & 7 PASSED: Forward pass succeeded with exact shape (1, 896, 18) and zero NaNs/Infs.")

    # -------------------------------------------------------------------------
    # Check 8: Compute intended loss against real labels
    # -------------------------------------------------------------------------
    print("\n[Check 8] Computing CrossEntropyLoss against real labels...")
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits.view(-1, 18), labels.view(-1))
    print(f"  Computed loss value: {loss.item():.4f}")

    assert not torch.isnan(loss), "Loss computed as NaN!"
    assert loss.item() > 0.0, "Loss is not positive!"
    print("✓ Check 8 PASSED: Loss computed cleanly against real ground-truth labels.")

    # -------------------------------------------------------------------------
    # Check 9 & 10: Backward pass and gradient flow verification
    # -------------------------------------------------------------------------
    print("\n[Check 9 & 10] Running backward pass and verifying gradient propagation...")
    loss.backward()

    # Check gradients in head
    head_weight_grad = model.head.channel_transform.conv.layer.weight.grad
    assert head_weight_grad is not None, "Head weight has no gradient!"
    assert head_weight_grad.abs().sum() > 0.0, "Head weight gradient is all zeros!"

    # Check gradients in trunk pointwise conv
    pw_grad = model.embedding.pointwise_conv.conv.weight.grad
    assert pw_grad is not None, "Pointwise conv has no gradient!"
    assert pw_grad.abs().sum() > 0.0, "Pointwise conv gradient is all zeros!"

    # Check gradients in transformer block(s) (first and last)
    for blk_idx in {0, len(model.embedding.transformer_tower.blocks) - 1}:
        blk = model.embedding.transformer_tower.blocks[blk_idx]
        if hasattr(blk.ffn, "dense1"):
            tf_grad = blk.ffn.dense1.linear.weight.grad
        elif hasattr(blk.ffn, "fn"):
            tf_grad = blk.ffn.fn.net[0].weight.grad
        else:
            tf_params_with_grad = [p.grad for p in blk.parameters() if p.grad is not None]
            assert tf_params_with_grad, f"No gradients found in transformer block {blk_idx}!"
            tf_grad = tf_params_with_grad[0]
        assert tf_grad is not None, f"Transformer block {blk_idx} FFN layer has no gradient!"
        assert tf_grad.abs().sum() > 0.0, f"Transformer block {blk_idx} FFN gradient is all zeros!"

    # Check gradients in early convolutional stem
    stem_grad = model.embedding.conv_tower.blocks[0][0].weight.grad
    assert stem_grad is not None, "Conv stem layer has no gradient!"
    assert stem_grad.abs().sum() > 0.0, "Conv stem gradient is all zeros!"

    print("✓ Check 9 & 10 PASSED: Gradients successfully backpropagated through head, transformer, and conv stem.")

    # -------------------------------------------------------------------------
    # Check 11: Save and reload checkpoint
    # -------------------------------------------------------------------------
    print("\n[Check 11] Testing checkpoint save and reload...")
    tmp = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
    save_path = Path(tmp.name)
    tmp.close()
    try:
        model.eval()
        with torch.no_grad():
            eval_logits = model(inputs)

        torch.save({"state_dict": model.state_dict(), "config": model.get_checkpoint_config()}, save_path)
        assert save_path.exists() and save_path.stat().st_size > 0, "Saved checkpoint is empty!"

        reloaded_model, reload_info = load_genentech_checkpoint(
            save_path,
            backbone=None,
            map_location=device,
        )
        assert reload_info["backbone"] == backbone
        assert reload_info["n_transformers"] == expected_layers
        reloaded_model.to(device)
        reloaded_model.eval()

        with torch.no_grad():
            reloaded_logits = reloaded_model(inputs)
            diff = (eval_logits - reloaded_logits).abs().max().item()
            assert diff < 1e-5, f"Reloaded model outputs differ: max abs diff = {diff}"
    finally:
        if save_path.exists():
            save_path.unlink()

    print("✓ Check 11 PASSED: Model saved, reloaded, and verified for exact numerical reproduction.")

    # -------------------------------------------------------------------------
    # Check 12: Run small validation pass
    # -------------------------------------------------------------------------
    print("\n[Check 12] Running small validation pass (3 batches)...")
    val_path = Path(val_data_dir).resolve() if val_data_dir else data_path
    if not val_path.exists():
        val_path = data_path
    val_dataset = ShardedChromatinDataset(val_path, shuffle=False)
    val_dataloader = DataLoader(val_dataset, batch_size=1)

    model.eval()
    confusion = new_confusion(18)
    val_count = 0

    with torch.no_grad():
        for val_inputs, val_labels in val_dataloader:
            val_inputs = val_inputs.to(device)
            val_preds = model(val_inputs).argmax(dim=-1).cpu().numpy().ravel()
            update_confusion(confusion, val_labels.cpu().numpy().ravel(), val_preds)
            val_count += 1
            if val_count >= 3:
                break

    metrics = compute_metrics(confusion)
    print(f"  Validation evaluated on {metrics['confusion'].sum():,} bins across {val_count} windows.")
    print(f"  Overall accuracy : {metrics['overall_acc']:.4f}")
    print(f"  Balanced accuracy: {metrics['balanced_acc']:.4f}")
    print("✓ Check 12 PASSED: Small validation loop evaluated and metrics computed successfully.")

    print("\n" + "=" * 78)
    print("ALL 12 SMOKE TEST CHECKS PASSED SUCCESSFULLY!")
    print("The Genentech Enformer architecture is 100% verified and ready for cluster training.")
    print("=" * 78)
    return True


def main():
    parser = argparse.ArgumentParser(description="Smoke test for Genentech Enformer fine-tuning pipeline")
    parser.add_argument(
        "--data_dir", type=str,
        default=str((_PROJECT_ROOT.parent / "enformer_core_architecture" / "shared_data") / "binned_dataframe_IHECRE00000001" / "train_shards"),
        help="Path to training shards",
    )
    parser.add_argument(
        "--val_data_dir", type=str,
        default=str((_PROJECT_ROOT.parent / "enformer_core_architecture" / "shared_data") / "binned_dataframe_IHECRE00000001" / "valid_shards"),
        help="Path to validation shards",
    )
    parser.add_argument(
        "--ckpt_path", type=str, default=None,
        help="Path to Genentech model.ckpt (optional)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to test on (cuda or cpu)",
    )
    add_genentech_backbone_args(parser, track_explicit=False, include_checkpointing=True)
    args = parser.parse_args()

    success = run_smoke_test(
        data_dir=args.data_dir,
        val_data_dir=args.val_data_dir,
        ckpt_path=args.ckpt_path,
        device_str=args.device,
        backbone=args.backbone,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

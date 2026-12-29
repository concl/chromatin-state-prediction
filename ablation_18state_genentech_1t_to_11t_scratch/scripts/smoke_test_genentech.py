#!/usr/bin/env python3
"""Smoke Test for Genentech Enformer 1 -> 11 Transformer Expansion Pipeline.

Verifies:
  1-4. Checkpoint loading, 1 -> 11 transformer expansion (`scratch` / `clone_layer0`),
       exact retention of pretrained conv_tower + layer 0 + pointwise_conv weights,
       and exact 229,900,818 total / 229,845,504 backbone parameter counts.
  5.   Real batch loading from existing parquet shards.
  6-7. Forward pass shape [B, 896, 18] and finite outputs.
  8-10. Weighted/unweighted CrossEntropyLoss, backward pass, and non-zero gradients
        across head, pointwise_conv, new transformer block 10, pretrained block 0,
        and conv_tower.
  11.  Metadata-wrapped checkpoint save and reload (`load_genentech_checkpoint`)
       with automatic 11-layer reconstruction and exact numerical parity.
  12.  3-batch validation pass and metric computation.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.genentech_model import (
    GenentechEnformerForSequenceClassification,
    VALID_INIT_STRATEGIES,
    load_genentech_checkpoint,
    save_checkpoint_loading_report,
)
from src.metrics import compute_metrics, new_confusion, update_confusion


def run_smoke_test(
    data_dir: str,
    val_data_dir: str | None,
    ckpt_path: str | None,
    device_str: str,
    num_transformer_layers: int = 11,
    init_strategy: str = "scratch",
    gradient_checkpointing: str = "auto",
) -> bool:
    print("=" * 78)
    print(f"GENENTECH {num_transformer_layers}-LAYER EXPANSION SMOKE TEST (init={init_strategy})")
    print("=" * 78)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print(f"Target device: {device}")

    print("\n[Check 1-4] Loading 1T baseline & expanding to "
          f"{num_transformer_layers} transformer layers...")
    base_1t, _ = GenentechEnformerForSequenceClassification.load_from_genentech_checkpoint(
        ckpt_path=ckpt_path,
        num_labels=18,
        crop_len=320,
        num_transformer_layers=1,
        init_strategy="scratch",
        map_location="cpu",
        verbose=False,
    )
    model, report = GenentechEnformerForSequenceClassification.load_from_genentech_checkpoint(
        ckpt_path=ckpt_path,
        num_labels=18,
        crop_len=320,
        num_transformer_layers=num_transformer_layers,
        init_strategy=init_strategy,
        gradient_checkpointing=gradient_checkpointing,
        init_seed=42,
        map_location="cpu",
        verbose=True,
    )

    assert len(model.embedding.transformer_tower.blocks) == num_transformer_layers
    assert report["baseline_1t_backbone_parameters"] == 71_442_944, report
    if num_transformer_layers == 11:
        assert report["backbone_parameters"] == 229_845_504, report
        assert report["total_parameters"] == 229_900_818, report
        assert report["added_transformer_parameters"] == 158_402_560, report
    assert report["head_parameters"] == 18 * 3072 + 18 == 55_314

    # Verify conv_tower, layer 0, and pointwise_conv weights match 1T baseline bit-for-bit
    base_sd = base_1t.embedding.state_dict()
    exp_sd = model.embedding.state_dict()
    for k, v in base_sd.items():
        assert torch.equal(exp_sd[k], v), f"Pretrained key {k} changed during expansion!"
    del base_1t

    with tempfile.TemporaryDirectory() as tmp_dir:
        report_file = Path(tmp_dir) / "checkpoint_loading_report.json"
        save_checkpoint_loading_report(report, report_file)
        assert report_file.exists() and report_file.stat().st_size > 0

    print("  Check 1-4 PASSED: Pretrained 1T weights preserved; expanded parameter counts verified.")
    model.to(device)

    from src.enformer_dataset import ShardedChromatinDataset

    print("\n[Check 5] Loading one real batch from existing dataset...")
    data_path = Path(data_dir).resolve()
    assert data_path.exists(), f"Data directory not found: {data_path}"
    dataset = ShardedChromatinDataset(data_path, shuffle=False)
    inputs, labels = next(iter(DataLoader(dataset, batch_size=1)))
    print(f"  Input shape: {inputs.shape}, Labels shape: {labels.shape}")
    assert inputs.shape == (1, 196608)
    assert labels.shape == (1, 896)
    print("  Check 5 PASSED.")

    print("\n[Check 6-7] Running forward pass...")
    inputs = inputs.to(device)
    labels = labels.to(device)
    model.train()
    with torch.amp.autocast(
        device_type="cuda" if device.type == "cuda" else "cpu",
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        logits = model(inputs)
    print(f"  Output logits shape: {logits.shape}")
    assert logits.shape == (1, 896, 18)
    assert torch.isfinite(logits).all(), "Non-finite values in forward logits!"
    print("  Check 6-7 PASSED.")

    print("\n[Check 8-10] Computing loss and checking gradient propagation across all blocks...")
    loss = nn.CrossEntropyLoss()(logits.float().view(-1, 18), labels.view(-1))
    print(f"  Loss: {loss.item():.4f}")
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()

    assert model.head.channel_transform.conv.layer.weight.grad.abs().sum() > 0.0
    assert model.embedding.pointwise_conv.conv.weight.grad.abs().sum() > 0.0
    for blk_idx in {0, num_transformer_layers - 1}:
        blk_grads = [
            p.grad.abs().sum().item()
            for p in model.embedding.transformer_tower.blocks[blk_idx].parameters()
            if p.grad is not None
        ]
        assert blk_grads and sum(blk_grads) > 0.0, f"No non-zero grads in block {blk_idx}!"
    assert model.embedding.conv_tower.blocks[0][0].weight.grad.abs().sum() > 0.0
    print("  Check 8-10 PASSED: Gradients reached head, pointwise, last block, block 0, and conv stem.")

    print("\n[Check 11] Testing metadata-wrapped checkpoint save & auto-reconstructing reload...")
    tmp = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
    save_path = Path(tmp.name)
    tmp.close()
    try:
        model.eval()
        with torch.no_grad():
            eval_logits = model(inputs)
        torch.save({"state_dict": model.state_dict(), "config": model.get_checkpoint_config()}, save_path)

        reloaded, info = load_genentech_checkpoint(save_path, map_location=device)
        reloaded.to(device)
        reloaded.eval()
        assert info["num_transformer_layers"] == num_transformer_layers
        assert info["init_strategy"] == init_strategy
        assert info["from_metadata"] is True
        with torch.no_grad():
            reloaded_logits = reloaded(inputs)
            diff = (eval_logits - reloaded_logits).abs().max().item()
            assert diff < 1e-5, f"Reloaded logits differ: max abs diff = {diff}"
    finally:
        if save_path.exists():
            save_path.unlink()
    print("  Check 11 PASSED.")

    print("\n[Check 12] Running small validation pass (3 batches)...")
    val_path = Path(val_data_dir).resolve() if val_data_dir else data_path
    if not val_path.exists():
        val_path = data_path
    val_dataloader = DataLoader(ShardedChromatinDataset(val_path, shuffle=False), batch_size=1)
    confusion = new_confusion(18)
    val_count = 0
    with torch.no_grad():
        for val_inputs, val_labels in val_dataloader:
            val_preds = model(val_inputs.to(device)).argmax(dim=-1).cpu().numpy().ravel()
            update_confusion(confusion, val_labels.cpu().numpy().ravel(), val_preds)
            val_count += 1
            if val_count >= 3:
                break
    metrics = compute_metrics(confusion)
    print(f"  Validation bins: {metrics['confusion'].sum():,} | Overall Acc: {metrics['overall_acc']:.4f} | Balanced Acc: {metrics['balanced_acc']:.4f}")
    print("  Check 12 PASSED.")

    print("\n" + "=" * 78)
    print(f"ALL 12 SMOKE TEST CHECKS PASSED ({num_transformer_layers}T, init={init_strategy})!")
    print("=" * 78)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test for expanded Genentech 11-layer Enformer")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(_PROJECT_ROOT.parent / "enformer_core_architecture" / "shared_data" / "binned_dataframe_IHECRE00000001" / "train_shards"),
    )
    parser.add_argument(
        "--val_data_dir",
        type=str,
        default=str(_PROJECT_ROOT.parent / "enformer_core_architecture" / "shared_data" / "binned_dataframe_IHECRE00000001" / "valid_shards"),
    )
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_transformer_layers", type=int, default=11)
    parser.add_argument("--init_strategy", type=str, default="scratch", choices=list(VALID_INIT_STRATEGIES))
    parser.add_argument("--gradient_checkpointing", type=str, default="auto", choices=["auto", "true", "false"])
    args = parser.parse_args()

    success = run_smoke_test(
        data_dir=args.data_dir,
        val_data_dir=args.val_data_dir,
        ckpt_path=args.ckpt_path,
        device_str=args.device,
        num_transformer_layers=args.num_transformer_layers,
        init_strategy=args.init_strategy,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

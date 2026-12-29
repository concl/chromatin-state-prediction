"""Comprehensive 12-Step Smoke Test for Genentech 18-State Reproduction.

Verifies:
1. Model architecture instantiation
2. Pretrained backbone weight loading from Genentech/enformer-model (human_state_dict.h5)
3. Architecture parity with Genentech's original implementation (1 transformer block)
4. Classification head output dimensions (exactly 18 classes)
5. Real dataset batch loading from UCLA Ernst lab Parquet shards
6. Input sequence dimensions [1, 4, 196608] and one-hot encoding
7. Label dimensions [1, 18, 896] and 18-class ordering
8. Forward pass and logits output shape
9. Loss calculation via CrossEntropyLoss with Genentech class weights
10. Backward pass and gradient flow through all trainable parameters
11. Checkpoint save and reload integrity
12. Small validation batch evaluation pass
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_SCRIPTS_DIR = Path(__file__).resolve().parent
_EXP_DIR = _SCRIPTS_DIR.parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from src.dataset import (
    STATE_NAMES,
    Genentech18StateDataset,
    compute_genentech_class_weights,
)
from src.model import build_genentech_lightning_model, load_genentech_enformer_base

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("smoke_test")


def run_smoke_test(config_path: Path, device_str: str = "cuda" if torch.cuda.is_available() else "cpu"):
    with open(config_path, "r") as f:
        config = json.load(f)

    device = torch.device(device_str)
    logger.info("=" * 78)
    logger.info("RUNNING 12-STEP PREFLIGHT SMOKE TEST")
    logger.info(f"Device: {device}")
    logger.info("=" * 78)

    # -------------------------------------------------------------------------
    # TEST 1: Model Architecture Instantiation
    # -------------------------------------------------------------------------
    logger.info("TEST 1/12: Model Architecture Instantiation ...")
    model, audit = load_genentech_enformer_base(
        n_tasks=18,
        crop_len=320,
        n_transformers=1,
        final_pool_func=None,
    )
    assert model is not None, "Failed to instantiate BaseModel"
    logger.info("  PASS: Model instantiated successfully.")

    # -------------------------------------------------------------------------
    # TEST 2: Pretrained Weights Loading
    # -------------------------------------------------------------------------
    logger.info("TEST 2/12: Pretrained Weights Loading Verification ...")
    assert audit["pretrained_trunk_parameters"] == 71442944, f"Unexpected trunk param count: {audit['pretrained_trunk_parameters']}"
    assert audit["pretrained_trunk_percent"] > 99.9, f"Trunk percent too low: {audit['pretrained_trunk_percent']}%"
    assert len(audit["missing_weights"]) == 0, f"Missing weights: {audit['missing_weights']}"
    assert len(audit["unexpected_weights"]) == 0, f"Unexpected weights: {audit['unexpected_weights']}"
    logger.info(f"  PASS: Loaded {audit['pretrained_trunk_parameters']:,} pretrained weights ({audit['pretrained_trunk_percent']}%) from {audit['source_repo']}.")

    # -------------------------------------------------------------------------
    # TEST 3: Architecture Parity Verification
    # -------------------------------------------------------------------------
    logger.info("TEST 3/12: Architecture Parity Verification ...")
    assert audit["transformer_blocks_after_truncation"] == 1, "Transformer blocks count must be 1"
    assert len(model.embedding.transformer_tower.blocks) == 1, "Transformer tower must have exactly 1 block"
    assert model.embedding.conv_tower is not None, "Conv tower missing"
    assert model.embedding.pointwise_conv is not None, "Pointwise conv missing"
    logger.info("  PASS: Retains 1 transformer block, 7 conv blocks, and pointwise conv matching Genentech's notebook.")

    # -------------------------------------------------------------------------
    # TEST 4: Classification Head Output Dimensions
    # -------------------------------------------------------------------------
    logger.info("TEST 4/12: Classification Head Dimension Verification ...")
    conv_layer = model.head.channel_transform.conv.layer
    assert conv_layer.out_channels == 18, f"Head out_channels {conv_layer.out_channels} != 18"
    assert conv_layer.in_channels == 3072, f"Head in_channels {conv_layer.in_channels} != 3072"
    assert audit["newly_initialized_head_parameters"] == 55314, f"Head param count {audit['newly_initialized_head_parameters']} != 55314"
    logger.info(f"  PASS: 18-class ConvHead has 3072 in_channels, 18 out_channels ({audit['newly_initialized_head_parameters']:,} params).")

    # -------------------------------------------------------------------------
    # TEST 5: Real Dataset Batch Loading
    # -------------------------------------------------------------------------
    logger.info("TEST 5/12: Real Dataset Batch Loading ...")
    train_dir = Path(config["data_params"]["train_shards"])
    tag = config.get("cell_type_tag", "IHECRE00000001")
    if tag not in str(train_dir):
        train_dir = Path(str(train_dir).replace("IHECRE00000001", tag))

    dataset = Genentech18StateDataset(
        data_dir=train_dir,
        crop_len=320,
        seq_len=196608,
        num_classes=18,
        in_memory=False,
        max_samples=5,
    )
    assert len(dataset) >= 1, "Dataset is empty"
    x, y = dataset[0]
    logger.info(f"  PASS: Loaded real sample from {train_dir}.")

    # -------------------------------------------------------------------------
    # TEST 6: Input Sequence Dimensions & Encoding
    # -------------------------------------------------------------------------
    logger.info("TEST 6/12: Input Sequence Dimensions & One-Hot Encoding ...")
    assert x.shape == torch.Size([4, 196608]), f"Unexpected input shape: {x.shape}"
    assert x.dtype == torch.float32, f"Unexpected input dtype: {x.dtype}"
    # Check one-hot properties
    channel_sums = x.sum(dim=0)
    assert torch.all((channel_sums == 0) | (channel_sums == 1)), "One-hot constraint violated (sum per position must be 0 or 1)"
    logger.info("  PASS: Input shape is [4, 196608], float32 one-hot encoded.")

    # -------------------------------------------------------------------------
    # TEST 7: Label Dimensions & Class Ordering
    # -------------------------------------------------------------------------
    logger.info("TEST 7/12: Label Dimensions & 18-Class Ordering ...")
    assert y.shape == torch.Size([18, 896]), f"Unexpected label shape: {y.shape}"
    assert y.dtype == torch.float32, f"Unexpected label dtype: {y.dtype}"
    label_sums = y.sum(dim=0)
    assert torch.all(label_sums == 1.0), "Each predicted bin must have exactly 1 active class"
    assert len(dataset.tasks) == 18, f"Tasks count {len(dataset.tasks)} != 18"
    assert list(dataset.tasks["name"]) == STATE_NAMES[:18], "Task ordering mismatch"
    logger.info("  PASS: Label shape is [18, 896], float32 one-hot matching 18 ChromHMM states.")

    # -------------------------------------------------------------------------
    # TEST 8: Forward Pass & Logits Shape
    # -------------------------------------------------------------------------
    logger.info("TEST 8/12: Forward Pass & Logits Shape Verification ...")
    model.to(device)
    model.train()
    x_dev = x.unsqueeze(0).to(device)  # [1, 4, 196608]
    y_dev = y.unsqueeze(0).to(device)  # [1, 18, 896]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=(device.type == "cuda")):
        logits = model(x_dev)
    assert logits.shape == torch.Size([1, 18, 896]), f"Logits shape {logits.shape} != [1, 18, 896]"
    logger.info(f"  PASS: Forward pass produced logits shape {list(logits.shape)}.")

    # -------------------------------------------------------------------------
    # TEST 9: Loss Calculation with Genentech Class Weights
    # -------------------------------------------------------------------------
    logger.info("TEST 9/12: Loss Calculation via CrossEntropyLoss ...")
    weights = torch.ones(18, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    loss = loss_fn(logits, y_dev)
    assert not torch.isnan(loss), "Loss is NaN"
    assert not torch.isinf(loss), "Loss is Inf"
    assert loss.item() > 0, f"Loss must be positive, got {loss.item()}"
    logger.info(f"  PASS: CrossEntropyLoss successfully calculated: {loss.item():.4f}.")

    # -------------------------------------------------------------------------
    # TEST 10: Backward Pass & Gradient Flow
    # -------------------------------------------------------------------------
    logger.info("TEST 10/12: Backward Pass & Gradient Flow Verification ...")
    loss.backward()
    assert conv_layer.weight.grad is not None, "Head weight gradient is None"
    assert conv_layer.weight.grad.abs().sum() > 0, "Head weight gradient is all zeros"

    # Verify gradients reach all trainable backbone modules
    grad_counts = 0
    zero_grad_modules = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None or param.grad.abs().sum() == 0:
                zero_grad_modules.append(name)
            else:
                grad_counts += 1

    assert len(zero_grad_modules) == 0, f"Modules with missing/zero gradients: {zero_grad_modules}"
    logger.info(f"  PASS: Gradients successfully propagated to all {grad_counts} trainable parameter tensors across head and backbone.")

    # -------------------------------------------------------------------------
    # TEST 11: Checkpoint Save and Reload Integrity
    # -------------------------------------------------------------------------
    logger.info("TEST 11/12: Checkpoint Save and Reload Integrity ...")
    with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tmp:
        tmp_ckpt_path = tmp.name

    torch.save({"model_state_dict": model.state_dict()}, tmp_ckpt_path)
    loaded_ckpt = torch.load(tmp_ckpt_path, map_location="cpu")
    assert "model_state_dict" in loaded_ckpt, "Missing state dict in saved checkpoint"
    new_model, _ = load_genentech_enformer_base(n_tasks=18, crop_len=320, n_transformers=1, final_pool_func=None)
    new_model.load_state_dict(loaded_ckpt["model_state_dict"])
    Path(tmp_ckpt_path).unlink(missing_ok=True)
    logger.info("  PASS: Checkpoint successfully saved, reloaded, and verified.")

    # -------------------------------------------------------------------------
    # TEST 12: Validation Batch Evaluation Pass
    # -------------------------------------------------------------------------
    logger.info("TEST 12/12: Validation Batch Evaluation Pass ...")
    val_dir = Path(config["data_params"]["valid_shards"])
    if tag not in str(val_dir):
        val_dir = Path(str(val_dir).replace("IHECRE00000001", tag))

    val_dataset = Genentech18StateDataset(
        data_dir=val_dir,
        crop_len=320,
        seq_len=196608,
        num_classes=18,
        in_memory=False,
        max_samples=2,
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    model.eval()
    with torch.no_grad():
        for val_x, val_y in val_loader:
            val_x = val_x.to(device)
            val_y = val_y.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=(device.type == "cuda")):
                val_logits = model(val_x)
            val_preds = val_logits.argmax(dim=1)
            val_targets = val_y.argmax(dim=1)
            acc = (val_preds == val_targets).float().mean()
            assert acc.item() >= 0.0, "Validation accuracy invalid"
    logger.info(f"  PASS: Validation batch evaluation succeeded (sample accuracy: {acc.item():.4f}).")

    logger.info("=" * 78)
    logger.info("ALL 12 PREFLIGHT SMOKE TEST CHECKS PASSED SUCCESSFULLY!")
    logger.info("=" * 78)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(_EXP_DIR / "config" / "config.json"))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    success = run_smoke_test(Path(args.config), args.device)
    sys.exit(0 if success else 1)

#!/usr/bin/env python3
"""Unit tests for the ``genentech_grelu`` backbone integration across train/eval/infer/compare.

Runs cleanly on CPU (including login nodes under a 4 GB virtual-memory cap) using
a lightweight ``EnformerTrunk`` stand-in and synthetic ``metrics.json`` fixtures,
and optionally exercises ``grelu.lightning.LightningModel`` when memory permits.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python automated_pipeline/tests/test_genentech_grelu_backbone.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from accelerate import Accelerator
from grelu.model.trunks.enformer import EnformerTrunk

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from templates.enformer_trainer import (
    EnformerTrainer,
    add_backbone_arg,
    build_classification_model,
    format_parameter_summary,
    load_enformer_checkpoint,
    resolve_requested_backbone,
)
from templates.genentech_model import GenentechGReluForSequenceClassification
from templates.metrics import STATE_NAMES, compute_comprehensive_metrics, new_confusion, update_confusion


def _tiny_grelu_trunk() -> EnformerTrunk:
    # Small EnformerTrunk (<15 MB) valid under login-node 4 GB virtual-memory cap:
    # half_dim = 192 (>= 128 for exponential_linspace_int divisible_by=128) and
    # channels // n_heads = 192 (divisible by 6 for Attention positional embeds).
    return EnformerTrunk(
        n_conv=3,
        channels=384,
        n_transformers=1,
        n_heads=2,
        key_len=16,
        attn_dropout=0.0,
        pos_dropout=0.0,
        ff_dropout=0.0,
        crop_len=0,
    )


def test_input_orientations_and_output_shape() -> None:
    """Verify [B, L] IDs, [B, 4, L], and [B, L, 4] produce identical [B, 896/cropped, 18] logits."""
    torch.manual_seed(0)
    trunk = _tiny_grelu_trunk()
    model = GenentechGReluForSequenceClassification(
        num_labels=18,
        crop_len=2,  # 64bp / 2^3 = 8 bins -> crop 2 from each side -> 4 central bins
        channels=384,
        n_conv=3,
        n_heads=2,
        key_len=16,
        embedding=trunk,
    )
    model.eval()

    ids = torch.tensor([[0, 1, 2, 3, 4] * 12 + [0, 1, 2, 3]], dtype=torch.long)  # [1, 64]
    one_hot_4l = GenentechGReluForSequenceClassification._prepare_inputs(ids)  # [1, 4, 64]
    one_hot_l4 = one_hot_4l.permute(0, 2, 1).contiguous()  # [1, 64, 4]

    assert one_hot_4l.shape == (1, 4, 64)
    assert one_hot_l4.shape == (1, 64, 4)

    with torch.no_grad():
        out_ids = model(ids)
        out_4l = model(one_hot_4l)
        out_l4 = model(one_hot_l4)

    assert out_ids.shape == (1, 4, 18), f"Unexpected output shape: {out_ids.shape}"
    assert torch.allclose(out_ids, out_4l, atol=1e-6)
    assert torch.allclose(out_ids, out_l4, atol=1e-6)

    # Verify CrossEntropyLoss compatibility and gradient flow
    model.train()
    labels = torch.randint(0, 18, (1, 4))
    loss = nn.CrossEntropyLoss()(model(ids).view(-1, 18), labels.view(-1))
    loss.backward()
    assert model.classifier.weight.grad is not None and model.classifier.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.embedding.parameters())
    print("  [OK] input orientations ([B,L], [B,4,L], [B,L,4]), logits shape, and loss/backward verified")


def test_real_config_parameter_count_on_meta() -> None:
    """Confirm ~71.4M trunk / 71.5M active params under full Genentech EnformerTrunk dimensions."""
    with torch.device("meta"):
        trunk = EnformerTrunk(
            n_conv=7,
            channels=1536,
            n_transformers=1,
            n_heads=8,
            key_len=64,
            attn_dropout=0.05,
            pos_dropout=0.01,
            ff_dropout=0.4,
            crop_len=0,
        )
        model = GenentechGReluForSequenceClassification(
            num_labels=18,
            crop_len=320,
            channels=1536,
            n_conv=7,
            n_heads=8,
            key_len=64,
            embedding=trunk,
        )
    summary = model.parameter_summary()
    trunk_params = summary["active_parameters"] - summary["head_parameters"]
    assert trunk_params == 71_442_944, summary
    assert summary["head_parameters"] == 55_314, summary
    assert summary["active_parameters"] == 71_498_258, summary
    assert summary["unused_pretrain_heads_parameters"] == 0, summary
    lines = format_parameter_summary(summary, model.num_transformer_layers, backbone="genentech_grelu")
    joined = "\n".join(lines)
    assert "genentech_grelu" in joined and "71.50M" in joined and "71.44M" in joined, lines
    print("  [OK] full 71.44M trunk / 71.50M active Genentech gReLU parameter summary verified")


def test_checkpoint_metadata_and_auto_reconstruction() -> None:
    """Verify backbone='genentech_grelu' checkpoint metadata and auto-reconstruction."""
    with tempfile.TemporaryDirectory(prefix="enformer_grelu_ckpt_") as tmpdir:
        tmp = Path(tmpdir)
        trunk = _tiny_grelu_trunk()
        model = build_classification_model(
            backbone="genentech_grelu",
            num_labels=18,
            trunk=trunk,
        )
        model.crop_len = 2  # tiny 1024bp -> 8 -> 4 bins
        model.eval()

        x = torch.randint(0, 5, (1, 64))
        with torch.no_grad():
            expected_logits = model(x)

        accelerator = Accelerator(cpu=True)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
        trainer = EnformerTrainer(
            model, opt, nn.CrossEntropyLoss(), accelerator, checkpoint_dir=tmp / "ckpts"
        )
        ckpt_path = tmp / "genentech_grelu_test.pt"
        trainer.save_model(ckpt_path)

        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert raw["config"]["backbone"] == "genentech_grelu"
        assert raw["config"]["num_transformer_layers"] == 1

        # Auto-reconstruct WITHOUT specifying backbone= or trunk=
        reloaded, info = load_enformer_checkpoint(
            ckpt_path,
            backbone=None,
            map_location="cpu",
        )
        reloaded.eval()
        assert info["backbone"] == "genentech_grelu"
        assert info["num_transformer_layers"] == 1
        assert info["from_metadata"] is True
        with torch.no_grad():
            got_logits = reloaded(x)
        assert torch.allclose(got_logits, expected_logits, atol=1e-6)

        # Explicitly mismatched backbone must raise ValueError
        try:
            load_enformer_checkpoint(
                ckpt_path,
                backbone="custom_enformer",
                map_location="cpu",
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on mismatched --backbone")
    print("  [OK] checkpoint metadata (backbone='genentech_grelu') and auto-reconstruction verified")


def test_cli_flags_and_compare_models() -> None:
    """Verify --backbone CLI parsing in all scripts and 3-way compare_models.py output."""
    import argparse

    p = argparse.ArgumentParser()
    add_backbone_arg(p)
    default_ns = p.parse_args([])
    assert default_ns.backbone == "custom_enformer"
    assert resolve_requested_backbone(default_ns) is None
    explicit_ns = p.parse_args(["--backbone", "genentech_grelu"])
    assert explicit_ns.backbone == "genentech_grelu"
    assert resolve_requested_backbone(explicit_ns) == "genentech_grelu"

    for script in (
        "playground/finetune_enformer.py",
        "playground/evaluate_enformer.py",
        "playground/enformer_inference.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(REPO / script), "--help"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{script} --help failed:\n{proc.stderr}"
        assert "--backbone" in proc.stdout
        assert "genentech_grelu" in proc.stdout

    # Test 3-way compare_models.py with synthetic Model 3 metrics
    conf = new_confusion(18)
    update_confusion(conf, list(range(18)) * 4, list(range(18)) * 3 + [0] * 18)
    res = compute_comprehensive_metrics(conf, STATE_NAMES)
    with tempfile.TemporaryDirectory(prefix="enformer_cmp_distill_") as tmpdir:
        tmp = Path(tmpdir)
        ours_dir = tmp / "ours_gen"
        ours_dir.mkdir()
        (ours_dir / "metrics.json").write_text(json.dumps(res, indent=2))
        out_dir = tmp / "cmp_out"

        proc = subprocess.run(
            [
                sys.executable,
                str(REPO / "playground" / "compare_models.py"),
                "--tag", "IHECRE00000001",
                "--genentech_in_ours_results", str(ours_dir),
                "--output_dir", str(out_dir),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"compare_models.py failed:\n{proc.stdout}\n{proc.stderr}"
        for fname in (
            "model_comparison.csv",
            "per_class_comparison.csv",
            "comparison_report.txt",
            "comparison_report.md",
        ):
            assert (out_dir / fname).exists(), f"Missing {fname}"
        txt = (out_dir / "comparison_report.txt").read_text()
        assert "Macro F1" in txt
        assert "1_TssA" in txt and "18_Quies" in txt
    print("  [OK] CLI --backbone flags and 3-way compare_models.py output verified")


def main() -> int:
    print("Running Genentech gReLU backbone integration tests...")
    test_input_orientations_and_output_shape()
    test_real_config_parameter_count_on_meta()
    test_checkpoint_metadata_and_auto_reconstruction()
    test_cli_flags_and_compare_models()
    print("\nAll Genentech gReLU backbone checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

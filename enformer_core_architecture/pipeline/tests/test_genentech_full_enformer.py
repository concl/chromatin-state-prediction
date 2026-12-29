#!/usr/bin/env python3
"""Unit tests for ``--backbone full_enformer`` in Genentech's gReLU pipeline and 2x2 matrix comparison.

Runs cleanly on CPU (including login nodes under a 4 GB virtual-memory cap with
OMP_NUM_THREADS=1) using ``meta``-device checks for full 251.3M-class counts
and lightweight 11-layer ``EnformerTrunk`` models for forward/backward/checkpoint tests.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python pipeline/tests/test_genentech_full_enformer.py
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from architecture.enformer_trainer import EnformerTrainer
from architecture.genentech_model import (
    GenentechEnformerForSequenceClassification,
    add_genentech_backbone_args,
    format_genentech_parameter_summary,
    infer_genentech_transformer_layers_from_state_dict,
    load_genentech_checkpoint,
    resolve_explicit_backbone,
)
from architecture.metrics import STATE_NAMES, compute_comprehensive_metrics, new_confusion, update_confusion


def _tiny_genentech_11t(*, gradient_checkpointing: str = "false") -> GenentechEnformerForSequenceClassification:
    return GenentechEnformerForSequenceClassification(
        num_labels=18,
        crop_len=2,  # n_conv=3 (8x downsample): 64 bp -> 8 bins -> crop 2/flank -> 4 bins
        n_transformers=11,
        n_conv=3,
        channels=384,
        n_heads=8,
        key_len=16,
        attn_dropout=0.0,
        pos_dropout=0.0,
        ff_dropout=0.0,
        backbone="full_enformer",
        gradient_checkpointing=gradient_checkpointing,
    )


def test_real_config_parameter_counts_on_meta() -> None:
    """Verify exact 1T (71.5M) vs 11T (229.9M active / 251.3M-class) counts on meta device."""
    with torch.device("meta"):
        m1 = GenentechEnformerForSequenceClassification(
            num_labels=18, crop_len=320, backbone="genentech_pruned"
        )
        m11 = GenentechEnformerForSequenceClassification(
            num_labels=18, crop_len=320, backbone="full_enformer"
        )

    p1 = m1.parameter_summary()
    p11 = m11.parameter_summary()

    assert m1.n_transformers == 1
    assert p1["backbone_parameters"] == 71_442_944, p1
    assert p1["head_parameters"] == 55_314, p1
    assert p1["total_parameters"] == 71_498_258, p1

    assert m11.n_transformers == 11
    assert p11["backbone_parameters"] == 229_845_504, p11
    assert p11["transformer_parameters"] == 174_242_816, p11
    assert p11["head_parameters"] == 55_314, p11
    assert p11["active_parameters"] == 229_900_818, p11
    assert p11["total_parameters"] == 229_900_818, p11

    lines = format_genentech_parameter_summary(p11, m11.backbone, m11.n_transformers)
    joined = "\n".join(lines)
    assert "full_enformer" in joined and "229.90M" in joined and "251.3M" in joined, lines
    del m1, m11
    gc.collect()
    print("  [OK] real meta-device 1T (71.50M) vs 11T (229.90M active) parameter counts verified")


def test_forward_backward_checkpointing_parity() -> None:
    """Verify [B, 4, 18] logits, gradients across all 11 blocks, and checkpointing parity."""
    torch.manual_seed(7)
    model = _tiny_genentech_11t(gradient_checkpointing="false")
    model.train()

    x = torch.randint(0, 5, (2, 64))
    y = torch.randint(0, 18, (2, 4))
    criterion = nn.CrossEntropyLoss()

    out_a = model(x)
    assert out_a.shape == (2, 4, 18), f"Unexpected output shape: {out_a.shape}"
    loss_a = criterion(out_a.reshape(-1, 18), y.reshape(-1))
    loss_a.backward()

    # Capture reference output & representative gradients, then re-run on same model with checkpointing=True
    ref_out = out_a.detach().clone()
    ref_grads = {
        "head": model.head.channel_transform.conv.layer.weight.grad.detach().clone(),
        "pointwise": model.embedding.pointwise_conv.conv.weight.grad.detach().clone(),
        "stem": model.embedding.conv_tower.blocks[0][0].weight.grad.detach().clone(),
        "block0": model.embedding.transformer_tower.blocks[0].ffn.dense1.linear.weight.grad.detach().clone(),
        "block10": model.embedding.transformer_tower.blocks[10].ffn.dense1.linear.weight.grad.detach().clone(),
    }

    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing = "true"
    out_b = model(x)
    assert torch.allclose(ref_out, out_b.detach(), atol=1e-6)
    loss_b = criterion(out_b.reshape(-1, 18), y.reshape(-1))
    loss_b.backward()

    got_grads = {
        "head": model.head.channel_transform.conv.layer.weight.grad,
        "pointwise": model.embedding.pointwise_conv.conv.weight.grad,
        "stem": model.embedding.conv_tower.blocks[0][0].weight.grad,
        "block0": model.embedding.transformer_tower.blocks[0].ffn.dense1.linear.weight.grad,
        "block10": model.embedding.transformer_tower.blocks[10].ffn.dense1.linear.weight.grad,
    }
    for name, ref_g in ref_grads.items():
        got_g = got_grads[name]
        assert got_g is not None and got_g.abs().sum() > 0, f"Zero/missing grad on {name}"
        assert torch.allclose(ref_g, got_g, atol=1e-5), f"Grad mismatch on {name}"

    del model, out_a, out_b, ref_grads, got_grads
    gc.collect()
    print("  [OK] 11-layer gReLU forward/backward and gradient checkpointing parity verified")


def test_pretrained_transfer_and_checkpoint_roundtrip() -> None:
    """Verify full_enformer weight loading and metadata-driven checkpoint reconstruction."""
    with tempfile.TemporaryDirectory(prefix="genentech_full_ckpt_") as tmpdir:
        tmp = Path(tmpdir)
        src_model = _tiny_genentech_11t()

        # Simulate a Genentech/enformer-model human_state_dict.h5 payload ('embedding.*' + discarded 'head.*')
        emb_hashes = {
            k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
            for k, v in src_model.embedding.state_dict().items()
        }
        fake_h5_sd = {f"embedding.{k}": v for k, v in src_model.embedding.state_dict().items()}
        fake_h5_sd["head.channel_transform.conv.layer.weight"] = torch.zeros(16, 768, 1)
        fake_h5_sd["head.channel_transform.conv.layer.bias"] = torch.zeros(16)
        fake_h5_path = tmp / "human_state_dict.h5"
        torch.save(fake_h5_sd, fake_h5_path)
        del src_model, fake_h5_sd
        gc.collect()

        orig_init = GenentechEnformerForSequenceClassification.__init__

        def _tiny_init(self, num_labels=18, crop_len=320, **kwargs):
            kwargs.update(
                n_conv=3,
                channels=384,
                n_heads=8,
                key_len=16,
                attn_dropout=0.0,
                pos_dropout=0.0,
                ff_dropout=0.0,
            )
            orig_init(self, num_labels=num_labels, crop_len=2, **kwargs)

        with mock.patch.object(GenentechEnformerForSequenceClassification, "__init__", _tiny_init):
            loaded_model, report = GenentechEnformerForSequenceClassification.load_from_genentech_checkpoint(
                ckpt_path=fake_h5_path,
                num_labels=18,
                crop_len=2,
                backbone="full_enformer",
                verbose=False,
            )

        assert report["backbone"] == "full_enformer"
        assert report["n_transformers"] == 11
        assert report["discarded_checkpoint_keys_count"] == 2
        loaded_emb_sd = loaded_model.embedding.state_dict()
        for k, expected_hash in emb_hashes.items():
            got_hash = hashlib.sha256(loaded_emb_sd[k].detach().cpu().numpy().tobytes()).hexdigest()
            assert got_hash == expected_hash, f"Mismatch in embedding.{k}"
        del emb_hashes, loaded_emb_sd
        gc.collect()

        # Save via EnformerTrainer and verify embedded config metadata
        loaded_model.eval()
        x = torch.randint(0, 5, (1, 64))
        with torch.no_grad():
            expected_logits = loaded_model(x)

        from accelerate import Accelerator

        accelerator = Accelerator(cpu=True)
        opt = torch.optim.AdamW(loaded_model.parameters(), lr=5e-5)
        trainer = EnformerTrainer(
            loaded_model, opt, nn.CrossEntropyLoss(), accelerator, checkpoint_dir=tmp / "ckpts"
        )
        saved_pt = tmp / "genentech_full_enformer_best.pt"
        trainer.save_model(saved_pt)
        del loaded_model, trainer, opt, accelerator
        gc.collect()

        raw = torch.load(saved_pt, map_location="cpu", weights_only=False)
        assert raw["config"]["backbone"] == "full_enformer"
        assert raw["config"]["n_transformers"] == 11
        assert infer_genentech_transformer_layers_from_state_dict(raw["state_dict"]) == 11
        del raw
        gc.collect()

        # Auto-reconstruct WITHOUT passing backbone=
        reloaded, info = load_genentech_checkpoint(saved_pt, backbone=None, map_location="cpu")
        reloaded.eval()
        assert info["backbone"] == "full_enformer"
        assert info["n_transformers"] == 11
        assert info["from_metadata"] is True
        with torch.no_grad():
            got_logits = reloaded(x)
        assert torch.allclose(got_logits, expected_logits, atol=1e-6)
        del reloaded
        gc.collect()

        # Mismatched explicit --backbone must raise ValueError
        try:
            load_genentech_checkpoint(saved_pt, backbone="genentech_pruned", map_location="cpu")
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on mismatched explicit backbone")
    print("  [OK] full_enformer weight transfer, metadata saving, and auto-reconstruction verified")


def test_cli_flags_slurm_help_and_2x2_compare() -> None:
    """Verify --backbone CLI flags, Slurm script help, and 2x2 compare_models.py output."""
    p = argparse.ArgumentParser()
    add_genentech_backbone_args(p, track_explicit=True, include_checkpointing=True)
    default_ns = p.parse_args([])
    assert default_ns.backbone == "genentech_pruned"
    assert resolve_explicit_backbone(default_ns) is None
    explicit_ns = p.parse_args(["--backbone", "full_enformer"])
    assert explicit_ns.backbone == "full_enformer"
    assert resolve_explicit_backbone(explicit_ns) == "full_enformer"

    child_env = {
        **os.environ,
        "MALLOC_ARENA_MAX": "2",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }

    for script in (
        "playground/finetune_genentech.py",
        "playground/evaluate_genentech.py",
        "playground/genentech_inference.py",
        "playground/smoke_test_genentech.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(REPO / script), "--help"],
            capture_output=True,
            text=True,
            env=child_env,
        )
        assert proc.returncode == 0, f"{script} --help failed:\n{proc.stderr}"
        assert "--backbone" in proc.stdout
        assert "full_enformer" in proc.stdout
        assert "genentech_pruned" in proc.stdout

    slurm_help = subprocess.run(
        ["bash", str(REPO.parent / "distill_18state_2x2_full_enformer_in_genentech_c3" / "scripts" / "run_distill_full_enformer_in_genentech.slurm"), "--help"],
        capture_output=True,
        text=True,
        env=child_env,
    )
    assert slurm_help.returncode == 0, slurm_help.stderr
    assert "full_enformer" in slurm_help.stdout

    # Test 2x2 matrix compare_models.py with synthetic C2 & C3 + real C1 & C4 on IHECRE00000001
    conf_c2 = new_confusion(18)
    update_confusion(conf_c2, list(range(18)) * 4, list(range(18)) * 3 + [0] * 18)
    res_c2 = compute_comprehensive_metrics(conf_c2, STATE_NAMES)

    conf_c3 = new_confusion(18)
    update_confusion(conf_c3, list(range(18)) * 5, list(range(18)) * 4 + [1] * 18)
    res_c3 = compute_comprehensive_metrics(conf_c3, STATE_NAMES)

    with tempfile.TemporaryDirectory(prefix="enformer_2x2_cmp_") as tmpdir:
        tmp = Path(tmpdir)
        c2_dir = tmp / "c2"
        c3_dir = tmp / "c3"
        out_dir = tmp / "out"
        c2_dir.mkdir()
        c3_dir.mkdir()
        (c2_dir / "metrics.json").write_text(json.dumps(res_c2, indent=2))
        (c3_dir / "metrics.json").write_text(json.dumps(res_c3, indent=2))

        proc = subprocess.run(
            [
                sys.executable,
                str(REPO / "playground" / "compare_models.py"),
                "--distillation_matrix",
                "--tag", "IHECRE00000001",
                "--genentech_in_ours_results", str(c2_dir),
                "--full_in_genentech_results", str(c3_dir),
                "--output_dir", str(out_dir),
            ],
            capture_output=True,
            text=True,
            env=child_env,
        )
        assert proc.returncode == 0, f"compare_models.py failed:\n{proc.stdout}\n{proc.stderr}"
        for fname in (
            "distillation_matrix.csv",
            "distillation_decomposition.csv",
            "model_comparison.csv",
            "per_class_comparison.csv",
            "comparison_report.txt",
            "comparison_report.md",
        ):
            assert (out_dir / fname).exists(), f"Missing {fname}"
        txt = (out_dir / "comparison_report.txt").read_text()
        assert "Custom Enformer (251.3M) + Our Pipeline" in txt
        assert "Genentech Pruned (71.4M) + Our Pipeline" in txt
        assert "Custom Enformer (251.3M) + Genentech gReLU Pipeline" in txt
        assert "Genentech Pruned (71.4M) + Genentech gReLU Pipeline" in txt
        assert "Macro F1" in txt
        assert "1_TssA" in txt and "18_Quies" in txt
    print("  [OK] CLI --backbone flags, Slurm script help, and 2x2 compare_models.py verified")


def main() -> int:
    print("Running Genentech --backbone full_enformer verification suite...")
    test_real_config_parameter_counts_on_meta()
    test_forward_backward_checkpointing_parity()
    test_pretrained_transfer_and_checkpoint_roundtrip()
    test_cli_flags_slurm_help_and_2x2_compare()
    print("\nAll Genentech full_enformer checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

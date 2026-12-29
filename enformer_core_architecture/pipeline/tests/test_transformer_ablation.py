#!/usr/bin/env python3
"""Unit tests for the transformer-depth ablation, checkpoint metadata, and comparison tools.

Runs cleanly on CPU (including login nodes under a 4 GB virtual-memory cap with
OMP_NUM_THREADS=1) using a small-channel ``EnformerConfig`` plus a ``meta``-device
check of the full 251.3M-parameter configuration.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python pipeline/tests/test_transformer_ablation.py
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from accelerate import Accelerator
from enformer_pytorch import Enformer, EnformerConfig

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from architecture.enformer_multitask import EnformerMultiCellType
from architecture.enformer_trainer import (
    EnformerForSequenceClassification,
    EnformerTrainer,
    count_enformer_parameters,
    infer_transformer_layers_from_state_dict,
    load_enformer_checkpoint,
)
from architecture.metrics import STATE_NAMES, compute_comprehensive_metrics, new_confusion, update_confusion


def _tiny_enformer_cfg(depth: int = 3) -> EnformerConfig:
    return EnformerConfig(
        dim=96,
        depth=depth,
        heads=2,
        attn_dim_key=16,
        num_downsamples=7,
        dim_divisible_by=16,
        target_length=8,
        output_heads={"human": 4, "mouse": 4},
        use_checkpointing=False,
    )


def test_real_config_parameter_counts_on_meta() -> None:
    """Verify exact 11-layer vs 0-layer parameter counts on the full Enformer config."""
    cfg = EnformerConfig(
        dim=1536,
        depth=11,
        heads=8,
        attn_dim_key=64,
        num_downsamples=7,
        dim_divisible_by=128,
        target_length=896,
        output_heads={"human": 5313, "mouse": 1643},
    )
    with torch.device("meta"):
        full_trunk = Enformer(cfg)
        full_model = EnformerForSequenceClassification(
            num_labels=18, use_checkpointing=True, num_transformer_layers=None, trunk=full_trunk
        )
        zero_trunk = Enformer(cfg)
        zero_model = EnformerForSequenceClassification(
            num_labels=18, use_checkpointing=True, num_transformer_layers=0, trunk=zero_trunk
        )

    full_p = full_model.parameter_summary()
    zero_p = zero_model.parameter_summary()

    assert full_p["total_parameters"] == 251_276_606, full_p
    assert full_p["active_parameters"] == 229_900_818, full_p
    assert full_p["transformer_parameters"] == 174_242_816, full_p

    assert zero_p["transformer_parameters"] == 0, zero_p
    assert zero_p["active_parameters"] == 55_658_002, zero_p
    assert zero_p["total_parameters"] == 77_033_790, zero_p
    assert zero_p["stem_parameters"] == full_p["stem_parameters"]
    assert zero_p["conv_tower_parameters"] == full_p["conv_tower_parameters"]
    assert zero_p["final_pointwise_parameters"] == full_p["final_pointwise_parameters"]
    assert zero_p["head_parameters"] == 18 * 3072 + 18 == 55_314
    assert isinstance(zero_model.enformer.transformer, nn.Identity)
    assert zero_model.enformer._trunk[4] is zero_model.enformer.transformer
    assert zero_model.enformer.use_checkpointing is False
    print("  [OK] real 251.3M -> 77.0M total / 55.7M active conv-only parameter counts verified")


def test_zero_transformer_forward_backward_and_weight_preservation() -> None:
    """Bypassing transformer preserves conv/pointwise weights and runs forward+backward."""
    torch.manual_seed(0)
    base_trunk = Enformer(_tiny_enformer_cfg(depth=3))
    stem_before = copy.deepcopy(base_trunk.stem.state_dict())
    conv_before = copy.deepcopy(base_trunk.conv_tower.state_dict())
    pw_before = copy.deepcopy(base_trunk.final_pointwise.state_dict())

    model = EnformerForSequenceClassification(
        num_labels=18,
        use_checkpointing=True,  # Must auto-disable cleanly for 0 layers
        num_transformer_layers=0,
        trunk=base_trunk,
    )
    assert model.num_transformer_layers == 0
    assert model.enformer.use_checkpointing is False
    assert isinstance(model.enformer.transformer, nn.Identity)
    assert model.enformer._trunk[4] is model.enformer.transformer

    # Pretrained stem, conv tower, and pointwise weights remain untouched
    for k, v in stem_before.items():
        assert torch.equal(model.enformer.stem.state_dict()[k], v), f"stem.{k} changed"
    for k, v in conv_before.items():
        assert torch.equal(model.enformer.conv_tower.state_dict()[k], v), f"conv_tower.{k} changed"
    for k, v in pw_before.items():
        assert torch.equal(model.enformer.final_pointwise.state_dict()[k], v), f"final_pointwise.{k} changed"

    # Forward + backward pass
    x = torch.randint(0, 5, (2, 1024))
    y = torch.randint(0, 18, (2, 8))
    logits = model(x)
    assert logits.shape == (2, 8, 18), f"Unexpected logits shape: {logits.shape}"
    assert torch.isfinite(logits).all()

    loss = nn.CrossEntropyLoss()(logits.view(-1, 18), y.view(-1))
    loss.backward()

    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.enformer.stem.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.enformer.conv_tower.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.enformer.final_pointwise.parameters())
    assert model.classifier.weight.grad is not None and model.classifier.weight.grad.abs().sum() > 0
    print("  [OK] 0-transformer forward/backward and conv/pointwise weight preservation verified")


def test_checkpoint_metadata_and_legacy_roundtrip() -> None:
    """Save and reload both metadata-wrapped (0T) and legacy plain-state_dict (3T) checkpoints."""
    with tempfile.TemporaryDirectory(prefix="enformer_ablate_ckpt_") as tmpdir:
        tmp = Path(tmpdir)
        x = torch.randint(0, 5, (1, 1024))

        # 1. Save 0-transformer checkpoint via EnformerTrainer
        trunk0 = Enformer(_tiny_enformer_cfg(depth=3))
        model0 = EnformerForSequenceClassification(num_labels=18, num_transformer_layers=0, trunk=trunk0)
        model0.eval()
        with torch.no_grad():
            expected_logits0 = model0(x)

        accelerator = Accelerator(cpu=True)
        opt = torch.optim.AdamW(model0.parameters(), lr=1e-4)
        trainer = EnformerTrainer(
            model0, opt, nn.CrossEntropyLoss(), accelerator, checkpoint_dir=tmp / "ckpts"
        )
        ckpt0 = tmp / "model_0t.pt"
        trainer.save_model(ckpt0)

        saved_obj = torch.load(ckpt0, map_location="cpu", weights_only=True)
        assert isinstance(saved_obj, dict) and "state_dict" in saved_obj and "config" in saved_obj
        assert saved_obj["config"]["num_transformer_layers"] == 0
        assert infer_transformer_layers_from_state_dict(saved_obj["state_dict"]) == 0

        reloaded0, info0 = load_enformer_checkpoint(
            ckpt0,
            map_location="cpu",
            trunk=Enformer(_tiny_enformer_cfg(depth=3)),
        )
        reloaded0.eval()
        assert info0["num_transformer_layers"] == 0
        assert info0["from_metadata"] is True
        with torch.no_grad():
            got_logits0 = reloaded0(x)
        assert torch.allclose(got_logits0, expected_logits0, atol=1e-6)

        # Mismatched explicit CLI layer count must raise ValueError
        try:
            load_enformer_checkpoint(
                ckpt0,
                num_transformer_layers=3,
                trunk=Enformer(_tiny_enformer_cfg(depth=3)),
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on mismatched num_transformer_layers")

        # 2. Legacy plain state_dict checkpoint (no config wrapper)
        trunk3 = Enformer(_tiny_enformer_cfg(depth=3))
        model3 = EnformerForSequenceClassification(num_labels=18, num_transformer_layers=None, trunk=trunk3)
        model3.eval()
        with torch.no_grad():
            expected_logits3 = model3(x)
        legacy_ckpt = tmp / "legacy_3t.pt"
        torch.save(model3.state_dict(), legacy_ckpt)

        reloaded3, info3 = load_enformer_checkpoint(
            legacy_ckpt,
            map_location="cpu",
            trunk=Enformer(_tiny_enformer_cfg(depth=3)),
        )
        reloaded3.eval()
        assert info3["num_transformer_layers"] == 3
        assert info3["from_metadata"] is False
        with torch.no_grad():
            got_logits3 = reloaded3(x)
        assert torch.allclose(got_logits3, expected_logits3, atol=1e-6)

        # 3. Multitask split checkpoint & monolithic export with 0 transformer layers
        mt_trunk = Enformer(_tiny_enformer_cfg(depth=3))
        mt_model = EnformerMultiCellType(
            cell_type_tags=["CELLA", "CELLB"],
            num_labels=18,
            trunk=mt_trunk,
            num_transformer_layers=0,
        )
        assert mt_model.num_transformer_layers == 0
        mt_dir = tmp / "mt"
        mt_model.save_split_checkpoint(mt_dir)
        manifest = json.loads((mt_dir / "manifest.json").read_text())
        assert manifest["num_transformer_layers"] == 0

        mono_path = tmp / "mono_CELLA.pt"
        mt_model.export_monolithic("CELLA", mono_path)
        mono_model, mono_info = load_enformer_checkpoint(
            mono_path,
            map_location="cpu",
            trunk=Enformer(_tiny_enformer_cfg(depth=3)),
        )
        assert mono_info["num_transformer_layers"] == 0
        assert count_enformer_parameters(mono_model)["transformer_parameters"] == 0
    print("  [OK] checkpoint metadata, legacy inference, and multitask round-trip verified")


def test_metrics_and_comparison_script() -> None:
    """Verify comprehensive metrics and compare_transformer_ablation.py end-to-end."""
    conf = new_confusion(18)
    labels = list(range(18)) * 4
    preds = list(range(18)) * 3 + [0] * 18
    update_confusion(conf, labels, preds)
    res = compute_comprehensive_metrics(conf, STATE_NAMES)
    assert len(res["per_class"]) == 18
    assert 0.0 <= res["macro_f1"] <= 1.0

    with tempfile.TemporaryDirectory(prefix="enformer_cmp_test_") as tmpdir:
        tmp = Path(tmpdir)
        abl_dir = tmp / "abl_results"
        abl_dir.mkdir(parents=True)
        (abl_dir / "metrics.json").write_text(json.dumps(res, indent=2))
        out_dir = tmp / "cmp_out"

        proc = subprocess.run(
            [
                sys.executable,
                str(REPO.parent / "ablation_18state_0t_conv_only" / "scripts" / "compare_transformer_ablation.py"),
                "--tag", "IHECRE00000001",
                "--ablated_results", str(abl_dir),
                "--output_dir", str(out_dir),
                "--strict",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"compare_transformer_ablation failed:\n{proc.stdout}\n{proc.stderr}"
        for fname in (
            "ablation_summary.csv",
            "ablation_per_class.csv",
            "ablation_regime_summary.csv",
            "ablation_report.txt",
            "ablation_report.md",
        ):
            assert (out_dir / fname).exists(), f"Missing {fname}"
    print("  [OK] comprehensive metrics and 3-way ablation comparison script verified")


def main() -> int:
    print("Running transformer ablation verification suite...")
    test_real_config_parameter_counts_on_meta()
    test_zero_transformer_forward_backward_and_weight_preservation()
    test_checkpoint_metadata_and_legacy_roundtrip()
    test_metrics_and_comparison_script()
    print("\nAll transformer ablation checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Unit tests for the Genentech 1 -> 11 transformer expansion ablation.

Runs cleanly on CPU (including login nodes with OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2)
using a compact Genentech architecture for forward/backward/checkpoint tests plus
a `meta`-device check of the exact 71.5M -> 229.9M full parameter expansion.

Usage:
    MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        ~/.conda/envs/luke/bin/python genentech_11tx_ablation/test_genentech_11tx.py
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from genentech_11tx_ablation.genentech_model import (
    GenentechEnformerForSequenceClassification,
    GenentechWarmupTrainer,
    infer_genentech_transformer_layers_from_state_dict,
    load_genentech_checkpoint,
)
from templates.metrics import STATE_NAMES, compute_comprehensive_metrics, new_confusion, update_confusion


def _make_tiny_genentech_ckpt(tmp: Path, channels: int = 384, n_heads: int = 8, key_len: int = 16) -> tuple[Path, dict]:
    """Create a synthetic 1-layer Genentech Lightning-style model.ckpt on disk."""
    torch.manual_seed(7)
    base = GenentechEnformerForSequenceClassification(
        num_labels=16,
        crop_len=0,
        n_transformers=1,
        channels=channels,
        n_heads=n_heads,
        key_len=key_len,
    )
    emb_sd = {k: v.clone() for k, v in base.embedding.state_dict().items()}
    sd = {f"model.embedding.{k}": v for k, v in emb_sd.items()}
    sd["model.head.channel_transform.conv.layer.weight"] = torch.randn(16, 2 * channels, 1)
    sd["model.head.channel_transform.conv.layer.bias"] = torch.zeros(16)
    sd["loss.weight"] = torch.ones(16)
    ckpt_path = tmp / "model.ckpt"
    torch.save(
        {
            "state_dict": sd,
            "hyper_parameters": {
                "model_params": {
                    "model_type": "EnformerPretrainedModel",
                    "n_tasks": 16,
                    "crop_len": 0,
                    "n_transformers": 1,
                }
            },
        },
        ckpt_path,
    )
    del base, sd
    gc.collect()
    return ckpt_path, emb_sd


def test_real_config_parameter_counts_on_meta() -> None:
    """Verify exact 1T (71.4M) -> 11T (229.9M) parameter jump on meta device."""
    with torch.device("meta"):
        m1 = GenentechEnformerForSequenceClassification(num_labels=18, crop_len=320, n_transformers=1)
        m11 = GenentechEnformerForSequenceClassification(num_labels=18, crop_len=320, n_transformers=11)

    p1 = m1.parameter_summary()
    p11 = m11.parameter_summary()

    assert p1["backbone_parameters"] == 71_442_944, p1
    assert p1["head_parameters"] == 55_314, p1
    assert p1["total_parameters"] == 71_498_258, p1
    assert p1["transformer_pretrained_parameters"] == 15_840_256, p1
    assert p1["transformer_new_parameters"] == 0, p1

    assert p11["backbone_parameters"] == 229_845_504, p11
    assert p11["transformer_parameters"] == 174_242_816, p11
    assert p11["transformer_pretrained_parameters"] == 15_840_256, p11
    assert p11["transformer_new_parameters"] == 158_402_560, p11
    assert p11["head_parameters"] == 55_314, p11
    assert p11["total_parameters"] == 229_900_818, p11
    assert p11["conv_tower_parameters"] == p1["conv_tower_parameters"]
    assert p11["pointwise_conv_parameters"] == p1["pointwise_conv_parameters"]
    del m1, m11
    gc.collect()
    print("  [OK] real 71.5M (1T) -> 229.9M (11T) parameter counts verified on meta device")


def test_expansion_weight_transfer_and_init_strategies() -> None:
    """Verify conv + layer 0 + pointwise retention, scratch/clone_layer0 init, and backward grads."""
    with tempfile.TemporaryDirectory(prefix="gen_11tx_init_") as tmpdir:
        tmp = Path(tmpdir)
        ckpt_path, expected_1t_sd = _make_tiny_genentech_ckpt(tmp, channels=384, n_heads=8, key_len=16)

        class TinyExpanded(GenentechEnformerForSequenceClassification):
            def __init__(self, **kwargs):
                kwargs.setdefault("channels", 384)
                kwargs.setdefault("n_heads", 8)
                kwargs.setdefault("key_len", 16)
                super().__init__(**kwargs)

        for strategy in ("scratch", "clone_layer0"):
            model, report = TinyExpanded.load_from_genentech_checkpoint(
                ckpt_path=ckpt_path,
                num_labels=18,
                crop_len=2,
                num_transformer_layers=3,
                init_strategy=strategy,
                gradient_checkpointing="true",
                init_seed=42,
                verbose=False,
            )
            assert model.n_transformers == 3
            assert len(model.embedding.transformer_tower.blocks) == 3
            assert report["init_strategy"] == strategy
            assert report["pretrained_n_transformers"] == 1
            assert report["num_transformer_layers"] == 3

            got_sd = model.embedding.state_dict()
            for k, v in expected_1t_sd.items():
                assert torch.equal(got_sd[k], v), f"Pretrained key {k} modified under {strategy}"
            del got_sd

            if strategy == "clone_layer0":
                b0 = model.embedding.transformer_tower.blocks[0]
                b1 = model.embedding.transformer_tower.blocks[1]
                b2 = model.embedding.transformer_tower.blocks[2]
                assert torch.equal(b1.mha.to_out.weight, torch.zeros_like(b1.mha.to_out.weight))
                assert torch.equal(b1.ffn.dense2.linear.bias, torch.zeros_like(b1.ffn.dense2.linear.bias))
                assert not torch.equal(b1.mha.to_q.weight, b0.mha.to_q.weight)
                assert not torch.equal(b1.mha.to_q.weight, b2.mha.to_q.weight)

            x = torch.randint(0, 5, (1, 1024))
            y = torch.randint(0, 18, (1, 4))  # 1024 / 128 = 8, crop_len=2 -> 4 bins
            model.train()
            logits = model(x)
            assert logits.shape == (1, 4, 18)
            assert torch.isfinite(logits).all()

            loss = nn.CrossEntropyLoss()(logits.view(-1, 18), y.view(-1))
            loss.backward()

            assert model.head.channel_transform.conv.layer.weight.grad.abs().sum() > 0
            assert model.embedding.pointwise_conv.conv.weight.grad.abs().sum() > 0
            assert model.embedding.conv_tower.blocks[0][0].weight.grad.abs().sum() > 0
            for idx in range(3):
                grads = [
                    p.grad.abs().sum().item()
                    for p in model.embedding.transformer_tower.blocks[idx].parameters()
                    if p.grad is not None
                ]
                assert grads and sum(grads) > 0, f"Zero grad in block {idx} ({strategy})"

            del model, logits, loss
            gc.collect()
    print("  [OK] 1->N expansion weight preservation, scratch & clone_layer0 init, and gradients verified")


def test_checkpoint_metadata_and_warmup_freeze() -> None:
    """Verify metadata-wrapped checkpoint round-trip, legacy key inference, and warmup freeze."""
    from accelerate import Accelerator

    with tempfile.TemporaryDirectory(prefix="gen_11tx_ckpt_") as tmpdir:
        tmp = Path(tmpdir)
        torch.manual_seed(11)
        model = GenentechEnformerForSequenceClassification(
            num_labels=18,
            crop_len=2,
            n_transformers=3,
            channels=384,
            n_heads=8,
            key_len=16,
            init_strategy="clone_layer0",
            gradient_checkpointing="false",
        )

        accelerator = Accelerator(cpu=True)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        trainer = GenentechWarmupTrainer.build(
            model,
            opt,
            nn.CrossEntropyLoss(),
            accelerator,
            checkpoint_dir=tmp / "ckpts",
            warmup_freeze_epochs=1,
        )
        x = torch.randint(0, 5, (1, 1024))
        y = torch.randint(0, 18, (1, 4))
        dl = [(x, y)]

        trainer.train(dl, epochs=1)
        assert not any(p.requires_grad for p in model.pretrained_backbone_parameters())
        assert all(p.requires_grad for p in model.new_capacity_parameters())

        trainer._train_one_epoch(dl, epoch=2)
        assert all(p.requires_grad for p in model.parameters())

        model.eval()
        with torch.no_grad():
            expected_logits = model(x)

        ckpt_meta = tmp / "genentech_3tx_best.pt"
        trainer.save_model(ckpt_meta)
        legacy_ckpt = tmp / "legacy_3tx.pt"
        torch.save(model.state_dict(), legacy_ckpt)
        del model, trainer, opt, accelerator
        gc.collect()

        saved = torch.load(ckpt_meta, map_location="cpu", weights_only=False)
        assert saved["config"]["num_transformer_layers"] == 3
        assert saved["config"]["init_strategy"] == "clone_layer0"
        assert infer_genentech_transformer_layers_from_state_dict(saved["state_dict"]) == 3
        del saved
        gc.collect()

        reloaded, info = load_genentech_checkpoint(ckpt_meta, map_location="cpu")
        reloaded.eval()
        assert info["num_transformer_layers"] == 3
        assert info["init_strategy"] == "clone_layer0"
        assert info["from_metadata"] is True
        with torch.no_grad():
            assert torch.allclose(reloaded(x), expected_logits, atol=1e-6)
        del reloaded
        gc.collect()

        reloaded_leg, info_leg = load_genentech_checkpoint(legacy_ckpt, crop_len=2, map_location="cpu")
        reloaded_leg.eval()
        assert info_leg["num_transformer_layers"] == 3
        assert info_leg["from_metadata"] is False
        with torch.no_grad():
            assert torch.allclose(reloaded_leg(x), expected_logits, atol=1e-6)
        del reloaded_leg
        gc.collect()

        try:
            load_genentech_checkpoint(ckpt_meta, num_transformer_layers=11, map_location="cpu")
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on mismatched num_transformer_layers")
    print("  [OK] checkpoint metadata round-trip, legacy key inference, and warmup freeze verified")


def test_4way_comparison_script() -> None:
    """Verify compare_transformer_theory.py runs cleanly in pending and strict 4-way modes."""
    conf = new_confusion(18)
    labels = list(range(18)) * 4
    preds = list(range(18)) * 3 + [0] * 18
    update_confusion(conf, labels, preds)
    res = compute_comprehensive_metrics(conf, STATE_NAMES)
    res["num_transformer_layers"] = 11
    res["parameter_summary"] = {"total_parameters": 229_900_818, "backbone_parameters": 229_845_504}

    with tempfile.TemporaryDirectory(prefix="gen_4way_cmp_") as tmpdir:
        tmp = Path(tmpdir)
        g11_dir = tmp / "g11_results"
        g11_dir.mkdir(parents=True)
        (g11_dir / "metrics.json").write_text(json.dumps(res, indent=2))
        out_dir = tmp / "cmp_out"

        proc = subprocess.run(
            [
                sys.executable,
                str(REPO / "genentech_11tx_ablation" / "compare_transformer_theory.py"),
                "--tag", "IHECRE00000001",
                "--genentech_11t_results", str(g11_dir / "metrics.json"),
                "--output_dir", str(out_dir),
                "--strict",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"compare_transformer_theory.py failed:\n{proc.stdout}\n{proc.stderr}"
        for fname in (
            "transformer_theory_4way_summary.csv",
            "transformer_theory_4way_per_class.csv",
            "transformer_theory_4way_domains.csv",
            "transformer_theory_4way_report.txt",
            "transformer_theory_4way_report.md",
        ):
            assert (out_dir / fname).exists(), f"Missing {fname}"
        txt = (out_dir / "transformer_theory_4way_report.txt").read_text()
        assert "13_Het" in txt and "16_ReprPC" in txt and "17_ReprPCWk" in txt
        assert "12_ZNF/Rpts" in txt and "5_Tx" in txt and "9_EnhA1" in txt
    print("  [OK] 4-way Transformer Theory comparison script verified")


def main() -> int:
    print("Running Genentech 1->11 transformer expansion verification suite...")
    test_real_config_parameter_counts_on_meta()
    test_expansion_weight_transfer_and_init_strategies()
    test_checkpoint_metadata_and_warmup_freeze()
    test_4way_comparison_script()
    print("\nAll Genentech 11-layer expansion checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

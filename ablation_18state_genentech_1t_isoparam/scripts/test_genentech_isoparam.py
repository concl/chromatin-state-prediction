#!/usr/bin/env python3
"""Rigorous CPU unit test suite for the Genentech 1T Iso-Parameter Control (~229.9M, 1T).

Run on CPU / login node:
    MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        ~/.conda/envs/luke/bin/python scripts/test_genentech_isoparam.py
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import torch
import torch.nn as nn

torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.genentech_iso_param_model import (
    TARGET_11T_ADDED_PARAMS,
    TARGET_11T_TOTAL_PARAMS,
    TARGET_1T_BACKBONE_PARAMS,
    Genentech1TIsoParamModel,
    PointwiseResidualFFNBlock,
    compute_iso_param_hidden_dim,
    load_genentech_isoparam_checkpoint,
)
from src.metrics import STATE_NAMES, compute_comprehensive_metrics, new_confusion, update_confusion


def _make_tiny_1t_ckpt(tmp: Path, channels: int = 384, n_heads: int = 8, key_len: int = 16) -> tuple[Path, dict]:
    torch.manual_seed(7)
    dummy = Genentech1TIsoParamModel(
        num_labels=16,
        crop_len=0,
        n_ffn_blocks=1,
        ffn_hidden_dim=32,
        channels=channels,
        n_heads=n_heads,
        key_len=key_len,
    )
    emb_sd = {k: v.clone() for k, v in dummy.embedding.state_dict().items()}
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
                    "channels": channels,
                    "n_heads": n_heads,
                    "key_len": key_len,
                }
            },
        },
        ckpt_path,
    )
    del dummy, sd
    gc.collect()
    return ckpt_path, emb_sd


def test_exact_meta_parameter_counts() -> None:
    """Verify exact 229,896,028 active param match (99.9979% of 11T 229,900,818) with n_transformers=1."""
    h = compute_iso_param_hidden_dim(1536, 10, TARGET_11T_ADDED_PARAMS)
    assert h == 5153, f"Expected hidden dim 5153, got {h}"
    with torch.device("meta"):
        m = Genentech1TIsoParamModel(num_labels=18, crop_len=320, n_ffn_blocks=10, ffn_hidden_dim=h)
    p = m.parameter_summary()
    assert m.n_transformers == 1
    assert len(m.embedding.transformer_tower.blocks) == 1
    assert len(m.extra_ffn_blocks) == 10
    assert p["pretrained_1t_backbone_parameters"] == TARGET_1T_BACKBONE_PARAMS, p
    assert p["transformer_parameters"] == 15_840_256, p
    assert p["extra_ffn_parameters"] == 158_397_770, p
    assert p["head_parameters"] == 55_314, p
    assert p["total_parameters"] == 229_896_028, p
    assert p["delta_vs_11t_total_parameters"] == -4_790, p
    assert abs(p["delta_vs_11t_total_parameters"]) / TARGET_11T_TOTAL_PARAMS < 0.0001
    print("  [OK] exact iso-param count on meta device: 229,896,028 vs 11T 229,900,818 (-4,790 / -0.0021%)")


def test_strict_zero_cross_position_mixing() -> None:
    """Prove mathematically that PointwiseResidualFFNBlock has zero cross-position leakage."""
    torch.manual_seed(0)
    blocks = nn.Sequential(*[PointwiseResidualFFNBlock(d_model=64, hidden_dim=128, dropout=0.0, residual_init="normal", init_std=0.05) for _ in range(5)])
    blocks.eval()
    x1 = torch.randn(2, 17, 64)
    x2 = x1.clone()
    x2[:, 8, :] += 25.0  # massive perturbation at bin 8 only
    with torch.no_grad():
        y1 = blocks(x1)
        y2 = blocks(x2)
    diff = (y1 - y2).abs()
    assert diff[:, 8, :].max().item() > 1.0, "Perturbed position did not change!"
    mask = torch.ones_like(diff, dtype=torch.bool)
    mask[:, 8, :] = False
    assert diff[mask].max().item() == 0.0, f"Cross-position leakage detected: {diff[mask].max().item()}"

    # Also confirm Jacobian invariance under sequence permutation!
    perm = torch.randperm(17)
    with torch.no_grad():
        y_perm = blocks(x1[:, perm, :])
    assert torch.allclose(y_perm, y1[:, perm, :], atol=1e-6), "Block is not permutation-equivariant!"
    print("  [OK] strict zero cross-position mixing & exact permutation equivariance verified")


def test_weight_retention_step0_parity_and_2step_wakeup() -> None:
    """Verify bit-for-bit 1T weight transfer, exact step-0 logit parity, and 2-step gradient wakeup."""
    with tempfile.TemporaryDirectory(prefix="iso_init_") as td:
        ckpt_path, expected_1t_sd = _make_tiny_1t_ckpt(Path(td), channels=384, n_heads=8, key_len=16)
        model, report = Genentech1TIsoParamModel.load_from_genentech_checkpoint(
            ckpt_path=ckpt_path,
            num_labels=18,
            crop_len=2,
            n_ffn_blocks=3,
            ffn_hidden_dim=64,
            residual_init="zero",
            gradient_checkpointing="true",
            init_seed=42,
            verbose=False,
        )
        assert report["n_transformers"] == 1
        got_sd = model.embedding.state_dict()
        for k, v in expected_1t_sd.items():
            assert torch.equal(got_sd[k], v), f"Pretrained key {k} changed!"

        # Exact step-0 logit parity with unmodified 1T trunk
        model.eval()
        x = torch.randint(0, 5, (1, 1024))
        y = torch.randint(0, 18, (1, 4))
        with torch.no_grad():
            x_oh = nn.functional.one_hot(x.clamp(0, 4), num_classes=5)[:, :, :4].transpose(1, 2).float()
            logits_1t = model.head(model.embedding(x_oh)[:, :, 2:-2]).transpose(1, 2)
            logits_iso = model(x)
            assert torch.allclose(logits_iso, logits_1t, atol=1e-6)

        # Two-step gradient wakeup across ALL blocks
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()

        opt.zero_grad()
        l1 = crit(model(x).view(-1, 18), y.view(-1))
        l1.backward()
        assert model.head.channel_transform.conv.layer.weight.grad.abs().sum() > 0
        assert model.embedding.pointwise_conv.conv.weight.grad.abs().sum() > 0
        assert model.embedding.transformer_tower.blocks[0].mha.to_q.weight.grad.abs().sum() > 0
        assert model.embedding.conv_tower.blocks[0][0].weight.grad.abs().sum() > 0
        for i, blk in enumerate(model.extra_ffn_blocks):
            assert blk.dense2.weight.grad.abs().sum() > 0, f"Step 1 zero grad in block {i}.dense2"
        opt.step()

        opt.zero_grad()
        l2 = crit(model(x).view(-1, 18), y.view(-1))
        l2.backward()
        for i, blk in enumerate(model.extra_ffn_blocks):
            assert blk.dense1.weight.grad.abs().sum() > 0, f"Step 2 zero grad in block {i}.dense1"
            assert blk.norm.weight.grad.abs().sum() > 0, f"Step 2 zero grad in block {i}.norm"
        del model, opt, l1, l2, expected_1t_sd, got_sd
        gc.collect()
    print("  [OK] 1T retention, exact step-0 parity, and 2-step gradient wakeup across all blocks verified")


def test_checkpoint_roundtrip_and_strict_guards() -> None:
    """Verify metadata save/reload parity and failure on wrong transformer count or mismatched config."""
    with tempfile.TemporaryDirectory(prefix="iso_ckpt_") as td:
        tmp = Path(td)
        torch.manual_seed(13)
        model = Genentech1TIsoParamModel(
            num_labels=18, crop_len=2, n_ffn_blocks=3, ffn_hidden_dim=32,
            channels=384, n_heads=8, key_len=16, residual_init="normal", gradient_checkpointing="false",
        )
        model.eval()
        x = torch.randint(0, 5, (1, 1024))
        with torch.no_grad():
            expected = model(x)

        ckpt = tmp / "iso.pt"
        torch.save({"state_dict": model.state_dict(), "config": model.get_checkpoint_config()}, ckpt)
        reloaded, info = load_genentech_isoparam_checkpoint(ckpt, map_location="cpu")
        reloaded.eval()
        assert info["n_transformers"] == 1 and info["n_ffn_blocks"] == 3 and info["ffn_hidden_dim"] == 32
        with torch.no_grad():
            assert torch.allclose(reloaded(x), expected, atol=1e-6)

        # Reject mismatched metadata
        bad_meta = tmp / "bad_meta.pt"
        bad_cfg = model.get_checkpoint_config()
        bad_cfg["n_ffn_blocks"] = 10
        torch.save({"state_dict": model.state_dict(), "config": bad_cfg}, bad_meta)
        try:
            load_genentech_isoparam_checkpoint(bad_meta)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on mismatched n_ffn_blocks metadata")

        # Reject >1 transformer blocks
        bad_tx = tmp / "bad_tx.pt"
        sd = dict(model.state_dict())
        sd["embedding.transformer_tower.blocks.1.norm.layer.weight"] = torch.ones(384)
        torch.save({"state_dict": sd, "config": model.get_checkpoint_config()}, bad_tx)
        try:
            load_genentech_isoparam_checkpoint(bad_tx)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError on >1 transformer blocks")
    print("  [OK] checkpoint metadata round-trip and strict 1T/metadata guards verified")


def test_comparison_script() -> None:
    """Verify compare_isoparam_theory.py runs cleanly in strict mode with synthetic metrics."""
    conf = new_confusion(18)
    update_confusion(conf, list(range(18)) * 4, list(range(18)) * 3 + [0] * 18)
    res = compute_comprehensive_metrics(conf, STATE_NAMES)
    res["n_transformers"] = 1
    res["n_ffn_blocks"] = 10
    res["parameter_summary"] = {"total_parameters": 229_896_028, "extra_ffn_parameters": 158_397_770}

    with tempfile.TemporaryDirectory(prefix="iso_cmp_") as td:
        tmp = Path(td)
        res_file = tmp / "metrics.json"
        res_file.write_text(json.dumps(res, indent=2))
        out_dir = tmp / "cmp"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts" / "compare_isoparam_theory.py"),
                "--tag", "IHECRE00000001",
                "--isoparam_results", str(res_file),
                "--output_dir", str(out_dir),
                "--strict",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"compare_isoparam_theory.py failed:\n{proc.stdout}\n{proc.stderr}"
        for f in ("isoparam_summary.csv", "isoparam_decomposition.csv", "isoparam_per_class.csv", "isoparam_report.md", "isoparam_report.txt"):
            assert (out_dir / f).exists(), f"Missing {f}"
    print("  [OK] 7-model depth-vs-params comparison script verified")


def main() -> int:
    print("Running Genentech 1T Iso-Parameter Control verification suite...")
    test_exact_meta_parameter_counts()
    test_strict_zero_cross_position_mixing()
    test_weight_retention_step0_parity_and_2step_wakeup()
    test_checkpoint_roundtrip_and_strict_guards()
    test_comparison_script()
    print("\nAll Genentech 1T Iso-Parameter Control unit tests PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

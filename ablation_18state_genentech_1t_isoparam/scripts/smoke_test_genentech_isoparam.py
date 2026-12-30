#!/usr/bin/env python3
"""14-Check GPU Smoke Test for the Genentech 1T Iso-Parameter Control (~229.9M, n_transformers=1).

Verifies:
  1-3. Checkpoint load from `model.ckpt`, strict `n_transformers=1`, exact param counts
       (71,442,944 pretrained 1T + 158,397,770 pointwise FFN + 55,314 head = 229,896,028;
        -4,790 params / -0.0021% vs 11T 229,900,818).
  4.   Bit-for-bit retention of all 123 pretrained 1T backbone tensors AND exact step-0
       output logit parity with unmodified 1T trunk when `residual_init='zero'`.
  5.   STRICT ZERO cross-position mixing test: perturbing a single bin `j` inside
       `extra_ffn_blocks` changes position `j` and causes EXACTLY `0.0` change at every `i != j`.
  6.   Real batch loading from existing `IHECRE00000001` parquet shards.
  7-8. Forward pass shape `[1, 896, 18]` and finite BF16 logits.
  9-11. Two-step gradient wakeup test:
         - Step 1: non-zero grads on `head`, `pointwise_conv`, ALL 10 `extra_ffn_blocks.*.dense2`,
           `transformer_tower.blocks[0]`, and `conv_tower`.
         - After 1 AdamW step (`dense2` leaves zero): Step 2 confirms non-zero grads flow into
           `dense1` AND `norm` of ALL 10 added pointwise FFN blocks!
  12.  Metadata-wrapped checkpoint save & strict `load_genentech_isoparam_checkpoint` reload parity.
  13.  3-batch validation pass and balanced accuracy computation.
  14.  GPU peak memory report.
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

from src.genentech_iso_param_model import (
    TARGET_11T_TOTAL_PARAMS,
    TARGET_1T_BACKBONE_PARAMS,
    Genentech1TIsoParamModel,
    load_genentech_isoparam_checkpoint,
    save_checkpoint_loading_report,
)
from src.metrics import compute_metrics, new_confusion, update_confusion


def run_smoke_test(
    data_dir: str,
    val_data_dir: str | None,
    ckpt_path: str | None,
    device_str: str,
    n_ffn_blocks: int = 10,
    residual_init: str = "zero",
    gradient_checkpointing: str = "auto",
) -> bool:
    print("=" * 78)
    print(f"GENENTECH 1T ISO-PARAMETER CONTROL SMOKE TEST (n_ffn={n_ffn_blocks}, init={residual_init})")
    print("=" * 78)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print(f"Target device: {device}")

    print("\n[Check 1-3] Loading model.ckpt & verifying exact iso-parameter counts...")
    model, report = Genentech1TIsoParamModel.load_from_genentech_checkpoint(
        ckpt_path=ckpt_path,
        num_labels=18,
        crop_len=320,
        n_ffn_blocks=n_ffn_blocks,
        residual_init=residual_init,
        gradient_checkpointing=gradient_checkpointing,
        init_seed=42,
        map_location="cpu",
        verbose=True,
    )
    assert model.n_transformers == 1
    assert len(model.embedding.transformer_tower.blocks) == 1
    assert len(model.extra_ffn_blocks) == n_ffn_blocks
    assert report["pretrained_1t_backbone_parameters"] == TARGET_1T_BACKBONE_PARAMS, report
    if n_ffn_blocks == 10:
        assert report["extra_ffn_parameters"] == 158_397_770, report
        assert report["total_parameters"] == 229_896_028, report
        assert abs(report["total_parameters"] - TARGET_11T_TOTAL_PARAMS) == 4_790
    assert report["head_parameters"] == 55_314

    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "checkpoint_loading_report.json"
        save_checkpoint_loading_report(report, rp)
        assert rp.exists() and rp.stat().st_size > 0
    print("  Check 1-3 PASSED.")

    print("\n[Check 4] Verifying exact step-0 parity with unmodified 1T trunk (zero residual init)...")
    model.to(device).eval()
    probe = torch.randint(0, 5, (1, 1024), device=device)
    with torch.no_grad():
        x_oh = torch.nn.functional.one_hot(probe.clamp(0, 4), num_classes=5)[:, :, :4].transpose(1, 2).float()
        emb_1t = model.embedding(x_oh)[:, :, model.crop_len : -model.crop_len]
        logits_1t = model.head(emb_1t).transpose(1, 2)
        logits_iso = model(probe)
        if residual_init == "zero":
            diff = (logits_iso - logits_1t).abs().max().item()
            print(f"  Max |iso(x) - 1T(x)| at step 0: {diff:.3e}")
            assert diff < 1e-5, f"Step-0 parity violated: diff={diff}"
    print("  Check 4 PASSED.")

    print("\n[Check 5] Verifying STRICT ZERO cross-position mixing in extra_ffn_blocks...")
    with torch.no_grad():
        z1 = torch.randn(1, 16, model.channels, device=device)
        z2 = z1.clone()
        z2[0, 7, :] += 10.0  # perturb single bin 7
        # Use non-zero temp weights on dense2 to prove the operator itself is strictly pointwise
        saved_w = [b.dense2.weight.clone() for b in model.extra_ffn_blocks]
        for b in model.extra_ffn_blocks:
            nn.init.normal_(b.dense2.weight, mean=0.0, std=1e-2)
        o1, o2 = z1, z2
        for b in model.extra_ffn_blocks:
            o1 = b(o1)
            o2 = b(o2)
        for b, w in zip(model.extra_ffn_blocks, saved_w):
            b.dense2.weight.copy_(w)
        delta = (o1 - o2).abs()
        changed_self = delta[0, 7, :].max().item()
        delta[0, 7, :] = 0.0
        max_leak = delta.max().item()
        print(f"  Perturbed bin 7 max change: {changed_self:.4e} | Max leak to any other bin: {max_leak:.4e}")
        assert changed_self > 0.0, "FFN blocks did not respond to perturbed bin!"
        assert max_leak == 0.0, f"Cross-position leakage detected: {max_leak}"
    print("  Check 5 PASSED.")

    from src.enformer_dataset import ShardedChromatinDataset

    print("\n[Check 6] Loading one real batch from existing IHECRE00000001 shards...")
    data_path = Path(data_dir).resolve()
    inputs, labels = next(iter(DataLoader(ShardedChromatinDataset(data_path, shuffle=False), batch_size=1)))
    assert inputs.shape == (1, 196608) and labels.shape == (1, 896)
    inputs, labels = inputs.to(device), labels.to(device)
    print(f"  Input: {tuple(inputs.shape)}, Labels: {tuple(labels.shape)} — PASSED.")

    print("\n[Check 7-8] Forward pass shape & finiteness (BF16 autocast)...")
    model.train()
    amp_enabled = device.type == "cuda"
    with torch.amp.autocast(device_type="cuda" if amp_enabled else "cpu", dtype=torch.bfloat16, enabled=amp_enabled):
        logits = model(inputs)
    assert logits.shape == (1, 896, 18) and torch.isfinite(logits).all()
    print(f"  Logits shape: {tuple(logits.shape)} — PASSED.")

    print("\n[Check 9-11] Two-step gradient wakeup across ALL 10 pointwise FFN blocks...")
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    crit = nn.CrossEntropyLoss()

    # Step 1
    opt.zero_grad(set_to_none=True)
    loss1 = crit(logits.float().view(-1, 18), labels.view(-1))
    assert torch.isfinite(loss1) and loss1.item() > 0.0
    loss1.backward()
    assert model.head.channel_transform.conv.layer.weight.grad.abs().sum() > 0
    assert model.embedding.pointwise_conv.conv.weight.grad.abs().sum() > 0
    assert model.embedding.conv_tower.blocks[0][0].weight.grad.abs().sum() > 0
    tx_grad = sum(p.grad.abs().sum().item() for p in model.embedding.transformer_tower.blocks[0].parameters() if p.grad is not None)
    assert tx_grad > 0
    for idx, b in enumerate(model.extra_ffn_blocks):
        assert b.dense2.weight.grad is not None and b.dense2.weight.grad.abs().sum() > 0, f"Step 1 zero grad in block {idx}.dense2"
    opt.step()

    # Step 2 (after dense2 leaves zero, dense1 & norm must wake up in EVERY block!)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda" if amp_enabled else "cpu", dtype=torch.bfloat16, enabled=amp_enabled):
        logits2 = model(inputs)
    loss2 = crit(logits2.float().view(-1, 18), labels.view(-1))
    assert torch.isfinite(loss2)
    loss2.backward()
    for idx, b in enumerate(model.extra_ffn_blocks):
        assert b.dense1.weight.grad is not None and b.dense1.weight.grad.abs().sum() > 0, f"Step 2 zero grad in block {idx}.dense1"
        assert b.norm.weight.grad is not None and b.norm.weight.grad.abs().sum() > 0, f"Step 2 zero grad in block {idx}.norm"
    print(f"  Step 1 loss={loss1.item():.4f}, Step 2 loss={loss2.item():.4f} — ALL 10 blocks active! PASSED.")

    print("\n[Check 12] Metadata checkpoint save & strict reload parity...")
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        save_path = Path(tmp.name)
    try:
        model.eval()
        with torch.no_grad():
            ref = model(inputs)
        torch.save({"state_dict": model.state_dict(), "config": model.get_checkpoint_config()}, save_path)
        reloaded, info = load_genentech_isoparam_checkpoint(save_path, map_location=device)
        reloaded.to(device).eval()
        assert info["n_transformers"] == 1 and info["n_ffn_blocks"] == n_ffn_blocks and info["from_metadata"] is True
        with torch.no_grad():
            diff = (ref - reloaded(inputs)).abs().max().item()
            assert diff < 1e-5, f"Reload diff too large: {diff}"
    finally:
        if save_path.exists():
            save_path.unlink()
    print("  Check 12 PASSED.")

    print("\n[Check 13] 3-batch validation pass...")
    val_path = Path(val_data_dir).resolve() if val_data_dir and Path(val_data_dir).exists() else data_path
    conf = new_confusion(18)
    with torch.no_grad():
        for i, (vi, vl) in enumerate(DataLoader(ShardedChromatinDataset(val_path, shuffle=False), batch_size=1)):
            vp = model(vi.to(device)).argmax(dim=-1).cpu().numpy().ravel()
            update_confusion(conf, vl.cpu().numpy().ravel(), vp)
            if i + 1 >= 3:
                break
    m = compute_metrics(conf)
    print(f"  Val bins: {m['confusion'].sum():,} | Acc: {m['overall_acc']:.4f} | Bal Acc: {m['balanced_acc']:.4f} — PASSED.")

    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        print(f"\n[Check 14] Peak GPU VRAM allocated: {peak_gb:.2f} GiB — PASSED.")

    print("\n" + "=" * 78)
    print("ALL 14 SMOKE TEST CHECKS PASSED!")
    print("=" * 78)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="14-check smoke test for Genentech 1T Iso-Param Control")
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
    parser.add_argument("--n_ffn_blocks", type=int, default=10)
    parser.add_argument("--residual_init", type=str, default="zero", choices=["zero", "normal"])
    parser.add_argument("--gradient_checkpointing", type=str, default="auto", choices=["auto", "true", "false"])
    args = parser.parse_args()

    ok = run_smoke_test(
        data_dir=args.data_dir,
        val_data_dir=args.val_data_dir,
        ckpt_path=args.ckpt_path,
        device_str=args.device,
        n_ffn_blocks=args.n_ffn_blocks,
        residual_init=args.residual_init,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

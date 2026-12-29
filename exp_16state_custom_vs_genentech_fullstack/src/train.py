"""Training script for UCLA Custom Enformer on Genentech 16-State Chromatin Annotations.

Preserves our custom model's architecture, optimization, and training methodology:
- 196,608 bp genomic sequence context
- EleutherAI/enformer-official-rough backbone
- Adapted 16-state linear classification head
- Class-weighted CrossEntropyLoss
- AdamW with linear warmup and cosine/linear decay
- Multi-step gradient accumulation
- Accelerate-backed mixed precision (fp16 / bf16)
- Validation balanced accuracy checkpoint selection
- Resumption support
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

# Add experiment root and src to sys.path
EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXPERIMENT_ROOT))

from src.dataset import (
    Interval16StateDataset,
    compute_16state_class_weights,
    load_state_mapping,
)
from src.model import CustomEnformer16State


def compute_eval_metrics(preds: np.ndarray, targets: np.ndarray, num_classes: int = 16) -> dict:
    """Compute overall and balanced classification metrics."""
    acc = float(np.mean(preds == targets))
    bal_acc = float(balanced_accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(targets, preds, average="weighted", zero_division=0))
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Custom Enformer on Genentech 16 States")
    parser.add_argument("--config", type=str, default=str(EXPERIMENT_ROOT / "config" / "config.json"))
    parser.add_argument("--train_intervals", type=str, default=None)
    parser.add_argument("--val_intervals", type=str, default=None)
    parser.add_argument("--genome_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--max_steps_per_epoch", type=int, default=None)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--val_batch_size", type=int, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=str(EXPERIMENT_ROOT / "checkpoints"))
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--log_file", type=str, default=str(EXPERIMENT_ROOT / "logs" / "training.log"))
    parser.add_argument("--summary_path", type=str, default=str(EXPERIMENT_ROOT / "results" / "training_summary.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # Load configuration
    with open(args.config) as f:
        cfg = json.load(f)

    train_path = args.train_intervals or str(EXPERIMENT_ROOT / cfg["data_paths"]["train_intervals"])
    val_path = args.val_intervals or str(EXPERIMENT_ROOT / cfg["data_paths"]["val_intervals"])
    genome_dir = args.genome_dir or str((Path(cfg["data_paths"]["genome_dir"]) if Path(cfg["data_paths"]["genome_dir"]).is_absolute() else (EXPERIMENT_ROOT.parent / "enformer_core_architecture" / cfg["data_paths"]["genome_dir"])))
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)

    # Initialize Accelerator
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[ddp_kwargs],
    )

    if accelerator.is_main_process:
        print("=" * 78)
        print("TRAINING UCLA CUSTOM ENFORMER ON GENENTECH 16-STATE FULL-STACK TASK")
        print("=" * 78)
        print(f"  Train intervals   : {train_path}")
        print(f"  Val intervals     : {val_path}")
        print(f"  Genome directory  : {genome_dir}")
        print(f"  Epochs            : {args.epochs}")
        print(f"  Micro-batch size  : {args.batch_size}")
        print(f"  Grad accumulation : {args.gradient_accumulation_steps}")
        print(f"  Effective batch   : {args.batch_size * args.gradient_accumulation_steps}")
        print(f"  Learning rate     : {args.lr}")
        print(f"  Warmup steps      : {args.warmup_steps}")
        print(f"  Max steps/epoch   : {args.max_steps_per_epoch or 'uncapped'}")
        print(f"  Max val samples   : {args.max_val_samples or 'all'}")
        print(f"  Save every steps  : {args.save_steps}")
        print(f"  Mixed precision   : {args.mixed_precision}")
        print(f"  Checkpoint dir    : {checkpoint_dir}")
        print("=" * 78, flush=True)

    # State mapping and class weights
    state_to_idx, idx_to_state = load_state_mapping(EXPERIMENT_ROOT / cfg["state_mapping_file"])
    num_classes = len(state_to_idx)

    # Compute class weights strictly on the training partition
    raw_weights = compute_16state_class_weights(
        train_path,
        num_classes=num_classes,
        state_to_idx=state_to_idx,
        method=cfg["training_params"].get("class_weight_method", "genentech"),
    )
    class_weights = raw_weights.to(accelerator.device, dtype=torch.float32)

    if accelerator.is_main_process:
        print(f"\nClass weights (computed from train split):")
        for i in range(num_classes):
            print(f"  {idx_to_state[i]:<10s} (idx {i:2d}): {float(class_weights[i]):.4f}")

    # Build model
    model = CustomEnformer16State(num_classes=num_classes)

    # Resume from checkpoint if requested
    start_epoch = 0
    resume_epoch_steps = 0
    global_step = 0
    best_val_bal_acc = 0.0
    train_state_file = None
    if args.resume_from and Path(args.resume_from).exists():
        if accelerator.is_main_process:
            print(f"\nResuming from checkpoint: {args.resume_from}", flush=True)
        model = CustomEnformer16State.load_checkpoint(args.resume_from, device=accelerator.device)
        meta_file = Path(args.resume_from).with_suffix(".meta.json")
        if meta_file.exists():
            with open(meta_file) as f:
                meta = json.load(f)
            if meta.get("completed_epoch", True):
                start_epoch = meta.get("epoch", 0) + 1
                resume_epoch_steps = 0
            else:
                start_epoch = meta.get("epoch", 0)
                resume_epoch_steps = meta.get("epoch_steps", 0)
            global_step = meta.get("global_step", 0)
            best_val_bal_acc = meta.get("best_val_bal_acc", 0.0)
        candidate_ts = Path(args.resume_from).with_suffix(".train_state.pt")
        if candidate_ts.exists():
            train_state_file = candidate_ts

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg["training_params"]["weight_decay"])
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Datasets and DataLoaders
    train_dataset = Interval16StateDataset(
        train_path,
        genome_dir=genome_dir,
        mode="custom_enformer",
        state_to_idx=state_to_idx,
        max_samples=args.max_train_samples,
    )
    val_dataset = Interval16StateDataset(
        val_path,
        genome_dir=genome_dir,
        mode="custom_enformer",
        state_to_idx=state_to_idx,
        max_samples=args.max_val_samples,
    )

    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    val_batch_size = args.val_batch_size or max(args.batch_size, 4)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    # LR Scheduler
    steps_per_epoch = max(1, len(train_loader) // args.gradient_accumulation_steps)
    if args.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = min(args.warmup_steps, max(1, total_opt_steps // 10))

    def _lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # Prepare with Accelerator
    model, optimizer, train_loader, val_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, lr_scheduler
    )

    if train_state_file is not None:
        ts = torch.load(train_state_file, map_location="cpu", weights_only=False)
        if "optimizer" in ts:
            optimizer.load_state_dict(ts["optimizer"])
        if "lr_scheduler" in ts:
            lr_scheduler.load_state_dict(ts["lr_scheduler"])

    if start_epoch >= args.epochs:
        if accelerator.is_main_process:
            print(f"\nCheckpoint already completed epoch {start_epoch}/{args.epochs}; nothing left to train.", flush=True)
        return

    def _save_last_checkpoint(epoch_idx: int, ep_steps: int, completed_epoch: bool, metadata: dict) -> None:
        last_path = checkpoint_dir / "last.ckpt"
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_checkpoint(last_path, metadata=metadata)
        meta_path = last_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps({
            "epoch": epoch_idx,
            "epoch_steps": ep_steps,
            "global_step": global_step,
            "best_val_bal_acc": best_val_bal_acc,
            "completed_epoch": completed_epoch,
            **metadata,
        }, indent=2))
        torch.save({
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
        }, last_path.with_suffix(".train_state.pt"))

    # Training Loop
    training_history = []

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        valid_loss_sum = 0.0
        valid_loss_count = 0
        nan_loss_count = 0
        t0 = time.time()

        if accelerator.is_main_process:
            print(f"\n--- Epoch {epoch + 1}/{args.epochs} ---", flush=True)

        epoch_steps = resume_epoch_steps if epoch == start_epoch else 0
        resume_epoch_steps = 0

        for step, (inputs, targets) in enumerate(train_loader):
            if args.max_steps_per_epoch and epoch_steps >= args.max_steps_per_epoch:
                if accelerator.is_main_process:
                    print(f"  Reached max_steps_per_epoch ({args.max_steps_per_epoch}); ending epoch early.", flush=True)
                break

            with accelerator.accumulate(model):
                with accelerator.autocast():
                    unwrapped_model = accelerator.unwrap_model(model)
                    binned_logits = model(inputs)  # [B, 896, 16]
                    interval_logits = binned_logits[:, unwrapped_model.interval_bin_start:unwrapped_model.interval_bin_end, :].mean(dim=1)  # [B, 16]
                    loss = criterion(interval_logits, targets)

                accelerator.backward(loss)

                if accelerator.sync_gradients and args.grad_clip_norm is not None:
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                loss_val = loss.item()
                if math.isfinite(loss_val):
                    epoch_loss += loss_val
                    valid_loss_sum += loss_val
                    valid_loss_count += 1
                else:
                    nan_loss_count += 1

            if accelerator.sync_gradients:
                global_step += 1
                epoch_steps += 1
                if global_step % 50 == 0 and accelerator.is_main_process:
                    avg_loss = (valid_loss_sum / valid_loss_count) if valid_loss_count > 0 else float("nan")
                    current_lr = lr_scheduler.get_last_lr()[0]
                    nan_note = f" | NaN microbatches: {nan_loss_count}" if nan_loss_count > 0 else ""
                    print(f"  Step {global_step:5d} | Avg Loss: {avg_loss:.4f} | LR: {current_lr:.2e}{nan_note}", flush=True)
                    valid_loss_sum = 0.0
                    valid_loss_count = 0
                    nan_loss_count = 0

                if args.save_steps and args.save_steps > 0 and (global_step % args.save_steps == 0) and accelerator.is_main_process:
                    _save_last_checkpoint(epoch, epoch_steps, completed_epoch=False, metadata={"step": global_step})
                    print(f"  [Checkpoint] Saved periodic state at global step {global_step}", flush=True)

                if args.max_steps_per_epoch and epoch_steps >= args.max_steps_per_epoch:
                    if accelerator.is_main_process:
                        print(f"  Reached max_steps_per_epoch ({args.max_steps_per_epoch}); ending epoch early.", flush=True)
                    break

        # Epoch Validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []

        if accelerator.is_main_process:
            print(f"\nRunning validation for epoch {epoch + 1} ({len(val_dataset):,} intervals)...", flush=True)

        with torch.no_grad():
            for inputs, targets in val_loader:
                # Avoid FP16 autocast overflow during unscaled validation; run FP32 when trainer uses fp16.
                val_ctx = (
                    torch.amp.autocast("cuda", enabled=False)
                    if accelerator.mixed_precision == "fp16"
                    else accelerator.autocast()
                )
                with val_ctx:
                    unwrapped_model = accelerator.unwrap_model(model)
                    binned_logits = model(inputs)
                    interval_logits = binned_logits[:, unwrapped_model.interval_bin_start:unwrapped_model.interval_bin_end, :].mean(dim=1)
                    loss = criterion(interval_logits, targets)
                val_loss += loss.item()

                preds = interval_logits.argmax(dim=-1)
                val_preds.extend(preds.cpu().numpy().tolist())
                val_targets.extend(targets.cpu().numpy().tolist())

        val_preds_arr = np.array(val_preds)
        val_targets_arr = np.array(val_targets)
        val_metrics = compute_eval_metrics(val_preds_arr, val_targets_arr, num_classes=num_classes)
        avg_val_loss = val_loss / max(1, len(val_loader))
        val_metrics["val_loss"] = avg_val_loss
        val_metrics["epoch"] = epoch + 1
        val_metrics["epoch_time_s"] = time.time() - t0

        if accelerator.is_main_process:
            print(f"Epoch {epoch + 1} Summary:")
            print(f"  Val Loss         : {val_metrics['val_loss']:.4f}")
            print(f"  Val Accuracy     : {val_metrics['accuracy']:.4f}")
            print(f"  Val Balanced Acc : {val_metrics['balanced_accuracy']:.4f}")
            print(f"  Val Macro-F1     : {val_metrics['macro_f1']:.4f}")
            print(f"  Elapsed Time     : {val_metrics['epoch_time_s']:.1f}s", flush=True)

            training_history.append(val_metrics)

            # Checkpoint selection: save best model based on validation balanced accuracy
            if val_metrics["balanced_accuracy"] > best_val_bal_acc:
                best_val_bal_acc = val_metrics["balanced_accuracy"]
                best_path = checkpoint_dir / "best.ckpt"
                unwrapped_model = accelerator.unwrap_model(model)
                unwrapped_model.save_checkpoint(best_path, metadata=val_metrics)
                meta_path = checkpoint_dir / "best.best.json"
                meta_path.write_text(json.dumps(val_metrics, indent=2))
                print(f"  >>> New best validation balanced accuracy: {best_val_bal_acc:.4f}! Saved to {best_path}", flush=True)

            # Save last checkpoint
            _save_last_checkpoint(epoch, epoch_steps, completed_epoch=True, metadata=val_metrics)

    # Save training history
    if accelerator.is_main_process:
        history_path = Path(args.summary_path)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps({
            "history": training_history,
            "best_val_balanced_acc": best_val_bal_acc,
            "total_steps": global_step,
            "final_epoch": args.epochs,
        }, indent=2))
        print(f"\nTraining complete. Summary saved to {history_path}")


if __name__ == "__main__":
    main()

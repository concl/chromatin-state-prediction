#!/usr/bin/env python3
"""Fine-tune the Genentech 1T Iso-Parameter Control (~229.9M active params, n_transformers=1).

Matches `ablation_18state_genentech_1t_to_11t_scratch/scripts/finetune_genentech.py`
in every experimental control: shards, raw class weights, AdamW, LR=5e-5, warmup=100,
epochs=3, batch_size=1, grad_accum=10, seed=42, bf16, and balanced_acc selection.
"""

from __future__ import annotations

import argparse
import atexit
import datetime
import faulthandler
import json
import os
import signal
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from dotenv import load_dotenv
from huggingface_hub import login
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.enformer_trainer import EnformerTrainer
from src.genentech_iso_param_model import (
    Genentech1TIsoParamModel,
    add_isoparam_args,
    format_isoparam_summary,
    save_checkpoint_loading_report,
)


class _DirectLogStream:
    def __init__(self, stream, handle):
        self._stream = stream
        self._handle = handle

    def write(self, data):
        for target in (self._stream, self._handle):
            try:
                target.write(data)
                target.flush()
            except Exception:
                pass
        return len(data)

    def flush(self):
        for target in (self._stream, self._handle):
            try:
                target.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    def fileno(self):
        return self._handle.fileno()


def _install_direct_log(path: str | Path):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a", buffering=1, encoding="utf-8", errors="replace")
    except Exception as exc:
        print(f"WARNING: could not open --log_file {path}: {exc}", file=sys.stderr)
        return None
    sys.stdout = _DirectLogStream(sys.stdout, handle)
    sys.stderr = _DirectLogStream(sys.stderr, handle)
    try:
        faulthandler.enable(file=handle, all_threads=True)
        for sig in (signal.SIGTERM, signal.SIGABRT, signal.SIGUSR1):
            try:
                faulthandler.register(sig, file=handle, all_threads=True, chain=True)
            except Exception:
                pass
    except Exception:
        pass
    atexit.register(lambda: handle.write(f"[direct-log] exiting {datetime.datetime.now()}\n") and handle.flush())
    return handle


def save_environment_metadata(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    env_info = {
        "timestamp": datetime.datetime.now().isoformat(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    try:
        import grelu
        env_info["grelu_version"] = getattr(grelu, "__version__", "unknown")
    except ImportError:
        env_info["grelu_version"] = "missing"
    path.write_text(json.dumps(env_info, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Genentech 1T Iso-Parameter Control (~229.9M)")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--val_data_dir", type=str, default=None)
    parser.add_argument("--raw_data_dir", type=str, default=None)
    parser.add_argument("--weight_source", type=str, default="raw", choices=["raw", "stratified"])
    parser.add_argument("--genentech_ckpt_path", type=str, default=None)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=10)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--max_steps_per_epoch", type=int, default=0)

    add_isoparam_args(parser)

    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--best_model_path", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--metadata_dir", type=str, default="metadata")
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--num_checkpoints_to_keep", type=int, default=3)
    parser.add_argument("--log_file", type=str, default=None)

    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--shuffle_shards", action="store_true")
    parser.add_argument("--shuffle_buffer_size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--select_by", type=str, default="balanced_acc", choices=["balanced_acc", "macro_recall", "val_loss"])
    parser.add_argument("--val_max_windows", type=int, default=0)
    args = parser.parse_args()

    if args.weight_source == "raw" and not args.raw_data_dir:
        parser.error("--weight_source raw requires --raw_data_dir")

    _direct_log_handle = _install_direct_log(args.log_file) if args.log_file else None
    load_dotenv()
    hf_token = os.getenv("HUGGINGFACE_API_KEY")
    if hf_token:
        login(token=hf_token)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[ddp_kwargs],
    )

    base = Path.cwd()
    train_path = Path(args.data_dir) if Path(args.data_dir).is_absolute() else (base / args.data_dir).resolve()
    weight_path = (
        (Path(args.raw_data_dir) if Path(args.raw_data_dir).is_absolute() else (base / args.raw_data_dir).resolve())
        if args.weight_source == "raw"
        else train_path
    )
    output_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else (base / args.output_dir).resolve()
    best_model_path = (
        (Path(args.best_model_path) if Path(args.best_model_path).is_absolute() else (base / args.best_model_path).resolve())
        if args.best_model_path
        else output_dir.with_name(output_dir.stem + "_best.pt")
    )
    checkpoint_dir = Path(args.checkpoint_dir) if Path(args.checkpoint_dir).is_absolute() else (base / args.checkpoint_dir).resolve()
    metadata_dir = Path(args.metadata_dir) if Path(args.metadata_dir).is_absolute() else (base / args.metadata_dir).resolve()
    metadata_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model, transfer_report = Genentech1TIsoParamModel.load_from_genentech_checkpoint(
        ckpt_path=args.genentech_ckpt_path,
        num_labels=18,
        crop_len=320,
        n_ffn_blocks=args.n_ffn_blocks,
        ffn_hidden_dim=args.ffn_hidden_dim,
        residual_init=args.residual_init,
        gradient_checkpointing=args.gradient_checkpointing,
        init_seed=args.seed,
        map_location="cpu",
        verbose=accelerator.is_main_process,
    )
    param_summary = model.parameter_summary()

    if accelerator.is_main_process:
        for line in format_isoparam_summary(param_summary, model.n_ffn_blocks, model.ffn_hidden_dim):
            print(line)
        print(f"Hyperparameters: epochs={args.epochs}, bs={args.batch_size}, accum={args.gradient_accumulation_steps}, lr={args.lr}, warmup={args.warmup_steps}, seed={args.seed}, mp={args.mixed_precision}, select_by={args.select_by}")
        save_checkpoint_loading_report(transfer_report, metadata_dir / "checkpoint_loading_report.json")
        save_environment_metadata(metadata_dir / "environment.json")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    from src.enformer_dataset import ShardedChromatinDataset

    train_dataset = ShardedChromatinDataset(
        train_path,
        shuffle=args.shuffle_shards,
        shuffle_buffer_size=args.shuffle_buffer_size,
        seed=args.seed,
    )
    dataloader_kwargs = dict(batch_size=args.batch_size, pin_memory=torch.cuda.is_available())
    if args.num_workers > 0:
        dataloader_kwargs.update(
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            persistent_workers=not args.shuffle_shards,
        )
    train_dataloader = DataLoader(train_dataset, **dataloader_kwargs)

    val_dataloader = None
    if args.val_data_dir:
        val_path = Path(args.val_data_dir) if Path(args.val_data_dir).is_absolute() else (base / args.val_data_dir).resolve()
        val_dataloader = DataLoader(ShardedChromatinDataset(val_path, shuffle=False, seed=args.seed), **dataloader_kwargs)

    if args.max_steps_per_epoch > 0:
        optimizer_steps_per_epoch = args.max_steps_per_epoch
    else:
        optimizer_steps_per_epoch = max(1, len(train_dataloader) // args.gradient_accumulation_steps)
    total_optimizer_steps = max(1, optimizer_steps_per_epoch * args.epochs)
    warmup_steps = min(args.warmup_steps, total_optimizer_steps)

    def _lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        remaining = total_optimizer_steps - current_step
        return max(0.0, remaining / max(1, total_optimizer_steps - warmup_steps))

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    if val_dataloader is not None:
        model, optimizer, train_dataloader, val_dataloader, lr_scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, val_dataloader, lr_scheduler
        )
    else:
        model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, lr_scheduler
        )

    raw_weights = ShardedChromatinDataset.compute_class_weights(weight_path, num_labels=18)
    weights = raw_weights.to(accelerator.device, dtype=torch.float32)
    if accelerator.is_main_process:
        print(f"Class weights ({args.weight_source}, from {weight_path}): {weights}")
    criterion = nn.CrossEntropyLoss(weight=weights)

    trainer = EnformerTrainer(
        model,
        optimizer,
        criterion,
        accelerator,
        checkpoint_dir=checkpoint_dir,
        save_every=args.save_every,
        num_checkpoints_to_keep=args.num_checkpoints_to_keep,
        lr_scheduler=lr_scheduler,
        max_steps_per_epoch=args.max_steps_per_epoch if args.max_steps_per_epoch > 0 else None,
        deterministic=args.deterministic,
        select_by=args.select_by,
        best_model_path=best_model_path,
        max_val_windows=args.val_max_windows if args.val_max_windows > 0 else None,
    )

    summary = trainer.train(train_dataloader, val_dataloader, epochs=args.epochs)

    if accelerator.is_main_process:
        trainer.save_model(output_dir)
        summary_payload = {
            "model_type": "Genentech1TIsoParamModel",
            "n_transformers": 1,
            "n_ffn_blocks": model.n_ffn_blocks,
            "ffn_hidden_dim": model.ffn_hidden_dim,
            "residual_init": model.residual_init,
            "config": vars(args),
            "train_data_dir": str(train_path),
            "class_weight_dir": str(weight_path),
            "class_weights": [float(w) for w in raw_weights],
            "parameter_summary": param_summary,
            **summary,
        }
        summary_path = output_dir.with_suffix(".train_summary.json")
        summary_path.write_text(json.dumps(summary_payload, indent=2, default=str))
        (metadata_dir / "training_summary.json").write_text(json.dumps(summary_payload, indent=2, default=str))
        print(f"Training summary saved to {summary_path}")
        print("Genentech 1T Iso-Parameter Control fine-tuning complete.")


if __name__ == "__main__":
    main()

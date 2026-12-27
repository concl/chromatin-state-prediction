#!/usr/bin/env python3
"""Fine-tune Expanded Genentech Pretrained Enformer (1 -> 11 Transformer Layers).

Preserves Genentech's pretrained conv tower, transformer block 0, and pointwise
projection from `Genentech/human-chromhmm-fullstack-model`, expands the transformer
tower from 1 layer to N layers (default 11), adapts the head to 18 classes, and
trains on the exact same sharded dataset, splits, and hyperparameters as baseline.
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

from genentech_11tx_ablation.genentech_model import (
    GenentechEnformerForSequenceClassification,
    GenentechWarmupTrainer,
    add_genentech_expansion_args,
    format_genentech_parameter_summary,
    save_checkpoint_loading_report,
)


class _DirectLogStream:
    """Duplicate a stdio stream into a file owned directly by this process."""

    def __init__(self, stream, handle):
        self._stream = stream
        self._handle = handle

    def write(self, data):
        try:
            self._stream.write(data)
            self._stream.flush()
        except Exception:
            pass
        try:
            self._handle.write(data)
            self._handle.flush()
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
    """Tee stdout/stderr into path and arm native fault handlers."""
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

    def _note_exit():
        try:
            handle.write(
                f"[direct-log] process exiting at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            handle.flush()
        except Exception:
            pass

    atexit.register(_note_exit)
    return handle


def save_environment_metadata(path: Path) -> None:
    """Save hardware, CUDA, and library version details."""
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
    parser = argparse.ArgumentParser(
        description="Fine-tune Expanded Genentech Pretrained Enformer (1 -> 11 Transformer Layers)"
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Training parquet shards directory")
    parser.add_argument("--val_data_dir", type=str, default=None, help="Validation parquet shards directory")
    parser.add_argument("--raw_data_dir", type=str, default=None, help="Unstratified train shards for class weights")
    parser.add_argument("--weight_source", type=str, default="raw", choices=["raw", "stratified"])
    parser.add_argument(
        "--genentech_ckpt_path", type=str, default=None,
        help="Path to Genentech pretrained model.ckpt (auto-detected/downloaded if omitted)",
    )

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=10)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--max_steps_per_epoch", type=int, default=0)

    # Optional stability controls for expanded layers
    parser.add_argument(
        "--warmup_freeze_epochs", type=int, default=0,
        help="Optional epochs to freeze pretrained backbone (conv + layer 0 + pointwise) while "
             "warming up new transformer layers 1..N-1 + head (default: 0 = train end-to-end).",
    )
    parser.add_argument(
        "--new_layers_lr", type=float, default=None,
        help="Optional explicit LR for new transformer layers 1..N-1 + head (overrides --new_layers_lr_mult).",
    )
    parser.add_argument(
        "--new_layers_lr_mult", type=float, default=1.0,
        help="LR multiplier for new transformer layers 1..N-1 + head relative to --lr (default: 1.0).",
    )

    add_genentech_expansion_args(parser, default_num_layers=11)

    parser.add_argument(
        "--output_dir", type=str,
        default="genentech_11tx_ablation/checkpoints_IHECRE00000001_11tx/genentech_IHECRE00000001_11tx_raw_final.pt",
    )
    parser.add_argument("--best_model_path", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default="genentech_11tx_ablation/checkpoints_IHECRE00000001_11tx")
    parser.add_argument("--metadata_dir", type=str, default="genentech_11tx_ablation/metadata_IHECRE00000001")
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

    parser.add_argument(
        "--select_by", type=str, default="balanced_acc",
        choices=["balanced_acc", "macro_recall", "val_loss"],
    )
    parser.add_argument("--val_max_windows", type=int, default=0)

    args = parser.parse_args()

    if args.weight_source == "raw" and not args.raw_data_dir:
        parser.error("--weight_source raw requires --raw_data_dir")
    if args.num_transformer_layers is not None and args.num_transformer_layers < 1:
        parser.error("--num_transformer_layers must be >= 1")
    if args.warmup_freeze_epochs < 0:
        parser.error("--warmup_freeze_epochs must be >= 0")

    effective_new_layers_lr = (
        float(args.new_layers_lr)
        if args.new_layers_lr is not None
        else float(args.lr) * float(args.new_layers_lr_mult)
    )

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
    train_path = (base / args.data_dir).resolve() if not Path(args.data_dir).is_absolute() else Path(args.data_dir)
    weight_path = (
        (base / args.raw_data_dir).resolve()
        if args.weight_source == "raw" and not Path(args.raw_data_dir).is_absolute()
        else Path(args.raw_data_dir) if args.weight_source == "raw"
        else train_path
    )
    output_dir = (base / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    best_model_path = (
        (base / args.best_model_path).resolve()
        if args.best_model_path and not Path(args.best_model_path).is_absolute()
        else Path(args.best_model_path) if args.best_model_path
        else output_dir.with_name(output_dir.stem + "_best.pt")
    )
    checkpoint_dir = (base / args.checkpoint_dir).resolve() if not Path(args.checkpoint_dir).is_absolute() else Path(args.checkpoint_dir)
    metadata_dir = (base / args.metadata_dir).resolve() if not Path(args.metadata_dir).is_absolute() else Path(args.metadata_dir)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if accelerator.is_main_process:
        windows_per_step = args.batch_size * args.gradient_accumulation_steps
        print("=" * 78)
        print("genentech_11tx_ablation/finetune_genentech.py configuration")
        print("=" * 78)
        for key, value in [
            ("model architecture", f"Genentech Pretrained Enformer ({args.num_transformer_layers}T, 18-class head)"),
            ("pretrained checkpoint", args.genentech_ckpt_path or "Genentech/human-chromhmm-fullstack-model"),
            ("num_transformer_layers", args.num_transformer_layers),
            ("init_strategy", args.init_strategy),
            ("gradient_checkpointing", args.gradient_checkpointing),
            ("warmup_freeze_epochs", args.warmup_freeze_epochs),
            ("base lr (backbone)", args.lr),
            ("new_layers lr (1..N-1 + head)", effective_new_layers_lr),
            ("train data_dir", str(train_path)),
            ("val_data_dir", str(args.val_data_dir) if args.val_data_dir else "(none)"),
            ("epochs", args.epochs),
            ("batch_size", args.batch_size),
            ("gradient_accumulation_steps", args.gradient_accumulation_steps),
            ("windows per optimizer step", windows_per_step),
            ("max_steps_per_epoch", args.max_steps_per_epoch or "(uncapped)"),
            ("shuffle_shards", args.shuffle_shards),
            ("shuffle_buffer_size", args.shuffle_buffer_size),
            ("seed", args.seed),
            ("warmup_steps", args.warmup_steps),
            ("mixed_precision", args.mixed_precision),
            ("deterministic", args.deterministic),
            ("select_by", args.select_by),
            ("weight_source", args.weight_source),
            ("class weights from", str(weight_path)),
            ("output_dir (final)", str(output_dir)),
            ("best_model_path", str(best_model_path)),
            ("checkpoint_dir", str(checkpoint_dir)),
            ("metadata_dir", str(metadata_dir)),
        ]:
            print(f"  {key:<32s}: {value}")
        print("=" * 78)
        print()

    model, transfer_report = GenentechEnformerForSequenceClassification.load_from_genentech_checkpoint(
        ckpt_path=args.genentech_ckpt_path,
        num_labels=18,
        crop_len=320,
        num_transformer_layers=args.num_transformer_layers,
        init_strategy=args.init_strategy,
        gradient_checkpointing=args.gradient_checkpointing,
        init_seed=args.seed,
        map_location="cpu",
        verbose=accelerator.is_main_process,
    )
    param_summary = model.parameter_summary()

    if accelerator.is_main_process:
        for line in format_genentech_parameter_summary(param_summary, model.n_transformers):
            print(line)
        print(
            f"\nParameter Capacity Jump vs Genentech 1T Baseline: "
            f"71,442,944 (71.44M) backbone -> {param_summary['backbone_parameters']:,} "
            f"({param_summary['backbone_parameters'] / 1e6:.2f}M) backbone | "
            f"71,498,258 (71.50M) total -> {param_summary['total_parameters']:,} "
            f"({param_summary['total_parameters'] / 1e6:.2f}M) total\n"
        )
        save_checkpoint_loading_report(transfer_report, metadata_dir / "checkpoint_loading_report.json")
        save_environment_metadata(metadata_dir / "environment.json")

    backbone_params = model.pretrained_backbone_parameters()
    new_params = model.new_capacity_parameters()
    param_groups = [{"params": backbone_params, "lr": args.lr}]
    if new_params:
        param_groups.append({"params": new_params, "lr": effective_new_layers_lr})
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    from templates.enformer_dataset import ShardedChromatinDataset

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
        val_path = (base / args.val_data_dir).resolve() if not Path(args.val_data_dir).is_absolute() else Path(args.val_data_dir)
        val_dataset = ShardedChromatinDataset(val_path, shuffle=False, seed=args.seed)
        val_dataloader = DataLoader(val_dataset, **dataloader_kwargs)

    if args.max_steps_per_epoch > 0:
        optimizer_steps_per_epoch = args.max_steps_per_epoch
    else:
        micro_batches_per_epoch = len(train_dataloader)
        optimizer_steps_per_epoch = max(1, micro_batches_per_epoch // args.gradient_accumulation_steps)
    total_optimizer_steps = max(1, optimizer_steps_per_epoch * args.epochs)
    warmup_steps = min(args.warmup_steps, total_optimizer_steps)

    def _lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        remaining = total_optimizer_steps - current_step
        denom = max(1, total_optimizer_steps - warmup_steps)
        return max(0.0, remaining / denom)

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    if val_dataloader:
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

    trainer = GenentechWarmupTrainer.build(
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
        warmup_freeze_epochs=args.warmup_freeze_epochs,
    )

    summary = trainer.train(train_dataloader, val_dataloader, epochs=args.epochs)

    if accelerator.is_main_process:
        trainer.save_model(output_dir)
        summary_path = output_dir.with_suffix(".train_summary.json")
        summary_payload = {
            "model_type": "GenentechEnformerForSequenceClassification",
            "num_transformer_layers": model.n_transformers,
            "init_strategy": model.init_strategy,
            "effective_new_layers_lr": effective_new_layers_lr,
            "config": vars(args),
            "train_data_dir": str(train_path),
            "class_weight_dir": str(weight_path),
            "class_weights": [float(w) for w in raw_weights],
            "parameter_summary": param_summary,
            "pretrained_transfer_summary": {
                "baseline_1t_backbone_parameters": transfer_report["baseline_1t_backbone_parameters"],
                "backbone_parameters": transfer_report["backbone_parameters"],
                "added_transformer_parameters": transfer_report["added_transformer_parameters"],
                "head_parameters": transfer_report["head_parameters"],
                "total_parameters": transfer_report["total_parameters"],
                "retained_pct": transfer_report["pretrained_parameter_retained_pct"],
            },
            **summary,
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2, default=str))
        (metadata_dir / "training_summary.json").write_text(json.dumps(summary_payload, indent=2, default=str))
        print(f"Training summary saved to {summary_path}")
        print("Expanded Genentech Enformer fine-tuning complete.")


if __name__ == "__main__":
    main()

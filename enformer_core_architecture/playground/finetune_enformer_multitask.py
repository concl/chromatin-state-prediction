#!/usr/bin/env python3
"""Fine-tune one shared Enformer trunk across several cell types at once.

Stage 2 replacement for multi-cell-type runs. Stages 1, 1b, 3b, 4 and 5 stay
per-cell-type: shards and stratified samples are still built per cell type, and
evaluation/inference still produce one set of numbers and one prediction track
per cell type.

The single-cell-type entrypoint (``finetune_enformer.py``) is unchanged and
still works -- this script is the ``num_cell_types > 1`` case, not a
replacement for it.

Usage (two-cell-type pilot):

    python playground/finetune_enformer_multitask.py \
        --cell_type IHECRE00000002=/abs/shared_data/binned_dataframe_IHECRE00000002/train_shards_stratified \
        --cell_type IHECRE00000004=/abs/shared_data/binned_dataframe_IHECRE00000004/train_shards_stratified \
        --val_dir IHECRE00000002=/abs/shared_data/binned_dataframe_IHECRE00000002/valid_shards \
        --val_dir IHECRE00000004=/abs/shared_data/binned_dataframe_IHECRE00000004/valid_shards \
        --raw_train_dir IHECRE00000002=/abs/shared_data/binned_dataframe_IHECRE00000002/train_shards \
        --raw_train_dir IHECRE00000004=/abs/shared_data/binned_dataframe_IHECRE00000004/train_shards \
        --epochs 3 \
        --output_dir /abs/playground/multitask_pilot \
        --export_monolithic

Checkpoints are written as one shared ``trunk.pt`` plus a small
``head_<TAG>.pt`` per cell type (see architecture/enformer_multitask.py). With
``--export_monolithic`` each save additionally writes a single-file
``enformer_<TAG>.pt`` so the existing per-cell-type Stage 3/3b/4 path can
consume the result unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from dotenv import load_dotenv
from huggingface_hub import login
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from architecture.enformer_dataset import (
    MultiCellTypeChromatinDataset,
    ShardedChromatinDataset,
)
from architecture.enformer_multitask import (
    CONDITIONING_MODES,
    EnformerMultiCellType,
    MultiTaskEnformerTrainer,
)
from architecture.enformer_trainer import (
    add_transformer_ablation_args,
    format_parameter_summary,
    resolve_num_transformer_layers,
)


def _parse_mapping(values, flag_name: str) -> dict:
    """Parse repeated ``TAG=PATH`` arguments into an ordered dict."""
    mapping = {}
    for item in values or []:
        if "=" not in item:
            raise SystemExit(f"ERROR: {flag_name} expects TAG=PATH, got: {item!r}")
        tag, path = item.split("=", 1)
        tag = tag.strip()
        if not tag or not path:
            raise SystemExit(f"ERROR: {flag_name} expects TAG=PATH, got: {item!r}")
        if tag in mapping:
            raise SystemExit(f"ERROR: {flag_name} given twice for tag {tag!r}")
        mapping[tag] = Path(path).resolve()
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multitask fine-tuning: shared Enformer trunk, per-cell-type heads"
    )
    parser.add_argument(
        "--cell_type", action="append", required=True, metavar="TAG=TRAIN_SHARDS_DIR",
        help="Repeatable. Cell-type tag and its training shard directory "
             "(normally that cell type's stratified sample).",
    )
    parser.add_argument(
        "--val_dir", action="append", metavar="TAG=VALID_SHARDS_DIR",
        help="Repeatable. Cell-type tag and its validation shard directory. "
             "These are the untouched, full-distribution valid splits.",
    )
    parser.add_argument(
        "--raw_train_dir", action="append", metavar="TAG=TRAIN_SHARDS_DIR",
        help="Repeatable. Full (unstratified) train shards per cell type, used "
             "only when --weight_source raw.",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory (not a file) for the final shared trunk + heads.",
    )
    parser.add_argument("--best_dir", type=str, default=None,
                        help="Directory for the best epoch's checkpoint set "
                             "(default: <output_dir>/best)")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Directory for periodic rotating checkpoints "
                             "(default: <output_dir>/checkpoints)")
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--num_checkpoints_to_keep", type=int, default=3)
    parser.add_argument(
        "--export_monolithic", action="store_true",
        help="Also write a single-file enformer_<TAG>.pt per cell type at each "
             "save, so the existing per-cell-type Stage 3/3b/4 pipeline can "
             "consume the result without knowing about split checkpoints.",
    )
    parser.add_argument(
        "--export_dir", type=str, default=None,
        help="Where --export_monolithic writes its per-cell-type files "
             "(default: alongside the other playground checkpoints).",
    )
    parser.add_argument(
        "--conditioning_mode", type=str, default="heads", choices=list(CONDITIONING_MODES),
        help="'heads' (default): one Linear head per cell type in a ModuleDict. "
             "'embedding': documented follow-up (learned cell-type embedding "
             "before a single shared head); not implemented on this pass.",
    )
    parser.add_argument(
        "--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"],
        help="Use 'fp16' on V100 (no bf16 Tensor Core support).",
    )
    parser.add_argument("--gradient_accumulation_steps", type=int, default=10)
    parser.add_argument("--max_steps_per_epoch", type=int, default=0)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument(
        "--shuffle_buffer_size", type=int, default=4000,
        help="Streaming shuffle buffer size. This is what actually interleaves "
             "cell types within the stream, so it should comfortably exceed a "
             "single shard's row count.",
    )
    parser.add_argument(
        "--no_shuffle", action="store_true",
        help="Disable per-epoch shard/row shuffling (debugging only -- the "
             "whole point of the multitask stream is that it is interleaved).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--select_by", type=str, default="balanced_acc",
        choices=["balanced_acc", "macro_recall", "val_loss"],
        help="Checkpoint selection metric, averaged across cell types.",
    )
    parser.add_argument("--val_max_windows", type=int, default=0)
    parser.add_argument(
        "--weight_source", type=str, default="stratified",
        choices=["stratified", "raw"],
        help="Where each cell type's class weights come from: its own "
             "--cell_type directory ('stratified') or its --raw_train_dir "
             "('raw', the true genome-wide prior).",
    )
    add_transformer_ablation_args(parser)
    args = parser.parse_args()

    num_transformer_layers = resolve_num_transformer_layers(args, parser)

    train_dirs = _parse_mapping(args.cell_type, "--cell_type")
    val_dirs = _parse_mapping(args.val_dir, "--val_dir")
    raw_dirs = _parse_mapping(args.raw_train_dir, "--raw_train_dir")
    tags = list(train_dirs.keys())

    if len(tags) < 1:
        parser.error("at least one --cell_type is required")
    unknown_val = set(val_dirs) - set(tags)
    if unknown_val:
        parser.error(f"--val_dir given for unknown cell type(s): {sorted(unknown_val)}")
    if args.weight_source == "raw":
        missing = [t for t in tags if t not in raw_dirs]
        if missing:
            parser.error(
                f"--weight_source raw requires --raw_train_dir for every cell type; "
                f"missing: {missing}"
            )

    shuffle = not args.no_shuffle
    output_dir = Path(args.output_dir).resolve()
    best_dir = Path(args.best_dir).resolve() if args.best_dir else output_dir / "best"
    checkpoint_dir = (
        Path(args.checkpoint_dir).resolve() if args.checkpoint_dir
        else output_dir / "checkpoints"
    )
    export_dir = Path(args.export_dir).resolve() if args.export_dir else output_dir
    # Named to match run_pipeline.sh's per-cell-type convention exactly:
    # it looks for enformer_<TAG>_raw_final.pt and enformer_<TAG>_raw_final_best.pt
    # (the trainer appends "_best" for the best-epoch save), so a multitask run
    # can be handed straight to `run_pipeline.sh --tag <TAG> --from-stage 3`.
    export_map = (
        {tag: export_dir / f"enformer_{tag}_raw_final.pt" for tag in tags}
        if args.export_monolithic else {}
    )

    # ----- Auth -----
    load_dotenv()
    hf_token = os.getenv("HUGGINGFACE_API_KEY")
    if hf_token:
        login(token=hf_token)

    # ----- Accelerator -----
    # find_unused_parameters is required here, not merely defensive: on any
    # given step only one cell type's head participates in the forward pass, so
    # every other head's parameters are legitimately unused and DDP would
    # otherwise error.
    #
    # Caveat for multi-GPU: with num_processes > 1, different ranks can draw
    # different cell types within the same optimizer step, so the set of
    # participating head parameters differs per rank. find_unused_parameters
    # is designed for exactly this, but this path has only been exercised
    # single-process (which is how the pilot runs). Validate a short
    # multi-process run before relying on it.
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[ddp_kwargs],
    )

    # ----- Datasets -----
    train_dataset = MultiCellTypeChromatinDataset(
        train_dirs,
        shuffle=shuffle,
        shuffle_buffer_size=args.shuffle_buffer_size,
        seed=args.seed,
    )

    dataloader_kwargs = dict(batch_size=args.batch_size, pin_memory=torch.cuda.is_available())
    if args.num_workers > 0:
        dataloader_kwargs.update(
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            # Persistent workers keep their own copy of the dataset and never
            # receive set_epoch(), which would silently replay epoch 0's order
            # every epoch. See finetune_enformer.py for the same guard.
            persistent_workers=not shuffle,
        )
    train_dataloader = DataLoader(train_dataset, **dataloader_kwargs)

    val_dataloaders = {}
    for tag, path in val_dirs.items():
        val_dataset = ShardedChromatinDataset(path, shuffle=False, seed=args.seed)
        val_dataloaders[tag] = DataLoader(val_dataset, **dataloader_kwargs)

    windows_per_tag = train_dataset.windows_per_cell_type()
    total_windows = sum(windows_per_tag.values())

    # ----- Unconditional full-configuration header -----
    if accelerator.is_main_process:
        windows_per_step = args.batch_size * args.gradient_accumulation_steps
        steps_per_epoch = max(1, total_windows // max(windows_per_step, 1))
        print("=" * 78)
        print("finetune_enformer_multitask.py configuration")
        print("=" * 78)
        for key, value in [
            ("cell types", ", ".join(tags)),
            ("conditioning_mode", args.conditioning_mode),
            ("epochs", args.epochs),
            ("batch_size", args.batch_size),
            ("gradient_accumulation_steps", args.gradient_accumulation_steps),
            ("windows per optimizer step", windows_per_step),
            ("training windows (total)", f"{total_windows:,}"),
            ("training windows per type", windows_per_tag),
            ("optimizer steps per epoch", f"~{steps_per_epoch:,}"),
            ("max_steps_per_epoch", args.max_steps_per_epoch or "(uncapped)"),
            ("shuffle", shuffle),
            ("shuffle_buffer_size", args.shuffle_buffer_size),
            ("seed", args.seed),
            ("lr", args.lr),
            ("warmup_steps", args.warmup_steps),
            ("mixed_precision", args.mixed_precision),
            ("deterministic", args.deterministic),
            ("num_workers", args.num_workers),
            ("select_by", f"{args.select_by} (mean across cell types)"),
            ("val_max_windows", args.val_max_windows or "(full split)"),
            ("weight_source", args.weight_source),
            ("num_transformer_layers", num_transformer_layers if num_transformer_layers is not None else "11 (default full trunk)"),
            ("num_processes", accelerator.num_processes),
            ("output_dir", output_dir),
            ("best_dir", best_dir),
            ("checkpoint_dir", checkpoint_dir),
            ("monolithic exports", export_map or "(disabled)"),
        ]:
            print(f"  {key:<30s}: {value}")
        for tag in tags:
            print(f"  train[{tag}]".ljust(32) + f": {train_dirs[tag]}")
            print(f"  valid[{tag}]".ljust(32) + f": {val_dirs.get(tag, '(none)')}")
            if args.weight_source == "raw":
                print(f"  weights[{tag}]".ljust(32) + f": {raw_dirs[tag]}")
        print("=" * 78)
        print()

    # ----- Model + optimizer -----
    model = EnformerMultiCellType(
        cell_type_tags=tags,
        num_labels=18,
        conditioning_mode=args.conditioning_mode,
        num_transformer_layers=num_transformer_layers,
    )
    param_summary = model.parameter_summary()
    if accelerator.is_main_process:
        for line in format_parameter_summary(param_summary, model.num_transformer_layers):
            print(line)
        print()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # ----- LR scheduler -----
    if args.max_steps_per_epoch > 0:
        optimizer_steps_per_epoch = args.max_steps_per_epoch
    else:
        optimizer_steps_per_epoch = max(
            1, len(train_dataloader) // args.gradient_accumulation_steps
        )
    total_optimizer_steps = max(1, optimizer_steps_per_epoch * args.epochs)
    warmup_steps = min(args.warmup_steps, total_optimizer_steps)

    def _lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        remaining = total_optimizer_steps - current_step
        denom = max(1, total_optimizer_steps - warmup_steps)
        return max(0.0, remaining / denom)

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    prepared = accelerator.prepare(model, optimizer, train_dataloader, lr_scheduler)
    model, optimizer, train_dataloader, lr_scheduler = prepared
    for tag in list(val_dataloaders):
        val_dataloaders[tag] = accelerator.prepare(val_dataloaders[tag])

    # ----- Per-cell-type class weights -----
    # Class balance differs substantially between cell types (e.g. 13_Het is in
    # 30% of IHECRE00000002's windows but 55% of IHECRE00000004's), so each
    # cell type gets its own weighted loss rather than a pooled one.
    criteria = {}
    for tag in tags:
        weight_dir = raw_dirs[tag] if args.weight_source == "raw" else train_dirs[tag]
        weights = ShardedChromatinDataset.compute_class_weights(weight_dir, num_labels=18)
        weights = weights.to(accelerator.device, dtype=torch.float32)
        if accelerator.is_main_process:
            print(f"Class weights [{tag}] ({args.weight_source}, from {weight_dir}): {weights}")
        criteria[tag] = torch.nn.CrossEntropyLoss(weight=weights)

    # ----- Train -----
    trainer = MultiTaskEnformerTrainer(
        model,
        optimizer,
        criteria,
        accelerator,
        checkpoint_dir=checkpoint_dir,
        output_dir=output_dir,
        best_dir=best_dir,
        save_every=args.save_every,
        num_checkpoints_to_keep=args.num_checkpoints_to_keep,
        lr_scheduler=lr_scheduler,
        max_steps_per_epoch=args.max_steps_per_epoch if args.max_steps_per_epoch > 0 else None,
        deterministic=args.deterministic,
        select_by=args.select_by,
        max_val_windows=args.val_max_windows if args.val_max_windows > 0 else None,
        export_monolithic_to=export_map,
    )

    summary = trainer.train(train_dataloader, val_dataloaders or None, epochs=args.epochs)

    if accelerator.is_main_process:
        summary_path = output_dir / "multitask_train_summary.json"
        summary_path.write_text(json.dumps({
            "config": vars(args),
            "num_transformer_layers": model.num_transformer_layers,
            "parameter_summary": param_summary,
            "cell_types": tags,
            "train_dirs": {t: str(p) for t, p in train_dirs.items()},
            "val_dirs": {t: str(p) for t, p in val_dirs.items()},
            "windows_per_cell_type": windows_per_tag,
            **summary,
        }, indent=2, default=str))
        print(f"Training summary written to {summary_path}")
        print("Multitask training complete.")


if __name__ == "__main__":
    main()

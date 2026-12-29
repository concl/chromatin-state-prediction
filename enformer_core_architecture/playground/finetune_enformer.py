#!/usr/bin/env python3
"""Fine-tune Enformer for chromatin-state prediction (18-class classification).

Thin CLI entry point; all heavy lifting is delegated to:

    architecture.enformer_dataset -> ShardedChromatinDataset, class weights
    architecture.enformer_trainer -> EnformerForSequenceClassification, EnformerTrainer

Usage:
    accelerate launch \
        --multi_gpu \
        --num_processes 3 \
        --gpu_ids 1,2,3 \
        --mixed_precision bf16 \
        playground/finetune_enformer.py \
        --data_dir /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/shared_data/binned_dataframe_enformer/train_shards \
        --val_data_dir /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/shared_data/binned_dataframe_enformer/valid_shards \
        --batch_size 2 \
        --epochs 1 \
        --lr 5e-5 \
        --output_dir enformer_finetuned.pt

Single-V100 (Hoffman2) usage, with a step cap to stay under the SGE h_rt
wall-clock limit and multi-shard shuffling so a capped run still covers all
chromosomes:
    accelerate launch \
        --mixed_precision fp16 \
        --num_processes 1 --num_machines 1 --dynamo_backend no \
        playground/finetune_enformer.py \
        --data_dir /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/shared_data/binned_dataframe_IHECRE00000001/train_shards \
        --val_data_dir /u/home/a/aparikh/chromatin-state-prediction/enformer_core_architecture/shared_data/binned_dataframe_IHECRE00000001/valid_shards \
        --batch_size 1 \
        --epochs 1 \
        --lr 5e-5 \
        --gradient_accumulation_steps 10 \
        --max_steps_per_epoch 3000 \
        --shuffle_shards \
        --num_workers 4 \
        --prefetch_factor 4 \
        --shuffle_buffer_size 4000 \
        --output_dir /u/home/a/aparikh/chromatin-state-prediction/exp_18state_custom_enformer_7cells/checkpoints/enformer_IHECRE00000001_raw_final.pt \
        --checkpoint_dir /u/home/a/aparikh/chromatin-state-prediction/exp_18state_custom_enformer_7cells/checkpoints/checkpoints_IHECRE00000001

Note on --mixed_precision: V100 is a Volta-generation GPU (compute
capability 7.0) and its Tensor Cores only accelerate fp16 matmuls; bf16
Tensor Core support starts at Ampere (compute capability 8.0). Use
`--mixed_precision fp16` on Hoffman2 V100 nodes -- `bf16` will run but
without Tensor Core acceleration.

Note on gradient accumulation: it is already on by default
(--gradient_accumulation_steps 10) and is implemented via
`accelerator.accumulate()` in EnformerTrainer. So one *optimizer step*
consumes 10 windows, and --max_steps_per_epoch counts optimizer steps, not
windows: `--max_steps_per_epoch 3000` processes ~30,000 windows, not 3,000.

Note on multi-epoch shuffling: per-epoch reshuffling only works when the
DataLoader is not using persistent workers, because each worker holds its own
copy of the dataset and never sees `set_epoch()`. This script therefore
disables persistent_workers whenever --shuffle_shards is set.
"""

from __future__ import annotations

import argparse
import atexit
import faulthandler
import json
import os
import signal
import sys
from pathlib import Path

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

from architecture.enformer_dataset import ShardedChromatinDataset
from architecture.enformer_trainer import (
    EnformerForSequenceClassification,
    EnformerTrainer,
    add_backbone_arg,
    add_transformer_ablation_args,
    build_classification_model,
    format_parameter_summary,
    resolve_num_transformer_layers,
)


class _DirectLogStream:
    """Duplicate a stdio stream into a file the process owns outright.

    Job 14690845 completed epoch 1, validated, and saved a checkpoint, but every
    line explaining what happened next was lost: stdout reaches the joblog only
    through run_pipeline.sh's `| tee -a "$TRAIN_LOG"` pipe, and that pipe stopped
    draining ~19 minutes before the process exited. PYTHONUNBUFFERED does not
    help -- the data had already left Python. Writing to a file we hold open
    ourselves means a stalled or dead pipe can no longer erase the record.

    Writes to the pipe are best-effort; writes to the file are the point, so a
    broken pipe must never raise out of a print() and abort training.
    """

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


def _install_direct_log(path):
    """Tee stdout/stderr into `path` and arm fault handlers that write there.

    Returns the open file handle, kept alive for the process lifetime, or None
    if the file could not be opened (never fatal -- losing the extra copy must
    not cost a multi-hour training run).
    """
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a", buffering=1, encoding="utf-8", errors="replace")
    except Exception as exc:
        print("WARNING: could not open --log_file %s: %s" % (path, exc), file=sys.stderr)
        return None

    sys.stdout = _DirectLogStream(sys.stdout, handle)
    sys.stderr = _DirectLogStream(sys.stderr, handle)

    # A segfault, or a SIGTERM from the scheduler, leaves no Python traceback.
    # faulthandler writes native-level stacks straight to this descriptor --
    # exactly what was missing when 14690845 died between epoch 1 and epoch 2.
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
            import datetime
            handle.write("[direct-log] process exiting at %s\n"
                         % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            handle.flush()
        except Exception:
            pass

    atexit.register(_note_exit)
    return handle


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Enformer on multi-GPU")
    parser.add_argument(
        "--data_dir", type=str, default=str(_PROJECT_ROOT / "shared_data" / "binned_dataframe_enformer" / "train_shards"),
        help="Directory containing train sharded parquets",
    )
    parser.add_argument(
        "--val_data_dir", type=str, default=None,
        help="Directory containing validation sharded parquets",
    )
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument(
        "--epochs", type=int, default=3,
        help="Number of training epochs. With a stratified sample (see "
             "pipeline/build_stratified_sample.py) 2-4 shuffled "
             "epochs is the intended operating range.",
    )
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--output_dir", type=str, default="enformer_finetuned.pt")
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--num_checkpoints_to_keep", type=int, default=3)
    parser.add_argument(
        "--log_file", type=str, default=None,
        help="Write a complete copy of stdout/stderr (plus native fault "
             "tracebacks) directly to this file. Independent of any shell "
             "pipe, so output survives a stalled or dead `tee`.",
    )
    parser.add_argument(
        "--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"],
        help="Mixed-precision mode passed to Accelerator. Use 'fp16' on V100 "
             "(no bf16 Tensor Core support); 'bf16' is fine on A100/H100.",
    )
    parser.add_argument(
        "--no_checkpointing", action="store_true", default=False,
        help="Disable activation checkpointing on the Enformer transformer trunk.",
    )
    parser.add_argument(
        "--num_processes", type=int, default=None,
        help="Number of processes (GPUs) for distributed training; "
             "informational only here since 'accelerate launch --num_processes' controls "
             "the actual process count at launch time",
    )
    parser.add_argument(
        "--gradient_accumulation_steps", type=int, default=10,
        help="Number of micro-batches to accumulate gradients over before each "
             "optimizer step. With --batch_size 1 this is the effective batch size.",
    )
    parser.add_argument(
        "--max_steps_per_epoch", type=int, default=0,
        help="If greater than 0, stop each epoch after this many *optimizer* "
             "steps (not micro-batches), once global_step reaches the limit. "
             "Use this to bound wall-clock time under a cluster's h_rt limit, "
             "e.g. 3000 steps * 10 grad-accum = 30,000 samples. 0 (default) "
             "disables the cap and trains over every shard.",
    )
    parser.add_argument(
        "--shuffle_shards", action="store_true",
        help="Randomly shuffle training shard order (and apply the row-level "
             "shuffle buffer) each epoch, so a step-capped run doesn't just "
             "see chr1/chr2 first. Off by default, since a full, uncapped "
             "run covers every shard regardless of order.",
    )
    parser.add_argument(
        "--warmup_steps", type=int, default=100,
        help="Linear LR warmup steps (in optimizer steps) before linear decay.",
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="DataLoader worker processes. 0 keeps loading on the main process "
             "(matches previous behavior); >0 overlaps shard reading/decoding "
             "with GPU compute.",
    )
    parser.add_argument(
        "--prefetch_factor", type=int, default=4,
        help="Batches each DataLoader worker prefetches ahead; only used when "
             "--num_workers > 0.",
    )
    parser.add_argument(
        "--shuffle_buffer_size", type=int, default=2000,
        help="Size of the streaming shuffle buffer over training rows. Set to "
             "0 or 1 to disable row-level shuffling (shard-order shuffling "
             "still applies).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for data shuffling.")
    parser.add_argument(
        "--deterministic", action="store_true",
        help="Force cuDNN deterministic algorithms (slower). Off by default "
             "so cudnn.benchmark can autotune for the fixed 196,608bp input shape.",
    )
    parser.add_argument(
        "--select_by", type=str, default="balanced_acc",
        choices=["balanced_acc", "macro_recall", "val_loss"],
        help="Validation metric that decides the best checkpoint. Defaults to "
             "balanced accuracy: overall accuracy is dominated by 18_Quies "
             "(~71%% of bins) and validation loss has both been shown to be "
             "misleading proxies on this task.",
    )
    parser.add_argument(
        "--best_model_path", type=str, default=None,
        help="Where to write the best-scoring epoch's weights (default: "
             "'<output_dir stem>_best.pt' beside --output_dir). The final "
             "epoch's weights are still written to --output_dir.",
    )
    parser.add_argument(
        "--val_max_windows", type=int, default=0,
        help="If greater than 0, cap each per-epoch validation pass at this "
             "many windows to bound its cost. 0 (default) evaluates the full "
             "validation split. Does not affect the standalone final "
             "evaluation in evaluate_enformer.py.",
    )
    parser.add_argument(
        "--weight_source", type=str, default="stratified",
        choices=["stratified", "raw"],
        help="Which distribution the weighted cross-entropy class weights are "
             "computed from. 'stratified' (default) uses --data_dir as given, "
             "i.e. the sample actually being trained on. 'raw' uses "
             "--raw_data_dir, i.e. the full genome-wide train split, so the "
             "loss still reflects the true class prior and does not "
             "double-correct on top of the sampling. Both are logged.",
    )
    parser.add_argument(
        "--raw_data_dir", type=str, default=None,
        help="Full (unstratified) train shard directory, used only when "
             "--weight_source raw.",
    )
    add_backbone_arg(parser)
    parser.add_argument(
        "--genentech_ckpt_path", type=str, default=None,
        help="Optional local path to Genentech model.ckpt (used only with "
             "--backbone genentech_grelu; auto-resolves scratch/HF cache if omitted).",
    )
    add_transformer_ablation_args(parser)
    args = parser.parse_args()

    num_transformer_layers = resolve_num_transformer_layers(args, parser)
    if args.backbone == "genentech_grelu" and num_transformer_layers not in (None, 1):
        parser.error(
            "--backbone genentech_grelu uses the fixed 1-layer pruned transformer "
            "trunk from Genentech/human-chromhmm-fullstack-model; omit "
            "--num_transformer_layers/--no_transformer or set --num_transformer_layers 1."
        )

    if args.weight_source == "raw" and not args.raw_data_dir:
        parser.error("--weight_source raw requires --raw_data_dir")

    # Installed before anything else prints, so the configuration header and
    # any early failure land in the direct log too.
    _direct_log_handle = _install_direct_log(args.log_file) if args.log_file else None

    # ----- Auth ------
    load_dotenv()
    hf_token = os.getenv("HUGGINGFACE_API_KEY")
    if hf_token:
        login(token=hf_token)

    # ----- Accelerator -----
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[ddp_kwargs],
    )

    base = Path(__file__).resolve().parent
    train_path = base / args.data_dir
    weight_path = (
        base / args.raw_data_dir if args.weight_source == "raw" else train_path
    )
    best_model_path = (
        Path(args.best_model_path) if args.best_model_path
        else (base / args.output_dir).with_name(
            (base / args.output_dir).stem + "_best.pt"
        )
    )

    # ----- Unconditional full-configuration header -----
    # Printed on every run whether or not any non-default flag was passed.
    # The two baseline runs differed only in flags that one of them printed
    # nothing about, and the only way to find the difference afterwards was to
    # diff the two logs line by line. Never again.
    if accelerator.is_main_process:
        windows_per_step = args.batch_size * args.gradient_accumulation_steps
        print("=" * 78)
        print("finetune_enformer.py configuration")
        print("=" * 78)
        for key, value in [
            ("train data_dir", train_path.resolve()),
            ("val_data_dir", (base / args.val_data_dir).resolve() if args.val_data_dir else "(none)"),
            ("epochs", args.epochs),
            ("batch_size", args.batch_size),
            ("gradient_accumulation_steps", args.gradient_accumulation_steps),
            ("windows per optimizer step", windows_per_step),
            ("max_steps_per_epoch", args.max_steps_per_epoch or "(uncapped)"),
            ("shuffle_shards", args.shuffle_shards),
            ("shuffle_buffer_size", args.shuffle_buffer_size),
            ("seed", args.seed),
            ("lr", args.lr),
            ("warmup_steps", args.warmup_steps),
            ("mixed_precision", args.mixed_precision),
            ("deterministic", args.deterministic),
            ("num_workers", args.num_workers),
            ("prefetch_factor", args.prefetch_factor if args.num_workers > 0 else "(n/a)"),
            ("select_by", args.select_by),
            ("val_max_windows", args.val_max_windows or "(full split)"),
            ("weight_source", args.weight_source),
            ("class weights computed from", weight_path.resolve()),
            ("output_dir (final epoch)", (base / args.output_dir).resolve()),
            ("best_model_path", best_model_path.resolve()),
            ("checkpoint_dir", (base / args.checkpoint_dir).resolve()),
            ("backbone", args.backbone),
            ("num_transformer_layers", num_transformer_layers if num_transformer_layers is not None else ("1 (Genentech pruned trunk)" if args.backbone == "genentech_grelu" else "11 (default full trunk)")),
            ("num_processes", accelerator.num_processes),
        ]:
            print(f"  {key:<30s}: {value}")
        print("=" * 78)
        print()
        print(f"Starting distributed training using '{train_path.resolve()}'...")

    # ----- Model, optimizer, dataloaders -----
    model = build_classification_model(
        backbone=args.backbone,
        num_labels=18,
        use_checkpointing=not args.no_checkpointing,
        num_transformer_layers=num_transformer_layers,
        genentech_ckpt_path=args.genentech_ckpt_path,
    )
    param_summary = model.parameter_summary()
    if accelerator.is_main_process:
        for line in format_parameter_summary(
            param_summary, model.num_transformer_layers, backbone=args.backbone
        ):
            print(line)
        print()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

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
            # persistent_workers keeps each worker's *copy* of the dataset
            # alive across epochs, and that copy never receives set_epoch() --
            # so every epoch would replay epoch 0's shard/row order verbatim,
            # silently defeating per-epoch reshuffling. Respawning workers
            # each epoch costs seconds against a multi-hour epoch.
            persistent_workers=not args.shuffle_shards,
        )
    train_dataloader = DataLoader(train_dataset, **dataloader_kwargs)

    val_dataloader = None
    if args.val_data_dir:
        val_path = base / args.val_data_dir
        # Validation doesn't need shard/row shuffling -- every sample is seen
        # every epoch regardless of order.
        val_dataset = ShardedChromatinDataset(val_path, shuffle=False, seed=args.seed)
        val_dataloader = DataLoader(val_dataset, **dataloader_kwargs)

    # ----- LR scheduler -----
    # If a step cap is set we can size the schedule off it directly and skip
    # an expensive full pass over every training shard just to count rows.
    # Without a cap we need the true per-epoch length to size warmup/decay.
    if args.max_steps_per_epoch > 0:
        optimizer_steps_per_epoch = args.max_steps_per_epoch
    else:
        micro_batches_per_epoch = len(train_dataloader)
        optimizer_steps_per_epoch = max(
            1, micro_batches_per_epoch // args.gradient_accumulation_steps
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

    # Accelerator prepare
    if val_dataloader:
        model, optimizer, train_dataloader, val_dataloader, lr_scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, val_dataloader, lr_scheduler
        )
    else:
        model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, lr_scheduler
        )

    # ----- Class weights -----
    # --weight_source decides whether the weighted CE loss is calibrated to
    # the sample being trained on ('stratified') or to the true genome-wide
    # class prior ('raw'). This is an open design question -- stratified
    # sampling has already partly corrected the imbalance, so weighting again
    # from the stratified distribution risks double-correcting -- so it is an
    # explicit, logged flag rather than a silent default.
    raw_weights = ShardedChromatinDataset.compute_class_weights(weight_path, num_labels=18)
    weights = raw_weights.to(accelerator.device, dtype=torch.float32)

    if accelerator.is_main_process:
        print(f"Class weights ({args.weight_source}, from {weight_path.resolve()}): {weights}")

    criterion = nn.CrossEntropyLoss(weight=weights)

    # ----- Train -----
    trainer = EnformerTrainer(
        model,
        optimizer,
        criterion,
        accelerator,
        checkpoint_dir=base / args.checkpoint_dir,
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
        trainer.save_model(base / args.output_dir)
        summary_path = (base / args.output_dir).with_suffix(".train_summary.json")
        summary_path.write_text(json.dumps({
            "backbone": args.backbone,
            "config": vars(args),
            "num_transformer_layers": model.num_transformer_layers,
            "parameter_summary": param_summary,
            "train_data_dir": str(train_path.resolve()),
            "class_weight_dir": str(weight_path.resolve()),
            "class_weights": [float(w) for w in raw_weights],
            **summary,
        }, indent=2))
        print(f"Training summary written to {summary_path}")
        print("Training complete.")


if __name__ == "__main__":
    main()

"""Enformer fine-tuning trainer with Accelerate-backed multi-GPU support.

Usage:
    from templates.enformer_trainer import EnformerForSequenceClassification, EnformerTrainer

    model = EnformerForSequenceClassification(num_labels=18)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    trainer = EnformerTrainer(model, optimizer, criterion, accelerator, checkpoint_dir=...)
    trainer.train(train_dataloader, val_dataloader, epochs=3)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional


import torch
import torch.nn as nn
from accelerate import Accelerator

from templates.metrics import (
    compute_metrics,
    format_final_report,
    macro_recall,
    new_confusion,
    update_confusion,
)

logger = logging.getLogger(__name__)

# Selection metrics, and whether a *higher* value is better. Overall accuracy
# is deliberately absent: on this task it is dominated by 18_Quies (71% of
# bins) and can sit at or below a constant-prediction baseline while the model
# gets meaningfully better at everything else.
SELECTION_METRICS = {
    "balanced_acc": True,
    "macro_recall": True,
    "val_loss": False,
}

class EnformerForSequenceClassification(nn.Module):
    """Wraps a pretrained Enformer trunk with a linear classification head.

    Enformer produces embeddings of shape [B, 896, 3072]. This module
    projects each of the 896 genomic bins to ``num_labels`` class logits,
    yielding output of shape [B, 896, num_labels].

    Args:
        num_labels: Number of chromatin state classes. Defaults to 18.
        use_checkpointing: Whether to enable activation checkpointing on the
            transformer trunk. Defaults to True to avoid CUDA out-of-memory.
    """

    def __init__(self, num_labels: int = 18, use_checkpointing: bool = True):
        super().__init__()
        # Patch Enformer to bypass transformers version conflict
        from enformer_pytorch import Enformer

        if not hasattr(Enformer, "all_tied_weights_keys"):
            Enformer.all_tied_weights_keys = property(lambda self: {})

        self.enformer = Enformer.from_pretrained("EleutherAI/enformer-official-rough")
        if hasattr(self.enformer, "use_checkpointing"):
            self.enformer.use_checkpointing = use_checkpointing
        self.classifier = nn.Linear(3072, num_labels)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeddings = self.enformer(input_ids, return_only_embeddings=True)  # [B, 896, 3072]
        return self.classifier(embeddings)  # [B, 896, num_labels]


class EnformerTrainer:
    """Encapsulates the Enformer fine-tuning loop with checkpointing and validation.

    Args:
        model: An ``EnformerForSequenceClassification`` (or Accelerator-wrapped
            equivalent).
        optimizer: Optimizer for updating model parameters.
        criterion: Loss function (e.g. ``CrossEntropyLoss`` with class weights).
        accelerator: HuggingFace Accelerate instance managing device placement,
            mixed precision, and gradient accumulation. Must be constructed
            with ``gradient_accumulation_steps`` set if you want accumulation.
        checkpoint_dir: Directory where intermediate checkpoints are saved.
        save_every: Save a checkpoint every N *optimizer* steps.
        num_checkpoints_to_keep: Only keep this many of the most recent checkpoints
            (old ones are deleted).
        log_every: Log average loss every N optimizer steps (only on the main process).
        grad_clip_norm: Max gradient norm for clipping; ``None`` disables.
        lr_scheduler: Optional LR scheduler. Should already be passed through
            ``accelerator.prepare()`` so that calling ``.step()`` once per
            micro-batch correctly no-ops during gradient-accumulation
            micro-steps and only advances on real optimizer updates.
        max_steps_per_epoch: If set, stop the epoch early once this many
            *optimizer* steps (not micro-batches) have run in that epoch.
            Use this to bound wall-clock time under a cluster's h_rt limit.
        deterministic: If True, force cuDNN deterministic algorithms
            (slower). Default False enables ``cudnn.benchmark`` for
            throughput, which is safe here since every input is a fixed
            196,608bp sequence.
        select_by: Which validation metric decides the "best" checkpoint --
            one of ``balanced_acc`` (default), ``macro_recall``, or
            ``val_loss``. Overall accuracy is intentionally not offered; see
            ``SELECTION_METRICS``.
        best_model_path: Where to write the best-scoring epoch's weights. The
            final epoch's weights are still written separately by
            ``save_model()``, so both are available.
        max_val_windows: If set, stop each per-epoch validation pass after
            this many windows. Bounds the cost of per-epoch metrics on a large
            validation split; the standalone final evaluation is unaffected.
            Ignored (with a warning) under multi-process training, where an
            early break would desynchronise ranks.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        accelerator: Accelerator,
        *,
        checkpoint_dir: Path,
        save_every: int = 1000,
        num_checkpoints_to_keep: int = 3,
        log_every: int = 10,
        grad_clip_norm: float | None = 1.0,
        lr_scheduler=None,
        max_steps_per_epoch: int | None = None,
        deterministic: bool = False,
        select_by: str = "balanced_acc",
        best_model_path: Path | str | None = None,
        max_val_windows: int | None = None,
    ):
        if select_by not in SELECTION_METRICS:
            raise ValueError(
                f"select_by must be one of {sorted(SELECTION_METRICS)}, got {select_by!r}"
            )

        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.accelerator = accelerator
        self.lr_scheduler = lr_scheduler
        self.max_steps_per_epoch = max_steps_per_epoch

        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_every = save_every
        self.num_checkpoints_to_keep = num_checkpoints_to_keep
        self.log_every = log_every
        self.grad_clip_norm = grad_clip_norm

        self.select_by = select_by
        self.higher_is_better = SELECTION_METRICS[select_by]
        self.best_model_path = Path(best_model_path) if best_model_path else None
        self.max_val_windows = max_val_windows
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.epoch_history: list[dict] = []

        # Fixed 196,608bp input shape every step -> cudnn.benchmark's
        # autotuning pays off immediately. Only pay the determinism tax if
        # explicitly requested.
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic

        self._saved_checkpoints: list[Path] = []
        self._global_step: int = 0

    def train(
        self,
        train_dataloader,
        val_dataloader=None,
        epochs: int = 3,
    ) -> dict:
        """Run the full multi-epoch training loop.

        After each epoch, validation reports per-class recall and balanced
        accuracy (not just loss), and the best-scoring epoch's weights are
        kept at ``best_model_path`` -- loss and overall accuracy are both
        misleading proxies on this task, so ``select_by`` defaults to
        balanced accuracy.

        Args:
            train_dataloader: DataLoader yielding (inputs, labels) batches for
                training.
            val_dataloader: Optional DataLoader for validation after each epoch.
            epochs: Number of training epochs.

        Returns:
            Summary dict with ``best_epoch``, ``best_score``, ``select_by``
            and the per-epoch history.
        """
        self._maybe_create_checkpoint_dir()

        for epoch in range(1, epochs + 1):
            self.model.train()

            # Reshuffle shard/row order for this epoch. Note that this only
            # reaches the workers when the DataLoader is *not* using
            # persistent_workers: workers hold their own copy of the dataset,
            # so a persistent worker would replay epoch 0's order forever.
            # finetune_enformer.py disables persistent_workers when shuffling
            # is on for exactly this reason.
            underlying_dataset = getattr(train_dataloader, "dataset", None)
            if underlying_dataset is not None and hasattr(underlying_dataset, "set_epoch"):
                underlying_dataset.set_epoch(epoch)

            self._train_one_epoch(train_dataloader, epoch)

            if val_dataloader is not None:
                self._validate_and_select(val_dataloader, epoch)

        if self.accelerator.is_main_process and self.best_epoch is not None:
            print(
                f"\nBest epoch by {self.select_by}: epoch {self.best_epoch} "
                f"({self.best_score:.4f})"
            )

        return {
            "select_by": self.select_by,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "history": self.epoch_history,
        }

    def validate(self, dataloader, *, with_metrics: bool = True,
                 max_windows: int | None = None) -> dict:
        """Run one validation pass.

        Args:
            dataloader: DataLoader yielding (inputs, labels) batches.
            with_metrics: If True, also accumulate a confusion matrix and
                return per-class recall / balanced accuracy computed by the
                same ``templates.metrics`` code the standalone evaluator uses.
            max_windows: Optional cap on windows evaluated (single-process
                only).

        Returns:
            Dict with ``loss``, ``windows``, ``bins``, and -- when
            ``with_metrics`` -- the keys returned by
            ``templates.metrics.compute_metrics``.
        """
        self.model.eval()
        total_loss = 0.0
        steps = 0
        windows = 0
        bins = 0
        confusion = new_confusion() if with_metrics else None

        if max_windows is not None and self.accelerator.num_processes > 1:
            if self.accelerator.is_main_process:
                print(
                    "WARNING: ignoring max_val_windows under multi-process "
                    "training (an early break would desynchronise ranks)."
                )
            max_windows = None

        with torch.no_grad():
            with self.accelerator.autocast():
                for inputs, labels in dataloader:
                    outputs = self.model(inputs)
                    loss = self._compute_loss(outputs, labels)

                    # Gather losses from all processes, dropping any samples that
                    # were padded on to make the batch evenly divisible across ranks
                    gathered = self.accelerator.gather_for_metrics(loss)
                    total_loss += gathered.mean().item()
                    steps += 1

                    if with_metrics:
                        preds = outputs.argmax(dim=-1)
                        g_preds, g_labels = self.accelerator.gather_for_metrics(
                            (preds, labels)
                        )
                        g_preds = g_preds.detach().cpu().numpy()
                        g_labels = g_labels.detach().cpu().numpy()
                        update_confusion(confusion, g_labels, g_preds)
                        bins += g_labels.size
                        windows += g_labels.shape[0] if g_labels.ndim > 1 else 1
                    else:
                        windows += labels.shape[0]

                    if max_windows is not None and windows >= max_windows:
                        break

        result = {
            "loss": total_loss / max(steps, 1),
            "windows": windows,
            "bins": bins,
        }
        if with_metrics:
            result.update(compute_metrics(confusion))
        return result

    def _validate_and_select(self, val_dataloader, epoch: int) -> None:
        """Validate one epoch, report full metrics, and keep the best weights."""
        result = self.validate(val_dataloader, max_windows=self.max_val_windows)

        # Kept verbatim: run_pipeline.sh greps this exact line to build the
        # per-epoch validation-loss section of the experiment log.
        if self.accelerator.is_main_process:
            print(f"--- Epoch {epoch} Validation Loss: {result['loss']:.4f} ---")
            print()
            print(
                format_final_report(
                    result,
                    result["bins"],
                    title=f"EPOCH {epoch} VALIDATION METRICS",
                )
            )

        score = (
            result["loss"] if self.select_by == "val_loss"
            else macro_recall(result) if self.select_by == "macro_recall"
            else float(result["balanced_acc"])
        )

        improved = (
            self.best_score is None
            or (score > self.best_score if self.higher_is_better else score < self.best_score)
        )

        self.epoch_history.append({
            "epoch": epoch,
            "val_loss": float(result["loss"]),
            "balanced_acc": float(result["balanced_acc"]),
            "overall_acc": float(result["overall_acc"]),
            "macro_recall": macro_recall(result),
            "windows": int(result["windows"]),
            "selected": bool(improved),
        })

        if improved:
            self.best_score = score
            self.best_epoch = epoch

        if self.accelerator.is_main_process:
            print(
                f"--- Epoch {epoch} {self.select_by}: {score:.4f} "
                f"({'new best' if improved else f'best remains epoch {self.best_epoch} at {self.best_score:.4f}'}) ---"
            )
            if improved and self.best_model_path is not None:
                self.save_model(self.best_model_path)
                self._write_best_metadata()

    def _write_best_metadata(self) -> None:
        """Record which epoch produced ``best_model_path`` and why."""
        if self.best_model_path is None:
            return
        meta_path = self.best_model_path.with_suffix(".best.json")
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({
            "select_by": self.select_by,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "checkpoint": str(self.best_model_path),
            "history": self.epoch_history,
        }, indent=2))
    def save_model(self, path: Path | str) -> None:
        """Save the unwrapped model state dict.

        Args:
            path: File path where the model state dict will be saved.
        """
        if self.accelerator.is_main_process:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            unwrapped = self.accelerator.unwrap_model(self.model)
            torch.save(unwrapped.state_dict(), path)
            print(f"Model saved to {path}")

    # ----- Internal helpers -----

    def _train_one_epoch(self, dataloader, epoch: int) -> None:
        accumulated_loss = 0.0
        micro_steps_in_window = 0
        epoch_optimizer_steps = 0

        for inputs, labels in dataloader:
            # accelerator.accumulate() gates optimizer.step()/zero_grad()/
            # lr_scheduler.step() so they're no-ops until `grad_accum_steps`
            # micro-batches have been seen, and scales the loss internally --
            # this is what actually implements gradient accumulation. The
            # previous version of this file had no such context manager and
            # called optimizer.step() on every micro-batch, i.e. no
            # accumulation was happening at all.
            with self.accelerator.accumulate(self.model):
                # accelerator.autocast() applies the mixed_precision mode
                # (fp16/bf16/no) configured on the Accelerator. The previous
                # version hardcoded `torch.amp.autocast('cuda', enabled=False)`
                # here, which silently forced fp32 regardless of the
                # --mixed_precision flag.
                with self.accelerator.autocast():
                    outputs = self.model(inputs)
                    loss = self._compute_loss(outputs, labels)

                self.accelerator.backward(loss)

                if self.grad_clip_norm is not None and self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.grad_clip_norm
                    )

                self.optimizer.step()
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()
                self.optimizer.zero_grad()

            accumulated_loss += loss.item()
            micro_steps_in_window += 1

            if not self.accelerator.sync_gradients:
                # Still accumulating gradients for this optimizer step;
                # nothing below (logging/checkpointing/step-capping) applies
                # until the true update boundary.
                continue

            if self._should_log():
                avg = accumulated_loss / max(micro_steps_in_window, 1)
                print(
                    f"Epoch {epoch} | Step {self._global_step} | Loss: {avg:.4f}"
                )
                accumulated_loss = 0.0
                micro_steps_in_window = 0

            if self._should_save_checkpoint():
                self._save_checkpoint()

            self._global_step += 1
            epoch_optimizer_steps += 1

            if (
                self.max_steps_per_epoch is not None
                and epoch_optimizer_steps >= self.max_steps_per_epoch
            ):
                if self.accelerator.is_main_process:
                    print(
                        f"Reached max_steps_per_epoch={self.max_steps_per_epoch} "
                        f"optimizer steps; ending epoch {epoch} early."
                    )
                    if not self._should_save_checkpoint():
                        # Guarantee a checkpoint exists at the cap even if it
                        # doesn't land exactly on a save_every boundary.
                        self._save_checkpoint()
                break
    def _compute_loss(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Flatten predictions and targets for per-bin cross-entropy.

        Args:
            outputs: Model logits of shape [B, 896, C].
            labels: Ground-truth labels of shape [B, 896].

        Returns:
            Scalar loss tensor.
        """
        return self.criterion(
            outputs.float().view(-1, outputs.size(-1)),
            labels.view(-1),
        )

    def _should_log(self) -> bool:
        return (
            self._global_step % self.log_every == 0
            and self.accelerator.is_main_process
        )

    def _should_save_checkpoint(self) -> bool:
        return (
            self._global_step % self.save_every == 0
            and self._global_step > 0
            and self.accelerator.is_main_process
        )

    def _maybe_create_checkpoint_dir(self) -> None:
        if self.accelerator.is_main_process:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _save_checkpoint(self) -> None:
        ckpt_path = self.checkpoint_dir / f"enformer_step_{self._global_step}.pt"
        print(f"Saving checkpoint to {ckpt_path}...")
        unwrapped = self.accelerator.unwrap_model(self.model)
        torch.save(unwrapped.state_dict(), ckpt_path)

        self._saved_checkpoints.append(ckpt_path)
        self._rotate_checkpoints()

    def _rotate_checkpoints(self) -> None:
        while len(self._saved_checkpoints) > self.num_checkpoints_to_keep:
            old = self._saved_checkpoints.pop(0)
            old.unlink()
            print(f"Deleted old checkpoint: {old.name}")

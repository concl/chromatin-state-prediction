"""Shared-trunk, per-cell-type-head Enformer multitask training.

Motivation
----------
Fine-tuning one independent model per cell type wastes signal on rare
chromatin states: measured on the real shards, ``15_EnhBiv`` is ~0.03-0.10% of
bins in every cell type, so each per-cell-type run sees very few examples of it
and aggressive loss reweighting (already applied) only goes so far. Because the
underlying sequence-to-chromatin grammar is largely shared across cell types
while the *readout* is cell-type-specific, sharing the Enformer trunk across
cell types multiplies each rare class's effective exposure while keeping the
per-cell-type distinctions in a small dedicated head.

Architecture (``--conditioning_mode heads``, the default and the only mode
implemented here)::

    input_ids [B, 196608]
        |
        v
    shared Enformer trunk  ----> embeddings [B, 896, 3072]
        |
        +--> heads["IHECRE00000002"]  Linear(3072, 18) --> logits for that cell type
        +--> heads["IHECRE00000004"]  Linear(3072, 18)
        +--> ...

Each training step forwards the window through the shared trunk once, routes it
through the matching cell type's head, and applies that cell type's own class
weights. Trunk parameters therefore receive gradient on every step; a head only
receives gradient on steps belonging to its own cell type.

A documented follow-up option (``--conditioning_mode embedding``) would instead
learn a cell-type embedding concatenated to the trunk output before a single
shared head. It is deliberately not implemented on this first pass: the
ModuleDict of heads is simpler to implement, debug, and checkpoint, and it makes
the "which parameters moved this step" question trivially inspectable.

Checkpoint layout
-----------------
Instead of one ~1 GB monolithic ``.pt`` per cell type, a multitask run writes
one shared trunk plus one small head file per cell type::

    <output_dir>/
        trunk.pt                    ~1 GB, shared
        head_<TAG>.pt               ~220 KB each
        manifest.json               tags, conditioning mode, provenance
        enformer_<TAG>.pt           optional monolithic export (see below)

The optional monolithic export exists because a (trunk, head) pair *is* an
``EnformerForSequenceClassification`` split across two files -- the per-cell
head is exactly that model's ``classifier`` layer -- so exporting one lets the
existing per-cell-type Stage 3/3b/4 pipeline run completely unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from accelerate import Accelerator

from architecture.enformer_trainer import (
    EnformerForSequenceClassification,
    configure_enformer_transformer_layers,
    count_enformer_parameters,
    infer_transformer_layers_from_state_dict,
)
from architecture.metrics import (
    compute_metrics,
    format_final_report,
    macro_recall,
    new_confusion,
    update_confusion,
)

CONDITIONING_MODES = ("heads", "embedding")


class EnformerMultiCellType(nn.Module):
    """Enformer trunk shared across cell types, with one head per cell type.

    Args:
        cell_type_tags: Ordered cell-type tags. The index of a tag in this list
            is the integer id the dataset yields and the trainer routes on, so
            the order is part of the checkpoint contract and is recorded in the
            manifest.
        num_labels: Number of chromatin state classes.
        conditioning_mode: ``heads`` (implemented) or ``embedding`` (documented
            follow-up, raises NotImplementedError).
        trunk: Optional pre-built trunk module, mainly so tests can inject a
            tiny stand-in instead of downloading the real 250M-parameter
            Enformer. When None, the pretrained Enformer is loaded.
    """

    def __init__(
        self,
        cell_type_tags,
        num_labels: int = 18,
        conditioning_mode: str = "heads",
        trunk: nn.Module | None = None,
        embedding_dim: int = 32,
        num_transformer_layers: int | None = None,
    ):
        super().__init__()
        if conditioning_mode not in CONDITIONING_MODES:
            raise ValueError(
                f"conditioning_mode must be one of {CONDITIONING_MODES}, got {conditioning_mode!r}"
            )
        if conditioning_mode == "embedding":
            raise NotImplementedError(
                "--conditioning_mode embedding (a learned cell-type embedding "
                "concatenated before one shared head) is a documented follow-up "
                "option, not implemented on this pass. Use 'heads'."
            )

        cell_type_tags = list(cell_type_tags)
        if not cell_type_tags:
            raise ValueError("at least one cell-type tag is required")
        if len(set(cell_type_tags)) != len(cell_type_tags):
            raise ValueError(f"duplicate cell-type tags: {cell_type_tags}")
        # nn.ModuleDict keys cannot contain "."; IHEC tags never do, but a
        # confusing KeyError much later is worth one check here.
        bad = [t for t in cell_type_tags if "." in t]
        if bad:
            raise ValueError(f"cell-type tags must not contain '.': {bad}")

        self.cell_type_tags = cell_type_tags
        self.tag_to_index = {tag: i for i, tag in enumerate(cell_type_tags)}
        self.num_labels = num_labels
        self.conditioning_mode = conditioning_mode
        self.embedding_dim = embedding_dim

        if trunk is None:
            # Patch Enformer to bypass transformers version conflict, exactly
            # as EnformerForSequenceClassification does.
            from enformer_pytorch import Enformer

            if not hasattr(Enformer, "all_tied_weights_keys"):
                Enformer.all_tied_weights_keys = property(lambda self: {})

            trunk = Enformer.from_pretrained("EleutherAI/enformer-official-rough")
        if hasattr(trunk, "use_checkpointing"):
            trunk.use_checkpointing = True
        self.enformer = trunk
        self.num_transformer_layers = configure_enformer_transformer_layers(
            self.enformer, num_transformer_layers
        )
        if self.num_transformer_layers == 0 and hasattr(self.enformer, "use_checkpointing"):
            self.enformer.use_checkpointing = False

        emb_dim = int(getattr(self.enformer, "dim", 1536)) * 2
        self.heads = nn.ModuleDict(
            {tag: nn.Linear(emb_dim, num_labels) for tag in cell_type_tags}
        )

    def parameter_summary(self) -> dict[str, int]:
        """Return parameter counts for the configured multitask architecture."""
        return count_enformer_parameters(self)

    def trunk_forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Shared trunk forward -> embeddings [B, 896, 3072]."""
        return self.enformer(input_ids, return_only_embeddings=True)

    def forward(self, input_ids: torch.Tensor, tag_indices: torch.Tensor) -> torch.Tensor:
        """Forward a mixed-cell-type batch.

        The trunk runs once for the whole batch; each cell type's rows are then
        routed through their own head and written back into the right positions,
        so the returned logits line up with the input rows.

        Args:
            input_ids: [B, 196608] integer-encoded DNA.
            tag_indices: [B] cell-type indices into ``cell_type_tags``.

        Returns:
            Logits of shape [B, 896, num_labels].
        """
        embeddings = self.trunk_forward(input_ids)
        outputs = None
        for tag_index in torch.unique(tag_indices):
            mask = tag_indices == tag_index
            head = self.heads[self.cell_type_tags[int(tag_index)]]
            logits = head(embeddings[mask])
            if outputs is None:
                outputs = logits.new_zeros(
                    (embeddings.shape[0], logits.shape[1], logits.shape[2])
                )
            outputs[mask] = logits
        return outputs

    # ----- Checkpointing -----

    def save_split_checkpoint(self, directory: Path | str, extra: dict | None = None) -> Path:
        """Write the shared trunk plus one small file per cell-type head."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        torch.save(self.enformer.state_dict(), directory / "trunk.pt")
        for tag in self.cell_type_tags:
            torch.save(self.heads[tag].state_dict(), directory / f"head_{tag}.pt")

        manifest = {
            "cell_type_tags": self.cell_type_tags,
            "num_labels": self.num_labels,
            "conditioning_mode": self.conditioning_mode,
            "num_transformer_layers": int(self.num_transformer_layers),
            "trunk": "trunk.pt",
            "heads": {tag: f"head_{tag}.pt" for tag in self.cell_type_tags},
        }
        if extra:
            manifest.update(extra)
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return directory

    def monolithic_state_dict(self, tag: str) -> dict:
        """Build an ``EnformerForSequenceClassification`` state dict for one cell type.

        The per-cell head is exactly that model's ``classifier`` layer, so a
        (trunk, head) pair round-trips into the single-checkpoint format the
        existing evaluation and inference paths already understand.
        """
        if tag not in self.tag_to_index:
            raise KeyError(f"unknown cell-type tag {tag!r}; have {self.cell_type_tags}")
        state = {f"enformer.{k}": v for k, v in self.enformer.state_dict().items()}
        for k, v in self.heads[tag].state_dict().items():
            state[f"classifier.{k}"] = v
        return state

    def export_monolithic(self, tag: str, path: Path | str) -> Path:
        """Write the single-file checkpoint for one cell type with architecture metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.monolithic_state_dict(tag),
            "config": {
                "model_type": "EnformerForSequenceClassification",
                "num_labels": int(self.num_labels),
                "num_transformer_layers": int(self.num_transformer_layers),
            },
        }
        torch.save(payload, path)
        return path


def load_split_checkpoint(
    trunk_path: Path | str,
    head_path: Path | str,
    num_labels: int = 18,
    map_location="cpu",
    num_transformer_layers: int | None = None,
) -> EnformerForSequenceClassification:
    """Load a shared trunk + one cell type's head as a standard classifier.

    Returns an ordinary ``EnformerForSequenceClassification`` so that every
    downstream consumer (evaluate_enformer.py, enformer_inference.py) keeps the
    same ``model(input_ids) -> [B, 896, 18]`` interface regardless of whether
    the weights came from a single-cell-type or a multitask run.
    """
    trunk_path = Path(trunk_path)
    head_path = Path(head_path)
    trunk_state = torch.load(trunk_path, map_location=map_location, weights_only=True)
    head_state = torch.load(head_path, map_location=map_location, weights_only=True)

    inferred_layers = infer_transformer_layers_from_state_dict(trunk_state, prefix="")
    manifest_layers = None
    manifest_path = trunk_path.parent / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if "num_transformer_layers" in manifest and manifest["num_transformer_layers"] is not None:
            manifest_layers = int(manifest["num_transformer_layers"])

    if manifest_layers is not None:
        resolved_layers = manifest_layers
        if resolved_layers != inferred_layers:
            raise ValueError(
                f"Split checkpoint manifest '{manifest_path}' declares num_transformer_layers="
                f"{resolved_layers}, but trunk state_dict has {inferred_layers} layer(s)."
            )
    else:
        resolved_layers = inferred_layers

    if num_transformer_layers is not None and int(num_transformer_layers) != resolved_layers:
        raise ValueError(
            f"Requested num_transformer_layers={num_transformer_layers}, but split trunk "
            f"'{trunk_path}' has {resolved_layers} transformer layer(s)."
        )

    model = EnformerForSequenceClassification(
        num_labels=num_labels,
        use_checkpointing=False,
        num_transformer_layers=resolved_layers,
    )
    model.enformer.load_state_dict(trunk_state)
    model.classifier.load_state_dict(head_state)
    return model


def resolve_head_path(trunk_path: Path | str, cell_type_tag: str) -> Path:
    """Head file sitting beside a trunk checkpoint, by naming convention."""
    return Path(trunk_path).parent / f"head_{cell_type_tag}.pt"


class MultiTaskEnformerTrainer:
    """Training loop for the shared-trunk, per-cell-type-head model.

    Mirrors ``EnformerTrainer``'s structure (gradient accumulation via
    ``accelerator.accumulate``, grad clipping on sync steps, periodic rotating
    checkpoints, per-epoch validation with balanced-accuracy checkpoint
    selection) but:

      * loss uses the *per-cell-type* class weights for each row's cell type,
        because class balance differs substantially between cell types;
      * validation is run and reported separately per cell type, since that is
        the comparison the pilot needs, with the mean balanced accuracy across
        cell types used as the single selection score.

    Args:
        model: An ``EnformerMultiCellType`` (or Accelerator-wrapped one).
        optimizer: Optimizer over all parameters (trunk + every head).
        criteria: Mapping of cell-type tag -> loss module carrying that cell
            type's class weights.
        accelerator: Accelerate instance.
        checkpoint_dir: Directory for periodic rotating checkpoints.
        output_dir: Directory for the final split checkpoint.
        best_dir: Directory for the best-scoring epoch's split checkpoint.
        select_by: ``balanced_acc`` (default), ``macro_recall`` or ``val_loss``,
            averaged across cell types.
        export_monolithic_to: Optional mapping of tag -> path; when set, each
            saved checkpoint also writes a single-file export per cell type so
            the existing per-cell-type Stage 3/3b/4 path works unchanged.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criteria: dict,
        accelerator: Accelerator,
        *,
        checkpoint_dir: Path,
        output_dir: Path,
        best_dir: Path | None = None,
        save_every: int = 1000,
        num_checkpoints_to_keep: int = 3,
        log_every: int = 10,
        grad_clip_norm: float | None = 1.0,
        lr_scheduler=None,
        max_steps_per_epoch: int | None = None,
        deterministic: bool = False,
        select_by: str = "balanced_acc",
        max_val_windows: int | None = None,
        export_monolithic_to: dict | None = None,
    ):
        if select_by not in ("balanced_acc", "macro_recall", "val_loss"):
            raise ValueError(f"unsupported select_by: {select_by!r}")

        self.model = model
        self.optimizer = optimizer
        self.criteria = criteria
        self.accelerator = accelerator
        self.lr_scheduler = lr_scheduler
        self.max_steps_per_epoch = max_steps_per_epoch

        self.checkpoint_dir = Path(checkpoint_dir)
        self.output_dir = Path(output_dir)
        self.best_dir = Path(best_dir) if best_dir else self.output_dir / "best"
        self.save_every = save_every
        self.num_checkpoints_to_keep = num_checkpoints_to_keep
        self.log_every = log_every
        self.grad_clip_norm = grad_clip_norm

        self.select_by = select_by
        self.higher_is_better = select_by != "val_loss"
        self.max_val_windows = max_val_windows
        self.export_monolithic_to = export_monolithic_to or {}

        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.epoch_history: list[dict] = []

        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic

        self._saved_checkpoints: list[Path] = []
        self._global_step = 0
        # Cached because _compute_loss runs on every micro-batch and
        # unwrap_model() in that hot loop is pure overhead.
        self.cell_type_tags = list(self._unwrapped().cell_type_tags)
        # Per-cell-type window counts, printed each epoch: the interleaving is
        # supposed to give every cell type a fair share of the trunk's updates,
        # and this is the number that shows whether it actually did.
        self._windows_per_tag = {tag: 0 for tag in self.cell_type_tags}

    def _unwrapped(self) -> EnformerMultiCellType:
        return self.accelerator.unwrap_model(self.model)

    # ----- Training -----

    def train(self, train_dataloader, val_dataloaders: dict | None = None,
              epochs: int = 3) -> dict:
        """Run the multi-epoch multitask training loop.

        Args:
            train_dataloader: Yields ``(inputs, labels, tag_indices)`` batches.
            val_dataloaders: Mapping of cell-type tag -> validation DataLoader
                (each a plain single-cell-type loader over that cell type's
                untouched valid split).
            epochs: Number of epochs.
        """
        if self.accelerator.is_main_process:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.output_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            self.model.train()

            underlying = getattr(train_dataloader, "dataset", None)
            if underlying is not None and hasattr(underlying, "set_epoch"):
                underlying.set_epoch(epoch)

            self._train_one_epoch(train_dataloader, epoch)

            if self.accelerator.is_main_process:
                print(f"\nWindows contributed per cell type through epoch {epoch}: "
                      f"{self._windows_per_tag}")

            if val_dataloaders:
                self._validate_and_select(val_dataloaders, epoch)

        if self.accelerator.is_main_process:
            self.save_checkpoint_set(self.output_dir, epoch=epochs, note="final epoch")
            if self.best_epoch is not None:
                print(f"\nBest epoch by mean {self.select_by}: epoch {self.best_epoch} "
                      f"({self.best_score:.4f})")

        return {
            "select_by": self.select_by,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "windows_seen_per_cell_type": self._windows_per_tag,
            "history": self.epoch_history,
        }

    def _train_one_epoch(self, dataloader, epoch: int) -> None:
        accumulated_loss = 0.0
        micro_steps_in_window = 0
        epoch_optimizer_steps = 0
        tags = self.cell_type_tags

        for inputs, labels, tag_indices in dataloader:
            with self.accelerator.accumulate(self.model):
                with self.accelerator.autocast():
                    outputs = self.model(inputs, tag_indices)
                    loss = self._compute_loss(outputs, labels, tag_indices)

                self.accelerator.backward(loss)

                if self.grad_clip_norm is not None and self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.grad_clip_norm
                    )

                self.optimizer.step()
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()
                self.optimizer.zero_grad()

            for tag_index in tag_indices.detach().cpu().tolist():
                self._windows_per_tag[tags[int(tag_index)]] += 1

            accumulated_loss += loss.item()
            micro_steps_in_window += 1

            if not self.accelerator.sync_gradients:
                continue

            if self._global_step % self.log_every == 0 and self.accelerator.is_main_process:
                avg = accumulated_loss / max(micro_steps_in_window, 1)
                print(f"Epoch {epoch} | Step {self._global_step} | Loss: {avg:.4f}")
                accumulated_loss = 0.0
                micro_steps_in_window = 0

            if (
                self._global_step % self.save_every == 0
                and self._global_step > 0
                and self.accelerator.is_main_process
            ):
                self._save_periodic_checkpoint()

            self._global_step += 1
            epoch_optimizer_steps += 1

            if (
                self.max_steps_per_epoch is not None
                and epoch_optimizer_steps >= self.max_steps_per_epoch
            ):
                if self.accelerator.is_main_process:
                    print(f"Reached max_steps_per_epoch={self.max_steps_per_epoch} "
                          f"optimizer steps; ending epoch {epoch} early.")
                break

    def _compute_loss(self, outputs: torch.Tensor, labels: torch.Tensor,
                      tag_indices: torch.Tensor) -> torch.Tensor:
        """Weighted CE per row, using each row's own cell type's class weights.

        Averaged over rows (not over cell types present), so a batch's loss
        does not depend on how the cell types happened to be distributed
        within it.
        """
        tags = self.cell_type_tags
        total = outputs.new_zeros(())
        count = 0
        for tag_index in torch.unique(tag_indices):
            mask = tag_indices == tag_index
            criterion = self.criteria[tags[int(tag_index)]]
            group_logits = outputs[mask]
            group_labels = labels[mask]
            group_loss = criterion(
                group_logits.float().view(-1, group_logits.size(-1)),
                group_labels.view(-1),
            )
            n = int(mask.sum())
            total = total + group_loss * n
            count += n
        return total / max(count, 1)

    # ----- Validation + selection -----

    def validate_cell_type(self, dataloader, tag: str) -> dict:
        """Validate one cell type through the shared trunk and its own head."""
        self.model.eval()
        model = self._unwrapped()
        tag_index = model.tag_to_index[tag]

        total_loss = 0.0
        steps = 0
        windows = 0
        bins = 0
        confusion = new_confusion(model.num_labels)

        max_windows = self.max_val_windows
        if max_windows is not None and self.accelerator.num_processes > 1:
            max_windows = None

        with torch.no_grad():
            with self.accelerator.autocast():
                for inputs, labels in dataloader:
                    tag_indices = torch.full(
                        (labels.shape[0],), tag_index,
                        dtype=torch.long, device=labels.device,
                    )
                    outputs = self.model(inputs, tag_indices)
                    loss = self._compute_loss(outputs, labels, tag_indices)
                    total_loss += self.accelerator.gather_for_metrics(loss).mean().item()
                    steps += 1

                    preds = outputs.argmax(dim=-1)
                    g_preds, g_labels = self.accelerator.gather_for_metrics((preds, labels))
                    g_preds = g_preds.detach().cpu().numpy()
                    g_labels = g_labels.detach().cpu().numpy()
                    update_confusion(confusion, g_labels, g_preds)
                    bins += g_labels.size
                    windows += g_labels.shape[0]

                    if max_windows is not None and windows >= max_windows:
                        break

        result = {"loss": total_loss / max(steps, 1), "windows": windows, "bins": bins}
        result.update(compute_metrics(confusion))
        return result

    def _validate_and_select(self, val_dataloaders: dict, epoch: int) -> None:
        per_tag = {}
        for tag, loader in val_dataloaders.items():
            result = self.validate_cell_type(loader, tag)
            per_tag[tag] = result

            if self.accelerator.is_main_process:
                # Same line the single-cell-type trainer emits, tagged, so the
                # experiment-log scrapers keep working per cell type.
                print(f"--- Epoch {epoch} [{tag}] Validation Loss: {result['loss']:.4f} ---")
                print()
                print(format_final_report(
                    result, result["bins"],
                    title=f"EPOCH {epoch} VALIDATION METRICS [{tag}]",
                ))
                print()

        if self.select_by == "val_loss":
            score = sum(r["loss"] for r in per_tag.values()) / len(per_tag)
        elif self.select_by == "macro_recall":
            score = sum(macro_recall(r) for r in per_tag.values()) / len(per_tag)
        else:
            score = sum(float(r["balanced_acc"]) for r in per_tag.values()) / len(per_tag)

        improved = (
            self.best_score is None
            or (score > self.best_score if self.higher_is_better else score < self.best_score)
        )

        self.epoch_history.append({
            "epoch": epoch,
            "mean_score": float(score),
            "select_by": self.select_by,
            "per_cell_type": {
                tag: {
                    "val_loss": float(r["loss"]),
                    "balanced_acc": float(r["balanced_acc"]),
                    "overall_acc": float(r["overall_acc"]),
                    "macro_recall": macro_recall(r),
                    "windows": int(r["windows"]),
                }
                for tag, r in per_tag.items()
            },
            "selected": bool(improved),
        })

        if improved:
            self.best_score = score
            self.best_epoch = epoch

        if self.accelerator.is_main_process:
            per_tag_summary = ", ".join(
                f"{tag}={float(r['balanced_acc']):.4f}" for tag, r in per_tag.items()
            )
            print(f"--- Epoch {epoch} mean {self.select_by}: {score:.4f} "
                  f"({per_tag_summary}) "
                  f"({'new best' if improved else f'best remains epoch {self.best_epoch} at {self.best_score:.4f}'}) ---")
            if improved:
                self.save_checkpoint_set(self.best_dir, epoch=epoch, note="best")

    # ----- Checkpointing -----

    def save_checkpoint_set(self, directory: Path, epoch: int, note: str = "") -> None:
        """Write the shared trunk + per-cell-type heads (+ optional exports)."""
        if not self.accelerator.is_main_process:
            return
        model = self._unwrapped()
        model.save_split_checkpoint(directory, extra={
            "epoch": epoch,
            "note": note,
            "select_by": self.select_by,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "history": self.epoch_history,
        })
        print(f"Saved shared trunk + {len(model.cell_type_tags)} head(s) to {directory} ({note})")

        for tag, path in self.export_monolithic_to.items():
            target = Path(path)
            if note == "best":
                target = target.with_name(target.stem + "_best" + target.suffix)
            model.export_monolithic(tag, target)
            print(f"  exported monolithic checkpoint for {tag}: {target}")

    def _save_periodic_checkpoint(self) -> None:
        ckpt_dir = self.checkpoint_dir / f"multitask_step_{self._global_step}"
        print(f"Saving checkpoint to {ckpt_dir}...")
        self._unwrapped().save_split_checkpoint(ckpt_dir, extra={"step": self._global_step})
        self._saved_checkpoints.append(ckpt_dir)
        while len(self._saved_checkpoints) > self.num_checkpoints_to_keep:
            old = self._saved_checkpoints.pop(0)
            for f in old.glob("*"):
                f.unlink()
            old.rmdir()
            print(f"Deleted old checkpoint: {old.name}")

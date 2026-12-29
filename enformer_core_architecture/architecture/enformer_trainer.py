"""Enformer fine-tuning trainer with Accelerate-backed multi-GPU support.

Usage:
    from architecture.enformer_trainer import EnformerForSequenceClassification, EnformerTrainer

    model = EnformerForSequenceClassification(num_labels=18)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    trainer = EnformerTrainer(model, optimizer, criterion, accelerator, checkpoint_dir=...)
    trainer.train(train_dataloader, val_dataloader, epochs=3)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from accelerate import Accelerator

from architecture.metrics import (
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

_TRANSFORMER_KEY_RE = re.compile(r"transformer\.(\d+)\.")
BACKBONE_CHOICES = ("custom_enformer", "genentech_grelu")


class _ExplicitFlagAction(argparse.Action):
    """Argparse action that records whether a defaulted flag was explicitly passed."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def add_backbone_arg(parser: argparse.ArgumentParser) -> None:
    """Register the ``--backbone`` CLI flag on training/eval/inference parsers."""
    parser.add_argument(
        "--backbone",
        type=str,
        default="custom_enformer",
        choices=list(BACKBONE_CHOICES),
        action=_ExplicitFlagAction,
        help="Model backbone architecture: 'custom_enformer' (EleutherAI 251.3M, "
             "default) or 'genentech_grelu' (Genentech/human-chromhmm-fullstack-model "
             "~71.4M 1-transformer trunk loaded via grelu.lightning.LightningModel).",
    )


def resolve_requested_backbone(args: argparse.Namespace) -> str | None:
    """Return explicitly requested ``--backbone`` or ``None`` for checkpoint auto-detection."""
    if getattr(args, "_backbone_explicit", False):
        return getattr(args, "backbone", "custom_enformer")
    return None


def infer_backbone_from_state_dict(state_dict: dict[str, Any]) -> str | None:
    """Infer backbone architecture from ``state_dict`` key prefixes."""
    keys = list(state_dict.keys())
    if any(k.startswith("embedding.") for k in keys) and not any(k.startswith("enformer.") for k in keys):
        return "genentech_grelu"
    if any(k.startswith("enformer.") for k in keys):
        return "custom_enformer"
    return None


def infer_transformer_layers_from_state_dict(
    state_dict: dict[str, Any],
    prefix: str = "enformer.",
) -> int:
    """Infer transformer layer count from ``state_dict`` parameter keys."""
    if prefix == "embedding.":
        pattern = re.compile(r"^embedding\.transformer_tower\.blocks\.(\d+)\.")
    else:
        pattern = re.compile(rf"^{re.escape(prefix)}transformer\.(\d+)\.")
    indices = [
        int(match.group(1))
        for key in state_dict.keys()
        if (match := pattern.match(key)) is not None
    ]
    return (max(indices) + 1) if indices else 0


def configure_enformer_transformer_layers(
    enformer: nn.Module,
    num_transformer_layers: int | None,
) -> int:
    """Bypass or truncate Enformer's transformer tower in place.

    Updates both ``enformer.transformer`` and ``enformer._trunk[4]`` (because
    ``enformer_pytorch.Enformer.__init__`` caches a direct reference to the
    original ``nn.Sequential`` inside ``self._trunk``). When set to ``0``, the
    transformer tower becomes ``nn.Identity()`` and activation checkpointing on
    the trunk is disabled because ``checkpoint_sequential`` requires at least one
    layer.

    Args:
        enformer: ``enformer_pytorch.Enformer`` instance (or test stand-in).
        num_transformer_layers: Desired number of transformer blocks to retain
            (``0`` to bypass all blocks, or ``None`` to keep all blocks intact).

    Returns:
        The active number of transformer layers after configuration.
    """
    if not hasattr(enformer, "transformer"):
        if num_transformer_layers is not None:
            raise ValueError("Trunk module does not expose a '.transformer' attribute.")
        return 0

    if isinstance(enformer.transformer, nn.Identity):
        existing_layers = 0
    else:
        existing_layers = len(list(enformer.transformer.children()))

    if num_transformer_layers is None:
        target_layers = existing_layers
    else:
        target_layers = int(num_transformer_layers)
        if target_layers < 0 or target_layers > existing_layers:
            raise ValueError(
                f"num_transformer_layers must be between 0 and {existing_layers}, "
                f"got {num_transformer_layers}"
            )

    if target_layers == 0:
        enformer.transformer = nn.Identity()
        if hasattr(enformer, "use_checkpointing"):
            enformer.use_checkpointing = False
    elif target_layers < existing_layers:
        kept_blocks = list(enformer.transformer.children())[:target_layers]
        enformer.transformer = nn.Sequential(*kept_blocks)

    trunk_seq = getattr(enformer, "_trunk", None)
    if isinstance(trunk_seq, nn.Sequential) and len(trunk_seq) > 4:
        trunk_seq[4] = enformer.transformer

    return target_layers


def count_enformer_parameters(model: nn.Module) -> dict[str, int]:
    """Compute total, active forward-path, and component parameter counts."""
    def _num_params(mod: nn.Module | None) -> int:
        return sum(p.numel() for p in mod.parameters()) if mod is not None else 0

    total_params = _num_params(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if hasattr(model, "embedding"):
        trunk = model.embedding
        conv_tower = getattr(trunk, "conv_tower", None)
        conv_blocks = list(getattr(conv_tower, "blocks", [])) if conv_tower is not None else []
        stem_params = _num_params(conv_blocks[0]) if conv_blocks else 0
        conv_tower_params = sum(_num_params(b) for b in conv_blocks[1:]) if len(conv_blocks) > 1 else 0
        transformer_params = _num_params(getattr(trunk, "transformer_tower", None))
        final_pointwise_params = _num_params(getattr(trunk, "pointwise_conv", None))
        unused_pretrain_heads_params = 0
    else:
        enformer = getattr(model, "enformer", model)
        stem_params = _num_params(getattr(enformer, "stem", None))
        conv_tower_params = _num_params(getattr(enformer, "conv_tower", None))
        transformer_params = _num_params(getattr(enformer, "transformer", None))
        final_pointwise_params = _num_params(getattr(enformer, "final_pointwise", None))
        unused_pretrain_heads_params = _num_params(getattr(enformer, "_heads", None))

    head_module = (
        getattr(model, "classifier", None)
        or getattr(model, "heads", None)
        or getattr(model, "head", None)
    )
    head_params = _num_params(head_module)
    active_params = total_params - unused_pretrain_heads_params

    return {
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "active_parameters": int(active_params),
        "stem_parameters": int(stem_params),
        "conv_tower_parameters": int(conv_tower_params),
        "transformer_parameters": int(transformer_params),
        "final_pointwise_parameters": int(final_pointwise_params),
        "head_parameters": int(head_params),
        "unused_pretrain_heads_parameters": int(unused_pretrain_heads_params),
    }


def format_parameter_summary(
    summary: dict[str, int],
    num_transformer_layers: int,
    backbone: str = "custom_enformer",
) -> list[str]:
    """Format a human-readable startup parameter breakdown."""
    trunk_params = summary["active_parameters"] - summary["head_parameters"]
    return [
        f"Model Architecture Parameter Summary (backbone={backbone}, num_transformer_layers={num_transformer_layers}):",
        f"  Total model parameters          : {summary['total_parameters']:,} "
        f"({summary['total_parameters'] / 1e6:.2f}M)",
        f"  Active forward-path parameters  : {summary['active_parameters']:,} "
        f"({summary['active_parameters'] / 1e6:.2f}M; trunk={trunk_params:,} / {trunk_params / 1e6:.2f}M, excludes unused pretrained _heads)",
        f"  Trainable parameters            : {summary['trainable_parameters']:,}",
        f"    - Conv stem                   : {summary['stem_parameters']:,}",
        f"    - Conv tower (6 residual blks): {summary['conv_tower_parameters']:,}",
        f"    - Transformer ({num_transformer_layers:2d} layer(s))     : {summary['transformer_parameters']:,}",
        f"    - Final pointwise             : {summary['final_pointwise_parameters']:,}",
        f"    - Task classification head    : {summary['head_parameters']:,}",
        f"    - Unused pretrained _heads    : {summary['unused_pretrain_heads_parameters']:,}",
    ]


def add_transformer_ablation_args(parser: argparse.ArgumentParser) -> None:
    """Register ``--num_transformer_layers`` and ``--no_transformer`` CLI flags."""
    parser.add_argument(
        "--num_transformer_layers",
        type=int,
        default=None,
        help="Number of Enformer transformer blocks to keep (0..11). "
             "For training, defaults to all 11 pretrained blocks; for evaluation/"
             "inference, defaults to auto-detecting from checkpoint metadata/keys. "
             "Set to 0 to bypass the entire transformer tower (conv-only ablation).",
    )
    parser.add_argument(
        "--no_transformer",
        action="store_true",
        default=False,
        help="Shorthand for --num_transformer_layers 0 (conv-only ablation).",
    )


def resolve_num_transformer_layers(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser | None = None,
) -> int | None:
    """Validate and resolve ``--num_transformer_layers`` / ``--no_transformer``."""
    n_layers = getattr(args, "num_transformer_layers", None)
    no_transformer = bool(getattr(args, "no_transformer", False))

    if no_transformer:
        if n_layers is not None and n_layers != 0:
            msg = "--no_transformer cannot be combined with --num_transformer_layers != 0"
            if parser is not None:
                parser.error(msg)
            raise ValueError(msg)
        return 0

    if n_layers is not None and n_layers < 0:
        msg = f"--num_transformer_layers must be >= 0, got {n_layers}"
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)

    return n_layers


def extract_state_dict_and_config(raw_ckpt: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize either a plain ``state_dict`` or a ``{state_dict, config}`` checkpoint."""
    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], dict):
        cfg = raw_ckpt.get("config") or raw_ckpt.get("metadata") or {}
        return raw_ckpt["state_dict"], dict(cfg)
    return raw_ckpt, {}


class EnformerForSequenceClassification(nn.Module):
    """Wraps a pretrained Enformer trunk with a linear classification head.

    Enformer produces embeddings of shape [B, 896, 3072]. This module
    projects each of the 896 genomic bins to ``num_labels`` class logits,
    yielding output of shape [B, 896, num_labels].

    Args:
        num_labels: Number of chromatin state classes. Defaults to 18.
        use_checkpointing: Whether to enable activation checkpointing on the
            transformer trunk. Defaults to True to avoid CUDA out-of-memory.
            Automatically disabled when ``num_transformer_layers == 0``.
        num_transformer_layers: Optional number of transformer layers to retain
            (``0`` bypasses the transformer tower with ``nn.Identity()``).
            Defaults to ``None`` (keeps all 11 pretrained transformer layers).
        trunk: Optional pre-instantiated Enformer trunk (primarily for tests).
    """

    def __init__(
        self,
        num_labels: int = 18,
        use_checkpointing: bool = True,
        num_transformer_layers: int | None = None,
        trunk: nn.Module | None = None,
    ):
        super().__init__()
        if trunk is None:
            # Patch Enformer to bypass transformers version conflict
            from enformer_pytorch import Enformer

            if not hasattr(Enformer, "all_tied_weights_keys"):
                Enformer.all_tied_weights_keys = property(lambda self: {})

            self.enformer = Enformer.from_pretrained("EleutherAI/enformer-official-rough")
        else:
            self.enformer = trunk

        if hasattr(self.enformer, "use_checkpointing"):
            self.enformer.use_checkpointing = use_checkpointing

        self.num_labels = int(num_labels)
        self.num_transformer_layers = configure_enformer_transformer_layers(
            self.enformer, num_transformer_layers
        )
        # Re-assert disabled checkpointing when 0 transformer layers remain
        if self.num_transformer_layers == 0 and hasattr(self.enformer, "use_checkpointing"):
            self.enformer.use_checkpointing = False

        emb_dim = int(getattr(self.enformer, "dim", 1536)) * 2
        self.classifier = nn.Linear(emb_dim, self.num_labels)

    def get_checkpoint_config(self) -> dict[str, Any]:
        """Return primitive metadata saved alongside model weights."""
        return {
            "model_type": "EnformerForSequenceClassification",
            "backbone": "custom_enformer",
            "num_labels": int(self.num_labels),
            "num_transformer_layers": int(self.num_transformer_layers),
        }

    def parameter_summary(self) -> dict[str, int]:
        """Return parameter counts for the configured architecture."""
        return count_enformer_parameters(self)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeddings = self.enformer(input_ids, return_only_embeddings=True)  # [B, 896, 3072]
        return self.classifier(embeddings)  # [B, 896, num_labels]


def build_classification_model(
    *,
    backbone: str = "custom_enformer",
    num_labels: int = 18,
    use_checkpointing: bool = True,
    num_transformer_layers: int | None = None,
    genentech_ckpt_path: str | Path | None = None,
    trunk: nn.Module | None = None,
) -> nn.Module:
    """Construct the requested sequence-classification backbone model."""
    if backbone == "custom_enformer":
        return EnformerForSequenceClassification(
            num_labels=num_labels,
            use_checkpointing=use_checkpointing,
            num_transformer_layers=num_transformer_layers,
            trunk=trunk,
        )
    if backbone == "genentech_grelu":
        from architecture.genentech_model import GenentechGReluForSequenceClassification

        if trunk is not None:
            model = GenentechGReluForSequenceClassification(
                num_labels=num_labels,
                crop_len=320,
                use_checkpointing=use_checkpointing,
                embedding=trunk,
            )
        else:
            model = GenentechGReluForSequenceClassification.from_pretrained(
                ckpt_path=genentech_ckpt_path,
                num_labels=num_labels,
                crop_len=320,
                verbose=True,
            )
        if num_transformer_layers is not None and int(num_transformer_layers) != model.num_transformer_layers:
            raise ValueError(
                f"backbone='genentech_grelu' uses {model.num_transformer_layers} transformer layer(s) "
                f"from Genentech/human-chromhmm-fullstack-model; got --num_transformer_layers={num_transformer_layers}."
            )
        return model
    raise ValueError(f"Unknown backbone {backbone!r}; expected one of {BACKBONE_CHOICES}")


def load_enformer_checkpoint(
    ckpt_path: Path | str,
    *,
    backbone: str | None = None,
    num_labels: int = 18,
    num_transformer_layers: int | None = None,
    map_location: str | torch.device = "cpu",
    use_checkpointing: bool = False,
    trunk: nn.Module | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a saved checkpoint and reconstruct ``custom_enformer`` or ``genentech_grelu``.

    Handles legacy plain ``state_dict`` checkpoints as well as metadata-wrapped
    ``{"state_dict", "config"}`` checkpoints saved by ``EnformerTrainer``.
    """
    ckpt_path = Path(ckpt_path)
    raw = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    state_dict, ckpt_config = extract_state_dict_and_config(raw)

    meta_backbone = ckpt_config.get("backbone")
    if meta_backbone is not None:
        resolved_backbone = str(meta_backbone)
    elif "GenentechGRelu" in str(ckpt_config.get("model_type", "")):
        resolved_backbone = "genentech_grelu"
    else:
        resolved_backbone = infer_backbone_from_state_dict(state_dict) or backbone or "custom_enformer"

    if resolved_backbone not in BACKBONE_CHOICES:
        raise ValueError(
            f"Checkpoint '{ckpt_path}' declares unsupported backbone={resolved_backbone!r}."
        )
    if backbone is not None and backbone != resolved_backbone:
        raise ValueError(
            f"Requested backbone={backbone!r}, but checkpoint '{ckpt_path}' "
            f"has backbone={resolved_backbone!r}."
        )

    prefix = "embedding." if resolved_backbone == "genentech_grelu" else "enformer."
    inferred_layers = infer_transformer_layers_from_state_dict(state_dict, prefix=prefix)
    meta_layers = ckpt_config.get("num_transformer_layers")

    if meta_layers is not None:
        resolved_layers = int(meta_layers)
        if resolved_layers != inferred_layers:
            raise ValueError(
                f"Checkpoint '{ckpt_path}' metadata declares num_transformer_layers={resolved_layers}, "
                f"but state_dict keys contain {inferred_layers} transformer layer(s)."
            )
    else:
        resolved_layers = inferred_layers

    if num_transformer_layers is not None and int(num_transformer_layers) != resolved_layers:
        raise ValueError(
            f"Requested num_transformer_layers={num_transformer_layers}, but checkpoint "
            f"'{ckpt_path}' has {resolved_layers} transformer layer(s)."
        )

    resolved_labels = int(
        ckpt_config.get(
            "num_labels",
            state_dict["classifier.weight"].shape[0]
            if "classifier.weight" in state_dict
            else num_labels,
        )
    )

    if resolved_backbone == "genentech_grelu":
        from architecture.genentech_model import GenentechGReluForSequenceClassification

        model: nn.Module = GenentechGReluForSequenceClassification(
            num_labels=resolved_labels,
            crop_len=int(ckpt_config.get("crop_len", 320)),
            n_transformers=resolved_layers or 1,
            channels=int(ckpt_config.get("channels", 1536)),
            n_conv=int(ckpt_config.get("n_conv", 7)),
            n_heads=int(ckpt_config.get("n_heads", 8)),
            key_len=int(ckpt_config.get("key_len", 64)),
            use_checkpointing=use_checkpointing,
            embedding=trunk,
            load_pretrained=False,
        )
    else:
        model = EnformerForSequenceClassification(
            num_labels=resolved_labels,
            use_checkpointing=use_checkpointing,
            num_transformer_layers=resolved_layers,
            trunk=trunk,
        )

    model.load_state_dict(state_dict, strict=True)
    return model, {
        "backbone": resolved_backbone,
        "num_labels": resolved_labels,
        "num_transformer_layers": resolved_layers,
        "from_metadata": meta_layers is not None or meta_backbone is not None,
        "config": ckpt_config,
    }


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
                same ``architecture.metrics`` code the standalone evaluator uses.
            max_windows: Optional cap on windows evaluated (single-process
                only).

        Returns:
            Dict with ``loss``, ``windows``, ``bins``, and -- when
            ``with_metrics`` -- the keys returned by
            ``architecture.metrics.compute_metrics``.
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

    def _build_checkpoint_payload(self, unwrapped: nn.Module) -> Any:
        """Build checkpoint payload, embedding architecture config when available."""
        state_dict = unwrapped.state_dict()
        if hasattr(unwrapped, "get_checkpoint_config"):
            return {
                "state_dict": state_dict,
                "config": unwrapped.get_checkpoint_config(),
            }
        return state_dict

    def _write_best_metadata(self) -> None:
        """Record which epoch produced ``best_model_path`` and why."""
        if self.best_model_path is None:
            return
        meta_path = self.best_model_path.with_suffix(".best.json")
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "select_by": self.select_by,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "checkpoint": str(self.best_model_path),
            "history": self.epoch_history,
        }
        unwrapped = self.accelerator.unwrap_model(self.model)
        if hasattr(unwrapped, "get_checkpoint_config"):
            payload["model_config"] = unwrapped.get_checkpoint_config()
        meta_path.write_text(json.dumps(payload, indent=2))

    def save_model(self, path: Path | str) -> None:
        """Save the unwrapped model state dict (plus architecture metadata if supported).

        Args:
            path: File path where the model checkpoint will be saved.
        """
        if self.accelerator.is_main_process:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            unwrapped = self.accelerator.unwrap_model(self.model)
            torch.save(self._build_checkpoint_payload(unwrapped), path)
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
        torch.save(self._build_checkpoint_payload(unwrapped), ckpt_path)

        self._saved_checkpoints.append(ckpt_path)
        self._rotate_checkpoints()

    def _rotate_checkpoints(self) -> None:
        while len(self._saved_checkpoints) > self.num_checkpoints_to_keep:
            old = self._saved_checkpoints.pop(0)
            old.unlink()
            print(f"Deleted old checkpoint: {old.name}")

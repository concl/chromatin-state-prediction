"""Genentech Enformer Architecture and Pretrained Weight Adaptation.

Implements Genentech's Enformer architecture (from grelu) adapted for our 18-class
cell-specific chromatin-state prediction task, preserving pretrained Enformer trunk
weights and initializing a custom 18-class head.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from grelu.model.heads import ConvHead
from grelu.model.trunks.enformer import EnformerTrunk
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)

GENENTECH_FULLSTACK_REPO = "Genentech/human-chromhmm-fullstack-model"
GENENTECH_BASE_ENFORMER_REPO = "Genentech/enformer-model"
GENENTECH_SCRATCH_CKPT = Path("/u/scratch/a/aparikh/enformer/models/model.ckpt")
GENENTECH_SCRATCH_BASE_H5 = Path("/u/scratch/a/aparikh/enformer/models/human_state_dict.h5")

BACKBONE_CHOICES = ("genentech_pruned", "full_enformer")
DEFAULT_BACKBONE = "genentech_pruned"
BACKBONE_N_TRANSFORMERS = {
    "genentech_pruned": 1,
    "full_enformer": 11,
}
VALID_CHECKPOINTING_MODES = ("auto", "true", "false")
_GENENTECH_TX_KEY_RE = re.compile(r"^(?:model\.)?embedding\.transformer_tower\.blocks\.(\d+)\.")


class _TrackExplicitBackboneAction(argparse.Action):
    """Argparse action preserving default while recording whether ``--backbone`` was passed."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, f"_{self.dest}_explicit", True)


def add_genentech_backbone_args(
    parser: argparse.ArgumentParser,
    *,
    track_explicit: bool = False,
    include_checkpointing: bool = False,
) -> None:
    """Register ``--backbone`` (and optionally ``--gradient_checkpointing``) CLI flags."""
    kwargs: Dict[str, Any] = {
        "type": str,
        "default": DEFAULT_BACKBONE,
        "choices": list(BACKBONE_CHOICES),
        "help": (
            "Enformer trunk inside Genentech's gReLU architecture: "
            "'genentech_pruned' (1 transformer layer, 71.4M backbone, default) or "
            "'full_enformer' (all 11 pretrained transformer layers, 229.8M active trunk "
            "from the 251.3M-class Enformer model)."
        ),
    }
    if track_explicit:
        kwargs["action"] = _TrackExplicitBackboneAction
    parser.add_argument("--backbone", **kwargs)

    if include_checkpointing:
        parser.add_argument(
            "--gradient_checkpointing",
            type=str,
            default="auto",
            choices=list(VALID_CHECKPOINTING_MODES),
            help=(
                "Activation checkpointing mode during training: 'auto' enables "
                "transformer checkpointing on CUDA when n_transformers > 1."
            ),
        )


def resolve_explicit_backbone(args: argparse.Namespace) -> Optional[str]:
    """Return explicitly passed ``--backbone`` value, or ``None`` if left at default."""
    if getattr(args, "_backbone_explicit", False):
        return str(args.backbone)
    return None


def infer_genentech_transformer_layers_from_state_dict(state_dict: Dict[str, Any]) -> int:
    """Infer transformer block count from ``embedding.transformer_tower.blocks.<idx>`` keys."""
    indices = [
        int(match.group(1))
        for key in state_dict.keys()
        if (match := _GENENTECH_TX_KEY_RE.match(key)) is not None
    ]
    return (max(indices) + 1) if indices else 0


def normalize_genentech_state_dict(
    raw_ckpt: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Normalize plain ``state_dict``, metadata-wrapped ``.pt``, or Lightning ``.ckpt`` payloads."""
    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], dict):
        state_dict = dict(raw_ckpt["state_dict"])
        cfg = dict(raw_ckpt.get("config") or raw_ckpt.get("metadata") or {})
        if not cfg and isinstance(raw_ckpt.get("hyper_parameters"), dict):
            mp = raw_ckpt["hyper_parameters"].get("model_params", {})
            if mp:
                cfg = {
                    "n_transformers": mp.get("n_transformers"),
                    "num_labels": mp.get("n_tasks"),
                    "crop_len": mp.get("crop_len"),
                }
    elif isinstance(raw_ckpt, dict):
        state_dict = dict(raw_ckpt)
        cfg = {}
    else:
        raise TypeError(f"Unsupported checkpoint payload type: {type(raw_ckpt)}")

    if any(k.startswith("model.") for k in state_dict.keys()):
        state_dict = {
            (k[len("model.") :] if k.startswith("model.") else k): v
            for k, v in state_dict.items()
        }
    return state_dict, cfg


def resolve_pretrained_checkpoint_path(
    backbone: str = DEFAULT_BACKBONE,
    ckpt_path: str | Path | None = None,
    *,
    verbose: bool = True,
) -> Path:
    """Locate pretrained weights for ``genentech_pruned`` or ``full_enformer``."""
    if backbone not in BACKBONE_CHOICES:
        raise ValueError(f"backbone must be one of {BACKBONE_CHOICES}, got {backbone!r}")

    if ckpt_path is not None:
        resolved = Path(ckpt_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Pretrained checkpoint not found at {resolved}")
        return resolved

    if backbone == "genentech_pruned":
        scratch_ckpt = GENENTECH_SCRATCH_CKPT
        repo_id = GENENTECH_FULLSTACK_REPO
        filename = "model.ckpt"
        cache_glob = ".cache/huggingface/hub/models--Genentech--human-chromhmm-fullstack-model/snapshots/*/model.ckpt"
    else:
        scratch_ckpt = GENENTECH_SCRATCH_BASE_H5
        repo_id = GENENTECH_BASE_ENFORMER_REPO
        filename = "human_state_dict.h5"
        cache_glob = ".cache/huggingface/hub/models--Genentech--enformer-model/snapshots/*/human_state_dict.h5"

    if scratch_ckpt.exists():
        if verbose:
            print(f"Found cached {backbone} checkpoint on scratch: {scratch_ckpt}")
        return scratch_ckpt.resolve()

    local_matches = sorted(glob.glob(str(Path.home() / cache_glob)))
    if local_matches and Path(local_matches[0]).exists():
        resolved = Path(local_matches[0]).resolve()
        if verbose:
            print(f"Found cached {backbone} checkpoint: {resolved}")
        return resolved

    from huggingface_hub import hf_hub_download

    if verbose:
        print(f"Downloading {backbone} checkpoint from Hugging Face: {repo_id}/{filename}...")
    return Path(hf_hub_download(repo_id=repo_id, filename=filename)).resolve()


def resolve_genentech_ckpt_path(ckpt_path: str | Path | None = None, *, verbose: bool = True) -> Path:
    """Locate Genentech's ``model.ckpt`` on scratch, HF cache, or via Hugging Face Hub."""
    return resolve_pretrained_checkpoint_path(
        backbone="genentech_pruned",
        ckpt_path=ckpt_path,
        verbose=verbose,
    )


@contextlib.contextmanager
def _local_base_weights_fallback(local_h5: Path):
    """Temporarily serve cached ``human_state_dict.h5`` if an offline node cannot reach HF Hub."""
    import grelu.resources as grelu_resources

    orig_download = grelu_resources.download_model

    def _patched_download(repo_id: str, filename: str = "model.ckpt", **kwargs) -> str:
        if repo_id == "Genentech/enformer-model" and filename == "human_state_dict.h5" and local_h5.exists():
            return str(local_h5)
        return orig_download(repo_id=repo_id, filename=filename, **kwargs)

    grelu_resources.download_model = _patched_download
    try:
        yield
    finally:
        grelu_resources.download_model = orig_download


def _load_grelu_lightning_model(ckpt_path: Path, *, verbose: bool = True):
    """Load ``Genentech/human-chromhmm-fullstack-model`` via ``grelu.lightning.LightningModel``."""
    from grelu.lightning import LightningModel

    if verbose:
        print(f"Loading Genentech gReLU LightningModel from {ckpt_path} ...")
    try:
        return LightningModel.load_from_checkpoint(
            str(ckpt_path), map_location="cpu", weights_only=False
        )
    except Exception as exc:
        # EnformerPretrainedModel.__init__ calls download_model("Genentech/enformer-model",
        # "human_state_dict.h5") before Lightning overwrites weights from model.ckpt.
        # On offline compute nodes without HF cache access, fall back to scratch h5 if present.
        if GENENTECH_SCRATCH_BASE_H5.exists():
            if verbose:
                print(
                    f"Direct Lightning load failed ({exc}); retrying with cached base weights "
                    f"at {GENENTECH_SCRATCH_BASE_H5}..."
                )
            with _local_base_weights_fallback(GENENTECH_SCRATCH_BASE_H5):
                return LightningModel.load_from_checkpoint(
                    str(ckpt_path), map_location="cpu", weights_only=False
                )
        raise


class GenentechGReluForSequenceClassification(nn.Module):
    """Genentech's pruned 1-transformer gReLU Enformer plugged into our 18-state pipeline.

    Loads the pruned ``EnformerTrunk`` (~71.4M params, 1 transformer block) from
    ``Genentech/human-chromhmm-fullstack-model`` via ``grelu.lightning.LightningModel``
    and replaces its 16-state head with an 18-class ``nn.Linear(3072, 18)`` head
    matching ``EnformerForSequenceClassification``'s initialization and interface.

    Inputs from ``ShardedChromatinDataset`` (``[B, 196608]`` nucleotide IDs) as well
    as one-hot ``[B, 4, L]`` or ``[B, L, 4]`` tensors are normalized to ``[B, 4, L]``
    float32 for the gReLU trunk. Central ``896`` bins (``crop_len=320``) are projected
    to ``[B, 896, 18]`` logits for exact parity with ``CrossEntropyLoss`` and evaluation.
    """

    def __init__(
        self,
        num_labels: int = 18,
        crop_len: int = 320,
        n_transformers: int = 1,
        channels: int = 1536,
        n_conv: int = 7,
        n_heads: int = 8,
        key_len: int = 64,
        attn_dropout: float = 0.05,
        pos_dropout: float = 0.01,
        ff_dropout: float = 0.4,
        use_checkpointing: bool = True,
        embedding: nn.Module | None = None,
        load_pretrained: bool = False,
        ckpt_path: str | Path | None = None,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        del use_checkpointing  # EnformerTrunk does not use gradient checkpointing
        self.num_labels = int(num_labels)
        self.crop_len = int(crop_len)
        self.channels = int(channels)
        self.n_conv = int(n_conv)
        self.n_heads = int(n_heads)
        self.key_len = int(key_len)

        if embedding is not None:
            self.embedding = embedding
        elif load_pretrained:
            resolved_ckpt = resolve_genentech_ckpt_path(ckpt_path, verbose=verbose)
            lightning_model = _load_grelu_lightning_model(resolved_ckpt, verbose=verbose)
            model_params = dict(getattr(lightning_model, "model_params", {}) or {})
            n_transformers = int(model_params.get("n_transformers", n_transformers))
            self.embedding = lightning_model.model.embedding
        else:
            self.embedding = EnformerTrunk(
                n_conv=self.n_conv,
                channels=self.channels,
                n_transformers=int(n_transformers),
                n_heads=self.n_heads,
                key_len=self.key_len,
                attn_dropout=attn_dropout,
                pos_dropout=pos_dropout,
                ff_dropout=ff_dropout,
                crop_len=0,
            )

        if hasattr(self.embedding, "conv_tower") and hasattr(self.embedding.conv_tower, "blocks"):
            self.n_conv = len(self.embedding.conv_tower.blocks)
        if hasattr(self.embedding, "pointwise_conv") and hasattr(self.embedding.pointwise_conv, "conv"):
            out_ch = getattr(self.embedding.pointwise_conv.conv, "out_channels", 2 * self.channels)
            self.channels = int(out_ch) // 2
        blocks = getattr(getattr(self.embedding, "transformer_tower", None), "blocks", None)
        if blocks and len(blocks) > 0 and hasattr(blocks[0], "mha"):
            mha = blocks[0].mha
            if hasattr(mha, "heads"):
                self.n_heads = int(mha.heads)
            if hasattr(mha, "to_q") and hasattr(mha.to_q, "out_features") and self.n_heads > 0:
                self.key_len = int(mha.to_q.out_features) // self.n_heads

        blocks = getattr(getattr(self.embedding, "transformer_tower", None), "blocks", None)
        self.num_transformer_layers = len(blocks) if blocks is not None else int(n_transformers)
        self.n_transformers = self.num_transformer_layers

        emb_dim = 2 * self.channels
        self.classifier = nn.Linear(emb_dim, self.num_labels)

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path | None = None,
        num_labels: int = 18,
        crop_len: int = 320,
        verbose: bool = True,
    ) -> "GenentechGReluForSequenceClassification":
        """Instantiate from ``Genentech/human-chromhmm-fullstack-model`` via ``LightningModel``."""
        return cls(
            num_labels=num_labels,
            crop_len=crop_len,
            load_pretrained=True,
            ckpt_path=ckpt_path,
            verbose=verbose,
        )

    @staticmethod
    def _prepare_inputs(x: torch.Tensor) -> torch.Tensor:
        """Convert ``[B, L]`` token IDs or ``[B, 4, L]``/``[B, L, 4]`` one-hot to ``[B, 4, L]``."""
        if x.dim() == 2:
            # ShardedChromatinDataset encodes A=0, C=1, G=2, T=3, N/other=4 -> zero vector for N.
            idx = torch.where((x >= 0) & (x <= 3), x.long(), 4)
            one_hot = F.one_hot(idx, num_classes=5)[:, :, :4]
            return one_hot.permute(0, 2, 1).contiguous().to(dtype=torch.float32)
        if x.dim() == 3:
            if x.size(1) == 4:
                return x.to(dtype=torch.float32)
            if x.size(2) == 4:
                return x.permute(0, 2, 1).contiguous().to(dtype=torch.float32)
            raise ValueError(f"Expected 4 nucleotide channels in input, got shape {tuple(x.shape)}")
        raise ValueError(f"Expected 2D or 3D input tensor, got shape {tuple(x.shape)}")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x_one_hot = self._prepare_inputs(input_ids)  # [B, 4, 196608]
        emb = self.embedding(x_one_hot)  # [B, 3072, 1536]
        if self.crop_len > 0:
            emb = emb[:, :, self.crop_len : -self.crop_len]  # [B, 3072, 896]
        return self.classifier(emb.transpose(1, 2))  # [B, 896, num_labels]

    def get_checkpoint_config(self) -> dict[str, Any]:
        """Return primitive metadata saved alongside model weights."""
        return {
            "model_type": "GenentechGReluForSequenceClassification",
            "backbone": "genentech_grelu",
            "num_labels": int(self.num_labels),
            "num_transformer_layers": int(self.num_transformer_layers),
            "crop_len": int(self.crop_len),
            "channels": int(self.channels),
            "n_conv": int(self.n_conv),
            "n_heads": int(self.n_heads),
            "key_len": int(self.key_len),
            "pretrained_repo": GENENTECH_FULLSTACK_REPO,
        }

    def parameter_summary(self) -> dict[str, int]:
        """Return parameter counts for the configured architecture."""
        from architecture.enformer_trainer import count_enformer_parameters

        return count_enformer_parameters(self)


class GenentechEnformerForSequenceClassification(nn.Module):
    """Enformer sequence classification model based on Genentech's gReLU architecture.

    Wraps Genentech's ``EnformerTrunk`` backbone with a 1x1 ``ConvHead`` tailored to
    predict chromatin state logits. Accepts nucleotide sequences either as integer
    indices ``[B, L]`` or one-hot tensors ``[B, 4, L]`` / ``[B, L, 4]``, runs the
    trunk over all 1,536 bins, crops ``crop_len`` flank bins (320 -> 896 central bins),
    and outputs logits of shape ``[B, num_bins, num_labels]`` (default ``[B, 896, 18]``).

    Supports both ``backbone='genentech_pruned'`` (1 transformer layer, 71.4M trunk)
    and ``backbone='full_enformer'`` (all 11 pretrained transformer layers intact,
    229.8M active trunk from the 251.3M-class Enformer model).
    """

    def __init__(
        self,
        num_labels: int = 18,
        crop_len: int = 320,
        n_transformers: int | None = None,
        n_conv: int = 7,
        channels: int = 1536,
        n_heads: int = 8,
        key_len: int = 64,
        attn_dropout: float = 0.05,
        pos_dropout: float = 0.01,
        ff_dropout: float = 0.4,
        backbone: str | None = None,
        gradient_checkpointing: bool | str = "auto",
    ) -> None:
        super().__init__()
        if backbone is None:
            resolved_n_tx = 1 if n_transformers is None else int(n_transformers)
            resolved_backbone = "full_enformer" if resolved_n_tx == 11 else "genentech_pruned"
        else:
            if backbone not in BACKBONE_CHOICES:
                raise ValueError(f"backbone must be one of {BACKBONE_CHOICES}, got {backbone!r}")
            resolved_backbone = backbone
            expected_n_tx = BACKBONE_N_TRANSFORMERS[resolved_backbone]
            resolved_n_tx = expected_n_tx if n_transformers is None else int(n_transformers)
            if resolved_n_tx != expected_n_tx:
                raise ValueError(
                    f"backbone={resolved_backbone!r} expects n_transformers={expected_n_tx}, "
                    f"got {resolved_n_tx}"
                )

        if resolved_n_tx < 1:
            raise ValueError(f"n_transformers must be >= 1, got {resolved_n_tx}")
        if int(n_conv) < 3:
            raise ValueError(f"n_conv must be >= 3 for EnformerConvTower, got {n_conv}")

        self.num_labels = int(num_labels)
        self.crop_len = int(crop_len)
        self.backbone = resolved_backbone
        self.n_transformers = resolved_n_tx
        self.num_transformer_layers = resolved_n_tx
        self.n_conv = int(n_conv)
        self.channels = int(channels)
        self.n_heads = int(n_heads)
        self.key_len = int(key_len)
        self.attn_dropout = float(attn_dropout)
        self.pos_dropout = float(pos_dropout)
        self.ff_dropout = float(ff_dropout)
        self.gradient_checkpointing = self._normalize_checkpointing_mode(gradient_checkpointing)

        # Pretrained Enformer trunk (7 conv blocks downsampling 128x + transformer blocks)
        # Instantiated with crop_len=0 to match the pretrained checkpoint architecture
        self.embedding = EnformerTrunk(
            n_conv=self.n_conv,
            channels=self.channels,
            n_transformers=self.n_transformers,
            n_heads=self.n_heads,
            key_len=self.key_len,
            attn_dropout=self.attn_dropout,
            pos_dropout=self.pos_dropout,
            ff_dropout=self.ff_dropout,
            crop_len=0,
        )

        # Output head: 1x1 conv mapping 2*channels (3072) to num_labels (18), no pooling
        self.head = ConvHead(
            n_tasks=self.num_labels,
            in_channels=2 * self.channels,
            act_func=None,
            norm=False,
            pool_func=None,
        )

        # Initialize the new head weights
        self._init_head()

    @staticmethod
    def _normalize_checkpointing_mode(mode: bool | str) -> str:
        if isinstance(mode, bool):
            return "true" if mode else "false"
        norm = str(mode).strip().lower()
        if norm not in VALID_CHECKPOINTING_MODES:
            raise ValueError(
                f"gradient_checkpointing must be one of {VALID_CHECKPOINTING_MODES}, got {mode!r}"
            )
        return norm

    def _init_head(self) -> None:
        """Initialize the 18-class classification head."""
        conv_layer = self.head.channel_transform.conv.layer
        nn.init.kaiming_normal_(conv_layer.weight, mode="fan_out", nonlinearity="relu")
        if conv_layer.bias is not None:
            nn.init.zeros_(conv_layer.bias)

    def _should_checkpoint_transformer(self, x: torch.Tensor) -> bool:
        if not (self.training and torch.is_grad_enabled()):
            return False
        if self.gradient_checkpointing == "false":
            return False
        if self.gradient_checkpointing == "true":
            return True
        return self.n_transformers > 1 and x.is_cuda

    def _should_checkpoint_conv(self, x: torch.Tensor) -> bool:
        if not (self.training and torch.is_grad_enabled() and x.is_cuda):
            return False
        if self.gradient_checkpointing == "false" or self.n_transformers <= 1:
            return False
        return torch.cuda.get_device_properties(x.device).total_memory < 16 * 1024**3

    def _forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Run EnformerTrunk with optional activation checkpointing over transformer blocks."""
        ckpt_tx = self._should_checkpoint_transformer(x)
        ckpt_conv = self._should_checkpoint_conv(x)
        if not ckpt_tx and not ckpt_conv:
            return self.embedding(x)

        for idx, block in enumerate(self.embedding.conv_tower.blocks):
            if ckpt_conv and idx >= 1:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = rearrange(x, "b t l -> b l t")
        for block in self.embedding.transformer_tower.blocks:
            if ckpt_tx:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = rearrange(x, "b l t -> b t l")

        x = self.embedding.pointwise_conv(x)
        x = self.embedding.act(x)
        x = self.embedding.crop(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Can be:
               - ``[B, L]`` integer indices (0=A, 1=C, 2=G, 3=T, 4=N)
               - ``[B, 4, L]`` one-hot float tensor
               - ``[B, L, 4]`` one-hot float tensor

        Returns:
            Logits of shape ``[B, num_bins, num_labels]``, e.g. ``[B, 896, 18]``.
        """
        # Format input to [B, 4, L]
        if x.dim() == 2:
            # Vectorized integer nucleotide indices -> one-hot float tensor
            # A=0 -> [1,0,0,0], C=1 -> [0,1,0,0], G=2 -> [0,0,1,0], T=3 -> [0,0,0,1], N=4 -> [0,0,0,0]
            x_one_hot = F.one_hot(x.clamp(0, 4), num_classes=5)[:, :, :4]  # [B, L, 4]
            x = x_one_hot.transpose(1, 2).to(dtype=torch.float32)           # [B, 4, L]
        elif x.dim() == 3:
            if x.size(1) == 4:
                x = x.to(dtype=torch.float32)
            elif x.size(2) == 4:
                x = x.transpose(1, 2).to(dtype=torch.float32)
            else:
                raise ValueError(f"Expected 4 nucleotide channels in input, got shape {x.shape}")
        else:
            raise ValueError(f"Expected 2D or 3D input tensor, got shape {x.shape}")

        # Trunk forward pass: [B, 4, 196608] -> [B, 3072, 1536]
        emb = self._forward_embedding(x)

        # Crop central bins if crop_len > 0 (e.g. 320 bins from each flank -> 896 central bins)
        if self.crop_len > 0:
            emb = emb[:, :, self.crop_len : -self.crop_len]

        # Head forward pass: [B, 3072, 896] -> [B, num_labels, 896]
        logits = self.head(emb)

        # Transpose to [B, 896, num_labels] to match downstream loss and metrics
        return logits.transpose(1, 2)

    def get_checkpoint_config(self) -> Dict[str, Any]:
        """Return architecture metadata saved alongside weights by ``EnformerTrainer``."""
        return {
            "model_type": "GenentechEnformerForSequenceClassification",
            "backbone": self.backbone,
            "num_labels": int(self.num_labels),
            "crop_len": int(self.crop_len),
            "n_transformers": int(self.n_transformers),
            "num_transformer_layers": int(self.n_transformers),
            "n_conv": int(self.n_conv),
            "channels": int(self.channels),
            "n_heads": int(self.n_heads),
            "key_len": int(self.key_len),
            "attn_dropout": float(self.attn_dropout),
            "pos_dropout": float(self.pos_dropout),
            "ff_dropout": float(self.ff_dropout),
        }

    def parameter_summary(self) -> Dict[str, int]:
        """Compute total, active, and per-component parameter counts."""
        def _count(mod: Optional[nn.Module]) -> int:
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0

        total_params = _count(self)
        trainable_params = int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        backbone_params = _count(self.embedding)
        head_params = _count(self.head)

        return {
            "total_parameters": total_params,
            "active_parameters": total_params,
            "trainable_parameters": trainable_params,
            "backbone_parameters": backbone_params,
            "conv_tower_parameters": _count(self.embedding.conv_tower),
            "transformer_parameters": _count(self.embedding.transformer_tower),
            "pointwise_conv_parameters": _count(self.embedding.pointwise_conv),
            "head_parameters": head_params,
        }

    @classmethod
    def load_from_genentech_checkpoint(
        cls,
        ckpt_path: str | Path | None = None,
        num_labels: int = 18,
        crop_len: int = 320,
        map_location: str | torch.device = "cpu",
        verbose: bool = True,
        num_classes: int | None = None,
        backbone: str = DEFAULT_BACKBONE,
        gradient_checkpointing: bool | str = "auto",
    ) -> Tuple[GenentechEnformerForSequenceClassification, Dict[str, Any]]:
        """Download (if needed) and load pretrained trunk weights for the selected backbone.

        When ``backbone='genentech_pruned'``, loads Genentech's pruned 1-transformer trunk
        from ``Genentech/human-chromhmm-fullstack-model`` (``model.ckpt``).
        When ``backbone='full_enformer'``, loads the original full 11-transformer Enformer
        trunk from ``Genentech/enformer-model`` (``human_state_dict.h5``).
        In both cases, attaches a freshly initialized 18-class ``ConvHead``.
        """
        if num_classes is not None:
            num_labels = num_classes
        if backbone not in BACKBONE_CHOICES:
            raise ValueError(f"backbone must be one of {BACKBONE_CHOICES}, got {backbone!r}")

        ckpt_path = resolve_pretrained_checkpoint_path(
            backbone=backbone, ckpt_path=ckpt_path, verbose=verbose
        )
        if verbose:
            print(f"Loading checkpoint from {ckpt_path} ...")

        # PyTorch 2.6 requires weights_only=False for complex checkpoints with numpy structures
        checkpoint_obj = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        state_dict = checkpoint_obj.get("state_dict", checkpoint_obj)
        hp = checkpoint_obj.get("hyper_parameters", {}) if isinstance(checkpoint_obj, dict) else {}
        model_params = hp.get("model_params", {}) if isinstance(hp, dict) else {}

        expected_n_tx = BACKBONE_N_TRANSFORMERS[backbone]
        inferred_n_tx = infer_genentech_transformer_layers_from_state_dict(state_dict)
        n_transformers = int(model_params.get("n_transformers", inferred_n_tx or expected_n_tx))
        if n_transformers != expected_n_tx:
            raise ValueError(
                f"Pretrained checkpoint {ckpt_path} has {n_transformers} transformer layer(s), "
                f"expected {expected_n_tx} for backbone={backbone!r}."
            )

        # Extract backbone state dict before allocating model so raw checkpoint can be freed first
        backbone_dict: Dict[str, Any] = {}
        discarded_keys: list[Tuple[str, Any]] = []
        source_total_params = 0
        for k, v in state_dict.items():
            if hasattr(v, "numel") and "num_batches_tracked" not in k:
                source_total_params += int(v.numel())
            if k.startswith("model.embedding."):
                sub_key = k[len("model.embedding.") :]
                backbone_dict[sub_key] = v
            elif k.startswith("embedding."):
                sub_key = k[len("embedding.") :]
                backbone_dict[sub_key] = v
            else:
                discarded_keys.append((k, list(v.shape) if hasattr(v, "shape") else None))
        del checkpoint_obj, state_dict

        # Instantiate target model
        model = cls(
            num_labels=num_labels,
            crop_len=crop_len,
            n_transformers=n_transformers,
            backbone=backbone,
            gradient_checkpointing=gradient_checkpointing,
        )

        # Load backbone weights strictly into model.embedding
        model.embedding.load_state_dict(backbone_dict, strict=True)
        transferred_keys = [f"model.embedding.{k}" for k in backbone_dict.keys()]
        del backbone_dict

        param_summary = model.parameter_summary()
        total_params = param_summary["total_parameters"]
        backbone_params = param_summary["backbone_parameters"]
        head_params = param_summary["head_parameters"]
        retained_pct = (backbone_params / total_params) * 100.0 if total_params > 0 else 0.0

        newly_initialized_keys = [f"head.{n}" for n, _ in model.head.named_parameters()]

        report: Dict[str, Any] = {
            "checkpoint_path": str(ckpt_path),
            "backbone": backbone,
            "num_labels": num_labels,
            "crop_len": crop_len,
            "n_transformers": n_transformers,
            "num_transformer_layers": n_transformers,
            "gradient_checkpointing": model.gradient_checkpointing,
            "source_checkpoint_parameters": source_total_params,
            "pretrained_parameter_retained_pct": round(retained_pct, 4),
            "transferred_keys_count": len(transferred_keys),
            "newly_initialized_keys_count": len(newly_initialized_keys),
            "discarded_checkpoint_keys_count": len(discarded_keys),
            "transferred_keys": transferred_keys,
            "newly_initialized_keys": newly_initialized_keys,
            "discarded_checkpoint_keys": [k for k, _ in discarded_keys],
            "checkpoint_hyper_parameters": _make_json_serializable(hp),
            **param_summary,
        }

        if verbose:
            print("=" * 70)
            print("Genentech Pretrained Weight Transfer Report")
            print("=" * 70)
            print(f"  Backbone variant        : {backbone} ({n_transformers} transformer layer(s))")
            print(f"  Checkpoint source       : {ckpt_path.name}")
            print(f"  Active model parameters : {total_params:,} ({total_params / 1e6:.2f}M)")
            print(f"  Backbone parameters     : {backbone_params:,} ({retained_pct:.2f}% retained)")
            print(f"  Head parameters (new 18): {head_params:,}")
            print(f"  Transferred keys        : {len(transferred_keys)} keys")
            print(f"  Newly initialized keys  : {len(newly_initialized_keys)} keys ({', '.join(newly_initialized_keys)})")
            print(f"  Discarded checkpoint keys: {len(discarded_keys)} (original head & loss weights)")
            print("=" * 70)

        return model, report


def load_genentech_checkpoint(
    ckpt_path: str | Path,
    *,
    backbone: Optional[str] = None,
    num_labels: int = 18,
    crop_len: int = 320,
    map_location: str | torch.device = "cpu",
    gradient_checkpointing: bool | str = "false",
) -> Tuple[GenentechEnformerForSequenceClassification, Dict[str, Any]]:
    """Load a fine-tuned Genentech checkpoint and reconstruct its 1T or 11T architecture.

    Handles both legacy plain ``state_dict`` checkpoints (defaulting to 1 transformer
    layer / ``genentech_pruned``) and metadata-wrapped ``{"state_dict", "config"}``
    checkpoints embedding ``backbone`` and ``n_transformers``.
    """
    ckpt_file = Path(ckpt_path).resolve()
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_file}")

    raw = torch.load(ckpt_file, map_location=map_location, weights_only=False)
    state_dict, ckpt_cfg = normalize_genentech_state_dict(raw)

    inferred_layers = infer_genentech_transformer_layers_from_state_dict(state_dict)
    if inferred_layers <= 0:
        raise ValueError(f"Could not infer transformer layers from checkpoint keys in {ckpt_file}")

    meta_layers = ckpt_cfg.get("n_transformers", ckpt_cfg.get("num_transformer_layers"))
    if meta_layers is not None:
        resolved_layers = int(meta_layers)
        if resolved_layers != inferred_layers:
            raise ValueError(
                f"Checkpoint '{ckpt_file}' metadata declares n_transformers={resolved_layers}, "
                f"but state_dict keys contain {inferred_layers} transformer block(s)."
            )
    else:
        resolved_layers = inferred_layers

    meta_backbone = ckpt_cfg.get("backbone")
    if meta_backbone is not None:
        if meta_backbone not in BACKBONE_CHOICES:
            raise ValueError(f"Unsupported checkpoint metadata backbone={meta_backbone!r} in {ckpt_file}")
        expected_layers = BACKBONE_N_TRANSFORMERS[meta_backbone]
        if resolved_layers != expected_layers:
            raise ValueError(
                f"Checkpoint '{ckpt_file}' declares backbone={meta_backbone!r} "
                f"(expects {expected_layers} layers) but has {resolved_layers} transformer block(s)."
            )
        resolved_backbone = meta_backbone
    else:
        resolved_backbone = "full_enformer" if resolved_layers == 11 else "genentech_pruned"

    if backbone is not None:
        if backbone not in BACKBONE_CHOICES:
            raise ValueError(f"backbone must be one of {BACKBONE_CHOICES}, got {backbone!r}")
        if backbone != resolved_backbone:
            raise ValueError(
                f"Requested backbone={backbone!r}, but checkpoint '{ckpt_file}' "
                f"contains backbone={resolved_backbone!r} ({resolved_layers} transformer block(s))."
            )

    head_key = "head.channel_transform.conv.layer.weight"
    resolved_labels = int(
        ckpt_cfg.get(
            "num_labels",
            state_dict[head_key].shape[0] if head_key in state_dict else num_labels,
        )
    )
    resolved_crop = int(ckpt_cfg.get("crop_len", crop_len))

    model = GenentechEnformerForSequenceClassification(
        num_labels=resolved_labels,
        crop_len=resolved_crop,
        n_transformers=resolved_layers,
        n_conv=int(ckpt_cfg.get("n_conv", 7)),
        channels=int(ckpt_cfg.get("channels", 1536)),
        n_heads=int(ckpt_cfg.get("n_heads", 8)),
        key_len=int(ckpt_cfg.get("key_len", 64)),
        attn_dropout=float(ckpt_cfg.get("attn_dropout", 0.05)),
        pos_dropout=float(ckpt_cfg.get("pos_dropout", 0.01)),
        ff_dropout=float(ckpt_cfg.get("ff_dropout", 0.4)),
        backbone=resolved_backbone,
        gradient_checkpointing=gradient_checkpointing,
    )
    model.load_state_dict(state_dict, strict=True)

    return model, {
        "backbone": resolved_backbone,
        "num_labels": resolved_labels,
        "crop_len": resolved_crop,
        "n_transformers": resolved_layers,
        "num_transformer_layers": resolved_layers,
        "from_metadata": meta_backbone is not None or meta_layers is not None,
        "config": ckpt_cfg,
    }


def format_genentech_parameter_summary(
    summary: Dict[str, int],
    backbone: str,
    n_transformers: int,
) -> list[str]:
    """Format a startup parameter summary for Genentech gReLU Enformer variants."""
    capacity_note = (
        "; 251.3M-class 11-layer Enformer trunk without unused pretrain heads"
        if backbone == "full_enformer"
        else "; Genentech 1-layer pruned trunk"
    )
    return [
        f"Genentech gReLU Architecture Summary (backbone={backbone}, n_transformers={n_transformers}):",
        f"  Active forward-path parameters  : {summary['active_parameters']:,} "
        f"({summary['active_parameters'] / 1e6:.2f}M{capacity_note})",
        f"  Total model parameters          : {summary['total_parameters']:,} ({summary['total_parameters'] / 1e6:.2f}M)",
        f"  Trainable parameters            : {summary['trainable_parameters']:,}",
        f"    - Conv tower (7 blocks)       : {summary['conv_tower_parameters']:,}",
        f"    - Transformer ({n_transformers:2d} layer(s))     : {summary['transformer_parameters']:,}",
        f"    - Pointwise conv              : {summary['pointwise_conv_parameters']:,}",
        f"    - 18-class ConvHead           : {summary['head_parameters']:,}",
    ]


def _make_json_serializable(obj: Any) -> Any:
    """Recursively convert numpy arrays, tensors, and non-primitive objects to JSON-serializable types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    # Handle numpy / torch arrays and scalars
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return _make_json_serializable(obj.tolist())
        except Exception:
            pass
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _make_json_serializable(obj.item())
        except Exception:
            pass
    if isinstance(obj, dict):
        return {str(k): _make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_make_json_serializable(item) for item in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "dtype"):
        return str(obj)
    try:
        json.dumps(obj)
        return obj
    except (TypeError, OverflowError):
        return str(obj)


def _json_default(o: Any) -> Any:
    """Fallback serializer for json.dump."""
    if hasattr(o, "tolist") and callable(o.tolist):
        return o.tolist()
    if hasattr(o, "item") and callable(o.item):
        return o.item()
    if isinstance(o, (Path, set, tuple)):
        return list(o) if isinstance(o, (set, tuple)) else str(o)
    return str(o)


def save_checkpoint_loading_report(report: Dict[str, Any], output_path: str | Path) -> None:
    """Save the weight transfer report as JSON."""
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    serializable_report = _make_json_serializable(report)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(serializable_report, f, indent=2, default=_json_default)
    print(f"Weight transfer report saved to {out_file}")

"""Genentech Enformer Architecture with Configurable Transformer Tower Expansion (1 -> 11 Layers).

Extends Genentech's pruned gReLU EnformerTrunk (`Genentech/human-chromhmm-fullstack-model`,
71.4M backbone parameters with 1 transformer layer) by keeping the pretrained convolutional
tower, transformer block 0, and pointwise projection intact while appending additional
transformer blocks matching layer 0's exact architecture (`d_model=1536`, `n_heads=8`,
`key_len=64`, `dim_value=192`, relative positional encodings, pre-norm residuals, FFN
`1536 -> 3072 -> 1536`).
"""

from __future__ import annotations

import argparse
import copy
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

VALID_INIT_STRATEGIES = ("scratch", "clone_layer0")
VALID_CHECKPOINTING_MODES = ("auto", "true", "false")
_GENENTECH_TX_KEY_RE = re.compile(r"^(?:model\.)?embedding\.transformer_tower\.blocks\.(\d+)\.")


def infer_genentech_transformer_layers_from_state_dict(state_dict: Dict[str, Any]) -> int:
    """Infer transformer block count from Genentech checkpoint state_dict keys."""
    indices = [
        int(match.group(1))
        for key in state_dict.keys()
        if (match := _GENENTECH_TX_KEY_RE.match(key)) is not None
    ]
    return (max(indices) + 1) if indices else 0


def normalize_genentech_state_dict(
    raw_ckpt: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Normalize plain state_dict, metadata-wrapped .pt, or Lightning .ckpt payloads."""
    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], dict):
        state_dict = dict(raw_ckpt["state_dict"])
        cfg = dict(raw_ckpt.get("config") or raw_ckpt.get("metadata") or {})
        if not cfg and isinstance(raw_ckpt.get("hyper_parameters"), dict):
            hp = raw_ckpt["hyper_parameters"]
            mp = hp.get("model_params", {})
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
            (k[len("model."):] if k.startswith("model.") else k): v
            for k, v in state_dict.items()
        }
    return state_dict, cfg


def resolve_genentech_ckpt_path(ckpt_path: str | Path | None = None, verbose: bool = True) -> Path:
    """Resolve local cached `model.ckpt` on scratch/HF cache or download if needed."""
    if ckpt_path is None:
        scratch_ckpt = Path("/u/scratch/a/aparikh/enformer/models/model.ckpt")
        if scratch_ckpt.exists():
            if verbose:
                print(f"Found cached Genentech checkpoint on scratch: {scratch_ckpt}")
            return scratch_ckpt.resolve()

        cache_pattern = (
            Path.home()
            / ".cache/huggingface/hub/models--Genentech--human-chromhmm-fullstack-model/snapshots/*/model.ckpt"
        )
        local_matches = sorted(glob.glob(str(cache_pattern)))
        if local_matches and Path(local_matches[0]).exists():
            if verbose:
                print(f"Found cached Genentech checkpoint: {local_matches[0]}")
            return Path(local_matches[0]).resolve()

        from huggingface_hub import hf_hub_download

        if verbose:
            print("Downloading Genentech checkpoint from Hugging Face: Genentech/human-chromhmm-fullstack-model...")
        ckpt_path = hf_hub_download(
            repo_id="Genentech/human-chromhmm-fullstack-model",
            filename="model.ckpt",
        )

    resolved = Path(ckpt_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Genentech checkpoint not found at {resolved}")
    return resolved


class GenentechEnformerForSequenceClassification(nn.Module):
    """Genentech gReLU Enformer adapted for 18-class chromatin prediction with N transformer layers.

    Wraps `grelu.model.trunks.enformer.EnformerTrunk` (`crop_len=0`) + 1x1 `ConvHead`
    and slices the central 896 bins (`crop_len=320` per flank) from 196,608 bp DNA input.
    """

    def __init__(
        self,
        num_labels: int = 18,
        crop_len: int = 320,
        n_transformers: int = 1,
        channels: int = 1536,
        n_heads: int = 8,
        key_len: int = 64,
        attn_dropout: float = 0.05,
        pos_dropout: float = 0.01,
        ff_dropout: float = 0.4,
        init_strategy: str = "scratch",
        gradient_checkpointing: str | bool = "auto",
    ) -> None:
        super().__init__()
        if int(n_transformers) < 1:
            raise ValueError(f"n_transformers must be >= 1, got {n_transformers}")
        if init_strategy not in VALID_INIT_STRATEGIES:
            raise ValueError(f"init_strategy must be one of {VALID_INIT_STRATEGIES}, got {init_strategy!r}")

        self.num_labels = int(num_labels)
        self.crop_len = int(crop_len)
        self.n_transformers = int(n_transformers)
        self.num_transformer_layers = self.n_transformers
        self.channels = int(channels)
        self.n_heads = int(n_heads)
        self.key_len = int(key_len)
        self.attn_dropout = float(attn_dropout)
        self.pos_dropout = float(pos_dropout)
        self.ff_dropout = float(ff_dropout)
        self.init_strategy = str(init_strategy)
        self.gradient_checkpointing = self._normalize_checkpointing_mode(gradient_checkpointing)

        self.embedding = EnformerTrunk(
            n_conv=7,
            channels=self.channels,
            n_transformers=self.n_transformers,
            n_heads=self.n_heads,
            key_len=self.key_len,
            attn_dropout=self.attn_dropout,
            pos_dropout=self.pos_dropout,
            ff_dropout=self.ff_dropout,
            crop_len=0,
        )

        self.head = ConvHead(
            n_tasks=self.num_labels,
            in_channels=2 * self.channels,
            act_func=None,
            norm=False,
            pool_func=None,
        )
        self._init_head()

    @staticmethod
    def _normalize_checkpointing_mode(mode: str | bool) -> str:
        if isinstance(mode, bool):
            return "true" if mode else "false"
        norm = str(mode).strip().lower()
        if norm not in VALID_CHECKPOINTING_MODES:
            raise ValueError(f"gradient_checkpointing must be one of {VALID_CHECKPOINTING_MODES}, got {mode!r}")
        return norm

    def _init_head(self) -> None:
        """Initialize the 18-class 1x1 ConvHead."""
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

    def _should_checkpoint_conv_blocks(self, x: torch.Tensor) -> bool:
        if not (self.training and torch.is_grad_enabled() and x.is_cuda):
            return False
        if self.gradient_checkpointing == "false":
            return False
        if self.n_transformers <= 1:
            return False
        # Checkpoint residual conv blocks 1..6 (avoiding stem/BN mismatch concerns on <16 GiB GPUs)
        total_mem = torch.cuda.get_device_properties(x.device).total_memory
        return total_mem < 16 * 1024**3

    def _forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Run EnformerTrunk with optional gradient checkpointing over transformer blocks."""
        ckpt_tx = self._should_checkpoint_transformer(x)
        ckpt_conv = self._should_checkpoint_conv_blocks(x)

        if not ckpt_tx and not ckpt_conv:
            return self.embedding(x)

        # Conv tower
        for idx, block in enumerate(self.embedding.conv_tower.blocks):
            if ckpt_conv and idx >= 1:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        # Transformer tower: (B, C, L) -> (B, L, C) -> blocks -> (B, C, L)
        x = rearrange(x, "b t l -> b l t")
        for block in self.embedding.transformer_tower.blocks:
            if ckpt_tx:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = rearrange(x, "b l t -> b t l")

        # Pointwise conv + activation + crop
        x = self.embedding.pointwise_conv(x)
        x = self.embedding.act(x)
        x = self.embedding.crop(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits of shape `[B, num_bins, num_labels]`."""
        if x.dim() == 2:
            x_one_hot = F.one_hot(x.clamp(0, 4), num_classes=5)[:, :, :4]
            x = x_one_hot.transpose(1, 2).to(dtype=torch.float32)
        elif x.dim() == 3:
            if x.size(1) == 4:
                x = x.to(dtype=torch.float32)
            elif x.size(2) == 4:
                x = x.transpose(1, 2).to(dtype=torch.float32)
            else:
                raise ValueError(f"Expected 4 nucleotide channels in input, got shape {x.shape}")
        else:
            raise ValueError(f"Expected 2D or 3D input tensor, got shape {x.shape}")

        emb = self._forward_embedding(x)
        if self.crop_len > 0:
            emb = emb[:, :, self.crop_len : -self.crop_len]

        logits = self.head(emb)
        return logits.transpose(1, 2)

    def get_checkpoint_config(self) -> Dict[str, Any]:
        """Return architecture metadata stored inside checkpoints saved by EnformerTrainer."""
        return {
            "model_type": "GenentechEnformerForSequenceClassification",
            "num_labels": int(self.num_labels),
            "crop_len": int(self.crop_len),
            "num_transformer_layers": int(self.n_transformers),
            "n_transformers": int(self.n_transformers),
            "init_strategy": self.init_strategy,
            "channels": int(self.channels),
            "n_heads": int(self.n_heads),
            "key_len": int(self.key_len),
            "attn_dropout": float(self.attn_dropout),
            "pos_dropout": float(self.pos_dropout),
            "ff_dropout": float(self.ff_dropout),
        }

    def parameter_summary(self) -> Dict[str, int]:
        """Compute total, backbone, and per-component parameter counts."""
        def _count(mod: Optional[nn.Module]) -> int:
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0

        blocks = self.embedding.transformer_tower.blocks
        tx_pretrained = _count(blocks[0]) if len(blocks) >= 1 else 0
        tx_new = sum(_count(b) for b in blocks[1:]) if len(blocks) > 1 else 0

        return {
            "total_parameters": _count(self),
            "trainable_parameters": int(sum(p.numel() for p in self.parameters() if p.requires_grad)),
            "backbone_parameters": _count(self.embedding),
            "conv_tower_parameters": _count(self.embedding.conv_tower),
            "transformer_parameters": _count(self.embedding.transformer_tower),
            "transformer_pretrained_parameters": int(tx_pretrained),
            "transformer_new_parameters": int(tx_new),
            "pointwise_conv_parameters": _count(self.embedding.pointwise_conv),
            "head_parameters": _count(self.head),
        }

    def pretrained_backbone_parameters(self) -> list[nn.Parameter]:
        """Return parameters originating from Genentech's pretrained checkpoint (conv + layer 0 + pointwise)."""
        params: list[nn.Parameter] = []
        params.extend(self.embedding.conv_tower.parameters())
        params.extend(self.embedding.transformer_tower.blocks[0].parameters())
        params.extend(self.embedding.pointwise_conv.parameters())
        return params

    def new_capacity_parameters(self) -> list[nn.Parameter]:
        """Return newly added capacity parameters (transformer blocks 1..N-1 + 18-class head)."""
        params: list[nn.Parameter] = []
        for blk in self.embedding.transformer_tower.blocks[1:]:
            params.extend(blk.parameters())
        params.extend(self.head.parameters())
        return params

    def _apply_clone_layer0_init(self, seed: int = 42, noise_std: float = 1e-3) -> list[str]:
        """Deep-copy pretrained transformer block 0 into blocks 1..N-1 with symmetry-breaking & identity warmup."""
        blocks = self.embedding.transformer_tower.blocks
        if len(blocks) <= 1:
            return []

        layer0_state = copy.deepcopy(blocks[0].state_dict())
        gen = torch.Generator(device="cpu").manual_seed(seed)
        reinit_keys: list[str] = []

        for idx in range(1, len(blocks)):
            blk = blocks[idx]
            blk.load_state_dict(copy.deepcopy(layer0_state), strict=True)

            with torch.no_grad():
                # Keep LayerNorm parameters at layer 0's calibrated scale/shift; add tiny noise to linear/bias projections
                for name, param in blk.named_parameters():
                    if name.startswith("mha.to_out."):
                        # Residual identity-friendly output projection
                        param.zero_()
                        reinit_keys.append(f"embedding.transformer_tower.blocks.{idx}.{name}")
                    elif name == "ffn.dense2.linear.weight":
                        nn.init.normal_(param, mean=0.0, std=noise_std)
                        reinit_keys.append(f"embedding.transformer_tower.blocks.{idx}.{name}")
                    elif name == "ffn.dense2.linear.bias":
                        param.zero_()
                        reinit_keys.append(f"embedding.transformer_tower.blocks.{idx}.{name}")
                    elif "norm" not in name and noise_std > 0:
                        noise = torch.randn(param.shape, generator=gen, dtype=param.dtype, device=param.device) * noise_std
                        param.add_(noise)

        return reinit_keys

    @classmethod
    def load_from_genentech_checkpoint(
        cls,
        ckpt_path: str | Path | None = None,
        num_labels: int = 18,
        crop_len: int = 320,
        num_transformer_layers: int | None = None,
        init_strategy: str = "scratch",
        gradient_checkpointing: str | bool = "auto",
        init_seed: int = 42,
        map_location: str | torch.device = "cpu",
        verbose: bool = True,
        num_classes: int | None = None,
    ) -> Tuple["GenentechEnformerForSequenceClassification", Dict[str, Any]]:
        """Load Genentech's pretrained checkpoint and optionally expand transformer tower to N layers."""
        if num_classes is not None:
            num_labels = num_classes

        resolved_ckpt = resolve_genentech_ckpt_path(ckpt_path, verbose=verbose)
        if verbose:
            print(f"Loading checkpoint from {resolved_ckpt} ...")

        checkpoint_obj = torch.load(resolved_ckpt, map_location=map_location, weights_only=False)
        state_dict = checkpoint_obj.get("state_dict", checkpoint_obj)
        hp = checkpoint_obj.get("hyper_parameters", {})
        model_params = hp.get("model_params", {})
        pretrained_n_tx = int(model_params.get("n_transformers", 1))
        target_n_tx = int(num_transformer_layers) if num_transformer_layers is not None else pretrained_n_tx

        if target_n_tx < pretrained_n_tx:
            raise ValueError(
                f"Target num_transformer_layers={target_n_tx} is smaller than pretrained "
                f"n_transformers={pretrained_n_tx}; this study requires >= {pretrained_n_tx}."
            )

        model = cls(
            num_labels=num_labels,
            crop_len=crop_len,
            n_transformers=target_n_tx,
            init_strategy=init_strategy,
            gradient_checkpointing=gradient_checkpointing,
        )

        # Extract pretrained embedding weights (conv_tower + blocks.0 + pointwise_conv)
        backbone_dict: Dict[str, Any] = {}
        discarded_keys: list[Tuple[str, Any]] = []
        for k, v in state_dict.items():
            if k.startswith("model.embedding."):
                backbone_dict[k[len("model.embedding."):]] = v
            elif k.startswith("embedding."):
                backbone_dict[k[len("embedding."):]] = v
            else:
                discarded_keys.append((k, list(v.shape) if hasattr(v, "shape") else None))

        # Strictly verify that ONLY transformer_tower.blocks.{1..N-1}.* are missing and nothing is unexpected
        incompatible = model.embedding.load_state_dict(backbone_dict, strict=False)
        expected_new_prefix = tuple(
            f"transformer_tower.blocks.{i}." for i in range(pretrained_n_tx, target_n_tx)
        )
        unexpected_missing = [
            k for k in incompatible.missing_keys if not k.startswith(expected_new_prefix)
        ]
        if unexpected_missing:
            raise RuntimeError(
                f"Missing non-expansion backbone keys when loading {resolved_ckpt}: {unexpected_missing}"
            )
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys when loading {resolved_ckpt}: {incompatible.unexpected_keys}"
            )

        reinit_clone_keys: list[str] = []
        if target_n_tx > pretrained_n_tx and init_strategy == "clone_layer0":
            reinit_clone_keys = model._apply_clone_layer0_init(seed=init_seed)

        param_summary = model.parameter_summary()
        total_params = param_summary["total_parameters"]
        backbone_params = param_summary["backbone_parameters"]
        pretrained_backbone_params = sum(p.numel() for p in model.pretrained_backbone_parameters())
        new_capacity_params = sum(p.numel() for p in model.new_capacity_parameters())
        retained_pct = (pretrained_backbone_params / total_params) * 100.0 if total_params > 0 else 0.0

        transferred_keys = [f"model.embedding.{k}" for k in backbone_dict.keys()]
        newly_initialized_keys = [f"embedding.{k}" for k in incompatible.missing_keys] + [
            f"head.{n}" for n, _ in model.head.named_parameters()
        ]

        report: Dict[str, Any] = {
            "checkpoint_path": str(resolved_ckpt),
            "num_labels": int(num_labels),
            "crop_len": int(crop_len),
            "pretrained_n_transformers": int(pretrained_n_tx),
            "n_transformers": int(target_n_tx),
            "num_transformer_layers": int(target_n_tx),
            "init_strategy": init_strategy,
            "gradient_checkpointing": model.gradient_checkpointing,
            "baseline_1t_backbone_parameters": int(pretrained_backbone_params),
            "added_transformer_parameters": int(param_summary["transformer_new_parameters"]),
            "new_capacity_parameters": int(new_capacity_params),
            "pretrained_parameter_retained_pct": round(retained_pct, 4),
            "transferred_keys_count": len(transferred_keys),
            "newly_initialized_keys_count": len(newly_initialized_keys),
            "discarded_checkpoint_keys_count": len(discarded_keys),
            "transferred_keys": transferred_keys,
            "newly_initialized_keys": newly_initialized_keys,
            "clone_reinitialized_keys": reinit_clone_keys,
            "discarded_checkpoint_keys": [k for k, _ in discarded_keys],
            "checkpoint_hyper_parameters": _make_json_serializable(hp),
            **param_summary,
        }

        if verbose:
            print("=" * 74)
            print("Genentech Pretrained Weight Transfer & Expansion Report")
            print("=" * 74)
            print(f"  Checkpoint source         : {resolved_ckpt.name}")
            print(f"  Transformer layers        : {pretrained_n_tx} -> {target_n_tx} (init_strategy={init_strategy})")
            print(f"  Gradient checkpointing    : {model.gradient_checkpointing}")
            print(f"  Pretrained 1T backbone    : {pretrained_backbone_params:,} ({retained_pct:.2f}% of total)")
            print(f"  Added transformer blocks  : {param_summary['transformer_new_parameters']:,} ({target_n_tx - pretrained_n_tx} blocks)")
            print(f"  New 18-class head         : {param_summary['head_parameters']:,}")
            print(f"  Active backbone parameters: {backbone_params:,} ({backbone_params / 1e6:.2f}M)")
            print(f"  Total active parameters   : {total_params:,} ({total_params / 1e6:.2f}M)")
            print(f"  Transferred keys          : {len(transferred_keys)} keys (conv + block 0 + pointwise)")
            print(f"  New / adapted keys        : {len(newly_initialized_keys)} keys")
            print(f"  Discarded keys            : {len(discarded_keys)} (original 16-class head & loss)")
            print("=" * 74)

        return model, report


def load_genentech_checkpoint(
    ckpt_path: str | Path,
    *,
    num_labels: int = 18,
    crop_len: int = 320,
    num_transformer_layers: int | None = None,
    map_location: str | torch.device = "cpu",
    gradient_checkpointing: str | bool = "false",
) -> Tuple[GenentechEnformerForSequenceClassification, Dict[str, Any]]:
    """Load a fine-tuned Genentech checkpoint and automatically reconstruct its transformer tower."""
    ckpt_file = Path(ckpt_path).resolve()
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_file}")

    raw = torch.load(ckpt_file, map_location=map_location, weights_only=False)
    state_dict, ckpt_cfg = normalize_genentech_state_dict(raw)

    inferred_layers = infer_genentech_transformer_layers_from_state_dict(state_dict)
    if inferred_layers <= 0:
        raise ValueError(f"Could not infer transformer layers from checkpoint keys in {ckpt_file}")

    meta_layers = ckpt_cfg.get("num_transformer_layers", ckpt_cfg.get("n_transformers"))
    if meta_layers is not None:
        resolved_layers = int(meta_layers)
        if resolved_layers != inferred_layers:
            raise ValueError(
                f"Checkpoint '{ckpt_file}' metadata declares num_transformer_layers={resolved_layers}, "
                f"but state_dict contains {inferred_layers} transformer block(s)."
            )
    else:
        resolved_layers = inferred_layers

    if num_transformer_layers is not None and int(num_transformer_layers) != resolved_layers:
        raise ValueError(
            f"Requested num_transformer_layers={num_transformer_layers}, but checkpoint "
            f"'{ckpt_file}' has {resolved_layers} transformer block(s)."
        )

    head_key = "head.channel_transform.conv.layer.weight"
    resolved_labels = int(
        ckpt_cfg.get(
            "num_labels",
            state_dict[head_key].shape[0] if head_key in state_dict else num_labels,
        )
    )
    resolved_crop = int(ckpt_cfg.get("crop_len", crop_len))
    init_strategy = str(ckpt_cfg.get("init_strategy", "scratch"))
    if init_strategy not in VALID_INIT_STRATEGIES:
        init_strategy = "scratch"

    pw_key = "embedding.pointwise_conv.conv.weight"
    rcb_key = "embedding.transformer_tower.blocks.0.mha.rel_content_bias"
    inferred_channels = int(state_dict[pw_key].shape[1]) if pw_key in state_dict else 1536
    inferred_heads = int(state_dict[rcb_key].shape[1]) if rcb_key in state_dict else 8
    inferred_key_len = int(state_dict[rcb_key].shape[3]) if rcb_key in state_dict else 64

    model = GenentechEnformerForSequenceClassification(
        num_labels=resolved_labels,
        crop_len=resolved_crop,
        n_transformers=resolved_layers,
        channels=int(ckpt_cfg.get("channels", inferred_channels)),
        n_heads=int(ckpt_cfg.get("n_heads", inferred_heads)),
        key_len=int(ckpt_cfg.get("key_len", inferred_key_len)),
        attn_dropout=float(ckpt_cfg.get("attn_dropout", 0.05)),
        pos_dropout=float(ckpt_cfg.get("pos_dropout", 0.01)),
        ff_dropout=float(ckpt_cfg.get("ff_dropout", 0.4)),
        init_strategy=init_strategy,
        gradient_checkpointing=gradient_checkpointing,
    )
    model.load_state_dict(state_dict, strict=True)

    return model, {
        "num_labels": resolved_labels,
        "crop_len": resolved_crop,
        "num_transformer_layers": resolved_layers,
        "init_strategy": init_strategy,
        "from_metadata": meta_layers is not None,
        "config": ckpt_cfg,
    }


def add_genentech_expansion_args(
    parser: argparse.ArgumentParser,
    *,
    default_num_layers: int | None = None,
) -> None:
    """Register `--num_transformer_layers`, `--init_strategy`, and `--gradient_checkpointing` CLI flags."""
    parser.add_argument(
        "--num_transformer_layers",
        type=int,
        default=default_num_layers,
        help="Number of Genentech transformer blocks (e.g., 1 baseline or 11 expanded). "
             "For evaluation/inference, defaults to auto-detecting from checkpoint metadata/keys.",
    )
    parser.add_argument(
        "--init_strategy",
        type=str,
        default="scratch",
        choices=list(VALID_INIT_STRATEGIES),
        help="Initialization strategy for newly added transformer blocks 1..N-1 "
             "('scratch' = default PyTorch/Enformer init; 'clone_layer0' = copy layer 0 + residual warmup).",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        type=str,
        default="auto",
        choices=list(VALID_CHECKPOINTING_MODES),
        help="Activation checkpointing mode during training ('auto' enables for >1 transformer layer).",
    )


def format_genentech_parameter_summary(summary: Dict[str, int], num_transformer_layers: int) -> list[str]:
    """Format a startup parameter breakdown highlighting the 71.4M -> 229.9M expansion."""
    return [
        f"Genentech Enformer Parameter Summary (num_transformer_layers={num_transformer_layers}):",
        f"  Total active parameters         : {summary['total_parameters']:,} ({summary['total_parameters'] / 1e6:.2f}M)",
        f"  Backbone parameters             : {summary['backbone_parameters']:,} ({summary['backbone_parameters'] / 1e6:.2f}M)",
        f"    - Conv tower (7 blocks)       : {summary['conv_tower_parameters']:,}",
        f"    - Transformer layer 0 (pretr.): {summary['transformer_pretrained_parameters']:,}",
        f"    - Transformer layers 1..{max(0, num_transformer_layers - 1):<2d}    : {summary['transformer_new_parameters']:,}",
        f"    - Pointwise conv              : {summary['pointwise_conv_parameters']:,}",
        f"  18-class ConvHead               : {summary['head_parameters']:,}",
    ]


def _make_json_serializable(obj: Any) -> Any:
    """Recursively convert numpy arrays, tensors, and non-primitive objects to JSON-serializable types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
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
    if hasattr(o, "tolist") and callable(o.tolist):
        return o.tolist()
    if hasattr(o, "item") and callable(o.item):
        return o.item()
    if isinstance(o, (Path, set, tuple)):
        return list(o) if isinstance(o, (set, tuple)) else str(o)
    return str(o)


def save_checkpoint_loading_report(report: Dict[str, Any], output_path: str | Path) -> None:
    """Save the weight transfer and expansion report as JSON."""
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    serializable_report = _make_json_serializable(report)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(serializable_report, f, indent=2, default=_json_default)
    print(f"Weight transfer report saved to {out_file}")


class GenentechWarmupTrainer:
    """Factory/wrapper returning an EnformerTrainer subclass with optional backbone-freeze warmup."""

    @staticmethod
    def build(*args, warmup_freeze_epochs: int = 0, **kwargs):
        from templates.enformer_trainer import EnformerTrainer

        class _WarmupTrainer(EnformerTrainer):
            def __init__(self, *t_args, _freeze_epochs: int = 0, **t_kwargs):
                super().__init__(*t_args, **t_kwargs)
                self.warmup_freeze_epochs = max(0, int(_freeze_epochs))
                self._was_frozen: bool | None = None

            def _set_backbone_frozen(self, frozen: bool, epoch: int) -> None:
                unwrapped = self.accelerator.unwrap_model(self.model)
                if not hasattr(unwrapped, "pretrained_backbone_parameters"):
                    return
                for param in unwrapped.pretrained_backbone_parameters():
                    param.requires_grad_(not frozen)
                if self._was_frozen != frozen and self.accelerator.is_main_process:
                    if frozen:
                        print(
                            f"[warmup-freeze] Epoch {epoch}: freezing pretrained conv + layer 0 + "
                            "pointwise backbone; training new transformer layers + 18-class head."
                        )
                    else:
                        print(
                            f"[warmup-freeze] Epoch {epoch}: unfreezing full pretrained backbone."
                        )
                self._was_frozen = frozen

            def _train_one_epoch(self, dataloader, epoch: int) -> None:
                if self.warmup_freeze_epochs > 0:
                    self._set_backbone_frozen(epoch <= self.warmup_freeze_epochs, epoch)
                super()._train_one_epoch(dataloader, epoch)

        return _WarmupTrainer(*args, _freeze_epochs=warmup_freeze_epochs, **kwargs)


"""Genentech Enformer Architecture and Pretrained Weight Adaptation.

Implements Genentech's Enformer architecture (from grelu) adapted for our 18-class
cell-specific chromatin-state prediction task, preserving pretrained Enformer trunk
weights and initializing a custom 18-class head.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from grelu.model.heads import ConvHead
from grelu.model.trunks.enformer import EnformerTrunk

logger = logging.getLogger(__name__)


class GenentechEnformerForSequenceClassification(nn.Module):
    """Enformer sequence classification model based on Genentech's architecture.

    Wraps Genentech's EnformerTrunk backbone with a 1x1 ConvHead tailored to
    predict chromatin state logits. Accepts nucleotide sequences either as integer
    indices [B, L] or one-hot tensors [B, 4, L] / [B, L, 4], and outputs logits
    of shape [B, num_bins, num_labels] (default [B, 896, 18]) to maintain exact
    functional parity with custom EnformerForSequenceClassification.

    Args:
        num_labels: Number of target chromatin state classes (default 18).
        crop_len: Number of 128 bp bins to crop from each flank (default 320,
            producing 1536 - 2*320 = 896 bins from 196,608 bp sequence).
            EnformerTrunk operates with crop_len=0 (matching pretrained checkpoint),
            and central bins are sliced post-trunk.
        n_transformers: Number of transformer blocks in trunk (Genentech full-stack
            model uses 1 transformer block).
        channels: Trunk convolution tower channels (default 1536).
        n_heads: Transformer attention heads (default 8).
        key_len: Transformer key/value dimension (default 64).
        attn_dropout: Trunk attention dropout (default 0.05).
        pos_dropout: Trunk positional dropout (default 0.01).
        ff_dropout: Trunk feed-forward dropout (default 0.4).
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
    ) -> None:
        super().__init__()
        self.num_labels = num_labels
        self.crop_len = crop_len
        self.n_transformers = n_transformers
        self.channels = channels

        # Pretrained Enformer trunk (7 conv blocks downsampling 128x + transformer blocks)
        # Instantiated with crop_len=0 to match the pretrained checkpoint architecture
        self.embedding = EnformerTrunk(
            n_conv=7,
            channels=channels,
            n_transformers=n_transformers,
            n_heads=n_heads,
            key_len=key_len,
            attn_dropout=attn_dropout,
            pos_dropout=pos_dropout,
            ff_dropout=ff_dropout,
            crop_len=0,
        )

        # Output head: 1x1 conv mapping 2*channels (3072) to num_labels (18), no pooling
        self.head = ConvHead(
            n_tasks=num_labels,
            in_channels=2 * channels,
            act_func=None,
            norm=False,
            pool_func=None,
        )

        # Initialize the new head weights
        self._init_head()

    def _init_head(self) -> None:
        """Initialize the 18-class classification head."""
        conv_layer = self.head.channel_transform.conv.layer
        nn.init.kaiming_normal_(conv_layer.weight, mode="fan_out", nonlinearity="relu")
        if conv_layer.bias is not None:
            nn.init.zeros_(conv_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor. Can be:
               - [B, L] integer indices (0=A, 1=C, 2=G, 3=T, 4=N)
               - [B, 4, L] one-hot float tensor
               - [B, L, 4] one-hot float tensor

        Returns:
            Logits of shape [B, num_bins, num_labels], e.g. [B, 896, 18].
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
        emb = self.embedding(x)

        # Crop central bins if crop_len > 0 (e.g. 320 bins from each flank -> 896 central bins)
        if self.crop_len > 0:
            emb = emb[:, :, self.crop_len : -self.crop_len]

        # Head forward pass: [B, 3072, 896] -> [B, num_labels, 896]
        logits = self.head(emb)

        # Transpose to [B, 896, num_labels] to match downstream loss and metrics
        return logits.transpose(1, 2)

    @classmethod
    def load_from_genentech_checkpoint(
        cls,
        ckpt_path: str | Path | None = None,
        num_labels: int = 18,
        crop_len: int = 320,
        map_location: str | torch.device = "cpu",
        verbose: bool = True,
        num_classes: int | None = None,
    ) -> Tuple[GenentechEnformerForSequenceClassification, Dict[str, Any]]:
        """Download (if needed) and load pretrained weights from Genentech checkpoint.

        Preserves all 123 Enformer backbone layers and initializes an 18-class output head.

        Args:
            ckpt_path: Path to model.ckpt file. If None, downloaded from Hugging Face
                repo `Genentech/human-chromhmm-fullstack-model`.
            num_labels: Target class count (default 18).
            crop_len: Output cropping length in bins (default 320).
            map_location: Device to load checkpoint weights onto.
            verbose: If True, log detailed weight transfer report.
            num_classes: Optional alias for num_labels.

        Returns:
            Tuple of (model, weight_transfer_report_dict).
        """
        if num_classes is not None:
            num_labels = num_classes
        if ckpt_path is None:
            # Check scratch first, then local huggingface cache to avoid network dependency on offline compute nodes
            scratch_ckpt = Path("/u/scratch/a/aparikh/enformer/models/model.ckpt")
            if scratch_ckpt.exists():
                ckpt_path = scratch_ckpt
                if verbose:
                    print(f"Found cached Genentech checkpoint on scratch: {ckpt_path}")
            else:
                import glob
                cache_pattern = Path.home() / ".cache/huggingface/hub/models--Genentech--human-chromhmm-fullstack-model/snapshots/*/model.ckpt"
                local_matches = glob.glob(str(cache_pattern))
                if local_matches and Path(local_matches[0]).exists():
                    ckpt_path = Path(local_matches[0])
                    if verbose:
                        print(f"Found cached Genentech checkpoint: {ckpt_path}")
                else:
                    from huggingface_hub import hf_hub_download
                    if verbose:
                        print("Downloading Genentech checkpoint from Hugging Face: Genentech/human-chromhmm-fullstack-model...")
                    ckpt_path = hf_hub_download(
                        repo_id="Genentech/human-chromhmm-fullstack-model",
                        filename="model.ckpt",
                    )
        ckpt_path = Path(ckpt_path).resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Genentech checkpoint not found at {ckpt_path}")

        if verbose:
            print(f"Loading checkpoint from {ckpt_path} ...")

        # PyTorch 2.6 requires weights_only=False for complex checkpoints with numpy structures
        checkpoint = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)

        # Determine architecture hyperparameters from checkpoint metadata if present
        hp = checkpoint.get("hyper_parameters", {})
        model_params = hp.get("model_params", {})
        n_transformers = model_params.get("n_transformers", 1)

        # Instantiate target model
        model = cls(
            num_labels=num_labels,
            crop_len=crop_len,
            n_transformers=n_transformers,
        )

        # Extract backbone state dict
        # In checkpoint: keys are formatted as 'model.embedding.<name>'
        backbone_dict = {}
        discarded_keys = []
        for k, v in state_dict.items():
            if k.startswith("model.embedding."):
                sub_key = k[len("model.embedding.") :]
                backbone_dict[sub_key] = v
            elif k.startswith("embedding."):
                sub_key = k[len("embedding.") :]
                backbone_dict[sub_key] = v
            else:
                discarded_keys.append((k, list(v.shape) if hasattr(v, "shape") else None))

        # Load backbone weights strictly into model.embedding
        load_result = model.embedding.load_state_dict(backbone_dict, strict=True)

        # Tally parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        backbone_params = sum(p.numel() for p in model.embedding.parameters())
        head_params = sum(p.numel() for p in model.head.parameters())
        retained_pct = (backbone_params / total_params) * 100.0 if total_params > 0 else 0.0

        transferred_keys = [f"model.embedding.{k}" for k in backbone_dict.keys()]
        newly_initialized_keys = [f"head.{n}" for n, _ in model.head.named_parameters()]

        report: Dict[str, Any] = {
            "checkpoint_path": str(ckpt_path),
            "num_labels": num_labels,
            "crop_len": crop_len,
            "n_transformers": n_transformers,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "backbone_parameters": backbone_params,
            "head_parameters": head_params,
            "pretrained_parameter_retained_pct": round(retained_pct, 4),
            "transferred_keys_count": len(transferred_keys),
            "newly_initialized_keys_count": len(newly_initialized_keys),
            "discarded_checkpoint_keys_count": len(discarded_keys),
            "transferred_keys": transferred_keys,
            "newly_initialized_keys": newly_initialized_keys,
            "discarded_checkpoint_keys": [k for k, _ in discarded_keys],
            "checkpoint_hyper_parameters": _make_json_serializable(hp),
        }

        if verbose:
            print("=" * 70)
            print("Genentech Pretrained Weight Transfer Report")
            print("=" * 70)
            print(f"  Checkpoint source       : {ckpt_path.name}")
            print(f"  Total model parameters  : {total_params:,}")
            print(f"  Backbone parameters     : {backbone_params:,} ({retained_pct:.2f}% retained)")
            print(f"  Head parameters (new 18): {head_params:,}")
            print(f"  Transferred keys        : {len(transferred_keys)} keys")
            print(f"  Newly initialized keys  : {len(newly_initialized_keys)} keys ({', '.join(newly_initialized_keys)})")
            print(f"  Discarded checkpoint keys: {len(discarded_keys)} (original 16-class head & loss weights)")
            print("=" * 70)

        return model, report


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

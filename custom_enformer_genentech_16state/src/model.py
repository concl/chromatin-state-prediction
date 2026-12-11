"""Model definitions for the Controlled Head-to-Head Benchmark:
Custom Enformer vs Genentech on 16-State Chromatin Annotations.

This module defines:
1. CustomEnformer16State: Our custom Enformer architecture (full 11-transformer trunk
   from EleutherAI/enformer-official-rough + 16-state linear classification head).
2. Genentech16StateModel: Wrapper for Genentech's published model checkpoint
   (human-chromhmm-fullstack-model) loaded from model.ckpt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomEnformer16State(nn.Module):
    """Our UCLA Custom Enformer model adapted for 16-state full-stack chromatin prediction.

    Architecture:
    - Backbone: EleutherAI/enformer-official-rough (full 11-transformer Enformer trunk)
    - Input: 196,608 bp genomic DNA sequence (integer-encoded [B, 196608] or one-hot [B, 4, 196608])
    - Embeddings: [B, 896, 3072] covering the central 114,688 bp (896 bins @ 128 bp resolution)
    - Flanks: 40,960 bp context on each side (320 bins cropped on each end of 1,536 raw bins)
    - Output Head: Linear(3072 -> 16), projecting each bin to 16 state logits
    - Forward Output: [B, 896, 16] per-bin logits
    """

    def __init__(
        self,
        num_classes: int = 16,
        pretrained_backbone: str = "EleutherAI/enformer-official-rough",
        use_checkpointing: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.pretrained_backbone = pretrained_backbone

        # Patch Enformer to bypass transformers version conflict if needed
        from enformer_pytorch import Enformer

        if not hasattr(Enformer, "all_tied_weights_keys"):
            Enformer.all_tied_weights_keys = property(lambda self: {})

        self.enformer = Enformer.from_pretrained(pretrained_backbone)
        if hasattr(self.enformer, "use_checkpointing"):
            self.enformer.use_checkpointing = use_checkpointing
        self.classifier = nn.Linear(3072, num_classes)

        # Coordinate alignment constants
        self.window_size = 196608
        self.bin_size = 128
        self.raw_bins = 1536
        self.crop_bins = 320
        self.target_bins = 896  # 1536 - 2 * 320
        self.flank_bp = 40960   # 320 * 128
        self.pred_span_bp = 114688  # 896 * 128

        # For predicting 1024 bp intervals centered in the 196608 bp context window:
        # 1024 bp = 8 bins of 128 bp.
        # Center of 896 bins is bin 448 (0-indexed).
        # Central 8 bins are bins 444 to 451 (inclusive).
        self.interval_bin_start = 444
        self.interval_bin_end = 452  # slice 444:452 yields 8 bins

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass for full-sequence binned prediction.

        Args:
            input_ids: LongTensor of shape [B, 196608] with values 0..4 (A, C, G, T, N)
                       or FloatTensor of shape [B, 4, 196608] one-hot encoded.

        Returns:
            Logits of shape [B, 896, num_classes].
        """
        # Convert one-hot to integer IDs if needed
        if input_ids.dim() == 3 and input_ids.shape[1] == 4:
            # [B, 4, L] -> [B, L]
            input_ids = input_ids.argmax(dim=1)

        # On <16 GB GPUs (e.g., 11 GB GTX 1080 Ti), checkpoint stem & conv_tower too
        # so forward+backward fits comfortably in VRAM.
        use_full_ckpt = (
            getattr(self.enformer, "use_checkpointing", False)
            and torch.is_grad_enabled()
            and input_ids.is_cuda
            and torch.cuda.get_device_properties(input_ids.device).total_memory < 16 * 1024**3
        )
        if use_full_ckpt:
            from einops import rearrange
            from enformer_pytorch.data import seq_indices_to_one_hot
            from torch.utils.checkpoint import checkpoint, checkpoint_sequential

            x = seq_indices_to_one_hot(input_ids)
            no_batch = x.ndim == 2
            if no_batch:
                x = rearrange(x, "... -> () ...")
            x = rearrange(x, "b n d -> b d n")
            x = checkpoint(self.enformer.stem, x, use_reentrant=False)
            x = checkpoint_sequential(
                self.enformer.conv_tower, len(self.enformer.conv_tower), x, use_reentrant=False
            )
            x = rearrange(x, "b d n -> b n d")
            x = checkpoint_sequential(
                self.enformer.transformer, len(self.enformer.transformer), x, use_reentrant=False
            )
            x = self.enformer.crop_final(x)
            embeddings = self.enformer.final_pointwise(x)
            if no_batch:
                embeddings = rearrange(embeddings, "() ... -> ...")
        else:
            embeddings = self.enformer(input_ids, return_only_embeddings=True)  # [B, 896, 3072]

        logits = self.classifier(embeddings)  # [B, 896, num_classes]
        return logits

    def predict_interval_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Predict 16-class logits for a 1,024 bp interval centered in the 196,608 bp window.

        Extracts the central 8 bins (each 128 bp) covering the exact 1,024 bp target interval
        and average-pools their logits to produce a single prediction vector per interval.

        Args:
            input_ids: LongTensor [B, 196608] or FloatTensor [B, 4, 196608].

        Returns:
            Logits of shape [B, num_classes].
        """
        binned_logits = self.forward(input_ids)  # [B, 896, 16]
        # Central 8 bins: 444:452
        interval_logits = binned_logits[:, self.interval_bin_start:self.interval_bin_end, :]  # [B, 8, 16]
        return interval_logits.mean(dim=1)  # [B, 16]

    def save_checkpoint(self, path: Union[str, Path], metadata: Optional[dict] = None) -> None:
        """Save model checkpoint including classification head and configuration."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "state_dict": self.state_dict(),
            "num_classes": self.num_classes,
            "pretrained_backbone": self.pretrained_backbone,
            "metadata": metadata or {},
        }
        torch.save(checkpoint, path)

    @classmethod
    def load_checkpoint(cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> "CustomEnformer16State":
        """Load model from saved checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        num_classes = checkpoint.get("num_classes", 16)
        backbone = checkpoint.get("pretrained_backbone", "EleutherAI/enformer-official-rough")
        model = cls(num_classes=num_classes, pretrained_backbone=backbone)
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        model.to(device)
        return model


class Genentech16StateModel(nn.Module):
    """Wrapper around Genentech's published Enformer full-stack model.

    Loads the pretrained EnformerTrunk (1 transformer) and 16-class ConvHead
    directly from `model.ckpt`, avoiding LightningModel / genomepy dependencies.
    Provides a standardized inference API matching `CustomEnformer16State`.
    """

    def __init__(self, checkpoint_path: Union[str, Path], device: Union[str, torch.device] = "cpu"):
        super().__init__()
        self.checkpoint_path = str(checkpoint_path)
        self.device = torch.device(device)

        from grelu.model.trunks.enformer import EnformerTrunk
        from grelu.model.heads import ConvHead

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        sd = checkpoint.get("state_dict", checkpoint)

        self.embedding = EnformerTrunk(n_conv=7, channels=1536, n_transformers=1, crop_len=0)
        trunk_sd = {k[len("model.embedding."):]: v for k, v in sd.items() if k.startswith("model.embedding.")}
        self.embedding.load_state_dict(trunk_sd, strict=True)

        self.head = ConvHead(n_tasks=16, in_channels=3072, pool_func="avg")
        head_sd = {k[len("model.head."):]: v for k, v in sd.items() if k.startswith("model.head.")}
        self.head.load_state_dict(head_sd, strict=True)

        self.to(self.device)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for Genentech model.

        Args:
            x: Sequence tensor. Genentech expects one-hot FloatTensor [B, 4, 1024].
               If integer IDs [B, 1024] are passed, they are automatically one-hot encoded.

        Returns:
            Logits of shape [B, 16].
        """
        if x.dim() == 2:
            # Convert [B, 1024] integer IDs (0..3, with 4 as N) to [B, 4, 1024] one-hot
            B, L = x.shape
            onehot = torch.zeros((B, 4, L), dtype=torch.float32, device=x.device)
            for c in range(4):
                onehot[:, c, :] = (x == c).float()
            x = onehot
        elif x.dim() == 3 and x.shape[1] != 4 and x.shape[2] == 4:
            x = x.transpose(1, 2)

        emb = self.embedding(x)
        out = self.head(emb)  # [B, 16, 1]
        if out.dim() == 3 and out.shape[-1] == 1:
            out = out.squeeze(-1)
        return out

    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Predict probability distribution over 16 classes."""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

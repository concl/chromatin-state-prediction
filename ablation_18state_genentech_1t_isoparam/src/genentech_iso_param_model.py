"""Genentech 1-Transformer Iso-Parameter Control Model (~229.9M Active Params, n_transformers=1).

Isolates **parameter count** from **transformer attention depth**:
  - Preserves Genentech's pretrained `EnformerTrunk(n_transformers=1)` from
    `Genentech/human-chromhmm-fullstack-model` (`71,442,944` backbone params:
    7 conv blocks + 1 transformer block + pointwise conv) BIT-FOR-BIT at init.
  - Inserts `n_ffn_blocks=10` **strictly pointwise** (zero self-attention, zero
    cross-position mixing) pre-LayerNorm GELU residual FFN blocks directly after
    `transformer_tower.blocks[0]` and before `pointwise_conv`:
        d_model=1536, hidden_dim=5153, dropout=0.4
    yielding `158,397,770` added non-attention parameters (vs. `158,402,560` for
    10 transformer blocks in `1T -> 11T` scratch and `C3`: -4,790 params, -0.0021%).
  - Total active parameters: `229,896,028` (vs. `229,900,818` for `11T` -> 99.9979%
    iso-parameter match) while keeping attention depth STRICTLY at `n_transformers=1`.
  - Residual output projections (`dense2`) are zero-initialized so step 0 computes
    the EXACT same function as Genentech `1T`, and every added block receives direct
    upstream gradient on step 1 through the identity residual highway.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from grelu.model.heads import ConvHead
from grelu.model.trunks.enformer import EnformerTrunk
from torch.utils.checkpoint import checkpoint

VALID_RESIDUAL_INITS = ("zero", "normal")
VALID_CHECKPOINTING_MODES = ("auto", "true", "false")

# Reference counts from `ablation_18state_genentech_1t_to_11t_scratch` & `C3`
TARGET_1T_BACKBONE_PARAMS = 71_442_944
TARGET_11T_ADDED_PARAMS = 158_402_560
TARGET_11T_TOTAL_PARAMS = 229_900_818


def compute_iso_param_hidden_dim(
    d_model: int,
    n_ffn_blocks: int,
    target_added_params: int = TARGET_11T_ADDED_PARAMS,
) -> int:
    """Compute FFN hidden dim so `n_ffn_blocks` pointwise pre-LN FFNs match target params.

    Params per block = (d_model * H + H) + (H * d_model + d_model) + 2 * d_model
                     = (2 * d_model + 1) * H + 3 * d_model.
    """
    if n_ffn_blocks <= 0:
        raise ValueError(f"n_ffn_blocks must be >= 1, got {n_ffn_blocks}")
    per_block_target = target_added_params / float(n_ffn_blocks)
    hidden = (per_block_target - 3.0 * d_model) / (2.0 * d_model + 1.0)
    return max(1, int(round(hidden)))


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


class PointwiseResidualFFNBlock(nn.Module):
    """Strictly pointwise (zero cross-position mixing) pre-LN GELU residual FFN block."""

    def __init__(
        self,
        d_model: int = 1536,
        hidden_dim: int = 5153,
        dropout: float = 0.4,
        residual_init: str = "zero",
        init_std: float = 1e-3,
    ) -> None:
        super().__init__()
        if residual_init not in VALID_RESIDUAL_INITS:
            raise ValueError(f"residual_init must be one of {VALID_RESIDUAL_INITS}, got {residual_init!r}")
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.norm = nn.LayerNorm(self.d_model)
        self.dense1 = nn.Linear(self.d_model, self.hidden_dim)
        self.act = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.dense2 = nn.Linear(self.hidden_dim, self.d_model)
        self.drop2 = nn.Dropout(dropout)

        if residual_init == "zero":
            nn.init.zeros_(self.dense2.weight)
            nn.init.zeros_(self.dense2.bias)
        else:
            nn.init.normal_(self.dense2.weight, mean=0.0, std=init_std)
            nn.init.zeros_(self.dense2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pointwise residual MLP independently to every position along axis 1.

        Args:
            x: Tensor of shape `[B, L, d_model]`.
        """
        h = self.norm(x)
        h = self.dense1(h)
        h = self.act(h)
        h = self.drop1(h)
        h = self.dense2(h)
        h = self.drop2(h)
        return x + h


class Genentech1TIsoParamModel(nn.Module):
    """Genentech `1T` trunk + `n_ffn_blocks` pointwise residual FFNs (strictly `n_transformers=1`)."""

    def __init__(
        self,
        num_labels: int = 18,
        crop_len: int = 320,
        n_ffn_blocks: int = 10,
        ffn_hidden_dim: int = 5153,
        channels: int = 1536,
        n_heads: int = 8,
        key_len: int = 64,
        attn_dropout: float = 0.05,
        pos_dropout: float = 0.01,
        ff_dropout: float = 0.4,
        residual_init: str = "zero",
        gradient_checkpointing: str | bool = "auto",
    ) -> None:
        super().__init__()
        if int(n_ffn_blocks) < 1:
            raise ValueError(f"n_ffn_blocks must be >= 1, got {n_ffn_blocks}")
        if int(ffn_hidden_dim) < 1:
            raise ValueError(f"ffn_hidden_dim must be >= 1, got {ffn_hidden_dim}")

        self.num_labels = int(num_labels)
        self.crop_len = int(crop_len)
        self.n_transformers = 1  # Strictly locked at 1!
        self.num_transformer_layers = 1
        self.n_ffn_blocks = int(n_ffn_blocks)
        self.ffn_hidden_dim = int(ffn_hidden_dim)
        self.channels = int(channels)
        self.n_heads = int(n_heads)
        self.key_len = int(key_len)
        self.attn_dropout = float(attn_dropout)
        self.pos_dropout = float(pos_dropout)
        self.ff_dropout = float(ff_dropout)
        self.residual_init = str(residual_init)
        self.gradient_checkpointing = self._normalize_checkpointing_mode(gradient_checkpointing)

        self.embedding = EnformerTrunk(
            n_conv=7,
            channels=self.channels,
            n_transformers=1,
            n_heads=self.n_heads,
            key_len=self.key_len,
            attn_dropout=self.attn_dropout,
            pos_dropout=self.pos_dropout,
            ff_dropout=self.ff_dropout,
            crop_len=0,
        )

        # Strictly pointwise extra capacity occupying the exact slot of pruned transformer blocks 1..10
        self.extra_ffn_blocks = nn.ModuleList(
            [
                PointwiseResidualFFNBlock(
                    d_model=self.channels,
                    hidden_dim=self.ffn_hidden_dim,
                    dropout=self.ff_dropout,
                    residual_init=self.residual_init,
                )
                for _ in range(self.n_ffn_blocks)
            ]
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
        conv_layer = self.head.channel_transform.conv.layer
        nn.init.kaiming_normal_(conv_layer.weight, mode="fan_out", nonlinearity="relu")
        if conv_layer.bias is not None:
            nn.init.zeros_(conv_layer.bias)

    def _should_checkpoint_ffn(self, x: torch.Tensor) -> bool:
        if not (self.training and torch.is_grad_enabled()):
            return False
        if self.gradient_checkpointing == "false":
            return False
        if self.gradient_checkpointing == "true":
            return True
        return x.is_cuda and self.n_ffn_blocks > 1

    def _should_checkpoint_conv_blocks(self, x: torch.Tensor) -> bool:
        if not (self.training and torch.is_grad_enabled() and x.is_cuda):
            return False
        if self.gradient_checkpointing == "false":
            return False
        total_mem = torch.cuda.get_device_properties(x.device).total_memory
        return total_mem < 16 * 1024**3

    def _forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Run conv tower -> single transformer block -> pointwise FFN blocks -> pointwise conv."""
        ckpt_ffn = self._should_checkpoint_ffn(x)
        ckpt_conv = self._should_checkpoint_conv_blocks(x)

        for idx, block in enumerate(self.embedding.conv_tower.blocks):
            if ckpt_conv and idx >= 1:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        # (B, C, L) -> (B, L, C)
        x = rearrange(x, "b t l -> b l t")
        # STRICTLY 1 self-attention block
        assert len(self.embedding.transformer_tower.blocks) == 1
        x = self.embedding.transformer_tower.blocks[0](x)

        # Pointwise non-attention residual FFN blocks (zero cross-position mixing)
        for block in self.extra_ffn_blocks:
            if ckpt_ffn:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        # (B, L, C) -> (B, C, L)
        x = rearrange(x, "b l t -> b t l")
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
        return {
            "model_type": "Genentech1TIsoParamModel",
            "num_labels": int(self.num_labels),
            "crop_len": int(self.crop_len),
            "num_transformer_layers": 1,
            "n_transformers": 1,
            "n_ffn_blocks": int(self.n_ffn_blocks),
            "ffn_hidden_dim": int(self.ffn_hidden_dim),
            "channels": int(self.channels),
            "n_heads": int(self.n_heads),
            "key_len": int(self.key_len),
            "attn_dropout": float(self.attn_dropout),
            "pos_dropout": float(self.pos_dropout),
            "ff_dropout": float(self.ff_dropout),
            "residual_init": self.residual_init,
        }

    def parameter_summary(self) -> Dict[str, int]:
        def _count(mod: Optional[nn.Module]) -> int:
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0

        pretrained_backbone = _count(self.embedding)
        added_ffn = _count(self.extra_ffn_blocks)
        head = _count(self.head)
        return {
            "total_parameters": pretrained_backbone + added_ffn + head,
            "trainable_parameters": int(sum(p.numel() for p in self.parameters() if p.requires_grad)),
            "backbone_parameters": pretrained_backbone + added_ffn,
            "pretrained_1t_backbone_parameters": pretrained_backbone,
            "conv_tower_parameters": _count(self.embedding.conv_tower),
            "transformer_parameters": _count(self.embedding.transformer_tower),
            "pointwise_conv_parameters": _count(self.embedding.pointwise_conv),
            "extra_ffn_parameters": added_ffn,
            "head_parameters": head,
            "delta_vs_11t_total_parameters": (pretrained_backbone + added_ffn + head) - TARGET_11T_TOTAL_PARAMS,
            "delta_vs_11t_added_parameters": added_ffn - TARGET_11T_ADDED_PARAMS,
        }

    def pretrained_backbone_parameters(self) -> list[nn.Parameter]:
        return list(self.embedding.parameters())

    def new_capacity_parameters(self) -> list[nn.Parameter]:
        return list(self.extra_ffn_blocks.parameters()) + list(self.head.parameters())

    @classmethod
    def load_from_genentech_checkpoint(
        cls,
        ckpt_path: str | Path | None = None,
        num_labels: int = 18,
        crop_len: int = 320,
        n_ffn_blocks: int = 10,
        ffn_hidden_dim: int | None = None,
        residual_init: str = "zero",
        gradient_checkpointing: str | bool = "auto",
        init_seed: int = 42,
        map_location: str | torch.device = "cpu",
        verbose: bool = True,
    ) -> Tuple["Genentech1TIsoParamModel", Dict[str, Any]]:
        """Load Genentech's pretrained `1T` checkpoint and attach pointwise iso-param FFNs."""
        resolved_ckpt = resolve_genentech_ckpt_path(ckpt_path, verbose=verbose)
        if verbose:
            print(f"Loading Genentech 1T checkpoint from {resolved_ckpt} ...")

        checkpoint_obj = torch.load(resolved_ckpt, map_location=map_location, weights_only=False)
        state_dict = checkpoint_obj.get("state_dict", checkpoint_obj)
        hp = checkpoint_obj.get("hyper_parameters", {})
        model_params = hp.get("model_params", {})
        pretrained_n_tx = int(model_params.get("n_transformers", 1))
        if pretrained_n_tx != 1:
            raise ValueError(
                f"Expected Genentech 1T baseline checkpoint (n_transformers=1), got {pretrained_n_tx}"
            )

        channels = int(model_params.get("channels", 1536))
        n_heads = int(model_params.get("n_heads", 8))
        key_len = int(model_params.get("key_len", 64))
        if ffn_hidden_dim is None:
            ffn_hidden_dim = compute_iso_param_hidden_dim(channels, n_ffn_blocks)

        torch.manual_seed(init_seed)
        model = cls(
            num_labels=num_labels,
            crop_len=crop_len,
            n_ffn_blocks=n_ffn_blocks,
            ffn_hidden_dim=ffn_hidden_dim,
            channels=channels,
            n_heads=n_heads,
            key_len=key_len,
            residual_init=residual_init,
            gradient_checkpointing=gradient_checkpointing,
        )

        backbone_dict: Dict[str, Any] = {}
        discarded_keys: list[str] = []
        for k, v in state_dict.items():
            if k.startswith("model.embedding."):
                backbone_dict[k[len("model.embedding."):]] = v
            elif k.startswith("embedding."):
                backbone_dict[k[len("embedding."):]] = v
            else:
                discarded_keys.append(k)

        # STRICT load: every single key of the 1T trunk must match exactly!
        model.embedding.load_state_dict(backbone_dict, strict=True)

        summary = model.parameter_summary()
        total = summary["total_parameters"]
        pretrained = summary["pretrained_1t_backbone_parameters"]
        retained_pct = (pretrained / total) * 100.0 if total > 0 else 0.0
        pct_diff_vs_11t = (summary["delta_vs_11t_total_parameters"] / TARGET_11T_TOTAL_PARAMS) * 100.0

        report: Dict[str, Any] = {
            "model_type": "Genentech1TIsoParamModel",
            "checkpoint_path": str(resolved_ckpt),
            "num_labels": int(num_labels),
            "crop_len": int(crop_len),
            "n_transformers": 1,
            "n_ffn_blocks": int(n_ffn_blocks),
            "ffn_hidden_dim": int(ffn_hidden_dim),
            "residual_init": residual_init,
            "gradient_checkpointing": model.gradient_checkpointing,
            "pretrained_parameter_retained_pct": round(retained_pct, 4),
            "iso_param_match_pct_diff_vs_11t": round(pct_diff_vs_11t, 6),
            "transferred_keys_count": len(backbone_dict),
            "discarded_checkpoint_keys_count": len(discarded_keys),
            "discarded_checkpoint_keys": discarded_keys,
            "checkpoint_hyper_parameters": _make_json_serializable(hp),
            **summary,
        }

        if verbose:
            print("=" * 76)
            print("Genentech 1T Iso-Parameter Control Weight Transfer Report")
            print("=" * 76)
            print(f"  Checkpoint source         : {resolved_ckpt.name}")
            print(f"  Transformer depth         : STRICTLY 1 (no extra self-attention)")
            print(f"  Extra pointwise FFN blocks: {n_ffn_blocks} x (LN->{channels}->{ffn_hidden_dim}->ReLU->Drop(0.4)->{channels})")
            print(f"  Residual init             : {residual_init}")
            print(f"  Pretrained 1T backbone    : {pretrained:,} ({retained_pct:.2f}% of total)")
            print(f"  Added pointwise FFN params: {summary['extra_ffn_parameters']:,} (vs 11T added {TARGET_11T_ADDED_PARAMS:,}, delta {summary['delta_vs_11t_added_parameters']:+,})")
            print(f"  New 18-class ConvHead     : {summary['head_parameters']:,}")
            print(f"  Total active parameters   : {total:,} ({total / 1e6:.4f}M)")
            print(f"  Match vs 11T (229,900,818): delta {summary['delta_vs_11t_total_parameters']:+,} ({pct_diff_vs_11t:+.4f}%)")
            print("=" * 76)

        return model, report


def load_genentech_isoparam_checkpoint(
    ckpt_path: str | Path,
    *,
    num_labels: int = 18,
    crop_len: int = 320,
    map_location: str | torch.device = "cpu",
    gradient_checkpointing: str | bool = "false",
) -> Tuple[Genentech1TIsoParamModel, Dict[str, Any]]:
    """Load a saved `Genentech1TIsoParamModel` checkpoint and reconstruct exact architecture."""
    ckpt_file = Path(ckpt_path).resolve()
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    raw = torch.load(ckpt_file, map_location=map_location, weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        state_dict = dict(raw["state_dict"])
        cfg = dict(raw.get("config") or raw.get("metadata") or {})
        from_meta = bool(cfg)
    elif isinstance(raw, dict):
        state_dict = dict(raw)
        cfg = {}
        from_meta = False
    else:
        raise TypeError(f"Unsupported checkpoint payload type: {type(raw)}")

    # Strictly enforce n_transformers == 1
    tx_indices = {
        int(k.split("embedding.transformer_tower.blocks.")[1].split(".")[0])
        for k in state_dict.keys()
        if k.startswith("embedding.transformer_tower.blocks.")
    }
    if tx_indices != {0}:
        raise ValueError(
            f"Expected strictly 1 transformer block (index 0) in iso-param checkpoint, got indices {sorted(tx_indices)}"
        )

    ffn_indices = {
        int(k.split("extra_ffn_blocks.")[1].split(".")[0])
        for k in state_dict.keys()
        if k.startswith("extra_ffn_blocks.")
    }
    if not ffn_indices:
        raise ValueError(f"No extra_ffn_blocks.* keys found in checkpoint {ckpt_file}")
    inferred_n_ffn = max(ffn_indices) + 1
    if "n_ffn_blocks" in cfg and int(cfg["n_ffn_blocks"]) != inferred_n_ffn:
        raise ValueError(
            f"Metadata declares n_ffn_blocks={cfg['n_ffn_blocks']} but state_dict has {inferred_n_ffn}"
        )

    d1_key = "extra_ffn_blocks.0.dense1.weight"
    inferred_hidden, inferred_channels = state_dict[d1_key].shape
    if "ffn_hidden_dim" in cfg and int(cfg["ffn_hidden_dim"]) != int(inferred_hidden):
        raise ValueError(
            f"Metadata declares ffn_hidden_dim={cfg['ffn_hidden_dim']} but state_dict has {inferred_hidden}"
        )

    head_key = "head.channel_transform.conv.layer.weight"
    resolved_labels = int(cfg.get("num_labels", state_dict[head_key].shape[0] if head_key in state_dict else num_labels))
    rcb_key = "embedding.transformer_tower.blocks.0.mha.rel_content_bias"
    inferred_heads = int(state_dict[rcb_key].shape[1]) if rcb_key in state_dict else 8
    inferred_key_len = int(state_dict[rcb_key].shape[3]) if rcb_key in state_dict else 64

    model = Genentech1TIsoParamModel(
        num_labels=resolved_labels,
        crop_len=int(cfg.get("crop_len", crop_len)),
        n_ffn_blocks=inferred_n_ffn,
        ffn_hidden_dim=int(inferred_hidden),
        channels=int(cfg.get("channels", inferred_channels)),
        n_heads=int(cfg.get("n_heads", inferred_heads)),
        key_len=int(cfg.get("key_len", inferred_key_len)),
        attn_dropout=float(cfg.get("attn_dropout", 0.05)),
        pos_dropout=float(cfg.get("pos_dropout", 0.01)),
        ff_dropout=float(cfg.get("ff_dropout", 0.4)),
        residual_init=str(cfg.get("residual_init", "zero")),
        gradient_checkpointing=gradient_checkpointing,
    )
    model.load_state_dict(state_dict, strict=True)

    return model, {
        "num_labels": resolved_labels,
        "crop_len": model.crop_len,
        "n_transformers": 1,
        "n_ffn_blocks": model.n_ffn_blocks,
        "ffn_hidden_dim": model.ffn_hidden_dim,
        "residual_init": model.residual_init,
        "from_metadata": from_meta,
        "config": cfg,
    }


def add_isoparam_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n_ffn_blocks", type=int, default=10)
    parser.add_argument(
        "--ffn_hidden_dim",
        type=int,
        default=None,
        help="Hidden width of each pointwise FFN block (default: auto-computed to match 229.9M 11T active params).",
    )
    parser.add_argument(
        "--residual_init",
        type=str,
        default="zero",
        choices=list(VALID_RESIDUAL_INITS),
        help="Init for extra FFN dense2 ('zero' = exact bit-for-bit 1T parity at step 0).",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        type=str,
        default="auto",
        choices=list(VALID_CHECKPOINTING_MODES),
    )


def format_isoparam_summary(summary: Dict[str, int], n_ffn_blocks: int, ffn_hidden_dim: int) -> list[str]:
    return [
        f"Genentech 1T Iso-Param Parameter Summary (n_transformers=1, n_ffn_blocks={n_ffn_blocks}, H={ffn_hidden_dim}):",
        f"  Total active parameters         : {summary['total_parameters']:,} ({summary['total_parameters'] / 1e6:.4f}M)",
        f"    - Pretrained 1T backbone      : {summary['pretrained_1t_backbone_parameters']:,}",
        f"        * Conv tower (7 blocks)   : {summary['conv_tower_parameters']:,}",
        f"        * Transformer block 0     : {summary['transformer_parameters']:,}",
        f"        * Pointwise conv          : {summary['pointwise_conv_parameters']:,}",
        f"    - Added pointwise FFN ({n_ffn_blocks}x)   : {summary['extra_ffn_parameters']:,}",
        f"    - 18-class ConvHead           : {summary['head_parameters']:,}",
        f"  Delta vs 11T (229,900,818)      : {summary['delta_vs_11t_total_parameters']:+,} ({summary['delta_vs_11t_total_parameters'] / TARGET_11T_TOTAL_PARAMS * 100:+.4f}%)",
    ]


def _make_json_serializable(obj: Any) -> Any:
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


def save_checkpoint_loading_report(report: Dict[str, Any], output_path: str | Path) -> None:
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(_make_json_serializable(report), indent=2, default=str), encoding="utf-8")
    print(f"Weight transfer report saved to {out_file}")

"""Genentech 18-State Model Construction and Pretrained Weight Loading.

Faithfully reproduces Genentech's EnformerPretrainedModel and LightningModel
architecture adapted for 18-class cell-specific chromatin state prediction.
Loads pretrained weights strictly from Genentech's base Enformer model
(Genentech/enformer-model, human_state_dict.h5), preserving all applicable
backbone representations (conv tower, transformer tower block 0, pointwise conv)
and initializing only the 18-class output head from scratch.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from grelu.lightning import LightningModel
from grelu.model.heads import ConvHead
from grelu.model.models import BaseModel, EnformerModel

logger = logging.getLogger(__name__)


def load_genentech_enformer_base(
    n_tasks: int = 18,
    crop_len: int = 320,
    n_transformers: int = 1,
    channels: int = 1536,
    n_heads: int = 8,
    key_len: int = 64,
    attn_dropout: float = 0.05,
    pos_dropout: float = 0.01,
    ff_dropout: float = 0.4,
    final_act_func: Optional[str] = None,
    final_pool_func: Optional[str] = None,
    local_weights_path: Optional[str | Path] = None,
    device: Optional[str | torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[BaseModel, Dict[str, Any]]:
    """Build EnformerPretrainedModel adapted for 18 classes with weight transfer audit.

    Initializes the full 11-transformer EnformerModel, loads the published
    human_state_dict.h5 backbone weights from Genentech/enformer-model,
    truncates the transformer tower to n_transformers (default 1, matching Genentech),
    and installs a fresh 18-class ConvHead without pooling (preserving 896 output bins).

    Args:
        n_tasks: Number of output chromatin state classes (18).
        crop_len: Flank cropping length (320 bins cropped on each side yields 896 central bins).
        n_transformers: Number of transformer blocks retained (1).
        channels: Trunk convolution tower channels (1536).
        n_heads: Attention heads (8).
        key_len: Key/value vector length (64).
        attn_dropout: Attention dropout (0.05).
        pos_dropout: Positional dropout (0.01).
        ff_dropout: Feedforward dropout (0.4).
        final_act_func: Activation function for output head (None, raw logits for loss).
        final_pool_func: Pooling function for output head (None, preserves per-bin outputs).
        local_weights_path: Path to cached human_state_dict.h5 file.
        device: Device to place layers on.
        dtype: Data type for layers.

    Returns:
        Tuple of (model, audit_report_dict).
    """
    # 1. Instantiate the full base Enformer model (5313 tasks, 11 transformers)
    full_model = EnformerModel(
        crop_len=crop_len,
        n_tasks=5313,
        channels=channels,
        n_transformers=11,
        n_heads=n_heads,
        key_len=key_len,
        attn_dropout=attn_dropout,
        pos_dropout=pos_dropout,
        ff_dropout=ff_dropout,
        final_act_func=None,
        final_pool_func=None,
        dtype=dtype,
        device=device,
    )

    # 2. Locate and load pretrained human_state_dict.h5
    weights_path = None
    candidates = []
    if local_weights_path:
        candidates.append(Path(local_weights_path))
    candidates.extend([
        Path("/u/scratch/a/aparikh/enformer/models/human_state_dict.h5"),
        Path.home() / ".cache/huggingface/hub/models--Genentech--enformer-model/snapshots/eaadc28563b1532e3ac3e8fa52bad73f32dac2bf/human_state_dict.h5",
    ])
    # Search huggingface hub cache
    hf_cache_matches = list(Path.home().glob(".cache/huggingface/hub/models--Genentech--enformer-model/**/human_state_dict.h5"))
    candidates.extend(hf_cache_matches)

    for cand in candidates:
        if cand.exists():
            weights_path = cand
            break

    if weights_path is None:
        from huggingface_hub import hf_hub_download
        logger.info("Downloading Genentech/enformer-model human_state_dict.h5 from Hugging Face...")
        weights_path = Path(hf_hub_download(
            repo_id="Genentech/enformer-model",
            filename="human_state_dict.h5",
            local_dir="/u/scratch/a/aparikh/enformer/models",
        ))

    logger.info(f"Loading pretrained backbone weights from: {weights_path}")
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)

    # 3. Load state dict into the full base model
    incompatible = full_model.load_state_dict(state_dict, strict=True)
    logger.info("Strictly loaded full Enformer base weights without missing or unexpected keys.")

    # 4. Truncate transformer depth to n_transformers (block 0 preserved, blocks 1-10 discarded)
    total_transformer_blocks_before = len(full_model.embedding.transformer_tower.blocks)
    full_model.embedding.transformer_tower.blocks = (
        full_model.embedding.transformer_tower.blocks[:n_transformers]
    )
    total_transformer_blocks_after = len(full_model.embedding.transformer_tower.blocks)

    # 5. Build fresh 18-class ConvHead
    # in_channels is 2 * channels = 3072 from pointwise conv
    head = ConvHead(
        n_tasks=n_tasks,
        in_channels=2 * channels,
        act_func=final_act_func,
        pool_func=final_pool_func,
        norm=False,
        dtype=dtype,
        device=device,
    )

    # 6. Assemble into BaseModel (gReLU standard BaseModel container)
    model = BaseModel(embedding=full_model.embedding, head=head)

    # 7. Comprehensive parameter audit
    total_params = sum(p.numel() for p in model.parameters())
    trunk_params = sum(p.numel() for p in model.embedding.parameters())
    head_params = sum(p.numel() for p in model.head.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    trunk_keys = [k for k, _ in model.embedding.named_parameters()]
    head_keys = [k for k, _ in model.head.named_parameters()]

    audit_report = {
        "status": "success",
        "pretrained_source": str(weights_path),
        "source_repo": "Genentech/enformer-model",
        "source_filename": "human_state_dict.h5",
        "total_parameters": total_params,
        "pretrained_trunk_parameters": trunk_params,
        "pretrained_trunk_percent": round(trunk_params / total_params * 100, 4),
        "newly_initialized_head_parameters": head_params,
        "newly_initialized_head_percent": round(head_params / total_params * 100, 4),
        "trainable_parameters": trainable_params,
        "n_tasks": n_tasks,
        "crop_len": crop_len,
        "n_transformers": n_transformers,
        "transformer_blocks_before_truncation": total_transformer_blocks_before,
        "transformer_blocks_after_truncation": total_transformer_blocks_after,
        "final_pool_func": final_pool_func,
        "missing_weights": incompatible.missing_keys if hasattr(incompatible, "missing_keys") else [],
        "unexpected_weights": incompatible.unexpected_keys if hasattr(incompatible, "unexpected_keys") else [],
        "trunk_parameter_keys_count": len(trunk_keys),
        "head_parameter_keys": head_keys,
    }

    return model, audit_report


def build_genentech_lightning_model(
    config: dict,
    class_weights: Optional[torch.Tensor] = None,
    save_reports: bool = True,
    output_dir: Optional[Path] = None,
) -> Tuple[LightningModel, Dict[str, Any]]:
    """Build and configure the full gReLU LightningModel for 18-state training.

    Args:
        config: Experiment configuration dictionary.
        class_weights: Optional 18-element class weight tensor.
        save_reports: If True, writes architecture and weight reports to metadata/.
        output_dir: Root directory of this experiment (default: exp_18state_genentech_original_recipe_failed).

    Returns:
        Tuple of (LightningModel, audit_report).
    """
    model_params = config.get("model_params", {}).copy()
    train_params = config.get("train_params", {}).copy()

    n_tasks = model_params.get("n_tasks", 18)
    crop_len = model_params.get("crop_len", 320)
    n_transformers = model_params.get("n_transformers", 1)
    final_pool_func = model_params.get("final_pool_func", None)
    pretrained_info = model_params.get("pretrained_source", {})
    local_weights_path = pretrained_info.get("local_cache_path", None)

    # 1. Build the faithful base model with loaded pretrained backbone
    base_model, audit_report = load_genentech_enformer_base(
        n_tasks=n_tasks,
        crop_len=crop_len,
        n_transformers=n_transformers,
        final_pool_func=final_pool_func,
        local_weights_path=local_weights_path,
    )

    # 2. Attach class weights if provided
    if class_weights is not None:
        train_params["class_weights"] = class_weights

    # 3. Create gReLU LightningModel container
    # Pass a custom model_params dict that reflects the settings
    lm_model_params = {
        "model_type": "EnformerPretrainedModel",
        "n_tasks": n_tasks,
        "crop_len": crop_len,
        "n_transformers": n_transformers,
        "final_pool_func": final_pool_func,
    }

    # Instantiate LightningModel
    # Note: We build LightningModel, then substitute the rigorously audited base_model
    # into pl_model.model to ensure exact weight loading and avoid any re-downloading.
    pl_model = LightningModel(
        model_params=lm_model_params,
        train_params=train_params,
    )
    pl_model.model = base_model

    # Ensure loss is initialized with the proper class weights
    pl_model.initialize_loss()

    # 4. Save metadata reports if requested
    if save_reports:
        out_root = Path(output_dir or Path(__file__).resolve().parent.parent)
        meta_dir = out_root / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)

        with open(meta_dir / "pretrained_weights_report.json", "w") as f:
            json.dump(audit_report, f, indent=2)

        arch_report = {
            "model_type": "EnformerPretrainedModel",
            "backbone": "EnformerTrunk",
            "conv_tower_blocks": 7,
            "pooling_factor": 128,
            "transformer_blocks": n_transformers,
            "transformer_heads": 8,
            "transformer_key_len": 64,
            "pointwise_conv_channels": 3072,
            "crop_len": crop_len,
            "prediction_bins": 1536 - 2 * crop_len if crop_len > 0 else 1536,
            "head": "ConvHead",
            "head_in_channels": 3072,
            "head_out_channels": n_tasks,
            "head_pooling": str(final_pool_func),
            "loss_function": "CrossEntropyLoss",
            "activation": "Softmax(dim=1)",
            "optimizer": train_params.get("optimizer", "adam"),
            "learning_rate": train_params.get("lr", 1e-4),
            "total_parameters": audit_report["total_parameters"],
            "pretrained_parameters": audit_report["pretrained_trunk_parameters"],
            "head_parameters": audit_report["newly_initialized_head_parameters"],
        }
        with open(meta_dir / "architecture_report.json", "w") as f:
            json.dump(arch_report, f, indent=2)

    return pl_model, audit_report

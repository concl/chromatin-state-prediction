#!/usr/bin/env python3
"""Inspect Genentech Enformer pretrained checkpoint architecture and weights."""

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from grelu.lightning import LightningModel

def main():
    print("=" * 70)
    print("Genentech Enformer Architecture & Checkpoint Inspection")
    print("=" * 70)

    ckpt_path = hf_hub_download(
        repo_id="Genentech/human-chromhmm-fullstack-model",
        filename="model.ckpt"
    )
    print(f"Checkpoint path: {ckpt_path}")

    # Load LightningModel
    print("\nLoading checkpoint with LightningModel.load_from_checkpoint...")
    model = LightningModel.load_from_checkpoint(ckpt_path, weights_only=False)
    model.eval()
    print("Loaded successfully!")

    print("\n--- Model Parameters (model_params) ---")
    print(json.dumps(model.model_params, indent=2, default=str))

    print("\n--- Training Parameters (train_params) ---")
    print(json.dumps(model.train_params, indent=2, default=str))

    print("\n--- Data Parameters (data_params) ---")
    print(json.dumps(model.data_params, indent=2, default=str))

    # Underlying sequence-to-function model
    seq_model = model.model
    print(f"\n--- Underlying sequence-to-function model: {type(seq_model)} ---")
    print(f"Embedding (backbone): {type(seq_model.embedding)}")
    print(f"Head: {type(seq_model.head)}")

    # Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_params = sum(p.numel() for p in seq_model.embedding.parameters())
    head_params = sum(p.numel() for p in seq_model.head.parameters())

    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Backbone parameters: {backbone_params:,} ({backbone_params/total_params*100:.2f}%)")
    print(f"Head parameters: {head_params:,} ({head_params/total_params*100:.2f}%)")

    # Head structure and weights
    print("\n--- Head details ---")
    print(seq_model.head)
    for name, param in seq_model.head.named_parameters():
        print(f"  head.{name}: shape={list(param.shape)}, dtype={param.dtype}")

    # Test dummy forward pass
    print("\n--- Testing forward pass input and output shapes ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)

    # Test 1: One-hot input [B, 4, 196608]
    dummy_onehot = torch.zeros((1, 4, 196608), dtype=torch.float32, device=device)
    dummy_onehot[:, 0, :] = 1.0 # all A

    with torch.no_grad():
        try:
            out = model(dummy_onehot)
            print(f"Forward with one-hot [1, 4, 196608] succeeded! Output shape: {out.shape}")
        except Exception as e:
            print(f"Forward with one-hot [1, 4, 196608] failed: {e}")

    # Test 2: seq_model forward directly
    with torch.no_grad():
        try:
            emb = seq_model.embedding(dummy_onehot)
            print(f"Embedding output shape: {emb.shape}")
            head_out = seq_model.head(emb)
            print(f"Head output shape: {head_out.shape}")
        except Exception as e:
            print(f"Direct embedding/head failed: {e}")

    # Inspect crop_len
    if hasattr(seq_model.embedding, "crop_len"):
        print(f"seq_model.embedding.crop_len: {seq_model.embedding.crop_len}")

    print("\nInspection complete.")

if __name__ == "__main__":
    main()

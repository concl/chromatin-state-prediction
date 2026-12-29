# Genentech 1 -> 11 Transformer Expansion ("Inverse Transformer Theory" Ablation)

Self-contained ablation directory isolating the expansion of Genentech's pruned gReLU Enformer (`Genentech/human-chromhmm-fullstack-model`, 1 transformer layer, `71.4M` backbone) to **11 transformer layers** (`229.8M` backbone / `229.9M` total) on `IHECRE00000001`.

## Exact Architectural Findings & Changes

- **Transformer Tower Attribute**: `model.embedding.transformer_tower` (`grelu.model.trunks.enformer.EnformerTransformerTower`) containing `blocks` (`nn.ModuleList` of `EnformerTransformerBlock`).
- **Tensor Shapes**:
  - `conv_tower` emits `(B, 1536, 1536)` `(B, C, L)` from `(B, 4, 196608)`.
  - `EnformerTransformerTower.forward` rearranges `"b t l -> b l t"` to `(B, seq_len=1536, d_model=1536)`, runs `blocks[0..N-1]`, and rearranges back to `(B, 1536, 1536)`.
- **Block Wiring**: Standard Enformer dimensions (`d_model=1536`, `n_heads=8`, `key_len=64`, `dim_value=192`, relative positional encodings `num_rel_pos_features=192`, `to_out` zero-init, pre-norm LayerNorm + `Dropout(0.4)` residual MHA, and FFN `1536 -> 3072 -> 1536` with ReLU + residual).
- **Parameter Jump**:
  - `1T` baseline (`model.ckpt`): `71,442,944` backbone / `71,498,258` total (with 18-class `ConvHead`)
  - Single transformer block: `15,840,256` parameters (`+158,402,560` for 10 added blocks)
  - `11T` expanded: **`229,845,504`** backbone (`229.85M`) / **`229,900,818`** total (`229.90M`)
- **Initialization Options (`--init_strategy`)**:
  - `scratch` (default): Default PyTorch/Enformer block init (`to_out` zeroed, Kaiming uniform linear layers, LayerNorm `1/0`).
  - `clone_layer0`: Deep-copies pretrained `blocks[0]` into `blocks[1..10]` with symmetry-breaking Gaussian noise (`std=1e-3`) and identity-friendly output projection re-init.

## Usage

```bash
# Run unit tests (CPU-safe)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ~/.conda/envs/luke/bin/python genentech_11tx_ablation/test_genentech_11tx.py

# Submit full pipeline on A6000 / modern shared GPU
sbatch --constraint=A6000 genentech_11tx_ablation/run_genentech_11tx.slurm

# Or submit on Ernst Lab g5 (GTX 1080 Ti, highp 72h, activation checkpointing auto-enabled)
sbatch genentech_11tx_ablation/run_genentech_11tx_ernst.slurm

# Smoke test only
sbatch genentech_11tx_ablation/run_genentech_11tx.slurm --smoke-only

# Generate / refresh 4-way comparison table
python genentech_11tx_ablation/compare_transformer_theory.py --tag IHECRE00000001
```

# Genentech `1T` Iso-Parameter Control (`~229.9M` Active Params, `n_transformers=1`)

Controlled ablation separating **raw parameter count** from **transformer attention depth** inside Genentech's `gReLU` pipeline on `IHECRE00000001` (18-state, `1,735,552` held-out test bins).

## Architecture
- **Pretrained `1T` backbone (`model.ckpt`):** `71,442,944` params (`conv_tower` + `transformer_tower.blocks[0]` + `pointwise_conv`) preserved bit-for-bit at initialization.
- **Added non-attention capacity:** `10` strictly **pointwise** (zero self-attention, zero cross-position mixing) pre-LayerNorm residual FFN blocks inserted in the exact slot of pruned transformer blocks `1..10` (`d_model=1536, hidden_dim=5153, ReLU, dropout=0.4`, zero-initialized `dense2`).
  - Added params: **`158,397,770`** (vs. `158,402,560` for 10 transformer blocks → **-4,790 / -0.0021%**)
- **18-class `ConvHead`:** `55,314` params.
- **Total active params:** **`229,896,028`** (vs. `229,900,818` for `1T → 11T` scratch and `C3` → **99.9979% iso-parameter match**) with **`n_transformers = 1` strictly fixed**.

## Scientific Decomposition
- `1T Iso-Param (229.9M) − Genentech 1T (71.5M)` = **pure parameter count effect** (at fixed `1T` attention depth)
- `1T→11T Scratch (229.9M) − 1T Iso-Param (229.9M)` = **pure attention depth effect** (at fixed `229.9M` active params)
- `Full Pretrained 11T C3 (229.9M) − 1T→11T Scratch (229.9M)` = **transformer pretraining effect**

## Running Tests & Pipeline
```bash
# CPU unit tests
MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    ~/.conda/envs/luke/bin/python scripts/test_genentech_isoparam.py

# Submit full Slurm pipeline (14-check smoke test -> 3-epoch train -> eval -> 7-model report)
sbatch scripts/run_genentech_isoparam.slurm
```

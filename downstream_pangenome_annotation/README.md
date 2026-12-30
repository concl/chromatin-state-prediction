# Downstream Utility Demonstration: Zero-Shot 18-State ChromHMM Annotation of HPRC Pangenome Haplotypes with UCLA Custom Enformer (11T)

This self-contained experiment demonstrates direct, zero-shot **18-state ChromHMM annotation** of non-reference human pangenome DNA sequences using our full-strength **UCLA Custom Enformer (11 transformer layers, 251.28M total / 229.90M active params)**—with **no existing checkpoints or `/u/scratch` symlinks modified**.

## 1. Checkpoints Selected

| Cell Tag | Checkpoint (symlinked in `checkpoints/`) | Architecture | Test Overall Acc | Test Balanced Acc | Key Per-Class Strength |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`IHECRE00000001`** *(primary)* | `enformer_IHECRE00000001.pt` → `/u/scratch/a/aparikh/enformer/playground/checkpoints_IHECRE00000001/enformer_IHECRE00000001.pt` | `custom_enformer`, **11T**, 251.3M params | 44.98% | **48.32%** *(top 18-state model)* | `5_Tx` 77.8%, `1_TssA` 70.0%, `14_TssBiv` 67.4%, `9_EnhA1` 63.8% |
| **`IHECRE00000002`** *(cell-type comparison)* | `enformer_IHECRE00000002.pt` → `/u/scratch/a/aparikh/enformer/playground/checkpoints_IHECRE00000002/enformer_IHECRE00000002.pt` | `custom_enformer`, **11T**, 251.3M params | **54.71%** | 42.92% | `12_ZNF/Rpts` **86.9%**, `5_Tx` 74.5%, `18_Quies` 69.1% |

> **Note:** Both checkpoints were verified on disk via `load_enformer_checkpoint` to reconstruct `custom_enformer` with `num_transformer_layers=11` (`251,276,606` total parameters; `174,242,816` transformer parameters; `55,314` head parameters).

## 2. Pangenome Subset Prepared (`data/` → `/u/scratch/a/aparikh/enformer/pangenome_subset/`)

Rather than downloading multi-GB whole-genome assemblies, [`scripts/fetch_or_prepare_pangenome_subset.py`](scripts/fetch_or_prepare_pangenome_subset.py) downloads only the **2.1 MB tabix index** and HTTP byte-range compressed slices (**3.2 MB total VCF slices**) from the official **HPRC v1.1 Minigraph-Cactus** wave-decomposed phased pangenome VCF (`hprc-v1.1-mc-grch38.vcfbub.a100k.wave.vcf.gz`, 45 samples = CHM13 + 44 diverse diploid individuals). Total subset footprint on `/u/scratch`: **18 MB**.

### Diverse Linear Haplotypes (6 total, 4.39 Mb / 30,464 × 128-bp bins each)
- `hg38` (`REF`) — GRCh38 reference assembly
- `CHM13_hap1` (`T2T`) — T2T-CHM13v2.0 complete haploid genome (85 SVs ≥ 50 bp)
- `HG03453_hap1` (`AFR`) — Mende in Sierra Leone, MSL (108 SVs ≥ 50 bp)
- `HG00438_hap1` (`EAS`) — Southern Han Chinese, CHS (94 SVs ≥ 50 bp)
- `HG00735_hap1` (`AMR`) — Puerto Rican, PUR (97 SVs ≥ 50 bp)
- `HG03492_hap1` (`SAS`) — Punjabi in Lahore, PJL (97 SVs ≥ 50 bp)

### Target Held-Out `test` Loci (3 biologically rich SV hotspots)
| Locus Name | hg38 Coordinates (Core) | Padded Span (±40,960 bp) | Enformer Split Overlap | Top-Level (LV=0) HPRC Variants | Biological Context |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `chr19_znf_cluster` | `chr19:51,713,372–53,171,559` | 1,540,107 bp | **12 test**, 0 valid, 1 train edge | 19,928 | 19q13.41–q13.42 KRAB-ZNF gene cluster (`12_ZNF/Rpts`, `13_Het`) |
| `chr19_lilr_kir_adj` | `chr19:54,935,373–56,164,182` | 1,310,729 bp | **11 test**, **0 valid, 0 train** | 22,775 | 19q13.42 KIR/LILR-adjacent immune/epithelial regulatory hotspot |
| `chr22_22q11_sv` | `chr22:18,906,174–20,364,361` | 1,540,107 bp | **12 test**, **0 valid, 0 train** | 18,773 | 22q11.21 LCR-flanked DiGeorge/SV regulatory hotspot |

Across the 5 non-reference haplotypes, **481 real HPRC structural variants (≥ 50 bp)** are reconstructed directly as contiguous linear DNA (no N-padding), including a **+17,853 bp insertion** (`CHM13_hap1`, `chr22:20,338,621`), **+10,011 bp / +10,008 bp insertions** (`HG03492_hap1` / `HG00438_hap1`, `chr19:55,767,309`), a **+6,060 bp insertion** (`HG00735_hap1`, `chr22:19,223,375`), a **−4,120 bp deletion** (`HG03492_hap1`, `chr22:20,355,543`), and a **−2,782 bp deletion shared by all 5 non-reference haplotypes** (`chr19:53,185,921–53,188,704`, flagging an hg38-specific insertion/artifact). Exact base-pair and 128-bp-bin coordinate parity maps are saved in `data/coordinate_maps/`.

## 3. Execution & Runtime

- **Actual completed run (Slurm array `6756514_[0-11]` on `pi_ernst`, exact `fp32`, 16 CPU threads/task):**
  - 6 haplotypes × 2 cell types × 34 windows = **408 Enformer 196,608-bp windows**
  - Wall-clock per `(haplotype, cell_type)`: **2m54s – 6m10s** (`~156 s` fastest, `0.22 win/s`; all 12 tasks completed in parallel with `ExitCode 0:0`).
  - Downstream analysis & figure generation (`analyze_pangenome_chromatin_diffs.py`): **15 s**.
- **GPU end-to-end runner (`scripts/run_pangenome_demo.slurm`):** Targets `pi_ernst` / `pi_shared` (`L40S|A6000|A100|H100|H200|V100|GTX1080Ti`) with automatic `bf16` (Ampere+) / `fp32` (pre-Ampere) precision selection.

## 4. Headline Results

Across **151,421 aligned homologous 128-bp bins per cell type** (+ **1,798 novel inserted bins** absent from `hg38`):

| Metric | `IHECRE00000001` (48.3% BalAcc) | `IHECRE00000002` (42.9% BalAcc) |
| :--- | :---: | :---: |
| Overall aligned bins flipped vs. `hg38` | **13.97%** (21,153 / 151,421) | **12.30%** (18,617 / 151,421) |
| Variant-overlapping vs. non-variant bins | 15.41% vs. 13.69% | 13.58% vs. 12.04% |
| Within 5 kb of SV vs. >20 kb from SV (all bins) | 16.74% vs. 13.54% | 14.93% vs. 11.53% |
| **Strictly in-phase (`<10 bp` offset): Inside SV vs. distal non-var** | **24.14%** (`ΔP=0.0985`) vs. **11.63%** (`ΔP=0.0432`) (**2.1×**) | **34.48%** (`ΔP=0.0969`) vs. **8.56%** (`ΔP=0.0348`) (**4.0×**) |
| High-confidence flips (`max |ΔP| > 0.30`) | **452 bins** | **335 bins** |
| Cell-type-specific vs. shared flips (151,821 paired bins) | **17,702** `0001`-only · **15,152** `0002`-only | **3,538** shared (both cell types flipped) |

### Per-State Flip Rate (`IHECRE00000001`)
`1_TssA`: **6.69%** · `5_Tx`: **6.79%** · `16_ReprPC`: 11.56% · `13_Het`: 16.82% · `18_Quies`: 17.27% · `17_ReprPCWk`: 18.85% · `12_ZNF/Rpts`: 19.60% · `11_EnhWk`: 20.00% · **`9_EnhA1`: 36.24%** *(24.0%–45.9% across haplotypes)*

## 5. Top 3 Biological Findings ("Something Cool")

1. **Active Enhancers (`9_EnhA1`) Are 5.4× More Haplotype-Mutable Than Active Promoters (`1_TssA`):**
   Zero-shot inference on completely unseen `test` loci spontaneously recovers a hallmark principle of human regulatory evolution: core promoters (`1_TssA`, **6.7%** flipped) and actively transcribed gene bodies (`5_Tx`, **6.8%** flipped) are strongly buffered against population sequence divergence, whereas strong active enhancers (**`9_EnhA1`, 36.2% mean; 24.0% in AFR `HG03453_hap1` up to 45.9% in EAS `HG00438_hap1`**) absorb the largest share of chromatin-state divergence across diverse ancestries (`results/figures/fig4_state_flip_rates_and_transitions.png`).
2. **10 kb HPRC Insertion at `chr19:55,767,309` Drives Multi-Kilobase Enhancer/Domain Remodeling (`IHECRE00000002`):**
   Both `HG03492_hap1 [SAS]` (**+10,011 bp** insertion) and `HG00438_hap1 [EAS]` (**+10,008 bp** insertion) carry a large insertion inside an `10_EnhA2`/`7_EnhG1` cluster in `chr19_lilr_kir_adj`, flipping **47.6%** (`157` bins 2–30 kb away) and **44.4%** (`140` bins 2–30 kb away) of flanking bins, respectively—expanding `10_EnhA2` upstream and spawning de novo `11_EnhWk`/`5_Tx` blocks far beyond the reach of 1 kb local models (`results/figures/fig6_largest_core_sv_chr19_lilr_kir_adj_IHECRE00000002.png`). Meanwhile, `CHM13_hap1 [T2T]` drives the single strongest probability shift in the dataset (`chr19:55,824,664`, `18_Quies → 13_Het`, **`ΔP = +0.59`, `log-odds = +3.31`**).
3. **SV-Driven Promoter-Flank Silencing & Strict In-Phase Enrichment (2.1×–4.0×):**
   Controlling strictly for sub-bin phase alignment (`<10 bp` offset vs. `hg38` grid, removing indel frame-shift boundary noise) reveals that bins directly overlapping SVs flip **2.1×** more often in `IHECRE00000001` (`24.1%` vs. `11.6%`, `2.3×` higher `max|ΔP|`) and **4.0×** more often in `IHECRE00000002` (`34.5%` vs. `8.6%`, `2.8×` higher `max|ΔP|`). A striking example is `HG00438_hap1 [EAS]` at `chr19:55,068,944`, where a **−1.1 kb deletion / +175 bp insertion** collapses a `2_TssFlnk` promoter-flank domain (`P=0.512`) into `17_ReprPCWk` (`log-odds = +3.35`, `results/figures/fig1_locus_tracks_chr19_lilr_kir_adj.png`). Additionally, among **1,798 novel inserted bins** absent from `hg38`, Enformer assigns functional non-quiescent states to the majority—including **`37.9%` `5_Tx`/`6_TxWk` and `8.1%` `12_ZNF/Rpts`/`13_Het`** in `IHECRE00000001` and **`12.8%` `10_EnhA2`/`9_EnhA1`** in `IHECRE00000002` (`results/novel_insertion_states.csv`).

## 6. Key Outputs & Paths

- **Scripts:**
  - `scripts/fetch_or_prepare_pangenome_subset.py` — Minimal HPRC v1.1 HTTP-range slice fetcher, linear FASTA builder & exact coordinate parity mapper
  - `scripts/enformer_inference.py` — 11T Custom Enformer inference (IGV/UCSC BED9.GZ + float32 18-class softmax NPZ arrays)
  - `scripts/analyze_pangenome_chromatin_diffs.py` — Differential state-flip analysis, phase-shift control, SV distance remodeling, cell-type divergence & figures
  - `scripts/run_pangenome_demo.slurm` — End-to-end GPU Slurm runner (`pi_ernst` / `pi_shared`, auto `bf16`/`fp32`)
- **Predictions (`predictions/` → `/u/scratch/a/aparikh/enformer/downstream_pangenome_annotation/predictions/`):**
  - 12 IGV/UCSC-ready BED9 tracks with canonical Roadmap/IHEC RGB colors: `<hap_id>_<cell>.bed.gz` (`42–52 KB` each)
  - 12 full 18-class softmax probability archives: `<hap_id>_<cell>_probs.npz` (`2.1 MB` each)
- **Tables (`results/`):**
  - `summary_metrics.json`, `state_flip_summary.csv`, `state_transition_matrix.csv`, `top_haplotype_flips.csv`, `sv_domain_remodeling.csv`, `novel_insertion_states.csv`, `celltype_specific_flips.csv`, `inference_runtime_*.json`
- **Publication Figures (`results/figures/`):**
  - `fig1_locus_tracks_chr19_lilr_kir_adj.png` — `chr19:55.009–55.129 Mb` (`HG00438_hap1` `2_TssFlnk → 17_ReprPCWk`)
  - `fig2_locus_tracks_chr19_znf_cluster.png` — `chr19:52.617–52.737 Mb` (`HG00438_hap1` `18_Quies → 13_Het` + broad 6 kb remodeling plateau)
  - `fig3_locus_tracks_chr22_22q11_sv.png` — `chr22:19.269–19.389 Mb` (`HG00735_hap1` `6_TxWk → 18_Quies`)
  - `fig4_state_flip_rates_and_transitions.png` — Per-state flip rate (`9_EnhA1` 36.2% vs `1_TssA` 6.7%) + directional transition matrix
  - `fig5_sv_distance_and_celltype_divergence.png` — Distance-to-SV enrichment + `IHECRE00000001` vs `IHECRE00000002` divergence scatter
  - `fig6_largest_core_sv_chr19_lilr_kir_adj_IHECRE00000002.png` — Zoom on `+10,011 bp` insertion (`HG03492_hap1`/`HG00438_hap1`, `chr19:55,767,309`)

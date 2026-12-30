#!/usr/bin/env python3
"""Differential 18-state ChromHMM analysis comparing HPRC linear haplotypes vs. hg38.

Reads:
  - Coordinate parity maps & SV catalog from `data/`
  - Discrete BED9 + full 18-class softmax probability NPZ arrays from `predictions/`

Produces:
  - results/summary_metrics.json
  - results/state_flip_summary.csv
  - results/state_transition_matrix.csv
  - results/top_haplotype_flips.csv
  - results/sv_domain_remodeling.csv
  - results/novel_insertion_states.csv
  - results/celltype_specific_flips.csv (when >= 2 cells available)
  - results/figures/fig1..fig5_*.png (publication-ready Roadmap/IHEC-colored plots)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Canonical Roadmap / IHEC 18-state names & colors
STATE_NAMES = [
    "1_TssA", "2_TssFlnk", "3_TssFlnkU", "4_TssFlnkD",
    "5_Tx", "6_TxWk", "7_EnhG1", "8_EnhG2",
    "9_EnhA1", "10_EnhA2", "11_EnhWk", "12_ZNF/Rpts",
    "13_Het", "14_TssBiv", "15_EnhBiv", "16_ReprPC",
    "17_ReprPCWk", "18_Quies",
]
STATE_TO_IDX = {s: i for i, s in enumerate(STATE_NAMES)}

# Display hex colors matching Roadmap/IHEC 18-state standard
# (18_Quies rendered as soft off-white #EFEFEF so tracks remain crisply visible)
STATE_HEX: Dict[str, str] = {
    "1_TssA": "#FF0000",
    "2_TssFlnk": "#FF4500",
    "3_TssFlnkU": "#FF6347",
    "4_TssFlnkD": "#FF7F50",
    "5_Tx": "#008000",
    "6_TxWk": "#006400",
    "7_EnhG1": "#C2E105",
    "8_EnhG2": "#9ACD32",
    "9_EnhA1": "#FFC34D",
    "10_EnhA2": "#FFB020",
    "11_EnhWk": "#FFFF00",
    "12_ZNF/Rpts": "#66CDAA",
    "13_Het": "#8A91D0",
    "14_TssBiv": "#CD5C5C",
    "15_EnhBiv": "#BDB76B",
    "16_ReprPC": "#808080",
    "17_ReprPCWk": "#C0C0C0",
    "18_Quies": "#F0F0F0",
}

ACTIVE_REG = {0, 1, 2, 3, 6, 7, 8, 9}  # TssA/Flnk, EnhG1/2, EnhA1/2
ACTIVE_TX = {4, 5}                      # Tx, TxWk
BIVALENT = {13, 14}                     # TssBiv, EnhBiv
ZNF_HET = {11, 12}                      # ZNF/Rpts, Het
REPR_QUIES = {15, 16, 17}               # ReprPC, ReprPCWk, Quies
KEY_STATES = [
    "1_TssA", "5_Tx", "9_EnhA1", "11_EnhWk",
    "12_ZNF/Rpts", "13_Het", "16_ReprPC", "17_ReprPCWk", "18_Quies",
]


def state_group(idx: int) -> str:
    if idx in ACTIVE_REG:
        return "Active_Reg"
    if idx in ACTIVE_TX:
        return "Active_Tx"
    if idx in BIVALENT:
        return "Bivalent"
    if idx in ZNF_HET:
        return "ZNF_Het"
    return "Repr_Quies"


def transition_category(s_ref: int, s_hap: int) -> str:
    g0, g1 = state_group(s_ref), state_group(s_hap)
    if g0 == "Repr_Quies" and g1 == "Active_Reg":
        return "De_novo_activation"
    if g0 == "Active_Reg" and g1 == "Repr_Quies":
        return "Regulatory_silencing"
    if (g0 == "Repr_Quies" and g1 == "Active_Tx") or (g0 == "Active_Tx" and g1 == "Repr_Quies"):
        return "Tx_domain_switch"
    if g0 == "ZNF_Het" or g1 == "ZNF_Het":
        return "ZNF_Het_remodeling"
    if g0 == "Bivalent" or g1 == "Bivalent":
        return "Bivalent_switch"
    return "Other_flip"


def impact_weight(s_ref: int, s_hap: int) -> float:
    cat = transition_category(s_ref, s_hap)
    if cat in ("De_novo_activation", "Regulatory_silencing"):
        return 1.6
    if cat == "Tx_domain_switch":
        return 1.3
    if cat == "ZNF_Het_remodeling":
        return 1.25
    if cat == "Bivalent_switch":
        return 1.15
    return 1.0


def load_npz_for_hap(pred_dir: Path, hap_id: str, cell_tag: str) -> dict:
    p = pred_dir / f"{hap_id}_{cell_tag}_probs.npz"
    if not p.exists():
        raise FileNotFoundError(f"Missing prediction NPZ: {p}")
    return dict(np.load(p, allow_pickle=True))


def align_hap_to_hg38(
    hap_npz: dict,
    ref_npz: dict,
    coord_map: pd.DataFrame,
    locus_name: str,
    hap_id: str,
    cell_tag: str,
    superpop: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Align one haplotype's predictions at one locus back to hg38 128-bp bins.

    Returns:
        aligned_df: homologous bins aligned to hg38 bins with probabilities & delta-P.
        novel_df:   novel inserted sequence bins (>= 128 bp net insertion).
    """
    h_probs = hap_npz[f"{locus_name}__probs"]
    h_preds = hap_npz[f"{locus_name}__preds"]
    r_probs = ref_npz[f"{locus_name}__probs"]
    r_preds = ref_npz[f"{locus_name}__preds"]

    n_h = len(h_preds)
    n_r = len(r_preds)
    cm = coord_map.iloc[:n_h].copy().reset_index(drop=True)

    cm["pred_hap"] = h_preds.astype(np.int32)
    cm["prob_hap_max"] = h_probs.max(axis=-1)

    novel_mask = cm["is_novel_ins"].astype(bool) | (cm["matched_hg38_bin"] < 0) | (cm["matched_hg38_bin"] >= n_r)
    novel_df = cm[novel_mask].copy()
    if not novel_df.empty:
        novel_df["cell_tag"] = cell_tag
        novel_df["superpop"] = superpop
        novel_df["pred_hap_name"] = [STATE_NAMES[i] for i in novel_df["pred_hap"]]

    hom = cm[~novel_mask].copy().reset_index(drop=True)
    h_idx = hom["hap_bin_idx"].to_numpy(dtype=np.int64)
    r_idx = hom["matched_hg38_bin"].to_numpy(dtype=np.int64)

    hp = h_probs[h_idx]
    rp = r_probs[r_idx]
    ps_hap = h_preds[h_idx].astype(np.int32)
    ps_ref = r_preds[r_idx].astype(np.int32)

    p_hap_new = hp[np.arange(len(hp)), ps_hap]
    p_ref_new = rp[np.arange(len(rp)), ps_hap]
    p_ref_old = rp[np.arange(len(rp)), ps_ref]
    p_hap_old = hp[np.arange(len(hp)), ps_ref]

    diff = hp - rp
    l1_dist = np.abs(diff).sum(axis=-1)
    max_abs_dp = np.abs(diff).max(axis=-1)
    dp_gain = p_hap_new - p_ref_new
    dp_loss = p_ref_old - p_hap_old
    dp_mean_flip = 0.5 * (dp_gain + dp_loss)

    # Exact log-odds shift of the gained state (clip probs for numerical stability)
    eps = 1e-4
    ph_c = np.clip(p_hap_new, eps, 1 - eps)
    pr_c = np.clip(p_ref_new, eps, 1 - eps)
    log_odds_gain = np.log(ph_c / (1 - ph_c)) - np.log(pr_c / (1 - pr_c))

    hom["cell_tag"] = cell_tag
    hom["superpop"] = superpop
    hom["pred_ref"] = ps_ref
    hom["pred_hap"] = ps_hap
    hom["pred_ref_name"] = [STATE_NAMES[i] for i in ps_ref]
    hom["pred_hap_name"] = [STATE_NAMES[i] for i in ps_hap]
    hom["flipped"] = ps_ref != ps_hap
    hom["p_hap_new"] = p_hap_new
    hom["p_ref_new"] = p_ref_new
    hom["p_ref_old"] = p_ref_old
    hom["p_hap_old"] = p_hap_old
    hom["dp_gain"] = dp_gain
    hom["dp_loss"] = dp_loss
    hom["dp_shift"] = dp_mean_flip
    hom["max_abs_dp"] = max_abs_dp
    hom["l1_prob_dist"] = l1_dist
    hom["log_odds_gain"] = log_odds_gain
    hom["transition_cat"] = [transition_category(r, h) if r != h else "Same" for r, h in zip(ps_ref, ps_hap)]

    return hom, novel_df


def cluster_top_flips(flipped_df: pd.DataFrame, max_gap_bp: int = 2000, top_n: int = 25) -> pd.DataFrame:
    """Rank distinct flipped events (collapsing adjacent bins within max_gap_bp)."""
    if flipped_df.empty:
        return pd.DataFrame()
    df = flipped_df.copy()
    df["impact_score"] = [
        float(row_dp) * impact_weight(int(sr), int(sh)) * (1.0 + 0.15 * float(lo > 1.5))
        for row_dp, sr, sh, lo in zip(df["dp_shift"], df["pred_ref"], df["pred_hap"], df["log_odds_gain"])
    ]
    # Keep high-confidence transitions first (delta-P >= 0.25 or strong domain switch)
    df = df.sort_values("impact_score", ascending=False)

    kept_rows = []
    used_intervals: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)

    for _, row in df.iterrows():
        key = (row["cell_tag"], row["locus"])
        rm = int(row["ref_mid"])
        # Allow same locus across different haplotypes only if separated or different flip
        if any(s - max_gap_bp <= rm <= e + max_gap_bp for s, e in used_intervals[key]):
            continue
        # Measure contiguous flipped block around this bin in the same (cell, hap, locus)
        kept_rows.append(
            {
                "rank": len(kept_rows) + 1,
                "cell_tag": row["cell_tag"],
                "hap_id": row["hap_id"],
                "superpop": row["superpop"],
                "locus": row["locus"],
                "chrom": row["chrom"],
                "ref_start": int(row["ref_start"]),
                "ref_end": int(row["ref_end"]),
                "hap_start": int(row["hap_start"]),
                "hap_end": int(row["hap_end"]),
                "hg38_state": row["pred_ref_name"],
                "hap_state": row["pred_hap_name"],
                "transition_cat": row["transition_cat"],
                "p_ref_old": round(float(row["p_ref_old"]), 4),
                "p_hap_new": round(float(row["p_hap_new"]), 4),
                "p_ref_new": round(float(row["p_ref_new"]), 4),
                "dp_gain": round(float(row["dp_gain"]), 4),
                "dp_loss": round(float(row["dp_loss"]), 4),
                "dp_shift": round(float(row["dp_shift"]), 4),
                "log_odds_gain": round(float(row["log_odds_gain"]), 3),
                "has_local_variant": bool(row["has_variant"]),
                "overlaps_sv": bool(row["overlaps_sv"]),
                "dist_to_sv_bp": int(row["dist_to_sv_bp"]),
                "nearest_sv_size_bp": int(row["nearest_sv_size_bp"]),
                "impact_score": round(float(row["impact_score"]), 4),
            }
        )
        used_intervals[key].append((int(row["ref_start"]), int(row["ref_end"])))
        if len(kept_rows) >= top_n:
            break

    return pd.DataFrame(kept_rows)


def compute_sv_remodeling(aligned_all: pd.DataFrame, sv_df: pd.DataFrame) -> pd.DataFrame:
    """Measure chromatin remodeling across distance bands around every SV (>= 50 bp)."""
    if sv_df.empty or aligned_all.empty:
        return pd.DataFrame()
    records = []
    grouped = {k: g for k, g in aligned_all.groupby(["cell_tag", "hap_id", "locus"])}
    cell_tags = sorted(aligned_all["cell_tag"].unique())

    for _, sv in sv_df.sort_values("size_bp", ascending=False).head(80).iterrows():
        for ct in cell_tags:
            key = (ct, sv["hap_id"], sv["locus"])
            if key not in grouped:
                continue
            g = grouped[key]
            mids = g["ref_mid"].to_numpy()
            s0, s1 = int(sv["ref_start"]), int(sv["ref_end"])
            dists = np.where((mids >= s0) & (mids <= s1), 0, np.minimum(np.abs(mids - s0), np.abs(mids - s1)))

            def band_stats(lo: int, hi: int) -> Tuple[float, float, int]:
                m = (dists >= lo) & (dists < hi)
                n = int(m.sum())
                if n == 0:
                    return np.nan, np.nan, 0
                return float(g.loc[m, "flipped"].mean()), float(g.loc[m, "max_abs_dp"].mean()), n

            f_0_2, dp_0_2, n_0_2 = band_stats(0, 2000)
            f_2_10, dp_2_10, n_2_10 = band_stats(2000, 10000)
            f_10_30, dp_10_30, n_10_30 = band_stats(10000, 30000)
            f_30_50, dp_30_50, n_30_50 = band_stats(30000, 50000)

            far_mask = (dists >= 2000) & (dists < 30000)
            max_far_dp = float(g.loc[far_mask, "max_abs_dp"].max()) if far_mask.any() else np.nan
            n_far_flips = int(g.loc[far_mask, "flipped"].sum()) if far_mask.any() else 0

            records.append(
                {
                    "cell_tag": ct,
                    "hap_id": sv["hap_id"],
                    "locus": sv["locus"],
                    "chrom": sv["chrom"],
                    "sv_type": sv["sv_type"],
                    "ref_start": s0,
                    "ref_end": s1,
                    "ref_len": int(sv["ref_len"]),
                    "alt_len": int(sv["alt_len"]),
                    "delta_len": int(sv["delta_len"]),
                    "size_bp": int(sv["size_bp"]),
                    "flip_rate_0_2kb": round(f_0_2, 4) if np.isfinite(f_0_2) else None,
                    "flip_rate_2_10kb": round(f_2_10, 4) if np.isfinite(f_2_10) else None,
                    "flip_rate_10_30kb": round(f_10_30, 4) if np.isfinite(f_10_30) else None,
                    "flip_rate_30_50kb": round(f_30_50, 4) if np.isfinite(f_30_50) else None,
                    "mean_dp_0_2kb": round(dp_0_2, 4) if np.isfinite(dp_0_2) else None,
                    "mean_dp_2_10kb": round(dp_2_10, 4) if np.isfinite(dp_2_10) else None,
                    "mean_dp_10_30kb": round(dp_10_30, 4) if np.isfinite(dp_10_30) else None,
                    "max_dp_2_30kb": round(max_far_dp, 4) if np.isfinite(max_far_dp) else None,
                    "n_flips_2_30kb": n_far_flips,
                }
            )
    out = pd.DataFrame(records)
    if not out.empty:
        out = out.sort_values(["n_flips_2_30kb", "size_bp"], ascending=[False, False])
    return out


def compute_celltype_divergence(aligned_all: pd.DataFrame, cell1: str, cell2: str) -> pd.DataFrame:
    """Compare identical (hap_id, locus, matched_hg38_bin) flips across two cell types."""
    a1 = aligned_all[aligned_all["cell_tag"] == cell1].copy()
    a2 = aligned_all[aligned_all["cell_tag"] == cell2].copy()
    if a1.empty or a2.empty:
        return pd.DataFrame()
    keys = ["hap_id", "superpop", "locus", "chrom", "matched_hg38_bin"]
    cols1 = keys + ["ref_start", "ref_end", "pred_ref_name", "pred_hap_name", "flipped", "dp_shift", "max_abs_dp", "dist_to_sv_bp"]
    cols2 = keys + ["pred_ref_name", "pred_hap_name", "flipped", "dp_shift", "max_abs_dp"]
    m = a1[cols1].merge(a2[cols2], on=keys, suffixes=(f"_{cell1}", f"_{cell2}"))
    m["specificity_gap"] = (m[f"max_abs_dp_{cell1}"] - m[f"max_abs_dp_{cell2}"]).abs()
    m["one_cell_flipped"] = m[f"flipped_{cell1}"] ^ m[f"flipped_{cell2}"]
    m["both_flipped"] = m[f"flipped_{cell1}"] & m[f"flipped_{cell2}"]
    return m


# ---------------------------------------------------------------------------
# Plotting Functions
# ---------------------------------------------------------------------------


def _draw_track_rects(
    ax: plt.Axes,
    starts: np.ndarray,
    ends: np.ndarray,
    state_indices: np.ndarray,
    y0: float,
    height: float,
) -> None:
    """Merge consecutive identical states and draw fast crisp rectangles."""
    if len(starts) == 0:
        return
    cur_s = starts[0]
    cur_e = ends[0]
    cur_st = int(state_indices[0])
    for i in range(1, len(starts)):
        st = int(state_indices[i])
        if st == cur_st and starts[i] <= cur_e + 256:
            cur_e = ends[i]
        else:
            color = STATE_HEX[STATE_NAMES[cur_st]]
            ax.add_patch(
                mpatches.Rectangle(
                    (cur_s, y0), max(cur_e - cur_s, 128), height,
                    facecolor=color, edgecolor="none", linewidth=0,
                )
            )
            cur_s, cur_e, cur_st = starts[i], ends[i], st
    color = STATE_HEX[STATE_NAMES[cur_st]]
    ax.add_patch(
        mpatches.Rectangle(
            (cur_s, y0), max(cur_e - cur_s, 128), height,
            facecolor=color, edgecolor="none", linewidth=0,
        )
    )


def plot_locus_tracks(
    out_path: Path,
    title: str,
    subtitle: str,
    locus_name: str,
    chrom: str,
    view_start: int,
    view_end: int,
    cell_tag: str,
    hap_meta: List[dict],
    ref_npz: dict,
    aligned_by_hap: Dict[str, pd.DataFrame],
    sv_df: pd.DataFrame,
    highlight_hap: Optional[str] = None,
    highlight_pos: Optional[int] = None,
) -> None:
    """Genome-browser-style stacked 18-state ChromHMM track plot."""
    n_haps = len(hap_meta)
    fig, (ax_sv, ax_trk, ax_dp) = plt.subplots(
        3, 1, figsize=(14, 7.2), sharex=True,
        gridspec_kw={"height_ratios": [0.9, 0.72 * n_haps, 1.35], "hspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    # 1. Top panel: SV markers (size >= 50 bp) in view
    sv_sub = sv_df[
        (sv_df["locus"] == locus_name)
        & (sv_df["ref_end"] >= view_start)
        & (sv_df["ref_start"] <= view_end)
    ]
    labeled_clusters: List[Tuple[float, str]] = []
    for _, sv in sv_sub.sort_values("size_bp", ascending=False).iterrows():
        xm = 0.5 * (sv["ref_start"] + sv["ref_end"])
        delta = int(sv["delta_len"])
        col = "#D62728" if delta < 0 else "#1F77B4" if delta > 0 else "#9467BD"
        sz = max(30, min(260, np.sqrt(abs(sv["size_bp"])) * 6))
        yval = min(4.0, np.log10(max(sv["size_bp"], 50)))
        ax_sv.plot([xm, xm], [1.5, yval], color=col, alpha=0.65, lw=1.2)
        marker = "v" if delta < 0 else "^" if delta > 0 else "D"
        ax_sv.scatter([xm], [yval], s=sz * 0.35, color=col, marker=marker, zorder=4, alpha=0.85)
        if sv["size_bp"] >= 500:
            # Skip duplicate text labels right on top of each other within 6 kb
            min_sep = (view_end - view_start) * 0.065
            if any(abs(xm - px) < min_sep for px, _ in labeled_clusters):
                continue
            sign = "+" if delta > 0 else ""
            lbl = f"{sign}{delta/1000:.1f}kb" if abs(delta) >= 500 else f"{sv['size_bp']}bp"
            ax_sv.text(xm, yval + 0.14, f"{sv['hap_id'].split('_')[0]} ({lbl})",
                       fontsize=6.8, ha="center", va="bottom", color=col, rotation=12)
            labeled_clusters.append((xm, lbl))
    ax_sv.set_ylim(1.4, 4.9)
    ax_sv.set_yticks([2, 3, 4])
    ax_sv.set_yticklabels(["100bp", "1kb", "10kb"], fontsize=8)
    ax_sv.set_ylabel("SV size", fontsize=9)
    ax_sv.spines["top"].set_visible(False)
    ax_sv.spines["right"].set_visible(False)
    ax_sv.grid(axis="y", ls=":", alpha=0.4)

    # 2. Middle panel: stacked 18-state ChromHMM tracks
    r_starts = ref_npz[f"{locus_name}__starts"]
    r_ends = ref_npz[f"{locus_name}__ends"]
    r_preds = ref_npz[f"{locus_name}__preds"]
    # Convert local locus offsets to hg38 absolute coords
    # Note: ref_npz starts are relative to padded_start; recover from aligned_df
    first_df = next(iter(aligned_by_hap.values()))
    offset = int((first_df["ref_start"] - first_df["hap_start"]).median())
    # Safer: extract directly using matched hg38 bin indices from aligned_df
    # We'll plot hg38 from aligned_df of first hap (or exact ref array mapped with padded_start)
    ref_offset = int(np.median(first_df["ref_mid"].to_numpy() - (first_df["matched_hg38_bin"].to_numpy() * 128 + 40960 + 64)))
    rs_abs = r_starts + ref_offset
    re_abs = r_ends + ref_offset
    rmask = (re_abs >= view_start) & (rs_abs <= view_end)

    y_labels = []
    y_ticks = []
    row_h = 0.78
    for idx, h in enumerate(hap_meta):
        hid = h["hap_id"]
        y_top = (n_haps - 1 - idx)
        if h["is_reference"]:
            _draw_track_rects(ax_trk, rs_abs[rmask], re_abs[rmask], r_preds[rmask], y_top, row_h)
            lbl = "hg38 (REF)"
        else:
            hdf = aligned_by_hap.get(hid)
            if hdf is not None:
                m = (hdf["ref_end"] >= view_start) & (hdf["ref_start"] <= view_end)
                sub = hdf[m].sort_values("ref_start")
                _draw_track_rects(
                    ax_trk,
                    sub["ref_start"].to_numpy(),
                    sub["ref_end"].to_numpy(),
                    sub["pred_hap"].to_numpy(),
                    y_top,
                    row_h,
                )
            lbl = f"{hid} [{h['superpop']}]"
        # Thin border around track strip
        ax_trk.add_patch(
            mpatches.Rectangle(
                (view_start, y_top), view_end - view_start, row_h,
                facecolor="none", edgecolor="#555555" if hid != highlight_hap else "#000000",
                linewidth=0.6 if hid != highlight_hap else 1.5,
            )
        )
        y_ticks.append(y_top + row_h / 2)
        y_labels.append(lbl)

    ax_trk.set_ylim(-0.15, n_haps)
    ax_trk.set_yticks(y_ticks)
    ax_trk.set_yticklabels(y_labels, fontsize=8.5, fontweight="medium")
    ax_trk.spines["top"].set_visible(False)
    ax_trk.spines["right"].set_visible(False)

    # Highlight target flip coordinate across all 3 panels
    if highlight_pos is not None:
        pad = max(1000, int((view_end - view_start) * 0.012))
        for ax in (ax_sv, ax_trk, ax_dp):
            ax.axvspan(highlight_pos - pad, highlight_pos + pad, color="#FFD700", alpha=0.18, zorder=0)
            ax.axvline(highlight_pos, color="#B22222", ls="--", lw=1.0, alpha=0.85, zorder=5)

    # 3. Bottom panel: max |delta P| probability shift relative to hg38
    cmap = plt.get_cmap("tab10")
    c_idx = 0
    for h in hap_meta:
        hid = h["hap_id"]
        if h["is_reference"]:
            continue
        hdf = aligned_by_hap.get(hid)
        if hdf is None:
            continue
        m = (hdf["ref_end"] >= view_start) & (hdf["ref_start"] <= view_end)
        sub = hdf[m].sort_values("ref_mid")
        if sub.empty:
            continue
        lw = 1.9 if hid == highlight_hap else 1.0
        alpha = 0.95 if hid == highlight_hap else 0.55
        ax_dp.plot(
            sub["ref_mid"].to_numpy(),
            sub["max_abs_dp"].to_numpy(),
            label=f"{hid} [{h['superpop']}]",
            color=cmap(c_idx % 10),
            lw=lw,
            alpha=alpha,
        )
        c_idx += 1

    ax_dp.set_ylim(0, 1.02)
    ax_dp.set_ylabel("max |ΔP|\nvs. hg38", fontsize=9)
    ax_dp.set_xlabel(f"{chrom} position (hg38, Mb)", fontsize=10)
    ax_dp.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1e6:.3f}"))
    ax_dp.legend(loc="upper right", ncol=5, fontsize=7.5, frameon=True, framealpha=0.9)
    ax_dp.spines["top"].set_visible(False)
    ax_dp.spines["right"].set_visible(False)
    ax_dp.grid(axis="y", ls=":", alpha=0.4)

    ax_sv.set_xlim(view_start, view_end)

    # Shared compact 18-state legend at bottom
    present_states = set(int(x) for x in r_preds[rmask])
    for hdf in aligned_by_hap.values():
        m = (hdf["ref_end"] >= view_start) & (hdf["ref_start"] <= view_end)
        present_states.update(int(x) for x in hdf.loc[m, "pred_hap"].unique())
    legend_handles = [
        mpatches.Patch(facecolor=STATE_HEX[STATE_NAMES[i]], edgecolor="#777777", lw=0.4, label=STATE_NAMES[i])
        for i in sorted(present_states)
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=min(9, max(1, len(legend_handles))),
        fontsize=7.3,
        frameon=False,
    )
    fig.suptitle(f"{title}\n{subtitle}", fontsize=11.5, fontweight="bold", y=0.99)
    plt.subplots_adjust(left=0.14, right=0.97, top=0.90, bottom=0.14)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_flip_rates_and_transitions(
    out_path: Path,
    aligned_primary: pd.DataFrame,
    cell_tag: str,
) -> None:
    """Two-panel summary: per-state flip rate bars + directional transition heatmap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.2]})
    fig.patch.set_facecolor("white")

    # Panel A: Per-state flip fraction across haplotypes (for key states)
    hap_ids = sorted(aligned_primary["hap_id"].unique())
    states_show = [s for s in KEY_STATES if (aligned_primary["pred_ref_name"] == s).sum() >= 20]
    x = np.arange(len(states_show))
    w = 0.78 / max(1, len(hap_ids))
    cmap = plt.get_cmap("tab10")

    for hi, hid in enumerate(hap_ids):
        sub_h = aligned_primary[aligned_primary["hap_id"] == hid]
        rates = []
        for s in states_show:
            ms = sub_h["pred_ref_name"] == s
            rates.append(100.0 * float(sub_h.loc[ms, "flipped"].mean()) if ms.any() else 0.0)
        sp = sub_h["superpop"].iloc[0]
        ax1.bar(x + (hi - (len(hap_ids) - 1) / 2) * w, rates, width=w,
                label=f"{hid} [{sp}]", color=cmap(hi % 10), edgecolor="white", lw=0.3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(states_show, rotation=35, ha="right", fontsize=8.5)
    ax1.set_ylabel("Aligned 128-bp bins flipped vs. hg38 (%)", fontsize=10)
    ax1.set_ylim(0, max(52.0, ax1.get_ylim()[1] * 1.25))
    ax1.set_title(f"A. State Flip Rate by hg38 Chromatin State ({cell_tag})", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=7.2, frameon=True, loc="upper right", ncol=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls=":", alpha=0.4)

    # Panel B: Directional state-transition count matrix (off-diagonal, top active/repr states)
    flips = aligned_primary[aligned_primary["flipped"]]
    top_counts = pd.crosstab(flips["pred_ref_name"], flips["pred_hap_name"])
    order = [s for s in STATE_NAMES if s in top_counts.index or s in top_counts.columns]
    mat = top_counts.reindex(index=order, columns=order, fill_value=0).to_numpy(dtype=float)
    mat_log = np.log10(mat + 1.0)
    im = ax2.imshow(mat_log, cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(range(len(order)))
    ax2.set_xticklabels([s.split("_", 1)[1] if "_" in s else s for s in order], rotation=45, ha="right", fontsize=7.5)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([s.split("_", 1)[1] if "_" in s else s for s in order], fontsize=7.5)
    ax2.set_xlabel("Predicted HPRC haplotype state", fontsize=10)
    ax2.set_ylabel("Predicted hg38 reference state", fontsize=10)
    ax2.set_title(f"B. Directional State Transitions (hg38 → HPRC, log10 counts)", fontsize=10.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("log10(bin count + 1)", fontsize=8.5)

    # Annotate top cells > 500
    max_val = mat.max() if mat.size else 0
    thresh = max(50, max_val * 0.25)
    for i in range(len(order)):
        for j in range(len(order)):
            v = int(mat[i, j])
            if v >= thresh:
                ax2.text(j, i, f"{v}", ha="center", va="center", fontsize=6.0,
                         color="white" if mat_log[i, j] > mat_log.max() * 0.6 else "#222222")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_sv_distance_and_celltype(
    out_path: Path,
    aligned_all: pd.DataFrame,
    cell1: str,
    cell2: Optional[str],
    ct_df: Optional[pd.DataFrame],
) -> None:
    """Two-panel mechanistic figure: SV-distance enrichment + cell-type divergence."""
    ncols = 2 if (cell2 is not None and ct_df is not None and not ct_df.empty) else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.8 * ncols + 0.5, 5.2))
    if ncols == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    # Panel A: Flip rate & mean max |delta-P| vs distance to nearest SV (>= 50 bp)
    ax = axes[0]
    bins = [
        ("Inside SV\n(0 bp)", lambda d: d == 0),
        ("1 bp–1 kb", lambda d: (d > 0) & (d <= 1000)),
        ("1–5 kb", lambda d: (d > 1000) & (d <= 5000)),
        ("5–20 kb", lambda d: (d > 5000) & (d <= 20000)),
        ("20–50 kb", lambda d: (d > 20000) & (d <= 50000)),
        (">50 kb", lambda d: d > 50000),
    ]
    a1 = aligned_all[(aligned_all["cell_tag"] == cell1) & (aligned_all["dist_to_sv_bp"] >= 0)]
    labels, flip_pcts, mean_dps, counts = [], [], [], []
    for lbl, fn in bins:
        m = fn(a1["dist_to_sv_bp"].to_numpy())
        labels.append(lbl)
        counts.append(int(m.sum()))
        flip_pcts.append(100.0 * float(a1.loc[m, "flipped"].mean()) if m.any() else 0.0)
        mean_dps.append(float(a1.loc[m, "max_abs_dp"].mean()) if m.any() else 0.0)

    x = np.arange(len(labels))
    bars = ax.bar(x, flip_pcts, color="#2C7BB6", edgecolor="white", width=0.62, label="Flip rate (%)")
    for b, n, fp in zip(bars, counts, flip_pcts):
        ax.text(b.get_x() + b.get_width() / 2, fp + 0.5, f"{fp:.1f}%\n(n={n:,})",
                ha="center", va="bottom", fontsize=6.8, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Aligned 128-bp bins flipped (%)", fontsize=9.5, color="#1B4F72")
    ax.set_ylim(0, max(flip_pcts) * 1.28 + 1)
    ax.set_title(f"A. Distance-to-SV Chromatin Remodeling ({cell1})", fontsize=10.5, fontweight="bold")
    ax.spines["top"].set_visible(False)

    ax_r = ax.twinx()
    ax_r.plot(x, mean_dps, color="#D62728", marker="o", lw=2.0, label="Mean max |ΔP|")
    ax_r.set_ylabel("Mean max |ΔP| vs. hg38", fontsize=9.5, color="#D62728")
    ax_r.set_ylim(0, max(mean_dps) * 1.35 + 0.02)
    ax_r.spines["top"].set_visible(False)

    # Panel B: Cell-type-specific vs shared haplotype delta-P scatter
    if ncols == 2 and ct_df is not None:
        ax2 = axes[1]
        # Downsample very quiet bins for crisp plotting while keeping all strong flips
        xcol = f"max_abs_dp_{cell1}"
        ycol = f"max_abs_dp_{cell2}"
        quiet = (ct_df[xcol] < 0.15) & (ct_df[ycol] < 0.15)
        strong = ~quiet
        rng = np.random.default_rng(42)
        q_sub = ct_df[quiet].sample(n=min(4000, int(quiet.sum())), random_state=42) if quiet.any() else ct_df.iloc[:0]
        s_sub = ct_df[strong]

        ax2.scatter(q_sub[xcol], q_sub[ycol], s=5, color="#BBBBBB", alpha=0.35, label="Low shift (<0.15)", rasterized=True)
        both = s_sub[s_sub["both_flipped"]]
        c1_only = s_sub[s_sub[f"flipped_{cell1}"] & ~s_sub[f"flipped_{cell2}"]]
        c2_only = s_sub[s_sub[f"flipped_{cell2}"] & ~s_sub[f"flipped_{cell1}"]]
        neither = s_sub[~s_sub[f"flipped_{cell1}"] & ~s_sub[f"flipped_{cell2}"]]

        if not neither.empty:
            ax2.scatter(neither[xcol], neither[ycol], s=7, color="#8DA0CB", alpha=0.3, label="Sub-threshold ΔP", rasterized=True)
        if not c1_only.empty:
            ax2.scatter(c1_only[xcol], c1_only[ycol], s=10, color="#E41A1C", alpha=0.55, label=f"{cell1}-only flip ({len(c1_only):,})", rasterized=True)
        if not c2_only.empty:
            ax2.scatter(c2_only[xcol], c2_only[ycol], s=10, color="#377EB8", alpha=0.55, label=f"{cell2}-only flip ({len(c2_only):,})", rasterized=True)
        if not both.empty:
            ax2.scatter(both[xcol], both[ycol], s=12, color="#4DAF4A", alpha=0.65, label=f"Shared flip ({len(both):,})", rasterized=True)

        ax2.plot([0, 1], [0, 1], ls="--", color="#555555", lw=0.9)
        ax2.set_xlim(0, 1.02)
        ax2.set_ylim(0, 1.02)
        ax2.set_xlabel(f"max |ΔP| in {cell1} (balanced acc 48.3%)", fontsize=9.5)
        ax2.set_ylabel(f"max |ΔP| in {cell2} (balanced acc 42.9%)", fontsize=9.5)
        ax2.set_title("B. Cell-Type-Specific vs. Shared Haplotype Shifts", fontsize=10.5, fontweight="bold")
        ax2.legend(fontsize=7.3, frameon=True, loc="upper left")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze differential 18-state ChromHMM predictions across HPRC haplotypes.")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--pred_dir", type=Path, required=True)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--cells", nargs="+", default=["IHECRE00000001", "IHECRE00000002"])
    args = parser.parse_args()

    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    hap_meta = json.loads((args.data_dir / "metadata" / "haplotypes.json").read_text())
    loci_meta = json.loads((args.data_dir / "metadata" / "loci.json").read_text())
    sv_path = args.data_dir / "metadata" / "sv_catalog.csv"
    sv_df = pd.read_csv(sv_path) if sv_path.exists() and sv_path.stat().st_size > 10 else pd.DataFrame()

    nonref_haps = [h for h in hap_meta if not h["is_reference"]]
    all_aligned_parts: List[pd.DataFrame] = []
    all_novel_parts: List[pd.DataFrame] = []
    npz_cache: Dict[Tuple[str, str], dict] = {}
    aligned_lookup: Dict[Tuple[str, str, str], pd.DataFrame] = {}

    for cell_tag in args.cells:
        print(f"\nLoading predictions for {cell_tag} ...")
        ref_npz = load_npz_for_hap(args.pred_dir, "hg38", cell_tag)
        npz_cache[("hg38", cell_tag)] = ref_npz
        for h in nonref_haps:
            hid = h["hap_id"]
            h_npz = load_npz_for_hap(args.pred_dir, hid, cell_tag)
            npz_cache[(hid, cell_tag)] = h_npz
            for lm in loci_meta:
                lname = lm["name"]
                cmap_path = args.data_dir / "coordinate_maps" / f"{hid}__{lname}.tsv.gz"
                cmap_df = pd.read_csv(cmap_path, sep="\t")
                hom, nov = align_hap_to_hg38(
                    h_npz, ref_npz, cmap_df, lname, hid, cell_tag, h["superpop"]
                )
                all_aligned_parts.append(hom)
                aligned_lookup[(cell_tag, hid, lname)] = hom
                if not nov.empty:
                    all_novel_parts.append(nov)

    aligned_all = pd.concat(all_aligned_parts, ignore_index=True)
    novel_all = pd.concat(all_novel_parts, ignore_index=True) if all_novel_parts else pd.DataFrame()

    # 1. Per-(cell, hap, state) flip summary
    state_rows = []
    for (ct, hid, sp), g in aligned_all.groupby(["cell_tag", "hap_id", "superpop"]):
        overall_flip = float(g["flipped"].mean())
        for sname in STATE_NAMES:
            ms = g["pred_ref_name"] == sname
            n = int(ms.sum())
            if n == 0:
                continue
            state_rows.append(
                {
                    "cell_tag": ct,
                    "hap_id": hid,
                    "superpop": sp,
                    "hg38_state": sname,
                    "n_aligned_bins": n,
                    "n_flipped": int(g.loc[ms, "flipped"].sum()),
                    "flip_rate": round(float(g.loc[ms, "flipped"].mean()), 5),
                    "mean_max_abs_dp": round(float(g.loc[ms, "max_abs_dp"].mean()), 5),
                    "overall_hap_flip_rate": round(overall_flip, 5),
                }
            )
    state_summary_df = pd.DataFrame(state_rows)
    state_summary_df.to_csv(args.results_dir / "state_flip_summary.csv", index=False)

    # 2. Directional transition matrix (counts per cell_tag)
    trans_rows = []
    for ct, g in aligned_all[aligned_all["flipped"]].groupby("cell_tag"):
        cnt = g.groupby(["pred_ref_name", "pred_hap_name"]).size().reset_index(name="count")
        cnt["cell_tag"] = ct
        cnt["fraction_of_flips"] = (cnt["count"] / len(g)).round(5)
        trans_rows.append(cnt.sort_values("count", ascending=False))
    trans_df = pd.concat(trans_rows, ignore_index=True) if trans_rows else pd.DataFrame()
    trans_df.to_csv(args.results_dir / "state_transition_matrix.csv", index=False)

    # 3. Novel insertion bin chromatin composition
    if not novel_all.empty:
        nov_sum = (
            novel_all.groupby(["cell_tag", "pred_hap_name"])
            .size()
            .reset_index(name="n_bins")
            .sort_values(["cell_tag", "n_bins"], ascending=[True, False])
        )
        nov_sum["fraction"] = nov_sum.groupby("cell_tag")["n_bins"].transform(lambda x: (x / x.sum()).round(4))
        nov_sum.to_csv(args.results_dir / "novel_insertion_states.csv", index=False)

    # 4. Top 20 distinct high-impact regulatory flips
    top_flips = cluster_top_flips(aligned_all[aligned_all["flipped"]], max_gap_bp=2500, top_n=25)
    top_flips.to_csv(args.results_dir / "top_haplotype_flips.csv", index=False)

    # 5. SV-driven long-range domain remodeling
    sv_remod = compute_sv_remodeling(aligned_all, sv_df)
    sv_remod.to_csv(args.results_dir / "sv_domain_remodeling.csv", index=False)

    # 6. Cell-type-specific haplotype divergence
    ct_df = None
    cell1 = args.cells[0]
    cell2 = args.cells[1] if len(args.cells) >= 2 else None
    ct_summary = {}
    if cell2 is not None:
        ct_df = compute_celltype_divergence(aligned_all, cell1, cell2)
        if not ct_df.empty:
            spec = ct_df[ct_df["one_cell_flipped"]].sort_values("specificity_gap", ascending=False)
            spec.head(200).to_csv(args.results_dir / "celltype_specific_flips.csv", index=False)
            ct_summary = {
                "total_paired_bins": int(len(ct_df)),
                f"{cell1}_only_flips": int((ct_df[f"flipped_{cell1}"] & ~ct_df[f"flipped_{cell2}"]).sum()),
                f"{cell2}_only_flips": int((ct_df[f"flipped_{cell2}"] & ~ct_df[f"flipped_{cell1}"]).sum()),
                "shared_flips": int(ct_df["both_flipped"].sum()),
            }

    # 7. Generate publication-ready figures
    # Pick top 3 distinct showcase loci:
    #   - fig1: #1 top regulatory flip (de novo activation / silencing preferred)
    #   - fig2: #1 ZNF/Het or largest SV-driven remodeling locus on a different locus
    #   - fig3: top flip on the remaining third locus (so all 3 held-out test loci are visualized!)
    primary_cell = cell1
    chosen_events = []
    used_loci = set()
    if not top_flips.empty:
        # Prefer strong activation/silencing first
        pref = top_flips[top_flips["cell_tag"] == primary_cell].copy()
        for _, r in pref.iterrows():
            if r["transition_cat"] in ("De_novo_activation", "Regulatory_silencing") and r["locus"] not in used_loci:
                chosen_events.append(r)
                used_loci.add(r["locus"])
                if len(chosen_events) >= 2:
                    break
        for _, r in pref.iterrows():
            if r["locus"] not in used_loci:
                chosen_events.append(r)
                used_loci.add(r["locus"])
                if len(chosen_events) >= 3:
                    break

    fig_files = []
    for fi, ev in enumerate(chosen_events[:3], start=1):
        lname = str(ev["locus"])
        chrom = str(ev["chrom"])
        center = int(0.5 * (int(ev["ref_start"]) + int(ev["ref_end"])))
        half_win = 60_000  # 120 kb browser window
        v0, v1 = center - half_win, center + half_win
        aligned_by_hap = {h["hap_id"]: aligned_lookup[(primary_cell, h["hap_id"], lname)] for h in nonref_haps}
        out_png = fig_dir / f"fig{fi}_locus_tracks_{lname}.png"
        title = (
            f"HPRC Pangenome 18-State ChromHMM: {lname} ({chrom}:{v0:,}–{v1:,} hg38, {primary_cell})"
        )
        subtitle = (
            f"Top event: {ev['hap_id']} [{ev['superpop']}] {ev['hg38_state']} → {ev['hap_state']} "
            f"(ΔP={ev['dp_shift']:+.2f}, log-odds={ev['log_odds_gain']:+.2f}, dist to SV={ev['dist_to_sv_bp']:,} bp)"
        )
        plot_locus_tracks(
            out_path=out_png,
            title=title,
            subtitle=subtitle,
            locus_name=lname,
            chrom=chrom,
            view_start=v0,
            view_end=v1,
            cell_tag=primary_cell,
            hap_meta=hap_meta,
            ref_npz=npz_cache[("hg38", primary_cell)],
            aligned_by_hap=aligned_by_hap,
            sv_df=sv_df,
            highlight_hap=str(ev["hap_id"]),
            highlight_pos=center,
        )
        fig_files.append(str(out_png))

    # Also plot a zoomed-in 150 kb view around the LARGEST PREDICTED-CORE SV (>= 1 kb with flanking predictions) in IHECRE00000002
    if cell2 is not None and not sv_remod.empty:
        sv_c2 = sv_remod[(sv_remod["cell_tag"] == cell2) & (sv_remod["n_flips_2_30kb"] > 0)].copy()
        if not sv_c2.empty:
            top_sv = sv_c2.sort_values(["size_bp", "n_flips_2_30kb"], ascending=[False, False]).iloc[0]
            lname = str(top_sv["locus"])
            chrom = str(top_sv["chrom"])
            center = int(0.5 * (int(top_sv["ref_start"]) + int(top_sv["ref_end"])))
            v0, v1 = center - 75_000, center + 75_000
            aligned_by_hap = {h["hap_id"]: aligned_lookup[(cell2, h["hap_id"], lname)] for h in nonref_haps}
            out_sv_png = fig_dir / f"fig6_largest_core_sv_{lname}_{cell2}.png"
            sign = "+" if int(top_sv["delta_len"]) > 0 else ""
            plot_locus_tracks(
                out_path=out_sv_png,
                title=f"Largest Predicted-Core HPRC SV Remodeling: {lname} ({chrom}:{v0:,}–{v1:,}, {cell2})",
                subtitle=(
                    f"{top_sv['hap_id']} {top_sv['sv_type'].upper()} {sign}{int(top_sv['delta_len']):,} bp "
                    f"(size={int(top_sv['size_bp']):,} bp) | {int(top_sv['n_flips_2_30kb'])} flipped bins 2–30 kb away "
                    f"(2–10 kb flip rate={100.0 * float(top_sv['flip_rate_2_10kb'] or 0):.1f}%)"
                ),
                locus_name=lname,
                chrom=chrom,
                view_start=v0,
                view_end=v1,
                cell_tag=cell2,
                hap_meta=hap_meta,
                ref_npz=npz_cache[("hg38", cell2)],
                aligned_by_hap=aligned_by_hap,
                sv_df=sv_df,
                highlight_hap=str(top_sv["hap_id"]),
                highlight_pos=center,
            )
            fig_files.append(str(out_sv_png))

    fig4_path = fig_dir / "fig4_state_flip_rates_and_transitions.png"
    plot_flip_rates_and_transitions(
        fig4_path,
        aligned_all[aligned_all["cell_tag"] == primary_cell],
        primary_cell,
    )
    fig_files.append(str(fig4_path))

    fig5_path = fig_dir / "fig5_sv_distance_and_celltype_divergence.png"
    plot_sv_distance_and_celltype(fig5_path, aligned_all, cell1, cell2, ct_df)
    fig_files.append(str(fig5_path))

    # 8. Write comprehensive headline summary JSON (including strictly in-phase <10 bp control)
    locus_p0 = {lm["name"]: int(lm["padded_start"]) for lm in loci_meta}
    headline = {"cells": {}}
    for ct in args.cells:
        g = aligned_all[aligned_all["cell_tag"] == ct].copy()
        p0_arr = g["locus"].map(locus_p0).to_numpy(dtype=np.int64)
        exact_rmid = p0_arr + 40_960 + g["matched_hg38_bin"].to_numpy(dtype=np.int64) * 128 + 64
        g["phase_bp"] = np.abs(g["ref_mid"].to_numpy(dtype=np.int64) - exact_rmid)

        var_m = g["has_variant"].astype(bool)
        sv_prox = (g["dist_to_sv_bp"] >= 0) & (g["dist_to_sv_bp"] <= 5000)
        sv_far = g["dist_to_sv_bp"] > 20000
        ip = g[g["phase_bp"] < 10]
        ip_sv0 = ip[ip["dist_to_sv_bp"] == 0]
        ip_far = ip[(~ip["has_variant"].astype(bool)) & (ip["dist_to_sv_bp"] > 20000)]

        top_trans = (
            g[g["flipped"]]
            .groupby(["pred_ref_name", "pred_hap_name"])
            .size()
            .sort_values(ascending=False)
            .head(8)
        )
        per_hap = {}
        for hid, gh in g.groupby("hap_id"):
            per_hap[hid] = {
                "aligned_bins": int(len(gh)),
                "flipped_bins": int(gh["flipped"].sum()),
                "flip_rate_pct": round(100.0 * float(gh["flipped"].mean()), 3),
                "mean_max_abs_dp": round(float(gh["max_abs_dp"].mean()), 4),
            }
        per_state_flip = {}
        for sname in ["1_TssA", "5_Tx", "9_EnhA1", "11_EnhWk", "12_ZNF/Rpts", "13_Het", "16_ReprPC", "17_ReprPCWk", "18_Quies"]:
            ms = g["pred_ref_name"] == sname
            if ms.any():
                per_state_flip[sname] = round(100.0 * float(g.loc[ms, "flipped"].mean()), 2)
        headline["cells"][ct] = {
            "total_aligned_bins": int(len(g)),
            "total_flipped_bins": int(g["flipped"].sum()),
            "overall_flip_rate_pct": round(100.0 * float(g["flipped"].mean()), 3),
            "flip_rate_variant_bins_pct": round(100.0 * float(g.loc[var_m, "flipped"].mean()), 3) if var_m.any() else None,
            "flip_rate_nonvariant_bins_pct": round(100.0 * float(g.loc[~var_m, "flipped"].mean()), 3) if (~var_m).any() else None,
            "flip_rate_within_5kb_sv_pct": round(100.0 * float(g.loc[sv_prox, "flipped"].mean()), 3) if sv_prox.any() else None,
            "flip_rate_gt_20kb_sv_pct": round(100.0 * float(g.loc[sv_far, "flipped"].mean()), 3) if sv_far.any() else None,
            "in_phase_lt10bp_control": {
                "n_bins": int(len(ip)),
                "overall_flip_rate_pct": round(100.0 * float(ip["flipped"].mean()), 2) if len(ip) else None,
                "inside_sv_n": int(len(ip_sv0)),
                "inside_sv_flip_rate_pct": round(100.0 * float(ip_sv0["flipped"].mean()), 2) if len(ip_sv0) else None,
                "inside_sv_mean_dp": round(float(ip_sv0["max_abs_dp"].mean()), 4) if len(ip_sv0) else None,
                "distal_nonvar_n": int(len(ip_far)),
                "distal_nonvar_flip_rate_pct": round(100.0 * float(ip_far["flipped"].mean()), 2) if len(ip_far) else None,
                "distal_nonvar_mean_dp": round(float(ip_far["max_abs_dp"].mean()), 4) if len(ip_far) else None,
            },
            "per_state_flip_rate_pct": per_state_flip,
            "high_conf_active_inactive_flips_dp_gt_0_3": int(
                (
                    g["flipped"]
                    & (g["dp_shift"] > 0.3)
                    & g["transition_cat"].isin(["De_novo_activation", "Regulatory_silencing"])
                ).sum()
            ),
            "high_conf_any_flips_dp_gt_0_3": int((g["flipped"] & (g["max_abs_dp"] > 0.3)).sum()),
            "top_transitions": [
                {"from": k[0], "to": k[1], "count": int(v)} for k, v in top_trans.items()
            ],
            "per_haplotype": per_hap,
        }
    headline["celltype_comparison"] = ct_summary
    headline["total_novel_insertion_bins"] = int(len(novel_all))
    headline["total_sv_events_ge50bp"] = int(len(sv_df))
    headline["max_sv_size_bp"] = int(sv_df["size_bp"].max()) if not sv_df.empty else 0
    headline["figures"] = fig_files

    (args.results_dir / "summary_metrics.json").write_text(json.dumps(headline, indent=2))

    print("\n" + "=" * 72)
    print("DIFFERENTIAL PANGENOME CHROMATIN ANALYSIS COMPLETE")
    print("=" * 72)
    print(json.dumps(headline, indent=2))
    print("\nTop 10 distinct haplotype flips:")
    if not top_flips.empty:
        cols = ["rank", "cell_tag", "hap_id", "locus", "ref_start", "hg38_state", "hap_state", "dp_shift", "dist_to_sv_bp"]
        print(top_flips[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

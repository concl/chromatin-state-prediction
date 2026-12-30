#!/usr/bin/env python3
"""Prepare a focused, real HPRC pangenome linear haplotype subset with exact hg38 coordinate parity.

Uses the official HPRC v1.1 Minigraph-Cactus decomposed/wave-realigned phased VCF
(45 samples: CHM13 + 44 diverse diploid HPRC individuals = 89 non-reference haplotypes)
hosted publicly on AWS S3:
    https://human-pangenomics.s3.amazonaws.com/pangenomes/freeze/freeze1/minigraph-cactus/hprc-v1.1-mc-grch38/hprc-v1.1-mc-grch38.vcfbub.a100k.wave.vcf.gz

Instead of downloading multi-GB whole-genome assemblies or the 1.6 GB VCF, this script:
  1. Downloads only the 2.1 MB tabix index (`.tbi`) and 64 KB VCF header.
  2. Uses a pure-Python tabix/BGZF HTTP byte-range fetcher to pull ONLY the exact
     compressed BGZF blocks spanning our target biologically rich, held-out `test` loci.
  3. Surveys structural variant (SV >= 50 bp) richness across all HPRC samples and
     selects `hg38` + 5 diverse linear haplotypes spanning distinct ancestries
     (T2T-CHM13, AFR, EAS, AMR, SAS).
  4. Reconstructs true contiguous linear FASTA sequences (no N-padding across indels)
     directly from local hg38 chromosomes + phased top-level (LV=0) HPRC graph alleles.
  5. Writes exact piecewise base-pair and 128-bp-bin coordinate parity maps back to hg38,
     plus an annotated SV catalog and test-split provenance manifest.

All heavy files are written to `/u/scratch/a/aparikh/enformer/pangenome_subset/`
(symlinked into `downstream_pangenome_annotation/data/`).
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import struct
import sys
import time
import urllib.request
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_OUT_DIR = Path("/u/scratch/a/aparikh/enformer/pangenome_subset")
DEFAULT_HG38_DIR = Path("/u/scratch/a/aparikh/enformer/sample/human_genome")
DEFAULT_SPLIT_BED = Path(
    "/u/scratch/a/aparikh/enformer/sample/enformer_sequences/data_human_sequences_enformer.bed"
)

HPRC_VCF_URL = (
    "https://human-pangenomics.s3.amazonaws.com/pangenomes/freeze/freeze1/"
    "minigraph-cactus/hprc-v1.1-mc-grch38/hprc-v1.1-mc-grch38.vcfbub.a100k.wave.vcf.gz"
)
HPRC_TBI_URL = HPRC_VCF_URL + ".tbi"

ENFORMER_WINDOW = 196_608
ENFORMER_BINS = 896
ENFORMER_BIN_SIZE = 128
ENFORMER_STRIDE = ENFORMER_BINS * ENFORMER_BIN_SIZE  # 114,688 bp
ENFORMER_FLANK = (ENFORMER_WINDOW - ENFORMER_STRIDE) // 2  # 40,960 bp

# Target loci — all chosen specifically to overlap contiguous HELD-OUT `test` windows
# in data_human_sequences_enformer.bed AND to be textbook pangenome SV / regulatory hotspots.
DEFAULT_LOCI = [
    {
        "name": "chr19_znf_cluster",
        "chrom": "chr19",
        # 12 contiguous held-out test windows: 51,713,372..53,171,559
        # Core prediction span: 1,458,187 bp; padded with +/-40,960 bp Enformer context
        "core_start": 51_713_372,
        "core_end": 53_171_559,
        "description": "19q13.41-q13.42 KRAB-ZNF gene cluster (ZNF611/ZNF600/ZNF28/ZNF468/ZNF320/ZNF816/ZNF578/ZNF808)",
        "expected_states": "12_ZNF/Rpts, 13_Het, 1_TssA, 5_Tx, 9_EnhA1",
    },
    {
        "name": "chr19_lilr_kir_adj",
        "chrom": "chr19",
        # 10 contiguous held-out test windows: 54,935,373..56,164,182
        # Core prediction span: 1,228,809 bp; adjacent to the ultra-polymorphic KIR/LILR immune cluster
        "core_start": 54_935_373,
        "core_end": 56_164_182,
        "description": "19q13.42 KIR-adjacent immune/epithelial regulatory locus (LENG8/LILR-flank/NLRP/TSEN34/MBOAT7)",
        "expected_states": "1_TssA, 5_Tx, 9_EnhA1, 16_ReprPC, 18_Quies",
    },
    {
        "name": "chr22_22q11_sv",
        "chrom": "chr22",
        # 12 contiguous held-out test windows: 18,906,174..20,364,361
        # Core prediction span: 1,458,187 bp; 22q11.2 DiGeorge/LCR-rich SV hotspot
        "core_start": 18_906_174,
        "core_end": 20_364_361,
        "description": "22q11.21 LCR-flanked DiGeorge/regulatory hotspot (PRODH/DGCR6/COMT/TBX1/GP1BB/CLDN5)",
        "expected_states": "1_TssA, 5_Tx, 9_EnhA1, 13_Het, 16_ReprPC, 18_Quies",
    },
]

# Ancestries of HPRC Year-1 samples (from 1000G 3202 PED metadata + T2T-CHM13)
POP_INFO: Dict[str, Tuple[str, str]] = {
    "CHM13": ("T2T", "CHM13v2.0 (EUR-enriched haploid)"),
    "HG03516": ("AFR", "ESN (Esan in Nigeria)"),
    "NA18906": ("AFR", "YRI (Yoruba in Ibadan)"),
    "HG02717": ("AFR", "GWD (Gambian)"),
    "HG02818": ("AFR", "GWD (Gambian)"),
    "HG03453": ("AFR", "MSL (Mende in Sierra Leone)"),
    "HG03579": ("AFR", "MSL (Mende in Sierra Leone)"),
    "HG01891": ("AFR", "ACB (African Caribbean)"),
    "HG02055": ("AFR", "ACB (African Caribbean)"),
    "NA20129": ("AFR", "ASW (African Ancestry SW US)"),
    "HG00438": ("EAS", "CHS (Southern Han Chinese)"),
    "HG00621": ("EAS", "CHS (Southern Han Chinese)"),
    "HG00673": ("EAS", "CHS (Southern Han Chinese)"),
    "HG02080": ("EAS", "KHV (Kinh in Ho Chi Minh City)"),
    "HG01358": ("AMR", "CLM (Colombian in Medellin)"),
    "HG00733": ("AMR", "PUR (Puerto Rican)"),
    "HG00735": ("AMR", "PUR (Puerto Rican)"),
    "HG01071": ("AMR", "PUR (Puerto Rican)"),
    "HG01106": ("AMR", "PUR (Puerto Rican)"),
    "HG01109": ("AMR", "PUR (Puerto Rican)"),
    "HG01928": ("AMR", "PEL (Peruvian in Lima)"),
    "HG03492": ("SAS", "PJL (Punjabi in Lahore)"),
}

# Candidate pool per ancestry — script picks either user-specified haplotypes or the
# most SV-rich haplotype from each super-population across the target loci.
CANDIDATE_DIVERSE_SAMPLES = {
    "T2T": ["CHM13"],
    "AFR": ["HG03516", "NA18906", "HG02717", "HG03453", "HG01891"],
    "EAS": ["HG00438", "HG00621", "HG00673", "HG02080"],
    "AMR": ["HG01358", "HG00733", "HG00735", "HG01928"],
    "SAS": ["HG03492"],
}


# ---------------------------------------------------------------------------
# HTTP Range + Pure-Python Tabix/BGZF Fetcher
# ---------------------------------------------------------------------------


def http_range_get(url: str, start: int, end: int, retries: int = 3) -> bytes:
    """Fetch inclusive byte range [start, end] via HTTP Range request."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:  # pragma: no cover - network retry
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed HTTP range GET {start}-{end} for {url}: {last_err}")


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"Downloading {url} -> {dest} ...")
    urllib.request.urlretrieve(url, dest)
    return dest


def decompress_bgzf_stream(buf: bytes) -> bytes:
    """Decompress concatenated BGZF (gzip) members, stopping cleanly on truncated tail."""
    out = bytearray()
    pos = 0
    total = len(buf)
    while pos < total:
        # BGZF member magic: 0x1f 0x8b
        if pos + 18 > total or buf[pos] != 0x1F or buf[pos + 1] != 0x8B:
            break
        # Read BSIZE from gzip extra subfield to verify full member is present
        xlen = struct.unpack_from("<H", buf, pos + 10)[0]
        if pos + 12 + xlen > total:
            break
        bsize = None
        epos = pos + 12
        eend = pos + 12 + xlen
        while epos + 4 <= eend:
            si1, si2, slen = struct.unpack_from("<BBH", buf, epos)
            epos += 4
            if si1 == ord("B") and si2 == ord("C") and slen == 2 and epos + 2 <= eend:
                bsize = struct.unpack_from("<H", buf, epos)[0] + 1
                break
            epos += slen
        if bsize is None:
            # Fallback to zlib member decompression
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            try:
                chunk = d.decompress(buf[pos:])
                if not d.eof:
                    break
                out.extend(chunk)
                pos = total - len(d.unused_data)
            except zlib.error:
                break
        else:
            if pos + bsize > total:
                break
            member = buf[pos : pos + bsize]
            try:
                out.extend(zlib.decompress(member, 16 + zlib.MAX_WBITS))
            except zlib.error:
                break
            pos += bsize
    return bytes(out)


def reg2bins(beg: int, end: int) -> List[int]:
    """Compute htslib/tabix hierarchical bins overlapping 0-based [beg, end)."""
    bins = [0]
    end -= 1
    for shift, offset in ((26, 1), (23, 9), (20, 73), (17, 585), (14, 4681)):
        for k in range(offset + (beg >> shift), offset + (end >> shift) + 1):
            bins.append(k)
    return bins


def parse_tbi_for_region(tbi_path: Path, chrom: str, beg0: int, end0: int) -> List[Tuple[int, int]]:
    """Return sorted merged BGZF compressed byte ranges [start_coff, end_coff) covering region."""
    with gzip.open(tbi_path, "rb") as f:
        raw = f.read()
    magic = raw[:4]
    if magic != b"TBI\x01":
        raise ValueError(f"Unexpected tabix magic: {magic!r}")
    n_ref, fmt, col_seq, col_beg, col_end, meta, skip, l_nm = struct.unpack_from("<8i", raw, 4)
    off = 36
    names = raw[off : off + l_nm].decode("ascii").split("\x00")[:-1]
    off += l_nm
    if chrom not in names:
        raise ValueError(f"Chromosome {chrom} not found in tabix index ({len(names)} refs)")
    target_idx = names.index(chrom)

    # Walk refs up to target_idx
    min_lin_voff = 0
    target_chunks: List[Tuple[int, int]] = []
    wanted_bins = set(reg2bins(beg0, end0))

    for ref_i in range(n_ref):
        n_bin = struct.unpack_from("<i", raw, off)[0]
        off += 4
        for _ in range(n_bin):
            bin_id, n_chunk = struct.unpack_from("<Ii", raw, off)
            off += 8
            if ref_i == target_idx and bin_id in wanted_bins:
                for c in range(n_chunk):
                    cnk_beg, cnk_end = struct.unpack_from("<QQ", raw, off + c * 16)
                    target_chunks.append((cnk_beg, cnk_end))
            off += n_chunk * 16
        n_intv = struct.unpack_from("<i", raw, off)[0]
        off += 4
        if ref_i == target_idx:
            lin_idx = beg0 >> 14
            if lin_idx < n_intv:
                min_lin_voff = struct.unpack_from("<Q", raw, off + lin_idx * 8)[0]
            elif n_intv > 0:
                min_lin_voff = struct.unpack_from("<Q", raw, off + (n_intv - 1) * 8)[0]
        off += n_intv * 8
        if ref_i == target_idx:
            break

    # Filter chunks using linear index, then convert virtual offsets to compressed file offsets.
    # A BGZF block starts at coff = voff >> 16; add a generous 64 KB + 1 byte tail padding
    # to ensure the final BGZF member is completely fetched.
    byte_ranges: List[Tuple[int, int]] = []
    for cnk_beg, cnk_end in target_chunks:
        if cnk_end <= min_lin_voff:
            continue
        c_start = cnk_beg >> 16
        c_end = (cnk_end >> 16) + 131_072
        byte_ranges.append((c_start, c_end))

    if not byte_ranges:
        raise RuntimeError(f"No BGZF chunks found for {chrom}:{beg0}-{end0}")

    byte_ranges.sort()
    merged: List[Tuple[int, int]] = [byte_ranges[0]]
    for s, e in byte_ranges[1:]:
        ps, pe = merged[-1]
        if s <= pe + 262_144:  # coalesce nearby ranges within 256 KB
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def fetch_vcf_header(vcf_url: str) -> Tuple[List[str], List[str]]:
    """Fetch VCF header lines and sample names via HTTP Range."""
    buf = bytearray()
    chunk_size = 65_536
    pos = 0
    for _ in range(16):
        part = http_range_get(vcf_url, pos, pos + chunk_size - 1)
        if not part:
            break
        buf.extend(part)
        pos += len(part)
        text = decompress_bgzf_stream(bytes(buf)).decode("utf-8", errors="replace")
        if "\n#CHROM\t" in text or text.startswith("#CHROM\t"):
            header_lines = []
            samples: List[str] = []
            for line in text.splitlines():
                header_lines.append(line)
                if line.startswith("#CHROM\t"):
                    samples = line.split("\t")[9:]
                    return header_lines, samples
    raise RuntimeError("Could not locate #CHROM header line in remote VCF.")


def fetch_region_vcf_gz(
    vcf_url: str,
    tbi_path: Path,
    header_lines: List[str],
    chrom: str,
    start1: int,
    end1: int,
    out_path: Path,
) -> Path:
    """Fetch exact VCF records overlapping 1-based [start1, end1] and cache as .vcf.gz."""
    if out_path.exists() and out_path.stat().st_size > 200:
        print(f"  Using cached VCF slice: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
        return out_path

    print(f"  Fetching BGZF ranges for {chrom}:{start1:,}-{end1:,} ...")
    ranges = parse_tbi_for_region(tbi_path, chrom, max(0, start1 - 1), end1)
    total_mb = sum(e - s for s, e in ranges) / 1e6
    print(f"    {len(ranges)} coalesced range(s), ~{total_mb:.2f} MB compressed")

    kept = 0
    tmp_path = out_path.with_suffix(".tmp.gz")
    with gzip.open(tmp_path, "wt") as out_f:
        for h in header_lines:
            out_f.write(h + "\n")
        seen_ids = set()
        for rs, re in ranges:
            blob = http_range_get(vcf_url, rs, re)
            text = decompress_bgzf_stream(blob).decode("utf-8", errors="replace")
            for line in text.splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t", 5)
                if len(parts) < 5:
                    continue
                if parts[0] != chrom:
                    continue
                try:
                    pos1 = int(parts[1])
                except ValueError:
                    continue
                ref_len = len(parts[3])
                rec_end1 = pos1 + ref_len - 1
                if rec_end1 < start1:
                    continue
                if pos1 > end1:
                    continue
                key = (pos1, parts[2], parts[3])
                if key in seen_ids:
                    continue
                seen_ids.add(key)
                out_f.write(line + "\n")
                kept += 1

    tmp_path.replace(out_path)
    print(f"    Saved {kept:,} VCF records -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


# ---------------------------------------------------------------------------
# Reference FASTA + Test-Split Helpers
# ---------------------------------------------------------------------------


def load_hg38_chrom(hg38_dir: Path, chrom: str) -> str:
    gz_path = hg38_dir / f"{chrom}.fa.gz"
    if not gz_path.exists():
        raise FileNotFoundError(f"hg38 chromosome FASTA not found: {gz_path}")
    with gzip.open(gz_path, "rt") as f:
        lines = f.read().splitlines()
    return "".join(l for l in lines if not l.startswith(">")).upper()


def load_split_intervals(split_bed: Path) -> Dict[str, List[Tuple[int, int, str]]]:
    splits: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
    if not split_bed.exists():
        return splits
    with open(split_bed, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 4:
                splits[parts[0]].append((int(parts[1]), int(parts[2]), parts[3]))
    return splits


def annotate_locus_split(
    splits: Dict[str, List[Tuple[int, int, str]]], chrom: str, start: int, end: int
) -> Dict[str, int]:
    counts = {"train": 0, "valid": 0, "test": 0}
    for s, e, tag in splits.get(chrom, []):
        if e > start and s < end and tag in counts:
            counts[tag] += 1
    return counts


# ---------------------------------------------------------------------------
# VCF Parsing & Haplotype Reconstruction
# ---------------------------------------------------------------------------


@dataclass
class VariantRecord:
    pos0: int  # 0-based inclusive on hg38
    vid: str
    ref: str
    alts: List[str]
    lv: int
    vtype: str
    is_inv: bool
    gt_by_sample: Dict[str, Tuple[Optional[int], Optional[int]]]


def parse_info_field(info: str) -> Dict[str, str]:
    d: Dict[str, str] = {}
    for item in info.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            d[k] = v
        elif item:
            d[item] = "1"
    return d


def load_vcf_variants(
    vcf_gz: Path,
    sample_names: List[str],
    region_start0: int,
    region_end0: int,
    target_samples: Optional[List[str]] = None,
) -> List[VariantRecord]:
    """Parse phased top-level (LV=0) variants in 0-based [region_start0, region_end0)."""
    records: List[VariantRecord] = []
    sample_col_idx: Dict[str, int] = {}
    with gzip.open(vcf_gz, "rt") as f:
        for line in f:
            if line.startswith("#CHROM\t"):
                cols = line.rstrip("\n").split("\t")
                wanted = set(target_samples) if target_samples else set(sample_names)
                for idx, s in enumerate(cols[9:], start=9):
                    if s in wanted:
                        sample_col_idx[s] = idx
                continue
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            pos0 = int(cols[1]) - 1
            ref = cols[3].upper()
            ref_end0 = pos0 + len(ref)
            if ref_end0 <= region_start0 or pos0 >= region_end0:
                continue
            info = parse_info_field(cols[7])
            lv = int(info.get("LV", "0"))
            # Use top-level snarl records only to avoid nested/overlapping graph alleles
            if lv != 0:
                continue
            alts = [a.upper() for a in cols[4].split(",")]
            if any(a.startswith("<") for a in alts):
                continue
            vtype = info.get("TYPE", "unknown")
            is_inv = "INV" in info
            gt_map: Dict[str, Tuple[Optional[int], Optional[int]]] = {}
            for s, cidx in sample_col_idx.items():
                gt_str = cols[cidx].split(":", 1)[0]
                if "|" in gt_str:
                    parts = gt_str.split("|")
                elif "/" in gt_str:
                    parts = gt_str.split("/")
                else:
                    parts = [gt_str]
                parsed: List[Optional[int]] = []
                for p in parts[:2]:
                    if p == "." or p == "":
                        parsed.append(None)
                    else:
                        try:
                            parsed.append(int(p))
                        except ValueError:
                            parsed.append(None)
                if len(parsed) == 1:
                    parsed.append(parsed[0])
                gt_map[s] = (parsed[0], parsed[1])
            records.append(
                VariantRecord(
                    pos0=pos0,
                    vid=cols[2],
                    ref=ref,
                    alts=alts,
                    lv=lv,
                    vtype=vtype,
                    is_inv=is_inv,
                    gt_by_sample=gt_map,
                )
            )
    records.sort(key=lambda r: (r.pos0, -len(r.ref)))
    return records


def select_diverse_haplotypes(
    all_locus_variants: Dict[str, List[VariantRecord]],
    available_samples: List[str],
    explicit_haps: Optional[List[str]] = None,
) -> List[Dict[str, object]]:
    """Select hg38 + 5 diverse HPRC linear haplotypes maximizing SV diversity across ancestries."""
    selected = [
        {
            "hap_id": "hg38",
            "sample": "GRCh38",
            "hap_index": 0,
            "superpop": "REF",
            "pop_desc": "GRCh38/hg38 Reference Assembly",
            "is_reference": True,
        }
    ]
    if explicit_haps:
        for h in explicit_haps:
            if h == "hg38":
                continue
            sample, htag = h.rsplit("_", 1)
            hap_idx = 0 if htag in ("hap1", "h1", "0") else 1
            sp, desc = POP_INFO.get(sample, ("UNK", sample))
            selected.append(
                {
                    "hap_id": h,
                    "sample": sample,
                    "hap_index": hap_idx,
                    "superpop": sp,
                    "pop_desc": desc,
                    "is_reference": False,
                }
            )
        return selected

    # Score every candidate sample/haplotype by number & total bp of SVs (>=50 bp) across all loci
    sv_score: Dict[Tuple[str, int], Tuple[int, int]] = defaultdict(lambda: (0, 0))
    for lname, recs in all_locus_variants.items():
        for rec in recs:
            for sample, gts in rec.gt_by_sample.items():
                for hi in (0, 1):
                    # CHM13 is haploid
                    if sample == "CHM13" and hi == 1:
                        continue
                    ai = gts[hi]
                    if ai is None or ai == 0 or ai > len(rec.alts):
                        continue
                    alt = rec.alts[ai - 1]
                    if alt == "*":
                        continue
                    delta = abs(len(alt) - len(rec.ref))
                    if delta >= 50 or max(len(alt), len(rec.ref)) >= 50:
                        cnt, bp = sv_score[(sample, hi)]
                        sv_score[(sample, hi)] = (cnt + 1, bp + max(len(alt), len(rec.ref)))

    print("\nSV richness (>=50 bp) among ancestry candidates across target loci:")
    for sp, candidates in CANDIDATE_DIVERSE_SAMPLES.items():
        best_choice = None
        best_tuple = (-1, -1)
        for sample in candidates:
            if sample not in available_samples:
                continue
            hi_range = (0,) if sample == "CHM13" else (0, 1)
            for hi in hi_range:
                score = sv_score[(sample, hi)]
                print(
                    f"  {sp:<4s} {sample}_hap{hi+1:<1d}: {score[0]:3d} SVs, {score[1]:9,d} bp affected"
                )
                if score > best_tuple:
                    best_tuple = score
                    best_choice = (sample, hi)
        if best_choice is not None:
            sample, hi = best_choice
            _, desc = POP_INFO.get(sample, ("UNK", sample))
            selected.append(
                {
                    "hap_id": f"{sample}_hap{hi+1}",
                    "sample": sample,
                    "hap_index": hi,
                    "superpop": sp,
                    "pop_desc": desc,
                    "is_reference": False,
                    "sv_count_raw": best_tuple[0],
                    "sv_bp_raw": best_tuple[1],
                }
            )
    return selected


def reconstruct_haplotype_sequence(
    ref_seq: str,
    region_start0: int,
    region_end0: int,
    variants: List[VariantRecord],
    sample: str,
    hap_index: int,
    is_reference: bool,
    locus_name: str,
    chrom: str,
    hap_id: str,
) -> Tuple[str, List[dict], List[dict]]:
    """Reconstruct exact linear haplotype sequence and piecewise coordinate map.

    Returns:
        seq: Reconstructed linear DNA string.
        segments: List of exact contiguous piecewise segments linking hap <-> hg38.
        sv_events: List of indel/SV events (|delta| >= 50 bp or max(ref,alt) >= 50 bp).
    """
    if is_reference:
        seq = ref_seq[region_start0:region_end0]
        seg = {
            "hap_start": 0,
            "hap_end": len(seq),
            "ref_start": region_start0,
            "ref_end": region_end0,
            "seg_type": "ref_match",
            "ref_len": len(seq),
            "alt_len": len(seq),
            "delta_len": 0,
            "variant_id": ".",
            "is_inv": False,
        }
        return seq, [seg], []

    chunks: List[str] = []
    segments: List[dict] = []
    sv_events: List[dict] = []

    ref_cursor = region_start0
    hap_cursor = 0
    n_applied = 0
    n_skipped_overlap = 0

    for rec in variants:
        gts = rec.gt_by_sample.get(sample)
        if gts is None:
            continue
        ai = gts[hap_index]
        if ai is None or ai == 0 or ai > len(rec.alts):
            continue
        alt = rec.alts[ai - 1]
        if alt == "*" or alt == rec.ref:
            continue
        # Only keep variants completely inside the padded region so flanks stay anchored
        rec_end0 = rec.pos0 + len(rec.ref)
        if rec.pos0 < region_start0 or rec_end0 > region_end0:
            continue
        if rec.pos0 < ref_cursor:
            n_skipped_overlap += 1
            continue

        # Emit preceding unmodified match segment
        if rec.pos0 > ref_cursor:
            m_seq = ref_seq[ref_cursor : rec.pos0]
            m_len = len(m_seq)
            chunks.append(m_seq)
            segments.append(
                {
                    "hap_start": hap_cursor,
                    "hap_end": hap_cursor + m_len,
                    "ref_start": ref_cursor,
                    "ref_end": rec.pos0,
                    "seg_type": "ref_match",
                    "ref_len": m_len,
                    "alt_len": m_len,
                    "delta_len": 0,
                    "variant_id": ".",
                    "is_inv": False,
                }
            )
            hap_cursor += m_len

        # Emit variant segment
        r_len = len(rec.ref)
        a_len = len(alt)
        delta = a_len - r_len
        if r_len == 1 and a_len == 1:
            stype = "snp"
        elif r_len == a_len:
            stype = "mnp"
        elif a_len > r_len and r_len <= 10:
            stype = "ins"
        elif r_len > a_len and a_len <= 10:
            stype = "del"
        else:
            stype = "complex"

        chunks.append(alt)
        segments.append(
            {
                "hap_start": hap_cursor,
                "hap_end": hap_cursor + a_len,
                "ref_start": rec.pos0,
                "ref_end": rec_end0,
                "seg_type": stype,
                "ref_len": r_len,
                "alt_len": a_len,
                "delta_len": delta,
                "variant_id": rec.vid,
                "is_inv": rec.is_inv,
            }
        )

        if abs(delta) >= 50 or max(r_len, a_len) >= 50 or rec.is_inv:
            sv_events.append(
                {
                    "locus": locus_name,
                    "chrom": chrom,
                    "hap_id": hap_id,
                    "variant_id": rec.vid,
                    "sv_type": "inv" if rec.is_inv else stype,
                    "ref_start": rec.pos0,
                    "ref_end": rec_end0,
                    "hap_start": hap_cursor,
                    "hap_end": hap_cursor + a_len,
                    "ref_len": r_len,
                    "alt_len": a_len,
                    "delta_len": delta,
                    "size_bp": max(abs(delta), r_len, a_len),
                }
            )

        hap_cursor += a_len
        ref_cursor = rec_end0
        n_applied += 1

    # Trailing match segment
    if ref_cursor < region_end0:
        m_seq = ref_seq[ref_cursor:region_end0]
        m_len = len(m_seq)
        chunks.append(m_seq)
        segments.append(
            {
                "hap_start": hap_cursor,
                "hap_end": hap_cursor + m_len,
                "ref_start": ref_cursor,
                "ref_end": region_end0,
                "seg_type": "ref_match",
                "ref_len": m_len,
                "alt_len": m_len,
                "delta_len": 0,
                "variant_id": ".",
                "is_inv": False,
            }
        )
        hap_cursor += m_len

    return "".join(chunks), segments, sv_events


def build_bin_coordinate_map(
    seq_len: int,
    segments: List[dict],
    sv_events: List[dict],
    hg38_region_start0: int,
    locus_name: str,
    chrom: str,
    hap_id: str,
) -> pd.DataFrame:
    """Build 128-bp-bin coordinate parity table matching Enformer's exact sliding-window grid."""
    hap_starts = [s["hap_start"] for s in segments]
    sv_mids_hap = np.array(
        [(sv["hap_start"] + sv["hap_end"]) * 0.5 for sv in sv_events], dtype=np.float64
    )
    sv_starts_hap = np.array([sv["hap_start"] for sv in sv_events], dtype=np.int64)
    sv_ends_hap = np.array([sv["hap_end"] for sv in sv_events], dtype=np.int64)
    sv_sizes = np.array([sv["size_bp"] for sv in sv_events], dtype=np.int64)

    # Exact grid produced by predict_on_chromosome (window=196608, stride=114688, flank=40960)
    rows = []
    window_idx = 0
    for w_start in range(0, seq_len - ENFORMER_WINDOW + 1, ENFORMER_STRIDE):
        pred_start = w_start + ENFORMER_FLANK
        for bi in range(ENFORMER_BINS):
            hb0 = pred_start + bi * ENFORMER_BIN_SIZE
            hb1 = hb0 + ENFORMER_BIN_SIZE
            hmid = hb0 + ENFORMER_BIN_SIZE // 2

            # Locate segment covering hap midpoint
            si = bisect.bisect_right(hap_starts, hmid) - 1
            si = max(0, min(si, len(segments) - 1))
            seg = segments[si]

            # Project hap_start, hap_mid, hap_end -> hg38 coordinates
            if seg["seg_type"] in ("ref_match", "snp", "mnp"):
                ref_mid = seg["ref_start"] + (hmid - seg["hap_start"])
                ref_start = seg["ref_start"] + max(0, hb0 - seg["hap_start"])
                ref_end = seg["ref_start"] + min(seg["ref_len"], hb1 - seg["hap_start"])
                is_novel_ins = False
            else:
                # Inside an indel or complex SV bubble
                rlen = seg["ref_len"]
                alen = seg["alt_len"]
                if alen > 0:
                    frac = (hmid - seg["hap_start"]) / alen
                else:
                    frac = 0.0
                ref_mid = int(round(seg["ref_start"] + frac * rlen))
                ref_start = seg["ref_start"]
                ref_end = seg["ref_end"]
                # Mark large inserted sequence (>= 128 bp net gain) as novel non-reference sequence
                is_novel_ins = (alen - rlen) >= ENFORMER_BIN_SIZE

            # Find corresponding hg38 bin index on hg38's exact sliding-window grid
            # hg38 bin 0 starts at hg38_region_start0 + ENFORMER_FLANK
            hg38_rel = ref_mid - (hg38_region_start0 + ENFORMER_FLANK)
            matched_hg38_bin = int(hg38_rel // ENFORMER_BIN_SIZE) if not is_novel_ins else -1

            # Distance to nearest SV (>= 50 bp) and overlap check
            if len(sv_events) > 0:
                ov = (sv_starts_hap < hb1) & (sv_ends_hap > hb0)
                if np.any(ov):
                    overlaps_sv = True
                    dist_sv = 0
                    nearest_sv_size = int(np.max(sv_sizes[ov]))
                else:
                    dists = np.minimum(np.abs(sv_starts_hap - hmid), np.abs(sv_ends_hap - hmid))
                    j = int(np.argmin(dists))
                    overlaps_sv = False
                    dist_sv = int(dists[j])
                    nearest_sv_size = int(sv_sizes[j])
            else:
                overlaps_sv = False
                dist_sv = -1
                nearest_sv_size = 0

            # Also check if bin itself contains any SNP/small indel
            si_lo = max(0, bisect.bisect_right(hap_starts, hb0) - 1)
            si_hi = max(0, bisect.bisect_right(hap_starts, hb1 - 1) - 1)
            has_variant = any(segments[k]["seg_type"] != "ref_match" for k in range(si_lo, si_hi + 1))

            rows.append(
                {
                    "locus": locus_name,
                    "chrom": chrom,
                    "hap_id": hap_id,
                    "window_idx": window_idx,
                    "hap_bin_idx": window_idx * ENFORMER_BINS + bi,
                    "hap_start": hb0,
                    "hap_end": hb1,
                    "ref_start": ref_start,
                    "ref_end": ref_end,
                    "ref_mid": ref_mid,
                    "matched_hg38_bin": matched_hg38_bin,
                    "seg_type": seg["seg_type"],
                    "is_novel_ins": is_novel_ins,
                    "has_variant": has_variant,
                    "overlaps_sv": overlaps_sv,
                    "dist_to_sv_bp": dist_sv,
                    "nearest_sv_size_bp": nearest_sv_size,
                }
            )
        window_idx += 1

    return pd.DataFrame(rows)


def write_fasta_gz(records: List[Tuple[str, str]], out_path: Path, width: int = 80) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt") as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for i in range(0, len(seq), width):
                f.write(seq[i : i + width] + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch minimal HPRC v1.1 pangenome slices and build linear haplotype FASTAs + coordinate parity maps."
    )
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--hg38_dir", type=Path, default=DEFAULT_HG38_DIR)
    parser.add_argument("--split_bed", type=Path, default=DEFAULT_SPLIT_BED)
    parser.add_argument(
        "--haplotypes",
        nargs="*",
        default=None,
        help="Optional explicit haplotype IDs (e.g. CHM13_hap1 HG03516_hap1 ...). "
             "Default: auto-select the most SV-rich haplotype from each of T2T, AFR, EAS, AMR, SAS.",
    )
    parser.add_argument(
        "--loci",
        nargs="*",
        default=None,
        help="Optional subset of locus names to build (default: all 3 held-out test loci).",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    for sub in ("vcf_slices", "fasta", "coordinate_maps", "metadata"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    loci = DEFAULT_LOCI
    if args.loci:
        keep = set(args.loci)
        loci = [l for l in DEFAULT_LOCI if l["name"] in keep]
        if not loci:
            raise ValueError(f"No matching loci for {args.loci}")

    # 1. Fetch tabix index and VCF header
    tbi_path = download_file(HPRC_TBI_URL, out_dir / "hprc-v1.1-mc-grch38.vcfbub.a100k.wave.vcf.gz.tbi")
    header_lines, samples = fetch_vcf_header(HPRC_VCF_URL)
    print(f"HPRC v1.1 VCF exposes {len(samples)} samples (CHM13 + {len(samples)-1} diploid HPRC individuals).")

    # 2. Load Enformer train/valid/test split provenance
    splits = load_split_intervals(args.split_bed)

    # 3. Fetch targeted VCF slices for each locus (padded with +/- ENFORMER_FLANK + 2kb guard)
    locus_meta = []
    all_variants: Dict[str, List[VariantRecord]] = {}
    hg38_cache: Dict[str, str] = {}

    for loc in loci:
        name = loc["name"]
        chrom = loc["chrom"]
        pad_start0 = max(0, loc["core_start"] - ENFORMER_FLANK)
        pad_end0 = loc["core_end"] + ENFORMER_FLANK
        if chrom not in hg38_cache:
            print(f"\nLoading local hg38 {chrom} from {args.hg38_dir / (chrom + '.fa.gz')} ...")
            hg38_cache[chrom] = load_hg38_chrom(args.hg38_dir, chrom)
        pad_end0 = min(pad_end0, len(hg38_cache[chrom]))

        split_counts = annotate_locus_split(splits, chrom, loc["core_start"], loc["core_end"])
        print(f"\n[{name}] {chrom}:{loc['core_start']:,}-{loc['core_end']:,} "
              f"(padded {pad_start0:,}-{pad_end0:,}, len={pad_end0-pad_start0:,} bp)")
        print(f"  Enformer split window overlaps: {split_counts}")

        vcf_slice = out_dir / "vcf_slices" / f"{name}.vcf.gz"
        fetch_region_vcf_gz(
            HPRC_VCF_URL, tbi_path, header_lines, chrom, pad_start0 + 1, pad_end0, vcf_slice
        )
        # Parse variants across candidate pool (or explicit haplotypes)
        if args.haplotypes:
            cand_samples = sorted({h.rsplit("_", 1)[0] for h in args.haplotypes if h != "hg38"})
        else:
            cand_samples = sorted({s for ss in CANDIDATE_DIVERSE_SAMPLES.values() for s in ss})
        recs = load_vcf_variants(vcf_slice, samples, pad_start0, pad_end0, target_samples=cand_samples)
        all_variants[name] = recs
        print(f"  Parsed {len(recs):,} top-level (LV=0) variants in slice.")

        locus_meta.append(
            {
                **loc,
                "padded_start": pad_start0,
                "padded_end": pad_end0,
                "padded_len": pad_end0 - pad_start0,
                "core_len": loc["core_end"] - loc["core_start"],
                "split_window_counts": split_counts,
                "n_lv0_variants": len(recs),
                "vcf_slice": str(vcf_slice),
            }
        )

    # 4. Select diverse haplotypes (hg38 + T2T + AFR + EAS + AMR + SAS)
    selected_haps = select_diverse_haplotypes(all_variants, samples, explicit_haps=args.haplotypes)
    print("\nSelected haplotypes:")
    for h in selected_haps:
        print(f"  {h['hap_id']:<16s} [{h['superpop']:<3s}] {h['pop_desc']}")

    # 5. Reconstruct linear FASTAs + exact coordinate parity maps + SV catalog
    all_sv_events: List[dict] = []
    manifest_entries: List[dict] = []

    for h in selected_haps:
        hap_id = str(h["hap_id"])
        sample = str(h["sample"])
        hap_index = int(h["hap_index"])
        is_ref = bool(h["is_reference"])

        fasta_records: List[Tuple[str, str]] = []
        hap_total_bp = 0
        hap_total_bins = 0
        hap_total_svs = 0

        for lm in locus_meta:
            lname = lm["name"]
            chrom = lm["chrom"]
            p0 = lm["padded_start"]
            p1 = lm["padded_end"]

            seq, segments, sv_events = reconstruct_haplotype_sequence(
                ref_seq=hg38_cache[chrom],
                region_start0=p0,
                region_end0=p1,
                variants=all_variants[lname],
                sample=sample,
                hap_index=hap_index,
                is_reference=is_ref,
                locus_name=lname,
                chrom=chrom,
                hap_id=hap_id,
            )
            fasta_records.append((lname, seq))
            all_sv_events.extend(sv_events)

            bin_df = build_bin_coordinate_map(
                seq_len=len(seq),
                segments=segments,
                sv_events=sv_events,
                hg38_region_start0=p0,
                locus_name=lname,
                chrom=chrom,
                hap_id=hap_id,
            )
            # Save coordinate map per (hap, locus)
            map_path = out_dir / "coordinate_maps" / f"{hap_id}__{lname}.tsv.gz"
            bin_df.to_csv(map_path, sep="\t", index=False, compression="gzip")

            # Also save compact piecewise segment table
            seg_path = out_dir / "coordinate_maps" / f"{hap_id}__{lname}.segments.tsv.gz"
            pd.DataFrame(segments).to_csv(seg_path, sep="\t", index=False, compression="gzip")

            n_var_bins = int(bin_df["has_variant"].sum())
            n_sv_bins = int(bin_df["overlaps_sv"].sum())
            n_novel_bins = int(bin_df["is_novel_ins"].sum())
            n_snps = sum(1 for s in segments if s["seg_type"] == "snp")
            n_indels = sum(1 for s in segments if s["seg_type"] in ("ins", "del", "complex"))
            net_delta = len(seq) - (p1 - p0)

            hap_total_bp += len(seq)
            hap_total_bins += len(bin_df)
            hap_total_svs += len(sv_events)

            print(
                f"  [{hap_id:<14s} | {lname:<18s}] len={len(seq):>10,d} bp (delta={net_delta:+7,d}), "
                f"bins={len(bin_df):>6,d}, SNPs={n_snps:>5,d}, indels={n_indels:>4,d}, "
                f"SVs(>=50bp)={len(sv_events):>3d}, var_bins={n_var_bins:>4d}, sv_bins={n_sv_bins:>3d}, novel_ins_bins={n_novel_bins:>3d}"
            )

        fa_path = out_dir / "fasta" / f"{hap_id}.fa.gz"
        write_fasta_gz(fasta_records, fa_path)
        manifest_entries.append(
            {
                **h,
                "fasta_path": str(fa_path),
                "total_bp": hap_total_bp,
                "total_bins": hap_total_bins,
                "total_svs_ge50bp": hap_total_svs,
            }
        )

    # 6. Write metadata manifests & SV catalog
    sv_df = pd.DataFrame(all_sv_events)
    sv_path = out_dir / "metadata" / "sv_catalog.csv"
    if not sv_df.empty:
        sv_df = sv_df.sort_values(["size_bp", "locus"], ascending=[False, True])
    sv_df.to_csv(sv_path, index=False)

    (out_dir / "metadata" / "loci.json").write_text(json.dumps(locus_meta, indent=2))
    (out_dir / "metadata" / "haplotypes.json").write_text(json.dumps(manifest_entries, indent=2))

    summary = {
        "source_vcf": HPRC_VCF_URL,
        "n_haplotypes": len(manifest_entries),
        "n_loci": len(locus_meta),
        "total_sv_events_ge50bp": int(len(sv_df)),
        "max_sv_size_bp": int(sv_df["size_bp"].max()) if not sv_df.empty else 0,
        "enformer_window_bp": ENFORMER_WINDOW,
        "enformer_stride_bp": ENFORMER_STRIDE,
        "enformer_flank_bp": ENFORMER_FLANK,
        "bin_size_bp": ENFORMER_BIN_SIZE,
    }
    (out_dir / "metadata" / "manifest.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 72)
    print("PANGENOME SUBSET PREPARATION COMPLETE")
    print("=" * 72)
    print(json.dumps(summary, indent=2))
    if not sv_df.empty:
        print("\nTop 10 largest HPRC structural variants in prepared subset:")
        cols = ["locus", "hap_id", "sv_type", "ref_start", "ref_end", "ref_len", "alt_len", "delta_len"]
        print(sv_df[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

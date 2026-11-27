#!/usr/bin/env python3
"""Locus-level cis-colocalization + cis-MR + Steiger directionality pipeline.

For one protein, this script:
  1. opens a cis window around the gene body (gene body +/- --window-kb),
  2. loads SNP-level cis-pQTL summary statistics and endpoint GWAS summary
     statistics, and harmonizes them on rsID + alleles (sign flip on allele
     swap; strand-ambiguous A/T and G/C SNPs dropped; duplicates dropped),
  3. runs a Python re-implementation of coloc.abf (Wakefield approximate
     Bayes factors; priors W=0.15, p1=p2=1e-4, p12=1e-5) -> PP.H0..PP.H4,
  4. runs cis-MR: Wald ratio at the lead cis-pQTL SNP plus an IVW estimate
     over top cis SNPs clumped by physical distance (>=250 kb apart, up to 10;
     without an LD reference this IVW assumes independence and is a
     sensitivity estimate only),
  5. runs a Steiger directionality test per instrument (variance-explained
     approximations r2 = 2*MAF*(1-MAF)*beta^2; Fisher-z difference test),
  6. writes <GENE>_coloc_mr.json and <GENE>_coloc_mr.md.

Genome build: the pilot gene table is GRCh37 (verified against Ensembl GRCh37
REST archive and UCSC hg19 on 2026-08-21). The pilot pQTL files (GWAS Catalog
GCST90470074 / GCST90469916 / GCST90471075; Loya et al. 2025 Nat Genet,
UKB-PPP Olink, N=47,745 EUR) are GRCh37 per their meta.yaml. The cis window is
always read from the pQTL file's own chromosome/base-pair columns, so the
window is in the pQTL build; the GWAS side is matched by rsID (the GWAS input
format CHR SNP A1 A2 Z N carries no position), so GWAS build does not matter
for harmonization.

GWAS Z-only approximation: the endpoint GWAS inputs provide Z and N only
(header CHR SNP A1 A2 Z N, Z signed w.r.t. A1). Per-SNP beta/SE are
reconstructed with the standard Wakefield-style variance approximation
    SE = 1 / sqrt(2*MAF*(1-MAF)*(N + Z^2)),   beta = Z * SE
using the pQTL effect-allele frequency as MAF when the GWAS has no frequency
column; if neither source has MAF, a flat MAF=0.25 is used and the limitation
is recorded in the output. coloc then treats the GWAS as a quantitative trait on
a unit-variance (standardized) scale, which is exact up to the outcome sdY.

CLI:
  python3 32_cis_coloc_mr.py --protein GENE --pqtl FILE --gwas-prefix PREFIX
                             [--window-kb 1000] [--out-dir DIR]
                             [--chr N --start S --end E]
                             [--max-iv-snps 10] [--clump-kb 250]
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Pilot gene table, GRCh37 (Ensembl GRCh37 REST archive, cross-checked with
# UCSC hg19 knownCanonical on 2026-08-21; also consistent with the cis windows
# embedded in the BLISS training models, which are GRCh37).
# ---------------------------------------------------------------------------
GENES_GRCH37 = {
    "NPPB":   {"chr": 1,  "start": 11917521,   "end": 11918988},    # ENSG00000120937
    "MMP12":  {"chr": 11, "start": 102733467,  "end": 102745764},   # ENSG00000110347
    "WFDC2":  {"chr": 20, "start": 44098346,   "end": 44110172},    # ENSG00000101443
}
GENE_BUILD = "GRCh37"

# coloc.abf standard priors used throughout
PRIOR_W = 0.15            # prior sd of the per-SNP effect (both traits)
PRIOR_P1 = 1e-4
PRIOR_P2 = 1e-4
PRIOR_P12 = 1e-5

COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def open_maybe_gzip(path: str):
    with open(path, "rb") as fh:
        magic = fh.read(2)
    return gzip.open(path, "rt") if magic == b"\x1f\x8b" else open(path, "rt")


def load_pqtl(path: str, chrom: int, lo: int, hi: int) -> pd.DataFrame:
    """Load pQTL rows inside [lo, hi] on `chrom`.

    Supports GWAS-SSF v1.0 headers (chromosome, base_pair_location,
    effect_allele, other_allele, beta, standard_error,
    effect_allele_frequency, p_value, rs_id, n) and BLISS-style headers
    (CHR SNP BP A1 A2 N MAF BETA SE P [Z]).
    """
    with open_maybe_gzip(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
    cols = {c.lower(): i for i, c in enumerate(header)}
    if "chromosome" in cols and "base_pair_location" in cols:
        use = {
            "chromosome": "CHR", "base_pair_location": "BP", "rs_id": "SNP",
            "effect_allele": "EA", "other_allele": "OA", "beta": "BETA",
            "standard_error": "SE", "effect_allele_frequency": "EAF",
            "p_value": "P", "n": "N",
        }
    elif {"chr", "bp", "a1", "a2"}.issubset(cols):
        use = {
            "chr": "CHR", "bp": "BP", "snp": "SNP", "a1": "EA", "a2": "OA",
            "beta": "BETA", "se": "SE", "maf": "EAF", "p": "P", "n": "N",
        }
    else:
        raise ValueError(f"unrecognized pQTL header: {header}")

    keep_idx = [cols[k] for k in use if k in cols]
    keep_names = [use[k] for k in use if k in cols]
    rows = []
    with open_maybe_gzip(path) as fh:
        next(fh)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            try:
                c = f[cols["chromosome" if "chromosome" in cols else "chr"]]
                p = f[cols["base_pair_location" if "base_pair_location" in cols else "bp"]]
                if int(c) == chrom and lo <= int(p) <= hi:
                    rows.append([f[i] for i in keep_idx])
            except (ValueError, IndexError):
                continue
    df = pd.DataFrame(rows, columns=keep_names)
    for c in ["CHR", "BP", "BETA", "SE", "EAF", "P", "N"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["SNP"] = df["SNP"].astype(str).str.strip()
    df = df[(df["SNP"] != "") & (df["SNP"].str.upper() != "NA")]
    df["EA"] = df["EA"].astype(str).str.upper().str.strip()
    df["OA"] = df["OA"].astype(str).str.upper().str.strip()
    df = df.dropna(subset=["BETA", "SE"])
    df = df[df["SE"] > 0]
    return df.reset_index(drop=True)


def load_gwas(prefix: str, chrom: int) -> pd.DataFrame:
    """Load one chromosome of endpoint GWAS sumstats (CHR SNP A1 A2 Z N)."""
    path = f"{prefix}_chr{chrom}.sumstats"
    if not Path(path).exists():
        raise FileNotFoundError(f"GWAS chromosome file not found: {path}")
    df = pd.read_csv(path, sep=r"\s+", dtype={"CHR": str, "SNP": str, "A1": str, "A2": str})
    need = {"CHR", "SNP", "A1", "A2", "Z", "N"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path}: expected columns {sorted(need)}, got {list(df.columns)}")
    df = df[df["CHR"] == str(chrom)]
    for c in ["Z", "N"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["SNP"] = df["SNP"].str.strip()
    df["A1"] = df["A1"].str.upper().str.strip()
    df["A2"] = df["A2"].str.upper().str.strip()
    df = df.dropna(subset=["Z", "N"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Harmonization
# ---------------------------------------------------------------------------
def is_palindromic(a1: str, a2: str) -> bool:
    """Strand-ambiguous single-base SNP: A/T or G/C allele pair."""
    if len(a1) != 1 or len(a2) != 1:
        return False
    return COMPLEMENT.get(a1) == a2


def harmonize(pq: pd.DataFrame, gw: pd.DataFrame):
    """Merge on rsID and align GWAS sign to the pQTL effect allele.

    Returns (merged DataFrame, counts dict). Sign convention after
    harmonization: both betas are with respect to the pQTL effect allele.
    """
    n_dup_pq = int(pq.duplicated("SNP").sum())
    n_dup_gw = int(gw.duplicated("SNP").sum())
    pq = pq.drop_duplicates(subset="SNP", keep="first")
    gw = gw.drop_duplicates(subset="SNP", keep="first")

    m = pq.merge(gw[["SNP", "A1", "A2", "Z", "N"]], on="SNP", how="inner", suffixes=("", "_G"))
    counts = {
        "n_pqtl_in_window": int(len(pq)),
        "n_gwas_on_chr": int(len(gw)),
        "n_rsid_matched": int(len(m)),
        "n_pqtl_dup_dropped": n_dup_pq,
        "n_gwas_dup_dropped": n_dup_gw,
    }

    keep, flip, drop_pal, drop_mis = [], [], 0, 0
    for i, r in m.iterrows():
        ea, oa, a1, a2 = r["EA"], r["OA"], r["A1"], r["A2"]
        if is_palindromic(a1, a2) or is_palindromic(ea, oa):
            drop_pal += 1
            continue
        if {ea, oa} == {a1, a2}:
            keep.append(i)
            flip.append(-1.0 if ea == a2 else 1.0)   # A1 is GWAS effect allele
            continue
        cea, coa = COMPLEMENT.get(ea, ""), COMPLEMENT.get(oa, "")
        if len(ea) == 1 and len(oa) == 1 and {cea, coa} == {a1, a2}:
            keep.append(i)
            flip.append(-1.0 if cea == a2 else 1.0)
            continue
        drop_mis += 1
    counts["n_harmonized"] = len(keep)
    counts["n_dropped_palindromic"] = drop_pal
    counts["n_dropped_allele_mismatch"] = drop_mis

    m = m.loc[keep].copy()
    m["sign_flip"] = flip
    m["Z_GWAS"] = m["Z"] * m["sign_flip"]          # now aligned to pQTL EA
    return m.reset_index(drop=True), counts


# ---------------------------------------------------------------------------
# coloc.abf re-implementation
# ---------------------------------------------------------------------------
def wakefield_log_abf(beta: np.ndarray, se: np.ndarray, W: float = PRIOR_W) -> np.ndarray:
    """Per-SNP Wakefield approximate log Bayes factor (association vs null)."""
    V = se ** 2
    W2 = W ** 2
    z2 = (beta / se) ** 2
    return 0.5 * np.log(V / (V + W2)) + 0.5 * z2 * W2 / (V + W2)


def logsumexp(x: np.ndarray) -> float:
    a = np.max(x)
    if not np.isfinite(a):
        return -np.inf
    return float(a + np.log(np.sum(np.exp(x - a))))


def coloc_abf(m: pd.DataFrame, maf_col: str):
    """coloc.abf with default priors on harmonized data.

    GWAS beta/SE reconstructed as beta = Z*SE,
    SE = 1/sqrt(2*MAF*(1-MAF)*(N + Z^2)) (Wakefield/LT variance approximation,
    unit-variance outcome). pQTL beta/SE used directly.
    Returns (posteriors dict, per-SNP log ABFs, reconstructed GWAS beta/SE).
    """
    maf = np.clip(m[maf_col].to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    z = m["Z_GWAS"].to_numpy(dtype=float)
    n = m["N_G"].to_numpy(dtype=float)          # GWAS sample size (suffix _G after merge)
    se_g = 1.0 / np.sqrt(2 * maf * (1 - maf) * (n + z ** 2))
    beta_g = z * se_g

    beta_p = m["BETA"].to_numpy(dtype=float)
    se_p = m["SE"].to_numpy(dtype=float)

    lbf1 = wakefield_log_abf(beta_p, se_p)     # trait 1 = pQTL (protein)
    lbf2 = wakefield_log_abf(beta_g, se_g)     # trait 2 = GWAS (endpoint)

    lsum1 = logsumexp(lbf1)
    lsum2 = logsumexp(lbf2)
    lsum12 = logsumexp(lbf1 + lbf2)

    # H3: two distinct causal SNPs -> sum over i != j of ABF1_i * ABF2_j
    a = lsum1 + lsum2
    b = lsum12
    if a > b:
        log_h3_pair_sum = a + np.log1p(-np.exp(b - a))
    else:  # numerical degeneracy (single strong SNP)
        log_h3_pair_sum = -np.inf

    lw = {
        "H0": 0.0,
        "H1": np.log(PRIOR_P1) + lsum1,
        "H2": np.log(PRIOR_P2) + lsum2,
        "H3": np.log(PRIOR_P1 * PRIOR_P2) + log_h3_pair_sum,
        "H4": np.log(PRIOR_P12) + lsum12,
    }
    tot = logsumexp(np.array(list(lw.values())))
    pp = {f"PP.{k}": float(np.exp(v - tot)) for k, v in lw.items()}
    snp_pp_h4 = np.exp(lbf1 + lbf2 + np.log(PRIOR_P12) - tot)
    return pp, lbf1, lbf2, beta_g, se_g, snp_pp_h4


# ---------------------------------------------------------------------------
# cis-MR + Steiger
# ---------------------------------------------------------------------------
def wald_ratio(beta_x, beta_y, se_y):
    """Wald ratio beta_y/beta_x with first-order SE (exposure treated as fixed)."""
    theta = beta_y / beta_x
    se = abs(se_y / beta_x)
    p = 2 * stats.norm.sf(abs(theta / se)) if se > 0 else np.nan
    return theta, se, p


def clump_by_distance(df: pd.DataFrame, min_kb: float, max_n: int) -> pd.DataFrame:
    """Greedy clumping: order by pQTL p-value, keep SNPs >= min_kb apart."""
    out_idx, kept_bp = [], []
    for i, r in df.sort_values("P_PQTL").iterrows():
        if all(abs(r["BP"] - kb) >= min_kb * 1000 for kb in kept_bp):
            out_idx.append(i)
            kept_bp.append(r["BP"])
            if len(out_idx) >= max_n:
                break
    return df.loc[out_idx]


def ivw_fixed(beta_y, se_y, beta_x):
    """IVW fixed-effect over instruments (assumes independence; no LD ref)."""
    theta = beta_y / beta_x
    se_t = np.abs(se_y / beta_x)
    w = 1.0 / se_t ** 2
    est = float(np.sum(w * theta) / np.sum(w))
    se = float(np.sqrt(1.0 / np.sum(w)))
    p = float(2 * stats.norm.sf(abs(est / se)))
    return est, se, p


def steiger_test(beta_x, beta_y, maf, n_x, n_y):
    """Steiger Z test that the instrument explains more variance in the
    exposure than in the outcome (two independent Fisher-z correlations)."""
    r2_x = np.clip(2 * maf * (1 - maf) * beta_x ** 2, 0, 0.999)
    r2_y = np.clip(2 * maf * (1 - maf) * beta_y ** 2, 0, 0.999)
    zx = np.arctanh(np.sqrt(r2_x))
    zy = np.arctanh(np.sqrt(r2_y))
    var = 1.0 / max(n_x - 3, 1) + 1.0 / max(n_y - 3, 1)
    z = (zx - zy) / np.sqrt(var)
    p = float(2 * stats.norm.sf(abs(z)))
    return float(z), p, float(r2_x), float(r2_y), bool(z > 0 and p < 0.05)


# ---------------------------------------------------------------------------
# Main per-protein analysis
# ---------------------------------------------------------------------------
def analyze(args) -> dict:
    if args.protein.upper() in GENES_GRCH37:
        g = GENES_GRCH37[args.protein.upper()]
        chrom, gstart, gend = g["chr"], g["start"], g["end"]
    elif args.chr and args.start and args.end:
        chrom, gstart, gend = args.chr, args.start, args.end
    else:
        raise ValueError(
            f"{args.protein} not in built-in GRCh37 table {sorted(GENES_GRCH37)}; "
            "pass --chr/--start/--end (gene body, pQTL build) explicitly."
        )
    lo = int(gstart - args.window_kb * 1000)
    hi = int(gend + args.window_kb * 1000)

    pq = load_pqtl(args.pqtl, chrom, lo, hi)
    gw = load_gwas(args.gwas_prefix, chrom)
    m, counts = harmonize(pq, gw)
    if len(m) < 5:
        raise RuntimeError(f"{args.protein}: only {len(m)} harmonized SNPs in window; too few.")

    # MAF for GWAS-side reconstruction: prefer pQTL EAF (GWAS input has none).
    # If neither source carries a frequency, fall back to a flat 0.25 with an
    # explicit limitation note (affects only SE scale, not Z-driven signals).
    maf_note = None
    if "EAF" in m.columns and m["EAF"].notna().any():
        m["MAF_use"] = np.clip(m["EAF"].astype(float).fillna(0.25), 1e-6, 1 - 1e-6)
    else:
        m["MAF_use"] = 0.25
        maf_note = ("MAF unavailable in both pQTL and GWAS inputs; a flat MAF=0.25 "
                    "was used for the GWAS SE reconstruction and r2 terms "
                    "(results interpretable only up to SE scale).")
    pp, lbf1, lbf2, beta_g, se_g, snp_pp_h4 = coloc_abf(m, "MAF_use")
    m["BETA_GWAS"] = beta_g
    m["SE_GWAS"] = se_g
    m["SNP_PP_H4"] = snp_pp_h4
    m["P_PQTL"] = m["P"].astype(float)

    # --- cis-MR: Wald ratio at lead cis-pQTL SNP
    lead = m.loc[m["P_PQTL"].idxmin()]
    wr, wr_se, wr_p = wald_ratio(lead["BETA"], lead["BETA_GWAS"], lead["SE_GWAS"])

    # --- cis-MR: IVW over distance-clumped top SNPs
    cl = clump_by_distance(m, args.clump_kb, args.max_iv_snps)
    ivw_est, ivw_se, ivw_p = ivw_fixed(
        cl["BETA_GWAS"].to_numpy(), cl["SE_GWAS"].to_numpy(), cl["BETA"].to_numpy()
    )
    instruments = []
    for _, r in cl.iterrows():
        z_s, p_s, r2x, r2y, direction = steiger_test(
            r["BETA"], r["BETA_GWAS"], r["MAF_use"], r["N"], r["N_G"],
        )
        instruments.append({
            "snp": r["SNP"], "bp": int(r["BP"]),
            "pqtl_p": float(r["P_PQTL"]),
            "beta_pqtl": float(r["BETA"]), "se_pqtl": float(r["SE"]),
            "beta_gwas": float(r["BETA_GWAS"]), "se_gwas": float(r["SE_GWAS"]),
            "wald_ratio": float(r["BETA_GWAS"] / r["BETA"]),
            "r2_exposure": r2x, "r2_outcome": r2y,
            "steiger_z": z_s, "steiger_p": p_s,
            "direction_exposure_to_outcome": direction,
        })
    n_direction_ok = sum(i["direction_exposure_to_outcome"] for i in instruments)

    pp_sum = sum(pp.values())
    res = {
        "protein": args.protein.upper(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "gene_region": {
            "chr": chrom, "gene_start": gstart, "gene_end": gend,
            "window_start": lo, "window_end": hi,
            "window_kb": args.window_kb, "build": GENE_BUILD,
        },
        "inputs": {
            "pqtl_file": str(args.pqtl),
            "gwas_prefix": str(args.gwas_prefix),
            "gwas_file": f"{args.gwas_prefix}_chr{chrom}.sumstats",
        },
        "priors": {"W": PRIOR_W, "p1": PRIOR_P1, "p2": PRIOR_P2, "p12": PRIOR_P12},
        "counts": counts,
        "coloc": {
            **pp,
            "pp_sum_check": pp_sum,
            "n_snps": int(len(m)),
            "top_shared_snp": m.loc[int(np.argmax(snp_pp_h4)), "SNP"],
            "top_shared_snp_pp_h4": float(np.max(snp_pp_h4)),
        },
        "mr": {
            "lead_snp": lead["SNP"],
            "lead_snp_bp": int(lead["BP"]),
            "lead_snp_pqtl_p": float(lead["P_PQTL"]),
            "lead_beta_pqtl": float(lead["BETA"]),
            "lead_beta_gwas": float(lead["BETA_GWAS"]),
            "wald_ratio": float(wr), "wald_se": float(wr_se), "wald_p": float(wr_p),
            "ivw_clumped": {
                "n_snps": int(len(cl)), "clump_kb": args.clump_kb,
                "beta": ivw_est, "se": ivw_se, "p": ivw_p,
                "caveat": ("no LD reference: SNPs selected >= "
                           f"{args.clump_kb} kb apart and assumed independent; "
                           "sensitivity estimate only"),
            },
        },
        "steiger": {
            "instruments": instruments,
            "n_direction_exposure_to_outcome": n_direction_ok,
            "all_direction_ok": bool(n_direction_ok == len(instruments)),
        },
        "approximations": ([
            "GWAS beta/SE reconstructed from Z,N as beta=Z*SE with "
            "SE=1/sqrt(2*MAF*(1-MAF)*(N+Z^2)); MAF taken from pQTL EAF.",
            "coloc run with type='quant' unit-variance assumption for the GWAS trait.",
            "IVW assumes instrument independence (distance clumping, no LD matrix).",
            "Steiger correlations treated as independent (different traits).",
        ] + ([maf_note] if maf_note else [])),
    }
    return res


def write_outputs(res: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gene = res["protein"]
    js = out_dir / f"{gene}_coloc_mr.json"
    with js.open("w") as f:
        json.dump(res, f, indent=2)

    md = out_dir / f"{gene}_coloc_mr.md"
    g, c, mr, st = res["gene_region"], res["coloc"], res["mr"], res["steiger"]
    lines = [
        f"# cis-coloc / MR / Steiger — {gene}",
        "",
        f"- window: chr{g['chr']}:{g['window_start']}-{g['window_end']} "
        f"(gene {g['gene_start']}-{g['gene_end']} +/- {g['window_kb']} kb, {g['build']})",
        f"- pQTL: `{res['inputs']['pqtl_file']}`",
        f"- GWAS: `{res['inputs']['gwas_file']}`",
        f"- priors: W={res['priors']['W']}, p1={res['priors']['p1']}, "
        f"p2={res['priors']['p2']}, p12={res['priors']['p12']}",
        "",
        "## Harmonization",
        "",
        "| step | n |", "|---|---|",
        f"| pQTL SNPs in window | {res['counts']['n_pqtl_in_window']} |",
        f"| GWAS SNPs on chr{g['chr']} | {res['counts']['n_gwas_on_chr']} |",
        f"| rsID matched | {res['counts']['n_rsid_matched']} |",
        f"| dropped palindromic | {res['counts']['n_dropped_palindromic']} |",
        f"| dropped allele mismatch | {res['counts']['n_dropped_allele_mismatch']} |",
        f"| **harmonized** | **{res['counts']['n_harmonized']}** |",
        "",
        "## coloc.abf (PP)",
        "",
        "| H0 | H1 | H2 | H3 | H4 |", "|---|---|---|---|---|",
        "| " + " | ".join(f"{c[f'PP.H{k}']:.4f}" for k in range(5)) + " |",
        "",
        f"- sum check: {c['pp_sum_check']:.6f}",
        f"- top shared SNP: {c['top_shared_snp']} (SNP.PP.H4={c['top_shared_snp_pp_h4']:.3f})",
        "",
        "## cis-MR",
        "",
        f"- lead cis-pQTL SNP: {mr['lead_snp']} (p={mr['lead_snp_pqtl_p']:.2e}, "
        f"beta_pQTL={mr['lead_beta_pqtl']:.4g}, beta_GWAS={mr['lead_beta_gwas']:.4g})",
        f"- Wald ratio: {mr['wald_ratio']:.4g} (SE {mr['wald_se']:.4g}, p={mr['wald_p']:.3g})",
        f"- IVW (clumped, n={mr['ivw_clumped']['n_snps']}): {mr['ivw_clumped']['beta']:.4g} "
        f"(SE {mr['ivw_clumped']['se']:.4g}, p={mr['ivw_clumped']['p']:.3g}) — "
        f"{mr['ivw_clumped']['caveat']}",
        "",
        "## Steiger directionality",
        "",
        f"- instruments passing exposure->outcome direction: "
        f"{st['n_direction_exposure_to_outcome']}/{len(st['instruments'])}",
        "",
        "| SNP | r2_exp | r2_out | Steiger Z | p | direction ok |",
        "|---|---|---|---|---|---|",
    ]
    for i in st["instruments"]:
        lines.append(
            f"| {i['snp']} | {i['r2_exposure']:.3e} | {i['r2_outcome']:.3e} "
            f"| {i['steiger_z']:.2f} | {i['steiger_p']:.3g} "
            f"| {'yes' if i['direction_exposure_to_outcome'] else 'no'} |"
        )
    lines += ["", "## Approximations / limitations", ""]
    lines += [f"- {a}" for a in res["approximations"]]
    md.write_text("\n".join(lines) + "\n")
    return js, md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protein", required=True, help="gene symbol (e.g. NPPB)")
    ap.add_argument("--pqtl", required=True, help="cis-pQTL sumstats file (GWAS-SSF or BLISS-style; .gz ok)")
    ap.add_argument("--gwas-prefix", required=True, help="GWAS prefix; reads <PREFIX>_chr<N>.sumstats")
    ap.add_argument("--window-kb", type=float, default=1000)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--chr", type=int, help="override gene chromosome")
    ap.add_argument("--start", type=int, help="override gene start (pQTL build)")
    ap.add_argument("--end", type=int, help="override gene end (pQTL build)")
    ap.add_argument("--clump-kb", type=float, default=250)
    ap.add_argument("--max-iv-snps", type=int, default=10)
    args = ap.parse_args()

    res = analyze(args)
    js, md = write_outputs(res, Path(args.out_dir))
    print(f"[{res['protein']}] harmonized={res['counts']['n_harmonized']} "
          f"PP.H4={res['coloc']['PP.H4']:.4f} PP.H3={res['coloc']['PP.H3']:.4f} "
          f"Wald={res['mr']['wald_ratio']:.4g} (p={res['mr']['wald_p']:.3g}) "
          f"IVW={res['mr']['ivw_clumped']['beta']:.4g} (p={res['mr']['ivw_clumped']['p']:.3g}) "
          f"Steiger ok={res['steiger']['n_direction_exposure_to_outcome']}/{len(res['steiger']['instruments'])}")
    print(f"  wrote {js}\n  wrote {md}")


if __name__ == "__main__":
    main()
